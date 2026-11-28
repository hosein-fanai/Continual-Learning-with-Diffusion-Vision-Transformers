"""Actual single-YAML TMCL dispatch, hybrid training and atomic task recovery."""

from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import gc
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.config import Config, load_config, save_config
from common.recovery import fingerprint_state, load_task_checkpoint
from common.tests.test_config_experiments_continual import _pixels, _set_roles, _tiny_config
from common.train import main, train_model
from semantic_consolidation import tmcl_evaluation
from semantic_consolidation.experiment_config import TMCLExperimentConfig
from semantic_consolidation.tmcl import TMCLTrainer


_SETTINGS = {
    "pretrain_epochs": 1, "acquisition_epochs": 1, "consolidation_epochs": 1, 
    "batch_size": 4, "warmup_epochs": 0, "augmentation_views": 2, 
    "projector_hidden": 4, "projector_dim": 4, "predictor_hidden": 4, 
    "learning_rate": .001, "acquisition_learning_rate": .001
}


def _semantic_config(version: str, root: Path, method: str = "hybrid") -> Config:
    """Add bounded semantic phases to the same real replay and distillation recipe."""

    config = _tiny_config("continual_dit_clf_" + version, root)
    config.model.kwargs.update(
        depth=3, clf_depth=1, ln_no_adaptation=True, clf_ln_no_adaptation=True, 
        feature_aggregation_ids_dict={1: [3]}
    )
    _set_roles(config, "all", "all")
    config.semantic_consolidation = TMCLExperimentConfig(
        enabled=True, method=method, settings=deepcopy(_SETTINGS), labelled_fraction=.25, dataset_seed=953, 
        readout={"method": "knn", "neighbors": 2, "feature_batch_size": 8, "last_layers": 4}
    )
    return config


def _checkpoint_tensors(directory: Path) -> dict[str, np.ndarray]:
    """Read numerical checkpoint values independently of live model object ownership."""

    prefix = str(directory / "tf_checkpoint" / "ckpt")
    reader = tf.train.load_checkpoint(prefix)
    return {name: np.asarray(reader.get_tensor(name)) for name, _ in tf.train.list_variables(prefix)
            if name != "_CHECKPOINTABLE_OBJECT_GRAPH"}


def _ordinary_state(wrapper: object) -> dict:
    """Capture trainability and optimizer identities that TMCL must leave in place."""

    return {
        "trainable": [(id(layer), layer.trainable) for layer in wrapper.network._flatten_layers(
            include_self=True, recursive=True
        )], 
        "optimizers": {name: (id(getattr(wrapper, name)), int(getattr(wrapper, name).iterations))
                       for name in ("optimizer", "gen_optimizer", "clf_optimizer")
                       if getattr(wrapper, name, None) is not None}, 
        "phases": {name: getattr(wrapper, name, None) for name in ("_train_part", "_test_part")}
    }


class SemanticExperimentConfigTests(unittest.TestCase):
    """Check public Config routing and actual phase/checkpoint behavior on tiny data."""

    def tearDown(self) -> None:
        """Release bounded models without entering the user's notebook kernel."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")
        gc.collect()

    def test_default_method_disabled_and_nested_yaml_round_trip(self) -> None:
        """Semantic mode is off by default and hybrid is the explicit enabled default."""

        default = Config()
        self.assertFalse(default.semantic_consolidation.enabled)
        self.assertEqual(default.semantic_consolidation.method, "hybrid")
        enabled = Config(semantic_consolidation={"enabled": True, "settings": deepcopy(_SETTINGS)})
        self.assertEqual(enabled.semantic_consolidation.method, "hybrid")
        self.assertEqual(enabled.semantic_consolidation.resolved_settings(71).seed, 71)
        explicit = TMCLExperimentConfig(settings={**_SETTINGS, "seed": 72})
        self.assertEqual(explicit.resolved_settings(71).seed, 72)
        with tempfile.TemporaryDirectory() as directory:
            for method in ("hybrid", "standalone"):
                config = _semantic_config("v1", Path(directory), method)
                path = Path(directory) / (method + ".yaml")
                save_config(config, path)
                recovered = load_config(path)
                self.assertEqual(recovered, config)
                self.assertEqual(recovered.semantic_consolidation.settings, _SETTINGS)
                self.assertEqual(recovered.semantic_consolidation.readout.method, "knn")
                self.assertFalse(recovered.continually_learn.specialist_teacher_descriptors)

    def test_disabled_semantic_mode_preserves_ordinary_continual_paths(self) -> None:
        """Disabled semantic settings invoke neither the standalone runner nor hybrid helper."""

        with tempfile.TemporaryDirectory() as directory:
            for version in ("v1", "v2"):
                with self.subTest(version=version):
                    config = _tiny_config("continual_dit_clf_" + version, Path(directory))
                    _set_roles(config, "none", "none")
                    config.semantic_consolidation = TMCLExperimentConfig(
                        enabled=False, method="standalone", settings=deepcopy(_SETTINGS)
                    )
                    with ExitStack() as stack:
                        stack.enter_context(patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels))
                        stack.enter_context(patch("semantic_consolidation.experiment.run_experiment", 
                                                  side_effect=AssertionError("Disabled standalone path executed")))
                        stack.enter_context(patch("semantic_consolidation.experiment.HybridTMCL", 
                                                  side_effect=AssertionError("Disabled hybrid path executed")))
                        stack.enter_context(redirect_stdout(io.StringIO()))
                        result = main(config)
                    details = result["model"]["continual_details"]
                    self.assertEqual(details["next_task_index"], 2)
                    self.assertTrue(details["generative_model"].network.dynamic_num_classes)
                    self.assertFalse(details.get("semantic_histories"))
                    self.assertNotIn("semantic_consolidation", details["run_descriptor"])
                    self.assertEqual(details["task_resource_metrics"][1]["replay"]["selected_count"], 4)
                    del details, result
                    self.tearDown()

    def test_standalone_dispatch_executes_tmcl_and_frozen_readout_for_both_versions(self) -> None:
        """One Config trains current-only TMCL despite retained ordinary recipe controls."""

        with tempfile.TemporaryDirectory() as directory:
            for version in ("v1", "v2"):
                with self.subTest(version=version):
                    config = _semantic_config(version, Path(directory), "standalone")
                    config.model.kwargs["seed"] = 953
                    config.model.wrapper_kwargs["seed"] = 953
                    config.semantic_consolidation.settings["seed"] = 953
                    # Exercise both public frozen-readout choices through the complete Config route.
                    if version == "v1":
                        config.semantic_consolidation.readout.method = "linear"
                        config.semantic_consolidation.readout.epochs = 1
                        config.semantic_consolidation.readout.batch_size = 8
                    original_config = deepcopy(asdict(config))

                    def fit_probe(config: Config | None, model: tf.keras.Model, *args: object, **kwargs: object) -> dict:
                        """Permit only the independent frozen linear probe through the shared fitter."""

                        self.assertIsNone(config)
                        self.assertFalse(hasattr(model, "network"))
                        self.assertEqual(len(model.input_shape), 2)
                        self.assertEqual(model.output_shape[-1], 4)
                        self.assertEqual(len(model.trainable_weights), 2)
                        return train_model(config, model, *args, **kwargs)

                    with ExitStack() as stack:
                        stack.enter_context(patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels))
                        stack.enter_context(patch("common.train.get_datasets", 
                                                  side_effect=AssertionError("Standalone entered ordinary datasets")))
                        stack.enter_context(patch("common.train.train_model", 
                                                  side_effect=AssertionError("Standalone entered ordinary fitting")))
                        probe_fit = stack.enter_context(patch.object(tmcl_evaluation, "train_model", side_effect=fit_probe))
                        stack.enter_context(redirect_stdout(io.StringIO()))
                        result = main(config)
                    self.assertEqual(probe_fit.call_count, 2 if version == "v1" else 0)
                    evidence = result["model"]["continual_details"]
                    self.assertEqual(evidence["method"], "standalone_tmcl")
                    self.assertFalse(evidence["ordinary_joint_fitting_executed"])
                    self.assertFalse(evidence["representation_image_replay"])
                    self.assertFalse(evidence["official_test_evaluated"])
                    self.assertEqual(evidence["task_classes"], [[2, 0], [3, 1]])
                    self.assertEqual(len(evidence["sessions"]), 2)
                    self.assertEqual(len(evidence["readouts"]), 2)
                    expected_readout = "linear" if version == "v1" else "weighted_knn"
                    self.assertTrue(all(readout["method"] == expected_readout for readout in evidence["readouts"]))
                    self.assertTrue(np.isfinite(np.asarray(evidence["accuracy_matrix"])).all())
                    for index, record in enumerate(evidence["sessions"]):
                        self.assertEqual(record["current_examples"], 12)
                        self.assertEqual(record["labelled_examples"], 4)
                        self.assertEqual(record["pretrain"]["updates"], 3 if index == 0 else 0)
                        self.assertEqual(record["acquisition"]["updates"], 3)
                        self.assertEqual(record["consolidation"]["updates"], 3)
                        self.assertTrue(all(record["invariants"].values()))
                    self.assertTrue(all(Path(path).is_dir() for path in evidence["checkpoint_paths"]))
                    changed_seed = Config(**deepcopy(original_config))
                    changed_seed.training.seed = 954
                    changed_seed.continually_learn.seed = 954
                    changed_seed.continually_learn.resume_from = str(Path(evidence["checkpoint_paths"][-1]))
                    # Probe randomness remains part of resume identity even when all other seeds are pinned.
                    with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
                         patch.object(TMCLTrainer, "restore", 
                               side_effect=AssertionError("Changed probe seed reached checkpoint restoration")), \
                         redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "resume changed"):
                        main(changed_seed)
                    del evidence, result
                    self.tearDown()

    def run_hybrid(self, config: Config) -> tuple[dict, list[dict]]:
        """Observe real semantic sessions without replacing training or checkpoint behavior."""

        from semantic_consolidation.experiment import HybridTMCL


        observed = []
        original = HybridTMCL.run_session
        case = self

        def inspect(helper: HybridTMCL, task_index: int, current_images: np.ndarray, 
                    current_labels: np.ndarray, **kwargs: object) -> dict:
            """Verify real current-only cohorts and unchanged ordinary optimizer ownership."""

            wrapper = helper.trainer.adapter.wrapper
            before = _ordinary_state(wrapper)
            case.assertEqual(set(current_labels.tolist()), {2 * task_index, 2 * task_index + 1})
            case.assertEqual(len(current_images), 12)
            case.assertIsNotNone(wrapper.current_teacher_network)
            case.assertEqual(wrapper.teacher_network is not None, task_index > 0)
            case.assertTrue(all(wrapper.network is not getattr(wrapper, name, None)
                                for name in ("teacher_network", "current_teacher_network")))
            record = original(helper, task_index, current_images, current_labels, **kwargs)
            case.assertEqual(_ordinary_state(wrapper), before)
            observed.append(deepcopy(record))
            return record

        with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
             patch.object(HybridTMCL, "run_session", new=inspect), redirect_stdout(io.StringIO()):
            result = main(config)
        details = result["model"]["continual_details"]
        self.assertEqual(details["next_task_index"], 2)
        self.assertEqual(details["task_classes"], [[2, 0], [3, 1]])
        self.assertFalse(details["generative_model"].network.dynamic_num_classes)
        self.assertFalse(details["test_evaluated"])
        self.assertEqual(len(details["semantic_histories"]), 2)
        for index, record in enumerate(details["semantic_histories"]):
            self.assertEqual(record["new_classes"], [2 * index, 2 * index + 1])
            self.assertEqual(record["current_examples"], 12)
            self.assertEqual(record["labelled_examples"], 4)
            self.assertFalse(record["image_replay"])
            self.assertEqual(record["pretrain"]["updates"], 3 if index == 0 else 0)
            self.assertEqual(record["acquisition"]["updates"], 3)
            self.assertEqual(record["consolidation"]["updates"], 3)
            self.assertTrue(all(record["invariants"].values()))
        self.assertEqual(details["task_resource_metrics"][1]["replay"]["selected_count"], 4)
        student = details["generative_model"]
        self.assertIsNone(student.current_teacher_network)
        self.assertIsNotNone(student.teacher_network)
        for expected, actual in zip(student.network.get_weights(), student.teacher_network.get_weights()):
            np.testing.assert_array_equal(actual, expected)
        return details, observed

    def test_hybrid_replay_all_teachers_and_exact_resume_for_both_versions(self) -> None:
        """Atomic task-one restart matches uninterrupted ordinary and semantic tensors."""

        with tempfile.TemporaryDirectory() as directory:
            for version in ("v1", "v2"):
                with self.subTest(version=version):
                    root = Path(directory) / version
                    config = _semantic_config(version, root / "full")
                    config.continually_learn.save_task_checkpoints = True
                    config.continually_learn.checkpoint_dir = str(root / "full-checkpoints")
                    initial = deepcopy(asdict(config))
                    full, observed = self.run_hybrid(config)
                    self.assertEqual(len(observed), 2)
                    complete = load_task_checkpoint(root / "full-checkpoints")
                    first = load_task_checkpoint(root / "full-checkpoints" / "task-0000")
                    self.assertEqual(len(first.experiment_state["semantic_consolidation_state"]["records"]), 1)
                    self.assertEqual(first.next_task_index, 1)
                    self.assertEqual(first.task_groups, (tuple([2, 0]), tuple([3, 1])))
                    tensors = _checkpoint_tensors(complete.task_dir)
                    self.assertTrue(any(name.startswith("semantic_") for name in tensors))
                    expected_matrix = np.asarray(full["validation_accuracy_matrix"]).copy()
                    del full
                    self.tearDown()
                    resumed_config = Config(**deepcopy(initial))
                    resumed_config.training.results_path = str(root / "resumed")
                    resumed_config.continually_learn.checkpoint_dir = str(root / "resumed-checkpoints")
                    resumed_config.continually_learn.resume_from = str(first.task_dir)
                    resumed, resumed_observed = self.run_hybrid(resumed_config)
                    self.assertEqual(len(resumed_observed), 1)
                    self.assertEqual(resumed_observed[0]["session"], 2)
                    after = load_task_checkpoint(root / "resumed-checkpoints")
                    self.assertEqual(after.next_task_index, 2)
                    self.assertEqual(fingerprint_state(after.rng_state), fingerprint_state(complete.rng_state))
                    actual_tensors = _checkpoint_tensors(after.task_dir)
                    self.assertEqual(set(actual_tensors), set(tensors))
                    for name in tensors:
                        np.testing.assert_array_equal(actual_tensors[name], tensors[name], err_msg=name)
                    np.testing.assert_array_equal(np.asarray(resumed["validation_accuracy_matrix"]), expected_matrix)
                    before_state = complete.experiment_state["semantic_consolidation_state"]
                    after_state = after.experiment_state["semantic_consolidation_state"]
                    self.assertEqual(before_state["identity"], after_state["identity"])
                    self.assertEqual(fingerprint_state(before_state["bank"]), fingerprint_state(after_state["bank"]))
                    for expected, actual in zip(before_state["records"], after_state["records"]):
                        self.assertEqual(expected["input_sha256"], actual["input_sha256"])
                        self.assertEqual(expected["labelled_row_indices"], actual["labelled_row_indices"])
                    del resumed
                    self.tearDown()
