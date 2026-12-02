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
from common.learner import continually_learn
from common.recovery import _model_weight_descriptor, fingerprint_state, load_task_checkpoint
from common.tests.test_config_experiments_continual import _pixels, _set_roles, _tiny_config
from common.trainer import main, train_model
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
            for method in ("hybrid", "hybrid_v2", "standalone"):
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
                    config.training.verbose = version == "v1"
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
                        stack.enter_context(patch("common.trainer.get_datasets", 
                                                  side_effect=AssertionError("Standalone entered ordinary datasets")))
                        stack.enter_context(patch("common.trainer.train_model", 
                                                  side_effect=AssertionError("Standalone entered ordinary fitting")))
                        probe_fit = stack.enter_context(patch.object(tmcl_evaluation, "train_model", side_effect=fit_probe))
                        console = stack.enter_context(redirect_stdout(io.StringIO()))
                        result = main(config)
                    # Both readouts run through the same master console setting.
                    if config.training.verbose:
                        self.assertIn("Stage 1/3: Pre-training", console.getvalue())
                        self.assertIn("TMCL linear readout", console.getvalue())
                    else:  # A quiet standalone run also silences model and dataset summaries.
                        self.assertEqual(console.getvalue(), "")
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

    def test_hybrid_tensorboard_and_console_controls(self) -> None:
        """A quiet hybrid campaign still records each semantic phase under its own trial root."""

        with tempfile.TemporaryDirectory() as directory:
            for verbose in (False, True):
                with self.subTest(verbose=verbose):
                    root = Path(directory) / str(verbose)
                    config = _semantic_config("v1", root)
                    config.training.verbose = verbose
                    config.training.tensorboard = True
                    config.training.tensorboard_path = str(root / "events")
                    config.continually_learn.max_tasks = 1
                    with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
                         redirect_stdout(io.StringIO()) as output:
                        main(config)
                    for phase in ("pretrain", "acquisition", "consolidation"):
                        self.assertTrue(list((root / "events").glob(
                            f"*/semantic/task-0001/{phase}/train/events.out.tfevents.*"
                        )))
                    # Detailed mode covers both ordinary optimization and all three semantic phases.
                    if verbose:
                        self.assertIn("Task 1 joint training", output.getvalue())
                        for stage in ("Stage 1/3: Pre-training", "Stage 2/3: Modulation acquisition", 
                                      "Stage 3/3: Consolidation"):
                            self.assertIn(stage, output.getvalue())
                    else:  # Dataset loading, evaluation headings and summaries follow the same switch.
                        self.assertEqual(output.getvalue(), "")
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
            case.assertTrue(wrapper.network.dynamic_num_classes)
            case.assertEqual(wrapper.network.num_classes, 2 * (task_index + 1))
            case.assertEqual(wrapper.seen_classes, {i: i for i in range(wrapper.network.num_classes)})
            before = _ordinary_state(wrapper)
            network_before = fingerprint_state(_model_weight_descriptor(wrapper.network))
            case.assertEqual(set(current_labels.tolist()), {2 * task_index, 2 * task_index + 1})
            case.assertEqual(len(current_images), 12)
            case.assertIsNotNone(wrapper.current_teacher_network)
            case.assertEqual(wrapper.teacher_network is not None, task_index > 0)
            case.assertTrue(all(wrapper.network is not getattr(wrapper, name, None)
                                for name in ("teacher_network", "current_teacher_network")))
            # Joint supervision must preserve every real current row before appending ordinary replay.
            if helper.trainer.settings.consolidation_joint_loss_weight != 0:
                joint = kwargs["joint_images"]
                labels = kwargs["joint_labels"]
                np.testing.assert_array_equal(joint[:len(current_images)], current_images)
                np.testing.assert_array_equal(labels[:len(current_images)], current_labels)
                case.assertEqual(len(joint), 12 if task_index == 0 else 16)
                case.assertEqual(set(labels[len(current_images):].tolist()), set() if task_index == 0 else {0, 1})
            record = original(helper, task_index, current_images, current_labels, **kwargs)
            case.assertEqual(_ordinary_state(wrapper), before)
            observed.append({**deepcopy(record), "network_before_sha256": network_before, 
                             "network_after_sha256": fingerprint_state(_model_weight_descriptor(wrapper.network))})
            return record

        with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
             patch.object(HybridTMCL, "run_session", new=inspect), redirect_stdout(io.StringIO()):
            result = main(config)
        details = result["model"]["continual_details"]
        self.assertEqual(details["next_task_index"], 2)
        self.assertEqual(details["task_classes"], [[2, 0], [3, 1]])
        self.assertTrue(details["generative_model"].network.dynamic_num_classes)
        self.assertFalse(details["test_evaluated"])
        self.assertEqual(len(details["semantic_histories"]), 2)
        for index, record in enumerate(details["semantic_histories"]):
            self.assertEqual(record["new_classes"], [2 * index, 2 * index + 1])
            self.assertEqual(record["current_examples"], 12)
            self.assertEqual(record["labelled_examples"], 4)
            has_replay = bool(config.semantic_consolidation.settings.get("consolidation_use_generated_replay") and index)
            has_joint = config.semantic_consolidation.settings.get("consolidation_joint_loss_weight", 0.) != 0
            self.assertEqual(record["image_replay"], has_replay)
            self.assertEqual(record["generated_examples"], 4 if has_replay else 0)
            self.assertEqual(record["consolidation_examples"], 16 if has_replay else 12)
            self.assertEqual(record["joint_examples"], (12 if index == 0 else 16) if has_joint else 0)
            self.assertEqual(record["joint_loss_enabled"], has_joint)
            self.assertEqual(record["consolidation"]["joint_example_draws"], 12 if has_joint else 0)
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

    def test_hybrid_v2_fits_jointly_only_on_task_one_in_both_wrappers(self) -> None:
        """Run the two-task YAML route with and without supervised consolidation."""

        from semantic_consolidation import joint_pretraining


        objective = joint_pretraining.JointPretraining.loss
        coefficients = []

        def measure(phase: joint_pretraining.JointPretraining, images: tf.Tensor) -> tf.Tensor:
            """Record the primary objective coefficients used on each genuine combined minibatch."""

            wrapper = phase.adapter.wrapper
            coefficients.append((float(wrapper.noise_loss_coef), float(wrapper.clf_loss_coef)))
            return objective(phase, images)

        with tempfile.TemporaryDirectory() as directory:
            for version, joint_weight in (("v1", .2), ("v2", 0.)):
                with self.subTest(version=version, joint_weight=joint_weight):
                    root = Path(directory) / version
                    config = _semantic_config(version, root, "hybrid_v2")
                    _set_roles(config, "none", "none")
                    config.continually_learn.return_details = True
                    config.training.fit_kwargs["denoiser_warmup_epochs"] = 1
                    config.model.wrapper_kwargs.update(noise_loss_coef=.7, clf_loss_coef=.2)
                    config.semantic_consolidation.settings.update(vi_weight=.5, consolidation_joint_loss_weight=joint_weight)
                    # Check one explicit first-stage weight and one fallback to the shared VI setting.
                    if version == "v2":
                        config.semantic_consolidation.settings["pretrain_vi_weight"] = .25
                    else:  # Recover the combined optimizer and projector from a task-one checkpoint.
                        config.continually_learn.save_task_checkpoints = True
                        config.continually_learn.checkpoint_dir = str(root / "checkpoints")
                    root.mkdir()
                    path = root / "experiment.yaml"
                    save_config(config, path)
                    coefficients.clear()
                    with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), redirect_stdout(io.StringIO()), \
                            patch.object(joint_pretraining.JointPretraining, "loss", new=measure), \
                            patch.object(joint_pretraining, "joint_pretraining", wraps=joint_pretraining.joint_pretraining) as combine:
                        details = continually_learn(load_config(path))
                    combine.assert_called_once()
                    self.assertEqual(combine.call_args.args[2], .5 if version == "v1" else .25)
                    np.testing.assert_allclose(coefficients, [[.7, .2]], rtol=1e-6)
                    self.assertEqual(details["next_task_index"], 2)
                    self.assertEqual(details["generative_model"].network.num_classes, 4)
                    self.assertTrue(np.all(np.isfinite(details["validation_accuracy_matrix"][-1])))
                    first, second = details["task_resource_metrics"]
                    self.assertGreater(first["seconds"]["generator_fit"], 0.)
                    self.assertEqual(second["seconds"]["generator_fit"], 0.)
                    self.assertEqual(second["seconds"]["classifier_fit"], 0.)
                    self.assertTrue(any(value > 0 for value in first["optimizer_updates"].values()))
                    self.assertTrue(all(value == 0 for value in second["optimizer_updates"].values()))
                    for index, record in enumerate(details["semantic_histories"]):
                        self.assertEqual(record["pretrain"]["updates"], 0)
                        self.assertEqual(record["acquisition"]["updates"], 3)
                        self.assertEqual(record["consolidation"]["updates"], 3)
                        self.assertEqual(record["joint_loss_enabled"], joint_weight > 0.)
                        self.assertEqual(record["consolidation"]["joint_example_draws"], 12 if joint_weight else 0)
                        self.assertEqual(record["retained_classes"], list(range(2 * (index + 1))))
                    if version == "v1":  # An uninterrupted continuation and a boundary restart must agree.
                        expected_matrix = np.asarray(details["validation_accuracy_matrix"]).copy()
                        del details
                        self.tearDown()
                        resumed_config = load_config(path)
                        resumed_config.continually_learn.resume_from = str(root / "checkpoints" / "task-0000")
                        resumed_config.continually_learn.checkpoint_dir = str(root / "resumed-checkpoints")
                        resumed_config.training.results_path = str(root / "resumed")
                        with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), redirect_stdout(io.StringIO()), \
                                patch.object(joint_pretraining, "joint_pretraining", side_effect=AssertionError("Repeated task-one fit")):
                            resumed = main(resumed_config)["model"]["continual_details"]
                        np.testing.assert_array_equal(resumed["validation_accuracy_matrix"], expected_matrix)
                        expected = _checkpoint_tensors(load_task_checkpoint(root / "checkpoints").task_dir)
                        actual = _checkpoint_tensors(load_task_checkpoint(root / "resumed-checkpoints").task_dir)
                        self.assertEqual(set(actual), set(expected))
                        for name in expected:
                            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
                    self.tearDown()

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

    def test_generated_replay_timing_joint_loss_and_pending_resume(self) -> None:
        """Current-student generation obeys both causal timings and restores delayed rows exactly."""

        from semantic_consolidation.experiment import HybridTMCL


        with tempfile.TemporaryDirectory() as directory:
            for version, timing in (("v1", "after_joint_training"), ("v2", "after_consolidation")):
                with self.subTest(version=version, timing=timing):
                    root = Path(directory) / version
                    config = _semantic_config(version, root / "full")
                    config.semantic_consolidation.replay_generation_timing = timing
                    config.semantic_consolidation.settings.update(
                        backbone_scope="classifier", modulation_blocks={"classifier": [1]}, 
                        trainable_blocks={"classifier": [1]}, consolidation_use_generated_replay=True, 
                        consolidation_joint_loss_weight=.2
                    )
                    config.continually_learn.save_task_checkpoints = True
                    config.continually_learn.checkpoint_dir = str(root / "full-checkpoints")
                    initial = deepcopy(asdict(config))
                    full, observed = self.run_hybrid(config)
                    complete = load_task_checkpoint(root / "full-checkpoints")
                    first = load_task_checkpoint(root / "full-checkpoints" / "task-0000")
                    before_state = complete.experiment_state["semantic_consolidation_state"]
                    first_state = first.experiment_state["semantic_consolidation_state"]
                    records = before_state["records"]
                    self.assertIsNone(records[0]["generated_replay_source"])
                    self.assertIsNone(before_state["pending_replay"])
                    source = records[1]["generated_replay_source"]
                    self.assertEqual(source["timing"], timing)
                    self.assertEqual(source["target_task_index"], 1)
                    self.assertEqual(source["class_ids"], [0, 1])
                    self.assertEqual(source["images"]["shape"], [4, 32, 32, 3])
                    self.assertNotIn("generated_replay_for_next", records[1])
                    # Immediate samples use the just-fitted task-two student, not the preceding teacher.
                    if timing == "after_joint_training":
                        self.assertEqual(source["source_task_index"], 1)
                        self.assertEqual(source["source_network_sha256"], observed[1]["network_before_sha256"])
                        self.assertIsNone(first_state["pending_replay"])
                        self.assertNotIn("generated_replay_for_next", records[0])
                        del full
                        self.tearDown()
                        continue
                    self.assertEqual(source["source_task_index"], 0)
                    self.assertEqual(source["source_network_sha256"], observed[0]["network_after_sha256"])
                    self.assertEqual(source, records[0]["generated_replay_for_next"])
                    self.assertEqual(source, first_state["pending_replay"]["generation"])
                    self.assertEqual(len(first_state["pending_replay"]["images"]), 4)
                    # Corrupted delayed rows must fail identity validation before bank or optimizer allocation.
                    fresh = HybridTMCL(full["generative_model"], [[0, 1], [2, 3]], 
                                       config.semantic_consolidation, dataset_seed=953, seed=953)
                    corrupted = deepcopy(first_state)
                    corrupted["pending_replay"]["images"][0, 0, 0, 0] += 1
                    with self.assertRaisesRegex(ValueError, "pending replay bytes"):
                        fresh.prepare_restore(corrupted)
                    self.assertFalse(fresh.trainer._in_progress)
                    self.assertEqual(fresh.trainer.adapter.bank.classes, [])
                    tensors = _checkpoint_tensors(complete.task_dir)
                    expected_matrix = np.asarray(full["validation_accuracy_matrix"]).copy()
                    del full, fresh
                    self.tearDown()
                    resumed_config = Config(**deepcopy(initial))
                    resumed_config.training.results_path = str(root / "resumed")
                    resumed_config.continually_learn.checkpoint_dir = str(root / "resumed-checkpoints")
                    resumed_config.continually_learn.resume_from = str(first.task_dir)
                    resumed, resumed_observed = self.run_hybrid(resumed_config)
                    self.assertEqual(len(resumed_observed), 1)
                    after = load_task_checkpoint(root / "resumed-checkpoints")
                    after_state = after.experiment_state["semantic_consolidation_state"]
                    self.assertIsNone(after_state["pending_replay"])
                    self.assertEqual(fingerprint_state(after.rng_state), fingerprint_state(complete.rng_state))
                    actual_tensors = _checkpoint_tensors(after.task_dir)
                    self.assertEqual(set(actual_tensors), set(tensors))
                    for name in tensors:
                        np.testing.assert_array_equal(actual_tensors[name], tensors[name], err_msg=name)
                    np.testing.assert_array_equal(resumed["validation_accuracy_matrix"], expected_matrix)
                    for expected, actual in zip(records, after_state["records"]):
                        self.assertEqual(expected["input_sha256"], actual["input_sha256"])
                        self.assertEqual(expected["generated_replay_source"], actual["generated_replay_source"])
                    del resumed
                    self.tearDown()
