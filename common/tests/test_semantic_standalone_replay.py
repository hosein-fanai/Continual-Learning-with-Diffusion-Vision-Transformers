"""Standalone replay routing, primary joint losses and exact task-boundary recovery.

Native tiny DiT sessions and frozen kNN readouts execute on synthetic CIFAR rows.
A deterministic pixel-space sampler isolates generator identity, label remapping
and preprocessing; pretrained artifact restoration has its own native tests.
"""

from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import gc
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.config import Config
from common.recovery import fingerprint_state, load_task_checkpoint
from common.tests.test_config_experiments_semantic import _checkpoint_tensors, _pixels, _semantic_config
from common.trainer import main
from semantic_consolidation.tmcl import TMCLTrainer


class _ReplayGenerator:
    """Produce deterministic raw pixels while exposing the pretrained protocol identity."""

    def __init__(self, path: str, calls: list[dict[str, object]], identity: str) -> None:
        """Bind one declared artifact identity without training or constructing another model."""

        self.dataset_name = "cifar10"
        self.class_ids = [0, 1, 2, 3]
        self.image_shape = (32, 32, 3)
        self.identity = {"config_path": path, "config_sha256": "config-a", "weights_sha256": identity}
        self.calls = calls

    def sample(self, labels: np.ndarray, batch_size: int, seed: int) -> np.ndarray:
        """Return distinguishable class-conditioned raw rows for exact preprocessing checks."""

        images = np.broadcast_to((np.asarray(labels) * 48 + 23)[:, None, None, None], 
                                 (len(labels), *self.image_shape)).astype("float32").copy()
        self.calls.append({"labels": np.asarray(labels).copy(), "batch_size": batch_size, 
                           "seed": seed, "images": images.copy()})
        return images


class StandaloneSemanticReplayTests(unittest.TestCase):
    """Exercise the public standalone route with real TMCL updates and saved boundaries."""

    def tearDown(self) -> None:
        """Release independent bounded models without retaining global Keras state."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")
        gc.collect()

    def _config(self, version: str, root: Path) -> Config:
        """Select the synthetic two-task recipe with explicit generated and joint consolidation."""

        config = _semantic_config(version, root, "standalone")
        config.model.kwargs["seed"] = 953
        config.model.wrapper_kwargs["seed"] = 953
        config.semantic_consolidation.settings.update({
            "seed": 953, "consolidation_use_generated_replay": True, "consolidation_joint_loss_weight": .1
        })
        config.semantic_consolidation.pretrained_generator_config = str(root / "generator.yaml")
        config.continually_learn.replay_budget_mode = "fixed_total"
        config.continually_learn.replay_old_examples = 4
        config.continually_learn.checkpoint_dir = str(root / "checkpoints")
        return config

    def _run(self, config: Config, generated: list[dict[str, object]], observed: list[dict[str, object]], 
             identity: str = "weights-a", stop_after_first: bool = False) -> dict:
        """Intercept only the sampler and observe actual complete TMCL sessions."""

        original = TMCLTrainer.run_session

        def generator(path: str, verbose: bool) -> _ReplayGenerator:
            """Reconstruct the same immutable pretrained identity during a resumed run."""

            self.assertEqual(verbose, bool(config.training.verbose))
            return _ReplayGenerator(path, generated, identity)

        def run_session(trainer: TMCLTrainer, current_images: np.ndarray, labelled_images: np.ndarray, 
                        labelled_labels: np.ndarray, generated_images: np.ndarray | None = None, 
                        joint_images: np.ndarray | None = None, joint_labels: np.ndarray | None = None, 
                        verbose: int | str = 0) -> dict[str, object]:
            """Retain native training, but permit interruption at an already saved first boundary."""

            # Interrupt before task two changes any student state or replaces a completed boundary.
            if stop_after_first and trainer.records:
                raise RuntimeError("Intentional standalone interruption after task one.")
            observed.append({
                "current": np.asarray(current_images).copy(), "labelled": np.asarray(labelled_images).copy(), 
                "generated": None if generated_images is None else np.asarray(generated_images).copy(), 
                "joint": None if joint_images is None else np.asarray(joint_images).copy(), 
                "joint_labels": None if joint_labels is None else np.asarray(joint_labels).copy()
            })
            result = original(
                trainer, current_images, labelled_images, labelled_labels, generated_images=generated_images, 
                joint_images=joint_images, joint_labels=joint_labels, verbose=verbose
            )
            self.assertEqual(int(trainer.adapter.wrapper.optimizer.iterations.numpy()), 0)
            return result

        with ExitStack() as stack:
            stack.enter_context(patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels))
            stack.enter_context(patch("semantic_consolidation.generative_replay.PretrainedReplayGenerator", side_effect=generator))
            stack.enter_context(patch.object(TMCLTrainer, "run_session", new=run_session))
            stack.enter_context(redirect_stdout(io.StringIO()))
            return main(config)

    def test_both_wrappers_map_old_labels_preprocess_once_and_use_full_joint_cohorts(self) -> None:
        """Replay reaches only later consolidation while current and joint budgets remain explicit."""

        with tempfile.TemporaryDirectory() as directory:
            for version in ("v1", "v2"):
                with self.subTest(version=version):
                    config = self._config(version, Path(directory) / version)
                    generated = []
                    observed = []
                    result = self._run(config, generated, observed)
                    evidence = result["evaluations"]["tmcl"]
                    records = evidence["sessions"]
                    self.assertEqual(len(generated), 1)
                    self.assertEqual(set(generated[0]["labels"].tolist()), {2, 0})
                    self.assertEqual(len(generated[0]["labels"]), 4)
                    self.assertEqual(generated[0]["batch_size"], 4)
                    self.assertIsNone(observed[0]["generated"])
                    np.testing.assert_array_equal(observed[1]["generated"], generated[0]["images"] / 127.5 - 1.)
                    for index, entry in enumerate(observed):
                        current_count = len(entry["current"])
                        self.assertGreater(current_count, len(entry["labelled"]))
                        np.testing.assert_array_equal(entry["joint"][:current_count], entry["current"])
                        self.assertEqual(len(entry["joint_labels"]), len(entry["joint"]))
                        self.assertEqual(set(entry["joint_labels"][:current_count].tolist()), {2 * index, 2 * index + 1})
                        self.assertEqual(records[index]["steps_per_epoch"], (current_count + 3) // 4)
                        self.assertEqual(records[index]["consolidation"]["updates"], records[index]["steps_per_epoch"])
                        self.assertEqual(records[index]["joint_examples"], current_count + (4 if index else 0))
                    np.testing.assert_array_equal(observed[1]["joint"][-4:], observed[1]["generated"])
                    mapping = {label: index for index, label in enumerate(evidence["class_order"])}
                    np.testing.assert_array_equal(observed[1]["joint_labels"][-4:], [mapping[label] for label in generated[0]["labels"]])
                    self.assertFalse(records[0]["image_replay"])
                    self.assertTrue(records[1]["image_replay"])
                    self.assertTrue(evidence["representation_image_replay"])
                    self.assertFalse(evidence["ordinary_joint_fitting_executed"])
                    self.assertFalse(evidence["official_test_evaluated"])
                    checkpoint = load_task_checkpoint(evidence["checkpoint_paths"][-1])
                    self.assertEqual(checkpoint.state["records"][1]["input_sha256"], records[1]["input_sha256"])
                    manifest = json.loads((Path(config.continually_learn.checkpoint_dir) / "experiment.json").read_text(encoding="utf-8"))
                    self.assertEqual(fingerprint_state(manifest), fingerprint_state(evidence["manifest"]))
                    self.assertEqual(manifest["generated_replay"]["generator"]["weights_sha256"], "weights-a")
                    self.assertEqual(manifest["generated_replay"]["old_examples"], 4)
                    self.tearDown()

    def test_resume_regenerates_identical_pool_and_rejects_changed_artifact_or_budget(self) -> None:
        """A saved first boundary reproduces task two and authenticates generator recipe identity."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full_config = self._config("v1", root / "full")
            full_generated = []
            full = self._run(full_config, full_generated, [])
            full_details = full["evaluations"]["tmcl"]
            expected_tensors = _checkpoint_tensors(Path(full_details["checkpoint_paths"][-1]))
            partial_config = self._config("v1", root / "partial")
            # Artifact paths are part of identity, so the paired comparison uses one shared generator descriptor.
            partial_config.semantic_consolidation.pretrained_generator_config = full_config.semantic_consolidation.pretrained_generator_config
            initial = deepcopy(asdict(partial_config))
            with self.assertRaisesRegex(RuntimeError, "Intentional standalone interruption"):
                self._run(partial_config, [], [], stop_after_first=True)
            first = Path(partial_config.continually_learn.checkpoint_dir) / "task-0000"
            self.assertTrue(first.is_dir())
            self.assertFalse((first.parent / "task-0001").exists())
            for changed_identity, changed_budget in (("weights-b", 4), ("weights-a", 6)):
                altered = Config(**deepcopy(initial))
                altered.continually_learn.resume_from = str(first)
                altered.continually_learn.replay_old_examples = changed_budget
                generated = []
                observed = []
                with self.subTest(identity=changed_identity, budget=changed_budget), self.assertRaisesRegex(ValueError, "resume changed"):
                    self._run(altered, generated, observed, identity=changed_identity)
                self.assertEqual(generated, [])
                self.assertEqual(observed, [])
            resumed_config = Config(**deepcopy(initial))
            resumed_config.continually_learn.resume_from = str(first)
            resumed_generated = []
            observed = []
            resumed = self._run(resumed_config, resumed_generated, observed)
            actual = resumed["evaluations"]["tmcl"]
            self.assertEqual(len(observed), 1)
            np.testing.assert_array_equal(resumed_generated[0]["labels"], full_generated[0]["labels"])
            np.testing.assert_array_equal(resumed_generated[0]["images"], full_generated[0]["images"])
            self.assertEqual(resumed_generated[0]["seed"], full_generated[0]["seed"])
            self.assertEqual(actual["sessions"][1]["input_sha256"], full_details["sessions"][1]["input_sha256"])
            self.assertEqual(actual["sessions"][1]["consolidation"]["trace"], full_details["sessions"][1]["consolidation"]["trace"])
            actual_tensors = _checkpoint_tensors(Path(actual["checkpoint_paths"][-1]))
            self.assertEqual(set(actual_tensors), set(expected_tensors))
            for name in actual_tensors:
                np.testing.assert_array_equal(actual_tensors[name], expected_tensors[name], err_msg=name)
            np.testing.assert_array_equal(actual["accuracy_matrix"], full_details["accuracy_matrix"])


# Direct invocation uses the same independent-process unittest contract as discovery.
if __name__ == "__main__":
    unittest.main()
