"""Verify replay evaluation and export through the public continual-learning loop."""

import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.config import load_config
from common.learner import continually_learn
from common.replay_evaluation import GeneratedReplayEvaluator
from common.tests import test_continual_integration, test_match_current_replay


class ContinualReplayMetricTests(unittest.TestCase):
    """Run two tasks with identifiable candidate images and disjoint real splits."""

    def setUp(self) -> None:
        """Create a fresh classifier template and a temporary output directory."""

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(tf.keras.backend.clear_session)
        self.root = Path(directory.name)
        self.template = self.root / "classifier.h5"
        test_continual_integration.ContinualIntegrationTests._template(self.template)

    @staticmethod
    def _loader(indices: list[int], **kwargs: object) -> tuple[np.ndarray, ...]:
        """Encode split and original class ID in every pixel of each real image."""

        labels = np.repeat(np.asarray(indices, dtype="int32"), 3)
        images = np.broadcast_to(labels[:, None, None, None], (len(labels), 2, 2, 1)).astype("float32")
        return images, labels, images + 100, labels, images + 200, labels

    @staticmethod
    def _sample(generator: object, labels: np.ndarray, batch_size: int, **kwargs: object) -> np.ndarray:
        """Encode the dense conditioning label and a fixed contrast in generated images."""

        pattern = np.array([0, 100, 0, 100], dtype="float32").reshape(1, 2, 2, 1)
        return pattern + 10 * np.asarray(labels, dtype="float32")[:, None, None, None]

    def _run(self, **overrides: object) -> dict:
        """Exercise scheduling, replay selection and reporting without fitting model weights."""

        options = test_match_current_replay.MatchCurrentReplayTests._arguments(self.template)
        options.update(
            class_order=[7, 2, 9], task_groups=[[7, 2], [9]], load_dataset_fn=self._loader, 
            replay_candidate_multiplier=2, replay_selection="uniform", show_network_summary=False
        )
        options.update(overrides)
        with patch("common.trainer.train_model", return_value={}), patch("common.trainer.report", return_value={}), \
                patch("common.learner._sample_diffusion_replay", side_effect=self._sample):
            return continually_learn(**options)

    def test_quiet_selection_scores_original_ids_before_selection_and_exports_metrics(self) -> None:
        """Evaluate the preselection pool against old validation classes, then export its scores."""

        destination = self.root / "reports" / "replay.csv"
        with patch.object(GeneratedReplayEvaluator, "evaluate", autospec=True, return_value={"fid": 1.25}) as evaluate:
            details = self._run(
                replay_mean_image_std=True, replay_mean_pixel_std=False, replay_fid=True, 
                replay_metric_max_samples=5, replay_metrics_csv_path=str(destination), verbose=0
            )
        evaluate.assert_called_once()
        evaluator, generated, generated_y, real, real_y, classes = evaluate.call_args.args
        self.assertEqual(set(evaluator.metric_names), {"fid"})
        self.assertEqual(evaluator.max_samples, 5)
        self.assertEqual(list(classes), [7, 2])
        self.assertCountEqual(generated_y, [7] * 6 + [2] * 6)
        np.testing.assert_array_equal(generated[:, 0, 0, 0], np.where(generated_y == 7, 0, 10))
        self.assertCountEqual(real_y, [7] * 3 + [2] * 3)
        np.testing.assert_array_equal(real[:, 0, 0, 0], 100 + real_y)
        first, second = details["task_replay_metrics"]
        self.assertEqual(first, {})
        self.assertEqual(details["task_resource_metrics"][1]["replay"]["selected_count"], 6)
        self.assertEqual(second["sample_count"], 12)
        self.assertEqual(second["evaluated_candidate_count"], 5)
        self.assertEqual(second["evaluated_real_count"], 5)
        self.assertEqual(second["reference_split"], "validation")
        self.assertAlmostEqual(second["mean_image_std"], 50 / 255)
        self.assertEqual(second["fid"], 1.25)
        for disabled in ("mean_pixel_std", "within_class_pixel_std", "kid", "precision", "recall", "conditional_label_consistency", "tstr"):
            self.assertNotIn(disabled, second)
        self.assertEqual(Path(details["replay_metrics_csv_path"]), destination)
        with destination.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["task_index"] for row in rows], ["0", "1"])
        self.assertEqual(rows[0]["fid"], "")
        self.assertAlmostEqual(float(rows[1]["mean_image_std"]), second["mean_image_std"])
        self.assertEqual(float(rows[1]["fid"]), second["fid"])
        self.assertNotIn("kid", rows[1])

    def test_tstr_model_and_training_settings_reach_evaluator_and_recovery(self) -> None:
        """Pass the fresh-probe recipe through the public runner and distinguish it in task checkpoints."""

        recipe = {"model_type": "DNN", "architecture_kwargs": {"hidden_dims": [8]}, "training": {"epochs": 1}}
        with patch.object(GeneratedReplayEvaluator, "evaluate", autospec=True, return_value={"tstr": 0.5}) as score:
            details = self._run(replay_tstr=True, replay_tstr_model_kwargs=recipe)
            evaluator = score.call_args.args[0]
            self.assertEqual(evaluator.tstr_epochs, 1)
            self.assertEqual(details["task_replay_metrics"][1]["tstr"], 0.5)
            descriptor = details["run_descriptor"]["replay"]["candidate_metrics"]
            self.assertEqual(descriptor["tstr_model_kwargs"], recipe)
            self.assertNotIn("tstr_epochs", descriptor)
            legacy = self._run(replay_tstr=True)["run_descriptor"]["replay"]["candidate_metrics"]
        self.assertNotIn("tstr_model_kwargs", legacy)
        self.assertEqual(legacy["tstr_epochs"], 10)

    def test_test_reference_in_legacy_phase(self) -> None:
        """Use held-out test pixels from the same old classes when the protocol permits them."""

        with patch.object(GeneratedReplayEvaluator, "evaluate", autospec=True, return_value={"kid": 0.125}) as evaluate:
            details = self._run(replay_kid=True, experiment_phase="legacy")
        evaluate.assert_called_once()
        evaluator, _, _, real, labels, _ = evaluate.call_args.args
        self.assertEqual(set(evaluator.metric_names), {"kid"})
        self.assertCountEqual(labels, [7] * 3 + [2] * 3)
        np.testing.assert_array_equal(real[:, 0, 0, 0], 200 + labels)
        self.assertEqual(details["task_replay_metrics"][1]["reference_split"], "test")

    def test_verbose_defaults_only_measure_contrast_in_api_and_yaml(self) -> None:
        """A recipe omitting the flags and a direct verbose run both skip expensive metrics."""

        recipe = self.root / "settings.yaml"
        recipe.write_text("training:\n  task: continual\n  verbose: 1\n", encoding="utf-8")
        controls = load_config(recipe).continually_learn
        self.assertIsNone(controls.replay_mean_image_std)
        expensive = (
            "mean_pixel_std", "within_class_pixel_std", "fid", "kid", 
            "precision", "recall", "conditional_label_consistency", "tstr"
        )
        for metric in expensive:
            self.assertIs(getattr(controls, f"replay_{metric}"), False)
        with patch("common.replay_diagnostics._merge_chunk_moments") as expensive_variation, \
                patch("common.learner.GeneratedReplayEvaluator") as evaluator, redirect_stdout(io.StringIO()) as output:
            details = self._run(verbose=1)
        expensive_variation.assert_not_called()
        evaluator.assert_not_called()
        metrics = details["task_replay_metrics"][1]
        self.assertAlmostEqual(metrics["mean_image_std"], 50 / 255)
        self.assertIn("mean_image_std", output.getvalue())
        for metric in expensive:
            self.assertNotIn(metric, metrics)
            self.assertNotRegex(output.getvalue(), rf"(?m)^\s+{metric}\s+")

    def test_saved_models_score_kernel_distance_and_original_class_agreement(self) -> None:
        """Use real Keras inference models and check the returned numbers on known populations."""

        extractor = tf.keras.Sequential([
            tf.keras.Input(shape=(2, 2, 1)), tf.keras.layers.Rescaling(0.01), tf.keras.layers.GlobalAveragePooling2D()
        ])
        feature_path = self.root / "features.keras"
        extractor.save(feature_path)
        classifier = tf.keras.Sequential([
            tf.keras.Input(shape=(2, 2, 1)), tf.keras.layers.Flatten(), tf.keras.layers.Dense(10)
        ])
        weights = np.zeros((4, 10), dtype="float32")
        bias = np.zeros(10, dtype="float32")
        weights[0, 2] = 1.
        bias[7] = 5.
        classifier.layers[-1].set_weights([weights, bias])
        classifier_path = self.root / "classifier.keras"
        classifier.save(classifier_path)
        with patch("tensorflow.keras.applications.InceptionV3", side_effect=AssertionError("Unexpected default extractor")):
            details = self._run(
                replay_kid=True, replay_conditional_label_consistency=True, 
                replay_metric_feature_extractor_path=str(feature_path), replay_metric_classifier_path=str(classifier_path)
            )
        metrics = details["task_replay_metrics"][1]
        self.assertEqual(metrics["conditional_label_consistency"], 1.)
        real = np.repeat([1.07, 1.02], 3)
        generated = np.repeat([0.5, 0.6], 6)
        real_kernel = (1. + np.outer(real, real)) ** 3
        generated_kernel = (1. + np.outer(generated, generated)) ** 3
        cross_kernel = (1. + np.outer(real, generated)) ** 3
        expected = (
            real_kernel[~np.eye(len(real), dtype=bool)].mean()
            + generated_kernel[~np.eye(len(generated), dtype=bool)].mean()
            - 2. * cross_kernel.mean()
        )
        self.assertAlmostEqual(metrics["kid"], expected, places=5)

    def test_explicit_false_skips_computation_in_verbose_runs(self) -> None:
        """Disabling all metrics overrides verbose defaults without suppressing task progress."""

        with patch("common.learner.generated_sample_variation") as variation, \
                patch("common.learner.GeneratedReplayEvaluator") as evaluator, redirect_stdout(io.StringIO()) as output:
            details = self._run(
                replay_mean_image_std=False, replay_mean_pixel_std=False, replay_within_class_pixel_std=False, verbose=1
            )
        variation.assert_not_called()
        evaluator.assert_not_called()
        self.assertEqual(details["task_replay_metrics"], [{}, {}])
        self.assertIn("Task 2 complete", output.getvalue())

