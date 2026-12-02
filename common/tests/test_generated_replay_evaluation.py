"""Exercise the task-boundary replay evaluator with local, deterministic probes."""

import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.replay_evaluation import GeneratedReplayEvaluator, _bounded_population, _inception_inputs, _load_evaluation_model


class GeneratedReplayEvaluationTests(unittest.TestCase):
    """Cover independent metric selection, label remapping and held-out comparisons."""

    def test_feature_metrics_share_custom_embeddings_and_reuse_loaded_weights(self) -> None:
        """A shifted population has a known FID, and identical populations cover each other."""

        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.keras"
            model = tf.keras.Sequential([tf.keras.Input(shape=tuple([1])), tf.keras.layers.Activation("linear")])
            model.save(path)
            real = np.arange(4, dtype=np.float32)[:, None]
            labels = np.array([3, 5, 3, 5])
            evaluator = GeneratedReplayEvaluator(["fid", "kid", "precision", "recall"], feature_extractor_path=path)
            with patch.object(tf.keras.models, "load_model", wraps=tf.keras.models.load_model) as load:
                first = evaluator.evaluate(real + 2., labels, real, labels, [3, 5], batch_size=2)
                second = evaluator.evaluate(real, labels, real, labels, [3, 5], batch_size=1)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(set(first), {"fid", "kid", "precision", "recall"})
            self.assertAlmostEqual(first["fid"], 4.)
            self.assertAlmostEqual(second["fid"], 0.)
            self.assertTrue(np.isfinite(first["kid"]))
            self.assertEqual(second["precision"], 1.)
            self.assertEqual(second["recall"], 1.)

    def test_manifold_directions_have_distinct_minimum_counts(self) -> None:
        """A single query can be scored against four centers in one direction."""

        centers = np.arange(4, dtype=np.float32)[:, None]
        queries = centers[:1]
        evaluator = GeneratedReplayEvaluator(["fid", "kid", "precision", "recall"], feature_extractor_path="identity.keras")
        with patch.object(evaluator, "_features", side_effect=lambda values, mode, size: tf.constant(values)):
            scores = evaluator.evaluate(queries, [4], centers, [4] * 4, [4])
            self.assertEqual(scores, {"fid": None, "kid": None, "precision": 1., "recall": None})
            scores = evaluator.evaluate(centers, [4] * 4, queries, [4], [4])
            self.assertEqual(scores, {"fid": None, "kid": None, "precision": None, "recall": 1.})

    def test_classifier_uses_original_columns_without_reference_or_extractor(self) -> None:
        """Agreement reads the classifier's dataset columns and only requested scores."""

        rows = np.array([[0., 0., 1.], [1., 0., 0.]], dtype=np.float32)
        evaluator = GeneratedReplayEvaluator(["conditional_label_consistency"], classifier_path="identity.keras")
        with patch.object(tf.keras.models, "load_model", return_value=tf.keras.layers.Activation("linear")) as load:
            with patch.object(evaluator, "_features", side_effect=AssertionError("unexpected features")):
                result = evaluator.evaluate(rows, [2, 0], None, None, [2, 0])
        load.assert_called_once_with("identity.keras", compile=False)
        self.assertEqual(result, {"conditional_label_consistency": 1.})

    def test_tstr_fits_sparse_original_classes_and_tests_only_real_rows(self) -> None:
        """Identical real inputs with balanced true labels yield accuracy one half."""

        evaluator = GeneratedReplayEvaluator(["tstr"], tstr_epochs=2)
        x = np.asarray([[-1.], [1.], [-1.], [1.]], dtype=np.float32)
        y = np.array([8, 2, 8, 2])
        with patch.object(evaluator, "_features", side_effect=AssertionError("unexpected features")):
            result = evaluator.evaluate(x, y, x * 0., y, [8, 2], batch_size=3, seed=7)
            self.assertEqual(result, {"tstr": 0.5})
            self.assertEqual(evaluator.evaluate(x[:1], y[:1], x[:1], y[:1], [8]), {"tstr": None})

    def test_empty_or_absent_reference_never_loads_a_feature_network(self) -> None:
        """Missing data carries explicit unavailable values without downloading weights."""

        evaluator = GeneratedReplayEvaluator(["fid", "kid", "precision", "recall", "tstr"])
        x = np.ones((3, 2, 2), dtype=np.float32)
        with patch.object(tf.keras.applications, "InceptionV3", side_effect=AssertionError("unexpected Inception")):
            for real, labels in ((None, None), (x[:0], [])):
                self.assertEqual(evaluator.evaluate(x, [0, 0, 1], real, labels, [0, 1]), dict.fromkeys(evaluator.metric_names))
            self.assertEqual(GeneratedReplayEvaluator([]).evaluate(x, [], None, None, []), {})

    def test_default_inception_preprocessing_is_shared_across_pixel_scales(self) -> None:
        """Raw, unit and signed gray pixels give identical resized RGB inputs."""

        raw = np.array([[[0., 255.], [127.5, 0.]]], dtype=np.float32)
        expected = _inception_inputs(raw, None)
        self.assertEqual(tuple(expected.shape), (1, 299, 299, 3))
        for mode, inputs in (("fixed-min-max", raw / 255.), ("standardize", raw / 127.5 - 1.)):
            np.testing.assert_allclose(_inception_inputs(inputs, mode), expected, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "custom feature extractor"):
            _inception_inputs(raw, "normalize")

    def test_cohort_cap_uses_reproducible_aligned_rows_without_replacement(self) -> None:
        """The bounded rows preserve intended labels and have a private random stream."""

        labels = np.arange(30)
        first_x, first_y = _bounded_population(labels[:, None], labels, labels, 5, seed=17)
        second_x, _ = _bounded_population(labels[:, None], labels, labels, 5, seed=17)
        self.assertEqual(len(np.unique(first_y)), 5)
        np.testing.assert_array_equal(first_x[:, 0], first_y)
        np.testing.assert_array_equal(second_x, first_x)

    def test_inception_weight_loading_preserves_training_rng_even_on_failure(self) -> None:
        """Check model-construction RNG isolation without accessing the weight host."""

        def fail_load(**kwargs: object) -> tf.keras.Model:
            """Consume both global streams before simulating an unavailable snapshot."""

            random.random()
            np.random.random()
            raise OSError("weights unavailable")

        before_python = random.getstate()
        before_numpy = np.random.get_state()
        with patch.object(tf.keras.applications, "InceptionV3", side_effect=fail_load) as load:
            with self.assertRaisesRegex(OSError, "weights unavailable"):
                _load_evaluation_model(None)
        load.assert_called_once_with(include_top=False, weights="imagenet", pooling="avg")
        self.assertEqual(random.getstate(), before_python)
        np.testing.assert_equal(np.random.get_state(), before_numpy)
