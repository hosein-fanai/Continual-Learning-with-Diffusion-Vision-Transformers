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

    def test_builder_tstr_fits_each_cnn_only_on_synthetic_train_and_validation(self) -> None:
        """Fit two fresh CNNs, inspect the synthetic splits, and score their retained weights on real images."""

        generated = np.broadcast_to(np.arange(16, dtype=np.uint8)[:, None, None], (16, 6, 6)).copy()
        labels = np.tile([8, 2], 8)
        real = np.full((4, 6, 6, 1), 255, dtype=np.uint8)
        real_labels = np.array([2, 8, 2, 8])
        options = {
            "model_type": "CNN", "architecture_kwargs": {"conv_filters": [3], "conv_depths": [1], "first_kernel_size": 3}, 
            "compile_args": {"optimizer": {"class_name": "Adam", "config": {"learning_rate": 0.001}}}, 
            "training": {
                "epochs": 4, "batch_size": 4, "validation_split": 0.25, "input_scale": 1 / 255, 
                "shuffle_buffer": 16, "verbose": 0, "seed": 42, 
                "early_stopping": {"monitor": "val_accuracy", "patience": 1, "mode": "max", "min_delta": 2., "restore_best_weights": True}
            }
        }
        evaluator = GeneratedReplayEvaluator(["tstr"], tstr_epochs=1, tstr_model_kwargs=options)
        fit = tf.keras.Model.fit
        models = []

        def replay_rows(dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
            """Read the unique pixel value and remapped label for every generated row."""

            batches = list(dataset.as_numpy_iterator())
            pixels = np.concatenate([x.reshape(len(x), -1)[:, 0] for x, y in batches])
            return pixels, np.concatenate([y for x, y in batches])

        def inspect_fit(model: tf.keras.Model, x: tf.data.Dataset, *args: object, **kwargs: object) -> object:
            """Validate each partition and compare the scoring model with the restored best epoch."""

            models.append(model)
            self.assertEqual(model.output_shape[-1], 2)
            self.assertTrue(any(isinstance(layer, tf.keras.layers.Conv2D) for layer in model.layers))
            self.assertEqual(int(model.optimizer.iterations), 0)
            self.assertEqual(kwargs["epochs"], 4)
            train_pixels, train_labels = replay_rows(x)
            val_pixels, val_labels = replay_rows(kwargs["validation_data"])
            self.assertEqual((len(train_pixels), len(val_pixels)), (12, 4))
            np.testing.assert_array_equal(np.sort(np.r_[train_pixels, val_pixels]), np.arange(16))
            np.testing.assert_array_equal(train_labels, 1 - train_pixels % 2)
            np.testing.assert_array_equal(val_labels, 1 - val_pixels % 2)
            np.testing.assert_array_equal(np.bincount(val_labels), [2, 2])
            history = fit(model, x, *args, **kwargs)
            self.assertEqual(history.epoch, [0, 1])
            self.assertEqual(int(model.optimizer.iterations), 6)
            early = next(callback for callback in kwargs["callbacks"] if isinstance(callback, tf.keras.callbacks.EarlyStopping))
            self.assertEqual(early.best_epoch, 0)
            for actual, best in zip(model.get_weights(), early.best_weights):
                np.testing.assert_array_equal(actual, best)
            return history

        # The next eager TF draw must match the baseline despite fitting and scoring two fresh models.
        tf.random.set_seed(37)
        prefix = tf.random.uniform([4])
        expected = tf.random.uniform([4])
        tf.random.set_seed(37)
        np.testing.assert_array_equal(tf.random.uniform([4]), prefix)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        with patch.object(tf.keras.Model, "fit", autospec=True, side_effect=inspect_fit):
            for _ in range(2):
                self.assertEqual(evaluator.evaluate(generated, labels, real, real_labels, [8, 2], batch_size=3), {"tstr": .5})
        self.assertIsNot(models[0], models[1])
        self.assertEqual(options["compile_args"]["optimizer"]["class_name"], "Adam")
        np.testing.assert_array_equal(tf.random.uniform([4]), expected)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)

    def test_builder_tstr_omits_infeasible_synthetic_validation(self) -> None:
        """A missing stratified holdout gives an unavailable score before allocating the classifier."""

        evaluator = GeneratedReplayEvaluator(["tstr"], tstr_model_kwargs={
            "model_type": "DNN", "training": {"validation_split": 0.25}
        })
        with patch.object(tf.keras.Model, "fit", side_effect=AssertionError("unexpected fit")):
            self.assertEqual(evaluator.evaluate(np.zeros((3, 1)), [2, 2, 8], np.zeros((2, 1)), [2, 8], [2, 8]), {"tstr": None})

    def test_failed_builder_tstr_restores_global_training_streams(self) -> None:
        """A failure after classifier construction preserves the caller's next random draws."""

        evaluator = GeneratedReplayEvaluator(["tstr"], tstr_model_kwargs={"model_type": "DNN", "training": {"seed": 84}})
        x = np.arange(4, dtype=np.float32)[:, None]
        y = np.array([3, 5, 3, 5])
        tf.random.set_seed(71)
        tf.random.uniform([3])
        expected = tf.random.uniform([3])
        tf.random.set_seed(71)
        tf.random.uniform([3])
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        with patch.object(tf.keras.Model, "fit", side_effect=RuntimeError("test fit failure")):
            with self.assertRaisesRegex(RuntimeError, "test fit failure"):
                evaluator.evaluate(x, y, x, y, [3, 5], seed=27)
        np.testing.assert_array_equal(tf.random.uniform([3]), expected)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)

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
