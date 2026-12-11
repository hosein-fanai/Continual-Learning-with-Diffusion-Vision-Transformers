"""Verify that trained CNN and DNN artifacts can score replay in loader pixel units."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from common.replay_evaluation import GeneratedReplayEvaluator
from common.utils import create_feature_extractor, create_pretrained_network


class PretrainedNetworkTests(unittest.TestCase):
    """Fit tiny independent classifiers and compare their exported representations."""

    def test_cnn_artifacts_work_with_the_replay_evaluator(self) -> None:
        """Score the same raw grayscale images through both public replay model paths."""

        images = np.random.default_rng(16).integers(0, 256, size=(12, 8, 8), dtype=np.uint8)
        labels = np.tile([0, 1, 2], 4)
        history = tf.keras.callbacks.History()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "classifier.keras"
            features_path = Path(directory) / "features.keras"
            saved = create_pretrained_network(
                images[:6], labels[:6], path, 3, network_type="CNN", epochs=1, batch_size=4, 
                validation_data=(images[6:], labels[6:]), model_kwargs={"architecture_kwargs": {
                    "conv_filters": [5], "conv_depths": [1], "first_kernel_size": 3, "global_pooling": "avg"
                }}, fit_kwargs={"callbacks": [history]}, input_scale=1 / 255, shuffle_buffer=10_000, verbose=0, seed=18
            )
            self.assertEqual(saved, path)
            self.assertEqual(len(history.history["val_loss"]), 1)
            self.assertEqual(create_feature_extractor(path, features_path), features_path)
            classifier = tf.keras.models.load_model(path)
            self.assertEqual(int(classifier.optimizer.iterations), 2)
            extractor = tf.keras.models.load_model(features_path, compile=False)
            real = images[6:]
            self.assertFalse(extractor.trainable)
            scale = next(layer for layer in classifier.layers if isinstance(layer, tf.keras.layers.Rescaling))
            scaled = tf.keras.Model(classifier.inputs[0], scale.output)(real, training=False)
            np.testing.assert_allclose(scaled, real.astype(np.float32) / 255, atol=1e-6)
            pool = next(layer for layer in classifier.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
            pooled = tf.keras.Model(classifier.inputs[0], pool.output)(real, training=False)
            self.assertEqual(pooled.shape, (6, 5))
            np.testing.assert_allclose(extractor(real, training=False), pooled, atol=1e-6)
            expected_labels = np.argmax(classifier(real, training=False), axis=1)
            evaluator = GeneratedReplayEvaluator(
                ["fid", "kid", "precision", "recall", "conditional_label_consistency"], 
                feature_extractor_path=features_path, classifier_path=path
            )
            results = evaluator.evaluate(real[..., None], labels[6:], real, labels[6:], [0, 1, 2], batch_size=3)
            self.assertAlmostEqual(results["fid"], 0., places=5)
            self.assertTrue(np.isfinite(results["kid"]))
            self.assertEqual(results["precision"], 1.)
            self.assertEqual(results["recall"], 1.)
            self.assertAlmostEqual(results["conditional_label_consistency"], np.mean(expected_labels == labels[6:]), places=5)

    def test_dnn_export_preserves_the_trained_hidden_layer(self) -> None:
        """Check dense features and explicit layer selection with one-hot training targets."""

        images = np.arange(48, dtype=np.float32).reshape(8, 2, 3)
        targets = np.eye(2, dtype=np.float32)[np.arange(8) % 2]
        with TemporaryDirectory() as directory:
            classifier_path = Path(directory) / "classifier.keras"
            features_path = Path(directory) / "features.keras"
            create_pretrained_network(
                images, targets, classifier_path, 2, network_type="DNN", epochs=1, batch_size=4, 
                model_kwargs={"architecture_kwargs": {"hidden_dims": [5, 3]}}, 
                input_scale=0.1, input_offset=-1., verbose=0, seed=44
            )
            classifier = tf.keras.models.load_model(classifier_path, compile=False)
            create_feature_extractor(classifier_path, features_path)
            features = tf.keras.models.load_model(features_path, compile=False)(images, training=False)
            hidden = [layer for layer in classifier.layers if isinstance(layer, tf.keras.layers.Dense)]
            expected = tf.keras.Model(classifier.inputs[0], hidden[-2].output)(images, training=False)
            self.assertEqual(features.shape, (8, 3))
            np.testing.assert_allclose(features, expected, atol=1e-6)
            early_path = Path(directory) / "early_features.keras"
            create_feature_extractor(classifier_path, early_path, layer_name=hidden[0].name)
            early = tf.keras.models.load_model(early_path, compile=False)(images, training=False)
            expected_early = tf.keras.Model(classifier.inputs[0], hidden[0].output)(images, training=False)
            np.testing.assert_allclose(early, expected_early, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "different path"):
                create_feature_extractor(classifier_path, classifier_path)
