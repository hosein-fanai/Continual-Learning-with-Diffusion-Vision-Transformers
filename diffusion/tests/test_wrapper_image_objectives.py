"""Exercise opt-in reconstruction losses and held-out probes through the Keras wrapper."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from diffusion import DiffusionModel, DiffusionTransformer


class WrapperImageObjectiveTests(unittest.TestCase):
    """Verify gradient updates, public fit histories, and independently forced validation."""

    def setUp(self) -> None:
        """Create small local feature and classifier artifacts for a two-class fixture."""

        self.addCleanup(tf.keras.backend.clear_session)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.features = str(Path(directory.name) / "features.keras")
        self.classifier = str(Path(directory.name) / "classifier.keras")
        self.images = tf.reshape(tf.range(64, dtype=tf.float32), [4, 4, 4, 1]) * 4.
        self.labels = tf.constant([0, 0, 1, 1])
        image = tf.keras.Input(shape=(4, 4, 1))
        embedding = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Rescaling(1 / 255.)(image))
        tf.keras.Model(image, embedding).save(self.features)
        probe = tf.keras.Model(image, tf.keras.layers.Dense(2, activation="softmax")(embedding))
        probe.compile(optimizer="sgd", loss="sparse_categorical_crossentropy")
        probe.train_on_batch(self.images, self.labels)
        probe.save(self.classifier)

    def model(self, **options: object) -> DiffusionModel:
        """Compile a small denoiser for graph-mode optimization and validation."""

        network = DiffusionTransformer(
            image_size=4, channels=1, patch_size=2, dim=4, depth=1, mha_num_heads=1, 
            vit_block_mlp_ratio=1., num_classes=2, timesteps=8, use_cfg=False, seed=18
        )
        wrapper = DiffusionModel(network, use_ema=False, test_network_name="raw", test_steps=3, seed=19, **options)
        wrapper.compile(optimizer=tf.keras.optimizers.SGD(0.001), loss="mse", jit_compile=False)
        return wrapper

    def test_feature_losses_train_the_denoiser_and_probes_are_validation_only(self) -> None:
        """Fit without a noise objective and check train/validation keys, values and student weights."""

        model = self.model(
            noise_loss_coef=0., fid_loss_coef=0.25, kid_loss_coef=0.005, force_test_image_loss=False, 
            use_test_precision=True, use_test_recall=True, use_test_conditional_label_consistency=True, use_test_tstr=True, 
            image_metric_feature_extractor_path=self.features, image_metric_classifier_path=self.classifier, 
            tstr_classifier_path=self.classifier
        )
        before = model.network.get_weights()
        self.assertFalse(model.supports_jit)
        history = model.fit(self.images, self.labels, validation_data=(self.images, self.labels), 
                            epochs=1, batch_size=4, verbose=0).history
        for prefix in ("", "val_"):
            loss = history[prefix + "loss"][0]
            expected = 0.25 * history[prefix + "fid_loss"][0] + 0.005 * history[prefix + "kid_loss"][0]
            self.assertAlmostEqual(loss, expected, places=5)
            self.assertNotIn(prefix + "image_loss", history)
        for name in ("precision", "recall", "conditional_label_consistency", "tstr"):
            self.assertNotIn(name, history)
            self.assertTrue(0. <= history["val_" + name][0] <= 1.)
        self.assertTrue(any(np.any(old != new) for old, new in zip(before, model.network.get_weights())))
        clone = DiffusionModel.from_config(model.get_config())
        self.assertEqual(clone.get_config()["fid_loss_coef"], 0.25)
        self.assertFalse(clone.force_test_image_loss)
        self.assertTrue(clone.use_test_tstr)
        self.assertEqual(len(clone.get_weights()), len(model.get_weights()))

    def test_forced_feature_scores_handle_short_batches_and_weighted_image_loss(self) -> None:
        """Force FID/KID only in validation, including a singleton tail with no valid feature estimate."""

        model = self.model(image_loss_coef=0.2, force_test_image_loss=False, force_test_fid=True, force_test_kid=True, 
                           image_metric_feature_extractor_path=self.features)
        trained = model.train_on_batch(self.images, self.labels, return_dict=True)
        self.assertIn("image_loss", trained)
        self.assertNotIn("fid_loss", trained)
        self.assertNotIn("kid_loss", trained)
        model.reset_metrics()
        first = model.test_on_batch(self.images[:1], self.labels[:1], return_dict=True)
        self.assertTrue(np.isnan(first["fid_loss"]))
        self.assertTrue(np.isnan(first["kid_loss"]))
        full = model.test_on_batch(self.images, self.labels, return_dict=True)
        for name in ("fid_loss", "kid_loss", "loss", "image_loss"):
            self.assertTrue(np.isfinite(full[name]))

    def test_disabled_feature_metrics_do_not_open_artifacts(self) -> None:
        """The default validation image loss and its opt-out need no auxiliary models."""

        with patch("diffusion.metrics.reconstruction_image_metrics._load_evaluation_model", side_effect=AssertionError):
            for force in (False, True):
                model = self.model(force_test_image_loss=force, image_metric_feature_extractor_path="unused.keras")
                results = model.test_on_batch(self.images, self.labels, return_dict=True)
                self.assertEqual("image_loss" in results, force)
                self.assertNotIn("fid_loss", results)
