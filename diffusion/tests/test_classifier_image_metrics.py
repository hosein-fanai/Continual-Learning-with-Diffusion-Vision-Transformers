"""Verify reconstruction metrics on the denoiser rows and phases of V1 and V2."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tensorflow as tf

from common.tests import test_clean_classifier_training as fixtures
from diffusion import DiffusionClassifierV2


class ClassifierImageMetricTests(unittest.TestCase):
    """Run the joint and phase-specific wrapper APIs with a fixed one-dimensional feature."""

    setUp = fixtures.CleanClassifierTrainingTests.setUp
    tearDown = fixtures.CleanClassifierTrainingTests.tearDown
    make_network = fixtures.CleanClassifierTrainingTests.make_network
    make_wrapper = fixtures.CleanClassifierTrainingTests.make_wrapper

    def feature_model_path(self) -> str:
        """Save mean pixel intensity as a frozen Keras feature model for this test."""

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "mean.keras"
        image = tf.keras.Input(shape=(4, 4, 1))
        tf.keras.Model(image, tf.keras.layers.GlobalAveragePooling2D()(image)).save(path)
        return str(path)

    def test_v1_split_updates_weighted_kid_once_on_denoiser_rows(self) -> None:
        """A four-row joint step scores two diffusion rows once and leaves classifier-only batches unscored."""

        model = self.make_wrapper(
            kid_loss_coef=0.1, force_test_image_loss=False, clf_train_batch_fraction=0.5, 
            image_metric_feature_extractor_path=self.feature_model_path(), train_noisified_max_timesteps=2
        )
        inputs = (self.images, self.labels)
        with patch.object(model, "_classifier_batch_mask", return_value=tf.constant([True, False, True, False])), \
        patch.object(model, "forward", wraps=model.forward) as forward:
            results = model.train_step(inputs)
        self.assertEqual(forward.call_count, 1)
        self.assertTrue(bool(tf.math.is_finite(results["kid_loss"])))
        self.assertNotIn("image_loss", results)
        self.assertAlmostEqual(float(results["loss"]), float(results["noise_loss"] + results["classifier_loss"]
                                                             + 0.1 * results["kid_loss"]), places=5)
        tracker = next(metric for metric in model.metrics if metric.name == "kid_loss")
        self.assertEqual(float(tracker.count), 2.)
        with patch.object(model, "_classifier_batch_mask", return_value=tf.constant([True, True, True, True])):
            model.train_step(inputs)
        self.assertEqual(float(tracker.count), 2.)

    def test_validation_force_flags_follow_v1_and_v2_denoiser_phases(self) -> None:
        """Force validation KID with a zero coefficient, then confirm V2 discriminator evaluation skips it."""

        options = dict(
            image_loss_coef=0., force_test_image_loss=False, kid_loss_coef=0., force_test_kid=True, 
            image_metric_feature_extractor_path=self.feature_model_path(), test_noisified_max_timesteps=2
        )
        inputs = (self.images, self.labels)
        v1 = self.make_wrapper(**options)
        self.assertNotIn("kid_loss", v1.train_step(inputs))
        values = v1.test_step(inputs)
        self.assertTrue(bool(tf.math.is_finite(values["kid_loss"])))
        self.assertIn("loss", values)
        self.assertNotIn("image_loss", values)

        v2 = DiffusionClassifierV2(
            network=self.make_network(), mask_by_nulls=False, preprocess_type=None, 
            use_ema=False, test_network_name="raw", scheduler_name="clipped_cosine", test_steps=4, **options
        )
        v2.compile(optimizer="sgd", loss="mse", run_eagerly=True, jit_compile=False)
        for phase in ("generator", "joint"):
            v2.reset_metrics()
            v2._switch_test_part(phase)
            values = v2.test_step(inputs)
            self.assertTrue(bool(tf.math.is_finite(values["kid_loss"])), phase)
            self.assertNotIn("image_loss", values)
            tracker = next(metric for metric in v2.metrics if metric.name == "kid_loss")
            self.assertEqual(float(tracker.count), 4.)
        v2.reset_metrics()
        v2._switch_test_part("discriminator")
        self.assertNotIn("kid_loss", v2.test_step(inputs))
        self.assertEqual(float(tracker.count), 0.)
