"""Verify reconstruction comparisons, gradients, phase selection and short batches."""

import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.metrics import ConditionalLabelConsistency, FID, GenerativePrecisionRecall, KID, TSTR
from diffusion.metrics.image_metrics import minibatch_fid, minibatch_kid
from diffusion.metrics.reconstruction_image_metrics import ReconstructionImageMetrics


class ReconstructionImageMetricTests(unittest.TestCase):
    """Compare stateless batch reports against the public metrics and independent gradients."""

    def test_feature_scores_match_common_metrics_inside_tf_function(self) -> None:
        """One paired minibatch matches standalone population metrics for the same matrices."""

        real = tf.constant([[1., 0.], [1., 3.], [0., 4.], [-1., 1.], [2., 2.], [0., -3.]])
        reconstructed = tf.constant([[0., 1.], [-2., 3.], [0., 2.], [0., 9.], [2., 1.], [3., 0.]])
        names = ["fid", "kid", "precision", "recall"]
        with patch("diffusion.metrics.reconstruction_image_metrics._load_evaluation_model", return_value=tf.keras.layers.Activation("linear")):
            evaluator = ReconstructionImageMetrics(names, feature_extractor_path="identity.keras")

        @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float32), tf.TensorSpec([None, 2], tf.float32)])
        def score(left: tf.Tensor, right: tf.Tensor) -> dict[str, tuple[tf.Tensor, tf.Tensor]]:
            """Use one dynamic graph for complete, singleton and empty batches."""

            return evaluator.compute(left, right, tf.zeros([tf.shape(left)[0]], tf.int32), names)

        fid = FID(feature_dim=2)
        kid = KID(feature_dim=2, max_samples=6)
        manifold = GenerativePrecisionRecall(feature_dim=2, max_samples=6)
        for metric in (fid, kid, manifold):
            metric.update_state(real, reconstructed)
        expected = {"fid": fid.result(), "kid": kid.result(), **manifold.result()}
        full = score(real, reconstructed)
        for name in names:
            self.assertAlmostEqual(float(full[name][0]), float(expected[name]), delta=2e-5)
            self.assertEqual(float(full[name][1]), 6.)
        for short in (0, 1, 2, 3):
            result = score(real[:short], reconstructed[:short])
            for name in names:
                minimum = 2 if name in ("fid", "kid") else 4
                self.assertEqual(float(result[name][1]), short if short >= minimum else 0.)
                if short < minimum:  # Undefined estimates must contribute neither loss nor tracker weight.
                    self.assertEqual(float(result[name][0]), 0.)

    def test_fid_gradient_matches_closed_form_with_repeated_and_zero_singular_values(self) -> None:
        """Scaling centered isotropic-in-plane samples gives an analytic singular-covariance FID."""

        real = tf.constant([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]], tf.float64)
        scale = tf.Variable(1.4, dtype=tf.float64)
        translation = tf.constant([1., -2., 0.5], tf.float64)

        @tf.function
        def distance(factor: tf.Tensor) -> tf.Tensor:
            """Scale one population on a rank-two plane and translate its mean."""

            return minibatch_fid(real, real * factor + translation)

        with tf.GradientTape() as tape:
            value = distance(scale)
        gradient = tape.gradient(value, scale)
        expected = 5.25 + (float(scale) - 1.) ** 2 * 4. / 3.
        self.assertAlmostEqual(float(value), expected, places=10)
        self.assertAlmostEqual(float(gradient), 2. * (float(scale) - 1.) * 4. / 3., places=9)
        step = tf.constant(1e-5, tf.float64)
        numerical = (distance(scale + step) - distance(scale - step)) / (2. * step)
        self.assertAlmostEqual(float(gradient), float(numerical), places=8)
        collapsed = tf.Variable(tf.zeros_like(real))
        with tf.GradientTape() as tape:
            value = minibatch_fid(real, collapsed)
        np.testing.assert_array_equal(tape.gradient(value, collapsed), tf.zeros_like(real))

    def test_kid_gradient_matches_a_directional_finite_difference(self) -> None:
        """Cross-kernel terms remain differentiable into the reconstructed features."""

        real = tf.constant([[1., 2.], [1., 2.], [3., 0.]], tf.float64)
        generated = tf.Variable([[0., 1.], [2., -1.], [1., 2.]], dtype=tf.float64)
        direction = tf.constant([[1., 2.], [-1., 0.], [0.5, 0.1]], tf.float64)
        with tf.GradientTape() as tape:
            value = minibatch_kid(real, generated)
        gradient = tape.gradient(value, generated)
        step = tf.constant(1e-6, tf.float64)
        numerical = (minibatch_kid(real, generated + step * direction) - minibatch_kid(real, generated - step * direction)) / (2. * step)
        self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(gradient))))
        self.assertAlmostEqual(float(tf.reduce_sum(gradient * direction)), float(numerical), places=6)
        self.assertLess(float(minibatch_kid(real, real)), 0.)

    def test_agreement_and_tstr_use_respective_frozen_classifiers_and_image_populations(self) -> None:
        """Conditional scores use reconstructed rows; TSTR uses real rows and its own weights."""

        consistency = tf.keras.Sequential([tf.keras.Input(shape=tuple([2])), tf.keras.layers.Activation("linear")])
        tstr = tf.keras.Sequential([
            tf.keras.Input(shape=tuple([2])), tf.keras.layers.Dense(2, use_bias=False, kernel_initializer="zeros")
        ])
        tstr.set_weights([np.array([[0., 1.], [1., 0.]], dtype=np.float32)])
        paths = {"labels.keras": consistency, "synthetic-only.keras": tstr}
        names = ["conditional_label_consistency", "tstr"]
        with patch("diffusion.metrics.reconstruction_image_metrics._load_evaluation_model", side_effect=paths.__getitem__) as load:
            evaluator = ReconstructionImageMetrics(names, classifier_path="labels.keras", tstr_classifier_path="synthetic-only.keras")
        self.assertEqual(load.call_count, 2)
        self.assertFalse(consistency.trainable)
        self.assertFalse(tstr.trainable)
        y = tf.constant([0, 1, 0, 1])
        real = tf.constant([[0., 1.], [1., 0.], [0., 1.], [1., 0.]])
        generated = tf.constant([[1., 0.], [0., 1.], [1., 0.], [1., 0.]])
        with patch.object(tstr, "fit", side_effect=AssertionError("TSTR must not fit on validation")):
            result = evaluator.compute(real, generated, y, names)
        for key, reference, scores, expected in (
            ("conditional_label_consistency", ConditionalLabelConsistency(), consistency(generated), 0.75), 
            ("tstr", TSTR(), tstr(real), 1.)
        ):
            reference.update_state(y, scores)
            self.assertEqual(float(result[key][0]), expected)
            self.assertEqual(float(result[key][0]), float(reference.result()))
            self.assertEqual(float(result[key][1]), 4.)
        with patch.object(tstr, "call", side_effect=AssertionError("Unselected TSTR classifier was run")):
            self.assertEqual(set(evaluator.compute(real, generated, y, names[:1])), {names[0]})
