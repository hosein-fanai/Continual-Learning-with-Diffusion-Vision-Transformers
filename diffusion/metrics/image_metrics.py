"""Stateless minibatch comparisons of real images and their one-step reconstructions."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from common.metrics.conditional_label_consistency import classifier_accuracy_inputs
from common.metrics.generative_precision_recall import squared_feature_distances
from common.metrics.kid import cubic_kernel


def _nuclear_norm(matrix: tf.Tensor) -> tf.Tensor:
    """Return the nuclear norm with a finite minimum-norm subgradient at rank loss."""

    singular, left, right = tf.linalg.svd(tf.stop_gradient(matrix), full_matrices=False)
    tolerance = tf.cast(np.finfo(matrix.dtype.as_numpy_dtype).eps, matrix.dtype) * tf.cast(
        tf.reduce_max(tf.shape(matrix)), matrix.dtype
    ) * tf.reduce_max(singular)
    polar = tf.matmul(left * tf.cast(singular > tolerance, matrix.dtype)[None, :], right, transpose_b=True)
    # The detached SVD supplies the exact forward norm and its chosen polar subgradient.
    # Differentiating singular vectors themselves is undefined at repeated/zero singular values.
    return tf.reduce_sum(singular) + tf.reduce_sum((matrix - tf.stop_gradient(matrix)) * polar)


def minibatch_fid(real: tf.Tensor, reconstructed: tf.Tensor) -> tf.Tensor:
    """Squared Gaussian Fréchet distance for two feature matrices with n >= 2 rows.

    For centered covariance factors A and B the Bures trace term is the
    nuclear norm of A B-transpose. This works even for singular covariances
    and factors an n-by-n matrix when feature width greatly exceeds batch size.
    """

    real = tf.cast(real, tf.float64)
    reconstructed = tf.cast(reconstructed, tf.float64)
    real_mean = tf.reduce_mean(real, axis=0)
    reconstructed_mean = tf.reduce_mean(reconstructed, axis=0)
    real_factor = (real - real_mean) * tf.math.rsqrt(tf.cast(tf.shape(real)[0] - 1, tf.float64))
    reconstructed_factor = (reconstructed - reconstructed_mean) * tf.math.rsqrt(
        tf.cast(tf.shape(reconstructed)[0] - 1, tf.float64)
    )
    cross = tf.matmul(real_factor, reconstructed_factor, transpose_b=True)
    distance = tf.reduce_sum(tf.square(real_mean - reconstructed_mean)) + tf.reduce_sum(tf.square(real_factor))
    distance += tf.reduce_sum(tf.square(reconstructed_factor)) - 2. * _nuclear_norm(cross)
    return tf.maximum(distance, 0.)


def minibatch_kid(real: tf.Tensor, reconstructed: tf.Tensor) -> tf.Tensor:
    """Apply the standard finite-sample KID formula to one minibatch.

    Within-population self pairs are excluded; all cross pairs contribute.
    Unbiasedness for marginal MMD² assumes independent feature populations.
    A reconstruction and its source are dependent, so that guarantee does
    not apply here. Finite negative values are retained.
    """

    real = tf.cast(real, tf.float64)
    reconstructed = tf.cast(reconstructed, tf.float64)

    def off_diagonal_mean(features: tf.Tensor) -> tf.Tensor:
        """Average all distinct-index kernel pairs in one population."""

        matrix = cubic_kernel(features, features)
        n = tf.cast(tf.shape(features)[0], features.dtype)
        return (tf.reduce_sum(matrix) - tf.linalg.trace(matrix)) / (n * (n - 1.))

    return off_diagonal_mean(real) + off_diagonal_mean(reconstructed) - 2. * tf.reduce_mean(cubic_kernel(real, reconstructed))


def _membership(centers: tf.Tensor, queries_to_centers: tf.Tensor) -> tf.Tensor:
    """Return query coverage by closed third-neighbour balls around the centers."""

    n = tf.shape(centers)[0]
    distances = tf.linalg.set_diag(squared_feature_distances(centers, centers), tf.fill([n], tf.constant(float("inf"), centers.dtype)))
    radii = tf.gather(tf.sort(distances, axis=1), tf.minimum(2, n - 1), axis=1)
    return tf.reduce_mean(tf.cast(tf.reduce_any(queries_to_centers <= radii[None, :], axis=1), tf.float32))


def _accuracy(classifier: tf.keras.Model, images: tf.Tensor, labels: tf.Tensor) -> tf.Tensor:
    """Score classifier columns in the wrapper's unshifted target-label order."""

    labels, scores = classifier_accuracy_inputs(labels, classifier(images, training=False))
    return tf.reduce_mean(tf.cast(tf.equal(tf.argmax(scores, axis=1), labels), tf.float32))
