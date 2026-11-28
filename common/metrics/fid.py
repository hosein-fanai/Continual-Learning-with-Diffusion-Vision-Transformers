"""Accumulate Fréchet Inception Distance from two populations of embeddings.

FID stores real/generated counts, feature sums and outer-product sums, then
compares their means and unbiased sample covariances. It accepts precomputed
features rather than images; the caller supplies the feature extractor and its
preprocessing. No model weights or datasets are downloaded by this module.

Use fixed Inception-v3 pooled features for the Inception-based score described
by Heusel et al. (2017), arXiv:1706.08500. Other embeddings produce a Fréchet
feature distance whose scale depends on the chosen representation.
"""

from typing import Any

import tensorflow as tf

from common.keras_registry import register_canonical_keras_serializable
from common.metrics._features import as_features, positive_count, unweighted


@register_canonical_keras_serializable()
class FID(tf.keras.metrics.Metric):
    """Compare population means and unbiased sample covariances in feature space.

    ``update_state`` pools sufficient statistics across calls. ``result``
    computes the squared mean difference plus the covariance trace term, using
    each population's ``count - 1`` sample-covariance denominator. This is one
    distance for all accumulated observations, not a mean of batch distances.
    The score is lower when the two fitted Gaussian distributions are closer;
    matching first and second moments can yield zero even when higher-order
    distributional properties differ.

    Attributes:
        feature_dim (int): Positive number of coordinates per feature vector.
        real_count (Keras variable): Scalar real-observation count, stored in
            ``self.dtype`` rather than an integer dtype; initially zero.
        generated_count (Keras variable): Scalar generated-observation count
            in ``self.dtype``; initially zero.
        real_sum (Keras variable): Coordinate sums shaped ``[feature_dim]``
            in ``self.dtype``.
        generated_sum (Keras variable): Generated coordinate sums shaped
            ``[feature_dim]`` in ``self.dtype``.
        real_outer (Keras variable): Sum of real feature outer products,
            shaped ``[feature_dim, feature_dim]`` in ``self.dtype``.
        generated_outer (Keras variable): Sum of generated outer products,
            shaped ``[feature_dim, feature_dim]`` in ``self.dtype``.

    Inputs:
        ``update_state(y_true, y_pred)`` accepts real features shaped
        ``[N, feature_dim]`` and generated features shaped ``[M, feature_dim]``.
        Tensor-convertible real numeric arrays are cast to ``self.dtype`` and
        must remain finite after casting. ``N`` and ``M`` may differ, and rows
        need not be paired. Sample weights and raw image tensors are unsupported.

    Outputs:
        ``result()`` returns a scalar tensor in ``self.dtype``, with negative
        roundoff clipped to zero. At least two accumulated observations are
        required in each population. ``update_state`` returns ``None``.

    Notes:
        Use the same fixed extractor, feature ordering and preprocessing for
        both populations. Extraction, image resizing and normalization remain
        caller-owned. State occupies ``O(feature_dim ** 2)`` memory regardless
        of sample count. ``result`` leaves state unchanged; inherited
        ``reset_state`` zeros all six accumulators before another evaluation.
        Configuration serialization records settings, not accumulated moments.
        ``float64`` is the default to reduce covariance cancellation; ``float32``
        is also supported. Very large features can still overflow arithmetic.
    """

    def __init__(
        self, 
        feature_dim: int = 2048, 
        dtype: str = "float64", 
        name: str = "fid", 
        **kwargs: Any
    ) -> None:
        """Allocate zeroed sufficient statistics for the two feature populations.

        Args:
            feature_dim (int): Positive number of columns required in every
                input feature matrix. Accepts integral scalar types, excluding
                booleans and floating-point values. Defaults to ``2048``, the
                usual Inception-v3 pooled-feature width.
            dtype (str): Floating dtype for casting inputs, storing all moments
                and calculating the result. Use ``"float32"`` or ``"float64"``;
                defaults to ``"float64"`` for improved covariance accuracy.
            name (str): Keras metric identifier used in reporting and
                serialization. Defaults to ``"fid"``.
            **kwargs (Any): Additional keyword arguments forwarded unchanged to
                ``tf.keras.metrics.Metric``. Empty by default; accepted keys
                and their validation are controlled by Keras.

        Returns:
            None: Initializes two scalar counts, two feature-sum vectors and
            two square outer-product accumulators, all in ``self.dtype``.

        Raises:
            ValueError: ``feature_dim`` is not a positive non-Boolean integer.
                Invalid Keras configuration values also propagate from Keras.
        """

        super().__init__(dtype=dtype, name=name, **kwargs)
        self.feature_dim = positive_count(feature_dim, "feature_dim")
        self.real_count = self.add_weight(shape=(), initializer="zeros", dtype=self.dtype, name="real_count")
        self.generated_count = self.add_weight(shape=(), initializer="zeros", dtype=self.dtype, name="generated_count")
        self.real_sum = self.add_weight(
            shape=tuple([self.feature_dim]), 
            initializer="zeros", 
            dtype=self.dtype, 
            name="real_sum"
        )
        self.generated_sum = self.add_weight(
            shape=tuple([self.feature_dim]), 
            initializer="zeros", 
            dtype=self.dtype, 
            name="generated_sum"
        )
        self.real_outer = self.add_weight(
            shape=(self.feature_dim, self.feature_dim), 
            initializer="zeros", 
            dtype=self.dtype, 
            name="real_outer"
        )
        self.generated_outer = self.add_weight(
            shape=(self.feature_dim, self.feature_dim), 
            initializer="zeros", 
            dtype=self.dtype, 
            name="generated_outer"
        )

    def update_state(
        self, 
        y_true: tf.Tensor, 
        y_pred: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> None:
        """Add real and generated feature batches to the accumulated moments.

        Args:
            y_true (tf.Tensor): Real feature matrix shaped
                ``[N, self.feature_dim]``. Tensor-convertible numeric arrays
                are accepted and cast to ``self.dtype``; all resulting values
                must be finite. ``N`` may be zero.
            y_pred (tf.Tensor): Generated feature matrix shaped
                ``[M, self.feature_dim]``, with the same conversion, dtype and
                finiteness requirements as ``y_true``. ``M`` may be zero or
                differ from ``N``; observations are not matched row by row.
            sample_weight (tf.Tensor | None): Must be ``None``. Weighted
                population estimators are not implemented, so even scalar or
                all-one weights are rejected. Defaults to ``None``.

        Returns:
            None: Adds each batch's count, coordinate sums and outer-product
            sums to its population. Empty batches contribute zero. Existing
            state is preserved across successful calls until ``reset_state``.

        Raises:
            ValueError: ``sample_weight`` is supplied, or an input has a
                statically incompatible rank or feature width.
            tf.errors.InvalidArgumentError: A runtime shape check fails or a
                feature contains NaN or infinity after casting.

        Notes:
            Both populations are validated before either is accumulated,
            including during traced TensorFlow execution. This method performs
            no feature extraction, normalization or distance calculation.
        """

        unweighted(sample_weight)
        real = as_features(y_true, self.feature_dim, self.dtype)
        generated = as_features(y_pred, self.feature_dim, self.dtype)
        # Validate both populations before changing either set of statistics.
        with tf.control_dependencies([real, generated]):
            self.real_count.assign_add(tf.cast(tf.shape(real)[0], self.dtype))
            self.generated_count.assign_add(tf.cast(tf.shape(generated)[0], self.dtype))
            self.real_sum.assign_add(tf.reduce_sum(real, axis=0))
            self.generated_sum.assign_add(tf.reduce_sum(generated, axis=0))
            self.real_outer.assign_add(tf.matmul(real, real, transpose_a=True))
            self.generated_outer.assign_add(tf.matmul(generated, generated, transpose_a=True))

    def result(self) -> tf.Tensor:
        """Compute the Fréchet distance from all accumulated feature moments.

        For means ``mu_r``, ``mu_g`` and unbiased covariances ``C_r``, ``C_g``,
        the result is ``||mu_r - mu_g||**2 + trace(C_r) + trace(C_g)`` minus
        twice ``trace(sqrt(sqrt(C_r) @ C_g @ sqrt(C_r)))``. The symmetric
        covariance sandwich avoids taking a square root of a nonsymmetric
        covariance product. Negative eigenvalues from roundoff are clipped to
        zero, and singular covariances need no diagonal regularization.

        Returns:
            tf.Tensor: Scalar, shape ``[]``, in ``self.dtype``. Lower values
            indicate closer Gaussian feature statistics; the final value is
            clipped below at zero and has no fixed upper bound. It is neither
            a percentage nor normalized by the feature dimension. Accumulated
            counts and moments remain unchanged.

        Raises:
            tf.errors.InvalidArgumentError: Fewer than two real observations
                or fewer than two generated observations have been accumulated,
                including immediately after construction or ``reset_state``.

        Notes:
            Although the sample covariances use an unbiased denominator, the
            resulting finite-sample FID itself is not an unbiased estimator.
        """

        checks = [
            tf.debugging.assert_greater_equal(
                self.real_count, tf.cast(2, self.dtype), message="FID needs two real samples."
            ), 
            tf.debugging.assert_greater_equal(
                self.generated_count, tf.cast(2, self.dtype), message="FID needs two generated samples."
            )
        ]
        with tf.control_dependencies(checks):
            real_mean, real_cov = self._moments(self.real_count, self.real_sum, self.real_outer)
            generated_mean, generated_cov = self._moments(
                self.generated_count, self.generated_sum, self.generated_outer
            )
        eigenvalues, eigenvectors = tf.linalg.eigh(real_cov)
        root = tf.matmul(
            eigenvectors * tf.sqrt(tf.maximum(eigenvalues, 0.))[None, :], 
            eigenvectors, transpose_b=True
        )
        sandwich = tf.matmul(tf.matmul(root, generated_cov), root)
        sandwich = (sandwich + tf.transpose(sandwich)) / 2.
        cross_trace = tf.reduce_sum(tf.sqrt(tf.maximum(tf.linalg.eigvalsh(sandwich), 0.)))
        distance = (
            tf.reduce_sum(tf.square(real_mean - generated_mean))
            + tf.linalg.trace(real_cov) + tf.linalg.trace(generated_cov)
            - 2. * cross_trace
        )
        return tf.maximum(distance, 0.)

    def _moments(
        self, 
        count: tf.Tensor, 
        total: tf.Tensor, 
        outer: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """Recover a population mean and symmetric unbiased sample covariance.

        Args:
            count (tf.Tensor): Scalar observation count in ``self.dtype``.
                Must be at least two; the caller checks this precondition.
            total (tf.Tensor): Sum of feature vectors, shaped
                ``[self.feature_dim]`` and using ``self.dtype``.
            outer (tf.Tensor): Sum of feature outer products, shaped
                ``[self.feature_dim, self.feature_dim]`` in ``self.dtype``.
                All three inputs must describe the same population.

        Returns:
            tuple[tf.Tensor, tf.Tensor]: Mean shaped ``[self.feature_dim]``
            and covariance shaped ``[self.feature_dim, self.feature_dim]``,
            both in ``self.dtype``. Covariance uses ``count - 1`` and is
            averaged with its transpose to remove numerical asymmetry.
            Inputs and metric state are not modified.
        """

        mean = total / count
        covariance = (outer - tf.tensordot(total, mean, axes=0)) / (count - 1.)
        
        return mean, (covariance + tf.transpose(covariance)) / 2.

    def get_config(self) -> dict[str, Any]:
        """Return constructor settings for Keras metric reconstruction.

        Returns:
            dict[str, Any]: Standard Keras metric settings, including ``name``
            and ``dtype``, extended with the positive integer ``feature_dim``.
            The dictionary contains no accumulated counts, sums, covariance
            statistics or feature-extractor model. Reconstructing from this
            configuration creates an empty metric.
        """

        return {**super().get_config(), "feature_dim": self.feature_dim}
