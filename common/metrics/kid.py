"""Estimate Kernel Inception Distance from buffered real and generated features.

KID computes the unbiased squared maximum mean discrepancy with the cubic
polynomial kernel ``(x dot y / feature_dim + 1) ** 3``. It stores both feature
populations and evaluates all pairs in bounded row blocks; it does not average
per-batch scores or randomly select feature subsets.

The caller supplies a fixed feature extractor and all image preprocessing.
Using Inception-v3 pooled features gives the Inception-based score described
by Bińkowski et al. (2018), arXiv:1801.01401. No feature-extractor model is
created, downloaded or serialized by this module.
"""

from typing import Any

import tensorflow as tf

from common.keras_registry import register_canonical_keras_serializable
from common.metrics._features import FeatureBuffer


def cubic_kernel(left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
    """Return all cubic polynomial kernel pairs for two floating feature matrices."""

    width = tf.cast(tf.shape(left)[1], left.dtype)
    return tf.pow(tf.matmul(left, right, transpose_b=True) / width + 1., 3)


@register_canonical_keras_serializable()
class KID(FeatureBuffer):
    """Compute Kernel Inception Distance over every stored observation.

    For the kernel ``k(x, y) = (x dot y / feature_dim + 1) ** 3``, the score
    combines the mean real-real and generated-generated kernels after excluding
    self pairs, then subtracts twice the mean real-generated kernel. It is an
    unbiased estimate of squared maximum mean discrepancy for independent
    samples. Finite-sample values may be negative and are never clipped or
    multiplied by a reporting factor such as 1000.

    Attributes:
        feature_dim (int): Positive number of coordinates in each feature row.
        max_samples (int): Positive capacity for each population separately.
        block_size (int): Positive maximum rows in a temporary pairwise block;
            changes memory use rather than which sample pairs contribute.
        real_features (Keras variable): Fixed buffer shaped
            ``[max_samples, feature_dim]`` in ``self.dtype``. Only the prefix
            ending at ``real_count`` contains accumulated observations.
        generated_features (Keras variable): Generated buffer with the same
            shape and dtype; its valid prefix ends at ``generated_count``.
        real_count (Keras variable): Scalar ``int64`` number of stored real rows.
        generated_count (Keras variable): Scalar ``int64`` generated-row count.

    Inputs:
        Inherited ``update_state(y_true, y_pred)`` appends finite real and
        generated matrices shaped ``[N, feature_dim]`` and
        ``[M, feature_dim]``. Tensor-convertible real numeric arrays are cast
        to ``self.dtype``. Batch sizes may differ and rows need not be paired.
        ``sample_weight`` must be ``None``. Empty batches add no observations;
        exceeding either population's capacity raises before either is changed.

    Outputs:
        ``result()`` returns one scalar tensor in ``self.dtype`` for all
        stored observations. Lower values generally indicate more similar
        feature distributions; negative estimates are valid sampling outcomes.
        Each population must contain at least two observations.

    Notes:
        Use the same fixed extractor and preprocessing for both populations.
        Raw images are not accepted as features. Non-Inception embeddings give
        the same kernel statistic in that representation, not a directly
        comparable Inception-based KID. State occupies
        ``O(max_samples * feature_dim)`` memory; pairwise work is quadratic in
        sample count with temporary matrices of at most ``block_size`` rows.
        Call ``result`` after collecting features; repeated calls recompute all
        pairs without changing state. Inherited ``reset_state`` zeros buffers
        and counts, and inherited ``get_config`` serializes settings without
        observations. Buffered populations are intended for single-device
        evaluation and are not merged across distributed replicas.
    """

    def __init__(
        self, 
        feature_dim: int = 2048, 
        max_samples: int = 10000, 
        block_size: int = 1024, 
        dtype: str = "float64", 
        name: str = "kid", 
        **kwargs: Any
    ) -> None:
        """Configure and allocate the two bounded feature buffers.

        Args:
            feature_dim (int): Positive feature width shared by real and
                generated matrices. Defaults to ``2048`` for Inception-v3
                pooled embeddings.
            max_samples (int): Positive maximum accumulated rows in each
                population, not a shared total. Defaults to ``10000``. Choose
                at least two to permit ``result``; overflow raises rather than
                dropping, replacing or subsampling observations.
            block_size (int): Positive maximum number of left-hand rows used
                in each kernel block. Defaults to ``1024``. Values above a
                population's size evaluate that population in a single block.
                Smaller values reduce temporary matrix memory, not the total
                number of pairs evaluated.
            dtype (str): Floating dtype used to cast features, store buffers
                and compute kernels and the returned scalar. Use ``"float32"``
                or ``"float64"``; defaults to ``"float64"``. Row counters
                remain ``int64``. Large feature magnitudes may overflow the
                cubic kernel even when the input features are finite.
            name (str): Keras metric name for reporting and configuration
                serialization. Defaults to ``"kid"``.
            **kwargs (Any): Additional keyword arguments forwarded unchanged
                to ``tf.keras.metrics.Metric`` through ``FeatureBuffer``.
                Empty by default; supported keys and validation belong to Keras.

        Returns:
            None: Allocates two zeroed ``[max_samples, feature_dim]`` buffers
            in ``self.dtype`` and two zeroed scalar ``int64`` counts.

        Raises:
            ValueError: ``feature_dim``, ``max_samples`` or ``block_size`` is
                not a positive integral scalar. Booleans and floating-point
                counts are rejected. Keras configuration errors propagate.
        """

        super().__init__(
            feature_dim=feature_dim, max_samples=max_samples, block_size=block_size, 
            dtype=dtype, name=name, **kwargs
        )

    def _kernel_sum(self, left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
        """Sum the cubic kernel over all pairs of two supplied feature matrices.

        Args:
            left (tf.Tensor): Matrix shaped ``[N, self.feature_dim]`` in
                ``self.dtype``. Must already contain validated finite features;
                this helper does not cast or validate inputs.
            right (tf.Tensor): Matrix shaped ``[M, self.feature_dim]`` in
                ``self.dtype``, using the same feature representation as
                ``left``. ``M`` need not equal ``N``.

        Returns:
            tf.Tensor: Scalar sum of ``(left[i] dot right[j] /
            self.feature_dim + 1) ** 3`` over every ``i, j``, in ``self.dtype``.
            Returns zero when either population is empty. Self pairs are
            included when both arguments describe the same population;
            ``result`` removes their diagonal contribution separately.

        Notes:
            TensorFlow processes at most ``self.block_size`` left rows per
            iteration, with a temporary matrix shaped ``[block_rows, M]``.
            Neither the arguments nor stored metric state are changed.
        """

        size = tf.shape(left)[0]

        def condition(offset: tf.Tensor, total: tf.Tensor) -> tf.Tensor:
            """Check whether another block of left-hand feature rows remains.

            Args:
                offset (tf.Tensor): Scalar ``int32`` starting row for the next
                    block, initially zero and advanced by ``self.block_size``.
                total (tf.Tensor): Scalar running kernel sum in ``self.dtype``;
                    accepted for the ``tf.while_loop`` signature but unused.

            Returns:
                tf.Tensor: Scalar Boolean, true while ``offset`` is less than
                the captured number of rows in ``left``.
            """

            return offset < size

        def body(offset: tf.Tensor, total: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            """Add all kernel pairs involving the next block of left-hand rows.

            Args:
                offset (tf.Tensor): Scalar ``int32`` index of the first row
                    in the next nonempty block of ``left``.
                total (tf.Tensor): Scalar sum in ``self.dtype`` for all
                    previously processed left-hand rows and every right row.

            Returns:
                tuple[tf.Tensor, tf.Tensor]: Next scalar ``int32`` offset,
                advanced by ``self.block_size``, and updated scalar kernel sum
                in ``self.dtype``. The final block may contain fewer rows than
                ``self.block_size``; metric buffers are not modified.
            """

            block = left[offset:offset + self.block_size]
            kernel = cubic_kernel(block, right)
            return offset + self.block_size, total + tf.reduce_sum(kernel)

        _, total = tf.while_loop(
            condition, body, (tf.constant(0), tf.zeros((), dtype=self.dtype)), parallel_iterations=1
        )
        return total

    def result(self) -> tf.Tensor:
        """Evaluate the unscaled unbiased squared MMD for the stored populations.

        With ``N`` real and ``M`` generated observations, divide each
        within-population off-diagonal kernel sum by ``N * (N - 1)`` or
        ``M * (M - 1)``, respectively, then subtract twice the cross-population
        sum divided by ``N * M``. All stored pairs contribute, regardless of
        how observations were divided among ``update_state`` calls.

        Returns:
            tf.Tensor: Scalar tensor, shape ``[]``, in ``self.dtype`` containing
            the cubic-kernel MMD-squared estimate. Negative finite-sample
            estimates are valid and retained. The result is not a percentage
            and is not multiplied by 1000. No fixed numerical range is imposed,
            and all stored features and counters remain unchanged.

        Raises:
            tf.errors.InvalidArgumentError: Either population has fewer than
                two stored observations, including immediately after
                construction or ``reset_state``.
        """

        real, generated = self.populations(2)
        n = tf.cast(tf.shape(real)[0], self.dtype)
        m = tf.cast(tf.shape(generated)[0], self.dtype)
        real_diagonal = tf.reduce_sum(tf.pow(tf.reduce_sum(tf.square(real), axis=1) / self.feature_dim + 1., 3))
        generated_diagonal = tf.reduce_sum(tf.pow(
            tf.reduce_sum(tf.square(generated), axis=1) / self.feature_dim + 1., 3
        ))
        return (
            (self._kernel_sum(real, real) - real_diagonal) / (n * (n - 1.))
            + (self._kernel_sum(generated, generated) - generated_diagonal) / (m * (m - 1.))
            - 2. * self._kernel_sum(real, generated) / (n * m)
        )
