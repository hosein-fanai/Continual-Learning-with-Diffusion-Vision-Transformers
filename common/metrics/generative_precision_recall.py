"""Measure generative fidelity and coverage with nearest-neighbour feature balls.

GenerativePrecisionRecall stores real and generated embeddings, estimates one
manifold per population using each point's kth other neighbour, and reports two
separate membership fractions. The feature extractor and image preprocessing
remain caller-owned; this module does not create models or generate images.
All stored observations contribute to the result regardless of update batches.
"""

from typing import Any

import tensorflow as tf

from common.keras_registry import register_canonical_keras_serializable
from common.metrics._features import FeatureBuffer, positive_count


def squared_feature_distances(left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
    """Compute nonnegative Euclidean squared distances using a rectangular Gram matrix."""

    distances = (
        tf.reduce_sum(tf.square(left), axis=1)[:, None]
        + tf.reduce_sum(tf.square(right), axis=1)[None, :]
        - 2. * tf.matmul(left, right, transpose_b=True)
    )
    return tf.maximum(distances, 0.)


@register_canonical_keras_serializable()
class GenerativePrecisionRecall(FeatureBuffer):
    """Measure fidelity and coverage separately in a fixed feature space.

    Each real feature defines a closed Euclidean ball reaching its
    ``num_neighbors``-th other real neighbour. Precision is the fraction of
    generated features inside at least one real ball. Recall is the fraction
    of real features inside at least one generated ball, with radii estimated
    from the generated population. Both fractions lie in ``[0, 1]``; larger
    precision indicates fidelity to the real manifold and larger recall
    indicates coverage of it. These are feature-manifold statistics, not
    classifier precision and recall over labels.

    Only a point's own index is excluded when finding neighbours. Duplicate
    observations remain distinct neighbours and can produce zero-radius balls.
    Ball boundaries are included. Distances and radii are squared internally,
    avoiding square roots without changing the membership comparison.

    Attributes:
        feature_dim (int): Positive embedding width shared by both populations.
        max_samples (int): Maximum stored observations per population.
        num_neighbors (int): Positive rank of the other neighbour defining each
            ball; each population must contain at least this many plus one rows.
        block_size (int): Maximum query rows in each pairwise distance block.
        real_features (keras.Variable): Real buffer of shape
            ``[max_samples, feature_dim]`` in the metric's floating dtype.
        generated_features (keras.Variable): Generated buffer with the same
            shape and dtype as ``real_features``.
        real_count (keras.Variable): Scalar ``int64`` count of valid real rows.
        generated_count (keras.Variable): Scalar ``int64`` count of valid
            generated rows. Unused buffer rows do not enter any calculation.

    Inputs:
        Inherited ``update_state(y_true, y_pred, sample_weight=None)`` accepts
        finite real and generated feature tensors or tensor-convertible arrays
        shaped ``[N, feature_dim]`` and ``[M, feature_dim]`` respectively. Input
        values are cast to ``self.dtype``; ``N`` and ``M`` may differ and may be
        zero for an update. Extract both populations with the same fixed
        representation and preprocessing. No image flattening, normalization,
        feature extraction or label inference is performed. ``sample_weight``
        must be ``None`` because weighted populations are unsupported.

    Outputs:
        ``result()`` returns a dictionary with ``"precision"`` and ``"recall"``
        keys, each containing a scalar floating ``tf.Tensor`` in ``self.dtype``.
        ``update_state`` and inherited ``reset_state`` return ``None``.

    Notes:
        Updates append all rows until ``max_samples`` is reached independently
        for each population. Overflow raises before either population changes;
        no observations are discarded or subsampled. ``result`` reads the full
        stored populations without resetting them or averaging batch scores.
        Call ``reset_state`` between independent datasets to zero the buffers
        and counts. ``get_config`` serializes settings, not accumulated features.

        Use explicit single-device evaluation. Buffer variables do not merge
        feature populations across distributed replicas. Storage requires
        ``O(max_samples * feature_dim)`` values, while pairwise computation is
        quadratic in population size and uses row blocks with at most
        ``block_size * max_samples`` pairwise entries. Calling ``result`` once
        after feature collection avoids repeating that work after every batch.
        See Kynkäänniemi et al. (2019), arXiv:1904.06991.
    """

    def __init__(
        self, 
        feature_dim: int = 2048, 
        max_samples: int = 10000, 
        num_neighbors: int = 3, 
        block_size: int = 1024, 
        dtype: str = "float32", 
        name: str = "generative_precision_recall", 
        **kwargs: Any
    ) -> None:
        """Allocate empty feature buffers and configure the manifold estimator.

        Args:
            feature_dim (int): Positive number of features per observation.
                Booleans and fractional counts are not accepted. Defaults to
                ``2048``; this does not select or create a feature extractor.
            max_samples (int): Positive capacity for each population, not their
                combined size. Use at least ``num_neighbors + 1`` to permit a
                valid result. Booleans and fractional counts are not accepted.
                Defaults to ``10000``. Buffers are allocated at this full size.
            num_neighbors (int): Positive rank ``k`` of the nearest other point
                defining each ball. Each stored population must contain more
                than ``k`` observations when ``result`` is called. Booleans and
                fractional ranks are not accepted. Defaults to ``3``.
            block_size (int): Positive maximum number of rows in each temporary
                pairwise distance matrix. Values larger than a population
                process that population in one block. This changes memory use
                and grouping, not the neighbour definition. Booleans and
                fractional sizes are not accepted. Defaults to ``1024``.
            dtype (str): Floating dtype for stored features, distance
                calculations and returned fractions, such as ``"float32"`` or
                ``"float64"``. Input features are cast to this dtype; counts
                remain ``int64``. Defaults to ``"float32"``. Higher precision
                can reduce cancellation in squared-distance calculations.
            name (str): Keras metric name used for identification and
                serialization. Defaults to ``"generative_precision_recall"``.
            **kwargs (Any): Additional options forwarded unchanged to the Keras
                ``Metric`` constructor. Empty by default.

        Returns:
            None: Creates zeroed buffers and counters and stores configuration.

        Raises:
            ValueError: Any count or neighbour rank is not a positive integer,
                including a Boolean value.
            TypeError: Keras rejects unsupported constructor keyword options.

        Notes:
            The relationship between capacity and neighbour rank is a caller
            requirement. A capacity too small for the chosen rank prevents a
            later ``result`` call from meeting its minimum-sample check.
        """

        super().__init__(
            feature_dim=feature_dim, max_samples=max_samples, block_size=block_size, 
            dtype=dtype, name=name, **kwargs
        )
        self.num_neighbors = positive_count(num_neighbors, "num_neighbors")

    def _distances(self, left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
        """Compute all pairwise squared Euclidean distances between two matrices.

        Args:
            left (tf.Tensor): Floating feature matrix shaped ``[L, feature_dim]``
                in ``self.dtype``. Each row is a query point.
            right (tf.Tensor): Floating feature matrix shaped
                ``[R, feature_dim]`` in the same dtype as ``left``. Each row is
                a comparison point; ``L`` and ``R`` may differ.

        Returns:
            tf.Tensor: Matrix shaped ``[L, R]`` in the input floating dtype.
            Entry ``[i, j]`` is the squared distance between the corresponding
            rows, clipped below at zero to remove negative roundoff values.

        Notes:
            Uses squared norms and matrix multiplication rather than allocating
            a ``[L, R, feature_dim]`` difference tensor. This helper assumes
            already validated feature matrices and does not mutate metric
            state. Very large feature magnitudes can still overflow the chosen
            floating dtype; clipping only corrects negative distance values.
        """

        return squared_feature_distances(left, right)

    def _radii(self, features: tf.Tensor) -> tf.Tensor:
        """Find the squared kth-other-neighbour radius for each population row.

        Args:
            features (tf.Tensor): Validated floating matrix shaped
                ``[N, feature_dim]`` in ``self.dtype``, with
                ``N > self.num_neighbors``. All rows belong to one population.

        Returns:
            tf.Tensor: Vector shaped ``[N]`` in ``self.dtype``. Entry ``i`` is
            the nonnegative squared distance from row ``i`` to its
            ``num_neighbors``-th closest other row.

        Notes:
            Computes distances in blocks of at most ``block_size`` rows and
            masks only self-index distances with infinity before selecting
            neighbours. Other rows with identical coordinates remain eligible
            and can yield radius zero. The caller checks population size before
            entering this helper; metric buffers and counts are unchanged.
        """

        size = tf.shape(features)[0]
        radii = tf.TensorArray(self.dtype, size=0, dynamic_size=True, infer_shape=False)

        def condition(index: tf.Tensor, values: tf.TensorArray) -> tf.Tensor:
            """Determine whether another population block needs a radius update.

            Args:
                index (tf.Tensor): Scalar ``int32`` zero-based block index.
                values (tf.TensorArray): Loop-carried array of completed radius
                    vectors in ``self.dtype``; unused by this condition.

            Returns:
                tf.Tensor: Scalar Boolean that is true while the block starts
                before the population's final row.
            """

            return index * self.block_size < size

        def body(index: tf.Tensor, values: tf.TensorArray) -> tuple[tf.Tensor, tf.TensorArray]:
            """Calculate and append radii for the next population row block.

            Args:
                index (tf.Tensor): Scalar ``int32`` zero-based block index.
                values (tf.TensorArray): Dynamic array of previously computed
                    one-dimensional radius blocks in ``self.dtype``.

            Returns:
                tuple[tf.Tensor, tf.TensorArray]: Next scalar ``int32`` block
                index and the array with this block's nonnegative squared
                radii written at ``index``. The final block may have fewer
                than ``block_size`` rows. Self indices are excluded; duplicate
                coordinates at different indices remain valid neighbours.
            """

            start = index * self.block_size
            end = tf.minimum(start + self.block_size, size)
            distances = self._distances(features[start:end], features)
            is_self = tf.equal(tf.range(start, end)[:, None], tf.range(size)[None, :])
            distances = tf.where(is_self, tf.cast(float("inf"), self.dtype), distances)
            nearest = tf.math.top_k(-distances, k=self.num_neighbors).values
            return index + 1, values.write(index, -nearest[:, -1])

        _, radii = tf.while_loop(
            condition, body, (tf.constant(0), radii), parallel_iterations=1
        )
        return radii.concat()

    def _membership(
        self, queries: tf.Tensor, centers: tf.Tensor, radii: tf.Tensor
    ) -> tf.Tensor:
        """Measure the fraction of queries covered by the union of feature balls.

        Args:
            queries (tf.Tensor): Floating matrix shaped ``[Q, feature_dim]`` in
                ``self.dtype``, with ``Q > 0``. Each row is counted once even
                when several balls cover it.
            centers (tf.Tensor): Floating matrix shaped ``[C, feature_dim]`` in
                ``self.dtype``, with ``C > 0``. Its rows define ball centers.
            radii (tf.Tensor): Nonnegative vector shaped ``[C]`` in
                ``self.dtype``, containing squared radii in the same row order
                as ``centers``. These are not ordinary Euclidean radii.

        Returns:
            tf.Tensor: Scalar floating fraction in ``[0, 1]`` in ``self.dtype``.
            A query is covered when its squared distance to any center is less
            than or equal to that center's squared radius.

        Notes:
            Queries are processed in row blocks against every center. The
            caller supplies validated, nonempty populations and aligned radii;
            this helper does not change stored metric state.
        """

        size = tf.shape(queries)[0]

        def condition(offset: tf.Tensor, count: tf.Tensor) -> tf.Tensor:
            """Check whether any query rows remain to be tested for coverage.

            Args:
                offset (tf.Tensor): Scalar ``int32`` index of the next query
                    row, advanced in increments of ``block_size``.
                count (tf.Tensor): Scalar count of already covered queries in
                    ``self.dtype``; unused by this condition.

            Returns:
                tf.Tensor: Scalar Boolean that is true while ``offset`` is
                smaller than the number of query rows.
            """

            return offset < size

        def body(offset: tf.Tensor, count: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            """Accumulate covered queries from the next row block.

            Args:
                offset (tf.Tensor): Scalar ``int32`` starting query-row index.
                count (tf.Tensor): Scalar floating count in ``self.dtype`` of
                    queries covered in all preceding blocks.

            Returns:
                tuple[tf.Tensor, tf.Tensor]: Next scalar ``int32`` row offset
                and updated scalar covered-query count in ``self.dtype``.
                Boundary points are included and overlapping balls do not
                count a query more than once.
            """

            distances = self._distances(queries[offset:offset + self.block_size], centers)
            inside = tf.reduce_any(distances <= radii[None, :], axis=1)
            return offset + self.block_size, count + tf.reduce_sum(tf.cast(inside, self.dtype))

        _, count = tf.while_loop(
            condition, body, (tf.constant(0), tf.zeros((), dtype=self.dtype)), parallel_iterations=1
        )
        return count / tf.cast(size, self.dtype)

    def result_for(self, component: str) -> tf.Tensor:
        """Compute one direction, requiring k+1 centers and at least one query."""

        real, generated = self.populations(1)
        # Precision measures generated queries inside real feature balls.
        if component == "precision":
            centers, queries = real, generated
        # Recall measures real queries inside generated feature balls.
        elif component == "recall":
            centers, queries = generated, real
        # Direction must be one of the two published components.
        else:
            raise ValueError("component must be 'precision' or 'recall'.")
        tf.debugging.assert_greater(
            tf.shape(centers)[0], self.num_neighbors, 
            message=f"{component} needs more centers than num_neighbors."
        )
        return self._membership(queries, centers, self._radii(centers))

    def result(self) -> dict[str, tf.Tensor]:
        """Compute precision and recall over the complete stored populations.

        Returns:
            dict[str, tf.Tensor]: Two scalar tensors in ``self.dtype``:
                ``"precision"`` is the fraction of generated rows inside at
                least one real-population ball, and ``"recall"`` is the
                fraction of real rows inside at least one generated-population
                ball. Each value lies in ``[0, 1]`` for finite distance
                calculations; larger values indicate greater fidelity and
                coverage respectively. No percentage scaling is applied.

        Raises:
            tf.errors.InvalidArgumentError: Either stored population contains
                fewer than ``num_neighbors + 1`` observations, including
                immediately after construction or ``reset_state``.

        Notes:
            Radii are recomputed independently for both populations, using all
            retained rows rather than averaging scores from update batches.
            No samples, buffers or counts are modified. Repeated calls without
            updates repeat the same pairwise work. Evaluation is intended for
            a single device because feature buffers are not replica-merged.
        """

        return {
            "precision": self.result_for("precision"), 
            "recall": self.result_for("recall")
        }

    def get_config(self) -> dict[str, Any]:
        """Return constructor settings for Keras configuration serialization.

        Returns:
            dict[str, Any]: Base metric ``name`` and ``dtype`` settings plus
            integer ``feature_dim``, ``max_samples``, ``block_size`` and
            ``num_neighbors`` values. These describe a new empty metric with
            the same configuration; stored features and counts are excluded.

        Notes:
            Reading the configuration does not reset or otherwise modify the
            current populations. No feature extractor or preprocessing model
            is owned or serialized by this metric.
        """

        return {**super().get_config(), "num_neighbors": self.num_neighbors}
