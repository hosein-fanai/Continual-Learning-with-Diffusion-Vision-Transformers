"""Validate embedding matrices and store real/generated feature populations.

FeatureBuffer supplies the shared state and update interface for KID and
GenerativePrecisionRecall. Each population has its own sample count and fixed
capacity; real and generated update batches need not have equal sizes. Features
are supplied by the caller, cast to the metric dtype, and checked for the
configured rank, width and finite values. This module does not extract image
features, normalize embeddings, select subsets or download model weights.

Buffered metrics support eager and traced TensorFlow updates on a single device.
They do not merge feature populations across distributed replicas. Subclasses
implement the statistic in result; inherited reset_state clears both buffers
and counts before a new evaluation.
"""

from numbers import Integral
from typing import Any

import tensorflow as tf


def positive_count(value: int, label: str) -> int:
    """Validate a structural count without rounding or accepting Boolean values.

    Args:
        value (int): Positive instance of numbers.Integral, including compatible
            NumPy integer scalars. Values must be at least one. Boolean values,
            floating values such as 2.0, and TensorFlow tensors are not accepted.
        label (str): Parameter name inserted into the validation error message.

    Returns:
        int: The validated count converted to a built-in Python integer.

    Raises:
        ValueError: If value is Boolean, nonintegral or less than one.
    """

    # Fractional counts and booleans cannot identify array dimensions or ranks.
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return int(value)


def as_features(values: tf.Tensor, feature_dim: int, dtype: str) -> tf.Tensor:
    """Convert an embedding matrix to the requested floating computation dtype.

    Args:
        values (tf.Tensor | array-like): Real numeric embeddings shaped
            ``[sample_count, feature_dim]``. Integer and floating inputs are
            cast to dtype. An empty leading dimension is allowed. Values must
            remain finite after casting; no range or normalization is imposed.
            Images and higher-rank tensors are not flattened automatically.
        feature_dim (int): Expected positive number of embedding coordinates
            per row. The second dimension must match this value exactly.
        dtype (str): TensorFlow floating dtype for the returned features and
            finiteness check, normally ``"float32"`` or ``"float64"``.

    Returns:
        tf.Tensor: Finite rank-two matrix shaped ``[sample_count, feature_dim]``
        with the requested dtype. Values are otherwise unchanged by this helper.

    Raises:
        TypeError: If TensorFlow cannot convert or cast the input/dtype.
        ValueError: If conversion or a statically known shape is incompatible.
        tf.errors.InvalidArgumentError: If runtime shape validation fails or
            any cast feature is NaN or infinite.
    """

    values = tf.cast(tf.convert_to_tensor(values), dtype)
    values = tf.ensure_shape(values, [None, feature_dim])
    return tf.debugging.check_numerics(values, "Features must be finite.")


def unweighted(sample_weight: tf.Tensor | None) -> None:
    """Require the unweighted population-estimation interface.

    Args:
        sample_weight (tf.Tensor | None): Must be None. Every non-None value,
            including a scalar one or an all-ones tensor, is unsupported; no
            weight dtype or shape is accepted. This argument is present for
            compatibility with the Keras metric update_state signature.

    Returns:
        None: No state is created or changed.

    Raises:
        ValueError: If sample_weight is not None.
    """

    # Silently ignoring weights would change the caller's requested statistic.
    if sample_weight is not None:
        raise ValueError("Feature-distribution metrics do not support sample_weight.")


class FeatureBuffer(tf.keras.metrics.Metric):
    """Store two independent feature populations until reset_state is called.

    Each update appends real and generated embedding rows to separate fixed-size
    buffers. All rows are retained: overflow raises instead of truncating,
    subsampling or replacing earlier observations. Subclasses compute their
    population statistic from these rows when result is called; this base class
    does not implement result itself.

    Attributes:
        feature_dim (int): Positive number of coordinates per embedding.
        max_samples (int): Positive capacity of each population separately.
        block_size (int): Positive maximum row-block size used by subclass
            pairwise calculations; it does not limit incoming update batches.
        real_features (keras.Variable): Floating buffer shaped
            ``[max_samples, feature_dim]`` in self.dtype. Only the first
            real_count rows contain observations for the current evaluation.
        generated_features (keras.Variable): Generated-population buffer with
            the same shape and dtype, valid through generated_count rows.
        real_count (keras.Variable): Scalar int64 number of stored real rows,
            initially zero and at most max_samples.
        generated_count (keras.Variable): Scalar int64 number of stored
            generated rows, initially zero and at most max_samples.

    Inputs:
        update_state takes finite real numeric matrices y_true and y_pred
        shaped ``[real_batch, feature_dim]`` and
        ``[generated_batch, feature_dim]``. Batches may differ in size and may
        be empty. Both are cast to self.dtype; sample_weight must be None.

    Outputs:
        update_state returns None. populations returns the two populated tensor
        slices in self.dtype; subclass result methods define the final score.
        Inherited reset_state returns None and zeros every buffer and count.

    Notes:
        Two buffers require ``2 * max_samples * feature_dim`` stored floating
        values. Subclass row-block calculations use temporary pairwise matrices
        of at most ``block_size * max_samples`` values. Use one device for
        evaluation: variables have aggregation="none", and cross-replica
        population merging is not implemented. get_config serializes settings,
        not observations; reset_state starts a new independent evaluation.
    """

    def __init__(
        self, 
        feature_dim: int = 2048, 
        max_samples: int = 10000, 
        block_size: int = 1024, 
        dtype: str = "float64", 
        name: str | None = None, 
        **kwargs: Any
    ) -> None:
        """Allocate empty feature buffers and independent int64 sample counters.

        Args:
            feature_dim (int): Positive embedding width shared by both
                populations. Boolean and fractional counts are rejected.
                Defaults to 2048, the width of pooled Inception-v3 features.
            max_samples (int): Positive maximum rows stored per population.
                Capacity applies across all updates until reset_state; it is
                not shared between real and generated inputs. Defaults to 10000.
            block_size (int): Positive maximum rows in a subclass pairwise
                work block. Values above the population size use one block.
                This changes working memory rather than sample selection.
                Defaults to 1024.
            dtype (str): Floating feature/state dtype, normally ``"float32"``
                or ``"float64"``. Inputs are cast to this dtype; counters are
                always int64. Defaults to ``"float64"`` for numerical accuracy.
            name (str | None): Keras metric name. Defaults to None, allowing
                Keras to derive a name from the subclass.
            **kwargs (Any): Additional keyword arguments forwarded unchanged to
                tf.keras.metrics.Metric. Empty by default; accepted options and
                validation are determined by the installed Keras version.

        Returns:
            None: Creates two zero-filled feature buffers and zero sample counts.

        Raises:
            ValueError: If feature_dim, max_samples or block_size is Boolean,
                nonintegral or nonpositive, or Keras rejects the configuration.
            TypeError: If the base metric rejects a dtype or keyword argument.
        """

        super().__init__(dtype=dtype, name=name, **kwargs)
        self.feature_dim = positive_count(feature_dim, "feature_dim")
        self.max_samples = positive_count(max_samples, "max_samples")
        self.block_size = positive_count(block_size, "block_size")
        self.real_features = self.add_variable(
            shape=(self.max_samples, self.feature_dim), initializer="zeros", 
            aggregation="none", dtype=self.dtype, name="real_features"
        )
        self.generated_features = self.add_variable(
            shape=(self.max_samples, self.feature_dim), initializer="zeros", 
            aggregation="none", dtype=self.dtype, name="generated_features"
        )
        self.real_count = self.add_variable(
            shape=(), initializer="zeros", aggregation="none", dtype="int64", 
            name="real_count"
        )
        self.generated_count = self.add_variable(
            shape=(), initializer="zeros", aggregation="none", dtype="int64", 
            name="generated_count"
        )

    def update_state(
        self, 
        y_true: tf.Tensor, 
        y_pred: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> None:
        """Append embedding rows after validating both populations together.

        Args:
            y_true (tf.Tensor | array-like): Real embeddings shaped
                ``[real_batch, feature_dim]`` with real numeric dtype. Values
                must be finite after casting to self.dtype. An empty batch is
                allowed and does not change the real population.
            y_pred (tf.Tensor | array-like): Generated embeddings shaped
                ``[generated_batch, feature_dim]`` with the same coordinate
                meaning as y_true. Numeric values are cast to self.dtype and
                must remain finite. generated_batch can differ from real_batch
                or be zero; rows are not paired between the two populations.
            sample_weight (tf.Tensor | None): Must be None, the default.
                Weighted population estimators are not implemented.

        Returns:
            None: Appends all rows and advances the corresponding int64 counts.
            No score is calculated and previous observations are retained.

        Raises:
            ValueError: If sample_weight is supplied or TensorFlow detects an
                incompatible static shape/conversion.
            TypeError: If an input cannot be converted or cast by TensorFlow.
            tf.errors.InvalidArgumentError: If a runtime shape or finiteness
                check fails, or either accumulated population would exceed
                max_samples.

        Notes:
            Shape, finiteness and capacity checks for both inputs precede any
            state mutation, including in tf.function. Call reset_state before
            collecting a different evaluation population. Features must already
            use the same extractor and preprocessing; this method only stores
            them and does not validate their semantic correspondence.
        """

        unweighted(sample_weight)
        real = as_features(y_true, self.feature_dim, self.dtype)
        generated = as_features(y_pred, self.feature_dim, self.dtype)
        real_end = self.real_count + tf.shape(real, out_type=tf.int64)[0]
        generated_end = self.generated_count + tf.shape(generated, out_type=tf.int64)[0]
        capacity = tf.cast(self.max_samples, tf.int64)
        checks = [
            tf.debugging.assert_less_equal(real_end, capacity, message="Real feature buffer is full."), 
            tf.debugging.assert_less_equal(
                generated_end, capacity, message="Generated feature buffer is full."
            )
        ]
        with tf.control_dependencies([real, generated, *checks]):
            real_indices = tf.range(self.real_count, real_end)[:, None]
            generated_indices = tf.range(self.generated_count, generated_end)[:, None]
            self.real_features.assign(tf.tensor_scatter_nd_update(self.real_features, real_indices, real))
            self.generated_features.assign(tf.tensor_scatter_nd_update(
                self.generated_features, generated_indices, generated
            ))
            self.real_count.assign(real_end)
            self.generated_count.assign(generated_end)

    def populations(self, minimum: int) -> tuple[tf.Tensor, tf.Tensor]:
        """Read the valid buffer slices after enforcing a minimum sample count.

        Args:
            minimum (int): Required nonnegative number of observations in each
                population, independently. Subclasses supply the count needed
                by their estimator; zero permits empty populations. The value
                is cast to int64 for comparison with the counters.

        Returns:
            tuple[tf.Tensor, tf.Tensor]: Real features followed by generated
            features, shaped ``[real_count, feature_dim]`` and
            ``[generated_count, feature_dim]`` respectively. Both have self.dtype;
            unused buffer rows are excluded and metric state is unchanged.

        Raises:
            tf.errors.InvalidArgumentError: If either stored count is less
                than minimum.
        """

        required = tf.cast(minimum, tf.int64)
        checks = [
            tf.debugging.assert_greater_equal(
                self.real_count, required, message="Too few real features."
            ), 
            tf.debugging.assert_greater_equal(
                self.generated_count, required, message="Too few generated features."
            )
        ]
        with tf.control_dependencies(checks):
            real_count = tf.convert_to_tensor(self.real_count)
            generated_count = tf.convert_to_tensor(self.generated_count)
            return (
                self.real_features[:real_count], 
                self.generated_features[:generated_count]
            )

    def get_config(self) -> dict[str, Any]:
        """Return constructor settings for reconstructing an empty metric.

        Returns:
            dict[str, Any]: Base Keras configuration, including name and dtype,
            extended with integer feature_dim, max_samples and block_size.
            Subclasses may add their own constructor settings. Stored features
            and counts are runtime state and are not included in this mapping.
        """

        return {
            **super().get_config(), 
            "feature_dim": self.feature_dim, 
            "max_samples": self.max_samples, 
            "block_size": self.block_size
        }
