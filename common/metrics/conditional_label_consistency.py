"""Measure agreement between requested labels and independent classifier scores.

ConditionalLabelConsistency accumulates sparse categorical accuracy over
generated samples. Callers can supply classifier scores directly or provide
preprocessed images and an independent classifier for inference. Label IDs must
already use the classifier's zero-based output vocabulary; this module does not
infer conditioning-label offsets, resize images, or train an evaluator.

The metric retains only weighted correct-example and example-count state.
Successive updates and evaluations accumulate until reset_state is called.
"""

from collections.abc import Callable
from numbers import Integral

import tensorflow as tf

from common.keras_registry import register_canonical_keras_serializable


def _sparse_labels(labels: tf.Tensor) -> tf.Tensor:
    """Validate sparse class IDs and return a flat int64 label tensor.

    Args:
        labels (tf.Tensor | array-like): Dense integer or floating-point labels
            shaped ``[N]`` or ``[N, 1]``. Every value must represent an exact,
            nonnegative integer within the int64 range. Integral floating-point
            values such as ``1.0`` are accepted; fractional values, NaN,
            infinity, Boolean values, and complex values are not. Empty label
            arrays with either supported shape are allowed. This helper does
            not check an upper class bound because no vocabulary is supplied.

    Returns:
        tf.Tensor: Validated labels shaped ``[N]`` with dtype ``tf.int64``.
        Input row order and class IDs are preserved; labels are not rounded or
        remapped.

    Raises:
        TypeError: The converted input has a noninteger, nonfloating dtype.
        ValueError: Tensor conversion fails or a statically known label rank
            is incompatible with a sparse vector or column.
        tf.errors.InvalidArgumentError: Runtime rank or column width is
            invalid, or a value is negative or cannot round-trip exactly
            through the int64 representation.
    """

    labels = tf.convert_to_tensor(labels)
    # Class IDs must have a real numeric representation rather than Boolean or complex values.
    if not (labels.dtype.is_integer or labels.dtype.is_floating):
        raise TypeError("labels must contain integer class IDs.")
    flat_labels = tf.reshape(labels, [-1])
    targets = tf.cast(flat_labels, tf.int64)
    checks = [
        tf.debugging.assert_rank_in(labels, (1, 2)), 
        tf.debugging.assert_equal(
            tf.reduce_prod(tf.shape(labels)[1:]), 1, 
            message="labels must have shape [batch] or [batch, 1]."
        ), 
        tf.debugging.assert_equal(
            tf.cast(targets, labels.dtype), flat_labels, 
            message="labels must contain exact integer class IDs."
        ), 
        tf.debugging.assert_greater_equal(targets, tf.constant(0, dtype=tf.int64))
    ]
    with tf.control_dependencies([check for check in checks if check is not None]):
        return tf.identity(targets)


def classifier_accuracy_inputs(labels: tf.Tensor, predictions: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Validate sparse targets and aligned score columns before measuring agreement."""

    targets = _sparse_labels(labels)
    scores = tf.convert_to_tensor(predictions)
    # Preserve score precision so accumulator dtype cannot change an argmax decision.
    if scores.dtype.is_floating:
        scores = tf.debugging.check_numerics(scores, "Classifier scores must be finite.")
    # Integer scores are finite; other dtypes do not represent class logits or probabilities.
    elif not scores.dtype.is_integer:
        raise TypeError("Classifier scores must have a real numeric dtype.")
    checks = [
        tf.debugging.assert_rank(scores, 2), 
        tf.debugging.assert_positive(tf.shape(scores)[1]), 
        tf.debugging.assert_equal(
            tf.shape(targets)[0], tf.shape(scores)[0], 
            message="labels and predictions must contain the same number of examples."
        ), 
        tf.debugging.assert_less(targets, tf.cast(tf.shape(scores)[1], tf.int64))
    ]
    with tf.control_dependencies([targets, scores] + [check for check in checks if check is not None]):
        return tf.identity(targets), tf.identity(scores)


@register_canonical_keras_serializable()
class ConditionalLabelConsistency(tf.keras.metrics.SparseCategoricalAccuracy):
    """Track agreement of sparse conditioning labels with classifier predictions.

    A sample is correct when the largest classifier score has the requested
    class ID. Scores can be logits or probabilities because only their argmax
    is used; probability normalization is not required. The inherited Keras
    accumulator computes weighted correct examples divided by total example
    weight, rather than averaging batch accuracies.

    Attributes:
        total (keras.Variable): Scalar running sum of weighted correct predictions
            in the metric's floating ``dtype``.
        count (keras.Variable): Scalar running example-weight sum in ``dtype``;
            without sample weights, this is the number of evaluated examples.
        dtype (str): Keras-resolved accumulator and result dtype. Classifier
            scores retain their input precision when determining class IDs.
        name (str): Metric name used in Keras configuration and reporting.

    Inputs:
        ``update_state`` accepts exact nonnegative sparse labels shaped ``[N]``
        or ``[N, 1]`` and finite real numeric classifier scores shaped ``[N, C]``
        with ``C >= 1``. Labels must lie in ``[0, C - 1]``. Integer and integral
        floating-point labels are accepted; one-hot labels are not. Optional
        scalar or ``[N]`` example weights are supported. ``test_step`` and
        ``evaluate`` instead take already preprocessed images and an independent
        classifier that accepts ``training=False`` and returns those scores.

    Outputs:
        Inherited ``result()`` returns a scalar floating tensor in ``dtype``.
        With finite nonnegative weights, accuracy lies in ``[0, 1]`` and higher
        means stronger agreement. Empty or zero-total-weight state returns zero.
        ``test_step`` and ``evaluate`` return this cumulative result after their
        updates; ``update_state`` returns ``None``.

    Notes:
        ``update_state`` supports eager and traced execution. The Python batch
        loop in ``evaluate`` is eager-only. Neither ``test_step`` nor
        ``evaluate`` resets prior observations; inherited ``reset_state()``
        clears both accumulators and returns ``None``. Use it before an
        independent evaluation. Inherited ``get_config()`` serializes ``name``
        and ``dtype`` settings, not accumulated observations or a classifier.

        Classifier weights, image layout/range/resolution, preprocessing, and
        label mapping remain caller-owned. Validate the independent classifier
        on real data before interpreting this score. For a project model with
        multiple outputs, supply an adapter selecting the intended class-score
        tensor. The metric stores no classifier, performs no training, and does
        not measure diversity or distributional coverage.
    """

    def __init__(
        self, 
        dtype: str | tf.dtypes.DType | None = None, 
        name: str = "conditional_label_consistency"
    ) -> None:
        """Initialize zeroed correct-example and example-weight accumulators.

        Args:
            dtype (str | tf.dtypes.DType | None): Floating accumulator and
                result dtype, for example ``"float32"``, ``"float64"``, or the
                corresponding TensorFlow dtype. ``None`` uses Keras' default
                floating dtype, normally float32. This setting does not specify
                the classifier's input dtype or reduce its score precision.
                Defaults to ``None``.
            name (str): Keras metric name for serialization and reporting.
                Defaults to ``"conditional_label_consistency"``.

        Returns:
            None: Creates the inherited scalar ``total`` and ``count`` state.

        Raises:
            TypeError: Keras cannot interpret the supplied dtype or name.
            ValueError: Keras rejects the supplied metric configuration.
        """

        super().__init__(dtype=dtype, name=name)

    def update_state(
        self, 
        y_true: tf.Tensor, 
        y_pred: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> None:
        """Accumulate label agreement from an aligned batch of classifier scores.

        Args:
            y_true (tf.Tensor | array-like): Requested sparse class IDs shaped
                ``[N]`` or ``[N, 1]``. Integer dtypes and floating dtypes with
                exact integral values are accepted and converted to int64.
                IDs must lie in ``[0, C - 1]``; Boolean, complex, fractional,
                negative, and one-hot labels are unsupported.
            y_pred (tf.Tensor | array-like): Finite integer or floating-point
                class scores shaped ``[N, C]``, with ``C >= 1``. Each row belongs
                to the corresponding label. Logits, probabilities, and other
                real scores are accepted; argmax determines the predicted ID
                without softmax or normalization. Scores retain their input
                dtype for the class decision. Boolean and complex scores are
                unsupported.
            sample_weight (tf.Tensor | array-like | None): Finite nonnegative
                scalar weight shared by the batch or numeric weights shaped
                ``[N]``. Keras casts weights to the accumulator dtype and
                applies its broadcasting rules; zero masks an example.
                ``None`` gives every example unit weight. This method does not
                validate weight signs or finiteness; the caller supplies valid
                weights, and Keras handles casting and broadcasting.
                Defaults to ``None``.

        Returns:
            None: Adds weighted correct predictions to ``total`` and example
            weights to ``count``. Prior observations remain accumulated.

        Raises:
            TypeError: Labels or scores have an unsupported dtype, or inputs
                cannot be converted to compatible tensors.
            ValueError: A statically known input shape or weight broadcast is
                incompatible with the sparse accuracy calculation.
            tf.errors.InvalidArgumentError: Scores are nonfinite, labels are
                invalid or out of range, score rank/class count is invalid,
                row counts differ, or runtime weight broadcasting fails.

        Notes:
            Label, score, and alignment checks complete before either
            accumulator is changed, including inside ``tf.function``. These
            checks do not provide rollback for a subsequent Keras weight error.
            An empty, correctly shaped batch contributes no observations.
        """

        targets, scores = classifier_accuracy_inputs(y_true, y_pred)
        # Both accumulators must wait for every validation, including in traced updates.
        with tf.control_dependencies([targets, scores]):
            super().update_state(targets, scores, sample_weight=sample_weight)

    def test_step(
        self, 
        images: tf.Tensor, 
        labels: tf.Tensor, 
        classifier: Callable[..., tf.Tensor], 
        sample_weight: tf.Tensor | None = None
    ) -> tf.Tensor:
        """Classify preprocessed images in inference mode and return cumulative accuracy.

        Args:
            images (tf.Tensor | array-like): One batch of inputs in the
                classifier's expected dtype, shape, layout, and value range.
                Images commonly have shape ``[N, H, W, channels]``; feature
                classifiers may accept ``[N, D]``. Inputs are forwarded directly
                without casting, normalization, resizing, or image generation.
            labels (tf.Tensor | array-like): Intended zero-based class IDs
                shaped ``[N]`` or ``[N, 1]``. Values must be exact nonnegative
                integers, represented by an integer or floating dtype, and
                smaller than the classifier's output width ``C``.
            classifier (Callable[..., tf.Tensor]): Independent evaluator called
                as ``classifier(images, training=False)``. It must return one
                finite integer or floating score tensor shaped ``[N, C]``,
                with ``C >= 1``. Use an adapter for multi-output project models.
                The callable and its weights are not retained or serialized.
            sample_weight (tf.Tensor | array-like | None): Finite nonnegative
                scalar or ``[N]`` weights, forwarded to ``update_state``;
                zero masks an example and ``None`` means unit weights.
                Defaults to ``None``.

        Returns:
            tf.Tensor: Scalar cumulative accuracy in the metric's ``dtype``,
            including all previous observations. Its range is ``[0, 1]`` for
            finite nonnegative weights; zero total weight gives zero.

        Raises:
            TypeError: The classifier does not accept ``training=False``, or
                labels/scores have unsupported dtypes.
            ValueError: The classifier or metric rejects the supplied static
                input shapes or sample weights.
            tf.errors.InvalidArgumentError: Labels, finite scores, row
                alignment, or runtime weight broadcasting fail validation.

        Notes:
            This method requests inference mode but does not control arbitrary
            side effects in caller-provided code. Classifier exceptions
            propagate unchanged. Existing metric state is never reset here.
        """

        predictions = classifier(images, training=False)
        self.update_state(labels, predictions, sample_weight=sample_weight)
        return self.result()

    def evaluate(
        self, 
        images: tf.Tensor, 
        labels: tf.Tensor, 
        classifier: Callable[..., tf.Tensor], 
        batch_size: int = 32
    ) -> tf.Tensor:
        """Accumulate accuracy over eager array/tensor batches without resetting state.

        Args:
            images (tf.Tensor | array-like): Dense inputs shaped ``[N, ...]``
                with rank at least one. Conversion to a TensorFlow tensor
                preserves the inferred input dtype. Remaining dimensions,
                pixel range, normalization, and resolution must already match
                the classifier; no image preprocessing is performed. Datasets,
                generators, and multi-input containers are not batched here.
            labels (tf.Tensor | array-like): Sparse intended IDs shaped ``[N]``
                or ``[N, 1]`` using the classifier's zero-based class vocabulary.
                Integer or integral floating values are converted to int64;
                each evaluated ID must be in ``[0, C - 1]``.
            classifier (Callable[..., tf.Tensor]): Caller-owned independent
                classifier accepting ``training=False``. Each batch must return
                one finite integer or floating score tensor shaped ``[B, C]``
                with ``C >= 1`` and ``B`` equal to that batch's row count.
            batch_size (int): Positive maximum number of rows per inference
                call. Boolean and fractional values are rejected. The final
                batch may be smaller. Defaults to ``32``.

        Returns:
            tf.Tensor: Scalar cumulative accuracy in the metric's floating
            ``dtype``. Each new row has unit weight. With ordinary nonnegative
            prior weights the value lies in ``[0, 1]``. Empty aligned inputs
            perform no classifier call and return the existing result, or zero
            if no observations have accumulated.

        Raises:
            RuntimeError: Called outside eager execution, including from
                ``tf.function``.
            ValueError: ``batch_size`` is not a positive integer, a static shape
                is invalid, or tensor conversion/classifier evaluation fails.
            TypeError: Labels have an unsupported dtype or the classifier does
                not implement the required inference call.
            tf.errors.InvalidArgumentError: Image and label counts differ,
                runtime ranks are invalid, or a batch fails the label/score
                checks documented in ``update_state``.

        Notes:
            Call ``reset_state()`` before an independent evaluation. This loop
            retains existing observations, has no sample-weight argument, and
            does not train or retain the classifier. If a later batch fails,
            successfully accumulated earlier batches are not rolled back.
        """

        # Python-controlled batching belongs outside a traced model step.
        if not tf.executing_eagerly():
            raise RuntimeError("evaluate must be called eagerly.")
        # A nonpositive step would silently skip all evaluation rows.
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        images = tf.convert_to_tensor(images)
        targets = _sparse_labels(labels)
        tf.debugging.assert_rank_at_least(images, 1)
        tf.debugging.assert_equal(
            tf.shape(images)[0], tf.shape(targets)[0], 
            message="images and labels must contain the same number of examples."
        )
        count = int(tf.shape(images)[0])
        for start in range(0, count, batch_size):
            self.test_step(
                images[start:start + batch_size], 
                targets[start:start + batch_size], 
                classifier
            )
        return self.result()
