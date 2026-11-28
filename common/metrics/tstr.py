"""Train a fresh classifier on synthetic data and score it on held-out real data.

TSTR exposes an explicit eager evaluation procedure alongside the ordinary Keras
sparse accuracy interface. A caller-supplied factory controls classifier
architecture, compilation, and initialization. Only synthetic inputs and their
intended labels are passed to fit; the real evaluation split is used afterward
for inference. Importing or constructing the metric does not train a model.
"""

from collections.abc import Callable

import tensorflow as tf

from common.keras_registry import register_canonical_keras_serializable
from common.metrics.conditional_label_consistency import ConditionalLabelConsistency, _sparse_labels


@register_canonical_keras_serializable()
class TSTR(ConditionalLabelConsistency):
    """Measure train-on-synthetic, test-on-real classification accuracy.

    ``evaluate`` obtains a fresh compiled classifier, trains it on synthetic
    examples and their intended labels, and replaces the metric state with
    classification accuracy on real held-out examples. Larger scores indicate
    that the synthetic training data supports better real-data classification
    under the caller's chosen architecture and training budget.

    Attributes:
        total (keras.Variable): Inherited scalar sum of correct predictions in
            ``dtype``; after successful ``evaluate``, only real held-out
            predictions contribute.
        count (keras.Variable): Inherited scalar example-weight sum in ``dtype``;
            after successful ``evaluate``, the real held-out sample count.
        dtype (str): Keras-resolved floating accumulator and result dtype.
        name (str): Keras metric name, defaulting to ``"tstr"``.

    Inputs:
        ``evaluate`` accepts nonempty dense synthetic and held-out real inputs
        shaped ``[N_s, ...]`` and ``[N_r, ...]``, sparse labels shaped ``[N_s]``
        or ``[N_s, 1]`` and ``[N_r]`` or ``[N_r, 1]``, and a classifier factory.
        Both populations must use the same zero-based class vocabulary and
        classifier-compatible preprocessing. Labels may have integer or
        floating dtype but must contain exact nonnegative integer IDs.

    Outputs:
        ``evaluate`` returns a scalar floating tensor in ``dtype`` with
        real-test accuracy in ``[0, 1]``. The classifier, fit history, and
        per-example predictions are not returned or retained by the metric.

    Notes:
        Inherited ``update_state``, ``test_step``, and ``result`` only accumulate
        or report sparse accuracy and never train a model. They can be used
        when synthetic classifier training is managed externally. Inherited
        ``reset_state()`` zeros ``total`` and ``count`` and returns ``None``;
        ``result()`` returns zero for empty or zero-total-weight state.
        ``get_config()`` serializes ``name`` and ``dtype``, not a classifier,
        factory, training data, or accumulated observations.

        Each factory call must produce a newly initialized classifier with a
        compiled sparse-label loss and an optimizer at zero iterations. The
        iteration check catches ordinary reuse of a trained optimizer; it
        cannot prove that the weights are untrained or that an optimizer was
        not reset. Enforcing fresh weights remains the caller's responsibility.
        No generator is modified, no synthetic labels are inferred from model
        predictions, and real held-out data is never passed to ``fit``.

        Use comparable classifier architectures, preprocessing, class mapping,
        and training budgets when comparing generators. Configure initialization
        and data-order randomness outside this metric for reproducible trials.
    """

    def __init__(
        self, 
        dtype: str | tf.dtypes.DType | None = None, 
        name: str = "tstr"
    ) -> None:
        """Initialize the held-out accuracy accumulator without training a model.

        Args:
            dtype (str | tf.dtypes.DType | None): Floating accumulator and
                result dtype, such as ``"float32"`` or ``"float64"``.
                ``None`` uses Keras' default floating dtype, normally float32.
                This does not configure the factory-created classifier's dtype.
                Defaults to ``None``.
            name (str): Keras metric name used for configuration and reporting.
                Defaults to ``"tstr"``.

        Returns:
            None: Creates zeroed scalar ``total`` and ``count`` state through
            ``ConditionalLabelConsistency``.

        Raises:
            TypeError: Keras cannot interpret the supplied dtype or name.
            ValueError: Keras rejects the supplied metric configuration.
        """

        super().__init__(dtype=dtype, name=name)

    def evaluate(
        self, 
        synthetic_images: tf.Tensor, 
        synthetic_labels: tf.Tensor, 
        real_images: tf.Tensor, 
        real_labels: tf.Tensor, 
        classifier_factory: Callable[[], tf.keras.Model], 
        epochs: int = 1, 
        batch_size: int = 32, 
        verbose: int = 0
    ) -> tf.Tensor:
        """Train a fresh compiled classifier and replace state with real-test accuracy.

        Args:
            synthetic_images (tf.Tensor | array-like): Nonempty dense training
                inputs shaped ``[N_s, ...]`` with rank at least one. Images
                commonly use ``[N_s, H, W, channels]``; feature classifiers may
                use ``[N_s, D]``. Inputs are converted to tensors without an
                explicit dtype cast and must already have the classifier's
                expected layout, dtype, resolution, and value range.
            synthetic_labels (tf.Tensor | array-like): Intended training class
                IDs shaped ``[N_s]`` or ``[N_s, 1]``. Integer or floating dtypes
                are accepted when values are exact nonnegative integers
                representable as int64. Labels are flattened and cast to
                int64; one-hot labels are unsupported. IDs must lie within
                the classifier's zero-based ``[0, C - 1]`` vocabulary and must
                not be replaced by the evaluator's predicted labels.
            real_images (tf.Tensor | array-like): Nonempty held-out evaluation
                inputs shaped ``[N_r, ...]`` with the same classifier input
                conventions as the synthetic population. ``N_r`` may differ
                from ``N_s``. These inputs are used only for inference after
                training, not as fit training or validation data.
            real_labels (tf.Tensor | array-like): Ground-truth sparse labels
                shaped ``[N_r]`` or ``[N_r, 1]``. They follow the same dtype,
                integer-value, and class-ID rules as ``synthetic_labels`` and
                must use the same mapping from IDs to semantic classes.
            classifier_factory (Callable[[], tf.keras.Model]): Zero-argument
                factory returning a newly initialized compiled Keras model on
                every call. Its loss must accept sparse int64 targets, its
                optimizer must start at zero iterations, and calling it with
                ``training=False`` must return one finite real numeric score
                tensor shaped ``[B, C]`` with ``C >= 1``. Logits and probabilities
                are both supported for accuracy; configure the loss accordingly.
                Architecture, weights, compile options, and any output adapter
                are caller-owned. The metric retains neither factory nor model.
            epochs (int): Positive number of synthetic-training epochs, passed
                unchanged to Keras ``fit``. At least one optimizer update must
                occur; a no-op fit is rejected. Defaults to ``1``.
            batch_size (int): Positive maximum training and inference batch
                size. Passed unchanged to ``fit`` and then to the inherited
                eager evaluation loop; each final batch may be smaller.
                Defaults to ``32``.
            verbose (int): Keras fit verbosity: ``0`` is silent, ``1`` shows a
                progress bar, and ``2`` logs one line per epoch. Forwarded
                unchanged to ``fit``. Defaults to ``0``.

        Returns:
            tf.Tensor: Scalar unweighted real-test accuracy in the metric's
            floating ``dtype``, in ``[0, 1]``. A successful call replaces all
            previous observations with this evaluation's held-out results.

        Raises:
            RuntimeError: Called outside eager execution, including from
                ``tf.function``.
            TypeError: Inputs have unsupported dtypes or the factory/model
                cannot be called with the required interface.
            ValueError: The factory does not return a compiled Keras model,
                its optimizer has already advanced, training performs no
                optimizer update, or Keras/input validation rejects shapes or
                training options. The inference batch size must also be a
                positive non-Boolean integer.
            tf.errors.InvalidArgumentError: Either population is empty, input
                and label row counts differ, labels are invalid, or runtime
                score/shape checks fail. Training and classifier exceptions
                otherwise propagate unchanged.

        Notes:
            Input structure and factory/optimizer checks precede the first
            reset. State is then reset before ``fit`` and again after a
            successful fit, so training observations are discarded even if the
            factory reused this metric in its compiled metrics. Real inference
            calls use ``training=False`` and unit example weights. A failure
            after a reset does not restore the prior score, and a failure in
            a later real batch leaves earlier successful batches accumulated.

            Only the optimizer iteration count is checked for prior training;
            a previously trained model with a new/reset optimizer can pass
            that check. The factory must ensure fresh weights. No preprocessing,
            data splitting, classifier cloning, seed management, or generator
            sampling is performed here.
        """

        # Fitting a separate classifier cannot run inside a traced metric update.
        if not tf.executing_eagerly():
            raise RuntimeError("TSTR.evaluate must be called eagerly.")
        synthetic_images = tf.convert_to_tensor(synthetic_images)
        real_images = tf.convert_to_tensor(real_images)
        synthetic_targets = _sparse_labels(synthetic_labels)
        real_targets = _sparse_labels(real_labels)
        tf.debugging.assert_rank_at_least(synthetic_images, 1)
        tf.debugging.assert_rank_at_least(real_images, 1)
        tf.debugging.assert_equal(tf.shape(synthetic_images)[0], tf.shape(synthetic_targets)[0])
        tf.debugging.assert_equal(tf.shape(real_images)[0], tf.shape(real_targets)[0])
        tf.debugging.assert_positive(tf.shape(synthetic_images)[0])
        tf.debugging.assert_positive(tf.shape(real_images)[0])
        classifier = classifier_factory()
        # Explicit factories avoid guessing how arbitrary project models should be cloned or compiled.
        if not isinstance(classifier, tf.keras.Model) or getattr(classifier, "optimizer", None) is None:
            raise ValueError("classifier_factory must return a fresh compiled Keras model.")
        # Reusing a trained optimizer would turn successive TSTR runs into continued training.
        if int(classifier.optimizer.iterations.numpy()) != 0:
            raise ValueError("classifier_factory returned an already-trained classifier.")
        self.reset_state()
        classifier.fit(
            synthetic_images, synthetic_targets, 
            batch_size=batch_size, epochs=epochs, verbose=verbose
        )
        # A fit call with no optimizer updates does not constitute synthetic training.
        if int(classifier.optimizer.iterations.numpy()) == 0:
            raise ValueError("TSTR requires at least one classifier training update.")
        # A factory may reuse this metric in compile(metrics=...); discard all training observations.
        self.reset_state()
        return super().evaluate(real_images, real_targets, classifier, batch_size=batch_size)
