"""Check conditional label agreement and independent synthetic-training evaluation."""

import unittest

import tensorflow as tf

from common.metrics.conditional_label_consistency import ConditionalLabelConsistency
from common.metrics.tstr import TSTR


class LabelReplayMetricTests(unittest.TestCase):
    """Exercise exact labels, metric accumulation and fresh TSTR classifiers."""

    def test_weighted_accuracy_and_reset(self) -> None:
        """Accumulate example weights rather than averaging batch accuracies."""

        metric = ConditionalLabelConsistency(dtype="float64")
        metric.update_state([0, 1], [[2., 1.], [2., 1.]], sample_weight=[1., 3.])
        metric.update_state([[1.]], [[0., 1.]], sample_weight=2.)
        self.assertAlmostEqual(float(metric.result()), 0.5)
        metric.reset_state()
        self.assertEqual(float(metric.result()), 0.)

    def test_invalid_labels_and_prediction_alignment(self) -> None:
        """Reject fractional, negative, out-of-range and structurally misaligned labels."""

        cases = [
            ([0.5], [[1., 0.]]), 
            ([-1], [[1., 0.]]), 
            ([2], [[1., 0.]]), 
            ([[0, 1]], [[1., 0.]]), 
            ([0, 1], [[1., 0.]])
        ]
        for labels, predictions in cases:
            with self.subTest(labels=labels), self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                ConditionalLabelConsistency().update_state(labels, predictions)

    def test_eager_evaluation_uses_inference_and_preserves_state(self) -> None:
        """Batch prediction uses inference mode and leaves prior accumulated counts intact."""

        modes = []

        def classifier(images: tf.Tensor, training: bool = False) -> tf.Tensor:
            """Return supplied score rows while recording the requested inference mode."""

            modes.append(training)
            return images

        metric = ConditionalLabelConsistency()
        metric.update_state([0], [[0., 1.]])
        result = metric.evaluate([[2., 1.], [1., 2.], [3., 1.]], [0, 1, 0], classifier, batch_size=2)
        self.assertAlmostEqual(float(result), 0.75)
        self.assertEqual(modes, [False, False])
        with self.assertRaises(tf.errors.InvalidArgumentError):
            metric.evaluate([[2., 1.]], [0, 1], classifier)
        with self.assertRaises(ValueError):
            metric.evaluate([[2., 1.]], [0], classifier, batch_size=-1)

    def test_nonfinite_classifier_scores_are_rejected(self) -> None:
        """NaN and infinite logits cannot contribute apparently valid class decisions."""

        metric = ConditionalLabelConsistency()
        metric.update_state([0], [[1., 0.]])
        for invalid in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(score=invalid), self.assertRaises(tf.errors.InvalidArgumentError):
                metric.update_state([0], [[invalid, 0.]])
            self.assertEqual(float(metric.total), 1.)
            self.assertEqual(float(metric.count), 1.)

    def test_accumulator_dtype_preserves_classifier_decisions(self) -> None:
        """A float32 accumulator must preserve class differences present in float64 scores."""

        metric = ConditionalLabelConsistency(dtype="float32")
        metric.update_state([1], tf.constant([[1., 1. + 1e-8]], dtype=tf.float64))
        metric.update_state([1], tf.constant([[0, 1]], dtype=tf.int32))
        self.assertEqual(float(metric.result()), 1.)
        with self.assertRaises(TypeError):
            metric.update_state([1], tf.constant([[False, True]]))

    def test_invalid_graph_updates_preserve_both_accumulators(self) -> None:
        """Failed traced validation must not race a correct-count or example-count mutation."""

        metric = ConditionalLabelConsistency()
        metric.update_state([0], [[1., 0.]])

        @tf.function(input_signature=[
            tf.TensorSpec([None], tf.float32), 
            tf.TensorSpec([None, None], tf.float32)
        ])
        def update(labels: tf.Tensor, scores: tf.Tensor) -> tf.Tensor:
            """Reuse one dynamic graph for valid and invalid label/score populations."""

            metric.update_state(labels, scores)
            return metric.result()

        cases = [
            ([0.5], [[1., 0.]]), 
            ([2.], [[1., 0.]]), 
            ([0., 1.], [[1., 0.]]), 
            ([0.], [[float("nan"), 0.]])
        ]
        for labels, scores in cases:
            with self.subTest(labels=labels), self.assertRaises(tf.errors.InvalidArgumentError):
                update(tf.constant(labels), tf.constant(scores))
            self.assertEqual(float(metric.total), 1.)
            self.assertEqual(float(metric.count), 1.)

    def test_graph_update_and_serialization(self) -> None:
        """Ordinary metric updates trace and both public metric types round-trip their configs."""

        metric = ConditionalLabelConsistency(dtype="float64")

        @tf.function
        def update(labels: tf.Tensor, scores: tf.Tensor) -> tf.Tensor:
            """Update the running metric inside a traced model-style step."""

            metric.update_state(labels, scores)
            return metric.result()

        self.assertEqual(float(update(tf.constant([0, 1]), tf.constant([[1., 0.], [0., 1.]]))), 1.)
        for original in [metric, TSTR(dtype="float64", name="replay_accuracy")]:
            restored = tf.keras.metrics.deserialize(tf.keras.metrics.serialize(original))
            self.assertIs(type(restored), type(original))
            self.assertEqual(restored.name, original.name)
            self.assertEqual(restored.dtype, original.dtype)
            self.assertEqual(float(restored.result()), 0.)

    def test_tstr_fits_fresh_classifiers_on_synthetic_data(self) -> None:
        """Separate runs train separate models and score only the held-out real labels."""

        classifiers = []

        def factory() -> tf.keras.Model:
            """Build a zero-initialized two-class classifier for an analytic one-step fit."""

            classifier = tf.keras.Sequential([
                tf.keras.layers.Input(shape=tuple([1])), 
                tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros")
            ])
            classifier.compile(
                optimizer=tf.keras.optimizers.SGD(learning_rate=0.1), 
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            )
            classifiers.append(classifier)
            return classifier

        metric = TSTR()
        synthetic = [[-2.], [-1.], [1.], [2.]]
        labels = [0, 0, 1, 1]
        self.assertEqual(float(metric.evaluate(synthetic, labels, [[-3.], [3.]], [0, 1], factory, batch_size=4)), 1.)
        self.assertEqual(float(metric.evaluate(synthetic, labels, [[-3.], [3.]], [1, 0], factory, batch_size=4)), 0.)
        self.assertEqual(len(classifiers), 2)
        self.assertIsNot(classifiers[0], classifiers[1])
        self.assertEqual([int(model.optimizer.iterations.numpy()) for model in classifiers], [1, 1])
        with self.assertRaisesRegex(ValueError, "already-trained"):
            metric.evaluate(synthetic, labels, [[-3.], [3.]], [0, 1], lambda: classifiers[0], batch_size=4)

    def test_tstr_rejects_invalid_training_labels_before_factory(self) -> None:
        """Fractional synthetic conditioning labels cannot silently reach classifier fitting."""

        with self.assertRaises(tf.errors.InvalidArgumentError):
            TSTR().evaluate([[0.]], [0.5], [[0.]], [0], lambda: None)

    def test_tstr_discards_training_counts_when_used_as_compiled_metric(self) -> None:
        """Reusing the evaluator during fit must not mix synthetic accuracy into real-test accuracy."""

        metric = TSTR()

        def factory() -> tf.keras.Model:
            """Compile a fresh classifier that reports the same TSTR tracker while training."""

            classifier = tf.keras.Sequential([
                tf.keras.layers.Input(shape=tuple([1])), 
                tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros")
            ])
            classifier.compile(
                optimizer=tf.keras.optimizers.SGD(learning_rate=0.1), 
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), 
                metrics=[metric]
            )
            return classifier

        result = metric.evaluate(
            [[-2.], [-1.], [1.], [2.]], [0, 0, 1, 1], 
            [[-3.], [3.]], [1, 0], factory, batch_size=4
        )
        self.assertEqual(float(result), 0.)
        self.assertEqual(float(metric.count), 2.)

    def test_tstr_rejects_fit_without_training_updates(self) -> None:
        """A zero-epoch fit cannot produce a misleading synthetic-training score."""

        def factory() -> tf.keras.Model:
            """Return an untrained compiled classifier whose zero-epoch fit performs no updates."""

            classifier = tf.keras.Sequential([
                tf.keras.layers.Input(shape=tuple([1])), 
                tf.keras.layers.Dense(2)
            ])
            classifier.compile(
                optimizer="sgd", 
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            )
            return classifier

        with self.assertRaisesRegex(ValueError, "at least one classifier training update"):
            TSTR().evaluate([[0.]], [0], [[0.]], [0], factory, epochs=0)
