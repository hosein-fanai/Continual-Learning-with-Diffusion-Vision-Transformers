"""Check generative feature metrics against independent finite-sample references."""

import unittest

import numpy as np
import tensorflow as tf

from common.metrics import FID, KID, GenerativePrecisionRecall


def _kid_reference(real: np.ndarray, generated: np.ndarray) -> float:
    """Calculate the unbiased cubic-kernel MMD directly with NumPy."""

    dimension = real.shape[1]
    real_kernel = (real @ real.T / dimension + 1.0) ** 3
    generated_kernel = (generated @ generated.T / dimension + 1.0) ** 3
    cross_kernel = (real @ generated.T / dimension + 1.0) ** 3
    real_count = len(real)
    generated_count = len(generated)
    real_term = (real_kernel.sum() - np.trace(real_kernel)) / (
        real_count * (real_count - 1)
    )
    generated_term = (generated_kernel.sum() - np.trace(generated_kernel)) / (
        generated_count * (generated_count - 1)
    )
    return float(real_term + generated_term - 2.0 * cross_kernel.mean())


def _precision_recall_reference(
    real: np.ndarray, generated: np.ndarray, num_neighbors: int
) -> dict[str, float]:
    """Use explicit all-pairs distances and exclude each point only from itself."""

    real_distances = np.sum((real[:, None] - real[None, :]) ** 2, axis=-1)
    generated_distances = np.sum(
        (generated[:, None] - generated[None, :]) ** 2, axis=-1
    )
    cross_distances = np.sum((real[:, None] - generated[None, :]) ** 2, axis=-1)
    np.fill_diagonal(real_distances, np.inf)
    np.fill_diagonal(generated_distances, np.inf)
    real_radii = np.sort(real_distances, axis=1)[:, num_neighbors - 1]
    generated_radii = np.sort(generated_distances, axis=1)[:, num_neighbors - 1]
    precision = np.any(cross_distances <= real_radii[:, None], axis=0).mean()
    recall = np.any(cross_distances <= generated_radii[None, :], axis=1).mean()
    return {"precision": float(precision), "recall": float(recall)}


class GenerativeFeatureMetricTests(unittest.TestCase):
    """Exercise pooled population statistics, graph execution, and state boundaries."""

    def make_metrics(self) -> list[tf.keras.metrics.Metric]:
        """Build small metrics whose chunk boundaries split the test populations."""

        return [
            FID(feature_dim=2, dtype="float64"), 
            KID(feature_dim=2, max_samples=16, block_size=2, dtype="float64"), 
            GenerativePrecisionRecall(
                feature_dim=2, max_samples=16, num_neighbors=1, 
                block_size=2, dtype="float64"
            )
        ]

    def assert_metric_equal(self, actual: object, expected: object) -> None:
        """Compare scalar scores or both named manifold coverage scores."""

        # Manifold precision and recall expose separate named scalar results.
        if isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-7, atol=1e-8)
        # FID and KID each expose one scalar result.
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)

    def test_fid_matches_diagonal_gaussian_formula(self) -> None:
        """Match diagonal covariance algebra without a matrix-square-root reference."""

        real = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]])
        generated = real * np.array([2.0, 0.5]) + np.array([3.0, -2.0])
        metric = FID(feature_dim=2, dtype="float64")
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), 13.0 + 4.0 / 3.0)

    def test_fid_uses_unbiased_covariance_for_unequal_populations(self) -> None:
        """Use separate sample counts and the n-minus-one covariance denominator."""

        real = np.array([[-1.0], [0.0], [1.0]])
        generated = np.array([[2.0], [4.0]])
        metric = FID(feature_dim=1, dtype="float64")
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), 9.0 + (1.0 - np.sqrt(2.0)) ** 2)

    def test_fid_handles_noncommuting_covariances(self) -> None:
        """A two-dimensional closed form checks the covariance product square root."""

        real = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]])
        generated = real @ np.array([[1.0, 1.0], [0.0, 1.0]])
        metric = FID(feature_dim=2, dtype="float64")
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), (22.0 - 4.0 * np.sqrt(29.0)) / 3.0)

    def test_fid_handles_singular_and_identical_covariances(self) -> None:
        """Constant feature coordinates do not require a positive-definite covariance."""

        real = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
        metric = FID(feature_dim=2, dtype="float64")
        metric.update_state(real, real + np.array([3.0, 4.0]))
        self.assert_metric_equal(metric.result(), 25.0)
        metric.reset_state()
        metric.update_state(real, real)
        self.assert_metric_equal(metric.result(), 0.0)

    def test_kid_matches_independent_unbiased_estimator(self) -> None:
        """Include every cross pair and exclude only within-population diagonal terms."""

        real = np.array([[-1.0, 0.5], [0.0, 1.0], [1.0, -0.5]])
        generated = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, -1.0], [0.5, 0.5]])
        metric = KID(feature_dim=2, max_samples=8, block_size=2, dtype="float64")
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), _kid_reference(real, generated))

    def test_kid_preserves_negative_unbiased_estimates(self) -> None:
        """An identical finite population can have a negative unbiased MMD estimate."""

        real = np.array([[-1.0], [0.0], [1.0]])
        metric = KID(feature_dim=1, max_samples=4, block_size=2, dtype="float64")
        metric.update_state(real, real)
        expected = _kid_reference(real, real)
        self.assertLess(expected, 0.0)
        self.assert_metric_equal(metric.result(), expected)

    def test_precision_recall_identical_and_disjoint_populations(self) -> None:
        """Identical supports score one and separated small manifolds score zero."""

        real = np.array([[0.0], [1.0], [2.0]])
        metric = GenerativePrecisionRecall(
            feature_dim=1, max_samples=8, num_neighbors=1, block_size=2, dtype="float64"
        )
        metric.update_state(real, real)
        self.assert_metric_equal(metric.result(), {"precision": 1.0, "recall": 1.0})
        metric.reset_state()
        metric.update_state(real, real + 10.0)
        self.assert_metric_equal(metric.result(), {"precision": 0.0, "recall": 0.0})

    def test_precision_recall_retains_duplicate_neighbors(self) -> None:
        """Exclude self indices while retaining distinct examples at zero distance."""

        real = np.array([[0.0], [0.0], [0.0]])
        generated = np.array([[0.0], [0.0], [4.0]])
        metric = GenerativePrecisionRecall(
            feature_dim=1, max_samples=8, num_neighbors=1, block_size=2, dtype="float64"
        )
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), {"precision": 2.0 / 3.0, "recall": 1.0})

    def test_precision_recall_distinguishes_fidelity_from_coverage(self) -> None:
        """A narrow generated support has high precision but misses real variation."""

        real = np.array([[0.0], [1.0], [2.0], [3.0]])
        generated = np.array([[0.0], [0.1], [0.2]])
        metric = GenerativePrecisionRecall(
            feature_dim=1, max_samples=8, num_neighbors=1, block_size=2, dtype="float64"
        )
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), {"precision": 1.0, "recall": 0.25})

    def test_precision_recall_matches_independent_neighbor_reference(self) -> None:
        """Use the requested kth neighbor across multiple unequal-size distance blocks."""

        real = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0], [4.0, 1.0], [5.0, 0.0]])
        generated = np.array([[0.0, 0.5], [0.5, 0.0], [1.0, 0.0], [7.0, 0.0]])
        metric = GenerativePrecisionRecall(
            feature_dim=2, max_samples=8, num_neighbors=2, block_size=2, dtype="float64"
        )
        metric.update_state(real, generated)
        self.assert_metric_equal(metric.result(), _precision_recall_reference(real, generated, 2))

    def test_updates_pool_unequal_populations_independently(self) -> None:
        """Results depend on pooled examples rather than arbitrary input batch partitions."""

        real = np.array([
            [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0], 
            [2.0, 1.0], [1.0, 2.0], [-1.0, -2.0]
        ])
        generated = np.array([[0.0, 0.5], [0.5, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
        for whole, partitioned in zip(self.make_metrics(), self.make_metrics()):
            with self.subTest(metric=type(whole).__name__):
                whole.update_state(real, generated)
                partitioned.update_state(real[:3], generated[:2])
                partitioned.update_state(real[3:], generated[2:])
                expected = whole.result()
                self.assert_metric_equal(partitioned.result(), expected)
                self.assert_metric_equal(partitioned.result(), expected)

    def test_reset_discards_all_previous_population_state(self) -> None:
        """Reset counts and statistics so stale buffered examples cannot affect a new score."""

        real = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        generated = np.array([[0.5, 0.5], [1.0, 0.5], [0.5, 1.0]])
        for metric, fresh in zip(self.make_metrics(), self.make_metrics()):
            with self.subTest(metric=type(metric).__name__):
                metric.update_state(real + 9.0, generated - 4.0)
                metric.reset_state()
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.result()
                metric.update_state(real, generated)
                fresh.update_state(real, generated)
                self.assert_metric_equal(metric.result(), fresh.result())

    def test_result_requires_enough_examples_from_both_populations(self) -> None:
        """A score remains undefined until both covariance or neighborhood samples exist."""

        for metric in self.make_metrics():
            with self.subTest(metric=type(metric).__name__):
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.result()
                metric.update_state([[0.0, 0.0]], [[1.0, 1.0], [2.0, 2.0]])
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.result()
                metric.reset_state()
                metric.update_state([[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0]])
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.result()

    def test_precision_recall_requires_more_examples_than_neighbors(self) -> None:
        """Self exclusion leaves only n-minus-one eligible neighbor indices."""

        metric = GenerativePrecisionRecall(
            feature_dim=1, max_samples=8, num_neighbors=3, block_size=2
        )
        metric.update_state([[0.0], [1.0], [2.0]], [[0.0], [1.0], [2.0], [3.0]])
        with self.assertRaises(tf.errors.InvalidArgumentError):
            metric.result()

    def test_updates_reject_weights_shapes_and_nonfinite_features(self) -> None:
        """Reject unsupported weighting and invalid feature representations at ingestion."""

        valid = np.array([[0.0, 0.0], [1.0, 1.0]])
        for metric in self.make_metrics():
            with self.subTest(metric=type(metric).__name__):
                with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                    metric.update_state(valid, valid, sample_weight=[1.0, 1.0])
                for invalid in (
                    np.array([0.0, 1.0]), np.zeros((2, 3)), 
                    np.array([[np.nan, 0.0], [1.0, 1.0]]), 
                    np.array([[0.0, np.inf], [1.0, 1.0]])
                ):
                    with self.subTest(shape=invalid.shape):
                        with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                            metric.update_state(invalid, valid)
                        with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                            metric.update_state(valid, invalid)

    def test_buffer_overflow_does_not_partially_update_either_population(self) -> None:
        """Capacity failure is explicit and leaves the prior complete score intact."""

        real = np.array([[0.0], [1.0]])
        generated = np.array([[0.25], [0.75]])
        metrics = [
            KID(feature_dim=1, max_samples=3, block_size=2, dtype="float64"), 
            GenerativePrecisionRecall(
                feature_dim=1, max_samples=3, num_neighbors=1, block_size=2, dtype="float64"
            )
        ]
        for metric in metrics:
            with self.subTest(metric=type(metric).__name__):
                metric.update_state(real, generated)
                expected = metric.result()
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.update_state(real, generated[:1])
                self.assert_metric_equal(metric.result(), expected)
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    metric.update_state(real[:1], generated)
                self.assert_metric_equal(metric.result(), expected)

    def test_config_roundtrip_preserves_options_and_metric_behavior(self) -> None:
        """Keras reconstruction preserves public controls without retaining accumulated data."""

        real = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        generated = np.array([[0.5, 0.5], [1.0, 0.5], [0.5, 1.0]])
        for metric in self.make_metrics():
            with self.subTest(metric=type(metric).__name__):
                self.assertIsInstance(metric, tf.keras.metrics.Metric)
                metric.update_state(real, generated)
                restored_metrics = [
                    type(metric).from_config(metric.get_config()), 
                    tf.keras.metrics.deserialize(tf.keras.metrics.serialize(metric))
                ]
                for restored in restored_metrics:
                    self.assertIs(type(restored), type(metric))
                    self.assertEqual(restored.get_config(), metric.get_config())
                    with self.assertRaises(tf.errors.InvalidArgumentError):
                        restored.result()
                    restored.update_state(real, generated)
                    self.assert_metric_equal(restored.result(), metric.result())

    def test_graph_rejects_nonfinite_population_without_partial_updates(self) -> None:
        """Neither population can change before both feature tensors pass finite checks."""

        valid = np.array([[0.0, 0.0], [1.0, 1.0]])
        invalid = np.array([[np.nan, 0.0], [1.0, 1.0]])
        for metric in self.make_metrics():
            with self.subTest(metric=type(metric).__name__):
                metric.update_state(valid, valid)
                expected_state = [variable.numpy().copy() for variable in metric.variables]

                @tf.function(input_signature=[
                    tf.TensorSpec([None, 2], tf.float64), 
                    tf.TensorSpec([None, 2], tf.float64)
                ])
                def update(real_batch: tf.Tensor, generated_batch: tf.Tensor) -> object:
                    """Expose update and result dependencies in the same executable graph."""

                    metric.update_state(real_batch, generated_batch)
                    return metric.result()

                for real, generated in ((invalid, valid), (valid, invalid)):
                    with self.assertRaises(tf.errors.InvalidArgumentError):
                        update(real, generated)
                    for actual, expected in zip(metric.variables, expected_state):
                        np.testing.assert_array_equal(actual.numpy(), expected)

    def test_graph_accumulation_matches_eager_pooled_result(self) -> None:
        """A reusable TensorFlow graph accepts independent dynamic population batch sizes."""

        real = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
        generated = np.array([[0.5, 0.5], [1.0, 0.5], [0.5, 1.0], [2.0, 0.0]])
        for metric, eager in zip(self.make_metrics(), self.make_metrics()):
            with self.subTest(metric=type(metric).__name__):
                @tf.function(input_signature=[
                    tf.TensorSpec([None, 2], tf.float64), 
                    tf.TensorSpec([None, 2], tf.float64)
                ])
                def update(real_batch: tf.Tensor, generated_batch: tf.Tensor) -> object:
                    """Accumulate both populations and obtain a graph-compatible result."""

                    metric.update_state(real_batch, generated_batch)
                    return metric.result()

                update(real[:3], generated[:2])
                actual = update(real[3:], generated[2:])
                eager.update_state(real, generated)
                self.assert_metric_equal(actual, eager.result())


# Run this focused test module only when invoked directly.
if __name__ == "__main__":
    unittest.main()
