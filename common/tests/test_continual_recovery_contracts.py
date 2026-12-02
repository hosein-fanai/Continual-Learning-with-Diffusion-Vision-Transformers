"""Check exact continual budgets and behavior-aware compile recovery identities."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf

from common.learner import _run_continual_tasks
from common.recovery import _recovery_descriptor, compile_recovery_descriptor, fingerprint_state
from common.tests import test_continual_integration
from diffusion import DiffusionModel


def _scaled_loss(scale: float) -> object:
    """Create an immutable-capture loss without external runtime dependencies.

    Args:
        scale (float): Multiplicative loss coefficient.

    Returns:
        loss (object): Tensor-compatible callable with the captured coefficient.
    """

    def loss(y_true: object, y_pred: object) -> object:
        """Return scaled squared residuals for tensor or scalar inputs.

        Args:
            y_true (object): Reference values.
            y_pred (object): Corresponding predictions.

        Returns:
            residuals (object): Elementwise scaled squared errors.
        """

        return scale * (y_true - y_pred) ** 2

    return loss


class ContinualBudgetTests(unittest.TestCase):
    """Reject altered or empty budgets before runtime, data, or model mutation."""

    def test_default_diffusion_metrics_preserve_existing_recovery_identity(self) -> None:
        """A default wrapper fingerprints like one saved before reconstruction metrics were added."""

        model = test_continual_integration.ContinualIntegrationTests._generator()
        self.addCleanup(tf.keras.backend.clear_session)
        config = model.get_config()
        added = {
            "fid_loss_coef", "kid_loss_coef", "force_test_image_loss", "force_test_fid", "force_test_kid", 
            "use_test_precision", "use_test_recall", "use_test_conditional_label_consistency", "use_test_tstr", 
            "image_metric_feature_extractor_path", "image_metric_classifier_path", "tstr_classifier_path"
        }
        self.assertTrue(added <= config.keys())
        actual = _recovery_descriptor(model)
        legacy = {key: value for key, value in config.items() if key not in added}
        with patch.object(model, "get_config", return_value=legacy):
            self.assertEqual(_recovery_descriptor(model), actual)
        no_image_validation = {**config, "force_test_image_loss": False}
        with patch.object(model, "get_config", return_value=no_image_validation):
            self.assertNotEqual(_recovery_descriptor(model), actual)

    def test_recovery_authenticates_the_loaded_feature_model(self) -> None:
        """Replacing a feature model at the same path changes only subsequently loaded evaluators."""

        model = test_continual_integration.ContinualIntegrationTests._generator()
        self.addCleanup(tf.keras.backend.clear_session)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.keras"
            feature_model = tf.keras.Sequential([
                tf.keras.Input(shape=(2, 2, 1)), tf.keras.layers.Flatten(), 
                tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones")
            ])
            feature_model.save(path)
            settings = {**model.get_config(), "force_test_fid": True, "image_metric_feature_extractor_path": str(path)}
            first = DiffusionModel.from_config(settings)
            original = _recovery_descriptor(first)["config"]["image_metric_feature_extractor_path"]
            feature_model.layers[-1].set_weights([np.zeros((4, 1), dtype="float32")])
            feature_model.save(path)
            second = DiffusionModel.from_config(settings)
            changed = _recovery_descriptor(second)["config"]["image_metric_feature_extractor_path"]
            self.assertEqual(original, _recovery_descriptor(first)["config"]["image_metric_feature_extractor_path"])
            self.assertEqual(original["topology"], changed["topology"])
            self.assertNotEqual(original["weights"], changed["weights"])

    def test_invalid_budgets_fail_before_runtime(self) -> None:
        """Reject zeros, negative counts, fractions, strings and booleans.

        Returns:
            result (None): Every invalid count fails before any setup side effect.
        """

        for name in ("replay_candidate_multiplier", "optimizer_steps_per_epoch"):
            for value in (0, -1, 1.9, 1.0, True, np.bool_(True), "2"):
                with self.subTest(value=value, name=name):
                    loader = Mock()
                    with patch("common.learner.configure_runtime") as runtime:
                        with self.assertRaisesRegex(ValueError, name + " must be a positive integer"):
                            _run_continual_tasks(class_num=2, load_dataset_fn=loader, **{name: value})
                    runtime.assert_not_called()
                    loader.assert_not_called()

    def test_valid_integer_and_optional_budgets_reach_runtime(self) -> None:
        """Preserve positive Python/NumPy integers and the omitted update budget.

        Returns:
            result (None): Valid values pass validation and reach the setup boundary.
        """

        for options in (
            {"replay_candidate_multiplier": 1, "optimizer_steps_per_epoch": None}, 
            {"replay_candidate_multiplier": np.int64(2), "optimizer_steps_per_epoch": np.int64(3)}
        ):
            with self.subTest(options=options):
                with patch("common.learner.configure_runtime", side_effect=RuntimeError("runtime boundary")):
                    with self.assertRaisesRegex(RuntimeError, "runtime boundary"):
                        _run_continual_tasks(class_num=2, load_dataset_fn=Mock(), **options)


class CompileRecoveryTests(unittest.TestCase):
    """Authenticate supported callable behavior without restricting ordinary fitting."""

    def test_immutable_loss_capture_changes_checkpoint_identity(self) -> None:
        """Distinguish objectives whose function name and code are otherwise identical.

        Returns:
            result (None): A changed coefficient changes the strict fingerprint.
        """

        first = {"loss": _scaled_loss(1.), "metrics": [_scaled_loss(2.)]}
        same = {"loss": _scaled_loss(1.), "metrics": tuple([_scaled_loss(2.)])}
        changed_loss = {"loss": _scaled_loss(10.), "metrics": [_scaled_loss(2.)]}
        changed_metric = {"loss": _scaled_loss(1.), "metrics": [_scaled_loss(3.)]}
        expected = fingerprint_state(compile_recovery_descriptor(first, strict=True))
        self.assertEqual(expected, fingerprint_state(compile_recovery_descriptor(same, strict=True)))
        for candidate in (changed_loss, changed_metric):
            self.assertNotEqual(expected, fingerprint_state(compile_recovery_descriptor(candidate, strict=True)))

    def test_ordinary_tensorflow_loss_callable_remains_permitted(self) -> None:
        """Keep ordinary callables and reject opaque strict dependencies explicitly.

        Returns:
            result (None): Non-checkpoint descriptors remain unchanged; strict calls
                direct the caller to a configured loss or metric.
        """

        options = {"loss": tf.keras.losses.mse, "metrics": []}
        self.assertEqual(compile_recovery_descriptor(options, strict=False), _recovery_descriptor(options))
        with self.assertRaisesRegex(ValueError, "configured Keras Loss or Metric with get_config"):
            compile_recovery_descriptor(options, strict=True)

    def test_declared_keras_loss_and_metrics_retain_existing_identity(self) -> None:
        """Preserve declarative built-in options used by current checkpoints.

        Returns:
            result (None): Strings and configured Keras objects keep their descriptors.
        """

        for options in (
            {"optimizer": "adam", "loss": "mse", "metrics": ["accuracy"]}, 
            {"loss": tf.keras.losses.MeanSquaredError(), "metrics": [tf.keras.metrics.MeanAbsoluteError()]}
        ):
            self.assertEqual(compile_recovery_descriptor(options, strict=True), _recovery_descriptor(options))


# Direct execution runs the same focused cases as unittest discovery.
if __name__ == "__main__":
    unittest.main()
