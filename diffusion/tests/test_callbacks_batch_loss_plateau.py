"""Regression checks for batch-level plateau stopping."""

import numpy as np

from diffusion.callbacks.batch_loss_plateau import BatchLossPlateau
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test initialization and every update branch of :class:`BatchLossPlateau`.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry mapping after patience boundaries, missing logs,
        improvements, minimum deltas, plateau stopping, and scalar conversion.
    """

    from types import SimpleNamespace


    callback = BatchLossPlateau(
        monitor="custom_loss", 
        patience=2, 
        min_delta=0.1
    )
    model = SimpleNamespace(stop_training=False)
    callback.set_model(model)
    assert np.isinf(callback.best) and callback.wait == 0

    callback.on_train_batch_end(0, None)
    callback.on_train_batch_end(1, {})
    callback.on_train_batch_end(2, {"other": 1.0})
    assert np.isinf(callback.best) and callback.wait == 0

    callback.on_train_batch_end(3, {"custom_loss": np.float32(2.0)})
    assert callback.best == 2.0 and callback.wait == 0
    callback.on_train_batch_end(4, {"custom_loss": 1.95})
    assert callback.best == 2.0 and callback.wait == 1
    callback.on_train_batch_end(5, {"custom_loss": 1.9})
    assert callback.wait == 2 and model.stop_training
    model.stop_training = False
    callback.on_train_batch_end(6, {"custom_loss": 1.89})
    assert callback.best == 1.89 and callback.wait == 0
    callback.on_train_batch_end(7, {"custom_loss": 1.9})
    callback.on_train_batch_end(8, {"custom_loss": 2.0})
    assert model.stop_training and callback.wait == 2

    default_callback = BatchLossPlateau(patience=1)
    default_model = SimpleNamespace(stop_training=False)
    default_callback.set_model(default_model)
    default_callback.on_train_batch_end(0, {"noise_loss": 1})
    default_callback.on_train_batch_end(1, {"noise_loss": 1})
    assert default_model.stop_training

    immediate = BatchLossPlateau(patience=0)
    immediate_model = SimpleNamespace(stop_training=False)
    immediate.set_model(immediate_model)
    immediate.on_train_batch_end(0, {"noise_loss": 1.})
    assert not immediate_model.stop_training
    immediate.on_train_batch_end(1, {"noise_loss": 1.})
    assert immediate_model.stop_training

    configured = BatchLossPlateau(min_delta=-0.1)
    assert configured.min_delta == -0.1

    return {"BatchLossPlateau": "passed"}


class BatchLossPlateauTests(DiffusionSelfTestCase):
    """Expose the preserved regression suite to unittest discovery."""

    def test_self_tests(self) -> None:
        """Require every original class result to report success."""

        self.assertEqual(run_self_tests(), {"BatchLossPlateau": "passed"})
