"""Regression checks for raw-network validation callbacks."""

from typing import Any

from diffusion.callbacks.raw_network_validation import RawNetworkValidation
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test raw-network evaluation and log mutation semantics.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry mapping after tensor/dataset-style target storage,
        evaluation arguments, metric prefixing, and empty-log behavior checks.
    """

    from types import SimpleNamespace
    from unittest.mock import Mock


    validation_x = [1, 2]
    validation_y = [0, 1]
    evaluate = Mock(return_value={"loss": 0.25, "accuracy": 0.75})
    callback = RawNetworkValidation(validation_x, validation_y)
    callback.set_model(SimpleNamespace(evaluate=evaluate))
    logs = {"loss": 1.0}
    result = callback.on_epoch_end(3, logs)
    assert result is None
    assert logs == {
        "loss": 1.0, 
        "val_raw_loss": 0.25, 
        "val_raw_accuracy": 0.75 
    }
    evaluate.assert_called_once_with(
        x=validation_x, 
        y=validation_y, 
        network_name="raw", 
        return_dict=True, 
        verbose=0 
    )

    dataset_like = [("x", "y")]
    dataset_evaluate = Mock(return_value={"noise_loss": 0.5})
    dataset_callback = RawNetworkValidation(dataset_like)
    dataset_callback.set_model(SimpleNamespace(evaluate=dataset_evaluate))
    assert dataset_callback.on_epoch_end(0, None) is None
    dataset_evaluate.assert_called_once_with(
        x=dataset_like, 
        y=None, 
        network_name="raw", 
        return_dict=True, 
        verbose=0 
    )

    empty_logs = {}
    dataset_callback.on_epoch_end(1, empty_logs)
    assert empty_logs == {"val_raw_noise_loss": 0.5}

    class V2StyleModel:
        """Record evaluation arguments using the classifier-V2 positional control layout.

        Attributes:
            call (tuple[bool, str | None, dict[str, Any]] | None): Last evaluation
                control values and keyword data, or None before evaluation.
        """

        def __init__(self) -> None:
            """Initialize an empty evaluation-call record for the callback regression.

            Returns:
                None: The new model double has call=None.
            """

            self.call = None

        def evaluate(
            self, 
            eval_both: bool = False, 
            test_part: str | None = None, 
            **kwargs: Any
        ) -> dict[str, float]:
            """Record controls and keyword inputs, then return a fixed validation loss.

            Args:
                eval_both (bool): Whether the caller requests both model branches.
                    Defaults to False; recorded without changing the fixed output.
                    Defaults to ``False``.
                test_part (str | None): Optional evaluated branch selector. Defaults to
                    None; recorded without selecting a real network.
                    Defaults to ``None``.
                **kwargs (Any): Evaluation data and Keras options, retained in call for
                    assertions about keyword forwarding.

            Returns:
                dict[str, float]: A new mapping containing loss=0.125.
            """

            self.call = (eval_both, test_part, kwargs)
            return {"loss": 0.125}

    v2_model = V2StyleModel()
    v2_callback = RawNetworkValidation(validation_x, validation_y)
    v2_callback.set_model(v2_model)
    v2_logs = {}
    v2_callback.on_epoch_end(0, v2_logs)
    assert v2_model.call == (
        True, 
        None, 
        {
            "x": validation_x, 
            "y": validation_y, 
            "network_name": "raw", 
            "verbose": 0, 
            "return_dict": True
        }
    )
    assert v2_logs == {"val_raw_loss": 0.125}

    return {"RawNetworkValidation": "passed"}


class RawNetworkValidationTests(DiffusionSelfTestCase):
    """Expose the preserved regression suite to unittest discovery."""

    def test_self_tests(self) -> None:
        """Require every original class result to report success."""

        self.assertEqual(run_self_tests(), {"RawNetworkValidation": "passed"})
