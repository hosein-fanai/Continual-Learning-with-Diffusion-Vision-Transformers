"""Focused regression checks for LayerDict."""

import unittest
import tensorflow as tf
from tensorflow.keras import layers
from diffusion.layers.convolution.stage import LayerDict
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Check mapping behavior, tracking, validation, and serialization.

    Args:
        None.

    Returns:
        dict[str, str]: One success entry after all checks pass.
    """

    first = layers.Dense(4, name="first")
    second = layers.Dense(2, name="second")
    stage = LayerDict(
        {"first": first, "second": second}, 
        execution_order=("second", "first"), 
        name="stage_probe"
    )
    assert list(stage) == ["second", "first"]
    assert stage["first"] is first and "second" in stage
    assert stage.get("missing") is None
    stage["third"] = layers.Dense(1, name="third")
    assert list(stage) == ["second", "first", "third"]

    x = tf.ones((2, 3))
    first(x)
    second(first(x))
    assert len(stage.trainable_variables) == 4

    clone = LayerDict.from_config(stage.get_config())
    assert list(clone) == ["second", "first", "third"]
    assert isinstance(clone["first"], layers.Dense)

    try:
        LayerDict({"a": first}, execution_order=tuple(["missing"]))
    except ValueError:
        pass
    # This invalid case should already have raised: Invalid execution orders must fail.
    else:
        raise AssertionError("Invalid execution orders must fail.")

    return {"LayerDict": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"LayerDict": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
