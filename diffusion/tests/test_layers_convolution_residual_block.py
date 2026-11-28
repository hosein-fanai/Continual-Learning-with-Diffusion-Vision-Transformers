"""Focused regression checks for ResidualConvBlock and ResidualConvStack."""

import unittest
import tensorflow as tf
from diffusion.layers.convolution.residual_block import ResidualConvBlock, ResidualConvStack
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run small shape, gradient, conditioning, and config checks.

    Args:
        None.

    Returns:
        dict[str, str]: Success entries for both residual layer classes.
    """

    tf.random.set_seed(101)
    x = tf.random.normal((2, 8, 8, 3))
    condition = tf.random.normal((2, 5))

    block = ResidualConvBlock(
        filters=4, 
        condition_dim=5, 
        dropout_rate=0.1, 
        name="residual_probe" 
    )
    y = block(
        (x, condition), 
        training=True
    )
    assert y.shape == (2, 8, 8, 4)
    assert len(block.trainable_variables) > 0
    assert ResidualConvBlock.from_config(block.get_config())(
        (x, condition), 
        training=False
    ).shape == y.shape

    try:
        ResidualConvStack(filters=6, depth=0)
    except ValueError:
        pass
    # This invalid case should already have raised: An empty residual stack must not lie
    # about width.
    else:
        raise AssertionError("An empty residual stack must not lie about width.")

    stack = ResidualConvStack(
        filters=6, 
        depth=2, 
        use_batch_norm=False, 
        name="stack_probe"
    )
    with tf.GradientTape() as tape:
        tape.watch(x)
        stack_output = stack(x, training=True)
        loss = tf.reduce_sum(stack_output)
    assert stack_output.shape == (2, 8, 8, 6)
    assert tape.gradient(loss, x) is not None

    return {
        "ResidualConvBlock": "passed", 
        "ResidualConvStack": "passed"
    }


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"ResidualConvBlock": "passed", "ResidualConvStack": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
