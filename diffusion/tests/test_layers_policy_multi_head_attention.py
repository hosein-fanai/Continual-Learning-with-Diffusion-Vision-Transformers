"""Focused regression checks for PolicyMultiHeadAttention."""

import unittest
import numpy as np
from diffusion.layers.policy_multi_head_attention import PolicyMultiHeadAttention
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Check analytical single-head attention and registered config reconstruction."""

    import tensorflow as tf


    attention = PolicyMultiHeadAttention(num_heads=1, key_dim=2, use_bias=False, 
                                         dtype="float64", name="attention_policy_probe")
    inputs = tf.constant([[[1., 0.], [0., 1.]]], dtype=tf.float64)
    attention(inputs, inputs, training=False)
    assert all(weight.dtype == tf.float64 for weight in attention.weights)
    projections = [np.eye(2).reshape(2, 1, 2)] * 3 + [np.eye(2).reshape(1, 2, 2)]
    attention.set_weights(projections)
    diagonal = np.exp(1. / np.sqrt(2.))
    expected = np.array([[[diagonal, 1.], [1., diagonal]]]) / (diagonal + 1.)
    np.testing.assert_allclose(attention(inputs, inputs).numpy(), expected, atol=1e-12, rtol=1e-12)
    clone = tf.keras.layers.deserialize(tf.keras.layers.serialize(attention))
    clone(inputs, inputs, training=False)
    clone.set_weights(attention.get_weights())
    assert [weight.name for weight in clone.weights] == [weight.name for weight in attention.weights]
    np.testing.assert_array_equal(clone(inputs, inputs).numpy(), attention(inputs, inputs).numpy())
    return {"PolicyMultiHeadAttention": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"PolicyMultiHeadAttention": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
