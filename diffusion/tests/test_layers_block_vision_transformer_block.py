"""Focused regression checks for VisionTransformerBlock."""

import unittest
from diffusion.layers.block.vision_transformer_block import VisionTransformerBlock
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test attention, MLP, residual, mask, and DropPath block behavior.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry mapping after every finite boolean branch and representative
        dimension, training, error, gradient, and serialization case passes.
    """

    import numpy as np
    import tensorflow as tf


    tf.random.set_seed(808)
    x = tf.random.normal((2, 3, 4))
    condition = tf.random.normal((2, 5))

    identity = VisionTransformerBlock(dim=4, num_heads=2, droppath_rate=0.0)
    for training in (None, False, True):
        output = identity((x, condition), training=training)
        assert output.shape == x.shape and output.dtype == tf.float32
        np.testing.assert_allclose(output.numpy(), x.numpy(), atol=1e-6)
    assert identity.key_dim == 2 and identity.query_dim == 4
    assert identity.mha_residual_projector is None
    assert identity.mlp_residual_projector is None

    masks = (
        None, 
        tf.linalg.band_part(tf.ones((3, 3), dtype=tf.bool), -1, 0), 
        tf.ones((2, 3, 3), dtype=tf.float32)
    )
    for gate_query_flag in (False, True):
        for drop_per_sample in (False, True):
            for mlp_ratio in (None, 2):
                block = VisionTransformerBlock(
                    dim=4, 
                    key_dim=1, 
                    value_dim=2, 
                    query_dim=6, 
                    num_heads=2, 
                    gate_query_flag=gate_query_flag, 
                    droppath_rate=0.25, 
                    drop_per_sample=drop_per_sample, 
                    mlp_ratio=mlp_ratio, 
                    mlp_output_dim=3, 
                    ln_no_adaptation=True 
                )
                for mask in masks:
                    output = block(
                        (x, condition), 
                        queries=tf.ones((2, 3, 6)), 
                        values=tf.ones((2, 3, 7)), 
                        mask=mask, 
                        training=True 
                    )
                    assert output.shape == (2, 3, 3)
                    assert tf.reduce_all(tf.math.is_finite(output))
                assert (block.mha_residual_projector is not None)
                assert (block.mlp_residual_projector is not None)
                # Expect a query-width gate in query-gated mode, or an input-width gate
                # otherwise.
                expected_gate = 6 if gate_query_flag else 4
                assert block.mha_layer_norm.gate_dim == expected_gate

    external_values = identity(
        (x, condition), 
        values=tf.ones((2, 5, 4)), 
        training=False
    )
    assert external_values.shape == x.shape
    external_queries = identity(
        (x, condition), 
        queries=tf.ones((2, 3, 4)), 
        training=False
    )
    assert external_queries.shape == x.shape

    resized_self_attention = VisionTransformerBlock(
        dim=4, 
        query_dim=6, 
        num_heads=2, 
        mlp_output_dim=6
    )
    assert resized_self_attention((x, condition)).shape == (2, 3, 6)

    resized_dim_gated_attention = VisionTransformerBlock(
        dim=4, 
        query_dim=6, 
        num_heads=2, 
        gate_query_flag=False, 
        mlp_output_dim=6
    )
    assert resized_dim_gated_attention((x, condition)).shape == (2, 3, 6)

    stochastic = VisionTransformerBlock(
        dim=4, 
        num_heads=2, 
        droppath_rate=0.5, 
        drop_per_sample=False, 
        ln_no_adaptation=True, 
        mlp_activation_func="relu" 
    )
    evaluation = stochastic((x, condition), training=False)
    tf.random.set_seed(809)
    training_output = stochastic((x, condition), training=True)
    assert evaluation.shape == training_output.shape == x.shape

    with tf.GradientTape() as tape:
        gradient_output = identity((x, condition), training=True)
        loss = tf.reduce_sum(gradient_output)
    gradients = tape.gradient(loss, identity.trainable_variables)
    assert gradients and all(gradient is not None for gradient in gradients)

    for configured_probability in (-0.1, 1.0):
        configured = VisionTransformerBlock(dim=4, droppath_rate=configured_probability)
        assert configured.droppath_rate == configured_probability
    try:
        VisionTransformerBlock(dim=4, num_heads=0)
    except (ZeroDivisionError, ValueError):
        pass
    # This invalid case should already have raised: num_heads=0 must fail.
    else:
        raise AssertionError("num_heads=0 must fail.")
    try:
        identity(
            (x, condition), 
            mask=tf.ones((2, 4, 5), dtype=tf.bool) 
        )
    except (tf.errors.InvalidArgumentError, ValueError):
        pass
    # This invalid case should already have raised: An incompatible attention mask must
    # fail.
    else:
        raise AssertionError("An incompatible attention mask must fail.")

    config = identity.get_config()
    restored = VisionTransformerBlock.from_config(config)
    assert restored.dim == 4 and restored.num_heads == 2

    dtype_block = VisionTransformerBlock(
        dim=4, 
        num_heads=2, 
        dtype="float64"
    )
    assert dtype_block.compute_dtype == "float64"
    dtype_output = dtype_block((
        tf.ones((1, 3, 4), dtype=tf.float64), 
        tf.ones((1, 2), dtype=tf.float64)
    ))
    assert dtype_output.dtype == tf.float64

    return {"VisionTransformerBlock": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"VisionTransformerBlock": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
