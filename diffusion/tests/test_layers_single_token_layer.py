"""Focused regression checks for SingleTokenLayer."""

import unittest
import tensorflow as tf
from diffusion.layers.single_token_layer import SingleTokenLayer
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test trainable and input-backed :class:`SingleTokenLayer` variants.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry mapping after positional, merge, projection, shape,
        gradient, invalid-mode, and documented serialization checks pass.
    """

    import numpy as np


    tf.random.set_seed(123)
    images = tf.zeros((3, 2, 2, 1), dtype=tf.float32)

    learned_with_position = SingleTokenLayer(dim=4, with_pos_embed=True)
    positioned = learned_with_position((images, None), training=False)
    assert positioned.shape == (3, 1, 4)
    assert learned_with_position.token.shape == (1, 1, 4)
    assert learned_with_position.pos_embed.shape == (1, 1, 4)
    assert len(learned_with_position.trainable_variables) == 2

    learned_without_position = SingleTokenLayer(dim=4, with_pos_embed=False)
    unbatched = learned_without_position((images, None), training=True)
    assert unbatched.shape == (3, 1, 4)
    assert learned_without_position.pos_embed is None

    supplied = tf.reshape(tf.range(12, dtype=tf.float32), (3, 4))
    input_token = SingleTokenLayer(
        dim=4, 
        with_pos_embed=False, 
        input_as_token=True
    )
    supplied_result = input_token((images, supplied))
    assert supplied_result.shape == (3, 1, 4)
    assert input_token.token is None and input_token.token_mlp is not None

    supplied_positioned = SingleTokenLayer(
        dim=4, 
        with_pos_embed=True, 
        input_as_token=True
    )
    assert supplied_positioned((images, supplied)).shape == (3, 1, 4)

    concatenated = SingleTokenLayer(
        dim=6, 
        with_pos_embed=True, 
        pos_merger_type="concat"
    )
    assert concatenated((images[:1], None)).shape == (1, 1, 6)
    assert concatenated.output_dim == 6
    batched_concatenated = SingleTokenLayer(
        dim=6, 
        with_pos_embed=True, 
        input_as_token=True, 
        pos_merger_type="concat"
    )
    assert batched_concatenated(
        (images, tf.ones((3, 3)))
    ).shape == (3, 1, 6)
    odd_concatenated = SingleTokenLayer(
        dim=5, 
        with_pos_embed=True, 
        pos_merger_type="concat"
    )
    assert odd_concatenated((images[:1], None)).shape == (1, 1, 4)

    projected = SingleTokenLayer(
        dim=4, 
        with_pos_embed=True, 
        embed_freq_dim=2, 
        mlp_ratio=None, 
        mlp_output_dim=None
    )
    assert projected.token_mlp is not None and projected.pos_embed_mlp is not None
    assert projected((images, None), training=True).shape == (3, 1, 4)
    projected_input = SingleTokenLayer(
        dim=6, 
        with_pos_embed=True, 
        input_as_token=True, 
        pos_merger_type="concat", 
        embed_freq_dim=2
    )
    assert projected_input((images, tf.ones((3, 4)))).shape == (3, 1, 6)
    assert projected_input.output_dim == 6

    with tf.GradientTape() as tape:
        token_output = learned_with_position(
            (images, None), 
            training=True
        )
        loss = tf.reduce_sum(token_output)
    gradients = tape.gradient(loss, learned_with_position.trainable_variables)
    assert gradients and all(gradient is not None for gradient in gradients)

    try:
        SingleTokenLayer(dim=4, pos_merger_type="invalid")
    except ValueError:
        pass
    # This invalid case should already have raised: Invalid positional merge modes must
    # fail.
    else:
        raise AssertionError("Invalid positional merge modes must fail.")

    config = learned_with_position.get_config()
    restored = SingleTokenLayer.from_config(config)
    assert restored.dim == 4 and restored.with_pos_embed

    dtype_layer = SingleTokenLayer(
        dim=4, 
        with_pos_embed=False, 
        dtype="float64"
    )
    dtype_output = dtype_layer((tf.ones((2, 1), dtype=tf.float64), None))
    assert dtype_layer.compute_dtype == "float64"
    assert dtype_output.dtype == tf.float64

    # Without positional broadcasting, this mode legitimately carries the
    # supplied token batch independently of the image batch.
    assert input_token((images, tf.ones((2, 4)))).shape == (2, 1, 4)

    return {"SingleTokenLayer": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"SingleTokenLayer": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
