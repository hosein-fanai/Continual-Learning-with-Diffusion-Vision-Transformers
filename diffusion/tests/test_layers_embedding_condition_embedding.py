"""Focused regression checks for ConditionEmbedding."""

import unittest
import tensorflow as tf
from diffusion.layers.embedding.condition_embedding import ConditionEmbedding
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test learned and sinusoidal :class:`ConditionEmbedding` contracts.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry success mapping after mode, rank, dtype, projection,
        trainability, boundary-error, gradient, and serialization checks.
    """

    learned = ConditionEmbedding(
        dim=4, 
        embed_steps=5, 
        pos_embed_type="new_weight", 
        embed_trainable=False, 
        dtype="float32" 
    )
    ids = tf.constant([0, 2, 4], dtype=tf.int32)
    output = learned(ids, training=False)
    assert output.shape == (3, 4) and output.dtype == tf.float32
    assert learned.embed.trainable
    matrix_output = learned(tf.constant([[0, 1], [3, 4]], dtype=tf.int64))
    assert matrix_output.shape == (2, 2, 4)

    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(learned(ids, training=True))
    gradients = tape.gradient(loss, learned.trainable_variables)
    assert gradients and all(gradient is not None for gradient in gradients)

    for trainable in (False, True):
        sinusoidal = ConditionEmbedding(
            dim=5, 
            embed_steps=6, 
            pos_embed_type="1d_sincos", 
            embed_trainable=trainable 
        )
        values = sinusoidal(tf.constant([0, 5], dtype=tf.int32), training=True)
        assert values.shape == (2, 5)
        assert sinusoidal.embed.trainable is trainable

    automatic_projection = ConditionEmbedding(
        dim=6, 
        embed_freq_dim=4, 
        embed_steps=5, 
        pos_embed_type="1d_sincos" 
    )
    assert automatic_projection.mlp_ratio == 1
    assert automatic_projection.mlp_output_dim == 6
    assert automatic_projection(tf.constant([1, 2])).shape == (2, 6)

    explicit_projection = ConditionEmbedding(
        dim=6, 
        embed_freq_dim=4, 
        embed_steps=5, 
        pos_embed_type="new_weight", 
        mlp_ratio=2, 
        mlp_output_dim=3, 
        mlp_activation_func="relu" 
    )
    assert explicit_projection(tf.constant([1, 2]), training=False).shape == (2, 3)

    try:
        ConditionEmbedding(dim=4, embed_steps=5, pos_embed_type=None)
    except ValueError:
        pass
    # This invalid case should already have raised: A condition lookup requires an
    # initialized table mode.
    else:
        raise AssertionError("A condition lookup requires an initialized table mode.")

    dtype_layer = ConditionEmbedding(
        dim=4, 
        embed_steps=5, 
        pos_embed_type="1d_sincos", 
        dtype="float64" 
    )
    dtype_output = dtype_layer(tf.constant([0, 1], dtype=tf.int32))
    assert dtype_layer.compute_dtype == "float64"
    assert dtype_output.dtype == tf.float64

    for invalid_id in (5, -1):
        try:
            invalid_output = learned(tf.constant([invalid_id], dtype=tf.int32))
        except tf.errors.InvalidArgumentError:
            pass
        else:
            # TensorFlow's Embedding gather documents device-dependent handling
            # for invalid indices; GPU kernels can return a finite row.
            assert invalid_output.shape == (1, 4)
            assert tf.reduce_all(tf.math.is_finite(invalid_output))

    for unsupported_spatial_mode in (
        "1d_interpolate", "1d_learned_interpolate", "2d_sincos", 
        "2d_interpolate", "2d_learned_interpolate"
    ):
        try:
            ConditionEmbedding(
                dim=4, 
                grid_size=2, 
                embed_steps=4, 
                pos_embed_type=unsupported_spatial_mode 
            )
        except ValueError:
            pass
        # This invalid case should already have raised: Spatial table mode must not silently
        # initialize a rank-two condition lookup.
        else:
            raise AssertionError(
                f"Spatial table mode {unsupported_spatial_mode!r} must not "
                "silently initialize a rank-two condition lookup."
            )

    config = learned.get_config()
    restored = ConditionEmbedding.from_config(config)
    assert restored.dim == 4 and restored.embed_steps == 5
    assert restored(tf.constant([0])).shape == (1, 4)

    return {"ConditionEmbedding": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"ConditionEmbedding": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
