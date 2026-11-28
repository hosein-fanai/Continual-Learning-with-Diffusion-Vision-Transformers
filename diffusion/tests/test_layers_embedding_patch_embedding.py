"""Focused regression checks for PatchEmbedding."""

import unittest
import tensorflow as tf
from diffusion.layers.embedding.patch_embedding import PatchEmbedding
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run small image-to-token tests for :class:`PatchEmbedding`.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry success mapping after both projector stems, positional
        merges, BOS shifting, projection, resize, dtype, gradient, invalid
        shape, and serialization checks pass.
    """

    import numpy as np


    tf.random.set_seed(404)
    images = tf.reshape(tf.range(2 * 8 * 8, dtype=tf.float32), (2, 8, 8, 1))

    standard = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        patchify_with_cnn=False, 
        shift_right_token=False, 
        pos_embed_type="new_weight", 
        pos_merger_type="add"
    )
    tokens = standard(images, training=False)
    assert tokens.shape == (2, 16, 4) and tokens.dtype == tf.float32
    assert standard.patch_projector.kernel_size == (2, 2)

    cnn = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        patchify_with_cnn=True, 
        pos_embed_type="2d_sincos"
    )
    cnn_tokens = cnn(images[:, :7, :7, :], training=True)
    assert cnn_tokens.shape == (2, 16, 4)
    assert len(cnn.patch_projector.layers) == 2

    narrow_cnn = PatchEmbedding(
        dim=2, 
        grid_size=4, 
        patch_size=2, 
        patchify_with_cnn=True, 
        pos_embed_type="2d_sincos", 
        pos_merger_type="concat"
    )
    assert narrow_cnn(images[:1]).shape == (1, 16, 2)

    no_position = PatchEmbedding(
        dim=3, 
        grid_size=4, 
        patch_size=2, 
        pos_embed_type=None
    )
    assert no_position(images).shape == (2, 16, 3)
    assert no_position.pos_embed is None
    no_position_concat = PatchEmbedding(
        dim=6, 
        grid_size=4, 
        patch_size=2, 
        pos_embed_type=None, 
        pos_merger_type="concat"
    )
    assert no_position_concat(images).shape == (2, 16, 6)
    assert no_position_concat.output_dim == 6

    concatenated = PatchEmbedding(
        dim=6, 
        grid_size=4, 
        patch_size=2, 
        pos_embed_type="1d_sincos", 
        pos_merger_type="concat" 
    )
    assert concatenated(images).shape == (2, 16, 6)
    assert concatenated.output_dim == 6

    projected = PatchEmbedding(
        dim=6, 
        grid_size=4, 
        patch_size=2, 
        embed_freq_dim=4, 
        pos_embed_type="1d_sincos"
    )
    assert projected(images).shape == (2, 16, 6)
    explicit_projection = PatchEmbedding(
        dim=6, 
        grid_size=4, 
        patch_size=2, 
        embed_freq_dim=4, 
        pos_embed_type="1d_sincos", 
        pos_merger_type="concat", 
        mlp_output_dim=3, 
        mlp_ratio=2 
    )
    assert explicit_projection(images).shape == (2, 16, 6)
    incompatible_projection = PatchEmbedding(
        dim=6, 
        grid_size=4, 
        patch_size=2, 
        embed_freq_dim=4, 
        pos_embed_type="1d_sincos", 
        mlp_output_dim=3 
    )
    try:
        incompatible_projection(images)
    except (tf.errors.InvalidArgumentError, ValueError):
        pass
    # This invalid case should already have raised: Additive content and position widths
    # must match.
    else:
        raise AssertionError("Additive content and position widths must match.")

    resized_positions = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        pos_embed_type="2d_interpolate", 
        pos_interpolation_method="bilinear" 
    )
    smaller = resized_positions(
        tf.ones((1, 4, 4, 1)), 
        output_grid_size=2
    )
    assert smaller.shape == (1, 4, 4)

    shifted = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        shift_right_token=True, 
        pos_embed_type=None 
    )
    unshifted_one = no_position(images[:1])
    shifted_one = shifted(images[:1])
    assert shifted_one.shape == (1, 16, 4)
    np.testing.assert_allclose(
        shifted_one[:, 1:, :].numpy(), 
        shifted.patch_projector(images[:1]).numpy().reshape(1, 16, 4)[:, :-1, :], 
        atol=1e-6 
    )
    assert unshifted_one.shape == (1, 16, 3)

    shifted_batch = shifted(images)
    projected_batch = shifted.patch_projector(images).numpy().reshape(2, 16, 4)
    assert shifted_batch.shape == (2, 16, 4)
    np.testing.assert_allclose(
        shifted_batch[:, 1:, :].numpy(), 
        projected_batch[:, :-1, :], 
        atol=1e-6 
    )
    np.testing.assert_allclose(
        shifted_batch[0, 0, :].numpy(), 
        shifted_batch[1, 0, :].numpy(), 
        atol=1e-6 
    )

    cnn_shifted_positioned = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        patchify_with_cnn=True, 
        shift_right_token=True, 
        pos_embed_type="new_weight", 
        pos_merger_type="add" 
    )
    cnn_shifted_tokens = cnn_shifted_positioned(images, training=True)
    assert cnn_shifted_tokens.shape == (2, 16, 4)
    assert cnn_shifted_positioned.shift_right_token is not None
    assert cnn_shifted_positioned.pos_embed is not None

    with tf.GradientTape() as tape:
        result = standard(images[:1], training=True)
        loss = tf.reduce_sum(result)
    gradients = tape.gradient(loss, standard.trainable_variables)
    assert gradients and all(gradient is not None for gradient in gradients)

    try:
        standard(tf.ones((1, 6, 6, 1)))
    except (tf.errors.InvalidArgumentError, ValueError):
        pass
    # This invalid case should already have raised: A native position table must reject
    # wrong token counts.
    else:
        raise AssertionError("A native position table must reject wrong token counts.")
    try:
        PatchEmbedding(dim=4, grid_size=2, pos_embed_type="invalid")
    except ValueError:
        pass
    # This invalid case should already have raised: Invalid positional modes must fail.
    else:
        raise AssertionError("Invalid positional modes must fail.")

    dtype_layer = PatchEmbedding(
        dim=4, 
        grid_size=4, 
        patch_size=2, 
        pos_embed_type=None, 
        dtype="float64" 
    )
    dtype_output = dtype_layer(tf.ones((1, 8, 8, 1), dtype=tf.float64))
    assert dtype_layer.compute_dtype == "float64"
    assert dtype_output.dtype == tf.float64

    config = standard.get_config()
    restored = PatchEmbedding.from_config(config)
    assert restored.patch_size == 2 and not restored.patchify_with_cnn
    assert restored(images[:1]).shape == (1, 16, 4)

    return {"PatchEmbedding": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"PatchEmbedding": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
