"""Regression checks for DiTEncoderDecoder through its production model API."""

import unittest
from diffusion.models.transformer.di_t_encoder_decoder import (
    DiTEncoderDecoder, 
    DiffusionTransformer, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test composition, generic-wrapper compatibility, and branch growth.

    Returns:
        dict[str, str]: One passed entry for :class:`DiTEncoderDecoder`.

    The checks construct small TensorFlow models, reset Keras session state, and
    seed random streams. Successful completion returns the named pass mapping;
    failed numerical, shape, serialization, or invalid-input expectations raise.

    Raises:
        AssertionError: If a regression expectation fails.
        tf.errors.InvalidArgumentError: If a TensorFlow numerical assertion fails.
    """

    import numpy as np
    from diffusion.models.wrapper.diffusion_model import DiffusionModel


    network_kwargs = {
        "num_classes": 2, 
        "timesteps": 8, 
        "image_size": 4, 
        "channels": 1, 
        "patch_size": 2, 
        "dim": 4, 
        "depth": 1, 
        "mha_num_heads": 1, 
        "vit_block_mlp_ratio": 1.0, 
        "build": False 
    }
    decoder_kwargs = {
        "depth": 1, 
        "mha_num_heads": 1, 
        "vit_block_mlp_ratio": 1.0, 
        "shift_inputs": False, 
        "use_unpatchify": True 
    }
    model = DiTEncoderDecoder(
        decoder_kwargs=decoder_kwargs, 
        name="encoder_decoder_test", 
        **network_kwargs 
    )
    assert model.encoder is model
    assert model.use_unpatchify is False and model.decoder.use_unpatchify
    assert model.decoder.encoder_feature_dims == [4, 4]
    assert model.decoder.encoder_feature_grid_sizes == [2, 2]
    assert model.decoder.encoder_feature_is_flat == [False, False]

    images = tf.reshape(tf.range(32, dtype=tf.float32), (2, 4, 4, 1)) / 32
    teacher = tf.reverse(images, axis=[1])
    times = tf.constant([1, 2], tf.int32)
    labels = tf.constant([1, 2], tf.uint8)
    three_input = model((images, times, labels), training=False)
    four_input = model((images, times, labels, images), training=False)
    assert three_input.shape == (2, 4, 4, 1)
    np.testing.assert_allclose(three_input, four_input, atol=1e-6)
    assert model((images, times, labels, teacher)).shape == (2, 4, 4, 1)
    full = model((images, times, labels), full_return=True, training=False)
    assert len(full) == 5
    assert full[0].shape == (2, 4, 4, 1)
    assert len(full[2]) == model.depth + 1
    predicted = model.predict_noise(
        (images, times, labels), full_return=True, training=False
    )
    np.testing.assert_allclose(predicted[0], full[0], atol=1e-6)

    _, cond, features, _, _ = DiffusionTransformer.encode(
        model, (images, times, labels), training=False
    )
    direct = model.decoder(
        (images, times, labels), 
        cond, features, 
        training=False
    )["noises"]
    np.testing.assert_allclose(direct, three_input, atol=1e-6)

    growth = model.add_depths({
        "network": "vision_transformer_block", 
        "decoder": "vision_transformer_block" 
    })
    assert growth == {
        "network": {"before": 1, "added": 1, "after": 2}, 
        "decoder": {"before": 1, "added": 1, "after": 2} 
    }
    assert model.decoder.encoder_feature_dims == [4, 4, 4]
    assert model.decoder.layers_dicts[-1][model.decoder.VTB].__class__.__name__ \
        == "DiTDecoderBlock"
    assert model((images, times, labels)).shape == (2, 4, 4, 1)

    model.set_current_resolution(8)
    assert model.current_resolution == 8
    assert model.decoder.current_resolution == 8
    resized = tf.ones((1, 8, 8, 1))
    assert model((resized, times[:1], labels[:1])).shape == (1, 8, 8, 1)
    model.set_current_resolution()
    assert model.current_resolution == model.decoder.current_resolution == 4

    config = model.get_config()
    clone = DiTEncoderDecoder.from_config(config)
    assert clone.depth == 2 and clone.decoder.depth == 2
    assert clone.name == "encoder_decoder_test"
    assert clone((images, times, labels)).shape == (2, 4, 4, 1)

    wrapped_network = DiTEncoderDecoder(
        decoder_kwargs=decoder_kwargs, 
        **network_kwargs
    )
    wrapper = DiffusionModel(
        network=wrapped_network, 
        use_ema=True, 
        test_steps=2 
    )
    wrapper.compile(optimizer="adam", loss="mse", run_eagerly=True)
    train_result = wrapper.train_step((images, tf.constant([0, 1], tf.uint8)))
    assert "noise_loss" in train_result and tf.math.is_finite(
        train_result["noise_loss"]
    )
    call_result = wrapper.call_network(
        images, times, labels, 
        network_name="raw", 
        training=False
    )
    assert call_result[0][0].shape == (2, 4, 4, 1)
    assert len(wrapper.network.weights) == len(wrapper.ema_network.weights)

    vae_network = DiTEncoderDecoder(
        decoder_kwargs=decoder_kwargs, 
        num_classes=2, 
        timesteps=8, 
        image_size=4, 
        channels=1, 
        patch_size=2, 
        dim=4, 
        depth=4, 
        mha_num_heads=1, 
        vit_block_mlp_ratio=1.0, 
        vit_block_ids=[1, 4], 
        reshaper_ids_dict={2: "flatten", 3: "unflatten"}, 
        reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [0.5]}, 
        build=False 
    )
    assert vae_network.decoder.encoder_feature_grid_sizes == [
        2, 2, None, 2, 2
    ]
    assert vae_network.decoder.encoder_feature_is_flat == [
        False, False, True, False, False
    ]
    vae_wrapper = DiffusionModel(
        network=vae_network, 
        use_ema=False, 
        swap_noise_image=True, 
        test_steps=2 
    )
    vae_sample = vae_wrapper.sample_vae(
        network_name="raw", labels=[1, 2]
    )
    assert vae_sample.shape == (2, 4, 4, 1)
    assert bool(tf.reduce_all(tf.math.is_finite(vae_sample)))

    try:
        model.add_depths({"encoder": "vision_transformer_block"})
    except ValueError:
        pass
    # Fail this regression if no exception occurs: The public targeted key is named network.
    else:
        raise AssertionError("The public targeted key is named network.")
    before_depths = (model.depth, model.decoder.depth)
    try:
        model.add_depths({
            "network": "vision_transformer_block", 
            "decoder": "not_a_layer"
        })
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Only three or four composite inputs are
    # valid.
    else:
        raise AssertionError("Invalid branch growth must fail preflight.")
    assert (model.depth, model.decoder.depth) == before_depths
    try:
        model((images, times))
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Only three or four composite inputs are
    # valid.
    else:
        raise AssertionError("Only three or four composite inputs are valid.")
    resumed = model(
        (full[2][-1], times, labels), 
        min_depth=1, 
        training=False
    )
    assert resumed.shape == (2, 4, 4, 1)
    try:
        DiTEncoderDecoder(
            decoder_kwargs={
                **decoder_kwargs, 
                "encoder_feature_dims": [4] 
            }, 
            **network_kwargs 
        )
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Shared decoder conditioning must match
    # cond_dim.
    else:
        raise AssertionError("Decoder metadata must match the encoder.")
    try:
        DiTEncoderDecoder(
            decoder_kwargs={
                **decoder_kwargs, 
                "cls_token_type": "new_weight", 
                "feature_aggregation_ids_dict": {1: [0]} 
            }, 
            **network_kwargs 
        )
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Shared decoder conditioning must match
    # cond_dim.
    else:
        raise AssertionError(
            "Routed encoder/decoder class-token settings must match."
        )
    try:
        DiTEncoderDecoder(
            decoder_kwargs={
                **decoder_kwargs, 
                "cls_token_type": "new_weight", 
                "cross_attention_aggregation_ids_dict": {1: [0]}, 
                "cross_attention_plug_type": "queries" 
            }, 
            **network_kwargs
        )
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Shared decoder conditioning must match
    # cond_dim.
    else:
        raise AssertionError(
            "Cross-attention queries must match decoder token counts."
        )
    unequal_value_tokens = DiTEncoderDecoder(
        decoder_kwargs={
            **decoder_kwargs, 
            "cls_token_type": "new_weight", 
            "cross_attention_aggregation_ids_dict": {1: [0]}, 
            "cross_attention_plug_type": "values" 
        }, 
        **network_kwargs 
    )
    assert unequal_value_tokens(
        (images, times, labels), training=False
    ).shape == (2, 4, 4, 1)
    try:
        DiTEncoderDecoder(
            decoder_kwargs={**decoder_kwargs, "cond_dim": 8}, 
            **network_kwargs 
        )
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Shared decoder conditioning must match
    # cond_dim.
    else:
        raise AssertionError("Shared decoder conditioning must match cond_dim.")
    separate_cond = DiTEncoderDecoder(
        decoder_kwargs={
            **decoder_kwargs, 
            "cond_dim": 8, 
            "decoder_separate_cond": True 
        }, 
        **network_kwargs 
    )
    assert separate_cond((images, times, labels)).shape == (2, 4, 4, 1)
    for undersized_decoder in (
        {"timesteps": 4}, 
        {"num_classes": 1} 
    ):
        try:
            DiTEncoderDecoder(
                decoder_kwargs={
                    **decoder_kwargs, 
                    **undersized_decoder, 
                    "decoder_separate_cond": True 
                }, 
                **network_kwargs
            )
        except ValueError:
            pass
        # Fail this regression if no exception occurs: Decoder embedding tables must cover
        # wrapper-visible IDs.
        else:
            raise AssertionError(
                "Decoder embedding tables must cover wrapper-visible IDs."
            )

    tf.keras.backend.clear_session()
    return {"DiTEncoderDecoder": "passed"}


class DiTEncoderDecoderSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiTEncoderDecoder": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
