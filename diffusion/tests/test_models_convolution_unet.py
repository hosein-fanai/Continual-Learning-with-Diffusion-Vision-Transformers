"""Regression checks for UNet through its production model API."""

import unittest
from diffusion.models.convolution.unet import (
    UNet, 
    math, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run direct, wrapper, VAE, progressive, and serialization checks.

    Returns:
        dict[str, str]: ``{"UNet": "passed"}`` after all checks.

    The checks construct small TensorFlow models, reset Keras session state, and
    seed random streams. Successful completion returns the named pass mapping;
    failed numerical, shape, serialization, or invalid-input expectations raise.

    Raises:
        AssertionError: If a regression expectation fails.
        tf.errors.InvalidArgumentError: If a TensorFlow numerical assertion fails.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(211)
    common = {
        "num_classes": 2, 
        "timesteps": 4, 
        "image_size": 5, 
        "channels": 1, 
        "widths": (2, 3), 
        "block_depth": 1, 
        "bottleneck_width": 4, 
        "bottleneck_depth": 1, 
        "image_embedding_dim": 2, 
        "time_embedding_dim": 2, 
        "label_embedding_dim": 2, 
        "use_batch_norm": False, 
        "build": False 
    }
    model = UNet(**common)
    assert model.reshaper_kwargs["latent_dim_ratio"] == []
    assert model.cls_token_regularizer_kwargs["train_type"] == "normal"
    assert model.cls_token_regularizer_kwargs["distil_type"] == "hard"
    distil_regularized = UNet(
        cls_token_regularizer_kwargs={
            "start": 0, 
            "end": 1, 
            "train_type": "distil", 
            "distil_type": "soft"
        }, 
        **common
    )
    assert distil_regularized.cls_token_regularizer_kwargs["train_type"] == "distil"
    assert distil_regularized.cls_token_regularizer_kwargs["distil_type"] == "soft"
    images = tf.ones((2, 5, 7, 1))
    times = tf.constant([0, 3], tf.int32)
    labels = tf.constant([0, 1], tf.uint8)
    output, condition, features, regs, z_vals_list = model(
        (images, times, labels), full_return=True
    )
    assert output.shape == images.shape
    assert condition.shape == (2, 4)
    assert len(features) == len(regs) == model.depth + 1
    assert z_vals_list == []
    assert len(model.layers_dicts) == model.depth
    assert model.connection_ids_dict

    bottleneck_only = UNet(**{**common, "widths": ()})
    assert bottleneck_only((images, times, labels)).shape == images.shape
    bottleneck_only.add_depths("convolution_block")
    assert bottleneck_only((images, times, labels)).shape == images.shape

    clone = UNet.from_config(model.get_config())
    assert clone((images, times, labels)).shape == images.shape
    assert len(clone.weights) == len(model.weights)
    model.train_function = model.test_function = model.predict_function = object()
    growth = model.add_depths("convolution_block")
    assert growth["network"]["added"] == 1
    assert model.train_function is model.test_function is model.predict_function is None
    assert model((images, times, labels)).shape == images.shape

    for invalid_reshaper_kwargs in tuple([
        {"add_kl": True, "latent_dim_ratio": [0.0]}
    ]):
        try:
            UNet(reshaper_kwargs=invalid_reshaper_kwargs, **common)
        except ValueError:
            pass
        # Fail this regression if no exception occurs: Invalid model-level latent_dim_ratio
        # configuration must fail.
        else:
            raise AssertionError(
                "Invalid model-level latent_dim_ratio configuration must fail."
            )

    vae = UNet(
        reshaper_kwargs={"add_kl": True}, 
        **common
    )
    assert vae.reshaper_kwargs["latent_dim_ratio"] == [1.0]
    empty_ratio_vae = UNet(
        reshaper_kwargs={"add_kl": True, "latent_dim_ratio": []}, 
        **common
    )
    assert empty_ratio_vae.reshaper_kwargs["latent_dim_ratio"] == [1.0]
    square_images = images[:, :5, :5]
    vae_output = vae((square_images, times, labels), full_return=True)
    assert vae_output[0].shape == (2, 5, 5, 1)
    assert vae_output[-1][0][0].shape.rank == 2
    assert vae_output[-1][0][1].shape == vae_output[-1][0][0].shape
    assert not vae.connection_ids_dict and vae.reshaper_ids_dict
    json_clone = tf.keras.models.model_from_json(vae.to_json())
    assert json_clone.reshaper_ids_dict == vae.reshaper_ids_dict
    assert json_clone((square_images, times, labels)).shape == square_images.shape


    from diffusion.models.wrapper.diffusion_model import DiffusionModel


    multiscale_vae = UNet(
        use_skip_connections=True, 
        reshaper_kwargs={
            "add_kl": True, 
            "latent_dim_ratio": [0.5, 1.0, 0.25]
        }, 
        **common
    )
    multiscale_output = multiscale_vae(
        (square_images, times, labels), full_return=True, training=False
    )
    # Select flatten-stage IDs when checking multiscale latent ordering.
    flatten_ids = sorted(
        depth for depth, reshape_type in
        multiscale_vae.reshaper_ids_dict.items()
        if reshape_type == "flatten"
    )
    # Select unflatten-stage IDs when checking reconstructed multiscale features.
    unflatten_ids = {
        depth for depth, reshape_type in
        multiscale_vae.reshaper_ids_dict.items()
        if reshape_type == "unflatten"
    }
    assert len(multiscale_output[-1]) == len(flatten_ids) == 3
    latent_widths = [
        int(multiscale_vae.layers_dicts[depth - 1][
            multiscale_vae.R
        ].output_shape[1][-1])
        for depth in flatten_ids
    ]
    assert latent_widths == [25, 27, 4]
    assert [
        int(z_mean.shape[-1]) for z_mean, _ in multiscale_output[-1]
    ] == latent_widths
    first_flatten = flatten_ids[0]
    first_source_shape = multiscale_vae.layers_dicts[
        first_flatten - 1
    ][multiscale_vae.R].source_shape_
    truncated_multiscale, *_ = multiscale_vae.encode(
        (
            [tf.zeros((2, math.prod(first_source_shape)))], 
            times, 
            labels
        ), 
        min_depth=first_flatten, 
        max_depth=first_flatten + 1, 
        training=False
    )
    assert truncated_multiscale.shape.rank == 4
    multiscale_clone = tf.keras.models.model_from_json(
        multiscale_vae.to_json()
    )
    assert multiscale_clone.reshaper_kwargs["latent_dim_ratio"] == [
        0.5, 1.0, 0.25
    ]
    assert [
        int(multiscale_clone.layers_dicts[depth - 1][
            multiscale_clone.R
        ].output_shape[1][-1])
        for depth in flatten_ids
    ] == latent_widths
    assert all(
        sources[0] in unflatten_ids
        for sources in multiscale_vae.connection_ids_dict.values()
    )
    kernel, bias = multiscale_vae.output_projection.get_weights()
    multiscale_vae.output_projection.set_weights([
        tf.ones_like(kernel), bias
    ])
    multiscale_wrapper = DiffusionModel(
        network=multiscale_vae, 
        use_ema=False, 
        test_network_name="raw", 
        test_steps=2
    )
    z_inputs = [
        tf.zeros((1, int(
            multiscale_vae.layers_dicts[depth - 1][
                multiscale_vae.R
            ].output_shape[1][-1]
        )))
        for depth in flatten_ids
    ]
    base_sample = multiscale_wrapper.sample_vae(
        network_name="raw", labels=[1], z=z_inputs
    )
    for latent_index in range(len(z_inputs)):
        changed_inputs = [tf.identity(value) for value in z_inputs]
        changed_inputs[latent_index] = tf.ones_like(
            changed_inputs[latent_index]
        )
        changed_sample = multiscale_wrapper.sample_vae(
            network_name="raw", labels=[1], z=changed_inputs
        )
        assert float(tf.reduce_max(tf.abs(changed_sample - base_sample))) > 0.


    wrapper = DiffusionModel(
        network=vae, 
        use_ema=True, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2, 
        p_uncond=0.0, 
        swap_noise_image=True, 
        kl_loss_coef=0.1 
    )
    wrapper.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3), 
        loss="mse", 
        run_eagerly=True 
    )
    batch = (square_images, tf.constant([0, 1], tf.uint8))
    results = wrapper.train_step(batch)
    assert "noise_loss" in results and "kl_loss" in results
    samples = wrapper.sample_vae(network_name="raw", labels=[0, 1], seed=5)
    assert samples.shape == (2, 5, 5, 1)

    tf.keras.backend.clear_session()
    return {"UNet": "passed"}


class UNetSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"UNet": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
