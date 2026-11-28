"""Regression checks for DiffusionModel through its production model API."""

import unittest
from diffusion.models.wrapper.diffusion_model import (
    DiffusionModel, 
    DiffusionTransformer, 
    np, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run deterministic end-to-end tests for DiffusionModel.

    Creates real tiny networks and runs eager training/evaluation on synthetic
    float32 image batches; no dataset download is needed. Clears the global Keras
    session before starting, sets TensorFlow's global seed to 105, and clears
    the session again on successful completion. It does not restore the previous
    random state. Assertion or TensorFlow failures stop the remaining checks.

    Args:
        None.

    Returns:
        dict[str, str]: ``{"DiffusionModel": "passed"}`` after schedule,
        noising, CFG, loss, optimizer, EMA, fit/evaluate, sampling, curriculum,
        serialization-facing state, and invalid-input checks pass.

    Raises:
        AssertionError: A numerical/state assertion fails or an invalid-input probe
                unexpectedly succeeds. TensorFlow execution errors propagate unchanged.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(105)


    from types import SimpleNamespace
    from unittest.mock import MagicMock, Mock, patch


    def make_network(**overrides: object) -> DiffusionTransformer:
        """Build a fresh depth-zero network for wrapper tests.

        Creates new configuration containers on every call. Overrides replace their
        corresponding defaults as a whole, so nested mappings are not deep-merged.
        The default build uses two classes, CFG, four diffusion steps, 4x4 one-channel
        images, 2x2 patches, embedding width four, one attention head, and MLP ratio one.

        The default encoder has zero transformer blocks. Additional keyword values
        pass directly to DiffusionTransformer, including build=False for tests
        that must inspect configuration before symbolic construction.

        Args:
            **overrides (object): Transformer arguments overriding test defaults.

        Returns:
            DiffusionTransformer: A built CPU-small raw network.
        """

        config = {
            "num_classes": 2, 
            "use_cfg": True, 
            "timesteps": 4, 
            "image_size": 4, 
            "channels": 1, 
            "patch_size": 2, 
            "dim": 4, 
            "depth": 0, 
            "mha_num_heads": 1, 
            "vit_block_mlp_ratio": 1.0, 
            **overrides
        }
        return DiffusionTransformer(**config)


    def make_wrapper(**overrides: object) -> DiffusionModel:
        """Build and eagerly compile a fresh test wrapper.

        Uses a supplied network override when present, otherwise the tiny factory
        network. A factory network is eagerly constructed while resolving that
        override even when a supplied network wins. The wrapper defaults to EMA
        evaluation, a linear schedule, two sampling steps, and eager Adam(1e-3)
        optimization with mean squared error. Overrides replace wrapper options
        before construction; compilation options are fixed by this fixture.

        Sets deterministic wrapper seed 17 and test_eta=0.0. Other noise, guidance,
        and auxiliary-loss settings inherit DiffusionModel defaults.

        Args:
            **overrides (object): DiffusionModel arguments overriding defaults.

        Returns:
            DiffusionModel: Compiled wrapper with a fresh raw network.
        """

        network = overrides.pop("network", make_network())
        config = {
            "network": network, 
            "preprocess_type": None, 
            "use_ema": True, 
            "test_network_name": "ema", 
            "scheduler_name": "linear", 
            "test_steps": 2, 
            "test_eta": 0.0, 
            "seed": 17, 
            **overrides
        }
        wrapper = DiffusionModel(**config)
        wrapper.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3), 
            loss="mse", 
            run_eagerly=True
        )
        return wrapper


    wrapper = make_wrapper()
    assert wrapper.image_size == wrapper.current_resolution[0] == 4
    assert wrapper.current_resolution == (4, 4)
    assert wrapper.current_timesteps_bounds == (0, 4)
    normalized_policy = make_wrapper(
        train_noisified_max_timesteps=None, 
        test_noisified_max_timesteps=None, 
        map_num_parallel_calls=np.int64(2), 
        seed=np.int64(17)
    )
    assert normalized_policy.train_noisified_max_timesteps == 0
    assert normalized_policy.test_noisified_max_timesteps == 0
    assert normalized_policy.map_num_parallel_calls == 2
    assert normalized_policy.seed == 17
    assert normalized_policy.get_config()[
        "train_noisified_max_timesteps"
    ] is None
    autotuned_mapping = make_wrapper(map_num_parallel_calls=None)
    assert autotuned_mapping.map_num_parallel_calls == tf.data.AUTOTUNE
    assert autotuned_mapping.get_config()["map_num_parallel_calls"] is None
    assert wrapper.use_ema and wrapper.ema_network is not wrapper.network
    assert len(wrapper.network.weights) == len(wrapper.ema_network.weights)
    for raw_weight, ema_weight in zip(
        wrapper.network.weights, wrapper.ema_network.weights
    ):
        tf.debugging.assert_near(raw_weight, ema_weight)
    assert [metric.name for metric in wrapper.metrics] == [
        "loss", "noise_loss", "cond_noise_loss", "uncond_noise_loss", 
        "noise_distil_loss", "image_loss", "kl_loss", "ctr_loss", 
        "ctr_accuracy"
    ]
    separate_noise_wrapper = make_wrapper(
        show_separate_noise_losses=True
    )
    assert [metric.name for metric in separate_noise_wrapper.metrics] == [
        "loss", "total_noise_loss", "cond_noise_loss", 
        "uncond_noise_loss", "noise_distil_loss", "image_loss", "kl_loss", 
        "ctr_loss", "ctr_accuracy"
    ]
    assert separate_noise_wrapper.get_config()[
        "show_separate_noise_losses"
    ] is True

    dynamic_wrapper = make_wrapper(network=make_network(
        num_classes=None, 
        cls_token_regularizer_ids=[0], 
        cls_token_regularizer_kwargs={
            "start": 0, "end": 1, "mlp_ratio": 2.0
        }
    ), seen_classes={})
    assert dynamic_wrapper.seen_classes == {}
    repeated_dynamic_data = tf.data.Dataset.from_tensor_slices(
        (tf.zeros((1, 4, 4, 1), tf.float32), tf.constant([3], tf.int32))
    ).batch(1).repeat()
    try:
        dynamic_wrapper._check_new_labels(
            x=repeated_dynamic_data, verbose=False
        )
    except ValueError as error:
        assert "finite dataset" in str(error)
    # Infinite datasets must not be scanned to discover new class IDs.
    else:
        raise AssertionError("Infinite dynamic-label scans must fail")
    dynamic_wrapper._check_new_labels(
        x=(tf.zeros((1, 4, 4, 1)), np.array([3])), 
        verbose=False
    )
    ema_regularizer = dynamic_wrapper.ema_network.labels_embed_reg
    ema_hidden_before = [
        value.copy() for value in ema_regularizer.layers[0].get_weights()
    ]
    ema_kernel, ema_bias = ema_regularizer.layers[-1].get_weights()
    ema_kernel[..., 0] = 2.0
    ema_bias[0] = 3.0
    ema_regularizer.layers[-1].set_weights([ema_kernel, ema_bias])
    dynamic_wrapper._check_new_labels(y=np.array([7]), verbose=False)
    assert dynamic_wrapper.seen_classes == {3: 0, 7: 1}
    assert (
        dynamic_wrapper._init_config["seen_classes"]
        is dynamic_wrapper.seen_classes
    )
    assert "seen_values" not in dynamic_wrapper.get_config()
    tf.debugging.assert_equal(
        dynamic_wrapper._map_classes(tf.constant([7, 3], tf.int32)), 
        tf.constant([1, 0], tf.int32)
    )
    for dynamic_network in (
        dynamic_wrapper.network, 
        dynamic_wrapper.ema_network
    ):
        assert dynamic_network.num_classes == 2
        assert dynamic_network.labels_embed_reg.layers[-1].units == 2
    for expected, actual in zip(
        ema_hidden_before, 
        dynamic_wrapper.ema_network.labels_embed_reg.layers[0].get_weights()
    ):
        np.testing.assert_array_equal(expected, actual)
    raw_kernel, raw_bias = (
        dynamic_wrapper.network.labels_embed_reg.layers[-1].get_weights()
    )
    ema_kernel, ema_bias = (
        dynamic_wrapper.ema_network.labels_embed_reg.layers[-1].get_weights()
    )
    np.testing.assert_array_equal(
        ema_kernel[..., 0], 
        np.full_like(ema_kernel[..., 0], 2.0)
    )
    assert ema_bias[0] == 3.0
    np.testing.assert_array_equal(ema_kernel[..., -1], raw_kernel[..., -1])
    assert ema_bias[-1] == raw_bias[-1]

    # Before ``compile`` there is no optimizer to register variables with;
    # both the implicit and explicit-variable forms are documented no-ops.
    uncompiled = DiffusionModel(
        network=make_network(), 
        use_ema=False, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2, 
        test_eta=0.0 
    )
    assert getattr(uncompiled, "optimizer", None) is None
    assert uncompiled._register_optimizer_variables() is None
    assert uncompiled._register_optimizer_variables(variables=[]) is None

    required_schedule_keys = {
        "betas", "alpha_bar", "sqrt_alpha_bar", 
        "sqrt_one_minus_alpha_bar", "sigmas", "timesteps"
    }
    assert required_schedule_keys <= set(wrapper.schedules)
    assert all(value.dtype == tf.float32 for value in wrapper.schedules.values())
    assert all(value.shape == tuple([4]) for value in wrapper.schedules.values())
    assert wrapper._get_progressive_timestep_boundaries(2, "uniform") == [0, 2, 4]
    log_boundaries = wrapper._get_progressive_timestep_boundaries(2, "log_snr")
    assert log_boundaries[0] == 0 and log_boundaries[-1] == 4
    assert log_boundaries[0] < log_boundaries[1] < log_boundaries[2]
    for bad_stage_count in (0, 5):
        try:
            wrapper._get_progressive_timestep_boundaries(bad_stage_count)
        except AssertionError:
            pass
        # Zero stages or more stages than timesteps must be rejected.
        else:
            raise AssertionError("Invalid progressive stage counts must fail")
    try:
        wrapper._get_progressive_timestep_boundaries(2, "unknown")
    except ValueError:
        pass
    # Unsupported timestep-clustering names must be rejected.
    else:
        raise AssertionError("Unknown timestep clustering must fail")

    for scheduler_name in (
        "linear", "scaled_linear", "squaredcos_cap_v2", "clipped_cosine", 
        "sigmoid", "quadratic", "ve", "karras", "sub_vp", "logistic"
    ):
        wrapper.load_schedules(scheduler_name=scheduler_name, timesteps=4)
        assert wrapper.scheduler_name == scheduler_name
        assert wrapper.get_config()["scheduler_name"] == scheduler_name
        assert wrapper.timesteps == 4
        assert wrapper.schedules["alpha_bar"].shape == tuple([4])
    wrapper.load_schedules("linear", 4)
    modified = make_wrapper(modify_first_t=True)
    assert float(modified.schedules["sqrt_alpha_bar"][0]) == 1.0
    assert float(modified.schedules["sqrt_one_minus_alpha_bar"][0]) == 0.0
    assert float(modified.schedules["alpha_bar"][0]) == 1.0
    tf.debugging.assert_near(
        modified.schedules["sqrt_alpha_bar"] ** 2, 
        modified.schedules["alpha_bar"]
    )
    tf.debugging.assert_near(
        modified.schedules["sqrt_one_minus_alpha_bar"] ** 2, 
        1. - modified.schedules["alpha_bar"]
    )
    tf.debugging.assert_near(
        modified.schedules["sigmas"], 
        modified.schedules["sqrt_one_minus_alpha_bar"]
    )
    tf.debugging.assert_near(
        tf.math.cumprod(1. - modified.schedules["betas"]), 
        modified.schedules["alpha_bar"]
    )
    modified_clean = tf.ones((2, 4, 4, 1), dtype=tf.float32)
    modified_x, _, modified_t = modified.noisify(
        modified_clean, 
        t=tf.constant([0, 1], dtype=tf.int32)
    )
    tf.debugging.assert_equal(modified_t, [0, 1])
    tf.debugging.assert_equal(modified_x[0], modified_clean[0])

    wrapper.set_timestep_bounds(1, 3)
    assert wrapper.current_timesteps_bounds == (1, 3)
    wrapper.set_timestep_bounds(np.int64(1), np.int64(4))
    assert wrapper.current_timesteps_bounds == (1, 4)
    wrapper.set_timestep_bounds(None, None)
    assert wrapper.current_timesteps_bounds == (0, 0)
    clean = tf.zeros((2, 4, 4, 1), dtype=tf.float32)
    clean_x, clean_noise, clean_t = wrapper.noisify(clean)
    tf.debugging.assert_equal(clean_x, clean)
    tf.debugging.assert_equal(clean_noise, tf.zeros_like(clean))
    tf.debugging.assert_equal(clean_t, tf.zeros(tuple([2]), tf.int32))
    wrapper.set_timestep_bounds()
    assert wrapper.current_timesteps_bounds == (0, 4)
    for invalid_bounds in ((-1, 2), (2, 2), (3, 2), (0, 5)):
        try:
            wrapper.set_timestep_bounds(*invalid_bounds)
        except AssertionError:
            pass
        # Negative, empty, reversed, or out-of-horizon timestep bounds must fail.
        else:
            raise AssertionError(f"Invalid timestep bounds accepted: {invalid_bounds}")
    wrapper.set_current_resolution(8)
    assert wrapper.current_resolution == (8, 8)
    wrapper.set_current_resolution(None)
    assert wrapper.current_resolution == (4, 4)

    images = tf.reshape(tf.linspace(-1.0, 1.0, 32), (2, 4, 4, 1))
    classes = tf.constant([0, 1], dtype=tf.uint8)
    fixed_t = tf.constant([0, 3], dtype=tf.int32)
    fixed_noise = tf.ones_like(images)
    split_targets = tf.concat([
        tf.ones_like(images[:1]) * 2., 
        tf.ones_like(images[1:]) * 4.
    ], axis=0)
    split_losses = separate_noise_wrapper.compute_noise_distil_image_kl_ctr_loss(
        tf.zeros_like(images), 
        split_targets, 
        classes, 
        tf.zeros_like(images), 
        tf.zeros_like(images), 
        (None, None), 
        [None], 
        cond_labels=tf.constant([1, 0], dtype=tf.uint8)
    )
    split_results = separate_noise_wrapper.get_results_dict(
        split_losses[1], 
        cond_noise_loss=split_losses[2], 
        uncond_noise_loss=split_losses[3], 
        cond_labels=tf.constant([1, 0], dtype=tf.uint8)
    )
    assert set(split_results) == {
        "total_noise_loss", "cond_noise_loss", "uncond_noise_loss"
    }
    tf.debugging.assert_near(split_results["total_noise_loss"], 10.)
    tf.debugging.assert_near(split_results["cond_noise_loss"], 4.)
    tf.debugging.assert_near(split_results["uncond_noise_loss"], 16.)
    tf.debugging.assert_near(split_losses[0], split_losses[1])
    tf.debugging.assert_equal(
        separate_noise_wrapper.cond_noise_loss_tracker.count, 1.
    )
    tf.debugging.assert_equal(
        separate_noise_wrapper.uncond_noise_loss_tracker.count, 1.
    )

    no_cfg_separate_noise_wrapper = make_wrapper(
        network=make_network(use_cfg=False), 
        use_ema=False, 
        test_network_name="raw", 
        show_separate_noise_losses=True
    )
    no_cfg_split_losses = (
        no_cfg_separate_noise_wrapper.compute_noise_distil_image_kl_ctr_loss(
            tf.zeros_like(images), 
            split_targets, 
            classes, 
            tf.zeros_like(images), 
            tf.zeros_like(images), 
            (None, None), 
            [None], 
            cond_labels=classes
        )
    )
    no_cfg_split_results = no_cfg_separate_noise_wrapper.get_results_dict(
        no_cfg_split_losses[1], 
        cond_noise_loss=no_cfg_split_losses[2], 
        uncond_noise_loss=no_cfg_split_losses[3], 
        cond_labels=classes
    )
    tf.debugging.assert_near(no_cfg_split_results["cond_noise_loss"], 10.)
    tf.debugging.assert_near(no_cfg_split_results["uncond_noise_loss"], 0.)
    tf.debugging.assert_equal(
        no_cfg_separate_noise_wrapper.cond_noise_loss_tracker.count, 2.
    )
    tf.debugging.assert_equal(
        no_cfg_separate_noise_wrapper.uncond_noise_loss_tracker.count, 0.
    )
    signal, noise_rate = wrapper.get_noise_and_signal_rates(fixed_t)
    assert signal.shape == noise_rate.shape == tuple([2])
    sampled = wrapper.q_sample(images, fixed_t, fixed_noise)
    expected = (
        signal[:, None, None, None] * images
        + noise_rate[:, None, None, None] * fixed_noise
    )
    tf.debugging.assert_near(sampled, expected)
    float64_images = tf.cast(images, tf.float64)
    float64_sample, float64_noise, _ = wrapper.noisify(
        float64_images, t=fixed_t, seed=19
    )
    assert float64_sample.dtype == float64_noise.dtype == tf.float64
    integer_images = tf.ones((1, 4, 4, 1), dtype=tf.int32)
    integer_sample, integer_noise, normalized_t = wrapper.noisify(
        integer_images, t=tf.constant([1.9]), seed=19
    )
    assert integer_sample.dtype == integer_noise.dtype == tf.as_dtype(
        wrapper.compute_dtype
    )
    tf.debugging.assert_equal(normalized_t, tf.constant([1], tf.int32))
    integer_q_sample = wrapper.q_sample(
        integer_images, 
        tf.constant([1], tf.int32), 
        tf.ones_like(integer_images)
    )
    assert integer_q_sample.dtype == tf.as_dtype(wrapper.compute_dtype)
    x_t, noises, returned_t = wrapper.noisify(images, t=fixed_t, seed=19)
    assert x_t.shape == noises.shape == images.shape
    tf.debugging.assert_equal(returned_t, fixed_t)
    random_x_t, random_noise, random_t = wrapper.noisify(
        images, min_timesteps=1, max_timesteps=3, seed=19
    )
    assert random_x_t.shape == random_noise.shape == images.shape
    assert bool(tf.reduce_all((1 <= random_t) & (random_t < 3)))
    for invalid_noisify_kwargs in tuple([
        {"min_timesteps": 2, "max_timesteps": 2}
    ]):
        try:
            wrapper.noisify(images, seed=19, **invalid_noisify_kwargs)
        except (TypeError, ValueError, tf.errors.InvalidArgumentError):
            pass
        # A non-clean empty timestep interval must be rejected by noising.
        else:
            raise AssertionError(
                f"Invalid noising inputs accepted: {invalid_noisify_kwargs}"
            )

    processed = wrapper.postprocess(
        tf.constant([-3.0, -1.0, 0.0, 1.0, 3.0]), "standardize", clip=True
    )
    tf.debugging.assert_near(processed, [0.0, 0.0, 127.5, 255.0, 255.0])
    no_dropout = make_wrapper(p_uncond=0.0)
    shifted = tf.constant([1, 2], dtype=tf.uint8)
    tf.debugging.assert_equal(no_dropout.get_cfg_labels(shifted), shifted)
    all_dropout = make_wrapper(p_uncond=1.0)
    tf.debugging.assert_equal(
        all_dropout.get_cfg_labels(shifted), tf.zeros_like(shifted)
    )

    prepared = wrapper.prep_inputs((images, classes), use_label_dropout=False, seed=23)
    assert len(prepared) == 7
    clean, prepared_noise, prepared_t, prepared_x_t, cfg_labels, nulls, original = prepared
    assert clean.shape == prepared_noise.shape == prepared_x_t.shape == images.shape
    tf.debugging.assert_equal(cfg_labels, tf.constant([1, 2], dtype=tf.uint8))
    tf.debugging.assert_equal(nulls, tf.zeros_like(classes))
    tf.debugging.assert_equal(original, classes)
    resized_wrapper = make_wrapper()
    resized_wrapper.set_current_resolution(8)
    resized_prepared = resized_wrapper.prep_inputs((images, classes), seed=23)
    assert resized_prepared[0].shape == (2, 8, 8, 1)

    empty_ctr_loss, empty_ctr_pred = wrapper.compute_ctr_loss(classes, [None, None])
    assert empty_ctr_loss == 0.0 and empty_ctr_pred.shape == (2, 2)
    prediction1 = tf.constant([[0.8, 0.2], [0.1, 0.9]])
    prediction2 = tf.constant([[0.6, 0.4], [0.3, 0.7]])
    ctr_loss, ctr_prediction = wrapper.compute_ctr_loss(
        classes, [prediction1, None, prediction2]
    )
    tf.debugging.assert_near(ctr_prediction, (prediction1 + prediction2) / 2)
    assert float(ctr_loss) > 0.0

    conditional = tf.ones_like(images)
    unconditional = tf.zeros_like(images)
    reconstructed, selected_eps = wrapper.denoise(
        x_t, fixed_t, conditional, unconditional, scale=1.0, 
        reshape_coefs=True
    )
    assert reconstructed.shape == selected_eps.shape == images.shape
    tf.debugging.assert_equal(selected_eps, conditional)
    _, guided_eps = wrapper.denoise(
        x_t, fixed_t, conditional, unconditional, scale=2.0, 
        reshape_coefs=True
    )
    tf.debugging.assert_equal(guided_eps, 2.0 * conditional)
    network_outputs = wrapper.call_network(
        x_t, fixed_t, cfg_labels, nulls, scale=2.0, 
        network_name="raw", training=False
    )
    assert network_outputs[0][0].shape == network_outputs[0][1].shape == images.shape
    assert network_outputs[1][0] == [None]
    forward = wrapper.forward(
        "raw", x_t, fixed_t, fixed_t, cfg_labels, nulls, 
        scale=2.0, training=False
    )
    assert forward[0].shape == forward[1].shape == images.shape
    losses_tuple = wrapper.forward_and_compute_loss(
        "raw", images, noises, fixed_t, x_t, cfg_labels, nulls, classes, 
        cfg_scale=None, use_image_loss=True, training=False
    )
    assert len(losses_tuple) == 9
    assert all(
        value is None or bool(tf.reduce_all(tf.math.is_finite(value)))
        for value in losses_tuple[:7] + losses_tuple[8:]
    )

    weighted = make_wrapper(
        noise_loss_coef=0.5, 
        image_loss_coef=0.25, 
        train_noisified_min_timesteps=1, 
        train_noisified_max_timesteps=3, 
        test_noisified_min_timesteps=2, 
        test_noisified_max_timesteps=4, 
        resize_method="bilinear", 
        resize_antialias=False 
    )
    assert float(weighted.noise_loss_coef) == 0.5
    assert float(weighted.image_loss_coef) == 0.25
    assert weighted.use_image_loss is True
    assert weighted.train_noisified_min_timesteps == 1
    assert weighted.train_noisified_max_timesteps == 3
    assert weighted.test_noisified_min_timesteps == 2
    assert weighted.test_noisified_max_timesteps == 4
    assert weighted.resize_method == "bilinear"
    assert weighted.resize_antialias is False
    weighted.set_timestep_bounds(
        weighted.train_noisified_min_timesteps, 
        weighted.train_noisified_max_timesteps 
    )
    weighted_prepared = weighted.prep_inputs((images, classes), seed=47)
    assert bool(tf.reduce_all((1 <= weighted_prepared[2]) & (weighted_prepared[2] < 3)))
    weighted.set_timestep_bounds(
        weighted.test_noisified_min_timesteps, 
        weighted.test_noisified_max_timesteps
    )
    assert bool(
        tf.reduce_all(
            weighted.noisify(images, seed=47)[2]
            >= weighted.test_noisified_min_timesteps
        )
    )
    weighted.set_timestep_bounds()
    weighted_losses = weighted.forward_and_compute_loss(
        "raw", 
        weighted_prepared[0], 
        weighted_prepared[1], 
        weighted_prepared[2], 
        weighted_prepared[3], 
        weighted_prepared[4], 
        weighted_prepared[5], 
        weighted_prepared[6], 
        cfg_scale=None, 
        use_image_loss=True, 
        training=False 
    )
    tf.debugging.assert_near(
        weighted_losses[0], 
        0.5 * weighted_losses[1] + 0.25 * weighted_losses[5], 
        atol=1e-5 
    )
    weighted.set_current_resolution(8)
    assert weighted.prep_inputs((images, classes), seed=47)[0].shape == (
        2, 8, 8, 1
    )
    weighted.set_current_resolution(None)

    # Exercise every direct metric-input contract independently.  Total,
    # image, and KL tracking each require their scalar, while CTR tracking
    # requires all of its loss, prediction, and label inputs.
    results_probe = make_wrapper()
    common_result_flags = {
        "use_total_loss": False, 
        "use_image_loss": False, 
        "use_kl_loss": False, 
        "use_ctr_loss": False 
    }
    missing_result_cases = (
        ({**common_result_flags, "use_total_loss": True}, "total_loss"), 
        ({**common_result_flags, "use_image_loss": True}, "image_loss"), 
        ({**common_result_flags, "use_kl_loss": True}, "kl_loss") 
    )
    for result_flags, missing_name in missing_result_cases:
        try:
            results_probe.get_results_dict(
                noise_loss=tf.constant(0.0), 
                **result_flags
            )
        except AssertionError as error:
            assert missing_name in str(error)
        # Enabled total, image, or KL tracking must reject its missing scalar.
        else:
            raise AssertionError(
                f"Enabled {missing_name} tracking must require its input"
            )
    valid_ctr_predictions = tf.one_hot(classes, depth=2, dtype=tf.float32)
    for ctr_inputs, missing_name in (
        ({"ctr_preds": valid_ctr_predictions, "classes": classes}, "ctr_loss"), 
        ({"ctr_loss": tf.constant(0.0), "classes": classes}, "ctr_preds"), 
        (
            {
                "ctr_loss": tf.constant(0.0), 
                "ctr_preds": valid_ctr_predictions 
            }, 
            "classes" 
        )
    ):
        try:
            results_probe.get_results_dict(
                noise_loss=tf.constant(0.0), 
                use_total_loss=False, 
                use_image_loss=False, 
                use_kl_loss=False, 
                use_ctr_loss=True, 
                **ctr_inputs 
            )
        except AssertionError as error:
            assert "ctr_loss, ctr_preds, and classes" in str(error)
        # Token tracking must reject missing loss, prediction, or label inputs.
        else:
            raise AssertionError(
                f"CTR tracking must reject a missing {missing_name}"
            )
    complete_results = results_probe.get_results_dict(
        noise_loss=tf.constant(1.0), 
        total_loss=tf.constant(2.0), 
        image_loss=tf.constant(3.0), 
        kl_loss=tf.constant(4.0), 
        ctr_loss=tf.constant(5.0), 
        ctr_preds=valid_ctr_predictions, 
        classes=classes, 
        use_total_loss=True, 
        use_image_loss=True, 
        use_kl_loss=True, 
        use_ctr_loss=True 
    )
    assert set(complete_results) == {
        "loss", "noise_loss", "image_loss", "kl_loss", "ctr_loss", 
        "ctr_accuracy"
    }

    training_results = wrapper.train_step((images, classes))
    assert "noise_loss" in training_results
    testing_results = wrapper.test_step((images, classes))
    assert {"loss", "noise_loss", "image_loss"} <= set(testing_results)
    eval_dropout = make_wrapper(
        p_uncond=1.0, show_separate_noise_losses=True
    )
    eval_dropout_results = eval_dropout.test_step((images, classes))
    assert float(eval_dropout_results["cond_noise_loss"]) > 0.
    assert float(eval_dropout_results["uncond_noise_loss"]) == 0.
    eval_dropout._preprocess_training = True
    mapped_training = eval_dropout.prep_inputs_map(images, classes)
    tf.debugging.assert_equal(mapped_training[4], tf.zeros_like(shifted))
    eval_dropout._preprocess_training = False
    mapped_eval = eval_dropout.prep_inputs_map(images, classes)
    tf.debugging.assert_equal(mapped_eval[4], shifted)
    eval_dropout._preprocess_training = None
    dataset = tf.data.Dataset.from_tensor_slices((images, classes)).batch(2)
    history = wrapper.fit(dataset, epochs=1, verbose=0)
    assert len(history.history["noise_loss"]) == 1
    evaluated = wrapper.evaluate(
        dataset, network_name="raw", return_dict=True, verbose=0
    )
    assert "noise_loss" in evaluated
    separate_noise_wrapper.reset_metrics()
    separate_training_results = separate_noise_wrapper.train_step(
        (images, classes)
    )
    assert {
        "total_noise_loss", "cond_noise_loss", "uncond_noise_loss"
    } <= set(separate_training_results)
    assert "noise_loss" not in separate_training_results
    separate_history = separate_noise_wrapper.fit(
        dataset, epochs=1, verbose=0
    )
    assert {
        "total_noise_loss", "cond_noise_loss", "uncond_noise_loss"
    } <= set(separate_history.history)
    progressive_separate_history = separate_noise_wrapper.fit_progressively(
        "timesteps_only", 
        timestep_boundaries=[(0, 4)], 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        x=dataset, 
        verbose=0
    )
    assert "total_noise_loss" in progressive_separate_history.history
    assert wrapper.test_network_name == "ema"
    summary_lines = []
    wrapper.summary(print_fn=summary_lines.append)
    assert any("Total params" in line for line in summary_lines)
    for invalid_labels in ([1.9], [True]):
        with np.testing.assert_raises(ValueError):
            wrapper._prepare_sampling_labels(wrapper.network, invalid_labels)
    for invalid_labels in ([-1], [2 ** 32 + 1]):
        with np.testing.assert_raises(tf.errors.InvalidArgumentError):
            wrapper._prepare_sampling_labels(wrapper.network, invalid_labels)
    for invalid_count in (0, -1, 1.5, True):
        with np.testing.assert_raises(ValueError):
            wrapper._prepare_sampling_labels(wrapper.network, [1], invalid_count)
    assert wrapper._prepare_sampling_labels(wrapper.network, [], 2).shape == tuple([0])

    with patch.object(wrapper, "postprocess", wraps=wrapper.postprocess) as postprocess:
        raw_sample = wrapper.sample(
            network_name="raw", labels=[1, 2], steps=2, eta=0.0, seed=29
        )
    assert raw_sample.shape == (2, 4, 4, 1)
    assert postprocess.call_count == 1
    assert postprocess.call_args.kwargs == {"clip": True}
    tf.debugging.assert_equal(raw_sample, postprocess.call_args.args[0])
    for mode in ("standardize", "min-max"):
        pixel_wrapper = make_wrapper(preprocess_type=mode)
        pixel_sample = pixel_wrapper.sample(
            network_name="raw", labels=[1, 2], steps=2, eta=0.0, seed=29
        )
        assert pixel_sample.shape == (2, 4, 4, 1)
        assert bool(tf.reduce_all((0.0 <= pixel_sample) & (pixel_sample <= 255.0)))
    trajectories = wrapper.sample(
        network_name="raw", labels=[1], steps=3, eta=1.0, 
        return_x_ts=True, return_x0s=True, seed=29
    )
    assert len(trajectories) == 3
    assert trajectories[0].shape == (1, 4, 4, 1)
    assert len(trajectories[1]) == len(trajectories[2]) == 3
    all_label_sample = wrapper.sample(
        network_name="raw", labels=None, steps=2, eta=0.0, seed=29
    )
    assert all_label_sample.shape == (wrapper.network.num_classes, 4, 4, 1)
    supplied_state = tf.zeros((1, 4, 4, 1), dtype=tf.float32)
    supplied_sample = wrapper.sample(
        network_name="raw", labels=[1], x_t=supplied_state, 
        steps=2, eta=0.0, seed=29
    )
    assert supplied_sample.shape == supplied_state.shape
    states_only = wrapper.sample(
        network_name="raw", labels=[1], steps=2, eta=0.0, 
        return_x_ts=True, return_x0s=False, seed=29
    )
    clean_only = wrapper.sample(
        network_name="raw", labels=[1], steps=2, eta=0.0, 
        return_x_ts=False, return_x0s=True, verbose=True, seed=29
    )
    assert len(states_only) == len(clean_only) == 2
    assert len(states_only[1]) == len(clean_only[1]) == 2

    for invalid_sample_kwargs in (
        {"steps": 1, "eta": 0.0}, 
        {"steps": 5, "eta": 0.0}, 
        {"steps": 2, "eta": -0.1}, 
        {"steps": 2, "eta": 1.1}
    ):
        try:
            wrapper.sample(
                network_name="raw", 
                labels=[1], 
                seed=31, 
                **invalid_sample_kwargs
            )
        except (TypeError, ValueError):
            pass
        # Invalid reverse-step counts or eta outside [0,1] must be rejected.
        else:
            raise AssertionError(
                f"Invalid sampling overrides accepted: {invalid_sample_kwargs}"
            )
    invalid_sampling_inputs = (
        {"labels": [[1]]}, 
        {"labels": [wrapper.network.num_labels]}, 
        {"labels": [1], "x_t": tf.zeros((2, 4, 4, 1))}, 
        {"labels": [1], "x_t": tf.zeros((1, 2, 4, 1))}
    )
    for invalid_inputs in invalid_sampling_inputs:
        try:
            wrapper.sample(
                network_name="raw", 
                steps=2, 
                eta=0.0, 
                seed=31, 
                **invalid_inputs
            )
        except (TypeError, ValueError, tf.errors.InvalidArgumentError):
            pass
        # Invalid sampling labels or initial-image shapes must be rejected.
        else:
            raise AssertionError(
                f"Invalid sampling inputs accepted: {invalid_inputs}"
            )
    try:
        wrapper.sample_vae(network_name="raw", labels=[1])
    except ValueError as error:
        assert "flatten reshaper" in str(error)
    # VAE sampling must reject networks without a flatten bottleneck.
    else:
        raise AssertionError("VAE sampling without a bottleneck must fail")


    def make_variational_network(
        latent_dim_ratio: float = 1.0, 
        add_kl: bool = True, 
        build: bool = True, 
        connection_ids_dict: dict[int, list[int]] | None = None
    ) -> DiffusionTransformer:
        """Build a tiny KL bottleneck network for wrapper self-tests.

        Extends the base tiny factory to depth four, using transformer blocks at
        depths 1 and 4 and a flatten/unflatten pair at depths 2 and 3. A learned class
        token and token regularizers exercise auxiliary-loss paths. No connector routes
        are installed unless connection_ids_dict is supplied.

        Args:
            latent_dim_ratio (float): Latent-width multiplier forwarded as a one-element
                ratio list to the
                flatten reshaper. Values below one exercise learned latent projections;
                1.0 uses the full flattened width when KL sampling is enabled.
                Defaults to ``1.0``.
            add_kl (bool): Whether the flatten reshaper exposes a KL latent.
                Defaults to ``True``.
            build (bool): Whether to symbolically build the raw network.
                Defaults to ``True``.
            connection_ids_dict (dict[int, list[int]] | None): Depth-to-source-depth routes
                forwarded to the network. None explicitly
                supplies an empty mapping; a provided mapping is used without merging.
                Defaults to ``None``.

        Returns:
            DiffusionTransformer: New four-depth network with the requested bottleneck.
            build=True symbolically builds the network; False leaves construction deferred.
        """

        # Use a connector-free variational test fixture unless custom routes are supplied.
        return make_network(
            depth=4, 
            vit_block_ids=[1, 4], 
            cls_token_type="new_weight", 
            cls_token_regularizer_ids=[None], 
            reshaper_ids_dict={2: "flatten", 3: "unflatten"}, 
            reshaper_kwargs={
                "add_kl": add_kl, 
                "latent_dim_ratio": [latent_dim_ratio]
            }, 
            connection_ids_dict=(
                {} if connection_ids_dict is None else connection_ids_dict
            ), 
            build=build 
        )


    variational_cond = make_wrapper(
        network=make_variational_network(), 
        kl_loss_coef=0.01, 
        ctr_loss_coef=0.01, 
        kl_train_type="cond", 
        ctr_train_type="cond", 
        train_cfg_scale=None 
    )
    assert variational_cond.use_kl_loss and variational_cond.use_ctr_loss
    variational_cond_results = variational_cond.train_step((images, classes))
    assert {"kl_loss", "ctr_loss", "ctr_accuracy"} <= set(
        variational_cond_results
    )
    variational_uncond = make_wrapper(
        network=make_variational_network(), 
        kl_loss_coef=0.01, 
        ctr_loss_coef=0.01, 
        kl_train_type="uncond", 
        ctr_train_type="uncond", 
        train_cfg_scale=1.0 
    )
    variational_uncond_results = variational_uncond.train_step((images, classes))
    assert {"kl_loss", "ctr_loss", "ctr_accuracy"} <= set(
        variational_uncond_results
    )

    tensor_vae_labels = tf.constant([1, 2], dtype=tf.uint8)
    with patch.object(
        variational_cond, "postprocess", wraps=variational_cond.postprocess
    ) as postprocess:
        vae_images = variational_cond.sample_vae(
            network_name="raw", labels=tensor_vae_labels, seed=53
        )
    assert vae_images.shape == (2, 4, 4, 1)
    assert postprocess.call_count == 1
    assert postprocess.call_args.kwargs == {"clip": True}
    tf.debugging.assert_equal(vae_images, postprocess.call_args.args[0])
    for mode in ("standardize", "min-max"):
        pixel_vae_wrapper = make_wrapper(
            network=make_variational_network(), preprocess_type=mode
        )
        pixel_vae_sample = pixel_vae_wrapper.sample_vae(
            network_name="raw", labels=tensor_vae_labels, seed=53
        )
        assert pixel_vae_sample.shape == (2, 4, 4, 1)
        assert bool(tf.reduce_all((0.0 <= pixel_vae_sample) & (pixel_vae_sample <= 255.0)))
    full_reshaper = variational_cond.network.layers_dicts[1][
        variational_cond.network.R
    ]
    full_latent_width = int(full_reshaper.output_shape[1][-1])
    supplied_full_latent = tf.zeros((2, full_latent_width), dtype=tf.float32)
    supplied_vae_images = variational_cond.sample_vae(
        network_name="raw", labels=tensor_vae_labels, z=supplied_full_latent
    )
    assert supplied_vae_images.shape == (2, 4, 4, 1)
    supplied_sequence_images = variational_cond.sample_vae(
        network_name="raw", 
        labels=tensor_vae_labels, 
        z=[supplied_full_latent]
    )
    tf.debugging.assert_near(
        supplied_sequence_images, 
        supplied_vae_images
    )
    supplied_nested_images = variational_cond.sample_vae(
        network_name="raw", 
        labels=tensor_vae_labels, 
        z=supplied_full_latent.numpy().tolist()
    )
    tf.debugging.assert_near(
        supplied_nested_images, 
        supplied_vae_images
    )
    for invalid_z in (
        tf.zeros((1, full_latent_width), dtype=tf.float32), 
        tf.zeros((2, full_latent_width + 1), dtype=tf.float32), 
        tf.zeros((2, 1, full_latent_width), dtype=tf.float32)
    ):
        try:
            variational_cond.sample_vae(
                network_name="raw", 
                labels=tensor_vae_labels, 
                z=invalid_z
            )
        except (TypeError, ValueError, tf.errors.InvalidArgumentError):
            pass
        # VAE sampling must reject latent batch, width, or rank mismatches.
        else:
            raise AssertionError(
                f"Invalid VAE sampling latent accepted: {invalid_z.shape}"
            )
    list_vae_images = variational_cond.sample_vae(
        network_name="raw", labels=[1, 2], seed=53
    )
    assert list_vae_images.shape == (2, 4, 4, 1)
    default_label_vae_images = variational_cond.sample_vae(
        network_name="raw", labels=None, seed=53
    )
    assert default_label_vae_images.shape == (
        variational_cond.network.num_classes, 4, 4, 1
    )
    try:
        variational_cond.sample_vae(
            network_name="raw", labels=[[1, 2]], seed=53
        )
    except (ValueError, tf.errors.InvalidArgumentError):
        pass
    # VAE sampling must reject a matrix of conditioning labels.
    else:
        raise AssertionError("VAE labels must be one-dimensional")
    projected_vae = make_wrapper(
        network=make_variational_network(latent_dim_ratio=0.5), 
        use_ema=False, 
        test_network_name="raw"
    )
    random_projected_images = projected_vae.sample_vae(
        network_name="raw", labels=tensor_vae_labels, seed=53
    )
    assert random_projected_images.shape == (2, 4, 4, 1)
    projected_reshaper = projected_vae.network.layers_dicts[1][
        projected_vae.network.R
    ]
    projected_latent_width = int(projected_reshaper.output_shape[1][-1])
    projected_latent = tf.zeros((2, projected_latent_width), dtype=tf.float32)
    projected_images = projected_vae.sample_vae(
        network_name="raw", labels=tensor_vae_labels, z=projected_latent
    )
    assert projected_images.shape == (2, 4, 4, 1)

    # Mirror the central multi-level U-DiT bridge with training-only encoder
    # routes on its later flatten stages. Distinct ratios also cover a
    # full-width middle latent, for which no `/z` projector exists.
    multilevel_network = make_network(
        depth=8, 
        vit_block_ids=[1, 8], 
        connection_ids_dict={
            4: [1], 
            6: [0], 
            8: [3, 5, 7]
        }, 
        reshaper_ids_dict={
            2: "flatten", 3: "unflatten", 
            4: "flatten", 5: "unflatten", 
            6: "flatten", 7: "unflatten"
        }, 
        reshaper_kwargs={
            "add_kl": True, 
            "latent_dim_ratio": [0.5, 1.0, 0.25]
        }
    )
    multilevel_outputs = multilevel_network(
        (images, tf.zeros_like(classes), tensor_vae_labels), 
        full_return=True, 
        training=False
    )
    assert [
        int(z_mean.shape[-1])
        for z_mean, _ in multilevel_outputs[-1]
    ] == [8, 16, 4]
    assert multilevel_network.get_config()["reshaper_kwargs"][
        "latent_dim_ratio"
    ] == [0.5, 1.0, 0.25]
    # A bounded resume needs latents only for flatten stages that execute
    # before its exclusive maximum depth.
    truncated_multilevel, *_ = multilevel_network.encode(
        (
            [tf.zeros((2, 16), dtype=tf.float32)], 
            tf.zeros_like(classes), 
            tensor_vae_labels
        ), 
        min_depth=2, 
        max_depth=3, 
        training=False
    )
    assert truncated_multilevel.shape == (2, 4, 4)
    multilevel_vae = make_wrapper(
        network=multilevel_network
    )
    assert multilevel_vae.ema_network.reshaper_kwargs[
        "latent_dim_ratio"
    ] == [0.5, 1.0, 0.25]
    random_multilevel_images = multilevel_vae.sample_vae(
        network_name="ema", 
        labels=tensor_vae_labels, 
        seed=59
    )
    assert random_multilevel_images.shape == (2, 4, 4, 1)
    multilevel_latents = [
        tf.zeros((2, width), dtype=tf.float32)
        for width in (8, 16, 4)
    ]
    supplied_multilevel_images = multilevel_vae.sample_vae(
        network_name="raw", 
        labels=tensor_vae_labels, 
        z=multilevel_latents
    )
    assert supplied_multilevel_images.shape == (2, 4, 4, 1)
    try:
        multilevel_vae.sample_vae(
            network_name="raw", 
            labels=tensor_vae_labels, 
            z=multilevel_latents[:-1]
        )
    except ValueError as error:
        assert "3 latent tensors" in str(error)
    # A multilevel decoder must reject an incomplete list of supplied latents.
    else:
        raise AssertionError("Every multilevel VAE latent must be supplied")

    non_variational = make_wrapper(
        network=make_variational_network(add_kl=False), 
        use_ema=False, 
        test_network_name="raw"
    )
    try:
        non_variational.sample_vae(
            network_name="raw", labels=tensor_vae_labels, seed=53
        )
    except ValueError as error:
        assert "add_kl=True" in str(error)
    # A flatten bottleneck without KL sampling must not enable VAE generation.
    else:
        raise AssertionError("VAE sampling without add_kl must fail")

    original_bounds = wrapper.current_timesteps_bounds
    original_resolution = wrapper.current_resolution
    progressive_history = wrapper.fit_progressively(
        stage_tasks=[
            {"timesteps": (2, 4)}, 
            {"resolution": 4} 
        ], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        verbose=0 
    )
    assert len(progressive_history.progressive_stages) == 2
    assert wrapper.current_timesteps_bounds == original_bounds
    assert wrapper.current_resolution == original_resolution
    assert wrapper._add_depths(None)["network"]["added"] == 0

    syntax_wrapper = make_wrapper()
    syntax_history = syntax_wrapper.fit_progressively(
        stage_tasks=[
            "timesteps", 
            ("resolution", 4), 
            ["resolution", 4], 
            {"timesteps", "resolution"}, 
            frozenset({"timesteps"}), 
            {"timesteps": (0, 4), "resolution": 4} 
        ], 
        timestep_boundaries=[(2, 4), None, None, (1, 4), (0, 4), None], 
        resolutions=[None, None, None, 4, None, None], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=0, 
        verbose=0
    )
    assert len(syntax_history.progressive_stages) == 6
    assert syntax_history.epoch == []
    assert syntax_history.progressive_stages[3]["updates"] == {
        "timesteps": (1, 4), 
        "resolution": 4 
    }

    autogenerated_timesteps = make_wrapper().fit_progressively(
        "timesteps_only", 
        stages_num=2, 
        timestep_clustering_type="uniform", 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=0, 
        verbose=0 
    )
    assert autogenerated_timesteps.timestep_boundaries == [(2, 4), (0, 4)]
    assert autogenerated_timesteps.stage_tasks == ["timesteps", "timesteps"]
    autogenerated_resolutions = make_wrapper().fit_progressively(
        "resolutions_only", 
        stages_num=2, 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=0, 
        verbose=0
    )
    assert autogenerated_resolutions.resolutions == [2, 4]
    assert [
        record["resolution"]
        for record in autogenerated_resolutions.progressive_stages
    ] == [2, 4]

    supplied_timesteps = make_wrapper().fit_progressively(
        "timesteps_only", 
        timestep_boundaries=[(3, 4), (0, 4)], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=0, 
        verbose=0
    )
    assert supplied_timesteps.stages_num == 2
    supplied_resolutions = make_wrapper().fit_progressively(
        "resolutions_only", 
        resolutions=[2, 4], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=0, 
        verbose=0
    )
    assert supplied_resolutions.stages_num == 2

    depth_wrapper = make_wrapper()
    depth_history = depth_wrapper.fit_progressively(
        "depths_only", 
        depths=[None, "vision_transformer_block"], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=0, 
        final_epochs=1, 
        verbose=0
    )
    assert depth_wrapper.network.depth == depth_wrapper.ema_network.depth == 1
    assert (
        depth_history.progressive_stages[0]["depth_growth"]["network"]["added"]
        == 0
    )
    assert (
        depth_history.progressive_stages[1]["depth_growth"]["network"]["added"]
        == 1
    )
    assert depth_history.progressive_stages[-1]["stage"] == "final"
    assert depth_history.progressive_stages[-1]["network_depth"] == 1
    assert depth_history.progressive_stages[-1]["epochs_ran"] == 1

    epoch_plateau = make_wrapper().fit_progressively(
        [{"resolution": 4}], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=4, 
        final_epochs=0, 
        pacing_type="plateau", 
        earlystopping_type="epoch_wise", 
        monitor="noise_loss", 
        patience=0, 
        min_delta=1e9, 
        verbose=0
    )
    assert epoch_plateau.progressive_stages[0]["epochs_ran"] == 2
    batch_plateau = make_wrapper().fit_progressively(
        [{"resolution": 4}], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=5, 
        final_epochs=0, 
        pacing_type="plateau", 
        earlystopping_type="batch_wise", 
        monitor="noise_loss", 
        patience=1, 
        min_delta=1e9, 
        verbose=0 
    )
    assert batch_plateau.progressive_stages[0]["epochs_ran"] == 2

    failing_progressive = make_wrapper()
    failing_entry_bounds = failing_progressive.current_timesteps_bounds
    failing_entry_resolution = failing_progressive.current_resolution
    try:
        failing_progressive.fit_progressively(
            [{"timesteps": (2, 4), "resolution": 2}, object()], 
            x=dataset, 
            stages_verbose=False, 
            stage_epochs=0, 
            final_epochs=0, 
            verbose=0 
        )
    except ValueError as error:
        assert "Invalid stage task at index 1" in str(error)
    # An unsupported curriculum stage object must fail after restoring entry state.
    else:
        raise AssertionError("Invalid progressive stage objects must fail")
    assert failing_progressive.current_timesteps_bounds == failing_entry_bounds
    assert failing_progressive.current_resolution == failing_entry_resolution

    for unknown_task in (
        "resoluton", 
        {"resoluton"}, 
        {"resolution": 2, "resoluton": 4}
    ):
        with np.testing.assert_raises_regex(ValueError, "Unsupported progressive task"):
            failing_progressive.fit_progressively(
                [unknown_task], 
                x=dataset, 
                stages_verbose=False, 
                stage_epochs=0, 
                final_epochs=0, 
                verbose=0
            )
        assert failing_progressive.current_timesteps_bounds == failing_entry_bounds
        assert failing_progressive.current_resolution == failing_entry_resolution

    for forbidden_fit_argument in ({"epochs": 1}, {"initial_epoch": 0}):
        try:
            wrapper.fit_progressively(
                [{"resolution": 4}], 
                x=dataset, 
                stage_epochs=0, 
                final_epochs=0, 
                **forbidden_fit_argument
            )
        except AssertionError:
            pass
        # Direct epochs/initial_epoch arguments must not override curriculum pacing.
        else:
            raise AssertionError("Managed progressive epoch arguments must fail")
    for invalid_progressive_control in (
        {"timestep_clustering_type": "unknown"}, 
        {"pacing_type": "unknown"}, 
        {"earlystopping_type": "unknown"}, 
        {"monitor": "unknown"} 
    ):
        try:
            wrapper.fit_progressively(
                [{"resolution": 4}], 
                x=dataset, 
                stage_epochs=0, 
                final_epochs=0, 
                **invalid_progressive_control
            )
        except AssertionError:
            pass
        # Unsupported clustering, pacing, stopping, or monitor selectors must fail.
        else:
            raise AssertionError(
                f"Expected invalid progressive control: {invalid_progressive_control}"
            )
    for only_mode, missing_values in (
        ("timesteps_only", {}), 
        ("resolutions_only", {}), 
        ("depths_only", {"stages_num": 1}) 
    ):
        try:
            wrapper.fit_progressively(
                only_mode, 
                stage_epochs=0, 
                final_epochs=0, 
                **missing_values 
            )
        except ValueError:
            pass
        # Single-task curricula must reject absent stage counts or required stage values.
        else:
            raise AssertionError(f"Missing values must fail for {only_mode}")

    serialization_network = make_network(build=False)
    serialization_network.built = True
    serialization_wrapper = DiffusionModel(
        network=serialization_network, 
        use_ema=False, 
        test_network_name="raw", 
        test_steps=2
    )
    wrapper_config = serialization_wrapper.get_config()
    assert isinstance(wrapper_config["network"], dict)
    serialization_clone = DiffusionModel.from_config(wrapper_config)
    assert serialization_clone is not serialization_wrapper
    assert serialization_clone.network is not serialization_wrapper.network
    assert serialization_clone.network.get_config() \
        == serialization_wrapper.network.get_config()

    policy_wrapper = make_wrapper(
        use_ema=False, 
        test_network_name="raw", 
        trainable=False, 
        dynamic=True, 
        dtype="float64", 
        name="policy_wrapper" 
    )
    assert policy_wrapper.name == "policy_wrapper"
    assert policy_wrapper.trainable is False
    assert policy_wrapper.dtype_policy.name == "float64"
    assert policy_wrapper.dynamic is True
    assert policy_wrapper.sample(
        network_name="raw", labels=[1], steps=2, eta=0.0, seed=61
    ).dtype == tf.float64

    ema_before = [value.numpy().copy() for value in wrapper.ema_network.weights]
    wrapper.network.weights[0].assign_add(tf.ones_like(wrapper.network.weights[0]))
    assert wrapper.update_ema() is True
    assert not np.array_equal(ema_before[0], wrapper.ema_network.weights[0].numpy())
    assert wrapper.get_network("raw") is wrapper.network
    assert wrapper.get_network("ema") is wrapper.ema_network
    try:
        wrapper.get_network("unknown")
    except ValueError:
        pass
    # Selectors outside the supported network names must be rejected.
    else:
        raise AssertionError("Unknown network names must fail")

    topology_probe = SimpleNamespace(
        use_ema=True, 
        network=SimpleNamespace(weights=[tf.Variable(0.0)]), 
        ema_network=SimpleNamespace(weights=[]), 
        ema_decay=0.9 
    )
    try:
        DiffusionModel.update_ema(topology_probe)
    except AssertionError as error:
        assert "same topology" in str(error)
    # EMA must reject raw and averaged networks with different weight counts.
    else:
        raise AssertionError("Raw/EMA topology mismatch must fail")

    # Progressive growth has two distinct EMA-alignment guards: the number of
    # newly created weights must match, then every aligned shape must assign.
    # These probes isolate post-growth alignment after successful preflight.
    raw_count_weights = MagicMock()
    raw_count_weights.__iter__.side_effect = [
        iter(()), 
        iter(tuple([tf.Variable(0.0)])) 
    ]
    ema_count_weights = MagicMock()
    ema_count_weights.__iter__.side_effect = [iter(()), iter(())]
    progressive_count_probe = SimpleNamespace(
        _validate_progressive_growth=Mock(return_value=None), 
        network=SimpleNamespace(
            weights=raw_count_weights, 
            add_depths=Mock(return_value={"network": {"added": 1}}), 
            build=Mock(return_value=None)
        ), 
        ema_network=SimpleNamespace(
            weights=ema_count_weights, 
            add_depths=Mock(return_value={"network": {"added": 0}}), 
            build=Mock(return_value=None)
        )
    )
    try:
        DiffusionModel._add_depths(progressive_count_probe, "probe")
    except ValueError as error:
        assert "progressive depths have different weights" in str(error)
    # Depth growth must reject unequal numbers of new raw and EMA weights.
    else:
        raise AssertionError(
            "Progressive raw/EMA new-weight count mismatch must fail"
        )
    assert progressive_count_probe._validate_progressive_growth.call_count == 2

    raw_shape_weights = MagicMock()
    raw_shape_weights.__iter__.side_effect = [
        iter(()), 
        iter(tuple([tf.Variable(tf.zeros(tuple([1])))]))
    ]
    ema_shape_weights = MagicMock()
    ema_shape_weights.__iter__.side_effect = [
        iter(()), 
        iter(tuple([tf.Variable(tf.zeros(tuple([2])))]))
    ]
    progressive_shape_probe = SimpleNamespace(
        _validate_progressive_growth=Mock(return_value=None), 
        network=SimpleNamespace(
            weights=raw_shape_weights, 
            add_depths=Mock(return_value={"network": {"added": 1}}), 
            build=Mock(return_value=None)
        ), 
        ema_network=SimpleNamespace(
            weights=ema_shape_weights, 
            add_depths=Mock(return_value={"network": {"added": 1}}), 
            build=Mock(return_value=None)
        ) 
    )
    try:
        DiffusionModel._add_depths(progressive_shape_probe, "probe")
    except ValueError as error:
        assert "shape" in str(error).lower()
    # Depth growth must reject incompatible shapes in aligned raw and EMA weights.
    else:
        raise AssertionError(
            "Progressive raw/EMA new-weight shape mismatch must fail"
        )
    assert progressive_shape_probe._validate_progressive_growth.call_count == 2

    without_ema = make_wrapper(
        network=make_network(use_cfg=False), 
        use_ema=False, 
        test_network_name="raw", 
        p_uncond=0.9, 
        test_cfg_scale=9.0 
    )
    assert without_ema.ema_network is None
    assert without_ema.p_uncond == 0.0 and without_ema.test_cfg_scale == 1.0
    assert without_ema.update_ema() is False
    no_cfg_prepared = without_ema.prep_inputs(
        (images, classes), use_label_dropout=True, seed=59
    )
    tf.debugging.assert_equal(no_cfg_prepared[4], classes)
    assert "noise_loss" in without_ema.train_step((images, classes))
    no_cfg_sample = without_ema.sample(
        network_name="raw", labels=None, steps=2, eta=0.0, seed=59
    )
    assert no_cfg_sample.shape == (without_ema.network.num_labels, 4, 4, 1)
    assert without_ema.get_network("ema") is without_ema.network

    swap = make_wrapper(swap_noise_image=True)
    swap_prepared = swap.prep_inputs((images, classes), seed=31)
    tf.debugging.assert_near(swap_prepared[1], swap_prepared[3])
    try:
        swap.sample(network_name="raw", labels=[1])
    except ValueError as error:
        assert "flatten reshaper" in str(error)
    # Swapped-target sampling must use the VAE path and require its bottleneck.
    else:
        raise AssertionError("swap_noise_image must route through VAE sampling")

    invalid_cases = (
        {"test_network_name": "unknown"}, 
        {"ema_decay": -0.1}, 
        {"ema_decay": 1.0}, 
        {"ema_decay": float("nan")}, 
        {"test_steps": True}, 
        {"test_steps": 1}, 
        {"test_steps": 5}, 
        {"test_eta": -0.1}, 
        {"test_eta": 1.1}, 
        {"test_eta": float("nan")}, 
        {"train_noisified_min_timesteps": -1}, 
        {"test_noisified_min_timesteps": 3, 
         "test_noisified_max_timesteps": 2}, 
        {"test_noisified_max_timesteps": 5}, 
        {"p_uncond": -0.25}, 
        {"p_uncond": 1.25}, 
        {"p_uncond": float("nan")}, 
        {"kl_train_type": "unknown"}, 
        {"kl_train_type": "uncond", "train_cfg_scale": None}, 
        {"ctr_train_type": "unknown"}, 
        {"ctr_train_type": "uncond", "train_cfg_scale": None} 
    )
    for overrides in invalid_cases:
        try:
            DiffusionModel(
                network=make_network(), 
                **{"test_steps": 2, **overrides}
            )
        except AssertionError:
            pass
        # Invalid wrapper modes, probability bounds, or timestep controls must fail.
        else:
            raise AssertionError(f"Expected invalid wrapper config: {overrides}")

    for invalid_seed in (-1, 2 ** 32):
        try:
            DiffusionModel(network=make_network(), test_steps=2, seed=invalid_seed)
        except (TypeError, ValueError):
            pass
        # Wrapper seeds outside the supported unsigned 32-bit range must fail.
        else:
            raise AssertionError("Invalid wrapper seeds must fail")

    tf.keras.backend.clear_session()
    return {"DiffusionModel": "passed"}


class DiffusionModelSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiffusionModel": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
