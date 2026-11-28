"""Regression checks for DiffusionTransformer through its production model API."""

import unittest
from diffusion.models.transformer.diffusion_transformer import (
    DiffusionTransformer, 
    DiTDecoderBlock, 
    layers, 
    models, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run deterministic, CPU-small integration tests for DiffusionTransformer.

    The checks cover depth-zero and multi-depth execution, every condition and
    class-token mode, additive/concatenative mergers, CNN and linear patching,
    decoder/encoder attention blocks, both cross-attention plug directions,
    routed and relative IDs, spatial mixers/scalers, variational reshaping,
    auxiliary token heads, output alternatives, progressive depth growth,
    configuration reconstruction, resolution changes, and invalid arguments.

    Returns:
        dict[str, str]: ``{"DiffusionTransformer": "passed"}`` after all
        assertions succeed.

    The checks construct small TensorFlow models, reset Keras session state, and
    seed random streams. Successful completion returns the named pass mapping;
    failed numerical, shape, serialization, or invalid-input expectations raise.

    Raises:
        AssertionError: If a regression expectation fails.
        tf.errors.InvalidArgumentError: If a TensorFlow numerical assertion fails.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(101)
    images = tf.reshape(tf.linspace(-1.0, 1.0, 32), (2, 4, 4, 1))
    times = tf.constant([0, 3], dtype=tf.int32)
    labels = tf.constant([1, 2], dtype=tf.uint8)
    inputs = (images, times, labels)
    base = {
        "num_classes": 2, 
        "use_cfg": True, 
        "timesteps": 4, 
        "image_size": 4, 
        "channels": 1, 
        "patch_size": 2, 
        "dim": 4, 
        "mha_num_heads": 1, 
        "vit_block_mlp_ratio": 1.0 
    }

    depth_zero = DiffusionTransformer(depth=0, **base)
    output, cond, features, regs, z_values = depth_zero(
        inputs, full_return=True, training=False
    )
    assert output.shape == (2, 4, 4, 1)
    assert output.dtype == tf.float32
    assert cond.shape == (2, 4)
    assert len(depth_zero.layers_dicts) == 0
    assert len(features) == len(regs) == 1
    assert z_values == []
    assert depth_zero.current_resolution == 4
    assert depth_zero._build_model(call_model=False) == [
        tf.TensorShape([None, 4, 4, 1]), 
        tf.TensorShape([None]), 
        tf.TensorShape([None])
    ]

    for cond_type in (None, "time", "label", "time_label"):
        model = DiffusionTransformer(
            depth=1, 
            cond_type=cond_type, 
            ln_no_adaptation=cond_type is None, 
            use_unpatchify=cond_type is not None, 
            **base
        )
        value, merged, stage_features, stage_regs, _ = model(
            inputs, full_return=True, training=False
        )
        # Expect image output when the fixture enables unpatchification, otherwise token output.
        assert value.shape == (
            (2, 4, 4, 1) if cond_type is not None else (2, 4, 4)
        )
        assert len(stage_features) == len(stage_regs) == 2
        assert (merged is None) == (cond_type is None)

    concat_conditions = DiffusionTransformer(
        depth=0, 
        cond_dim=4, 
        conds_merger_type="concat", 
        patches_conds_merger_type="concat", 
        **base
    )
    concat_tokens, concat_cond = concat_conditions.embed_inputs(
        inputs, 
        "time_label", 
        training=False
    )
    assert concat_cond.shape == (2, 4)
    assert concat_tokens.shape == (2, 4, 8)
    additive_patches = DiffusionTransformer(
        depth=0, 
        cond_dim=4, 
        patches_conds_merger_type="add", 
        **base
    )
    assert additive_patches(inputs, training=False).shape == (2, 4, 4, 1)

    for patchify_with_cnn in (False, True):
        for shift_inputs in (False, True):
            model = DiffusionTransformer(
                depth=0, 
                patchify_with_cnn=patchify_with_cnn, 
                shift_inputs=shift_inputs, 
                **base
            )
            tokens, _ = model.embed_inputs(
                inputs, model.cond_type, training=False
            )
            assert tokens.shape == (2, 4, 4)
            # Verify shifted patch ordering in the shift-input test case.
            if shift_inputs:
                tf.debugging.assert_near(
                    tokens[:, 0, :], 
                    tf.repeat(tokens[:1, 0, :], 2, axis=0)
                )

    for token_type in ("new_weight", "time", "label", "time_label"):
        for merger_type in ("add", "concat"):
            model = DiffusionTransformer(
                depth=0, 
                cls_token_type=token_type, 
                cls_token_pos_merger_type=merger_type, 
                **base
            )
            selected_inputs = inputs
            selected_times, selected_labels = selected_inputs[1:]
            tokens, (_, time_embeds, label_embeds) = model.embed_inputs(
                selected_inputs, model.cond_type, 
                full_return=True, training=False
            )
            tokens = model.prepend_single_token(
                tokens, model.cls_token, token_type, 
                time_embeds=time_embeds, 
                label_embeds=label_embeds, 
                times=selected_times, 
                labels=selected_labels, 
                training=False 
            )
            expected_batch = 2
            assert tokens.shape[0] == expected_batch and tokens.shape[1] == 5
            assert model(selected_inputs, training=False).shape == (
                expected_batch, 4, 4, 1
            )

    configured_token = DiffusionTransformer(
        depth=0, 
        cls_token_type="new_weight", 
        cls_token_freq_dim=2, 
        cls_token_mlp_ratio=2.0, 
        final_ffn_activation_func="tanh", 
        **base
    )
    configured_token_output = configured_token(inputs, training=False)
    assert configured_token.cls_token_freq_dim == 2
    assert configured_token.cls_token_mlp_ratio == 2.0
    assert configured_token.final_ffn_activation_func == "tanh"
    assert configured_token_output.shape == (2, 4, 4, 1)
    assert bool(tf.reduce_all(tf.abs(configured_token_output) <= 1.0))

    for plug_type in ("values", "queries"):
        routed = DiffusionTransformer(
            depth=2, 
            connection_ids_dict={2: [0, 1]}, 
            connection_kwargs={"connect_type": "concat", "mlp_output_dim": 4}, 
            cross_attention_ids_dict={2: [-2]}, 
            cross_attention_kwargs={"connect_type": "concat", "mlp_output_dim": 4}, 
            cross_attention_plug_type=plug_type, 
            vit_block_ids=[1, 2], 
            use_decoder_ids=[1], 
            **base
        )
        routed_output = routed(inputs, training=False)
        assert routed_output.shape == (2, 4, 4, 1)
        assert routed.connection_ids_dict == {2: [0, 1]}
        assert routed.cross_attention_ids_dict == {2: [1]}
        assert routed.vit_block_ids == [1, 2]
        assert routed.use_decoder_ids == [1]

    normalized = DiffusionTransformer(
        depth=2, 
        build=False, 
        vit_block_ids=[None], 
        local_mixer_ids=[-1], 
        cls_token_regularizer_ids=[None], 
        connection_ids_dict={2: [None]}, 
        **base
    )
    assert normalized.vit_block_ids == [1, 2]
    assert normalized.local_mixer_ids == [2]
    assert normalized.cls_token_regularizer_ids == [0, 1, 2]
    assert normalized.connection_ids_dict == {2: [0, 1]}
    assert normalized._handle_ids([-1, -3], depth=2) == [2, 0]

    local = DiffusionTransformer(
        depth=1, 
        vit_block_ids=[], 
        local_mixer_ids=[1], 
        local_mixer_kwargs={
            "kernel_size": 3, 
            "use_pointwise": True, 
            "pointwise_dim_ratio": 1, 
            "pos_embed_type": None 
        }, 
        **base
    )
    assert local(inputs, training=False).shape == (2, 4, 4, 1)

    for dim_forced in (False, True):
        for use_pointwise in (False, True):
            expanded_local = DiffusionTransformer(
                depth=1, 
                dim_forced=dim_forced, 
                vit_block_ids=[], 
                local_mixer_ids=[1], 
                local_mixer_kwargs={
                    "use_pointwise": use_pointwise, 
                    "pointwise_dim_ratio": 2, 
                    "depth_multiplier": 2, 
                    "pos_embed_type": None
                }, 
                **base
            )
            # Forced mixers restore the input width; unforced mixers retain expansion.
            expected_width = 4 if dim_forced else 8
            assert expanded_local.layers_dicts[0][
                expanded_local.LM
            ].output_dim == expected_width
            assert expanded_local(inputs, training=False).shape == (2, 4, 4, 1)

    forced_local_position = DiffusionTransformer(
        depth=1, 
        vit_block_ids=[], 
        local_mixer_ids=[1], 
        local_mixer_kwargs={"pos_merger_type": "concat"}, 
        **base
    )
    assert forced_local_position.layers_dicts[0][
        forced_local_position.LM
    ].output_dim == 4
    assert forced_local_position(inputs, training=False).shape == (2, 4, 4, 1)

    for method in ("avg_pooling", "max_pooling", "cnn_stride"):
        down = DiffusionTransformer(
            depth=1, 
            vit_block_ids=[], 
            downsample_ids=[1], 
            downsample_kwargs={"scaling_method": method}, 
            use_unpatchify=False, 
            **base 
        )
        assert down(inputs, training=False).shape[1] == 1
    pooled_ratio = DiffusionTransformer(
        depth=1, 
        vit_block_ids=[], 
        downsample_ids=[1], 
        downsample_kwargs={
            "cnn_dim_ratio": 2, 
            "pos_embed_type": None
        }, 
        use_unpatchify=False, 
        **base
    )
    assert pooled_ratio.layers_dicts[0][pooled_ratio.DS].mlp is None
    for method in ("cnn_transpose", "interpolate", "cnn_interpolate"):
        up = DiffusionTransformer(
            depth=1, 
            vit_block_ids=[], 
            upsample_ids=[1], 
            upsample_kwargs={"scaling_method": method}, 
            use_unpatchify=False, 
            **base
        )
        assert up(inputs, training=False).shape[1] == 16

    for add_kl in (False, True):
        bottleneck = DiffusionTransformer(
            depth=2, 
            vit_block_ids=[], 
            reshaper_ids_dict={1: "flatten", 2: "unflatten"}, 
            reshaper_kwargs={"add_kl": add_kl, "latent_dim_ratio": [1.0]}, 
            **base 
        )
        value, _, _, _, latent = bottleneck(inputs, full_return=True, training=False)
        assert value.shape == (2, 4, 4, 1)
        # Validate tensor latent statistics for a KL-enabled reshaper.
        if add_kl:
            assert len(latent) == 1
            assert latent[0][0].shape == latent[0][1].shape == (2, 16)
        # Keep disabled KL metadata empty.
        else:
            assert latent == []

    multilevel_resume = DiffusionTransformer(
        depth=6, 
        vit_block_ids=[], 
        reshaper_ids_dict={
            1: "flatten", 2: "unflatten", 
            3: "flatten", 4: "unflatten", 
            5: "flatten", 6: "unflatten"
        }, 
        reshaper_kwargs={
            "add_kl": True, 
            "latent_dim_ratio": [1.0, 1.0, 1.0]
        }, 
        **base
    )
    # The exclusive stop precedes both later flatten stages, so a bounded
    # resume needs only the representation consumed by depth 2.
    truncated_tokens, *_ = multilevel_resume.encode(
        ([tf.zeros((2, 16))], times, labels), 
        min_depth=1, 
        max_depth=2, 
        training=False
    )
    assert truncated_tokens.shape == (2, 4, 4)

    regularized = DiffusionTransformer(
        depth=1, 
        cls_token_type="new_weight", 
        cls_token_regularizer_ids=[None], 
        cls_token_regularizer_kwargs={
            "start": 0, "end": 1, "mlp_ratio": 2.0
        }, 
        **base
    )
    _, _, _, regularizers, _ = regularized(inputs, full_return=True, training=False)
    assert len(regularizers) == 2
    assert all(item.shape == (2, 2) for item in regularizers)
    tf.debugging.assert_near(
        tf.reduce_sum(regularizers[1], axis=-1), tf.ones(tuple([2])), atol=1e-5
    )
    assert isinstance(regularized.labels_embed_reg, models.Sequential)
    assert regularized.labels_embed_reg.layers[0].units == 8
    assert regularized.labels_embed_reg.layers[0].activation.__name__ == "tanh"
    assert (
        regularized.get_config()["cls_token_regularizer_kwargs"]["mlp_ratio"]
        == 2.0
    )
    direct_regularizer = DiffusionTransformer(
        depth=0, 
        cls_token_regularizer_ids=[0], 
        **base
    )
    assert isinstance(direct_regularizer.labels_embed_reg, layers.Dense)
    flat = regularized.slice_and_flatten_tokens(tf.ones((2, 3, 4)), 0, 2)
    assert flat.shape == (2, 8)
    already_flat = tf.ones((2, 8))
    assert regularized.slice_and_flatten_tokens(
        already_flat, 0, 2
    ) is already_flat

    for residual in (False, True):
        refined = DiffusionTransformer(
            depth=0, 
            use_refiner_cnn=True, 
            refiner_cnn_hidden_dim=2, 
            refiner_cnn_residual=residual, 
            final_activation_func="sigmoid", 
            **base 
        )
        refined_output = refined(inputs, training=False)
        assert refined_output.shape == (2, 4, 4, 1)
        assert bool(tf.reduce_all((0.0 <= refined_output) & (refined_output <= 1.0)))
    token_output = DiffusionTransformer(depth=0, use_unpatchify=False, **base)(
        inputs, training=False
    )
    assert token_output.shape == (2, 4, 4)

    resized = DiffusionTransformer(depth=0, **base)
    resized.set_current_resolution(8)
    large_inputs = (
        tf.zeros((1, 8, 8, 1)), 
        tf.zeros(tuple([1]), dtype=tf.int32), 
        tf.ones(tuple([1]), dtype=tf.uint8) 
    )
    assert resized(large_inputs, training=False).shape == (1, 8, 8, 1)
    resized.set_current_resolution(None)
    assert resized.current_resolution == 4

    progressive = DiffusionTransformer(depth=0, **base)
    assert progressive.add_depths(None)["network"] == {
        "before": 0, "added": 0, "after": 0
    }
    growth = progressive.add_depths([
        "vision_transformer_block", 
        {"feature_connector": {"ids": [-1]}}, 
        ("vision_transformer_block", "cls_token_regularizer") 
    ])
    assert growth["network"] == {"before": 0, "added": 3, "after": 3}
    assert progressive(inputs, training=False).shape == (2, 4, 4, 1)
    assert progressive.get_variables_names()
    clone = DiffusionTransformer.from_config(progressive.get_config())
    assert clone.depth == 3
    assert clone(inputs, training=False).shape == (2, 4, 4, 1)
    progressive.connection_kwargs["connect_type"] = "add"
    progressive.use_decoder_ids.append(99)
    progressive.cls_token_regularizer_kwargs["start"] = 1
    pristine_defaults = DiffusionTransformer(depth=0, **base)
    assert pristine_defaults.connection_kwargs == {}
    assert pristine_defaults.use_decoder_ids == []
    assert pristine_defaults.cls_token_regularizer_kwargs == {
        "start": 0, "end": 1, 
        "train_type": "normal", "distil_type": "hard"
    }

    progressive_cross = DiffusionTransformer(depth=0, **base)
    cross_growth = progressive_cross.add_depths({
        "cross_attention_connector": {"ids": [-1]}, 
        "vision_transformer_block": {
            "use_decoder": True, 
            "mlp_output_dim": 4 
        } 
    })
    assert cross_growth["network"] == {"before": 0, "added": 1, "after": 1}
    assert progressive_cross.cross_attention_ids_dict == {1: [0]}
    assert progressive_cross.use_decoder_ids == [1]
    assert progressive_cross.vit_block_mlp_output_dims == {1: 4}
    assert progressive_cross.CAC in progressive_cross.layers_dicts[0]
    assert isinstance(
        progressive_cross.layers_dicts[0][progressive_cross.VTB], 
        DiTDecoderBlock
    )
    assert progressive_cross(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_local = DiffusionTransformer(depth=0, **base)
    assert progressive_local.add_depths("local_mixer")["network"]["added"] == 1
    assert progressive_local.local_mixer_ids == [1]
    assert progressive_local.LM in progressive_local.layers_dicts[0]
    assert progressive_local(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_spatial = DiffusionTransformer(depth=0, **base)
    spatial_growth = progressive_spatial.add_depths([
        "downsampler", 
        "upsampler" 
    ])
    assert spatial_growth["network"] == {"before": 0, "added": 2, "after": 2}
    assert progressive_spatial.downsample_ids == [1]
    assert progressive_spatial.upsample_ids == [2]
    assert progressive_spatial.DS in progressive_spatial.layers_dicts[0]
    assert progressive_spatial.US in progressive_spatial.layers_dicts[1]
    assert progressive_spatial(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_reshape = DiffusionTransformer(depth=0, **base)
    reshape_growth = progressive_reshape.add_depths([
        {
            "reshaper": {
                "reshape_type": "flatten", 
                "latent_dim_ratio": 0.5
            }
        }, 
        {"reshaper": {"reshape_type": "unflatten"}} 
    ])
    assert reshape_growth["network"] == {"before": 0, "added": 2, "after": 2}
    assert progressive_reshape.reshaper_ids_dict == {
        1: "flatten", 
        2: "unflatten" 
    }
    assert progressive_reshape.reshaper_kwargs["latent_dim_ratio"] == [0.5]
    assert all(
        progressive_reshape.R in stage
        for stage in progressive_reshape.layers_dicts
    )
    assert progressive_reshape(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_disabled = DiffusionTransformer(depth=0, **base)
    disabled_growth = progressive_disabled.add_depths({
        "vision_transformer_block": False
    })
    assert disabled_growth["network"] == {"before": 0, "added": 1, "after": 1}
    assert progressive_disabled.layers_dicts[0] == {}
    assert progressive_disabled.vit_block_ids == []
    assert progressive_disabled(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_empty = DiffusionTransformer(depth=0, **base)
    assert progressive_empty.add_depths([])["network"] == {
        "before": 0, 
        "added": 0, 
        "after": 0 
    }
    collection_growth = progressive_empty.add_depths({
        "local_mixer", 
        "vision_transformer_block" 
    })
    assert collection_growth["network"] == {"before": 0, "added": 1, "after": 1}
    frozen_growth = progressive_empty.add_depths(
        frozenset({"vision_transformer_block"})
    )
    assert frozen_growth["network"] == {"before": 1, "added": 1, "after": 2}
    assert progressive_empty.local_mixer_ids == [1]
    assert progressive_empty.vit_block_ids == [1, 2]
    assert progressive_empty(inputs, training=False).shape == (2, 4, 4, 1)

    progressive_connector_options = DiffusionTransformer(depth=0, **base)
    connector_growth = progressive_connector_options.add_depths([
        {"feature_connector": True}, 
        {"feature_connector": None}, 
        {"feature_connector": 0}, 
        {"cross_attention_connector": True} 
    ])
    assert connector_growth["network"] == {"before": 0, "added": 4, "after": 4}
    assert progressive_connector_options.connection_ids_dict == {
        1: [0], 
        2: [1], 
        3: [0] 
    }
    assert progressive_connector_options.cross_attention_ids_dict == {4: [3]}
    assert progressive_connector_options(inputs, training=False).shape == (
        2, 4, 4, 1
    )

    progressive_rollback = DiffusionTransformer(depth=0, **base)
    rollback_metadata_names = (
        "connection_ids_dict", 
        "cross_attention_ids_dict", 
        "vit_block_ids", 
        "use_decoder_ids", 
        "vit_block_mlp_output_dims", 
        "local_mixer_ids", 
        "downsample_ids", 
        "upsample_ids", 
        "reshaper_ids_dict", 
        "reshaper_kwargs", 
        "cls_token_regularizer_ids" 
    )
    rollback_metadata = {
        name: getattr(progressive_rollback, name).copy()
        for name in rollback_metadata_names
    }
    try:
        progressive_rollback.add_depths({
            "vision_transformer_block": {"mlp_output_dim": 6}
        })
    except ValueError as error:
        assert "preserve the output-head feature dimension" in str(error)
    # Fail this regression if no exception occurs: Incompatible progressive output grid must
    # fail.
    else:
        raise AssertionError("Incompatible progressive output width must fail")
    assert progressive_rollback.depth == 0
    assert len(progressive_rollback.layers_dicts) == 0
    assert all(
        getattr(progressive_rollback, name) == rollback_metadata[name]
        for name in rollback_metadata_names
    )
    try:
        progressive_rollback.add_depths({
            "reshaper": {"reshape_type": "flatten"}
        })
    except ValueError as error:
        assert "consecutive flatten/unflatten pairs" in str(error)
    # Fail this regression if no exception occurs: Incompatible progressive output grid must
    # fail.
    else:
        raise AssertionError("An incomplete progressive reshape pair must fail")
    assert progressive_rollback.depth == 0
    assert len(progressive_rollback.layers_dicts) == 0
    assert all(
        getattr(progressive_rollback, name) == rollback_metadata[name]
        for name in rollback_metadata_names
    )
    assert progressive_rollback(inputs, training=False).shape == (2, 4, 4, 1)

    grid_rollback = DiffusionTransformer(depth=0, **base)
    try:
        grid_rollback.add_depths("downsampler")
    except ValueError as error:
        assert "preserve the output-head token grid" in str(error)
    # Fail this regression if no exception occurs: Incompatible progressive output grid must
    # fail.
    else:
        raise AssertionError("Incompatible progressive output grid must fail")
    assert grid_rollback.depth == 0 and not grid_rollback.layers_dicts

    parser_rollback = DiffusionTransformer(depth=0, **base)
    parser_metadata = {
        name: getattr(parser_rollback, name).copy()
        for name in rollback_metadata_names
    }
    try:
        parser_rollback.add_depths(["local_mixer", "unknown"])
    except ValueError as error:
        assert "Unknown progressive classifier layer" in str(error)
    # Fail this regression if no exception occurs: A later unknown progressive layer must fail.
    else:
        raise AssertionError("A later unknown progressive layer must fail")
    assert parser_rollback.depth == 0
    assert len(parser_rollback.layers_dicts) == 0
    assert all(
        getattr(parser_rollback, name) == parser_metadata[name]
        for name in rollback_metadata_names
    )

    positional_modes = (
        "new_weight", "1d_sincos", "1d_interpolate", 
        "1d_learned_interpolate", "2d_sincos", 
        "2d_interpolate", "2d_learned_interpolate"
    )
    for positional_mode in positional_modes:
        positional = DiffusionTransformer(
            depth=0, 
            patches_pos_embed_type=positional_mode, 
            **base
        )
        assert positional(inputs, training=False).shape == (2, 4, 4, 1)
        positional.set_current_resolution(8)
        assert positional(large_inputs, training=False).shape == (1, 8, 8, 1)
    concatenated_position = DiffusionTransformer(
        depth=0, 
        patches_pos_merger_type="concat", 
        **base
    )
    concat_position_tokens, _ = concatenated_position.embed_inputs(
        inputs, concatenated_position.cond_type, training=False
    )
    assert concat_position_tokens.shape == (2, 4, 4)
    assert concatenated_position(inputs, training=False).shape == (2, 4, 4, 1)

    embedding_options = (
        {
            "time_embed_type": "new_weight", 
            "time_freq_dim": 2, 
            "time_embed_trainable": False, 
            "time_mlp_ratio": 2.0, 
            "label_embed_type": "new_weight", 
            "label_freq_dim": 2, 
            "label_embed_trainable": False, 
            "label_mlp_ratio": 2.0 
        }, 
        {
            "time_embed_type": "1d_sincos", 
            "time_freq_dim": 4, 
            "time_embed_trainable": True, 
            "time_mlp_ratio": 1.0, 
            "label_embed_type": "1d_sincos", 
            "label_freq_dim": 4, 
            "label_embed_trainable": True, 
            "label_mlp_ratio": 1.0 
        }
    )
    for embed_kwargs in embedding_options:
        embedded = DiffusionTransformer(depth=0, **base, **embed_kwargs)
        embedded_cond, embedded_time, embedded_label = embedded.embed_conditions(
            times, labels, "time_label", full_return=True, training=True
        )
        assert embedded_cond.shape == embedded_time.shape == embedded_label.shape == (
            2, 4
        )
        assert embedded(inputs, training=True).shape == (2, 4, 4, 1)
        # Learned time embeddings stay trainable; initialized tables follow their trainable
        # flag.
        assert embedded.time_embedder.embed.trainable is (
            True if embed_kwargs["time_embed_type"] == "new_weight"
            else embed_kwargs["time_embed_trainable"]
        )
        # Learned label embeddings stay trainable; initialized tables follow their trainable
        # flag.
        assert embedded.label_embedder.embed.trainable is (
            True if embed_kwargs["label_embed_type"] == "new_weight"
            else embed_kwargs["label_embed_trainable"]
        )

    unforced = DiffusionTransformer(
        depth=2, 
        dim_forced=False, 
        connection_ids_dict={2: [0, 1]}, 
        connection_kwargs={"connect_type": "concat"}, 
        **base
    )
    assert unforced.layers_dicts[1][unforced.FC].output_dim == 8
    assert unforced(inputs, training=False).shape == (2, 4, 4, 1)
    additive_connection = DiffusionTransformer(
        depth=2, 
        connection_ids_dict={2: [0, 1]}, 
        connection_kwargs={"connect_type": "add"}, 
        **base
    )
    assert additive_connection(inputs, training=False).shape == (2, 4, 4, 1)

    # Replace only the attention-head count in this alternate-capacity fixture.
    explicit_attention = DiffusionTransformer(
        depth=1, 
        mha_key_dim=2, 
        mha_value_dim=3, 
        mha_num_heads=2, 
        vit_block_mlp_output_dims={1: 6}, 
        droppath_rate=0.5, 
        drop_per_sample=False, 
        **{key: value for key, value in base.items() if key != "mha_num_heads"}
    )
    attention_block = explicit_attention.layers_dicts[0][explicit_attention.VTB]
    assert attention_block.key_dim == 2
    assert attention_block.value_dim == 3
    assert attention_block.mlp_output_dim == 6
    assert attention_block.droppath_rate == 0.5
    assert attention_block.drop_per_sample is False
    attention_training = explicit_attention(inputs, training=True)
    attention_evaluation = explicit_attention(inputs, training=False)
    assert attention_training.shape == attention_evaluation.shape == (2, 4, 4, 1)
    assert bool(tf.reduce_all(tf.math.is_finite(attention_training)))

    broad_local = DiffusionTransformer(
        depth=1, 
        vit_block_ids=[], 
        local_mixer_ids=[1], 
        local_mixer_kwargs={
            "embed_temperature": 10.0, 
            "use_layer_norm": True, 
            "ln_mlp_ratio": 1.0, 
            "ln_no_adaptation": False, 
            "kernel_size": 3, 
            "strides": 1, 
            "depth_multiplier": 2, 
            "use_pointwise": False, 
            "zero_init": True, 
            "pos_embed_type": "2d_sincos", 
            "pos_interpolation_method": "bilinear", 
            "pos_merger_type": "add", 
            "mlp_ratio": 1.0, 
            "mlp_activation_func": "gelu", 
            "mlp_output_dim": 4 
        }, 
        **base 
    )
    assert broad_local(inputs, training=True).shape == (2, 4, 4, 1)

    resumable = DiffusionTransformer(depth=2, **base)
    full_tokens, full_cond, _, _, _ = resumable.encode(inputs, training=False)
    first_tokens, first_cond, first_features, first_regs, _ = resumable.encode(
        inputs, max_depth=1, training=False
    )
    assert first_tokens.shape == (2, 4, 4)
    assert first_cond.shape == full_cond.shape == (2, 4)
    assert len(first_features) == len(first_regs) == 2
    resumed_tokens, resumed_cond, resumed_features, resumed_regs, _ = resumable.encode(
        (first_features[1], times, labels), 
        min_depth=1, training=False
    )
    tf.debugging.assert_near(resumed_tokens, full_tokens, atol=1e-5)
    tf.debugging.assert_near(resumed_cond, full_cond, atol=1e-5)
    assert resumed_features[0] is None and resumed_features[1] is first_features[1]
    assert len(resumed_regs) == 3
    resumed_output = resumable(
        (first_features[1], times, labels), 
        min_depth=1, 
        training=False
    )
    assert resumed_output.shape == (2, 4, 4, 1)

    policy = DiffusionTransformer(
        depth=0, 
        name_prefix="policy__", 
        dtype="float64", 
        name="policy_transformer", 
        **base
    )
    assert policy.name == "policy_transformer"
    assert policy.dtype_policy.name == "float64"
    assert policy.patch_embedder.name.startswith("policy__")
    assert policy(inputs, training=False).dtype == tf.float64
    policy_config = policy.get_config()
    assert policy_config["name_prefix"] == "policy__"
    assert policy_config["name"] == policy.name
    assert tf.keras.dtype_policies.get(policy_config["dtype"]).name == "float64"
    policy_clone = DiffusionTransformer.from_config(policy_config)
    assert policy_clone.name == policy.name
    assert policy_clone.dtype_policy.name == "float64"
    assert policy_clone.patch_embedder.name.startswith("policy__")

    invalid_cases = (
        {"image_size": 5}, 
        {"cond_type": None, "ln_no_adaptation": False}, 
        {"cls_token_type": "unknown"}, 
        {"cross_attention_plug_type": "unknown"}, 
        {"connection_ids_dict": {2: [0]}, "depth": 1}, 
        {"connection_ids_dict": {1: [-1]}, "depth": 2}, 
        {"connection_kwargs": {"unknown": 1}}, 
        {"cross_attention_kwargs": {"unknown": 1}}, 
        {"local_mixer_kwargs": {"unknown": 1}}, 
        {"downsample_kwargs": {"unknown": 1}}, 
        {"upsample_kwargs": {"unknown": 1}}, 
        {"reshaper_kwargs": {"unknown": 1}}, 
        {"cls_token_regularizer_kwargs": {"unknown": 1}} 
    )
    for overrides in invalid_cases:
        try:
            DiffusionTransformer(build=False, **{**base, **overrides})
        except AssertionError:
            pass
        # Fail this regression if no exception occurs: min_depth greater than depth must be
        # rejected.
        else:
            raise AssertionError(f"Expected invalid configuration to fail: {overrides}")
    try:
        DiffusionTransformer(
            depth=2, 
            vit_block_ids=[], 
            reshaper_ids_dict={1: "flatten", 2: "unflatten"}, 
            reshaper_kwargs={
                "add_kl": True, 
                "latent_dim_ratio": [1e-12]
            }, 
            build=False, 
            **base
        )
    except ValueError:
        pass
    # Fail this regression if no exception occurs: min_depth greater than depth must be
    # rejected.
    else:
        raise AssertionError("A zero-width transformer latent must fail.")
    for bad_resolution in (0, 3, 4.5):
        try:
            depth_zero.set_current_resolution(bad_resolution)
        except AssertionError:
            pass
        # Fail this regression if no exception occurs: min_depth greater than depth must be
        # rejected.
        else:
            raise AssertionError(f"Expected invalid resolution: {bad_resolution}")
    try:
        depth_zero.encode(inputs, min_depth=1)
    except AssertionError:
        pass
    # Fail this regression if no exception occurs: min_depth greater than depth must be
    # rejected.
    else:
        raise AssertionError("min_depth greater than depth must be rejected")
    try:
        progressive.add_depths("unknown")
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Unknown progressive layers must be rejected.
    else:
        raise AssertionError("Unknown progressive layers must be rejected")

    tf.keras.backend.clear_session()
    return {"DiffusionTransformer": "passed"}


class DiffusionTransformerSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiffusionTransformer": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
