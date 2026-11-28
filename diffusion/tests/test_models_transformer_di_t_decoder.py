"""Regression checks for DiTDecoder through its production model API."""

import unittest
from diffusion.models.transformer.di_t_decoder import (
    DiTDecoder, 
    DiTDecoderBlock, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test decoder construction, context routing, execution, and growth.

    Returns:
        dict[str, str]: One passed entry for :class:`DiTDecoder`.

    The checks construct small TensorFlow models, reset Keras session state, and
    seed random streams. Successful completion returns the named pass mapping;
    failed numerical, shape, serialization, or invalid-input expectations raise.

    Raises:
        AssertionError: If a regression expectation fails.
        tf.errors.InvalidArgumentError: If a TensorFlow numerical assertion fails.
    """

    import numpy as np


    common = {
        "encoder_output_grid_size": 2, 
        "encoder_output_dim": 4, 
        "encoder_feature_grid_sizes": [2, 2], 
        "encoder_feature_dims": [4, 4], 
        "num_classes": 2, 
        "timesteps": 8, 
        "image_size": 4, 
        "channels": 1, 
        "patch_size": 2, 
        "dim": 4, 
        "mha_num_heads": 1, 
        "vit_block_mlp_ratio": 1.0, 
        "shift_inputs": False, 
        "build": False 
    }
    decoder = DiTDecoder(
        depth=1, 
        feature_aggregation_ids_dict={1: [0]}, 
        feature_aggregation_kwargs={"connect_type": "add"}, 
        cross_attention_aggregation_ids_dict={1: [-1]}, 
        cross_attention_aggregation_kwargs={"connect_type": "add"}, 
        **common
    )
    assert decoder.use_decoder_ids == [1]
    assert set(decoder.layers_dicts[0]) == {decoder.FA, decoder.CAA, decoder.VTB}

    images = tf.reshape(tf.range(32, dtype=tf.float32), (2, 4, 4, 1)) / 32
    times = tf.constant([1, 2], tf.int32)
    labels = tf.constant([1, 2], tf.uint8)
    encoder_cond = tf.ones((2, 4))
    encoder_features = [
        tf.ones((2, 4, 4)), 
        tf.fill((2, 4, 4), 2.0) 
    ]
    legacy = decoder(
        (images, times, labels), 
        encoder_cond, encoder_features, 
        full_return=True, training=False 
    )
    packed = decoder(
        (images, times, labels, encoder_cond, *encoder_features), 
        full_return=True, training=False
    )
    assert set(legacy) == {
        "noises", "cond", "features_list", "regs_list", "z_vals_list", 
        "decoder_cond", "decoder_features_list", "encoder_cond", 
        "encoder_features_list" 
    }
    np.testing.assert_allclose(legacy["noises"], packed["noises"], atol=1e-6)
    assert legacy["noises"].shape == (2, 4, 4, 1)
    assert len(legacy["features_list"]) == 2
    assert len(legacy["regs_list"]) == 2
    noise_full = decoder.predict_noise(
        (images, times, labels), encoder_cond, encoder_features, 
        full_return=True, training=False 
    )
    assert len(noise_full) == 5 and noise_full[0].shape == (2, 4, 4, 1)
    encoded = decoder.encode(
        (images, times, labels), encoder_cond, encoder_features, 
        training=False 
    )
    assert len(encoded) == 5 and encoded[0].shape == (2, 4, 4)

    symbolic_shapes = decoder._build_model(call_model=True)
    assert len(symbolic_shapes) == 6
    assert len(decoder.inputs) == 6 and set(decoder.outputs) == {"noises"}

    growth = decoder.add_depths({
        "feature_aggregator": {"ids": [-1]}, 
        "cross_attention_aggregator": {"ids": [0]}, 
        "vision_transformer_block": True 
    })
    assert growth["network"] == {"before": 1, "added": 1, "after": 2}
    assert isinstance(decoder.layers_dicts[-1][decoder.VTB], DiTDecoderBlock)
    assert decoder.feature_aggregation_ids_dict[2] == [1]
    assert decoder.cross_attention_aggregation_ids_dict[2] == [0]
    assert decoder((images, times, labels), encoder_cond, encoder_features)[
        "noises"
    ].shape == (2, 4, 4, 1)

    final_feature_growth = DiTDecoder(
        depth=0, 
        feature_aggregation_kwargs={"connect_type": "add"}, 
        **common
    )
    final_feature_growth.add_depths({"feature_aggregator": None})
    assert final_feature_growth.feature_aggregation_ids_dict == {1: [1]}
    assert final_feature_growth.FA in final_feature_growth.layers_dicts[0]

    feature_axis = DiTDecoder(
        depth=1, 
        feature_aggregation_ids_dict={1: [0, 1]}, 
        feature_aggregation_kwargs={"connect_axis": -1}, 
        dim_forced=False, 
        use_unpatchify=False, 
        **common
    )
    feature_axis_output = feature_axis(
        (images, times, labels), encoder_cond, encoder_features
    )["noises"]
    assert feature_axis.layers_dicts[0][feature_axis.FA].output_dim == 12
    assert feature_axis_output.shape == (2, 4, 12)

    connector_features = DiTDecoder(
        depth=1, 
        feature_aggregation_ids_dict={1: [0]}, 
        connection_ids_dict={1: [0]}, 
        feature_aggregation_kwargs={"connect_axis": -1}, 
        connection_kwargs={"connect_axis": -1}, 
        vit_block_ids=[], 
        use_decoder_ids=[], 
        dim_forced=False, 
        use_unpatchify=False, 
        **common
    )
    connector_output = connector_features(
        (images, times, labels), encoder_cond, encoder_features
    )["noises"]
    assert connector_features.layers_dicts[0][connector_features.FC].output_dim == 8
    assert connector_output.shape.rank == 3
    assert connector_features._get_last_grid_size(
        0, connector_features.layers_dicts, connector_features.grid_size
    ) == connector_features.grid_size
    assert connector_output.shape == (2, 4, 8)

    # Let this fixture infer encoder metadata from its changed final-feature shape.
    unknown_grid_features = DiTDecoder(
        depth=1, 
        vit_block_ids=[], 
        use_decoder_ids=[], 
        feature_aggregation_ids_dict={1: [0]}, 
        feature_aggregation_kwargs={"connect_axis": -1}, 
        use_unpatchify=False, 
        encoder_feature_grid_sizes=[None, 2], 
        encoder_feature_dims=[4, 4], 
        encoder_feature_is_flat=[False, False], 
        **{key: value for key, value in common.items() if key not in (
            "encoder_feature_grid_sizes", "encoder_feature_dims"
        )}
    )
    unknown_grid_handler = unknown_grid_features.layers_dicts[0][
        unknown_grid_features.FA
    ]
    assert unknown_grid_handler.grid_size is None
    assert unknown_grid_handler.output_is_flat is False
    unknown_grid_output = unknown_grid_features(
        (images, times, labels), 
        encoder_cond, 
        [tf.ones((2, 4, 4)), encoder_features[-1]]
    )["noises"]
    assert unknown_grid_output.shape == (2, 4, 4)

    try:
        # Remove previous encoder metadata before constructing the malformed-context fixture.
        DiTDecoder(
            depth=1, 
            cross_attention_aggregation_ids_dict={1: [0]}, 
            cross_attention_plug_type="queries", 
            encoder_feature_grid_sizes=[3, 2], 
            encoder_feature_dims=[4, 4], 
            **{key: value for key, value in common.items() if key not in (
                "encoder_feature_grid_sizes", "encoder_feature_dims"
            )}
        )
    except AssertionError:
        pass
    # Fail this regression if no exception occurs: Growth must preserve the existing output
    # grid.
    else:
        raise AssertionError("Cross-attention queries must match decoder tokens.")

    grid_guard = DiTDecoder(depth=0, **common)
    try:
        grid_guard.add_depths("downsampler")
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Growth must preserve the existing output
    # grid.
    else:
        raise AssertionError("Growth must preserve the existing output grid.")
    assert grid_guard.depth == 0 and not grid_guard.layers_dicts

    decoder.set_encoder_feature_metadata([4, 4, 4], [2, 2, 2])
    assert decoder.encoder_output_dim == 4
    try:
        decoder.set_encoder_feature_metadata([8, 4, 4], [2, 2, 2])
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Existing encoder metadata must be immutable.
    else:
        raise AssertionError("Existing encoder metadata must be immutable.")
    try:
        decoder.set_encoder_feature_metadata([4, 4, 4, 8], [2, 2, 2, 2])
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Progressive metadata must preserve final
    # shape.
    else:
        raise AssertionError("Progressive metadata must preserve final shape.")

    # Regenerate encoder metadata for the alternate routing fixture.
    bottleneck = DiTDecoder(
        depth=2, 
        vit_block_ids=[], 
        use_decoder_ids=[], 
        reshaper_ids_dict={1: "flatten", 2: "unflatten"}, 
        reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [0.5]}, 
        cls_token_regularizer_ids=[2], 
        encoder_feature_grid_sizes=[2], 
        encoder_feature_dims=[4], 
        **{key: value for key, value in common.items() if key not in (
            "encoder_feature_grid_sizes", "encoder_feature_dims"
        )} 
    )
    bottleneck_full = bottleneck.predict_noise(
        (images, times, labels), encoder_cond, [encoder_features[-1]], 
        full_return=True, training=False
    )
    assert bottleneck_full[0].shape == (2, 4, 4, 1)
    assert bottleneck_full[3][-1].shape == (2, 2)
    assert bottleneck_full[4][0][0].shape[0] == 2
    assert bottleneck_full[4][0][1].shape == bottleneck_full[4][0][0].shape
    assert bottleneck._get_last_grid_size(
        0, bottleneck.layers_dicts, bottleneck.grid_size
    ) == 0
    assert bottleneck._get_last_grid_size(
        1, bottleneck.layers_dicts, bottleneck.grid_size
    ) == 2

    multilevel = DiTDecoder(
        depth=8, 
        vit_block_ids=[], 
        use_decoder_ids=[], 
        feature_aggregation_ids_dict={4: [0], 6: [1]}, 
        reshaper_ids_dict={
            2: "flatten", 3: "unflatten", 
            4: "flatten", 5: "unflatten", 
            6: "flatten", 7: "unflatten"
        }, 
        reshaper_kwargs={
            "add_kl": True, 
            "latent_dim_ratio": [0.5, 1.0, 0.25]
        }, 
        **common
    )
    multilevel_full = multilevel.predict_noise(
        (images, times, labels), 
        encoder_cond, 
        encoder_features, 
        full_return=True, 
        training=False
    )
    assert [
        int(z_mean.shape[-1])
        for z_mean, _ in multilevel_full[-1]
    ] == [8, 16, 4]
    resumed_multilevel = multilevel.predict_noise(
        ([tf.zeros((2, 16))] * 3, times, labels), 
        None, 
        [None, None], 
        min_depth=2, 
        training=False
    )
    assert resumed_multilevel.shape == (2, 4, 4, 1)
    truncated_multilevel = multilevel.decode(
        ([tf.zeros((2, 16))], times, labels), 
        None, 
        [None, None], 
        min_depth=2, 
        max_depth=3, 
        training=False
    )
    assert truncated_multilevel[0].shape == (2, 4, 4)

    # Use separate label conditioning in the depth-zero regularizer fixture.
    depth_zero_reg = DiTDecoder(
        depth=0, 
        decoder_separate_cond=True, 
        cls_token_regularizer_ids=[0], 
        encoder_feature_grid_sizes=[2], 
        encoder_feature_dims=[4], 
        **{key: value for key, value in common.items() if key not in (
            "encoder_feature_grid_sizes", "encoder_feature_dims"
        )}
    )
    zero_full = depth_zero_reg.predict_noise(
        (images, times, labels), encoder_cond, [encoder_features[-1]], 
        full_return=True 
    )
    assert zero_full[3][0].shape == (2, 2)

    # Remove base encoder metadata so the focused fixture supplies its own dimensions.
    all_regularizers = DiTDecoder(
        depth=1, 
        cls_token_type="label", 
        cls_token_regularizer_ids=[0, 1], 
        encoder_feature_grid_sizes=[2], 
        encoder_feature_dims=[4], 
        **{key: value for key, value in common.items() if key not in (
            "encoder_feature_grid_sizes", "encoder_feature_dims"
        )} 
    )
    all_regs = all_regularizers.predict_noise(
        (images, times, labels), encoder_cond, [encoder_features[-1]], 
        full_return=True 
    )[3]
    assert len(all_regs) == 2
    assert all(reg.shape == (2, 2) for reg in all_regs)

    config = decoder.get_config()
    clone = DiTDecoder.from_config(config)
    assert clone.encoder_feature_dims == [4, 4, 4]
    assert clone.depth == 2 and clone.use_decoder_ids == [1, 2]
    assert clone.cross_attention_aggregation_ids_dict[1] == [1]
    assert clone.name == decoder.name

    for bad_kwargs in (
        {"feature_aggregation_kwargs": {"unknown": True}}, 
        {"cross_attention_aggregation_kwargs": {"unknown": True}} 
    ):
        try:
            DiTDecoder(depth=1, **bad_kwargs, **common)
        except AssertionError:
            pass
        # Fail this regression if no exception occurs: Encoder feature counts must match
        # metadata.
        else:
            raise AssertionError("Unknown aggregation kwargs must fail.")
    try:
        decoder((images, times, labels), encoder_cond, [encoder_features[0]])
    except ValueError:
        pass
    # Fail this regression if no exception occurs: Encoder feature counts must match metadata.
    else:
        raise AssertionError("Encoder feature counts must match metadata.")

    tf.keras.backend.clear_session()
    return {"DiTDecoder": "passed"}


class DiTDecoderSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiTDecoder": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
