"""Regression checks for UNetClassifier through its production model API."""

import tempfile
import unittest
from diffusion.models.convolution.unet_classifier import (
    UNetClassifier, 
    layers, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run compact call, KL, gradient, and serialization checks.

    Returns:
        dict[str, str]: ``{"UNetClassifier": "passed"}`` after all checks.

    The checks construct small TensorFlow models, reset Keras session state, and
    seed random streams. Successful completion returns the named pass mapping;
    failed numerical, shape, serialization, or invalid-input expectations raise.

    Raises:
        AssertionError: If a regression expectation fails.
        tf.errors.InvalidArgumentError: If a TensorFlow numerical assertion fails.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(109)
    common = {
        "num_classes": 2, 
        "use_cfg": True, 
        "timesteps": 4, 
        "image_size": 4, 
        "channels": 1, 
        "widths": tuple([2]), 
        "block_depth": 1, 
        "bottleneck_width": 3, 
        "bottleneck_depth": 1, 
        "image_embedding_dim": 2, 
        "time_embedding_dim": 3, 
        "label_embedding_dim": 2 
    }
    inputs = (
        tf.ones((2, 4, 4, 1)), 
        tf.constant([0, 3]), 
        tf.constant([0, 2]) 
    )

    model = UNetClassifier(
        feature_aggregation_ids_dict={1: tuple([-2])}, 
        **common 
    )
    outputs = model(inputs, full_return=True, training=False)
    assert set(outputs) == {
        "noises", "cond", "features_list", "regs_list", "z_vals_list", 
        "classes", "clf_cond", "clf_features_list", "clf_regs_list", 
        "clf_z_vals_list" 
    }
    assert outputs["noises"].shape == inputs[0].shape
    assert outputs["classes"].shape == (2, 2)
    assert outputs["classes"].dtype == tf.float32
    assert model.clf_has_cls_token is False
    assert model.clf_has_distil_token is False
    assert model.distil_token is None
    assert model.distil_classifier is None
    tf.debugging.assert_near(
        tf.reduce_sum(outputs["classes"], axis=-1), 
        tf.ones(tuple([2])) 
    )
    assert model.predict_noise(inputs).shape == inputs[0].shape
    assert model.predict_class(inputs).shape == (2, 2)
    assert len(model.clf_layers_dicts) == model.clf_depth + 1

    bottleneck_only = UNetClassifier(**{**common, "widths": ()})
    assert bottleneck_only.clf_dim == bottleneck_only.bottleneck_width
    assert bottleneck_only.predict_class(inputs).shape == (2, 2)

    dynamic_regularized = UNetClassifier(
        cls_token_regularizer_ids=[None], 
        clf_cls_token_regularizer_ids=[None], 
        classifier_only_distil_token=True, 
        **{**common, "num_classes": None}
    )
    from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier


    dynamic_wrapper = DiffusionClassifier(network=dynamic_regularized, use_ema=False, test_steps=2)
    dynamic_wrapper._check_new_labels(y=[0, 1], verbose=False)
    dynamic_regularized = dynamic_wrapper.network
    dynamic_outputs = dynamic_regularized(
        inputs, 
        full_return=True, 
        training=False
    )
    assert dynamic_outputs["classes"].shape == (2, 2)
    assert dynamic_outputs["distil_classes"].shape == (2, 2)
    assert all(item.shape == (2, 2) for item in dynamic_outputs["regs_list"])
    assert all(
        item.shape == (2, 2)
        for item in dynamic_outputs["clf_regs_list"][:-1]
    )

    distil_model = UNetClassifier(
        classifier_only_distil_token=True, 
        **common
    )
    distil_outputs = distil_model(inputs, full_return=True, training=False)
    assert distil_model.clf_has_distil_token is True
    assert distil_model.distil_token is not None
    assert distil_model.distil_classifier is not None
    assert distil_outputs["classes"].shape == (2, 2)
    assert distil_outputs["distil_classes"].shape == (2, 2)
    assert len(distil_model.predict_class(
        inputs, full_return=True, training=False
    )) == 6
    assert distil_model.predict_class(inputs, training=False).shape == (2, 2)
    distil_restored = UNetClassifier.from_config(distil_model.get_config())
    assert distil_restored(inputs)["distil_classes"].shape == (2, 2)

    max_pooled = UNetClassifier(
        force_global_avg_pooling=False, 
        classifier_only_distil_token=True, 
        **common
    )
    assert isinstance(
        max_pooled.classifier_feature_extractor, 
        layers.GlobalMaxPooling2D
    )
    assert max_pooled.predict_class(inputs).shape == (2, 2)
    assert max_pooled(inputs)["distil_classes"].shape == (2, 2)

    with tf.GradientTape() as tape:
        classes = model.predict_class(inputs, training=True)
        loss = tf.reduce_sum(classes[:, 0])
    gradients = tape.gradient(loss, model.classifier.trainable_variables)
    assert gradients and all(gradient is not None for gradient in gradients)

    variational = UNetClassifier(
        clf_reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [0.5]}, 
        **common
    )
    variational_output = variational(inputs, full_return=True, training=False)
    assert variational_output["clf_z_vals_list"][0][0].shape == (2, 1)
    assert variational_output["clf_z_vals_list"][0][1].shape == (2, 1)
    default_variational = UNetClassifier(
        clf_reshaper_kwargs={"add_kl": True, "latent_dim_ratio": []}, 
        **common
    )
    assert default_variational.clf_reshaper_kwargs[
        "latent_dim_ratio"
    ] == [1.0]

    restored = UNetClassifier.from_config(model.get_config())
    assert restored(inputs)["classes"].shape == (2, 2)
    assert len(restored.weights) == len(model.weights)
    json_restored = tf.keras.models.model_from_json(model.to_json())
    assert json_restored(inputs)["classes"].shape == (2, 2)

    growth = model.add_depths({
        "network": "convolution_block", 
        "classifier": "vision_transformer_block" 
    })
    assert growth["network"]["added"] == 1
    assert growth["classifier"] == {"before": 1, "added": 1, "after": 2}
    assert len(model.clf_layers_dicts) == model.clf_depth + 1
    model.build_model()
    grown_clone = UNetClassifier.from_config(model.get_config())
    assert grown_clone(inputs)["classes"].shape == (2, 2)
    assert len(grown_clone.weights) == len(model.weights)
    assert all(
        left.shape == right.shape
        for left, right in zip(model.weights, grown_clone.weights)
    )
    with tempfile.TemporaryDirectory() as directory:
        tf.train.Checkpoint(model=model).write(f"{directory}/checkpoint")

    main_variational = UNetClassifier(
        reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [0.5]}, 
        **common
    )

    wrapper = DiffusionClassifier(
        network=main_variational, 
        use_ema=False, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2, 
        mask_by_nulls=False, 
        p_uncond=0.0 
    )
    samples = wrapper.sample_vae(network_name="raw", labels=[0, 1], seed=7)
    assert samples.shape == inputs[0].shape

    tf.keras.backend.clear_session()
    return {"UNetClassifier": "passed"}


class UNetClassifierSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"UNetClassifier": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
