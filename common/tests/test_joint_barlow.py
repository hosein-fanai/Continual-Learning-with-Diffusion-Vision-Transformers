"""Verify optional feature Barlow and stateless primary losses on native DiT wrappers."""

from __future__ import annotations

import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.config import DiffusionClassifierConfig, DiffusionClassifierV2Config
from common.tests import test_clean_classifier_training as fixtures
from diffusion import DiffusionClassifier, DiffusionClassifierV2


class JointBarlowTests(unittest.TestCase):
    """Exercise real gradients, native optimizer partitions and default-off compatibility."""

    make_network = fixtures.CleanClassifierTrainingTests.make_network

    def setUp(self) -> None:
        """Prepare distinct small RGB images with an explicit native model seed."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")
        tf.keras.utils.set_random_seed(419)
        self.raw_images = tf.reshape(tf.linspace(0., 255., 4 * 4 * 4 * 3), (4, 4, 4, 3))
        self.labels = tf.constant([0, 1, 0, 1], dtype=tf.int32)

    def tearDown(self) -> None:
        """Release bounded fixtures in their separate test process."""

        tf.keras.backend.clear_session()
        gc.collect()

    def make_wrapper(self, version: str = "v1", coefficient: float = 0., 
                     noise_weight: float = 1., classifier_weight: float = 1., loss: str = "mse", 
                     use_ema: bool = False) -> DiffusionClassifier:
        """Construct either native optimizer topology with open deterministic feature branches."""

        network = self.make_network(
            channels=3, ln_no_adaptation=True, clf_ln_no_adaptation=True, 
            vit_block_dropout_rate=0., droppath_rate=0., clf_vit_block_dropout_rate=0., clf_droppath_rate=0., 
            classifier_dropout_rate=0., seed=419
        )
        cls = DiffusionClassifier if version == "v1" else DiffusionClassifierV2
        wrapper = cls(
            network=network, use_ema=use_ema, test_network_name="ema" if use_ema else "raw", preprocess_type="standardize", 
            scheduler_name="linear", test_steps=2, p_uncond=.25, mask_by_nulls=False, 
            noise_loss_coef=noise_weight, clf_loss_coef=classifier_weight, barlow_loss_coef=coefficient, 
            clf_distil_loss_coef=0., noise_distil_loss_coef=0., seed=419
        )
        wrapper.compile(optimizer=tf.keras.optimizers.SGD(.01), loss=loss, run_eagerly=True, jit_compile=False)
        return wrapper

    def test_default_off_preserves_native_training_without_feature_forwards(self) -> None:
        """Zero coefficient creates neither Barlow state nor additional work in either wrapper."""

        self.assertEqual(DiffusionClassifierConfig().barlow_loss_coef, 0.)
        self.assertEqual(DiffusionClassifierV2Config().barlow_loss_coef, 0.)
        self.assertEqual(DiffusionClassifierConfig(barlow_loss_coef=.3).kwargs()["barlow_loss_coef"], .3)
        for version in ("v1", "v2"):
            with self.subTest(version=version):
                wrapper = self.make_wrapper(version)
                self.assertNotIn("barlow", wrapper._random_streams)
                self.assertFalse(hasattr(wrapper, "barlow_loss_tracker"))
                with patch.object(wrapper, "compute_barlow_loss", side_effect=AssertionError("Disabled Barlow executed")):
                    # V1 exposes one joint optimizer step.
                    if version == "v1":
                        result = wrapper.train_step((self.raw_images, self.labels))
                    # V2 retains its independent generator and discriminator steps.
                    else:
                        wrapper.generator_train_step((self.raw_images, self.labels))
                        result = wrapper.discriminator_train_step((self.raw_images, self.labels))
                self.assertNotIn("barlow_loss", result)

    def test_v1_barlow_only_updates_connected_features_once(self) -> None:
        """A zero CE/noise objective still learns native features through the added same-tape term."""

        wrapper = self.make_wrapper(coefficient=.5, noise_weight=0., classifier_weight=0.)
        before = [variable.numpy().copy() for variable in wrapper.network.trainable_variables]
        classifier_before = [value.copy() for value in wrapper.network.classifier.get_weights()]
        result = wrapper.train_step((self.raw_images, self.labels))
        self.assertEqual(int(wrapper.optimizer.iterations), 1)
        self.assertTrue(np.isfinite(float(result["barlow_loss"])))
        self.assertGreater(float(result["barlow_loss"]), 0.)
        self.assertTrue(any(not np.array_equal(value, variable.numpy())
                            for value, variable in zip(before, wrapper.network.trainable_variables)))
        for actual, expected in zip(wrapper.network.classifier.get_weights(), classifier_before):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(float(result["loss"]), .5 * float(result["barlow_loss"]), rtol=1e-6)
        self.assertFalse(wrapper.supports_jit)

    def test_v2_barlow_runs_only_in_discriminator_and_preserves_generator_group(self) -> None:
        """Generator work consumes no views; the classifier update cannot mutate its disjoint variables."""

        wrapper = self.make_wrapper("v2", coefficient=.5, classifier_weight=0.)
        state = wrapper._random_streams["barlow"].state.numpy().copy()
        with patch.object(wrapper, "compute_barlow_loss", side_effect=AssertionError("Generator used Barlow")):
            wrapper.generator_train_step((self.raw_images, self.labels))
        np.testing.assert_array_equal(wrapper._random_streams["barlow"].state.numpy(), state)
        generator = [variable.numpy().copy() for variable in wrapper.gen_trainable_variables]
        classifier = [variable.numpy().copy() for variable in wrapper.clf_trainable_variables]
        result = wrapper.discriminator_train_step((self.raw_images, self.labels))
        self.assertEqual(int(wrapper.gen_optimizer.iterations), 1)
        self.assertEqual(int(wrapper.clf_optimizer.iterations), 1)
        self.assertGreater(float(result["barlow_loss"]), 0.)
        for actual, expected in zip(wrapper.gen_trainable_variables, generator):
            np.testing.assert_array_equal(actual.numpy(), expected)
        self.assertTrue(any(not np.array_equal(value, variable.numpy())
                            for value, variable in zip(classifier, wrapper.clf_trainable_variables)))

    def test_enabled_barlow_executes_in_native_tensorflow_graphs(self) -> None:
        """Ordinary traced training retains the feature objective in both optimizer topologies."""

        for version in ("v1", "v2"):
            with self.subTest(version=version):
                wrapper = self.make_wrapper(version, coefficient=.2)
                step = wrapper.train_step if version == "v1" else wrapper.discriminator_train_step

                @tf.function(jit_compile=False)
                def train(images: tf.Tensor, labels: tf.Tensor) -> dict:
                    """Trace the actual native step with the non-XLA augmentation graph."""

                    return step((images, labels))

                result = train(self.raw_images, self.labels)
                self.assertGreater(float(result["barlow_loss"]), 0.)
                loss_metric = wrapper.total_loss_tracker if version == "v1" else wrapper.clf_loss_tracker
                self.assertTrue(np.isfinite(float(result[loss_metric.name])))
                self.assertTrue(np.isfinite(float(result[wrapper.barlow_loss_tracker.name])))
                optimizer = wrapper.optimizer if version == "v1" else wrapper.clf_optimizer
                self.assertEqual(int(optimizer.iterations), 1)

    def test_primary_helper_uses_configured_loss_and_changes_no_training_state(self) -> None:
        """Primary components retain configured MAE, stateless corruption and an externally owned tape."""

        for version in ("v1", "v2"):
            with self.subTest(version=version):
                wrapper = self.make_wrapper(version, noise_weight=.7, classifier_weight=.2, loss="mae")
                images = wrapper.preprocess(self.raw_images)
                streams = {key: stream.state.numpy().copy() for key, stream in wrapper._random_streams.items()}
                metrics = [value.numpy().copy() for metric in wrapper.metrics for value in metric.variables]
                raw = [value.copy() for value in wrapper.network.get_weights()]
                original_loss = wrapper._compute_base_loss
                observed = []

                def configured_loss(target: tf.Tensor, prediction: tf.Tensor, *args: object, **kwargs: object) -> tf.Tensor:
                    """Record native reconstruction arguments while retaining the configured loss."""

                    observed.append(tf.reduce_mean(tf.abs(target - prediction)))
                    return original_loss(target, prediction, *args, **kwargs)

                with patch.object(wrapper, "_compute_base_loss", side_effect=configured_loss), \
                     patch.object(wrapper, "apply_grads", side_effect=AssertionError("Helper applied gradients")), \
                     patch.object(wrapper, "update_ema", side_effect=AssertionError("Helper updated EMA")):
                    with tf.GradientTape() as tape:
                        result = wrapper.compute_joint_primary_losses(images, self.labels, seed=83, training=False)
                    gradients = tape.gradient(result["loss"], wrapper.network.trainable_variables)
                    repeated = wrapper.compute_joint_primary_losses(images, self.labels, seed=83, training=False)
                connected = [gradient.values if isinstance(gradient, tf.IndexedSlices) else gradient
                             for gradient in gradients if gradient is not None]
                self.assertTrue(any(bool(tf.reduce_any(gradient != 0.)) for gradient in connected))
                np.testing.assert_allclose(result["noise_loss"].numpy(), observed[0].numpy(), rtol=1e-6)
                np.testing.assert_allclose(result["loss"].numpy(), 
                                           .7 * result["noise_loss"].numpy() + .2 * result["classifier_loss"].numpy(), rtol=1e-6)
                self.assertEqual(float(result["barlow_loss"]), 0.)
                for key in result:
                    np.testing.assert_array_equal(result[key].numpy(), repeated[key].numpy())
                for key, stream in wrapper._random_streams.items():
                    np.testing.assert_array_equal(stream.state.numpy(), streams[key])
                for actual, expected in zip(wrapper.network.get_weights(), raw):
                    np.testing.assert_array_equal(actual, expected)
                for actual, expected in zip([value for metric in wrapper.metrics for value in metric.variables], metrics):
                    np.testing.assert_array_equal(actual.numpy(), expected)
                self.assertEqual(int(wrapper.optimizer.iterations), 0)

    def test_joint_and_barlow_objectives_use_only_the_requested_branch(self) -> None:
        """Check denoising, classifier CE and all four feature views on distinct native branches."""

        wrapper = self.make_wrapper(coefficient=.2, use_ema=True)
        images = wrapper.preprocess(self.raw_images)
        # A positional training=False must still run on raw, even with EMA selected for testing.
        with patch.object(wrapper.ema_network, "call", side_effect=AssertionError("Raw denoising used EMA")), \
             patch.object(wrapper.ema_network, "predict_class", side_effect=AssertionError("Raw features used EMA")), \
             patch.object(wrapper.network, "predict_class", wraps=wrapper.network.predict_class) as raw:
            wrapper.compute_joint_primary_losses(images, self.labels, 83, False)
            wrapper.compute_barlow_loss(images, 83, False)
            self.assertEqual(len(raw.call_args_list), 9)
            self.assertTrue(all(call.kwargs["training"] is False for call in raw.call_args_list))
        # The EMA objective must never route its Barlow views or denoiser through raw.
        with patch.object(wrapper.network, "call", side_effect=AssertionError("EMA denoising used raw")), \
             patch.object(wrapper.network, "predict_class", side_effect=AssertionError("EMA features used raw")), \
             patch.object(wrapper.ema_network, "predict_class", wraps=wrapper.ema_network.predict_class) as ema:
            result = wrapper.compute_joint_primary_losses(images, self.labels, 83, network_name="ema", training=False)
            self.assertGreater(float(result["barlow_loss"]), 0.)
            self.assertEqual([bool(call.kwargs.get("full_return")) for call in ema.call_args_list], 
                             [False, True, True, True, True])
            ema.reset_mock()
            wrapper.compute_barlow_loss(images, 83, network_name="ema", training=False)
            self.assertEqual(len(ema.call_args_list), 4)
            self.assertTrue(all(call.kwargs["training"] is False for call in ema.call_args_list))

    def test_hybrid_v2_combined_step_preserves_joint_coefficients_and_trains_projector(self) -> None:
        """One native step includes the weighted projected VI and both configured primary losses."""

        from semantic_consolidation.joint_pretraining import joint_pretraining
        from semantic_consolidation.tmcl import TMCLTrainer
        from semantic_consolidation.tmcl_config import TMCLSettings
        from semantic_consolidation.tmcl_phases import build_tmcl_heads


        for weight in (0., .5):
            with self.subTest(weight=weight):
                wrapper = self.make_wrapper(noise_weight=.7, classifier_weight=.2)
                settings = TMCLSettings(
                    batch_size=4, warmup_epochs=0, augmentation_views=2, projector_hidden=8, 
                    projector_dim=6, predictor_hidden=8, backbone_scope="classifier", vi_weight=weight, 
                    pretrain_epochs=0, seed=419
                )
                trainer = TMCLTrainer(wrapper, [[0, 1]], settings)
                classifier = wrapper.network.classifier
                before = [variable.numpy().copy() for variable in classifier.trainable_variables]
                with joint_pretraining(wrapper, trainer, weight):
                    result = wrapper.train_step((self.raw_images, self.labels))
                native_loss = .7 * result[wrapper.noise_loss_tracker.name] + .2 * result[wrapper.clf_loss_tracker.name]
                self.assertEqual(int(wrapper.optimizer.iterations), 1)
                self.assertTrue(any(not np.array_equal(old, variable.numpy())
                                    for old, variable in zip(before, classifier.trainable_variables)))
                # The projector must receive gradients in addition to the native classifier update.
                if weight:
                    loss = float(result["tmcl_pretrain_loss"])
                    self.assertGreater(loss, 0.)
                    expected = build_tmcl_heads(trainer.feature_dim, settings, seed=settings.seed)["vi"]
                    self.assertTrue(any(not np.array_equal(initial.numpy(), learned.numpy()) for initial, learned in zip(
                        expected.trainable_variables, trainer.heads["vi"].trainable_variables
                    )))
                    native_loss += weight * loss
                else:  # Zero first-stage VI can recover the ordinary loss without a projection network.
                    self.assertNotIn("tmcl_pretrain_loss", result)
                    self.assertIsNone(trainer.heads)
                np.testing.assert_allclose(float(result["loss"]), float(native_loss), rtol=1e-5)

    def test_enabled_barlow_state_survives_weights_restoration(self) -> None:
        """The independent augmentation stream resumes the same next feature objective."""

        wrapper = self.make_wrapper(coefficient=.2)
        wrapper.train_step((self.raw_images, self.labels))
        self.assertEqual(wrapper.get_config()["barlow_loss_coef"], .2)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "barlow.weights.h5")
            wrapper.save_weights(path)
            restored = self.make_wrapper(coefficient=.2)
            restored.load_weights(path)
            first = wrapper.compute_barlow_loss(
                wrapper.preprocess(self.raw_images), seed=wrapper._random_streams["barlow"].next_seed(), training=False
            )
            second = restored.compute_barlow_loss(
                restored.preprocess(self.raw_images), seed=restored._random_streams["barlow"].next_seed(), training=False
            )
            np.testing.assert_array_equal(first.numpy(), second.numpy())
