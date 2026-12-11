"""Verify that public evaluate overrides apply to one call and restore prior settings."""

import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.tests import test_clean_classifier_training as classifier_fixtures
from common.tests import test_joint_barlow as barlow_fixtures
from diffusion import DiffusionModel, DiffusionTransformer
from diffusion.tests import test_wrapper_image_objectives as fixtures


class EvaluateOverrideTests(unittest.TestCase):
    """Exercise traced evaluation, temporary frozen probes, callbacks and failure recovery."""

    setUp = fixtures.WrapperImageObjectiveTests.setUp
    model = fixtures.WrapperImageObjectiveTests.model

    def test_scoped_coefficients_probes_and_metrics_in_traced_evaluate(self) -> None:
        """Switch metrics on and off between evaluations without leaking into later training."""

        model = self.model(image_loss_coef=0.4, force_test_image_loss=False)
        original = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertIn("image_loss", original)
        self.assertNotIn("kid_loss", original)

        scored = model.evaluate(
            self.images, self.labels, noise_loss_coef=0., image_loss_coef=0., fid_loss_coef=0.25, 
            force_test_kid=True, use_test_precision=True, use_test_recall=True, 
            use_test_conditional_label_consistency=True, use_tstr_accuracy=True, 
            image_metric_feature_extractor_path=self.features, image_metric_classifier_path=self.classifier, 
            tstr_classifier_path=self.classifier, batch_size=4, return_dict=True, verbose=0
        )
        self.assertNotIn("image_loss", scored)
        self.assertTrue(np.isfinite(scored["kid_loss"]))
        self.assertAlmostEqual(scored["loss"], 0.25 * scored["fid_loss"], places=5)
        for key in ("precision", "recall", "conditional_label_consistency", "tstr"):
            self.assertTrue(0. <= scored[key] <= 1., key)

        restored = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertEqual(set(restored), set(original))
        np.testing.assert_allclose(restored["loss"], restored["noise_loss"] + 0.4 * restored["image_loss"], rtol=2e-6)
        self.assertEqual(model.get_config()["fid_loss_coef"], 0.)
        self.assertIsNone(model.image_metric_feature_extractor_path)
        trained = model.train_on_batch(self.images, self.labels, return_dict=True)
        self.assertIn("image_loss", trained)
        self.assertNotIn("fid_loss", trained)
        self.assertNotIn("precision", trained)

    def test_callback_failure_restores_bounds_and_sampling_options(self) -> None:
        """Callbacks see the temporary sampling configuration; an interrupted run restores it."""

        network = DiffusionTransformer(
            image_size=4, channels=1, patch_size=2, dim=4, depth=1, mha_num_heads=1, 
            vit_block_mlp_ratio=1., num_classes=2, timesteps=8, use_cfg=True, seed=18
        )
        model = DiffusionModel(network, test_network_name="raw", test_cfg_scale=1., test_steps=3, test_eta=0.)
        model.compile(optimizer="sgd", loss="mse", jit_compile=False)
        model.set_timestep_bounds(0, 6)
        observed = []

        def stop_after_batch(batch: int, logs: dict | None = None) -> None:
            """Record the effective callback configuration while evaluation is in progress."""

            observed.append((model.test_network_name, model.test_cfg_scale, model.test_steps, model.test_eta, 
                             model._active_min_timestep, model._active_max_timestep, "image_loss" in logs))
            raise RuntimeError("evaluation interrupted")

        callback = tf.keras.callbacks.LambdaCallback(on_test_batch_end=stop_after_batch)
        with self.assertRaisesRegex(RuntimeError, "evaluation interrupted"):
            model.evaluate(
                self.images, self.labels, network_name="ema", test_cfg_scale=2., test_steps=5, test_eta=0.4, 
                test_noisified_min_timesteps=2, test_noisified_max_timesteps=4, force_test_image_loss=False, 
                callbacks=[callback], batch_size=4, verbose=0
            )
        self.assertEqual(observed, [("ema", 2., 5, 0.4, 2, 4, False)])
        self.assertEqual((model.test_network_name, model.test_cfg_scale, model.test_steps, model.test_eta), ("raw", 1., 3, 0.))
        self.assertEqual((model._active_min_timestep, model._active_max_timestep), (0, 6))
        self.assertTrue(model.force_test_image_loss)
        default = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertIn("image_loss", default)

    def test_probe_loading_failure_restores_preconfigured_feature_evaluation(self) -> None:
        """A missing per-call feature extractor leaves the configured extractor and losses usable."""

        model = self.model(kid_loss_coef=0.2, image_metric_feature_extractor_path=self.features)
        with patch("diffusion.metrics.reconstruction_image_metrics._load_evaluation_model", side_effect=OSError("missing extractor")) as load:
            disabled = model.evaluate(self.images, self.labels, kid_loss_coef=0., image_metric_feature_extractor_path="missing.keras", 
                                      batch_size=4, return_dict=True, verbose=0)
            self.assertNotIn("kid_loss", disabled)
            with self.assertRaisesRegex(OSError, "missing extractor"):
                model.evaluate(self.images, self.labels, kid_loss_coef=0., force_test_fid=True, 
                               image_metric_feature_extractor_path="missing.keras", return_dict=True, verbose=0)
            load.assert_called_once_with("missing.keras")
            with self.assertRaisesRegex(OSError, "missing extractor"):
                model.evaluate(self.images, self.labels, image_metric_feature_extractor_path=None, verbose=0)
            load.assert_called_with(None)
        restored = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertIn("kid_loss", restored)
        self.assertNotIn("fid_loss", restored)
        self.assertEqual(model.image_metric_feature_extractor_path, self.features)
        self.assertAlmostEqual(float(model.kid_loss_coef), 0.2, places=6)


class ClassifierEvaluateOverrideTests(unittest.TestCase):
    """Verify that the classifier evaluation branch honors its own controls."""

    setUp = classifier_fixtures.CleanClassifierTrainingTests.setUp
    tearDown = classifier_fixtures.CleanClassifierTrainingTests.tearDown
    make_network = classifier_fixtures.CleanClassifierTrainingTests.make_network
    make_wrapper = classifier_fixtures.CleanClassifierTrainingTests.make_wrapper

    def test_scoped_classifier_losses_and_noising(self) -> None:
        """Enable a per-call corruption cap and suppress the primary loss and accuracy."""

        model = self.make_wrapper(clf_train_noisy_input_type="noisy", clf_train_class_input_type="all_classes", 
                                  clf_train_type="cond", clf_loss_coef=1., clf_acc_coef=1.)
        self.assertFalse(model._classifier_noising_enabled(False))
        observed = []
        callback = tf.keras.callbacks.LambdaCallback(on_test_begin=lambda logs: observed.append(
            (model.clf_test_noisified_max_timesteps, model._classifier_noising_enabled(False))
        ))
        scoped = model.evaluate(self.images, self.labels, clf_loss_coef=0., clf_acc_coef=0., clf_test_noisified_max_timesteps=3, 
                                callbacks=[callback], batch_size=4, return_dict=True, verbose=0)
        self.assertNotIn("classifier_loss", scoped)
        self.assertNotIn("classifier_accuracy", scoped)
        self.assertEqual(observed, [(3, True)])
        self.assertFalse(model._classifier_noising_enabled(False))
        restored = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertIn("classifier_loss", restored)
        self.assertIn("classifier_accuracy", restored)

    def test_scoped_teacher_distillation_and_old_row_weight(self) -> None:
        """A temporary specialist supplies KD while the previous task determines old-class CE."""

        model = self.make_wrapper(clf_loss_coef=1., noise_loss_coef=0.)
        previous = self.make_network()
        object.__setattr__(previous, "_diffusion_task_class_ids", tuple([1]))
        model.set_teacher_network(previous)
        specialist = tf.keras.Sequential([
            tf.keras.Input(shape=(4, 4, 1)), tf.keras.layers.GlobalAveragePooling2D(), 
            tf.keras.layers.Dense(2, activation="softmax", kernel_initializer="zeros", 
                                  bias_initializer=tf.keras.initializers.Constant([2., -2.]))
        ])
        before = specialist.get_weights()
        times = tf.zeros_like(self.labels)
        scores = model.network.predict_class((self.images, times, times), max_encoder_num=None, full_return=True, training=False)[0]
        ce = tf.keras.losses.sparse_categorical_crossentropy(self.labels, scores)
        observed = []
        callback = tf.keras.callbacks.LambdaCallback(on_test_begin=lambda logs: observed.append(
            (model.classifier_teacher_network is specialist, model.teacher_dynamic_classes)
        ))
        result = model.evaluate(
            self.images, self.labels, classifier_teacher_network=specialist, teacher_dynamic_classes=True, 
            clf_old_class_loss_weight=0., clf_distil_loss_coef=0.25, previous_teacher_clf_loss_weight=0., 
            current_teacher_clf_loss_weight=1., dual_teacher_scope="all", 
            callbacks=[callback], batch_size=4, return_dict=True, verbose=0
        )
        self.assertEqual(observed, [(True, True)])
        self.assertGreater(result["clf_distil_loss"], 0.)
        np.testing.assert_allclose(result["classifier_loss"], tf.reduce_mean(tf.boolean_mask(ce, self.labels != 1)), rtol=2e-5)
        np.testing.assert_allclose(result["loss"], result["classifier_loss"] + 0.25 * result["clf_distil_loss"], rtol=2e-5)
        self.assertIsNone(model.classifier_teacher_network)
        self.assertIs(model.teacher_network, previous)
        self.assertFalse(model.teacher_dynamic_classes)
        self.assertTrue(specialist.trainable)
        for expected, actual in zip(before, specialist.get_weights()):
            np.testing.assert_array_equal(actual, expected)
        restored = model.evaluate(self.images, self.labels, batch_size=4, return_dict=True, verbose=0)
        self.assertNotIn("clf_distil_loss", restored)
        np.testing.assert_allclose(restored["classifier_loss"], tf.reduce_mean(ce), rtol=2e-5)

    def test_scoped_barlow_is_weighted_once_on_joint_and_discriminator(self) -> None:
        """RGB evaluation can measure Barlow without installing a persistent training objective."""

        images = tf.reshape(tf.linspace(0., 255., 4 * 4 * 4 * 3), (4, 4, 4, 3))
        for version in ("v1", "v2"):
            with self.subTest(version=version):
                model = barlow_fixtures.JointBarlowTests.make_wrapper(self, version=version, noise_weight=0., classifier_weight=0.)
                options = {"test_part": "discriminator"} if version == "v2" else {}
                result = model.evaluate(x=images, y=self.labels, barlow_loss_coef=0.5, batch_size=4, 
                                        return_dict=True, verbose=0, **options)
                self.assertGreater(result["barlow_loss"], 0.)
                np.testing.assert_allclose(result["loss"], 0.5 * result["barlow_loss"], rtol=2e-5)
                self.assertEqual(model.barlow_loss_coef, 0.)
                restored = model.evaluate(x=images, y=self.labels, batch_size=4, return_dict=True, verbose=0, **options)
                self.assertNotIn("barlow_loss", restored)
                if version == "v2":  # Its discriminator can disable every classifier diagnostic in one call.
                    disabled = model.evaluate(x=images, y=self.labels, clf_loss_coef=0., clf_acc_coef=0., 
                                              batch_size=4, return_dict=True, verbose=0, **options)
                    self.assertEqual(disabled, {"loss": 0.})
