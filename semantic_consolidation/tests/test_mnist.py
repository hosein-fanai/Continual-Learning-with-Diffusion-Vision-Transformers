"""Native MNIST semantic augmentation, geometry, routing and bounded phase checks."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.config import Config
from diffusion.models.wrapper.diffusion_model import DiffusionModel
from semantic_consolidation import augmentation as aug
from semantic_consolidation import tmcl_evaluation
from semantic_consolidation.experiment import HybridTMCL, _model_options, _native_images, run_experiment, validate_experiment_config
from semantic_consolidation.experiment_config import TMCLExperimentConfig
from semantic_consolidation.tests.test_tmcl_adapter import make_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings


class _ScalingWrapper:
    """Use actual wrapper pixel conversions without constructing a native network."""

    preprocess_type = "standardize"
    dtype_policy = tf.keras.mixed_precision.Policy("float32")
    preprocess = DiffusionModel.preprocess
    postprocess = DiffusionModel.postprocess


def _pixels(count: int = 8) -> np.ndarray:
    """Create asymmetric native MNIST-shaped raw images without dataset downloads."""

    return np.random.default_rng(102).integers(0, 256, (count, 28, 28), dtype=np.uint8)


def _settings() -> dict[str, object]:
    """Use one update per phase with small heads and an explicit zero warmup."""

    return {
        "pretrain_epochs": 1, "acquisition_epochs": 1, "consolidation_epochs": 1, 
        "batch_size": 4, "warmup_epochs": 0, "augmentation_views": 2, 
        "projector_hidden": 4, "projector_dim": 4, "predictor_hidden": 4
    }


def _config() -> Config:
    """Select native MNIST through the typed factory and an explicit two-task schedule."""

    config = Config()
    config.dataset.name = "mnist"
    config.dataset.preprocess = None
    config.dataset.validation_ratio = .25
    config.training.task = "continual"
    config.training.seed = 43
    config.model.name = "dit_classifier"
    config.model.diffusion_classifier.use_ema = False
    config.model.diffusion_classifier.test_network_name = "raw"
    config.continually_learn.use_generative_model_classifier = True
    config.continually_learn.task_groups = [[0, 1], [2, 3]]
    config.continually_learn.class_num = 4
    config.continually_learn.experiment_phase = "development"
    config.semantic_consolidation = TMCLExperimentConfig(
        enabled=True, settings=_settings(), labelled_fraction=1., 
        readout={"method": "knn", "neighbors": 2, "feature_batch_size": 4}
    )
    return config


class MNISTSemanticTests(unittest.TestCase):
    """Preserve digit geometry and use the real native phase engine on tiny cohorts."""

    def tearDown(self) -> None:
        """Release independent fixture models without touching a live notebook kernel."""

        tf.keras.backend.clear_session()

    def test_digit_views_are_only_bounded_translations_in_both_pixel_coordinates(self) -> None:
        """Every result is one of the exact 25 integer translations, never reflected or recolored."""

        raw = _pixels(8)[..., None]
        padded = np.pad(raw, ((0, 0), (2, 2), (2, 2), (0, 0)))
        wrapper = _ScalingWrapper()
        for scaling in ("standardize", "min-max"):
            with self.subTest(scaling=scaling):
                wrapper.preprocess_type = scaling
                images = wrapper.preprocess(raw)
                with patch.object(aug, "_flip", side_effect=AssertionError("Digits were flipped.")), \
                patch.object(aug, "_consolidation_view", side_effect=AssertionError("RGB policy reached.")):
                    acquisition = aug.acquisition_augmentation(images, wrapper=wrapper, seed=17)
                    views = aug.consolidation_views(images, wrapper=wrapper, image_size=None, seed=19)
                for view in (acquisition, *views):
                    actual = wrapper.postprocess(view).numpy()
                    self.assertEqual(actual.shape, (8, 28, 28, 1))
                    for index, image in enumerate(actual):
                        self.assertTrue(any(np.allclose(image, padded[index, top:top + 28, left:left + 28], atol=2e-5)
                                            for top in range(5) for left in range(5)))
                self.assertFalse(np.array_equal(views[0], views[1]))

    def test_traced_digit_streams_reproduce_and_preserve_earlier_views(self) -> None:
        """The native graph augmentation stays stateless when extra views are requested."""

        wrapper = _ScalingWrapper()
        images = wrapper.preprocess(_pixels(4)[..., None])

        @tf.function
        def views(values: tf.Tensor) -> tuple[tf.Tensor, ...]:
            """Trace the same pure augmentation boundary used by native TMCL phases."""

            return aug.consolidation_views(values, wrapper=wrapper, image_size=None, seed=41)

        first = views(images)
        repeated = views(images)
        shorter = aug.consolidation_views(images, wrapper=wrapper, num_views=2, image_size=None, seed=41)
        for expected, actual in zip(first, repeated):
            np.testing.assert_array_equal(actual, expected)
        for expected, actual in zip(first, shorter):
            np.testing.assert_array_equal(actual, expected)

    def test_optional_rotation_is_bounded_orientation_preserving_and_stateless(self) -> None:
        """The additional digit transform is a centered rotation within ten degrees with black fill."""

        wrapper = _ScalingWrapper()
        pixels = wrapper.preprocess(_pixels(8)[..., None], preprocess_type="min-max")
        transform = tf.raw_ops.ImageProjectiveTransformV3
        with patch.object(tf.raw_ops, "ImageProjectiveTransformV3", wraps=transform) as operation:
            result = aug._mnist_view(pixels, policy="translate_rotate", seed=aug._seed_pair(23))
        arguments = operation.call_args.kwargs
        matrices = arguments["transforms"].numpy()
        angle = np.arctan2(matrices[:, 3], matrices[:, 0])
        self.assertLessEqual(np.max(np.abs(angle)), np.pi / 18 + 1e-7)
        np.testing.assert_allclose(matrices[:, 0] * matrices[:, 4] - matrices[:, 1] * matrices[:, 3], 1., atol=1e-6)
        self.assertEqual(arguments["fill_mode"], "CONSTANT")
        self.assertEqual(arguments["fill_value"], 0.)
        self.assertEqual(arguments["interpolation"], "BILINEAR")
        self.assertEqual(result.shape, (8, 28, 28, 1))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(tf.reduce_min(result)), 0.)
        self.assertLessEqual(float(tf.reduce_max(result)), 1.)
        np.testing.assert_array_equal(result, aug._mnist_view(pixels, policy="translate_rotate", seed=aug._seed_pair(23)))
        self.assertFalse(np.array_equal(result, aug._mnist_view(pixels, policy="translate", seed=aug._seed_pair(23))))

    def test_digit_policy_option_does_not_change_rgb_streams(self) -> None:
        """Selecting the optional MNIST rotation leaves every RGB tensor unchanged."""

        wrapper = _ScalingWrapper()
        images = tf.random.stateless_uniform((2, 8, 8, 3), (3, 4), minval=-1., maxval=1.)
        expected = aug.consolidation_views(images, wrapper=wrapper, image_size=None, seed=31)
        actual = aug.consolidation_views(
            images, wrapper=wrapper, image_size=None, mnist_augmentation="translate_rotate", seed=31
        )
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(aug.acquisition_augmentation(images, seed=31), aug.acquisition_augmentation(
            images, mnist_augmentation="translate_rotate", seed=31
        ))
        with self.assertRaisesRegex(ValueError, "mnist_augmentation"):
            TMCLSettings(mnist_augmentation="flip")

    def test_grayscale_geometry_and_pixel_padding_contracts_fail_explicitly(self) -> None:
        """Grayscale adaptation cannot silently resize digits or guess their model-coordinate padding."""

        wrapper = _ScalingWrapper()
        with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
            aug.acquisition_augmentation(tf.zeros((4, 8, 8, 1)), wrapper=wrapper, seed=3)
        with self.assertRaisesRegex(ValueError, "wrapper"):
            aug.acquisition_augmentation(tf.zeros((4, 28, 28, 1)), seed=3)
        with self.assertRaisesRegex(ValueError, "image_size"):
            aug.consolidation_views(tf.zeros((4, 28, 28, 1)), wrapper=wrapper, image_size=32, seed=3)

    def test_mnist_config_uses_native_geometry_and_ten_class_schedule(self) -> None:
        """Both wrapper versions accept native digits and reject RGB or padded substitutes."""

        for version in ("diffusion_classifier", "diffusion_classifier_v2"):
            with self.subTest(version=version):
                config = _config()
                config.model.wrapper_name = version
                config.model.wrapper_kwargs = {"use_ema": False, "test_network_name": "raw"}
                config.continually_learn.class_num = 10
                config.continually_learn.task_groups = [[2 * index, 2 * index + 1] for index in range(5)]
                raw, _ = _model_options(config)
                self.assertEqual((raw["image_size"], raw["channels"]), (28, 1))
                validate_experiment_config(config)
                config.model.kwargs = {"image_size": 32, "channels": 3, "use_cfg": True}
                with self.assertRaisesRegex(ValueError, "native dataset geometry"):
                    validate_experiment_config(config)

    def test_standalone_routes_mnist_loader_and_native_factory_geometry(self) -> None:
        """Raw NHW loader rows reach the MNIST factory without CIFAR loading or training."""

        config = _config()
        config.semantic_consolidation.method = "standalone"
        images = _pixels()
        labels = np.repeat(np.arange(4), 2)
        arrays = (images, labels, images, labels, images, labels)
        with patch("common.runtime.configure_runtime"), \
        patch("common.dataloader.load_mnist", return_value=arrays) as mnist, \
        patch("common.dataloader.load_cifar10", side_effect=AssertionError("CIFAR loader reached.")), \
        patch("common.model_builder.get_model", side_effect=RuntimeError("Factory boundary.")) as factory:
            with self.assertRaisesRegex(RuntimeError, "Factory boundary"):
                run_experiment(config)
        mnist.assert_called_once()
        native = factory.call_args.args[0]
        self.assertEqual((native.model.kwargs["image_size"], native.model.kwargs["channels"]), (28, 1))
        self.assertIsNone(native.model.kwargs["num_classes"])

    def test_native_geometry_rejects_wrong_shapes_before_training(self) -> None:
        """The channel exception cannot admit RGB or resized data into a one-channel native network."""

        wrapper = make_wrapper({"image_size": 28, "patch_size": 7})
        trainer = TMCLTrainer(wrapper, [[0, 1]], TMCLSettings(**_settings()))
        images = np.zeros((4, 28, 28, 3), dtype="float32")
        with patch.object(trainer, "_fit", side_effect=AssertionError("Bad geometry reached training.")):
            with self.assertRaisesRegex(ValueError, "NHWC"):
                trainer.run_session(images, images, np.array([0, 0, 1, 1]))
        self.assertFalse(trainer._in_progress)
        self.assertEqual(_native_images(_pixels(4), wrapper.network).shape, (4, 28, 28, 1))
        with self.assertRaisesRegex(ValueError, "native network geometry"):
            _native_images(np.zeros((4, 32, 32, 1)), wrapper.network)

    def test_native_mnist_linear_readout_uses_only_clean_cached_features(self) -> None:
        """An actual frozen linear probe never extracts or trains on reflected digit features."""

        wrapper = make_wrapper({"image_size": 28, "patch_size": 7})
        trainer = TMCLTrainer(wrapper, [[0, 1]], TMCLSettings(**_settings()))
        images = np.asarray(wrapper.preprocess(_pixels(8)[..., None]), dtype="float32")
        labels = np.repeat(np.arange(2), 4)
        with patch.object(tmcl_evaluation, "extract_frozen_features", wraps=tmcl_evaluation.extract_frozen_features) as extract, \
        redirect_stdout(io.StringIO()):
            result = tmcl_evaluation.linear_evaluate(
                trainer.adapter, images, labels, images, labels, [0, 1], epochs=1, 
                batch_size=4, last_layers=1, feature_batch_size=4, verbose=0, seed=17
            )
        self.assertEqual(extract.call_count, 2)
        self.assertTrue(all(not call.kwargs.get("flip", False) for call in extract.call_args_list))
        self.assertEqual(result["augmentation"], "none_mnist")
        self.assertEqual(result["optimizer_updates"], 2)
        self.assertEqual(result["metrics"]["count"], 8)

    def test_two_native_hybrid_tasks_accept_nhw_replay_and_full_joint_labels(self) -> None:
        """Real digit phases update native weights, with replay only in later consolidation."""

        wrapper = make_wrapper({
            "image_size": 28, "patch_size": 7, "num_classes": 4, "depth": 1, 
            "feature_aggregation_ids_dict": {1: [1]}
        })
        options = TMCLExperimentConfig(enabled=True, labelled_fraction=1., settings={
            **_settings(), "consolidation_use_generated_replay": True, "consolidation_joint_loss_weight": .1, 
            "consolidation_train_denoiser_head": True, "mnist_augmentation": "translate_rotate"
        })
        helper = HybridTMCL(wrapper, [[0, 1], [2, 3]], options, seed=53)
        images = _pixels()
        labels = np.repeat(np.arange(4), 2)
        before = [variable.numpy().copy() for variable in helper.trainer.adapter.backbone_variables]
        with redirect_stdout(io.StringIO()):
            first = helper.run_session(0, images[:4], labels[:4], joint_images=images[:4], joint_labels=labels[:4])
            second = helper.run_session(
                1, images[4:], labels[4:], generated_images=images[:4], generated_labels=labels[:4], 
                generation={"timing": "after_joint_training", "source_task_index": 1, "target_task_index": 1, 
                            "source_network_sha256": "fixture"}, 
                joint_images=images[4:], joint_labels=labels[4:]
            )
        self.assertFalse(first["image_replay"])
        self.assertTrue(second["image_replay"])
        self.assertEqual(second["generated_examples"], 4)
        self.assertEqual(second["consolidation_examples"], 8)
        self.assertEqual(second["joint_examples"], 4)
        self.assertEqual(second["pretrain"]["updates"], 0)
        self.assertEqual(second["acquisition"]["updates"], 1)
        self.assertEqual(second["consolidation"]["updates"], 1)
        self.assertTrue(any(not np.array_equal(value, variable.numpy())
                            for value, variable in zip(before, helper.trainer.adapter.backbone_variables)))
        self.assertEqual(helper.trainer.adapter.bank.classes, [0, 1, 2, 3])


# Direct execution runs the same bounded checks as unittest discovery.
if __name__ == "__main__":
    unittest.main()
