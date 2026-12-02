"""Exercise six configured diffusion model and wrapper combinations on one synthetic RGB batch."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from common.config import Config, load_config, save_config
from common.dataloader import _resolve_dataset_options
from common.model_builder import get_model
from common.runtime import configure_runtime
from diffusion import (
    DiTClassifier, DiffusionClassifier, DiffusionClassifierV2, DiffusionModel, 
    DiffusionTransformer, UNet, UNetClassifier
)


class ConfigExperimentModelTests(unittest.TestCase):
    """Check declared architecture/wrapper choices and their actual optimization paths."""

    def tearDown(self) -> None:
        """Release independent model graphs and restore the default numeric policy."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")

    def _config(self, recipe: str) -> Config:
        """Construct a bounded typed model and wrapper for a CIFAR-shaped training batch."""

        family, _, version = recipe.partition("_clf_")
        # Select a small typed network so implicit DiT and explicit U-Net routes both run.
        if family == "dit":
            network_name = "dit_classifier" if version else "diffusion_transformer"
            network = {"patch_size": 8, "dim": 32, "depth": 2, "mha_num_heads": 2, "vit_block_mlp_ratio": 1.}
            # Only the classifier family accepts a dedicated transformer classifier stack.
            if version:
                network.update(clf_depth=1, clf_mha_num_heads=2, clf_vit_block_mlp_ratio=1., force_global_avg_pooling=True)
        else:  # Both convolutional models need a matched encoder and bottleneck.
            network_name = "unet_classifier" if version else "unet"
            network = {"widths": [16, 32], "block_depth": 1, "bottleneck_width": 32, "bottleneck_depth": 1, 
                       "time_embedding_dim": 16, "label_embedding_dim": 8, "image_embedding_dim": 8}
            # Bound classifier-only convolutional stages too.
            if version:
                network.update(clf_depth=1, clf_block_depth=1)
        network.update(timesteps=8, use_cfg=True)
        wrapper_name = {"": "diffusion_model", "v1": "diffusion_classifier", "v2": "diffusion_classifier_v2"}[version]
        wrapper = {"test_steps": 2}
        # Ensure V1 really trains classifier variables on this single synthetic batch.
        if version == "v1":
            wrapper.update(clf_loss_coef=.1, clf_train_class_input_type="null_class_only", mask_by_nulls=False)
        config = Config(
            dataset={"name": "cifar10", "trainset_len": 1}, 
            model={"name": network_name, "wrapper_name": wrapper_name, "show_network_summary": False, 
                   network_name: network, wrapper_name: wrapper}, 
            optimizer={"schedule": "constant"}, 
            training={"task": "joint" if version else "generation", "deterministic_ops": True, "seed": 42}
        )
        configure_runtime(
            dtype_policy=config.training.dtype_policy, 
            deterministic_ops=config.training.deterministic_ops, seed=config.training.seed
        )
        return config

    def _assert_changed(self, variables: list, before: list[np.ndarray]) -> None:
        """Require finite parameters and a nonzero update in the selected variable group."""

        after = [variable.numpy() for variable in variables]
        self.assertEqual(len(after), len(before))
        self.assertTrue(all(np.isfinite(value).all() for value in after))
        self.assertTrue(any(not np.array_equal(old, new) for old, new in zip(before, after)))

    def _exercise(self, recipe: str, raw_type: type[tf.keras.Model], 
                  wrapper_type: type[tf.keras.Model]) -> None:
        """Fit one batch with the selected architecture, using both public V2 phases."""

        config = self._config(recipe)
        contract = _resolve_dataset_options(config, {})
        self.assertIsNone(contract["preprocess"])
        self.assertFalse(contract["onehot_labels"])
        model = get_model(config)
        self.assertIs(type(model), wrapper_type)
        self.assertIs(type(model.network), raw_type)
        self.assertEqual((model.network.image_size, model.network.channels, model.network.num_classes), (32, 3, 10))
        model.run_eagerly = True
        model.jit_compile = False
        images = tf.reshape(tf.linspace(0., 255., 2 * 32 * 32 * 3), (2, 32, 32, 3))
        labels = tf.constant([0, 1], dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        dataset = dataset.with_options(options)

        # V2 owns two optimizers and two public fitting phases.
        if isinstance(model, DiffusionClassifierV2):
            generator_variables = list(model.gen_trainable_variables)
            classifier_variables = list(model.clf_trainable_variables)
            generator_before = [variable.numpy().copy() for variable in generator_variables]
            classifier_before = [variable.numpy().copy() for variable in classifier_variables]
            generator_iterations = int(model.gen_optimizer.iterations.numpy())
            classifier_iterations = int(model.clf_optimizer.iterations.numpy())
            history = model.fit(
                gen_kwargs={"x": dataset, "epochs": 1, "verbose": 0}, 
                clf_kwargs={"x": dataset, "epochs": 1, "verbose": 0}
            )
            self.assertEqual(int(model.gen_optimizer.iterations.numpy()), generator_iterations + 1)
            self.assertEqual(int(model.clf_optimizer.iterations.numpy()), classifier_iterations + 1)
            self._assert_changed(generator_variables, generator_before)
            self._assert_changed(classifier_variables, classifier_before)
        # Generators and V1 classifiers have one optimizer and one public fit phase.
        else:
            variables = list(model.network.trainable_variables)
            before = [variable.numpy().copy() for variable in variables]
            head_variables = list(model.network.classifier.trainable_variables) \
                if isinstance(model, DiffusionClassifier) else []
            head_before = [variable.numpy().copy() for variable in head_variables]
            iterations = int(model.optimizer.iterations.numpy())
            history = model.fit(x=dataset, epochs=1, verbose=0).history
            self.assertEqual(int(model.optimizer.iterations.numpy()), iterations + 1)
            self._assert_changed(variables, before)
            # V1 must train its classification objective as well as the denoiser.
            if head_variables:
                self._assert_changed(head_variables, head_before)
        self.assertTrue(history)
        self.assertTrue(all(np.isfinite(np.asarray(values)).all() for values in history.values()))

    def test_dit_trains_one_diffusion_batch(self) -> None:
        """The generator recipe constructs the native transformer and denoising wrapper."""

        self._exercise("dit", DiffusionTransformer, DiffusionModel)

    def test_dit_clf_v1_trains_one_joint_batch(self) -> None:
        """The V1 recipe constructs a transformer with the joint classifier wrapper."""

        self._exercise("dit_clf_v1", DiTClassifier, DiffusionClassifier)

    def test_dit_clf_v2_trains_both_phases(self) -> None:
        """The V2 recipe updates both transformer optimizer groups through public fit."""

        self._exercise("dit_clf_v2", DiTClassifier, DiffusionClassifierV2)

    def test_unet_trains_one_diffusion_batch(self) -> None:
        """The generator recipe constructs the native convolutional denoising family."""

        self._exercise("unet", UNet, DiffusionModel)

    def test_unet_clf_v1_trains_one_joint_batch(self) -> None:
        """The V1 recipe attaches the joint wrapper to the native U-Net classifier."""

        self._exercise("unet_clf_v1", UNetClassifier, DiffusionClassifier)

    def test_unet_clf_v2_trains_both_phases(self) -> None:
        """The V2 recipe updates both convolutional optimizer groups through public fit."""

        self._exercise("unet_clf_v2", UNetClassifier, DiffusionClassifierV2)

    def test_omitted_family_honors_explicit_v2_typed_wrapper(self) -> None:
        """Selecting V2 must remain effective when the legacy raw DiT name is implicit."""

        config = self._config("dit_clf_v2")
        config.model.name = None
        config.model.diffusion_classifier_v2.clf_loss_coef = 0.37
        config.model.diffusion_classifier_v2.force_test_image_loss = False
        model = get_model(config)
        self.assertIs(type(model), DiffusionClassifierV2)
        self.assertEqual(model.network.dim, 32)
        self.assertAlmostEqual(model.clf_loss_coef, 0.37)
        self.assertFalse(model.force_test_image_loss)

    def test_omitted_family_honors_generic_model_and_wrapper_options(self) -> None:
        """Explicit generic constructor mappings override typed values for implicit DiT."""

        config = self._config("dit_clf_v2")
        config.model.name = None
        config.model.kwargs = {
            "dim": 16, "depth": 1, "patch_size": 4, "mha_num_heads": 2, 
            "vit_block_mlp_ratio": 1., "clf_mha_num_heads": 2, 
            "clf_vit_block_mlp_ratio": 1., "timesteps": 8
        }
        config.model.wrapper_kwargs = {
            "use_ema": False, "test_steps": 2, "preprocess_type": "min-max", "clf_loss_coef": 0.25, 
            "force_test_image_loss": False
        }
        before = deepcopy((config.model.kwargs, config.model.wrapper_kwargs))
        model = get_model(config)
        self.assertIs(type(model), DiffusionClassifierV2)
        self.assertEqual((model.network.dim, model.network.depth, model.network.timesteps), (16, 1, 8))
        self.assertFalse(model.use_ema)
        self.assertEqual(model.preprocess_type, "min-max")
        self.assertAlmostEqual(model.clf_loss_coef, 0.25)
        self.assertFalse(model.force_test_image_loss)
        self.assertEqual((config.model.kwargs, config.model.wrapper_kwargs), before)

    def test_reconstruction_metric_controls_round_trip_in_all_typed_wrapper_sections(self) -> None:
        """Retain the complete opt-in metric recipe in both YAML formats for every wrapper."""

        options = {
            "fid_loss_coef": 0.01, "kid_loss_coef": 0.02, "force_test_image_loss": False, 
            "force_test_fid": True, "force_test_kid": True, "use_test_precision": True, "use_test_recall": True, 
            "use_test_conditional_label_consistency": True, "use_test_tstr": True, 
            "image_metric_feature_extractor_path": "feature_model.keras", 
            "image_metric_classifier_path": "real_classifier.keras", "tstr_classifier_path": "synthetic_classifier.keras"
        }
        wrappers = ("diffusion_model", "diffusion_classifier", "diffusion_classifier_v2")
        config = Config(model={wrapper: options for wrapper in wrappers})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for shorten in (False, True):
                save_config(config, path, shorten=shorten)
                restored = load_config(path)
                for wrapper in wrappers:
                    with self.subTest(wrapper=wrapper, shorten=shorten):
                        kwargs = getattr(restored.model, wrapper).kwargs()
                        self.assertEqual({key: kwargs[key] for key in options}, options)

    def test_omitted_family_keeps_legacy_defaults_without_overrides(self) -> None:
        """The legacy classifier flag still selects the corresponding typed DiT family."""

        for recipe, classifier, raw_type, wrapper_type in (
            ("dit", False, DiffusionTransformer, DiffusionModel), 
            ("dit_clf_v1", True, DiTClassifier, DiffusionClassifier)
        ):
            with self.subTest(recipe=recipe):
                config = self._config(recipe)
                config.model.name = None
                config.model.wrapper_name = None
                config.model.with_classifier = classifier
                model = get_model(config)
                self.assertIs(type(model), wrapper_type)
                self.assertIs(type(model.network), raw_type)
                self.assertEqual(model.network.dim, 32)

    def test_diffusion_rejects_categorical_loader_labels(self) -> None:
        """Reject one-hot diffusion targets before data loading in both public modes."""

        for family in (
            "diffusion_transformer", "dit_classifier", "dit_decoder", 
            "dit_encoder_decoder", "dit_encoder_decoder_classifier", "unet", "unet_classifier"
        ):
            with self.subTest(family=family):
                config = Config(dataset={"onehot_labels": True}, model={"name": family})
                with self.assertRaisesRegex(ValueError, "sparse integer labels"):
                    _resolve_dataset_options(config, {})
                with self.assertRaisesRegex(ValueError, "sparse integer labels"):
                    _resolve_dataset_options(None, {"model_name": family, "onehot_labels": True})

    def test_hybrid_keeps_explicit_fixed_vocabulary_without_changing_ordinary_continual(self) -> None:
        """An explicitly sized hybrid can restore its fixed head while ordinary continual DiT grows."""

        for enabled in (False, True):
            with self.subTest(hybrid=enabled):
                config = self._config("dit_clf_v1")
                config.training.task = "continual"
                config.model.dit_classifier.depth = 3
                config.model.kwargs = {**config.model.dit_classifier.kwargs(), "image_size": 32, "channels": 3, "num_classes": 4}
                config.model.diffusion_classifier.use_ema = False
                config.model.diffusion_classifier.test_network_name = "raw"
                config.continually_learn.class_num = 4
                config.continually_learn.class_order = [7, 3, 2, 8]
                config.continually_learn.task_groups = [[7, 3], [2, 8]]
                config.continually_learn.task_size = 2
                config.semantic_consolidation.enabled = enabled
                config.semantic_consolidation.method = "hybrid"
                model = get_model(config)["generative_model"]
                self.assertIs(type(model.network), DiTClassifier)
                self.assertEqual(model.network.dynamic_num_classes, not enabled)
                self.assertEqual(model.network.num_classes, 4 if enabled else 0)


# Direct execution runs only this bounded synthetic model matrix.
if __name__ == "__main__":
    unittest.main()
