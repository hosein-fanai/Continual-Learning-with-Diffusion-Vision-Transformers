"""Protect the selectable pure/hybrid method and sparse override configuration."""

from __future__ import annotations

from dataclasses import asdict
import unittest

from common.config import Config
from semantic_consolidation.experiment import _model_options, _options, validate_experiment_config
from semantic_consolidation.experiment_config import TMCLExperimentConfig


class ExperimentConfigTests(unittest.TestCase):
    """Configuration round trips preserve method choice and explicit seed ownership."""

    def test_default_method_is_hybrid_without_implicitly_enabling_it(self) -> None:
        """Adding the section must leave ordinary experiment defaults unchanged."""

        options = TMCLExperimentConfig()
        self.assertFalse(options.enabled)
        self.assertEqual(options.method, "hybrid")
        self.assertEqual(options.resolved_settings(42).seed, 42)
        self.assertEqual(asdict(options), asdict(TMCLExperimentConfig(**asdict(options))))

    def test_explicit_phase_seed_survives_a_different_experiment_seed(self) -> None:
        """Model seed changes do not silently rewrite an explicitly independent phase seed."""

        options = TMCLExperimentConfig(enabled=True, method="standalone", settings={"seed": 71})
        self.assertEqual(options.resolved_settings(42).seed, 71)
        self.assertEqual(options.settings, {"seed": 71})

    def test_hybrid_v2_combined_fit_owns_pretraining_budget(self) -> None:
        """A YAML-shaped v2 recipe can disable VI even with a legacy pretraining budget."""

        config = Config(semantic_consolidation={
            "enabled": True, "method": "hybrid_v2", 
            "settings": {"pretrain_epochs": 25, "pretrain_vi_weight": .3, "vi_weight": 0., "consolidation_joint_loss_weight": .2}
        })
        options = _options(config.semantic_consolidation)
        settings = options.resolved_settings(seed=17)
        self.assertEqual(options.method, "hybrid_v2")
        self.assertEqual(options.settings["pretrain_epochs"], 25)
        self.assertEqual(options.pretrain_vi_weight, .3)
        self.assertEqual(settings.pretrain_epochs, 0)
        self.assertEqual(settings.vi_weight, 0.)
        self.assertEqual(settings.consolidation_joint_loss_weight, .2)
        self.assertEqual(settings.seed, 17)
        self.assertEqual(TMCLExperimentConfig(method="hybrid_v2", settings={"vi_weight": .8}).pretrain_vi_weight, .8)
        with self.assertRaisesRegex(TypeError, "pretrain_vi_weight"):
            TMCLExperimentConfig(method="hybrid", settings={"pretrain_vi_weight": .3})

    def test_replay_joint_and_independent_block_controls_round_trip(self) -> None:
        """Serializable options retain the generator artifact, timing, objective and block selections."""

        options = TMCLExperimentConfig(
            enabled=True, pretrained_generator_config="artifacts/generator.yaml", 
            replay_generation_timing="after_consolidation", settings={
                "consolidation_use_generated_replay": True, "consolidation_joint_loss_weight": .25, 
                "backbone_scope": "all", "modulation_blocks": {"encoder": [2]}, 
                "trainable_blocks": {"classifier": [1]}
            }
        )
        recovered = TMCLExperimentConfig(**asdict(options))
        self.assertEqual(asdict(recovered), asdict(options))
        settings = recovered.resolved_settings(19)
        self.assertTrue(settings.consolidation_use_generated_replay)
        self.assertEqual(settings.consolidation_joint_loss_weight, .25)
        self.assertEqual(settings.modulation_blocks, {"encoder": [2]})
        self.assertEqual(settings.trainable_blocks, {"classifier": [1]})
        self.assertEqual(settings.seed, 19)

    def test_generator_path_and_replay_boundary_names_are_explicit(self) -> None:
        """Unknown timing labels and nonpath generator objects fail during configuration loading."""

        self.assertIsNone(TMCLExperimentConfig().pretrained_generator_config)
        self.assertEqual(TMCLExperimentConfig().replay_generation_timing, "after_joint_training")
        with self.assertRaisesRegex(TypeError, "pretrained_generator_config"):
            TMCLExperimentConfig(pretrained_generator_config=[])
        with self.assertRaisesRegex(ValueError, "replay_generation_timing"):
            TMCLExperimentConfig(replay_generation_timing="previous_snapshot")

    def test_standalone_replay_requires_pretrained_config_and_rejects_hybrid_timing(self) -> None:
        """Standalone never interprets a hybrid post-consolidation boundary as a pretrained sampler."""

        config = self.make_typed_config()
        config.dataset.validation_ratio = .25
        config.continually_learn.experiment_phase = "development"
        config.semantic_consolidation.method = "standalone"
        config.semantic_consolidation.settings = {"consolidation_use_generated_replay": True}
        with self.assertRaisesRegex(ValueError, "pretrained_generator_config"):
            validate_experiment_config(config)
        config.semantic_consolidation.pretrained_generator_config = "generator.yaml"
        validate_experiment_config(config)
        config.semantic_consolidation.replay_generation_timing = "after_consolidation"
        with self.assertRaisesRegex(ValueError, "hybrid boundaries"):
            validate_experiment_config(config)

    def test_mutable_options_are_revalidated_and_detached_at_execution(self) -> None:
        """Mutation after YAML loading cannot silently select an unsupported estimator."""

        options = TMCLExperimentConfig(enabled=True)
        copied = _options(options)
        options.settings["mi_weight"] = 2.
        self.assertEqual(copied.settings, {})
        options.readout.method = "unknown"
        with self.assertRaisesRegex(ValueError, "readout.method"):
            _options(options)
        options.readout.method = "knn"
        options.method = "unknown"
        with self.assertRaisesRegex(ValueError, "method must"):
            _options(options)

    def test_standalone_rejects_generator_dataset_before_student_or_sampling(self) -> None:
        """Matching RGB geometry and numeric coverage cannot authorize another dataset's classes."""

        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import numpy as np
        from semantic_consolidation.experiment import run_experiment


        config = self.make_typed_config()
        config.dataset.validation_ratio = .25
        config.continually_learn.experiment_phase = "development"
        config.semantic_consolidation.method = "standalone"
        config.semantic_consolidation.pretrained_generator_config = "generator.yaml"
        config.semantic_consolidation.settings = {
            "pretrain_epochs": 0, "acquisition_epochs": 0, "consolidation_epochs": 1, 
            "warmup_epochs": 0, "mi_weight": 0., "consolidation_use_generated_replay": True
        }
        config.semantic_consolidation.readout.method = "knn"
        config.semantic_consolidation.readout.neighbors = 2
        images = np.zeros((16, 32, 32, 3), dtype="float32")
        labels = np.repeat(np.arange(4, dtype="int64"), 4)
        generator = SimpleNamespace(
            dataset_name="cifar100", image_shape=(32, 32, 3), class_ids=list(range(100)), sample=Mock()
        )
        with patch("common.runtime.configure_runtime"), \
        patch("common.dataloader.load_cifar10", return_value=(images, labels, images, labels, images, labels)), \
        patch("semantic_consolidation.generative_replay.PretrainedReplayGenerator", return_value=generator) as loader, \
        patch("common.model_builder.get_model", side_effect=AssertionError("Student construction reached.")) as factory, \
        patch("semantic_consolidation.tmcl.TMCLTrainer.run_session", side_effect=AssertionError("Training reached.")) as session:
            with self.assertRaisesRegex(ValueError, "generator dataset"):
                run_experiment(config)
        loader.assert_called_once_with("generator.yaml", verbose=bool(config.training.verbose))
        factory.assert_not_called()
        generator.sample.assert_not_called()
        session.assert_not_called()

    def make_typed_config(self) -> Config:
        """Select CIFAR through the typed factory without repeating derived dimensions."""

        config = Config()
        config.dataset.name = "cifar10"
        config.dataset.preprocess = None
        config.training.task = "continual"
        config.training.seed = 43
        config.model.name = "dit_classifier"
        config.model.diffusion_classifier.use_ema = False
        config.model.diffusion_classifier.test_network_name = "raw"
        config.continually_learn.use_generative_model_classifier = True
        config.continually_learn.task_groups = [[0, 1], [2, 3]]
        config.continually_learn.class_num = 4
        config.semantic_consolidation = TMCLExperimentConfig(enabled=True)
        return config

    def test_typed_dataset_geometry_matches_the_factory_and_generic_geometry_is_explicit(self) -> None:
        """CIFAR replaces typed MNIST dimensions, while generic caller dimensions are retained."""

        config = self.make_typed_config()
        raw, _ = _model_options(config)
        self.assertEqual((raw["image_size"], raw["channels"]), (32, 3))
        validate_experiment_config(config)
        config.model.kwargs = {"image_size": 28, "channels": 1, "use_cfg": True}
        raw, _ = _model_options(config)
        self.assertEqual((raw["image_size"], raw["channels"]), (28, 1))
        with self.assertRaisesRegex(ValueError, "TMCL requires"):
            validate_experiment_config(config)

    def test_selected_semantic_branch_is_independent_of_task_end_readout(self) -> None:
        """Tracking an ordinary EMA permits either branch for semantic learning."""

        config = self.make_typed_config()
        wrapper = config.model.diffusion_classifier
        wrapper.use_ema = True
        validate_experiment_config(config)
        config.semantic_consolidation.settings = {"network_name": "ema"}
        validate_experiment_config(config)
        wrapper.test_network_name = "ema"
        validate_experiment_config(config)
        wrapper.use_ema = False
        with self.assertRaisesRegex(ValueError, "use_ema"):
            validate_experiment_config(config)

    def test_hybrid_v2_inherits_the_evaluated_branch_and_seals_it_for_recovery(self) -> None:
        """A missing semantic branch follows the actual readout, including the raw fallback."""

        import tensorflow as tf
        from semantic_consolidation.experiment import HybridTMCL
        from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper


        self.addCleanup(tf.keras.backend.clear_session)
        config = self.make_typed_config()
        options = config.semantic_consolidation
        options.method = "hybrid_v2"
        config.model.diffusion_classifier.test_network_name = "ema"
        validate_experiment_config(config)
        self.assertEqual(options.resolved_settings(41, test_network_name="ema", use_ema=False).network_name, "raw")
        wrapper = make_rgb_wrapper(use_ema=True, test_network_name="ema")
        source = HybridTMCL(wrapper, [[0, 1]], options, seed=41)
        self.assertIs(source.network, wrapper.ema_network)
        saved = source.checkpoint_state()
        wrapper.test_network_name = "raw"
        target = HybridTMCL(wrapper, [[0, 1]], options, seed=41)
        self.assertIs(target.network, wrapper.network)
        with self.assertRaisesRegex(ValueError, "identity"):
            target.prepare_restore(saved)
        options.settings["network_name"] = "ema"
        override = HybridTMCL(wrapper, [[0, 1]], options, seed=41)
        self.assertIs(override.network, wrapper.ema_network)

    def test_labelled_fraction_cannot_be_reinterpreted_as_the_two_row_minimum(self) -> None:
        """A malformed label budget must fail rather than silently acquire two examples."""

        for value in (0, -0.1, 1.1, float("nan"), float("inf"), True, "0.01"):
            with self.subTest(fraction=value), self.assertRaisesRegex(ValueError, "labelled_fraction"):
                TMCLExperimentConfig(labelled_fraction=value)
        options = TMCLExperimentConfig(labelled_fraction=1)
        self.assertEqual(options.labelled_fraction, 1)

    def test_wrapper_raw_pixels_fail_before_an_ordinary_hybrid_fit(self) -> None:
        """TMCL augmentations require an invertible supported wrapper pixel transform."""

        config = self.make_typed_config()
        config.model.diffusion_classifier.preprocess_type = None
        with self.assertRaisesRegex(ValueError, "preprocess_type"):
            validate_experiment_config(config)
        config.model.diffusion_classifier.preprocess_type = "min-max"
        validate_experiment_config(config)

    def test_runtime_identity_binds_readout_seed_and_determinism_independently(self) -> None:
        """Pinned model, phase and data seeds cannot hide changed downstream probe randomness."""

        from semantic_consolidation.experiment import _runtime_identity


        config = self.make_typed_config()
        config.model.kwargs = {"seed": 11}
        config.semantic_consolidation.settings = {"seed": 12}
        config.semantic_consolidation.dataset_seed = 13
        initial = _runtime_identity(config, 2)
        config.training.seed += 1
        changed_seed = _runtime_identity(config, 2)
        self.assertNotEqual(initial["readout_seeds"], changed_seed["readout_seeds"])
        self.assertNotEqual(initial["seed"], changed_seed["seed"])
        config.training.deterministic_ops = not config.training.deterministic_ops
        changed_determinism = _runtime_identity(config, 2)
        self.assertNotEqual(changed_seed["deterministic_ops"], changed_determinism["deterministic_ops"])
