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
