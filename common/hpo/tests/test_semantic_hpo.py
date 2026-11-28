"""TMCL HPO protocol, sampled evidence and immutable training/validation cohorts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import optuna

from common.config import Config, save_config
from common.hpo.semantic_hpo import (
    FIELD_CATALOG, PHASE_BUDGET_FIELDS, PROFILE, PROTOCOL, READOUT_DEFAULTS, SEARCH_SPACE, VERSION, 
    _trial_digest, build_semantic_config, normalize_semantic_profile, reseed_semantic_config, 
    validate_semantic_config, validate_semantic_search
)
from semantic_consolidation.tmcl_config import TMCLSettings


class _Trial:
    """Record native suggestions and select the first permitted value."""

    def __init__(self, number: int = 0) -> None:
        """Create independent parameter and distribution records."""

        self.number = number
        self.params = {}
        self.user_attrs = {}
        self.distributions = {}

    def suggest_categorical(self, name: str, choices: list) -> object:
        """Honor the adapter's resolved categorical domain."""

        self.distributions[name] = list(choices)
        self.params[name] = choices[0]
        return choices[0]

    def suggest_float(self, name: str, low: float, high: float, step: float | None = None, log: bool = False) -> float:
        """Record continuous bounds and return their lower endpoint."""

        self.distributions[name] = {"low": low, "high": high, "step": step, "log": log}
        self.params[name] = low
        return low

    def set_user_attr(self, name: str, value: object) -> None:
        """Preserve metadata through the Optuna-compatible interface."""

        self.user_attrs[name] = value


def _profile() -> dict:
    """Supply an independently specified small DiT envelope and two-class sessions."""

    config = Config()
    config.dataset.name = "cifar10"
    config.dataset.preprocess = None
    config.dataset.onehot_labels = False
    config.dataset.return_features = False
    config.dataset.pad = 0
    config.dataset.validation_source = "split"
    config.dataset.validation_ratio = 0.2
    config.model.name = "dit_classifier"
    config.model.wrapper_name = "diffusion_classifier"
    config.model.with_classifier = True
    config.model.kwargs = {
        "num_classes": 4, "image_size": 32, "channels": 3, "use_cfg": True, 
        "dim": 16, "depth": 3, "clf_depth": 1, "seed": 73, "build": True
    }
    config.model.wrapper_kwargs = {"preprocess_type": "standardize", "use_ema": False, "test_network_name": "raw", "seed": 79}
    config.training.task = "continual"
    config.training.epochs = 2
    config.training.seed = 41
    config.training.dtype_policy = "float32"
    config.training.use_valset = True
    config.continually_learn.class_num = 4
    config.continually_learn.class_order = [2, 0, 3, 1]
    config.continually_learn.task_groups = [[2, 0], [3, 1]]
    config.continually_learn.task_size = 2
    config.continually_learn.class_order_mode = "fixed"
    config.continually_learn.task_order_mode = "fixed"
    config.continually_learn.seed = 41
    config.continually_learn.use_distillation = False
    config.continually_learn.specialist_teacher_descriptors = {}
    config.continually_learn.use_generative_replay = False
    config.continually_learn.use_buffer = False
    config.continually_learn.use_ensemble_accuracy = False
    config.continually_learn.experiment_phase = "development"
    config.hpo = {"continual_dataset_seed": 97}
    return {
        "student_config": asdict(config), "tmcl_settings": asdict(TMCLSettings(
            pretrain_epochs=2, acquisition_epochs=1, consolidation_epochs=2, batch_size=4, 
            warmup_epochs=0, projector_hidden=8, projector_dim=4, predictor_hidden=8
        )), 
        "labelled_fraction": 0.1, "readout": {"method": "linear", "epochs": 2, "batch_size": 4, "last_layers": 4}
    }


class SemanticHpoProfileTests(TestCase):
    """Verify scientific identity before model or dataset allocation."""

    def setUp(self) -> None:
        """Keep artifacts separate from experiment and source directories."""

        temporary = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile = _profile()

    def build(self, overrides: dict | None = None, profile: dict | None = None, seed: int = 17) -> tuple:
        """Build an actual candidate without executing its learning phases."""

        trial = _Trial()
        selected = self.profile if profile is None else profile
        config = build_semantic_config(
            trial, dataset_name=selected["student_config"]["dataset"]["name"], epochs=2, 
            results_path=self.root, semantic_profile=selected, search_space_overrides=overrides, seed=seed
        )
        return trial, config

    def test_catalog_accounts_for_tmcl_settings_and_only_real_objectives(self) -> None:
        """Every TMCL setting has a role, with no CE/noise/replay dimensions."""

        self.assertEqual(set(FIELD_CATALOG), {field.name for field in fields(TMCLSettings)})
        self.assertEqual({name for name, entry in FIELD_CATALOG.items() if entry["role"] == "searched"}, set(SEARCH_SPACE))
        self.assertFalse({"ce_weight", "temperature", "noise_levels", "reliability", "gain_limit"}.intersection(SEARCH_SPACE))
        self.assertEqual(set(PHASE_BUDGET_FIELDS), {
            "pretrain_epochs", "acquisition_epochs", "consolidation_epochs", "batch_size", "augmentation_views"
        })

    def test_paper_defaults_and_version_identity_survive_normalization(self) -> None:
        """Omitted settings identify paper epochs and the complete linear readout."""

        sealed = normalize_semantic_profile({"student_config": self.profile["student_config"]})
        self.assertEqual(sealed["tmcl_settings"], asdict(TMCLSettings()))
        self.assertEqual(sealed["readout"], READOUT_DEFAULTS)
        self.assertEqual(sealed["labelled_fraction"], 0.01)
        self.assertEqual((sealed["profile_version"], sealed["protocol"]), (VERSION, PROTOCOL))
        self.assertEqual(sealed, normalize_semantic_profile(json.loads(json.dumps(sealed))))

    def test_native_depth_maps_and_recipe_catalogs_have_one_transport_identity(self) -> None:
        """Integer routes and tuple values retain their structure through worker JSON."""

        profile = deepcopy(self.profile)
        profile["student_config"]["model"]["kwargs"].update({
            "feature_aggregation_ids_dict": {1: tuple([3])}, "clf_connection_ids_dict": {-1: tuple([-1])}
        })
        profile["recipe_candidates"] = {"native": deepcopy(profile["student_config"])}
        before = deepcopy(profile)
        sealed = normalize_semantic_profile(profile)
        for native in (sealed["student_config"], sealed["recipe_candidates"]["native"]):
            self.assertEqual(native["model"]["kwargs"]["feature_aggregation_ids_dict"], {"1": [3]})
            self.assertEqual(native["model"]["kwargs"]["clf_connection_ids_dict"], {"-1": [-1]})
        self.assertEqual(profile, before)
        self.assertEqual(sealed, normalize_semantic_profile(json.loads(json.dumps(sealed))))
        _, config = self.build(profile=json.loads(json.dumps(sealed)))
        validate_semantic_config(config)

    def test_colliding_native_depth_keys_cannot_be_lost_during_transport(self) -> None:
        """Ambiguous routes are rejected before JSON can overwrite one key."""

        profile = deepcopy(self.profile)
        profile["student_config"]["model"]["kwargs"]["feature_aggregation_ids_dict"] = {1: [3], "1": [2]}
        with self.assertRaisesRegex(ValueError, "colliding JSON mapping key"):
            normalize_semantic_profile(profile)

    def test_build_preserves_architecture_budgets_readout_and_original_input(self) -> None:
        """Only genuine TMCL coefficients are suggested and persisted."""

        before = deepcopy(self.profile)
        trial, config = self.build()
        self.assertEqual(self.profile, before)
        self.assertEqual(set(trial.params), set(SEARCH_SPACE))
        self.assertEqual(config.model.kwargs["dim"], 16)
        self.assertEqual(config.hpo["search_profile"], PROFILE)
        self.assertEqual(config.hpo["protocol"], PROTOCOL)
        self.assertNotIn("semantic_consolidation", config.hpo)
        self.assertEqual(config.hpo["tmcl_settings"]["seed"], 17)
        for name in PHASE_BUDGET_FIELDS:
            self.assertEqual(config.hpo["tmcl_settings"][name], before["tmcl_settings"][name])
        for name in SEARCH_SPACE:
            self.assertEqual(config.hpo["tmcl_settings"][name], trial.params[name])
        self.assertEqual(config.hpo["semantic_profile"]["readout"]["epochs"], 2)
        self.assertEqual(config.hpo["objective_metrics"], ["final_average_accuracy"])
        validate_semantic_config(config)

    def test_prior_method_and_wrong_data_or_readout_are_rejected(self) -> None:
        """Another algorithm or test-set selection cannot be reinterpreted as TMCL."""

        for changes in [
            {"profile_version": 1}, {"protocol": "joint_route_v1"}, {"route_settings": {}}, 
            {"readout": {"method": "ordinary_classifier"}}, {"readout": {"unknown": True}}, 
            {"labelled_fraction": 0.}, {"labelled_fraction": True}
        ]:
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                normalize_semantic_profile({**deepcopy(self.profile), **changes})
        for section, key, value in [
            ("dataset", "validation_source", "test"), ("model", "weights_path", "trained.weights.h5"), 
            ("training", "dtype_policy", "mixed_float16"), ("continually_learn", "use_distillation", True)
        ]:
            candidate = deepcopy(self.profile)
            candidate["student_config"][section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                normalize_semantic_profile(candidate)

    def test_unavailable_dimensions_fail_before_sampling(self) -> None:
        """Readout, label budget and unused joint controls cannot enter the search."""

        sealed = normalize_semantic_profile(self.profile)
        for name in ("ce_weight", "noise_levels", "labelled_fraction", "last_layers", "batch_size", "pretrain_epochs"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unknown TMCL search"):
                validate_semantic_search(sealed, {name: [1]})
        trial, config = self.build({"mi_weight": {"low": 0.5, "high": 0.5, "log": True}})
        self.assertEqual(trial.params["mi_weight"], 0.5)
        self.assertEqual(config.hpo["tmcl_settings"]["mi_weight"], 0.5)

    def test_mapping_and_external_artifacts_bind_scientific_identity(self) -> None:
        """Changing a fixed label/readout option or any YAML byte invalidates its seal."""

        sealed = normalize_semantic_profile(self.profile)
        for key, value in (("labelled_fraction", 0.2), ("readout", {"method": "knn"})):
            changed = deepcopy(sealed)
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "sealed TMCL recipe"):
                normalize_semantic_profile(changed)
        native_path = self.root / "native.yaml"
        settings_path = self.root / "tmcl.yaml"
        save_config(Config(**self.profile["student_config"]), native_path)
        settings_path.write_text(json.dumps({"tmcl": self.profile["tmcl_settings"]}), encoding="utf-8")
        sealed = normalize_semantic_profile({"student_config": native_path, "tmcl_settings": settings_path})
        self.assertEqual(set(sealed["artifact_sha256"]), {str(native_path), str(settings_path)})
        settings_path.write_text(settings_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            normalize_semantic_profile(sealed)

    def test_paired_seeds_preserve_task_and_label_subset_inputs(self) -> None:
        """Confirmation changes initialization without changing task or dataset seeds."""

        _, config = self.build()
        original = deepcopy(config.hpo["semantic_profile"])
        digest = config.hpo["semantic_trial_sha256"]
        reseed_semantic_config(config, seed=101)
        validate_semantic_config(config)
        self.assertEqual(config.hpo["semantic_profile"], original)
        self.assertEqual(config.hpo["continual_dataset_seed"], 97)
        self.assertEqual(config.hpo["semantic_profile"]["task_seed"], 41)
        self.assertEqual(config.continually_learn.task_groups, [[2, 0], [3, 1]])
        self.assertEqual(config.hpo["semantic_trial_sha256"], digest)
        self.assertEqual((config.training.seed, config.model.kwargs["seed"], config.model.wrapper_kwargs["seed"]), (101, 101, 101))
        self.assertEqual(config.hpo["tmcl_settings"]["seed"], 101)

    def test_trial_rejects_changed_architecture_parameters_and_fixed_settings(self) -> None:
        """A fresh digest cannot authorize changed fixed TMCL mathematics."""

        _, config = self.build()
        changed = deepcopy(config)
        changed.model.kwargs["dim"] = 32
        with self.assertRaisesRegex(ValueError, "frozen native"):
            validate_semantic_config(changed)
        for values_name in ("kwargs", "wrapper_kwargs"):
            changed = deepcopy(config)
            getattr(changed.model, values_name)["seed"] = 113
            with self.subTest(values_name=values_name), self.assertRaisesRegex(ValueError, "frozen native"):
                validate_semantic_config(changed)
        changed = deepcopy(config)
        changed.hpo["params"]["mi_weight"] = 3.
        with self.assertRaisesRegex(ValueError, "parameter evidence changed"):
            validate_semantic_config(changed)
        changed = deepcopy(config)
        changed.hpo["tmcl_settings"]["reset_projectors"] = False
        changed.hpo["semantic_trial_sha256"] = _trial_digest(changed)
        with self.assertRaisesRegex(ValueError, "sampled/fixed parameter evidence"):
            validate_semantic_config(changed)

    def test_typed_native_wrapper_seed_follows_confirmation_and_is_sealed(self) -> None:
        """Typed native recipes preserve their effective wrapper RNG under reseeding."""

        profile = deepcopy(self.profile)
        native = Config(**profile["student_config"])
        native.model.name = None
        native.model.wrapper_name = None
        native.model.kwargs = {}
        native.model.wrapper_kwargs = {}
        native.model.dit_classifier.num_classes = 4
        native.model.dit_classifier.image_size = 32
        native.model.dit_classifier.channels = 3
        native.model.dit_classifier.dim = 16
        native.model.dit_classifier.depth = 3
        native.model.dit_classifier.clf_depth = 1
        native.model.dit_classifier.use_cfg = True
        native.model.diffusion_classifier.use_ema = False
        native.model.diffusion_classifier.test_network_name = "raw"
        native.model.diffusion_classifier.seed = 79
        profile["student_config"] = asdict(native)
        _, config = self.build(profile=profile)
        reseed_semantic_config(config, seed=101)
        validate_semantic_config(config)
        self.assertEqual(config.training.seed, 101)
        self.assertEqual(config.model.diffusion_classifier.seed, 101)
        changed = deepcopy(config)
        changed.model.diffusion_classifier.seed = 113
        with self.assertRaisesRegex(ValueError, "frozen native"):
            validate_semantic_config(changed)

    def test_catalog_and_coupled_epochs_are_complete_treatments(self) -> None:
        """Architecture and phase choices share cohorts, label budget and readout."""

        profile = deepcopy(self.profile)
        wider = deepcopy(profile["student_config"])
        wider["model"]["kwargs"]["dim"] = 32
        profile["recipe_candidates"] = {"narrow": profile["student_config"], "wide": wider}
        profile["candidate_provenance"] = {"scope": "unmeasured fixture"}
        profile["phase_budget_candidates"] = {
            "bounded": {"pretrain_epochs": 1, "acquisition_epochs": 2, "consolidation_epochs": 3, "batch_size": 8, "augmentation_views": 4}
        }
        trial, config = self.build({"base_recipe": ["wide"]}, profile)
        self.assertEqual(config.model.kwargs["dim"], 32)
        self.assertEqual(trial.params["semantic_budget"], "bounded")
        self.assertFalse(set(PHASE_BUDGET_FIELDS).intersection(trial.params))
        for key, value in profile["phase_budget_candidates"]["bounded"].items():
            self.assertEqual(config.hpo["tmcl_settings"][key], value)
        changed = deepcopy(config.hpo["semantic_profile"])
        changed["recipe_candidates"]["narrow"]["model"]["kwargs"]["dim"] = 48
        with self.assertRaisesRegex(ValueError, "sealed TMCL recipe"):
            normalize_semantic_profile(changed)
        profile["recipe_candidates"]["wide"]["dataset"]["validation_ratio"] = 0.3
        with self.assertRaisesRegex(ValueError, "shared comparison protocol"):
            normalize_semantic_profile(profile)

    def test_partial_tier_or_inactive_learning_cannot_be_a_trial(self) -> None:
        """Epoch tiers are complete and each learned branch stays enabled."""

        profile = deepcopy(self.profile)
        profile["phase_budget_candidates"] = {"partial": {"batch_size": 4}}
        with self.assertRaisesRegex(ValueError, "declare exactly"):
            normalize_semantic_profile(profile)
        for field, value in (("mi_weight", 0.), ("acquisition_epochs", 0), ("warmup_epochs", 1)):
            profile = deepcopy(self.profile)
            profile["tmcl_settings"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                normalize_semantic_profile(profile)

    def test_actual_optuna_trials_share_stable_tmcl_domains(self) -> None:
        """Several completed candidates retain one distribution per parameter."""

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=11))
        for _ in range(2):
            trial = study.ask()
            config = build_semantic_config(trial, "cifar10", 2, self.root, self.profile, seed=17)
            validate_semantic_config(config)
            study.tell(trial, 0.5)
        self.assertEqual(study.trials[0].distributions, study.trials[1].distributions)
        self.assertEqual(set(study.trials[0].params), set(SEARCH_SPACE))

    def test_profile_preflight_does_not_import_tensorflow(self) -> None:
        """Coordinator import and normalization do not initialize the learning runtime."""

        path = self.root / "profile.json"
        path.write_text(json.dumps(self.profile), encoding="utf-8")
        script = (
            "import json, sys\n"
            "from common.hpo.semantic_hpo import normalize_semantic_profile\n\n\n"
            "with open(sys.argv[1], encoding='utf-8') as stream:\n"
            "    normalize_semantic_profile(json.load(stream))\n"
            "assert 'tensorflow' not in sys.modules\n"
        )
        result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


# Direct invocation remains opt-in and launches no experiment workloads.
if __name__ == "__main__":
    main()
