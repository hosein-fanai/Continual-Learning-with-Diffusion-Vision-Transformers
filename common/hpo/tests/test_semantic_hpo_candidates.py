"""Check native TMCL candidate protocols without constructing or training models."""

from copy import deepcopy
from unittest import TestCase

from common.config import Config
from common.hpo.semantic_hpo import (
    PHASE_BUDGET_FIELDS, SEARCH_SPACE, normalize_semantic_profile, validate_semantic_search
)
from common.hpo.semantic_hpo_candidates import (
    TASK_GROUPS, TASK_SEED, semantic_budget_profiles, semantic_candidate_profile, semantic_initial_trials
)
from semantic_consolidation.tmcl_config import TMCLSettings


class SemanticCandidateTests(TestCase):
    """Bind architecture comparisons to one current-image TMCL and readout protocol."""

    def test_native_recipes_support_the_declared_four_block_readout(self) -> None:
        """Every fixed RGB DiT has a sequential final-depth path of at least four blocks."""

        profile = semantic_candidate_profile()
        expected = {"dit_small": (128, 3, 4), "dit_medium": (256, 5, 8), "dit_reference": (384, 5, 12)}
        self.assertEqual(set(profile["recipe_candidates"]), set(expected))
        for recipe_id, mapping in profile["recipe_candidates"].items():
            with self.subTest(recipe=recipe_id):
                native = Config(**deepcopy(mapping))
                raw = native.model.kwargs
                width, depth, heads = expected[recipe_id]
                self.assertEqual((raw["dim"], raw["depth"], raw["mha_num_heads"]), (width, depth, heads))
                self.assertEqual(raw["dim"] % heads, 0)
                self.assertEqual((raw["image_size"], raw["channels"], raw["num_classes"]), (32, 3, 10))
                self.assertEqual(raw["feature_aggregation_ids_dict"], {1: [depth]})
                self.assertGreaterEqual(depth + raw["clf_depth"], profile["readout"]["last_layers"])
                self.assertTrue(raw["ln_no_adaptation"])
                self.assertTrue(raw["clf_ln_no_adaptation"])
                self.assertTrue(raw["use_cfg"])
                self.assertTrue(raw["build"])
                self.assertEqual(native.training.dtype_policy, "float32")
                self.assertEqual(native.model.name, "dit_classifier")
                self.assertEqual(native.model.wrapper_name, "diffusion_classifier")
                self.assertEqual(native.model.wrapper_kwargs["preprocess_type"], "standardize")
                self.assertEqual(native.model.wrapper_kwargs["test_network_name"], "raw")
                self.assertEqual(native.model.wrapper_kwargs["test_noisified_max_timesteps"], 0)
                self.assertFalse(native.model.wrapper_kwargs["use_ema"])
                self.assertIsNone(native.model.weights_path)

    def test_replay_teachers_and_native_ensembles_are_disabled(self) -> None:
        """Candidate envelopes cannot authorize joint-teacher or replay computation."""

        for recipe_id, mapping in semantic_candidate_profile()["recipe_candidates"].items():
            with self.subTest(recipe=recipe_id):
                native = Config(**deepcopy(mapping))
                continual = native.continually_learn
                self.assertFalse(continual.use_buffer)
                self.assertFalse(continual.use_generative_replay)
                self.assertFalse(continual.use_distillation)
                self.assertFalse(continual.dual_teacher_distillation)
                self.assertFalse(continual.use_ensemble_accuracy)
                self.assertFalse(continual.evaluate_ensemble_accuracy)
                self.assertEqual(continual.specialist_teacher_descriptors, {})
                self.assertTrue(continual.keep_same_model)
                self.assertTrue(continual.remove_prev_classes)
                self.assertEqual(continual.experiment_phase, "development")
                self.assertEqual(native.dataset.validation_source, "split")
                self.assertEqual(native.dataset.validation_ratio, 0.1)
                self.assertFalse(native.dataset.onehot_labels)
                self.assertIsNone(native.dataset.preprocess)

    def test_model_seeds_and_budgets_preserve_data_and_class_schedules(self) -> None:
        """Confirmation model seeds leave task order, label seed and validation cohort fixed."""

        first = semantic_candidate_profile(seed=101)
        repeated = semantic_candidate_profile(epochs=12, seed=303)
        self.assertEqual(repeated["task_seed"], TASK_SEED)
        self.assertEqual(repeated["dataset_seed"], TASK_SEED)
        self.assertEqual(repeated["labelled_fraction"], 0.01)
        self.assertEqual(repeated["tmcl_settings"]["seed"], 303)
        for recipe_id, native in repeated["recipe_candidates"].items():
            with self.subTest(recipe=recipe_id):
                self.assertEqual(native["dataset"], first["recipe_candidates"][recipe_id]["dataset"])
                self.assertEqual(native["continually_learn"]["task_groups"], TASK_GROUPS)
                self.assertEqual(native["continually_learn"]["class_order"], [7, 3, 2, 8, 5, 6, 9, 4, 0, 1])
                self.assertEqual(native["continually_learn"]["seed"], TASK_SEED)
                self.assertEqual(native["hpo"]["continual_dataset_seed"], TASK_SEED)
                self.assertEqual(native["training"]["seed"], 303)
                self.assertEqual(native["model"]["kwargs"]["seed"], 303)
                self.assertEqual(native["training"]["epochs"], 12)

    def test_reference_profile_declares_manuscript_phase_choices(self) -> None:
        """The standard profile fixes paper-derived budgets separately from launcher alternatives."""

        profile = semantic_candidate_profile()
        settings = TMCLSettings(**profile["tmcl_settings"])
        self.assertEqual((settings.pretrain_epochs, settings.acquisition_epochs, settings.consolidation_epochs), (250, 100, 200))
        self.assertEqual((settings.batch_size, settings.augmentation_views), (256, 4))
        self.assertEqual(settings.warmup_epochs, 10)
        self.assertEqual(settings.barlow_scale, 0.1)
        self.assertTrue(settings.reset_projectors)
        self.assertEqual(settings.gradient_clip_norm, 3.0)
        self.assertEqual((settings.vi_weight, settings.mi_weight, settings.si_weight), (1.0, 1.0, 0.0))
        self.assertEqual(profile["student_config"], profile["recipe_candidates"]["dit_reference"])
        self.assertEqual(profile["phase_budget_candidates"], semantic_budget_profiles())

    def test_all_epoch_tiers_have_valid_coupled_warmup_clocks(self) -> None:
        """Short qualifications and full budgets preserve a decay interval in every phase."""

        for horizon in (1, 2, 7, 12, 200):
            profile = semantic_candidate_profile(epochs=horizon)
            for tier, budget in profile["phase_budget_candidates"].items():
                with self.subTest(horizon=horizon, tier=tier):
                    self.assertEqual(set(budget), set(PHASE_BUDGET_FIELDS))
                    settings = TMCLSettings(**{**profile["tmcl_settings"], **budget})
                    self.assertGreater(settings.acquisition_epochs, settings.warmup_epochs)
                    self.assertGreater(settings.consolidation_epochs, settings.warmup_epochs)
                    updates = settings.budgets(9000, first_session=True)
                    self.assertEqual(updates["acquisition"], settings.acquisition_epochs * 36)
                    self.assertEqual(updates["consolidation"], settings.consolidation_epochs * 36)
                    self.assertEqual(settings.budgets(9000, first_session=False)["pretrain"], 0)
            self.assertEqual(normalize_semantic_profile(profile)["profile_version"], 2)
        budgets = semantic_budget_profiles()
        self.assertEqual([budgets[tier]["consolidation_epochs"] for tier in ("low", "standard", "strong")], [40, 200, 400])
        self.assertEqual([budgets[tier]["acquisition_epochs"] for tier in ("low", "standard", "strong")], [20, 100, 200])

    def test_epoch_counts_reject_fractional_boolean_and_empty_budgets(self) -> None:
        """Budget tiers cannot disguise fractional or boolean epoch counts as complete epochs."""

        for invalid in (0, -1, 1.5, True):
            with self.subTest(epochs=invalid), self.assertRaises(ValueError):
                semantic_budget_profiles(invalid)

    def test_profiles_and_nested_recipe_values_are_independent(self) -> None:
        """Mutating one trial recipe cannot change its siblings, defaults or later searches."""

        first = semantic_candidate_profile()
        original = semantic_candidate_profile()
        first["student_config"]["model"]["kwargs"]["dim"] = 16
        first["recipe_candidates"]["dit_small"]["model"]["kwargs"]["dim"] = 32
        first["recipe_candidates"]["dit_small"]["continually_learn"]["task_groups"][0][0] = 99
        first["candidate_provenance"]["dit_small"]["evidence_status"] = "changed"
        first["phase_budget_candidates"]["low"]["batch_size"] = 8
        self.assertEqual(first["recipe_candidates"]["dit_reference"]["model"]["kwargs"]["dim"], 384)
        self.assertEqual(first["recipe_candidates"]["dit_medium"]["continually_learn"]["task_groups"], TASK_GROUPS)
        self.assertEqual(first["phase_budget_candidates"]["standard"]["batch_size"], 256)
        self.assertEqual(semantic_candidate_profile(), original)
        self.assertEqual(TASK_GROUPS[0], [7, 3])

    def test_version_two_normalization_seals_fixed_readout_and_sparse_labels(self) -> None:
        """The candidate catalogue is a TMCL v2 protocol with stable re-normalization."""

        profile = semantic_candidate_profile(seed=101)
        normalized = normalize_semantic_profile(profile)
        self.assertEqual(normalized["profile_version"], 2)
        self.assertEqual(normalized["recipe_catalog_version"], 2)
        self.assertEqual(normalized["protocol"], "tmcl_dit_hpo_v2")
        self.assertEqual(normalized["task_groups"], TASK_GROUPS)
        self.assertEqual(normalized["task_seed"], TASK_SEED)
        self.assertEqual(normalized["dataset_seed"], TASK_SEED)
        self.assertEqual(normalized["labelled_fraction"], 0.01)
        self.assertEqual(normalized["readout"], {
            "method": "linear", "epochs": 100, "batch_size": 1024, "last_layers": 4, 
            "feature_batch_size": 256, "base_learning_rate": 0.1, "neighbors": 20, "temperature": 0.07
        })
        self.assertEqual(len(normalized["fixed_recipe_sha256"]), 64)
        self.assertEqual(normalize_semantic_profile(normalized), normalized)
        changed = deepcopy(normalized)
        changed["readout"]["epochs"] = 1
        with self.assertRaisesRegex(ValueError, "sealed TMCL recipe changed"):
            normalize_semantic_profile(changed)
        self.assertNotIn("route_settings", normalized)

    def test_initial_trials_cover_architecture_and_epoch_tiers_using_real_search_fields(self) -> None:
        """Queued anchors cover all nine pairs and contain only admitted TMCL parameters."""

        profile = semantic_candidate_profile()
        normalized = normalize_semantic_profile(profile)
        anchors = semantic_initial_trials(profile)
        self.assertEqual(len(anchors), 9)
        self.assertEqual(
            {(item["base_recipe"], item["semantic_budget"]) for item in anchors}, 
            {(recipe, tier) for recipe in profile["recipe_candidates"] for tier in ("low", "standard", "strong")}
        )
        self.assertEqual([item["semantic_budget"] for item in anchors[:3]], ["strong"] * 3)
        self.assertEqual([item["base_recipe"] for item in anchors[:3]], list(profile["recipe_candidates"]))
        for anchor in anchors:
            self.assertEqual(set(anchor), set(SEARCH_SPACE) | {"base_recipe", "semantic_budget"})
            validate_semantic_search(normalized, anchor)
            for name, limits in SEARCH_SPACE.items():
                self.assertEqual(anchor[name], profile["tmcl_settings"][name])
                self.assertGreaterEqual(anchor[name], limits["low"])
                self.assertLessEqual(anchor[name], limits["high"])
        anchors[0]["learning_rate"] = 0.5
        self.assertEqual(semantic_initial_trials(profile)[0]["learning_rate"], 0.001)

    def test_native_architecture_candidates_have_no_imported_performance_claim(self) -> None:
        """Fresh architectures carry an explicit unmeasured provenance status."""

        for provenance in semantic_candidate_profile()["candidate_provenance"].values():
            self.assertEqual(provenance["initialization"], "fresh")
            self.assertEqual(provenance["evidence_status"], "unmeasured_native_dit_tmcl_architecture")
            self.assertFalse(provenance["historical_metrics_apply_to_adapted_recipe"])
