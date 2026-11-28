"""Fresh native DiT architectures and explicit TMCL phase-budget candidates."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from math import ceil

from common.config import Config
from semantic_consolidation.tmcl_config import TMCLSettings


TASK_GROUPS = [[7, 3], [2, 8], [5, 6], [9, 4], [0, 1]]
TASK_SEED = 42


def semantic_budget_profiles(epochs: int = 200) -> dict:
    """Return coupled full-current-cohort pretrain/acquisition/consolidation epochs."""

    # Epoch budgets must count complete epochs without implicit rounding of caller inputs.
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer consolidation budget.")
    return {
        name: {"pretrain_epochs": max(1, ceil(1.25 * epochs * factor)), 
               "acquisition_epochs": max(1, ceil(0.5 * epochs * factor)), 
               "consolidation_epochs": max(1, ceil(epochs * factor)), 
               "batch_size": 256, "augmentation_views": 4}
        for name, factor in (("low", 0.2), ("standard", 1.), ("strong", 2.))
    }


def _native_recipe(width: int, depth: int, heads: int, validation_ratio: float, 
                   epochs: int, seed: int) -> dict:
    """Build a fixed-vocabulary DiT envelope with a sequential four-block readout."""

    config = Config()
    config.dataset.name = "cifar10"
    config.dataset.preprocess = None
    config.dataset.onehot_labels = False
    config.dataset.batch_size = 256
    config.dataset.validation_source = "split"
    config.dataset.validation_ratio = validation_ratio
    config.model.name = "dit_classifier"
    config.model.wrapper_name = "diffusion_classifier"
    config.model.with_classifier = True
    config.model.show_network_summary = False
    config.model.kwargs = {
        "num_classes": 10, "image_size": 32, "channels": 3, 
        "patch_size": 4, "dim": width, "cond_dim": width, 
        "depth": depth, "mha_num_heads": heads, "vit_block_mlp_ratio": 4., 
        "ln_no_adaptation": True, "droppath_rate": 0., 
        "vit_block_dropout_rate": 0., "vit_block_attention_dropout_rate": 0., 
        "clf_depth": 1, "clf_mha_num_heads": heads, "clf_vit_block_mlp_ratio": 4., 
        "clf_ln_no_adaptation": True, "clf_droppath_rate": 0., 
        "clf_vit_block_dropout_rate": 0., "clf_vit_block_attention_dropout_rate": 0., 
        "classifier_only_cls_token": True, "clf_cls_token_type": "new_weight", 
        "classifier_only_distil_token": True, "clf_distil_token_type": None, 
        "feature_aggregation_ids_dict": {1: [depth]}, 
        "force_global_avg_pooling": False, "classifier_mlp_ratio": 1, 
        "classifier_dropout_rate": 0., "use_cfg": True, "timesteps": 1000, 
        "seed": seed, "build": True
    }
    config.model.wrapper_kwargs = {
        "preprocess_type": "standardize", "use_ema": False, "test_network_name": "raw", 
        "test_noisified_min_timesteps": 0, "test_noisified_max_timesteps": 0
    }
    config.optimizer.schedule = "constant"
    config.training.task = "continual"
    config.training.epochs = epochs
    config.training.seed = seed
    config.training.dtype_policy = "float32"
    config.training.deterministic_ops = True
    config.training.use_valset = True
    config.training.patience = 0
    config.training.reduce_lr_patience = 0
    config.training.verbose = 0
    config.training.show_images = False
    config.training.save_gifs = False
    config.training.report_every_epoch = False
    config.continually_learn.class_num = 10
    config.continually_learn.class_order = [label for group in TASK_GROUPS for label in group]
    config.continually_learn.task_groups = deepcopy(TASK_GROUPS)
    config.continually_learn.task_size = 2
    config.continually_learn.seed = TASK_SEED
    config.continually_learn.class_order_mode = "fixed"
    config.continually_learn.task_order_mode = "fixed"
    config.continually_learn.remove_prev_classes = True
    config.continually_learn.keep_same_model = True
    config.continually_learn.use_buffer = False
    config.continually_learn.use_generative_replay = False
    config.continually_learn.use_distillation = False
    config.continually_learn.dual_teacher_distillation = False
    config.continually_learn.specialist_teacher_descriptors = {}
    config.continually_learn.use_ensemble_accuracy = False
    config.continually_learn.evaluate_ensemble_accuracy = False
    config.continually_learn.experiment_phase = "development"
    config.hpo = {"continual_dataset_seed": TASK_SEED}
    return asdict(config)


def semantic_candidate_profile(validation_ratio: float = 0.1, epochs: int = 200, 
                               seed: int = 42) -> dict:
    """Return fresh TMCL DiTs with fixed data/label seeds and a sealed readout protocol.

    At epochs=200, standard budgets are the manuscript's 250/100/200.
    Other budgets and architectures are explicit unmeasured compute comparisons.
    """

    budgets = semantic_budget_profiles(epochs)
    recipes = {
        name: _native_recipe(width, depth, heads, validation_ratio, epochs, seed=seed)
        for name, width, depth, heads in (
            ("dit_small", 128, 3, 4), ("dit_medium", 256, 5, 8), ("dit_reference", 384, 5, 12)
        )
    }
    warmup = min(10, min(item["acquisition_epochs"] for item in budgets.values()) - 1)
    settings = asdict(TMCLSettings(warmup_epochs=warmup, seed=seed, **budgets["standard"]))
    return {
        "student_config": deepcopy(recipes["dit_reference"]), "tmcl_settings": settings, 
        "recipe_candidates": recipes, 
        "candidate_provenance": {
            name: {"initialization": "fresh", "evidence_status": "unmeasured_native_dit_tmcl_architecture", 
                   "historical_metrics_apply_to_adapted_recipe": False}
            for name in recipes
        }, 
        "phase_budget_candidates": budgets, "labelled_fraction": 0.01, 
        "readout": {"method": "linear", "last_layers": 4, "epochs": 100, 
                    "batch_size": 1024, "base_learning_rate": 0.1}, 
        "selection_metric": "retention_balanced_accuracy", 
        "task_seed": TASK_SEED, "dataset_seed": TASK_SEED
    }


def semantic_initial_trials(profile: dict) -> list[dict]:
    """Queue each native architecture/budget at common TMCL reference settings."""

    reference = {
        name: profile["tmcl_settings"][name]
        for name in ("learning_rate", "acquisition_learning_rate", "weight_decay", "mi_weight", 
                     "redundancy_weight", "modulation_decay_start", "modulation_decay_end", "modulation_init_std")
    }
    return [{**reference, "base_recipe": recipe, "semantic_budget": tier}
            for tier in ("strong", "low", "standard") for recipe in profile["recipe_candidates"]]
