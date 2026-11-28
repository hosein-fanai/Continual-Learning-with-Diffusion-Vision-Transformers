"""Versioned TMCL representation HPO on native DiT classifier architectures.

Every trial learns only current-task images through TMCLTrainer. Frozen linear
or kNN readouts use all supplied training labels and held-out training validation
rows. Readouts run after representation training, never on official test data.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from common.config import Config, _safe_load_unique_yaml, load_config, resolve_continual_schedule
from semantic_consolidation.tmcl_config import TMCLSettings


PROFILE = "semantic_consolidation_runner"
VERSION = 2
PROTOCOL = "tmcl_dit_hpo_v2"
RECIPE_CATALOG_VERSION = 2
PHASE_BUDGET_FIELDS = (
    "pretrain_epochs", "acquisition_epochs", "consolidation_epochs", "batch_size", "augmentation_views"
)
SEARCH_SPACE = {
    "learning_rate": {"low": 1e-4, "high": 3e-3, "log": True}, 
    "acquisition_learning_rate": {"low": 1e-3, "high": 3e-2, "log": True}, 
    "weight_decay": {"low": 1e-6, "high": 1e-3, "log": True}, 
    "mi_weight": {"low": 0.1, "high": 10., "log": True}, 
    "redundancy_weight": {"low": 0.001, "high": 0.02, "log": True}, 
    "modulation_decay_start": {"low": 0.04, "high": 0.8, "log": True}, 
    "modulation_decay_end": {"low": 0.004, "high": 0.08, "log": True}, 
    "modulation_init_std": {"low": 0.001, "high": 0.1, "log": True}
}
FIELD_CATALOG = {
    field.name: {
        "role": "searched" if field.name in SEARCH_SPACE else (
            "coupled_budget" if field.name in PHASE_BUDGET_FIELDS else "fixed"
        ), 
        "reason": "TMCLSettings parameter; budgets are fixed unless a complete epoch tier is selected."
    } for field in fields(TMCLSettings)
}
READOUT_DEFAULTS = {
    "method": "linear", "epochs": 100, "batch_size": 1024, "last_layers": 4, 
    "feature_batch_size": 256, "base_learning_rate": 0.1, "neighbors": 20, "temperature": 0.07
}


def _digest(path: Path) -> str:
    """Hash one artifact without importing the numerical runtime."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_digest(value: object) -> str:
    """Bind JSON scientific settings without accepting NaN or live objects."""

    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _portable_value(value: object) -> object:
    """Canonicalize structural containers for JSON coordinator/worker transport.

    Native DiT routing dictionaries use integer depth keys. JSON uses string
    keys, and the native model factory restores those depths through from_config.
    Canonicalizing before sealing makes either representation identical without
    changing the architecture. Colliding integer/string keys remain an error.
    """

    # JSON object keys have one portable spelling independent of their source container.
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            # Only named fields and exact integer routing/depth keys are supported.
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise TypeError("TMCL configuration mapping keys must be strings or integers.")
            canonical = str(key)
            # Distinct original keys cannot silently overwrite the same transported route.
            if canonical in result:
                raise ValueError(f"TMCL configuration has colliding JSON mapping key {canonical!r}.")
            result[canonical] = _portable_value(item)
        return result
    # JSON arrays do not distinguish Python lists from tuples.
    if isinstance(value, (list, tuple)):
        return [_portable_value(item) for item in value]
    return value


def _seal_path(path: str | Path, artifacts: dict) -> Path:
    """Authenticate one supplied file against its earlier byte identity."""

    selected = Path(path).expanduser().resolve(strict=True)
    digest = _digest(selected)
    # A reused artifact path must still contain the originally sealed bytes.
    if str(selected) in artifacts and artifacts[str(selected)] != digest:
        raise ValueError(f"TMCL input artifact changed: {selected}")
    artifacts[str(selected)] = digest
    return selected


def _native_contract(config: Config) -> None:
    """Require clean native DiT construction and held-out validation."""

    dataset = config.dataset
    model = config.model
    raw = model.kwargs if model.name is not None and model.kwargs else asdict(model.dit_classifier)
    wrapper = model.wrapper_kwargs if model.name is not None and model.wrapper_kwargs else asdict(model.diffusion_classifier)
    # The adapter accepts only native DiT geometry and CFG-null feature calls.
    if model.name not in (None, "dit_classifier") or model.wrapper_name not in (None, "diffusion_classifier") \
    or raw.get("image_size", 32) != 32 or raw.get("channels", 3) != 3 or not raw.get("use_cfg", True):
        raise ValueError("TMCL HPO requires the native RGB32 DiT classifier with CFG.")
    # Dataset transformations cannot alter the clean wrapper-coordinate protocol.
    if dataset.name not in ("cifar10", "cifar100") or dataset.pad != 0 \
    or dataset.return_features or dataset.onehot_labels or dataset.preprocess not in (None, "", "none"):
        raise ValueError("TMCL HPO requires sparse raw unpadded CIFAR images.")
    # Search feedback must come from a separately held-out training partition.
    if dataset.validation_source != "split" or dataset.validation_ratio <= 0 \
    or not config.training.use_valset or config.continually_learn.experiment_phase != "development":
        raise ValueError("TMCL HPO requires development phase and held-out training validation.")
    # An EMA or mixed-precision branch is not the declared native TMCL encoder.
    if config.training.dtype_policy != "float32" or wrapper.get("use_ema", True) \
    or wrapper.get("test_network_name", "raw") != "raw":
        raise ValueError("TMCL HPO requires float32 and a raw network without EMA.")
    # This profile starts independent representation streams, not joint checkpoints.
    if model.weights_path is not None or config.continually_learn.resume_from is not None:
        raise ValueError("TMCL HPO starts fresh streams; initial weights and native resume_from must be null.")
    # Runtime teacher inputs and prior joint recipes have no role in this method.
    if config.continually_learn.use_distillation or config.continually_learn.specialist_teacher_descriptors \
    or any(key.endswith("teacher_network") for key in wrapper):
        raise ValueError("TMCL HPO does not use joint-loss or specialist teachers.")
    # A registered confirmatory design cannot become an adaptive search.
    if any(getattr(config.continually_learn, key) is not None for key in (
        "experiment_manifest_path", "experiment_manifest_hash", "experiment_run_id"
    )):
        raise ValueError("Use an unregistered development recipe for TMCL HPO.")
    # Ordinary native classifier ensembles are not frozen-feature readouts.
    if config.continually_learn.use_ensemble_accuracy:
        raise ValueError("TMCL HPO uses its sealed frozen-feature readout, not native ensembles.")


def _readout_settings(supplied: Mapping[str, object] | None) -> dict:
    """Normalize the fixed readout protocol independently of searched learning."""

    supplied = dict(supplied or {})
    # Readout controls must correspond to an implemented frozen evaluator.
    if set(supplied) - set(READOUT_DEFAULTS):
        raise ValueError(f"Unknown TMCL readout settings: {sorted(set(supplied) - set(READOUT_DEFAULTS))}")
    values = {**READOUT_DEFAULTS, **supplied}
    # Method identity determines which feature endpoint and fitting API are used.
    if values["method"] not in ("linear", "knn"):
        raise ValueError("TMCL readout method must be linear or knn.")
    for name in ("epochs", "batch_size", "last_layers", "feature_batch_size", "neighbors"):
        # Exact positive counts define complete fitting and feature batches.
        if type(values[name]) is not int or values[name] < 1:
            raise ValueError(f"TMCL readout {name} must be a positive integer.")
    return values


def _validate_settings(settings: TMCLSettings, learned: bool = True) -> None:
    """Check coupled phase trajectories and the active learned treatment."""

    # A learned search cannot silently select a VI-only or empty representation.
    if learned and (settings.vi_weight == 0 or settings.mi_weight == 0 or settings.acquisition_epochs == 0 \
                    or settings.consolidation_epochs == 0):
        raise ValueError("TMCL HPO requires active VI, MI, acquisition and consolidation.")
    for epochs in (settings.acquisition_epochs, settings.consolidation_epochs):
        # Every executed phase must have a decay interval after its warmup.
        if epochs and epochs <= settings.warmup_epochs:
            raise ValueError("TMCL phase epochs must exceed warmup_epochs.")


def _comparison_protocol(profile: Mapping[str, object]) -> dict:
    """Extract the shared cohorts and readout protocol across architectures."""

    dataset = deepcopy(profile["student_config"]["dataset"])
    dataset.pop("batch_size", None)
    return {
        "dataset": dataset, "task_seed": profile["task_seed"], "dataset_seed": profile["dataset_seed"], 
        "class_order": profile["class_order"], "task_groups": profile["task_groups"], 
        "tmcl_settings": profile["tmcl_settings"], "labelled_fraction": profile["labelled_fraction"], 
        "readout": profile["readout"], "protocol": PROTOCOL
    }


def _recipe_profile(profile: Mapping[str, object], candidate_id: str) -> dict:
    """Select one complete architecture without changing its scientific seal."""

    candidates = profile.get("recipe_candidates", {})
    # Parameter evidence must identify an existing sealed architecture recipe.
    if not isinstance(candidate_id, str) or candidate_id not in candidates:
        raise ValueError(f"Unknown TMCL base_recipe: {candidate_id!r}.")
    selected = dict(profile)
    selected["student_config"] = candidates[candidate_id]
    return selected


def normalize_semantic_profile(semantic_profile: Mapping[str, object], 
                               dataset_name: str = "cifar10", seed: int = 42) -> dict:
    """Seal native architecture, task cohorts, TMCL settings and readout.

    Args:
        semantic_profile (Mapping[str, object]): Native Config/mapping/YAML in
            student_config, optional tmcl_settings, labelled_fraction, readout,
            recipe_candidates and complete phase_budget_candidates.
        dataset_name (str): CIFAR dataset identity.
        seed (int): Explicit fallback for an otherwise unseeded native recipe.

    Returns:
        dict: JSON-compatible version-two protocol and immutable artifact seal.
    """

    # A complete architecture recipe is required before allocating any study.
    if not isinstance(semantic_profile, Mapping) or "student_config" not in semantic_profile:
        raise ValueError("Supply semantic_profile.student_config as a native Config or YAML.")
    allowed = {
        "student_config", "tmcl_settings", "task_seed", "dataset_seed", "class_order", "task_groups", 
        "artifact_sha256", "profile_version", "protocol", "fixed_recipe_sha256", "recipe_candidates", 
        "candidate_provenance", "recipe_catalog_version", "selection_metric", "phase_budget_candidates", 
        "labelled_fraction", "readout"
    }
    # Prior route fields cannot masquerade as TMCL trainer settings.
    if set(semantic_profile) - allowed:
        raise ValueError(f"Unknown TMCL profile options: {sorted(set(semantic_profile) - allowed)}")
    profile = deepcopy(dict(semantic_profile))
    # Version-one results and study receipts belong to a different learning method.
    if profile.get("profile_version", VERSION) != VERSION or profile.get("protocol", PROTOCOL) != PROTOCOL:
        raise ValueError("TMCL profile identity changed; create a new study.")
    artifacts = dict(profile.get("artifact_sha256", {}))
    supplied = profile["student_config"]
    # Native YAML inputs bind their original file bytes.
    if isinstance(supplied, (str, Path)):
        config = load_config(_seal_path(supplied, artifacts))
    # Config values are detached before any trial seeds or paths are changed.
    elif isinstance(supplied, Config):
        config = Config(**deepcopy(asdict(supplied)))
    # Serialized coordinator input follows the same typed configuration boundary.
    elif isinstance(supplied, Mapping):
        config = Config(**deepcopy(dict(supplied)))
    # Live models cannot cross a serialized worker boundary.
    else:
        raise TypeError("student_config must be Config, its mapping or a YAML path.")
    settings_input = profile.get("tmcl_settings", {})
    # Standalone TMCL settings YAML is authenticated like the architecture.
    if isinstance(settings_input, (str, Path)):
        with _seal_path(settings_input, artifacts).open("r", encoding="utf-8") as stream:
            settings_input = _safe_load_unique_yaml(stream)
        # A single explicit envelope is accepted for settings-only documents.
        if isinstance(settings_input, Mapping) and set(settings_input) == {"tmcl"}:
            settings_input = settings_input["tmcl"]
    settings = settings_input if isinstance(settings_input, TMCLSettings) else TMCLSettings(**dict(settings_input))
    _validate_settings(settings)
    _native_contract(config)
    # The dispatcher and architecture cannot identify different datasets.
    if config.dataset.name != dataset_name.lower():
        raise ValueError("TMCL HPO dataset does not match the native recipe.")
    for path, expected in artifacts.items():
        # Repeated normalization rechecks all external input artifacts.
        if _digest(Path(path)) != expected:
            raise ValueError(f"TMCL input artifact changed: {path}")
    task_seed = config.continually_learn.seed
    task_seed = config.training.seed if task_seed is None else task_seed
    task_seed = seed if task_seed is None else task_seed
    dataset_seed = config.hpo.get("continual_dataset_seed", task_seed)
    # Split and task seeds must remain exact deterministic protocol identities.
    if type(task_seed) is not int or type(dataset_seed) is not int:
        raise ValueError("TMCL HPO requires explicit integer task and dataset seeds.")
    # Supplied repeated identities cannot silently replace native seed policy.
    if profile.get("task_seed", task_seed) != task_seed or profile.get("dataset_seed", dataset_seed) != dataset_seed:
        raise ValueError("TMCL task or dataset seed differs from the frozen recipe.")
    continual = config.continually_learn
    order, groups = resolve_continual_schedule(
        continual.class_num, continual.class_order, continual.task_groups, 
        available_class_num=10 if dataset_name.lower() == "cifar10" else 100, 
        task_size=continual.task_size, class_order_mode=continual.class_order_mode, 
        task_order_mode=continual.task_order_mode, seed=task_seed
    )
    # Acquisition and retention require at least two disjoint multiclass tasks.
    if len(groups) < 2 or any(len(group) < 2 for group in groups):
        raise ValueError("TMCL HPO requires at least two tasks containing at least two classes each.")
    # Re-normalization must preserve the original dataset label vocabulary.
    if profile.get("class_order", order) != order or profile.get("task_groups", groups) != groups:
        raise ValueError("The sealed TMCL task schedule changed.")
    fraction = profile.get("labelled_fraction", 0.01)
    # The fraction defines a subset size, not a resampled optimization coefficient.
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise ValueError("labelled_fraction must define a nonempty training subset in (0, 1].")
    normalized = {
        "student_config": _portable_value(asdict(config)), "tmcl_settings": asdict(settings), 
        "task_seed": task_seed, "dataset_seed": dataset_seed, "class_order": order, "task_groups": groups, 
        "artifact_sha256": artifacts, "profile_version": VERSION, "protocol": PROTOCOL, 
        "labelled_fraction": float(fraction), "readout": _readout_settings(profile.get("readout")), 
        "selection_metric": profile.get("selection_metric", "final_average_accuracy")
    }
    # Both endpoints use the same measured frozen-readout accuracy matrix.
    if normalized["selection_metric"] not in ("final_average_accuracy", "retention_balanced_accuracy"):
        raise ValueError("Unsupported TMCL validation selection metric.")
    # A catalogue varies only complete architectures under one learning/readout protocol.
    if "recipe_candidates" in profile:
        candidates = profile["recipe_candidates"]
        # Stable nonempty identifiers define a portable categorical distribution.
        if not isinstance(candidates, Mapping) or not candidates or any(
            not isinstance(key, str) or not key for key in candidates
        ):
            raise ValueError("recipe_candidates must map nonempty names to complete architectures.")
        # Recipe catalogues carry their own incompatible method revision.
        if profile.get("recipe_catalog_version", RECIPE_CATALOG_VERSION) != RECIPE_CATALOG_VERSION:
            raise ValueError("TMCL recipe catalogue version changed; create a new study.")
        sealed = {}
        for candidate_id in sorted(candidates):
            candidate = normalize_semantic_profile({
                "student_config": candidates[candidate_id], "tmcl_settings": normalized["tmcl_settings"], 
                "labelled_fraction": normalized["labelled_fraction"], "readout": normalized["readout"]
            }, dataset_name, seed=seed)
            # Model comparison cannot change training cohorts, labels or readout effort.
            if _comparison_protocol(candidate) != _comparison_protocol(normalized):
                raise ValueError(f"TMCL base_recipe {candidate_id!r} changed the shared comparison protocol.")
            artifacts.update(candidate["artifact_sha256"])
            sealed[candidate_id] = candidate["student_config"]
        normalized.update({
            "recipe_candidates": sealed, "recipe_catalog_version": RECIPE_CATALOG_VERSION, 
            "candidate_provenance": json.loads(json.dumps(profile.get("candidate_provenance", {}), allow_nan=False))
        })
    # Provenance without an actual catalogue cannot identify a searched architecture.
    elif "candidate_provenance" in profile or "recipe_catalog_version" in profile:
        raise ValueError("Candidate provenance requires recipe_candidates.")
    # Each budget tier replaces the complete declared tuple of actual TMCL epochs.
    if "phase_budget_candidates" in profile:
        budgets = profile["phase_budget_candidates"]
        # Partial tiers would hide which source supplies the effective update budget.
        if not isinstance(budgets, Mapping) or not budgets:
            raise ValueError("phase_budget_candidates must be a nonempty mapping.")
        normalized["phase_budget_candidates"] = {}
        for name, values in sorted(budgets.items()):
            # Names and complete parameter sets are part of the study's identity.
            if not isinstance(name, str) or not name or not isinstance(values, Mapping) \
            or set(values) != set(PHASE_BUDGET_FIELDS):
                raise ValueError(f"Every TMCL budget must declare exactly {PHASE_BUDGET_FIELDS}.")
            candidate = TMCLSettings(**{**asdict(settings), **dict(values)})
            _validate_settings(candidate)
            normalized["phase_budget_candidates"][name] = {key: getattr(candidate, key) for key in PHASE_BUDGET_FIELDS}
    normalized = _portable_value(normalized)
    digest = _json_digest(normalized)
    # Mappings retain their identity even after JSON serialization or relocation.
    if profile.get("fixed_recipe_sha256", digest) != digest:
        raise ValueError("The sealed TMCL recipe changed.")
    normalized["fixed_recipe_sha256"] = digest
    return normalized


def _choices(field_name: str, overrides: Mapping[str, object], profile: Mapping[str, object]) -> list:
    """Resolve stable complete-recipe and phase-budget categorical domains."""

    catalog = {"base_recipe": "recipe_candidates", "semantic_budget": "phase_budget_candidates"}[field_name]
    choices = list(profile.get(catalog, {}))
    selected = overrides.get(field_name, choices)
    # A categorical override accepts only its named choices envelope.
    if isinstance(selected, Mapping):
        # Numeric distributions cannot be attached to catalogue identifiers.
        if set(selected) != {"choices"}:
            raise ValueError(f"{field_name} accepts only a choices override.")
        selected = selected["choices"]
    selected = list(selected) if isinstance(selected, (list, tuple)) else [selected]
    # Unknown or empty domains cannot be silently discarded.
    if not selected or len(selected) != len(set(selected)) or any(value not in choices for value in selected):
        raise ValueError(f"Unsupported TMCL {field_name} choices: {selected}")
    return selected


def validate_semantic_search(semantic_profile: Mapping[str, object], 
                             search_space_overrides: Mapping[str, object] | None = None) -> None:
    """Reject dimensions absent from the real TMCL optimization protocol."""

    overrides = dict(search_space_overrides or {})
    allowed = set(SEARCH_SPACE)
    for name, catalog in (("base_recipe", "recipe_candidates"), ("semantic_budget", "phase_budget_candidates")):
        # Catalogued interventions have explicit stable categorical domains.
        if catalog in semantic_profile:
            allowed.add(name)
            _choices(name, overrides, semantic_profile)
    # Legacy CE, replay, diffusion-noise and InfoNCE knobs are not TMCL objectives.
    if set(overrides) - allowed:
        raise ValueError(f"Unknown TMCL search dimensions: {sorted(set(overrides) - allowed)}")
    _validate_settings(TMCLSettings(**semantic_profile["tmcl_settings"]))


def baseline_hints(search_space_overrides: Mapping[str, object] | None = None) -> list[dict]:
    """Keep the paired VI control outside the learned-treatment Optuna search."""

    return []


def _sample_settings(trial: Any, profile: Mapping[str, object], overrides: Mapping[str, object]) -> TMCLSettings:
    """Sample real TMCL coefficients while retaining fixed readout and label budgets."""

    from common.hpo.hpo import _TrialView


    suggestions = _TrialView(trial, overrides=overrides)
    values = deepcopy(profile["tmcl_settings"])
    # One categorical draw identifies the full coupled epoch/view/batch budget.
    if "phase_budget_candidates" in profile:
        budget = suggestions.suggest_categorical("semantic_budget", _choices("semantic_budget", overrides, profile))
        values.update(profile["phase_budget_candidates"][budget])
    for name, distribution in SEARCH_SPACE.items():
        values[name] = suggestions.suggest_float(name, **distribution)
    settings = TMCLSettings(**values)
    _validate_settings(settings)
    return settings


def _fixed_projection(config: Config) -> dict:
    """Remove operational paths and schedule syntax, retaining effective model seeds."""

    result = deepcopy(asdict(config))
    result.pop("hpo", None)
    for key in ("seed", "results_path", "project_tag", "tensorboard", "tensorboard_path", "tensorboard_run_name"):
        result["training"].pop(key, None)
    for key in ("seed", "class_order", "task_groups", "class_order_mode", "task_order_mode", "checkpoint_dir"):
        result["continually_learn"].pop(key, None)
    result["model"].pop("show_network_summary", None)
    return _portable_value(result)


def reseed_semantic_config(config: Config, seed: int) -> None:
    """Change training RNGs while preserving split, label-subset and task identities."""

    config.training.seed = seed
    config.continually_learn.seed = seed
    for values in (config.model.kwargs, config.model.wrapper_kwargs):
        # Explicit model seeds follow the independent confirmation initialization.
        if "seed" in values:
            values["seed"] = seed
    # Typed wrapper seeds must not disagree with an explicit trial initialization.
    if config.model.diffusion_classifier.seed is not None:
        config.model.diffusion_classifier.seed = seed
    # Prepared trials retain their own actual TMCL phase seed.
    if "tmcl_settings" in config.hpo:
        config.hpo["tmcl_settings"]["seed"] = seed
    config.hpo["seed"] = seed


def _trial_digest(config: Config) -> str:
    """Bind sampled coefficients while permitting prespecified independent seeds."""

    settings = deepcopy(config.hpo["tmcl_settings"])
    settings.pop("seed", None)
    return _json_digest({
        "protocol": PROTOCOL, "settings": settings, "params": config.hpo["params"], 
        "search_space_overrides": config.hpo["semantic_search_space_overrides"], 
        "fixed_recipe_sha256": config.hpo["semantic_profile"]["fixed_recipe_sha256"]
    })


def build_semantic_config(
    trial: Any, dataset_name: str, epochs: int, results_path: str | Path, 
    semantic_profile: Mapping[str, object], search_space_overrides: Mapping[str, object] | None = None, 
    objective_metrics: object = None, objective_directions: object = None, 
    use_ensemble_accuracy: bool | None = None, ensemble_accuracy_kwargs: Mapping[str, object] | None = None, 
    max_train_samples: int | None = None, max_val_samples: int | None = None, 
    dtype_policy: str | None = None, deterministic_ops: bool | None = None, seed: int = 42
) -> Config:
    """Build one authenticated TMCL candidate in the shared native Config envelope.

    Epochs in the common envelope identify the supplied recipe; only TMCLSettings
    controls actual representation training. The common joint fitter is not used.
    """

    from common.hpo.hpo import _TrialView, _normalize_objective_spec, _tensorboard_name


    profile = normalize_semantic_profile(semantic_profile, dataset_name, seed=seed)
    overrides = dict(search_space_overrides or {})
    validate_semantic_search(profile, overrides)
    selected = profile
    # A complete architecture is selected before constructing any runtime model.
    if "recipe_candidates" in profile:
        name = _TrialView(trial, overrides=overrides).suggest_categorical(
            "base_recipe", _choices("base_recipe", overrides, profile)
        )
        selected = _recipe_profile(profile, name)
    config = Config(**deepcopy(selected["student_config"]))
    explicit = {
        "epochs": (epochs, config.training.epochs), 
        "use_ensemble_accuracy": (use_ensemble_accuracy, config.continually_learn.use_ensemble_accuracy), 
        "ensemble_accuracy_kwargs": (ensemble_accuracy_kwargs, config.continually_learn.ensemble_accuracy_kwargs), 
        "max_train_samples": (max_train_samples, config.dataset.max_train_samples), 
        "max_val_samples": (max_val_samples, config.dataset.max_val_samples), 
        "dtype_policy": (dtype_policy, config.training.dtype_policy), 
        "deterministic_ops": (deterministic_ops, config.training.deterministic_ops)
    }
    for key, pair in explicit.items():
        # Public HPO options cannot silently change the sealed model/data envelope.
        if pair[0] is not None and pair[0] != pair[1]:
            raise ValueError(f"TMCL HPO freezes native {key}; requested {pair[0]!r}, native {pair[1]!r}.")
    settings = replace(_sample_settings(trial, selected, overrides), seed=seed)
    metric = profile["selection_metric"]
    metrics, directions = _normalize_objective_spec(
        "continual", [metric] if objective_metrics is None else objective_metrics, objective_directions, False
    )
    # All completed streams maximize one fixed held-out frozen-readout endpoint.
    if list(metrics) != [metric] or list(directions) != ["maximize"]:
        raise ValueError(f"TMCL HPO requires {metric} with direction maximize.")
    config.continually_learn.class_order = deepcopy(profile["class_order"])
    config.continually_learn.task_groups = deepcopy(profile["task_groups"])
    config.continually_learn.class_order_mode = "fixed"
    config.continually_learn.task_order_mode = "fixed"
    reseed_semantic_config(config, seed=seed)
    root = Path(results_path) / "continual" / "dit_classifier" / dataset_name / PROFILE
    tensorboard_name = _tensorboard_name(trial)
    config.training.results_path = str(root / "runs" / f"trial-{trial.number:04d}")
    config.training.project_tag = f"tmcl-t{trial.number:04d}"
    config.model.show_network_summary = False
    config.hpo.update({
        "search_profile": PROFILE, "profile_version": VERSION, "protocol": PROTOCOL, "study_task": "continual", 
        "study_model": "dit_classifier", "model_family": "dit_classifier", "trial_number": trial.number, 
        "params": deepcopy(dict(trial.params)), "tensorboard_name": tensorboard_name, 
        "objective_metrics": list(metrics), "objective_directions": list(directions), "objective_network": "raw", 
        "use_ensemble_accuracy": False, "ensemble_accuracy_kwargs": {}, "use_distillation": False, 
        "continual_dataset_seed": profile["dataset_seed"], "semantic_profile": profile, 
        "tmcl_settings": asdict(settings), "semantic_search_space_overrides": overrides, 
        "continual_schedule": {
            "class_num": len(profile["class_order"]), "class_order": profile["class_order"], 
            "task_groups": profile["task_groups"], "task_size": config.continually_learn.task_size
        }, 
        "fixed_recipe": {
            "architecture_search": "recipe_candidates" in profile, "continual_search": False, "semantic_search": True, 
            "test_set_used_for_hpo": False, "native_recipe_sha256": profile["fixed_recipe_sha256"], 
            "method": PROTOCOL, "readout": profile["readout"]
        }, 
        "seed": seed, "dtype_policy": config.training.dtype_policy, 
        "deterministic_ops": config.training.deterministic_ops, "semantic_trial_recovery": "restart_whole_trial"
    })
    config.hpo["semantic_trial_sha256"] = _trial_digest(config)
    validate_semantic_config(config, profile)
    return config


def validate_semantic_config(config: Config, semantic_profile: Mapping[str, object] | None = None) -> None:
    """Authenticate the native architecture and exact sampled TMCL trial identity."""

    profile = normalize_semantic_profile(config.hpo.get("semantic_profile"), config.dataset.name)
    # An independent reference supplements the embedded immutable catalogue.
    if semantic_profile is not None:
        supplied = normalize_semantic_profile(semantic_profile, config.dataset.name)
        # A different catalogue cannot authorize an otherwise self-consistent trial.
        if supplied["fixed_recipe_sha256"] != profile["fixed_recipe_sha256"]:
            raise ValueError("TMCL trial uses a different sealed recipe catalogue.")
    selected = profile
    # Catalogue trials bind the complete chosen architecture by name.
    if "recipe_candidates" in profile:
        selected = _recipe_profile(profile, config.hpo.get("params", {}).get("base_recipe"))
        # Search restrictions apply to frozen configs as well as fresh suggestions.
        if config.hpo["params"]["base_recipe"] not in _choices(
            "base_recipe", config.hpo["semantic_search_space_overrides"], profile
        ):
            raise ValueError("TMCL base_recipe is outside its search restriction.")
    reference = Config(**deepcopy(selected["student_config"]))
    reseed_semantic_config(reference, seed=config.training.seed)
    # Only documented paths, display controls and independent seeds may differ.
    if _fixed_projection(config) != _fixed_projection(reference):
        raise ValueError("TMCL trial changed its frozen native architecture or data recipe.")
    # Old study output and ordinary classifier predictions cannot claim this method.
    if config.hpo.get("search_profile") != PROFILE or config.hpo.get("profile_version") != VERSION \
    or config.hpo.get("protocol") != PROTOCOL or config.hpo.get("objective_network") != "raw" \
    or config.hpo.get("objective_metrics") != [profile["selection_metric"]] \
    or config.hpo.get("objective_directions") != ["maximize"]:
        raise ValueError("TMCL trial has incompatible protocol or readout identity.")
    # Training seeds may change, but labelled subsets and task partition must not.
    if config.continually_learn.class_order != profile["class_order"] \
    or config.continually_learn.task_groups != profile["task_groups"] \
    or config.hpo.get("continual_dataset_seed") != profile["dataset_seed"]:
        raise ValueError("TMCL trial changed the sealed task stream or data seed.")
    # A parameter/config mismatch is rejected before any dataset or model allocation.
    if config.hpo.get("semantic_trial_sha256") != _trial_digest(config):
        raise ValueError("TMCL trial settings or parameter evidence changed.")
    settings = TMCLSettings(**config.hpo["tmcl_settings"])
    _validate_settings(settings)
    expected = deepcopy(profile["tmcl_settings"])
    parameters = config.hpo["params"]
    # Coupled epochs are read only from the selected sealed tier.
    if "phase_budget_candidates" in profile:
        budget = parameters.get("semantic_budget")
        # The saved tier must belong to the current search domain.
        if budget not in _choices("semantic_budget", config.hpo["semantic_search_space_overrides"], profile):
            raise ValueError("Unknown or excluded TMCL semantic_budget.")
        expected.update(profile["phase_budget_candidates"][budget])
    for name in SEARCH_SPACE:
        # Every searched value needs its own persisted Optuna evidence.
        if name not in parameters:
            raise ValueError(f"Missing sampled TMCL parameter {name}.")
        expected[name] = parameters[name]
    expected["seed"] = config.training.seed
    # Fixed and sampled settings are reconstructed independently of their digest.
    if asdict(settings) != expected or config.continually_learn.seed != config.training.seed:
        raise ValueError("TMCL trial settings differ from their sampled/fixed parameter evidence.")


def _run_frozen_readout(trainer: object, train_images: object, train_labels: object, 
                        validation_images: object, validation_labels: object, profile: dict, 
                        seed: int) -> dict:
    """Evaluate one immutable representation under the sealed full-label readout."""

    from semantic_consolidation.tmcl_evaluation import knn_evaluate, linear_evaluate


    readout = profile["readout"]
    arguments = (
        trainer.adapter, train_images, train_labels, validation_images, validation_labels, profile["class_order"]
    )
    common = {"task_classes": profile["task_groups"], "feature_batch_size": readout["feature_batch_size"]}
    # A weighted-neighbor probe uses one last-block feature bank and no fitting.
    if readout["method"] == "knn":
        return knn_evaluate(neighbors=readout["neighbors"], temperature=readout["temperature"], *arguments, **common)
    return linear_evaluate(
        epochs=readout["epochs"], batch_size=readout["batch_size"], 
        last_layers=readout["last_layers"], base_learning_rate=readout["base_learning_rate"], 
        verbose=0, seed=seed, *arguments, **common
    )


def run_semantic_trial(config: Config, control_condition: str | None = None) -> dict[str, object]:
    """Train current-only TMCL and evaluate completed boundaries on validation.

    The common factory constructs the native wrapper only. TMCLTrainer owns
    every learning phase. All labelled readouts are delayed until representation
    training is finished, so their RNG consumption cannot change later sessions.
    """

    validate_semantic_config(config)
    # The matched VI baseline is the sole separately authenticated control.
    if control_condition not in (None, "vi_only"):
        raise ValueError("TMCL control_condition must be None or vi_only.")
    import gc

    import numpy as np
    import tensorflow as tf

    from common.config import OptimizerConfig, save_config
    from common.dataloader import _limit_samples, load_cifar10, load_cifar100
    from common.model import get_model
    from common.runtime import configure_runtime, derive_seed
    from semantic_consolidation.tmcl import TMCLTrainer
    from semantic_consolidation.tmcl_state import json_value


    profile = config.hpo["semantic_profile"]
    settings = TMCLSettings(**config.hpo["tmcl_settings"])
    # Controls derive a new treatment without rewriting the sealed learned trial.
    if control_condition == "vi_only":
        settings = replace(settings, mi_weight=0., acquisition_epochs=0, si_weight=0.)
    destination = Path(config.training.results_path)
    checkpoint_root = Path(config.continually_learn.checkpoint_dir) \
        if config.continually_learn.checkpoint_dir is not None else destination / "checkpoints"
    # Each fresh attempt owns its output; old checkpoints never authorize a restart.
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"TMCL trial output is not empty; use a new attempt path: {destination}")
    # Shared HPO metadata may supply a separate, already-created checkpoint directory.
    if checkpoint_root.exists() and any(checkpoint_root.iterdir()):
        raise FileExistsError(f"TMCL checkpoint directory is not empty: {checkpoint_root}")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "tmcl_trial.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "protocol": PROTOCOL, "profile_version": VERSION, 
            "semantic_trial_sha256": config.hpo["semantic_trial_sha256"], 
            "control_condition": control_condition, "settings": asdict(settings)
        }, stream, indent=2, sort_keys=True, allow_nan=False)
    configure_runtime(
        dtype_policy=config.training.dtype_policy, deterministic_ops=config.training.deterministic_ops, 
        seed=config.training.seed
    )
    loader = load_cifar10 if config.dataset.name == "cifar10" else load_cifar100
    arrays = loader(
        indices=None, validation_ratio=config.dataset.validation_ratio, preprocess=None, features_path=None, 
        return_features=False, onehot_labels=False, verbose=0, seed=profile["dataset_seed"]
    )
    train_images, train_labels, validation_images, validation_labels = arrays[:4]
    del arrays
    train_labels = np.asarray(train_labels).reshape(-1).astype("int64")
    validation_labels = np.asarray(validation_labels).reshape(-1).astype("int64")
    selected = np.isin(train_labels, profile["class_order"])
    train_images, train_labels = train_images[selected], train_labels[selected]
    selected = np.isin(validation_labels, profile["class_order"])
    validation_images, validation_labels = validation_images[selected], validation_labels[selected]
    train_images, train_labels = _limit_samples(
        train_images, train_labels, config.dataset.max_train_samples, 
        np.random.default_rng(derive_seed(profile["dataset_seed"], "tmcl_hpo_train_cap"))
    )
    validation_images, validation_labels = _limit_samples(
        validation_images, validation_labels, config.dataset.max_val_samples, 
        np.random.default_rng(derive_seed(profile["dataset_seed"], "tmcl_hpo_validation_cap"))
    )
    readout = profile["readout"]
    # Every offline readout uses the complete declared vocabulary, including future tasks.
    if set(train_labels.tolist()) != set(profile["class_order"]) \
    or set(validation_labels.tolist()) != set(profile["class_order"]):
        raise ValueError("TMCL training and validation arrays must cover every scheduled class.")
    # A capped bank must support the full fixed readout budget before representation learning.
    if (readout["method"] == "linear" and len(train_images) < readout["batch_size"]) \
    or (readout["method"] == "knn" and len(train_images) < readout["neighbors"]):
        raise ValueError("TMCL training rows cannot support the sealed full-batch readout.")
    labelled_indices = {}
    for class_id in profile["class_order"]:
        rows = np.flatnonzero(train_labels == class_id)
        count = max(2, math.ceil(profile["labelled_fraction"] * len(rows)))
        # Sparse acquisition never duplicates rows to hide an undersized class.
        if len(rows) < count:
            raise ValueError(f"TMCL acquisition needs at least two training rows for class {class_id}.")
        rng = np.random.default_rng(derive_seed(profile["dataset_seed"], "tmcl_labelled_class", class_id))
        labelled_indices[class_id] = np.sort(rng.choice(rows, count, replace=False))
    factory = Config(**deepcopy(asdict(config)))
    factory.training.task = "joint"
    factory.hpo.pop("continual_dataset_seed", None)
    # The factory requires compilation, but only TMCLTrainer applies optimization.
    factory.optimizer = OptimizerConfig(initial_learning_rate=0., schedule="constant", name="sgd")
    wrapper = get_model(factory)
    train_images = np.asarray(wrapper.preprocess(train_images), dtype="float32")
    validation_images = np.asarray(wrapper.preprocess(validation_images), dtype="float32")
    trainer = TMCLTrainer(wrapper, profile["task_groups"], settings)
    # Validate feature geometry before spending representation-training budget.
    trainer.adapter.readout_spec(profile["readout"]["last_layers"] if profile["readout"]["method"] == "linear" else 1)
    save_config(config, destination / "config.yaml")
    checkpoints = []
    for classes in profile["task_groups"]:
        rows = np.flatnonzero(np.isin(train_labels, classes))
        labelled = np.concatenate([labelled_indices[class_id] for class_id in classes])
        trainer.run_session(train_images[rows], train_images[labelled], train_labels[labelled], verbose=0)
        checkpoints.append(str(trainer.save(checkpoint_root)))
    records = deepcopy(trainer.records)
    del trainer, wrapper
    tf.keras.backend.clear_session()
    gc.collect()
    readouts = []
    matrix = []
    for checkpoint in checkpoints:
        wrapper = get_model(factory)
        trainer = TMCLTrainer(wrapper, profile["task_groups"], settings)
        trainer.restore(checkpoint)
        result = _run_frozen_readout(
            trainer, train_images, train_labels, validation_images, validation_labels, profile, 
            seed=derive_seed(config.training.seed, "tmcl_hpo_readout", len(readouts))
        )
        row = [task["accuracy"] for task in result["metrics"]["tasks"]]
        # Missing validation classes cannot become a fabricated task accuracy.
        if any(value is None or not math.isfinite(value) for value in row):
            raise ValueError("TMCL validation readout requires every scheduled task.")
        matrix.append(row)
        readouts.append(result)
        del trainer, wrapper
        tf.keras.backend.clear_session()
        gc.collect()
    final = matrix[-1]
    old_accuracy = float(np.mean(final[:-1]))
    new_accuracy = float(final[-1])
    harmonic = 2. * old_accuracy * new_accuracy / (old_accuracy + new_accuracy) if old_accuracy + new_accuracy else 0.
    metrics = {
        "final_average_accuracy": float(np.mean(final)), 
        "final_old_task_accuracy": old_accuracy, "final_new_task_accuracy": new_accuracy, 
        "retention_balanced_accuracy": harmonic
    }
    evidence = {
        "protocol": PROTOCOL, "profile_version": VERSION, "readout": profile["readout"], 
        "evaluation_source": "held_out_training_validation", "official_test_evaluated": False, 
        "readout_training_labels": "all_selected_training_classes_only_after_representation_training", 
        "representation_image_replay": False, "representation_joint_training": False, 
        "settings": asdict(settings), "control_condition": control_condition, "sessions": records, 
        "checkpoints": checkpoints, "validation_accuracy_matrix": matrix, "readouts": readouts, 
        "labelled_fraction": profile["labelled_fraction"], 
        "labelled_rows_by_class": {str(key): value.tolist() for key, value in labelled_indices.items()}, 
        "dataset_seed": profile["dataset_seed"], "task_seed": profile["task_seed"], 
        "validation_continual_metrics": metrics, "semantic_trial_sha256": config.hpo["semantic_trial_sha256"]
    }
    (destination / "tmcl_hpo_metrics.json").write_text(
        json.dumps(json_value(evidence), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "protocol": PROTOCOL, "profile_version": VERSION, "readout": profile["readout"], 
        "history": {"tmcl_sessions": records}, 
        "evaluations": {"validation_continual_metrics": metrics}, 
        "model": {"continual_details": {"validation_accuracy_matrix": matrix}}, 
        "results_path": str(destination), "tmcl": evidence
    }

