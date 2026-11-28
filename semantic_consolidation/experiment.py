"""Single-config TMCL execution and atomic post-task hybrid state ownership."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from semantic_consolidation.experiment_config import TMCLExperimentConfig


def _options(value: TMCLExperimentConfig | Mapping[str, object]) -> TMCLExperimentConfig:
    """Normalize the public experiment section at its owning boundary."""

    return TMCLExperimentConfig(**(asdict(value) if isinstance(value, TMCLExperimentConfig) else value))


def _model_options(config: object) -> tuple[dict, dict]:
    """Resolve the same generic-versus-typed precedence as the native factory."""

    model = config.model
    raw = deepcopy(model.kwargs) if model.kwargs else asdict(model.dit_classifier)
    # The typed factory derives image geometry from CIFAR instead of its MNIST defaults.
    if not model.kwargs and config.dataset.name in ("cifar10", "cifar100"):
        raw.update({"image_size": 32, "channels": 3})
    wrapper_name = model.wrapper_name or "diffusion_classifier"
    wrapper = deepcopy(model.wrapper_kwargs) if model.wrapper_kwargs else asdict(getattr(model, wrapper_name))
    return raw, wrapper


def validate_experiment_config(config: object) -> None:
    """Fail before execution when an enabled TMCL route has incompatible geometry.

    Ordinary coefficients remain in the configuration when standalone is selected,
    but that method does not execute replay, denoising, classifier CE or KD fits.
    Hybrid retains those ordinary objectives and adds a separate TMCL session.
    """

    options = _options(config.semantic_consolidation)
    # Disabled configuration must leave every ordinary experiment family unchanged.
    if not options.enabled:
        return
    from common.config import resolve_continual_schedule
    from common.runtime import effective_seed


    model = config.model
    selected = model.name or ("dit_classifier" if model.with_classifier else "diffusion_transformer")
    # Only the audited native classifier network exposes the internal modulation sites.
    if selected != "dit_classifier" or model.wrapper_name not in (
        None, "diffusion_classifier", "diffusion_classifier_v2"
    ):
        raise ValueError("TMCL requires model.name=dit_classifier and a V1 or V2 classifier wrapper.")
    raw, wrapper = _model_options(config)
    # Both modes require the same current-only class-incremental session contract.
    if str(config.training.task).lower() != "continual":
        raise ValueError("Enabled semantic consolidation requires training.task=continual.")
    # Images must reach the wrapper once in raw RGB coordinates.
    if config.dataset.name not in ("cifar10", "cifar100") or config.dataset.return_features \
    or config.dataset.pad != 0 or config.dataset.preprocess not in (None, "", "none") \
    or config.dataset.onehot_labels:
        raise ValueError("TMCL experiments require sparse raw unpadded CIFAR RGB images.")
    # Native feature and optimizer semantics were qualified in float32 with null CFG.
    if config.training.dtype_policy != "float32" or not raw.get("use_cfg", True) \
    or raw.get("image_size", 32) != 32 or raw.get("channels", 3) != 3:
        raise ValueError("TMCL requires float32 and native CFG null conditioning.")
    # Updating only raw representations must not leave an independently evaluated EMA stale.
    if wrapper.get("use_ema", True) or wrapper.get("test_network_name", "ema") != "raw":
        raise ValueError("TMCL requires use_ema=false and test_network_name=raw.")
    # Augmentation converts model coordinates back to pixels and cannot infer a missing transform.
    if wrapper.get("preprocess_type", "standardize") not in ("standardize", "min-max"):
        raise ValueError("TMCL requires wrapper preprocess_type=standardize or min-max.")
    # Fixed geometry preserves modulation coordinates and representation optimizer ownership.
    if config.training.fit_method != "fit" or raw.get("add_kl", False) \
    or any((raw.get(prefix + "reshaper_kwargs") or {}).get("add_kl", False) for prefix in ("", "clf_")):
        raise ValueError("TMCL requires a fixed native topology without variational reshapers or progressive fitting.")
    # An explicit seed authenticates phase sampling and sparse-label selection.
    if effective_seed(config) is None:
        raise ValueError("TMCL experiments require training.seed or continually_learn.seed.")
    # Only completed ordinary-plus-semantic task boundaries are restartable.
    if any(config.training.fit_kwargs.get(key) for key in (
        "checkpoint_interval_batches", "checkpoint_interval_seconds", "fit_checkpoint"
    )):
        raise ValueError("TMCL supports completed task checkpoints, not within-task fit-progress recovery.")
    # Hybrid is meaningful only when the ordinary learner trains the same attached DiT.
    if options.method == "hybrid" and not config.continually_learn.use_generative_model_classifier:
        raise ValueError("Hybrid TMCL requires continually_learn.use_generative_model_classifier=true.")
    continual = config.continually_learn
    # Standalone evaluation explicitly separates validation selection from final test scoring.
    if options.method == "standalone" and (continual.experiment_phase not in ("development", "final")
            or config.dataset.validation_source != "split" or not config.training.use_valset
            or config.dataset.validation_ratio <= 0):
        raise ValueError("Standalone TMCL requires split validation, use_valset=true and experiment_phase=development or final.")
    settings = options.resolved_settings(effective_seed(config))
    _, groups = resolve_continual_schedule(
        continual.class_num, continual.class_order, continual.task_groups, 
        available_class_num=10 if config.dataset.name == "cifar10" else 100, 
        task_size=continual.task_size, class_order_mode=continual.class_order_mode, 
        task_order_mode=continual.task_order_mode, seed=effective_seed(config)
    )
    # OPL needs both within-class positives and another newly introduced class.
    if settings.mi_weight != 0 and settings.acquisition_epochs and any(len(group) < 2 for group in groups):
        raise ValueError("TMCL acquisition requires at least two classes in each task group.")
    trajectories = [settings.pretrain_epochs + settings.consolidation_epochs]
    # Every later session has its own consolidation-only learning-rate trajectory.
    if len(groups) > 1:
        trajectories.append(settings.consolidation_epochs)
    # Disabled MI has no acquisition schedule despite a retained budget value.
    if settings.mi_weight != 0:
        trajectories.append(settings.acquisition_epochs)
    # Each executed cosine schedule needs a nonempty interval after warmup.
    if any(0 < epochs <= settings.warmup_epochs for epochs in trajectories):
        raise ValueError("Executed TMCL phase trajectories must be longer than warmup_epochs.")


def _labelled_rows(labels: np.ndarray, classes: list[int], fraction: float, seed: int) -> np.ndarray:
    """Choose distinct per-class acquisition rows independently of training RNG use."""

    from common.runtime import derive_seed


    selected = []
    for class_id in classes:
        rows = np.flatnonzero(labels == class_id)
        count = max(2, math.ceil(fraction * len(rows)))
        # Label acquisition cannot invent duplicate rows or exceed available labels.
        if count > len(rows):
            raise ValueError(f"TMCL class {class_id} needs at least {count} distinct labelled rows; found {len(rows)}.")
        rng = np.random.default_rng(derive_seed(seed, "tmcl_experiment_labels", class_id))
        selected.append(np.sort(rng.choice(rows, count, replace=False)))
    return np.concatenate(selected)


class HybridTMCL:
    """Own persistent TMCL state alongside the ordinary fixed-vocabulary wrapper.

    Ordinary optimizer objects and their moments are not touched. All semantic
    tensors join the learner's atomic task checkpoint; this helper publishes no
    second checkpoint. The ordinary wrapper owns the shared raw network once.
    """

    def __init__(self, wrapper: object, task_groups: list[list[int]], 
                 config: TMCLExperimentConfig | Mapping[str, object], 
                 dataset_seed: int | None = None, seed: int = 0) -> None:
        """Bind fixed internal class IDs and independently owned phase optimizers."""

        from semantic_consolidation.tmcl import TMCLTrainer


        self.options = _options(config)
        # Direct helper construction must select the same explicit hybrid method as the CLI.
        if not self.options.enabled or self.options.method != "hybrid":
            raise ValueError("HybridTMCL requires enabled semantic consolidation with method=hybrid.")
        # Semantic updates own raw float32 weights; an untouched EMA would be a different result.
        if wrapper.use_ema or wrapper.test_network_name != "raw" or wrapper.network.dtype_policy.name != "float32":
            raise ValueError("HybridTMCL requires float32, use_ema=false and test_network_name=raw.")
        # Direct callers must provide the same reversible pixel transform as YAML experiments.
        if wrapper.preprocess_type not in ("standardize", "min-max"):
            raise ValueError("HybridTMCL requires preprocess_type=standardize or min-max.")
        self.dataset_seed = self.options.dataset_seed if self.options.dataset_seed is not None else (
            dataset_seed if dataset_seed is not None else seed
        )
        self.trainer = TMCLTrainer(wrapper, task_groups, self.options.resolved_settings(seed))
        self.network = wrapper.network
        # Class expansion would replace native variables underneath the modulation hooks.
        if self.network.dynamic_num_classes or self.network.num_classes != sum(map(len, task_groups)):
            raise ValueError("Hybrid TMCL requires one fixed network sized to the complete task vocabulary.")
        # Acquisition cannot use a future task as the negative cohort for a singleton task.
        if self.trainer.settings.mi_weight != 0 and self.trainer.settings.acquisition_epochs \
        and any(len(group) < 2 for group in task_groups):
            raise ValueError("Hybrid TMCL acquisition requires at least two classes per task.")
        self._pending_state: dict | None = None

    def run_session(self, task_index: int, current_images: np.ndarray, current_labels: np.ndarray, 
                    preprocessed: bool = False, verbose: int | str = 0) -> dict:
        """Run one current-only semantic session after the ordinary task fit."""

        # The post-task hook may neither skip nor repeat a semantic session.
        if task_index != len(self.trainer.records) or self._pending_state is not None:
            raise ValueError("Hybrid TMCL task index differs from its completed semantic sessions.")
        # Even same-shaped rebuilt models cannot reuse optimizer variable identity.
        if self.trainer.adapter.wrapper.network is not self.network:
            raise ValueError("Hybrid TMCL cannot continue after native network replacement.")
        labels = np.asarray(current_labels)
        classes = self.trainer.task_classes[task_index]
        # Inputs are real new-class rows; replay/cumulative pools violate this phase's protocol.
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) \
        or len(labels) != len(current_images) or set(labels.tolist()) != set(classes):
            raise ValueError("Hybrid TMCL requires aligned integer labels containing exactly the current task classes.")
        rows = _labelled_rows(labels, classes, self.options.labelled_fraction, self.dataset_seed) \
            if self.trainer.settings.mi_weight != 0 and self.trainer.settings.acquisition_epochs else np.arange(len(labels))
        images = np.asarray(current_images if preprocessed else self.trainer.adapter.wrapper.preprocess(current_images), dtype="float32")
        record = self.trainer.run_session(images, images[rows], labels[rows], verbose=verbose)
        record["experiment_method"] = "post_task_joint_tmcl_hybrid"
        record["labelled_row_indices"] = rows.tolist()
        record["ordinary_optimizer_policy"] = "unchanged"
        record["representation_optimizer_policy"] = "persistent_across_tasks"
        return record

    def checkpoint_state(self) -> dict:
        """Describe completed semantic state for the common atomic checkpoint."""

        trainer = self.trainer
        # A failed partial semantic session is not a completed ordinary-plus-TMCL task.
        if trainer._in_progress or self._pending_state is not None:
            raise RuntimeError("Cannot checkpoint an incomplete hybrid TMCL session.")
        return {"version": 1, "identity": trainer.identity, "dataset_seed": self.dataset_seed, 
                "options": asdict(self.options), "records": deepcopy(trainer.records), 
                "bank": trainer.adapter.bank.snapshot(), "feature_dim": trainer.feature_dim, 
                "has_heads": trainer.heads is not None, "has_previous": trainer.previous is not None}

    def checkpoint_trackables(self) -> dict[str, object]:
        """Return semantic tensors; the ordinary wrapper already owns the raw network."""

        return {"semantic_" + key: value for key, value in self.trainer._trackables().items()
                if key != "network" and value is not None}

    def prepare_restore(self, state: dict) -> None:
        """Validate identity and allocate semantic tensors before common restoration."""

        from semantic_consolidation.tmcl_phases import build_tmcl_heads


        trainer = self.trainer
        # Restoring into live state would silently merge two experiment histories.
        if trainer.records or trainer._in_progress or self._pending_state is not None:
            raise RuntimeError("Restore hybrid TMCL into a fresh helper.")
        # All method, label-cohort and native-source choices identify the same experiment.
        if state.get("version") != 1 or state.get("identity") != trainer.identity \
        or state.get("dataset_seed") != self.dataset_seed or state.get("options") != asdict(self.options):
            raise ValueError("Hybrid TMCL checkpoint identity differs from this experiment.")
        records = state.get("records")
        # A contiguous history must identify precisely the same ordered task schedule.
        if not isinstance(records, list) or len(records) > len(trainer.task_classes) \
        or any(record.get("session") != index + 1 or record.get("new_classes") != trainer.task_classes[index]
               for index, record in enumerate(records)):
            raise ValueError("Hybrid TMCL checkpoint has an invalid session history.")
        trainer._in_progress = True
        trainer.adapter.bank.restore(state["bank"])
        trainer.feature_dim = state["feature_dim"]
        # Head and Adam variables must exist before the common tensor graph is restored.
        if state["has_heads"]:
            trainer.heads = build_tmcl_heads(trainer.feature_dim, trainer.settings, seed=trainer.settings.seed)
            trainer._build_representation_optimizer()
        # SI owns an independent preceding representation and projector.
        if state["has_previous"]:
            trainer.previous = trainer._snapshot_previous()
        self._pending_state = deepcopy(state)

    def finish_restore(self, state: dict) -> None:
        """Commit Python session history only after the common tensor restore succeeds."""

        from common.recovery import fingerprint_state


        # The completion payload must be the exact payload used to allocate variables.
        if self._pending_state is None or fingerprint_state(state) != fingerprint_state(self._pending_state):
            raise ValueError("Hybrid TMCL restore completion does not match its prepared state.")
        self.trainer.records = deepcopy(state["records"])
        self.trainer._in_progress = False
        self._pending_state = None


def _array_identity(value: np.ndarray) -> dict:
    """Authenticate exact input bytes without embedding datasets in JSON."""

    array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype), 
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def _runtime_identity(config: object, task_count: int) -> dict:
    """Bind effective runtime and every probe seed independently of model/phase seeds."""

    from common.runtime import derive_seed, effective_seed


    seed = effective_seed(config)
    return {"seed": seed, "deterministic_ops": bool(config.training.deterministic_ops), 
            "dtype_policy": config.training.dtype_policy, 
            "readout_seeds": [derive_seed(seed, "tmcl_readout", index) for index in range(task_count)]}


def run_experiment(config: object) -> dict[str, object]:
    """Run standalone current-only TMCL and frozen boundary readouts from one Config."""

    from common.config import Config, OptimizerConfig, resolve_continual_schedule, save_config
    from common.dataloader import get_dataset_spec, load_cifar10, load_cifar100
    from common.learner import _limit_samples
    from common.model import get_model
    from common.recovery import find_latest_task_checkpoint, fingerprint_state
    from common.result_directory import reserve_result_directory
    from common.runtime import configure_runtime, derive_seed, effective_seed
    from semantic_consolidation.tmcl import TMCLTrainer
    from semantic_consolidation.tmcl_evaluation import knn_evaluate, linear_evaluate
    from semantic_consolidation.tmcl_state import json_value
    import tensorflow as tf


    validate_experiment_config(config)
    options = _options(config.semantic_consolidation)
    # A direct caller must not reinterpret a disabled or hybrid run as standalone.
    if not options.enabled or options.method != "standalone":
        raise ValueError("run_experiment requires enabled standalone semantic consolidation.")
    seed = effective_seed(config)
    dataset_seed = options.dataset_seed if options.dataset_seed is not None else seed
    settings = options.resolved_settings(seed)
    continual = config.continually_learn
    available, _, _ = get_dataset_spec(config.dataset.name)
    class_order, original_groups = resolve_continual_schedule(
        continual.class_num, continual.class_order, continual.task_groups, available_class_num=available, 
        task_size=continual.task_size, class_order_mode=continual.class_order_mode, 
        task_order_mode=continual.task_order_mode, seed=seed
    )
    positions = {label: index for index, label in enumerate(class_order)}
    groups = [[positions[label] for label in group] for group in original_groups]
    # Sparse OPL requires positive and negative current classes in every executed acquisition.
    if settings.mi_weight != 0 and settings.acquisition_epochs and any(len(group) < 2 for group in groups):
        raise ValueError("TMCL acquisition requires at least two classes in each task group.")
    configure_runtime(dtype_policy="float32", deterministic_ops=config.training.deterministic_ops, seed=seed)
    loader = load_cifar10 if config.dataset.name == "cifar10" else load_cifar100
    arrays = loader(indices=None, validation_ratio=config.dataset.validation_ratio, preprocess=None, 
                    return_features=False, onehot_labels=False, verbose=0, seed=dataset_seed)
    final = continual.experiment_phase == "final"
    # Development must not fall through to official-test feedback.
    if continual.experiment_phase not in ("development", "final"):
        raise ValueError("Standalone TMCL requires experiment_phase=development or final.")
    train_x, train_y = arrays[:2]
    eval_x, eval_y = arrays[4:] if final else arrays[2:4]
    del arrays
    # Frozen evaluation requires an explicit nonempty selected endpoint.
    if eval_x is None or not len(eval_x):
        raise ValueError("Standalone TMCL requires a nonempty configured evaluation split.")

    def select(images: np.ndarray, labels: np.ndarray, cap: int | None, stream: str) -> tuple[np.ndarray, np.ndarray]:
        """Select scheduled classes, preserve sparse IDs and cap rows reproducibly."""

        ids = np.asarray(labels).reshape(-1)
        rows = np.isin(ids, class_order)
        images, ids = _limit_samples(np.asarray(images)[rows], ids[rows], cap, 
                                    np.random.default_rng(derive_seed(dataset_seed, stream)))
        return images, np.asarray([positions[int(label)] for label in ids], dtype="int64")

    train_x, train_y = select(train_x, train_y, config.dataset.max_train_samples, "tmcl_train_cap")
    eval_x, eval_y = select(eval_x, eval_y, None if final else config.dataset.max_val_samples, "tmcl_eval_cap")
    classes = list(range(len(class_order)))
    # Missing classes invalidate the full-vocabulary probe before model fitting.
    if set(train_y.tolist()) != set(classes) or set(eval_y.tolist()) != set(classes):
        raise ValueError("TMCL training and evaluation splits must cover all scheduled classes.")
    readout = options.readout
    # Linear drop-remainder and kNN neighbor counts need a sufficiently large feature bank.
    if len(train_x) < (readout.batch_size if readout.method == "linear" else readout.neighbors):
        raise ValueError("TMCL training bank is smaller than the configured frozen readout batch/neighborhood.")
    labelled = {index: _labelled_rows(train_y, group, options.labelled_fraction, dataset_seed)
                if settings.mi_weight != 0 and settings.acquisition_epochs else np.flatnonzero(np.isin(train_y, group))
                for index, group in enumerate(groups)}
    factory = Config(**deepcopy(asdict(config)))
    factory.semantic_consolidation.enabled = False
    factory.training.task = "joint"
    factory.optimizer = OptimizerConfig(initial_learning_rate=0., schedule="constant", name="sgd")
    factory.model.name = "dit_classifier"
    raw, wrapper_options = _model_options(config)
    raw.update({"num_classes": len(classes), "image_size": 32, "channels": 3, "build": True})
    wrapper_options.update({"noise_distil_loss_coef": 0., "clf_distil_loss_coef": 0., "trainable_teacher": False})
    factory.model.kwargs = raw
    factory.model.wrapper_kwargs = wrapper_options
    wrapper = get_model(factory)
    trainer = TMCLTrainer(wrapper, groups, settings)
    trainer.adapter.readout_spec(readout.last_layers if readout.method == "linear" else 1)
    manifest = {
        "method": "standalone_tmcl", "trainer_identity": trainer.identity, "class_order": class_order, 
        "task_groups": original_groups, "dataset_seed": dataset_seed, "settings": asdict(settings), 
        "runtime": _runtime_identity(config, len(groups)), 
        "readout": asdict(readout), "evaluation_source": "official_test" if final else "held_out_training_validation", 
        "labelled_rows": {str(index): rows.tolist() for index, rows in labelled.items()}, 
        "data": {key: _array_identity(value) for key, value in (
            ("train_images", train_x), ("train_labels", train_y), ("eval_images", eval_x), ("eval_labels", eval_y)
        )}
    }
    resume = find_latest_task_checkpoint(continual.resume_from) if continual.resume_from is not None else None
    # A resumed run must authenticate the exact data/label/readout experiment before restoring.
    if resume is not None:
        checkpoint_root = resume.parent
        previous_manifest = json.loads((checkpoint_root / "experiment.json").read_text(encoding="utf-8"))
        # A boundary may be resumed only under the exact original experiment identity.
        if fingerprint_state(previous_manifest) != fingerprint_state(manifest):
            raise ValueError("Standalone TMCL resume changed its data, schedule, source or evaluation protocol.")
        trainer.restore(resume)
        existing = sorted(checkpoint_root.glob("task-[0-9][0-9][0-9][0-9]"))
        # Resuming an older or occupied partial sequence must fail before repeating training.
        if len(existing) != len(trainer.records) or existing[-1] != resume:
            raise ValueError("Resume standalone TMCL from the latest complete checkpoint in an unambiguous sequence.")
        destination = reserve_result_directory(config.training.results_path, "tmcl-resume")
    # New experiments reserve distinct output and checkpoint ownership.
    else:
        destination = reserve_result_directory(config.training.results_path, "tmcl")
        checkpoint_root = Path(continual.checkpoint_dir) if continual.checkpoint_dir is not None else destination / "checkpoints"
        # A caller-selected checkpoint root must not overwrite any earlier experiment.
        if checkpoint_root.exists() and any(checkpoint_root.iterdir()):
            raise FileExistsError("Standalone TMCL checkpoint directory must be empty for a new experiment.")
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        (checkpoint_root / "experiment.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    config.training.results_path = str(destination)
    continual.class_order, continual.task_groups = class_order, original_groups
    continual.class_num = len(class_order)
    continual.class_order_mode = continual.task_order_mode = "fixed"
    continual.checkpoint_dir = str(checkpoint_root)
    save_config(config, destination / "config.yaml")
    train_x = np.asarray(wrapper.preprocess(train_x), dtype="float32")
    eval_x = np.asarray(wrapper.preprocess(eval_x), dtype="float32")
    for index in range(len(trainer.records), len(groups)):
        current = np.flatnonzero(np.isin(train_y, groups[index]))
        trainer.run_session(train_x[current], train_x[labelled[index]], train_y[labelled[index]], verbose=config.training.verbose)
        trainer.save(checkpoint_root)
    records = deepcopy(trainer.records)
    checkpoints = sorted(checkpoint_root.glob("task-[0-9][0-9][0-9][0-9]"))
    del trainer, wrapper
    tf.keras.backend.clear_session()
    gc.collect()
    readouts = []
    for index, checkpoint in enumerate(checkpoints):
        wrapper = get_model(factory)
        trainer = TMCLTrainer(wrapper, groups, settings)
        trainer.restore(checkpoint)
        common = {"task_classes": groups, "feature_batch_size": readout.feature_batch_size}
        # Each estimator has its own declared hyperparameters and finite frozen feature endpoint.
        if readout.method == "linear":
            result = linear_evaluate(
                trainer.adapter, train_x, train_y, eval_x, eval_y, classes, 
                epochs=readout.epochs, batch_size=readout.batch_size, last_layers=readout.last_layers, 
                base_learning_rate=readout.base_learning_rate, verbose=config.training.verbose, 
                seed=manifest["runtime"]["readout_seeds"][index], **common
            )
        # kNN does not fit a trainable readout head.
        else:
            result = knn_evaluate(trainer.adapter, train_x, train_y, eval_x, eval_y, classes, 
                                  neighbors=readout.neighbors, temperature=readout.temperature, **common)
        readouts.append(result)
        del trainer, wrapper
        tf.keras.backend.clear_session()
        gc.collect()
    matrix = [[task["accuracy"] for task in result["metrics"]["tasks"]] for result in readouts]
    # A completed run has one separately evaluated boundary for every task.
    if len(matrix) != len(groups):
        raise ValueError("Standalone TMCL checkpoint sequence is incomplete.")
    evidence = {"method": "standalone_tmcl", "sessions": records, "readouts": readouts, 
                "accuracy_matrix": matrix, "checkpoint_paths": [str(path) for path in checkpoints], 
                "class_order": class_order, "task_classes": original_groups, 
                "accuracies": [float(np.mean(row[:index + 1])) for index, row in enumerate(matrix)], 
                "official_test_evaluated": final, "ordinary_joint_fitting_executed": False, 
                "representation_image_replay": False, "manifest": manifest}
    (destination / "tmcl_results.json").write_text(json.dumps(json_value(evidence), indent=2, allow_nan=False), encoding="utf-8")
    return {"model": {"continual_details": evidence}, "history": {"tmcl_sessions": records}, 
            "evaluations": {"tmcl": evidence}, "results_path": str(destination)}
