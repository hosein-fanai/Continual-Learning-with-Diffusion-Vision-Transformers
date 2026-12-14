"""Single-config TMCL execution and atomic post-task hybrid state ownership."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    """Normalize the public experiment section at its owning boundary.

    The value can be a TMCLExperimentConfig or a mapping of its named fields.
    """

    return TMCLExperimentConfig(**(asdict(value) if isinstance(value, TMCLExperimentConfig) else value))


def _model_options(config: object) -> tuple[dict, dict]:
    """Resolve the same generic-versus-typed precedence as the native factory.

    Return independent native and wrapper keyword dictionaries resolved from config.model.
    """

    model = config.model
    raw = deepcopy(model.kwargs) if model.kwargs else asdict(model.dit_classifier)
    # The typed factory derives image geometry from CIFAR instead of its MNIST defaults.
    if not model.kwargs and config.dataset.name in ("cifar10", "cifar100"):
        raw.update({"image_size": 32, "channels": 3})
    wrapper_name = model.wrapper_name or "diffusion_classifier"
    wrapper = deepcopy(model.wrapper_kwargs) if model.wrapper_kwargs else asdict(getattr(model, wrapper_name))
    return raw, wrapper


def _native_images(images: np.ndarray, network: object) -> np.ndarray:
    """Add MNIST's omitted channel axis and check the constructed network geometry.

    The images must match the network's native NHWC geometry. A mismatch after adding the
    native MNIST channel raises ValueError.
    """

    from semantic_consolidation.augmentation import native_image_shape


    images = np.asarray(images)
    shape = native_image_shape(network)
    # The MNIST loader intentionally returns NHW; this is the only implicit shape conversion.
    if shape == (28, 28, 1) and images.ndim == 3:
        images = images[..., None]
    # Do not reshape mismatched datasets or silently pad/resize native image coordinates.
    if images.ndim != 4 or images.shape[1:] != shape:
        raise ValueError("Semantic images must match the native network geometry.")
    return images


def _validate_semantic_network(network_name: str, use_ema: bool) -> None:
    """Require EMA tracking when semantic training selects the EMA weights.

    Selecting network_name='ema' with use_ema=False raises ValueError.
    """

    # An untracked EMA has no parameters for semantic training.
    if network_name == "ema" and not use_ema:
        raise ValueError("Semantic network_name=ema requires use_ema=true.")


def validate_experiment_config(config: object) -> None:
    """Validate a shared Config before starting a semantic continual experiment.

    If config disables semantic consolidation, return immediately. Enabled runs require
    raw sparse MNIST or CIFAR data, a compatible float32 DiT classifier with
    CFG, a seed, and schedules with a decay interval after warmup. Standalone
    runs use frozen readouts and can opt into pretrained replay and the primary
    joint loss during consolidation. Hybrid methods use the ordinary learner.
    Incompatible dataset, model, phase or checkpoint choices raise ValueError.
    """

    options = _options(config.semantic_consolidation)
    # Disabled configuration must leave every ordinary experiment family unchanged.
    if not options.enabled:
        return
    from common.config import resolve_continual_schedule
    from common.dataloader import get_dataset_spec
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
    # Images must reach the wrapper once in their supported native dataset coordinates.
    if config.dataset.name not in ("mnist", "cifar10", "cifar100") or config.dataset.return_features \
    or config.dataset.pad != 0 or config.dataset.preprocess not in (None, "", "none") \
    or config.dataset.onehot_labels:
        raise ValueError("TMCL experiments require sparse raw unpadded MNIST or CIFAR images.")
    available, image_shape, _ = get_dataset_spec(config.dataset.name)
    # Native feature and optimizer semantics were qualified in float32 with null CFG.
    if config.training.dtype_policy != "float32" or not raw.get("use_cfg", True) \
    or raw.get("image_size", image_shape[0]) != image_shape[0] or raw.get("channels", image_shape[-1]) != image_shape[-1]:
        raise ValueError("TMCL requires float32, native dataset geometry and CFG null conditioning.")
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
    if options.method in ("hybrid", "hybrid_v2") and not config.continually_learn.use_generative_model_classifier:
        raise ValueError("Hybrid TMCL requires continually_learn.use_generative_model_classifier=true.")
    continual = config.continually_learn
    # Keep held-out training rows separate from official test data in all three modes.
    if options.method == "standalone" and (continual.experiment_phase not in ("development", "legacy", "final")
            or config.dataset.validation_source != "split" or not config.training.use_valset
            or config.dataset.validation_ratio <= 0):
        raise ValueError("Standalone TMCL requires split validation, use_valset=true and experiment_phase=development, legacy or final.")
    settings = options.resolved_settings(
        effective_seed(config), test_network_name=wrapper.get("test_network_name", "ema"), use_ema=wrapper.get("use_ema", True)
    )
    _validate_semantic_network(settings.network_name, wrapper.get("use_ema", True))
    # Standalone does not learn a generator from its representation-only phases.
    if options.method == "standalone" and settings.consolidation_use_generated_replay \
    and not options.pretrained_generator_config:
        raise ValueError("Standalone generated consolidation requires pretrained_generator_config.")
    # Only hybrid has the ordinary joint-fit boundary selected by this switch.
    if options.method == "standalone" and options.replay_generation_timing != "after_joint_training":
        raise ValueError("replay_generation_timing selects hybrid boundaries; standalone samples its pretrained generator before consolidation.")
    _, groups = resolve_continual_schedule(
        continual.class_num, continual.class_order, continual.task_groups, 
        available_class_num=available, 
        task_size=continual.task_size, class_order_mode=continual.class_order_mode, 
        task_order_mode=continual.task_order_mode, seed=effective_seed(config)
    )
    # A standalone session limit applies only to representation fitting.
    if options.method == "standalone" and continual.max_tasks is not None:
        # A prefix must select at least one of the declared task boundaries.
        if type(continual.max_tasks) is not int or not 1 <= continual.max_tasks <= len(groups):
            raise ValueError("max_tasks must select between one and all scheduled tasks.")
        groups = groups[:continual.max_tasks]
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
    """Choose distinct per-class acquisition rows independently of training RNG use.

    The labels vector contains current class IDs. For each ID in classes, draw max(2,
    ceil(fraction * available_rows)) rows without replacement using seed. Insufficient
    distinct rows raise ValueError.
    """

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
    """Own persistent TMCL state alongside the ordinary classifier wrapper.

    Ordinary optimizer objects and their moments are not touched. All semantic
    tensors join the learner's atomic task checkpoint; this helper publishes no
    second checkpoint. The ordinary wrapper owns its raw and optional EMA networks.
    """

    def __init__(self, wrapper: object, task_groups: list[list[int]], 
                 config: TMCLExperimentConfig | Mapping[str, object], 
                 dataset_seed: int | None = None, seed: int = 0) -> None:
        """Bind the schedule and independently owned semantic optimizers.

        The wrapper owns the built native classifier. task_groups gives the complete
        ordered schedule. config must enable hybrid or hybrid_v2. For direct calls the
        default seed is 0. An explicit config.settings seed controls semantic training.
        For labelled-row selection, config.dataset_seed takes precedence over the
        dataset_seed argument. When both are None, selection uses seed.

        ValueError identifies a disabled/incompatible method, unsupported preprocessing
        or precision, an incompatible vocabulary, or singleton tasks with active acquisition.
        """

        from semantic_consolidation.tmcl import TMCLTrainer


        self.options = _options(config)
        # Direct helper construction must select the same explicit hybrid method as the CLI.
        if not self.options.enabled or self.options.method not in ("hybrid", "hybrid_v2"):
            raise ValueError("HybridTMCL requires enabled semantic consolidation with method=hybrid or hybrid_v2.")
        settings = self.options.resolved_settings(seed, test_network_name=wrapper.test_network_name, use_ema=wrapper.use_ema)
        _validate_semantic_network(settings.network_name, wrapper.use_ema)
        # Native semantic optimizers and modulation are implemented in float32.
        if wrapper.get_network(settings.network_name).dtype_policy.name != "float32":
            raise ValueError("HybridTMCL requires float32.")
        # Direct callers must provide the same reversible pixel transform as YAML experiments.
        if wrapper.preprocess_type not in ("standardize", "min-max"):
            raise ValueError("HybridTMCL requires preprocess_type=standardize or min-max.")
        self.dataset_seed = self.options.dataset_seed if self.options.dataset_seed is not None else (
            dataset_seed if dataset_seed is not None else seed
        )
        self.trainer = TMCLTrainer(wrapper, task_groups, settings)
        # A fixed head must cover the whole schedule, while a growing head discovers columns at each task.
        if not self.network.dynamic_num_classes and self.network.num_classes != sum(map(len, task_groups)):
            raise ValueError("A fixed hybrid network must be sized to the complete task vocabulary.")
        # Acquisition cannot use a future task as the negative cohort for a singleton task.
        if self.trainer.settings.mi_weight != 0 and self.trainer.settings.acquisition_epochs \
        and any(len(group) < 2 for group in task_groups):
            raise ValueError("Hybrid TMCL acquisition requires at least two classes per task.")
        self._pending_state: dict | None = None
        self._pending_replay: dict | None = None

    @property
    def network(self) -> object:
        """Return the native network currently bound to semantic training."""

        return self.trainer.adapter.network

    def _replay_payload(self, images: np.ndarray, labels: np.ndarray, generation: dict, 
                        target_task_index: int) -> dict:
        """Authenticate raw generated rows and their causal source for one later task.

        Validate raw images and integer labels against the classes learned before
        target_task_index. The generation dictionary identifies its producing task and
        phase. A broken alignment, out-of-schedule label or incompatible source raises
        ValueError.
        """

        images = _native_images(images, self.network)
        labels = np.asarray(labels)
        old_classes = [label for group in self.trainer.task_classes[:target_task_index] for label in group]
        # Replay cannot introduce future classes or reinterpret image/label alignment.
        if (not 0 < target_task_index < len(self.trainer.task_classes)
                or not len(images)
                or not np.isfinite(images).all() or labels.shape != tuple([len(images)])
                or not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, old_classes).all()):
            raise ValueError("Hybrid semantic replay requires aligned finite old-class native images.")
        timing = self.options.replay_generation_timing
        source_task = target_task_index if timing == "after_joint_training" else target_task_index - 1
        # The recorded generation event must precede its exact consuming consolidation.
        if (not isinstance(generation, dict) or generation.get("timing") != timing
                or generation.get("source_task_index") != source_task
                or generation.get("target_task_index") != target_task_index
                or not isinstance(generation.get("source_network_sha256"), str)):
            raise ValueError("Hybrid replay generation source or timing differs from the consuming task.")
        evidence = {**deepcopy(generation), "images": _array_identity(images), 
                    "labels": _array_identity(labels), "class_ids": sorted(set(labels.tolist()))}
        return {"images": images.copy(), "labels": labels.copy(), "generation": evidence}

    def set_pending_replay(self, images: np.ndarray, labels: np.ndarray, generation: dict) -> None:
        """Retain post-consolidation samples for the next task's semantic phase only.

        Supply raw images, aligned old-class labels and their generation metadata.
        RuntimeError signals a missing completed nonfinal boundary, a second pending pool
        or an incompatible timing policy.
        """

        next_task = len(self.trainer.records)
        # Only a completed nonfinal consolidation may publish the next task's pool.
        if (self.options.replay_generation_timing != "after_consolidation"
                or not self.trainer.settings.consolidation_use_generated_replay
                or not self.trainer.settings.consolidation_epochs or self.trainer._in_progress
                or self._pending_replay is not None or not 0 < next_task < len(self.trainer.task_classes)):
            raise RuntimeError("Pending semantic replay requires a completed nonfinal consolidation.")
        self._pending_replay = self._replay_payload(images, labels, generation, next_task)
        self.trainer.records[-1]["generated_replay_for_next"] = deepcopy(self._pending_replay["generation"])

    def run_session(self, task_index: int, current_images: np.ndarray, current_labels: np.ndarray, 
                    preprocessed: bool = False, generated_images: np.ndarray | None = None, 
                    generated_labels: np.ndarray | None = None, generation: dict | None = None, 
                    joint_images: np.ndarray | None = None, joint_labels: np.ndarray | None = None, 
                    verbose: int | str = 0) -> dict:
        """Run the semantic phases for the next zero-based task and return its record.

        task_index starts at zero and advances once per completed session. current_images
        holds N real new-class rows in native NHWC geometry. MNIST also accepts [N,28,28].
        current_labels is an integer vector of length N containing exactly this task's
        classes. With the default preprocessed=False, the wrapper transforms raw pixels
        once. Set it to True for current and joint images already in model coordinates.
        The semantic trainer receives float32 images.

        Leave generated_images, generated_labels and generation at None for a task with
        no incoming replay or when using the saved after_consolidation pool. With active
        after_joint_training replay on a later task, pass fresh raw-pixel images, one
        old-class ID per image and the source metadata. The generation dictionary records
        timing, source_task_index, target_task_index and source_network_sha256. Fresh
        generated images always go through wrapper preprocessing.

        By default joint_images and joint_labels are None. Supply both when a nonzero
        joint loss runs in consolidation. Start with the entire current image cohort in
        its original order, then append any supervised replay. Labels span the same rows.
        The returned record adds labelled-row indices, generation timing and replay
        provenance to the trainer's phase measurements. The default verbose=0 is quiet.
        ValueError identifies a repeated task, inconsistent labels or incompatible
        replay or joint inputs.
        """

        # The post-task hook may neither skip nor repeat a semantic session.
        if task_index != len(self.trainer.records) or self._pending_state is not None:
            raise ValueError("Hybrid TMCL task index differs from its completed semantic sessions.")
        labels = np.asarray(current_labels)
        classes = self.trainer.task_classes[task_index]
        # Inputs are real new-class rows; replay/cumulative pools violate this phase's protocol.
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) \
        or len(labels) != len(current_images) or set(labels.tolist()) != set(classes):
            raise ValueError("Hybrid TMCL requires aligned integer labels containing exactly the current task classes.")
        rows = _labelled_rows(labels, classes, self.options.labelled_fraction, self.dataset_seed) \
            if self.trainer.settings.mi_weight != 0 and self.trainer.settings.acquisition_epochs else np.arange(len(labels))
        current_images = _native_images(current_images, self.network)
        images = np.asarray(current_images if preprocessed else self.trainer.adapter.wrapper.preprocess(current_images), dtype="float32")
        replay = None
        enabled = self.trainer.settings.consolidation_use_generated_replay and self.trainer.settings.consolidation_epochs
        # Labels and source metadata cannot be accepted without their matching image cohort.
        if generated_images is None and (generated_labels is not None or generation is not None):
            raise ValueError("Semantic generated labels and provenance require generated images.")
        # Fresh post-joint samples are consumed immediately; their labels identify provenance only.
        if generated_images is not None:
            # Fresh samples must belong to the configured immediate-consumption schedule.
            if not enabled or self.options.replay_generation_timing != "after_joint_training":
                raise ValueError("Fresh semantic replay requires enabled after_joint_training generation.")
            replay = self._replay_payload(generated_images, generated_labels, generation, task_index)
        # Delayed generation can feed only the following task, never the completed source phase.
        elif enabled and task_index and self.options.replay_generation_timing == "after_consolidation":
            # A missing pending cohort cannot silently turn an enabled replay phase into current-only training.
            if self._pending_replay is None:
                raise ValueError("Post-consolidation replay is missing its preceding task's saved pool.")
            replay = self._pending_replay
        generated = None if replay is None else np.asarray(
            self.trainer.adapter.wrapper.preprocess(replay["images"]), dtype="float32"
        )
        joint_images = None if joint_images is None else _native_images(joint_images, self.network)
        joint = None if joint_images is None else np.asarray(
            joint_images if preprocessed else self.trainer.adapter.wrapper.preprocess(joint_images), dtype="float32"
        )
        record = self.trainer.run_session(
            images, images[rows], labels[rows], generated_images=generated, 
            joint_images=joint, joint_labels=joint_labels, verbose=verbose
        )
        self._pending_replay = None
        record["experiment_method"] = ("hybrid_v2" if self.options.method == "hybrid_v2" else "post_task_joint_tmcl_hybrid")
        record["labelled_row_indices"] = rows.tolist()
        record["ordinary_optimizer_policy"] = "unchanged"
        record["representation_optimizer_policy"] = "persistent_across_tasks"
        record["replay_generation_timing"] = self.options.replay_generation_timing
        record["generated_replay_source"] = None if replay is None else deepcopy(replay["generation"])
        return record

    def checkpoint_state(self) -> dict:
        """Describe completed semantic state for the common atomic checkpoint.

        RuntimeError indicates an incomplete session, missing or unexpected pending
        replay, or a head vocabulary inconsistent with the completed task.
        """

        trainer = self.trainer
        # A failed partial semantic session is not a completed ordinary-plus-TMCL task.
        if trainer._in_progress or self._pending_state is not None:
            raise RuntimeError("Cannot checkpoint an incomplete hybrid TMCL session.")
        expects_replay = (self.options.replay_generation_timing == "after_consolidation"
                          and trainer.settings.consolidation_use_generated_replay
                          and trainer.settings.consolidation_epochs
                          and 0 < len(trainer.records) < len(trainer.task_classes))
        # A completed boundary must include the generated rows promised to its next consolidation.
        if expects_replay != (self._pending_replay is not None):
            raise RuntimeError("Hybrid checkpoint is missing or unexpectedly retains pending semantic replay.")
        vocabulary = trainer.vocabulary_state()
        # Only a growing head carries a different native topology at successive task boundaries.
        if vocabulary is not None:
            columns = [label for group in trainer.task_classes[:len(trainer.records)] for label in sorted(group)]
            # A native network already expanded for the next task can no longer represent this boundary.
            if vocabulary != columns or (trainer.previous is not None
                    and trainer.previous["adapter"].network.num_classes != len(columns)):
                raise RuntimeError("Hybrid checkpoint must capture the last completed native and SI vocabulary.")
        return {"version": 2 if vocabulary is None else 3, 
                **({"vocabulary": vocabulary} if vocabulary is not None else {}), 
                "identity": trainer.identity, "dataset_seed": self.dataset_seed, 
                "options": asdict(self.options), "records": deepcopy(trainer.records), 
                "bank": trainer.adapter.bank.snapshot(), "feature_dim": trainer.feature_dim, 
                "has_heads": trainer.heads is not None, "has_previous": trainer.previous is not None, 
                "pending_replay": deepcopy(self._pending_replay)}

    def checkpoint_trackables(self) -> dict[str, object]:
        """Return semantic tensors; the ordinary wrapper already owns both native branches."""

        return {"semantic_" + key: value for key, value in self.trainer._trackables().items()
                if key not in ("network", "other_network") and value is not None}

    def prepare_restore(self, state: dict) -> None:
        """Validate identity and allocate semantic tensors before common restoration.

        The state dictionary comes from checkpoint_state. RuntimeError rejects a helper
        with live history. ValueError identifies inconsistent settings, class mapping,
        retained gates, target or pending replay identity.
        """

        from semantic_consolidation.tmcl_phases import build_tmcl_heads


        trainer = self.trainer
        # Restoring into live state would silently merge two experiment histories.
        if trainer.records or trainer._in_progress or self._pending_state is not None:
            raise RuntimeError("Restore hybrid TMCL into a fresh helper.")
        growing = self.network.dynamic_num_classes
        # All method, label-cohort and native-source choices identify the same experiment.
        if state.get("version") != (3 if growing else 2) or state.get("identity") != trainer.identity \
        or state.get("dataset_seed") != self.dataset_seed or state.get("options") != asdict(self.options):
            raise ValueError("Hybrid TMCL checkpoint identity differs from this experiment.")
        records = state.get("records")
        # A contiguous history must identify precisely the same ordered task schedule.
        if not isinstance(records, list) or len(records) > len(trainer.task_classes) \
        or any(record.get("session") != index + 1 or record.get("new_classes") != trainer.task_classes[index]
               for index, record in enumerate(records)):
            raise ValueError("Hybrid TMCL checkpoint has an invalid session history.")
        # Reconstruct dynamic class columns from the scheduled native discovery order.
        if growing:
            columns = [label for group in trainer.task_classes[:len(records)] for label in sorted(group)]
            # A permuted but equally wide head would assign predictions to different labels.
            if state.get("vocabulary") != columns:
                raise ValueError("Hybrid checkpoint vocabulary differs from its completed task columns.")
            # Modulation memory must correspond to the same set of learned classes.
            if state["bank"]["classes"] != (sorted(columns) if trainer.settings.mi_weight else []):
                raise ValueError("Hybrid checkpoint modulation classes differ from its completed tasks.")
            # A completed SI session must restore its frozen target with the completed head width.
            if state.get("has_previous") is not bool(records and trainer.settings.si_weight != 0):
                raise ValueError("Hybrid checkpoint SI target differs from its completed sessions.")
        pending = state.get("pending_replay")
        expects_replay = (self.options.replay_generation_timing == "after_consolidation"
                          and trainer.settings.consolidation_use_generated_replay
                          and trainer.settings.consolidation_epochs
                          and 0 < len(records) < len(trainer.task_classes))
        # Restored delayed replay has the same schedule, bytes and source event as its saved boundary.
        if expects_replay != (pending is not None):
            raise ValueError("Hybrid checkpoint pending replay differs from its declared timing.")
        # A persisted pending cohort must authenticate its actual bytes before any variable mutation.
        if pending is not None:
            validated = self._replay_payload(pending["images"], pending["labels"], pending["generation"], len(records))
            # Stored evidence cannot legitimize changed image or label arrays.
            if validated["generation"] != pending["generation"]:
                raise ValueError("Hybrid checkpoint pending replay bytes differ from their recorded identity.")
        trainer.prepare_vocabulary(len(records))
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
        """Commit Python session history only after the common tensor restore succeeds.

        The state must be the same payload passed to prepare_restore. ValueError indicates
        that preparation is absent or the payload changed.
        """

        from common.recovery import fingerprint_state


        # The completion payload must be the exact payload used to allocate variables.
        if self._pending_state is None or fingerprint_state(state) != fingerprint_state(self._pending_state):
            raise ValueError("Hybrid TMCL restore completion does not match its prepared state.")
        self.trainer.records = deepcopy(state["records"])
        self._pending_replay = deepcopy(state["pending_replay"])
        self.trainer._in_progress = False
        self._pending_state = None


def _array_identity(value: np.ndarray) -> dict:
    """Authenticate exact input bytes without embedding datasets in JSON.

    Record the shape, dtype and SHA-256 digest of the array value.
    """

    array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype), 
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def _runtime_identity(config: object, task_count: int) -> dict:
    """Bind effective runtime and every probe seed independently of model/phase seeds.

    Use config's runtime settings and task_count to describe reproducible per-task readout
    seeds.
    """

    from common.runtime import derive_seed, effective_seed


    seed = effective_seed(config)
    return {"seed": seed, "deterministic_ops": bool(config.training.deterministic_ops), 
            "dtype_policy": config.training.dtype_policy, 
            "readout_seeds": [derive_seed(seed, "tmcl_readout", index) for index in range(task_count)]}


def run_experiment(config: object, on_task_readout: Callable[[int, dict], None] | None = None, 
                   generative_model: object | None = None) -> dict[str, object]:
    """Train or resume the enabled standalone Config and evaluate every task boundary.

    Development scores the configured validation split. Final evaluation uses
    the official test split. Legacy scores both with the same probe, returning
    test scores as primary and adding validation_accuracy_matrix and
    validation_accuracies. Each frozen probe uses training labels across the
    declared vocabulary, even when ``max_tasks`` caps representation sessions.
    The result includes ``results_path``, session history
    and ``evaluations["tmcl"]`` with the sessions-by-tasks accuracy matrix,
    seen-task averages, checkpoints and split metadata in ``tmcl_results.json``.

    By default all probes run on restored checkpoints after training. On a
    fresh run, legacy mode or passing ``on_task_readout`` scores each intermediate boundary
    before the next task. The callback receives the one-based task number
    and frozen probe result once per boundary. Treat the result as read-only.
    Final and resumed probes use the saved checkpoints. Callback errors propagate.
    Direct continual calls supply a compiled generative_model matching config.model.
    It grows and trains in place. The default None builds the wrapper from the config.

    ValueError identifies an incompatible config, split, vocabulary, artifact, replay
    budget or incomplete boundary sequence. FileExistsError indicates that a new
    experiment requested a nonempty checkpoint directory.
    """

    from common.config import Config, OptimizerConfig, resolve_continual_schedule, save_config
    from common.dataloader import get_dataset_spec, load_cifar10, load_cifar100, load_mnist
    from common.learner import _balanced_generation_labels, _limit_samples, _matched_current_class_count
    from common.model_builder import get_model
    from common.recovery import capture_rng_state, find_latest_task_checkpoint, fingerprint_state, restore_rng_state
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
    verbose = config.training.verbose
    seed = effective_seed(config)
    dataset_seed = options.dataset_seed if options.dataset_seed is not None else seed
    settings = options.resolved_settings(seed)
    continual = config.continually_learn
    available, image_shape, _ = get_dataset_spec(config.dataset.name)
    class_order, original_groups = resolve_continual_schedule(
        continual.class_num, continual.class_order, continual.task_groups, available_class_num=available, 
        task_size=continual.task_size, class_order_mode=continual.class_order_mode, 
        task_order_mode=continual.task_order_mode, seed=seed
    )
    positions = {label: index for index, label in enumerate(class_order)}
    groups = [[positions[label] for label in group] for group in original_groups]
    session_groups = groups[:continual.max_tasks]
    # Sparse OPL requires positive and negative current classes in every executed acquisition.
    if settings.mi_weight != 0 and settings.acquisition_epochs and any(len(group) < 2 for group in session_groups):
        raise ValueError("TMCL acquisition requires at least two classes in each task group.")
    configure_runtime(dtype_policy="float32", deterministic_ops=config.training.deterministic_ops, seed=seed)
    loader = {"mnist": load_mnist, "cifar10": load_cifar10, "cifar100": load_cifar100}[config.dataset.name]
    arrays = loader(indices=None, validation_ratio=config.dataset.validation_ratio, preprocess=None, 
                    return_features=False, onehot_labels=False, verbose=verbose, seed=dataset_seed)
    legacy = continual.experiment_phase == "legacy"
    test_enabled = continual.experiment_phase in ("legacy", "final")

    def select(images: np.ndarray, labels: np.ndarray, cap: int | None, stream: str) -> tuple[np.ndarray, np.ndarray]:
        """Select scheduled classes, preserve sparse IDs and cap rows reproducibly.

        Subset aligned images and labels using cap as the maximum row count. The stream
        name separates reproducible training and evaluation draws.
        """

        # Every selected split must support a full-vocabulary readout.
        if images is None or not len(images):
            raise ValueError("Standalone TMCL requires nonempty training and evaluation splits.")
        # MNIST storage omits the singleton channel required by DiT.
        if config.dataset.name == "mnist":
            images = np.asarray(images)[..., None]
        ids = np.asarray(labels).reshape(-1)
        rows = np.isin(ids, class_order)
        images, ids = _limit_samples(np.asarray(images)[rows], ids[rows], cap, 
                                    np.random.default_rng(derive_seed(dataset_seed, stream)))
        # Check each cohort after capping so no task has an undefined accuracy.
        if set(ids.tolist()) != set(class_order):
            raise ValueError("TMCL training and evaluation splits must cover all scheduled classes.")
        return images, np.asarray([positions[int(label)] for label in ids], dtype="int64")

    train_x, train_y = select(arrays[0], arrays[1], config.dataset.max_train_samples, "tmcl_train_cap")
    # Only training-derived validation rows are subject to max_val_samples.
    if continual.experiment_phase != "final":
        val_x, val_y = select(arrays[2], arrays[3], config.dataset.max_val_samples, "tmcl_eval_cap")
    # Development never accesses official test rows for the readout.
    if test_enabled:
        eval_x, eval_y = select(arrays[4], arrays[5], None, "tmcl_eval_cap")
    else:  # Development reports validation as the primary split.
        eval_x, eval_y = val_x, val_y
    del arrays
    classes = list(range(len(class_order)))
    readout = options.readout
    # Linear drop-remainder and kNN neighbor counts need a sufficiently large feature bank.
    if len(train_x) < (readout.batch_size if readout.method == "linear" else readout.neighbors):
        raise ValueError("TMCL training bank is smaller than the configured frozen readout batch/neighborhood.")
    labelled = {index: _labelled_rows(train_y, group, options.labelled_fraction, dataset_seed)
                if settings.mi_weight != 0 and settings.acquisition_epochs else np.flatnonzero(np.isin(train_y, group))
                for index, group in enumerate(groups)}
    factory = Config(**deepcopy(asdict(config)))
    factory.semantic_consolidation.enabled = False
    factory.model.show_network_summary = bool(verbose)
    factory.training.task = "joint"
    factory.optimizer = OptimizerConfig(initial_learning_rate=0., schedule="constant", name="sgd")
    factory.model.name = "dit_classifier"
    raw, wrapper_options = _model_options(config)
    # The native head grows at session entry; the independent frozen readout uses all scheduled classes.
    raw.update({"num_classes": None, "image_size": image_shape[0], "channels": image_shape[-1], "build": True})
    wrapper_options.update({"noise_distil_loss_coef": 0., "clf_distil_loss_coef": 0., "trainable_teacher": False})
    factory.model.kwargs = raw
    factory.model.wrapper_kwargs = wrapper_options
    pretrained = None
    replay_identity = None
    # Avoid loading a frozen generator when no later consolidation can consume its images.
    if settings.consolidation_use_generated_replay and settings.consolidation_epochs and len(session_groups) > 1:
        from semantic_consolidation.generative_replay import PretrainedReplayGenerator


        pretrained = PretrainedReplayGenerator(options.pretrained_generator_config, verbose=bool(verbose))
        # Equal geometry and numeric IDs do not make different dataset classes interchangeable.
        if pretrained.dataset_name != str(config.dataset.name).lower():
            raise ValueError("Pretrained generator dataset must match the standalone experiment dataset.")
        # The source cannot silently reinterpret image geometry or external class columns.
        if pretrained.image_shape != tuple(train_x.shape[1:]) or not set(class_order).issubset(pretrained.class_ids):
            raise ValueError("Pretrained generator geometry and class vocabulary must cover the standalone experiment.")
        # Each supported budget mode uses the same definition as ordinary continual replay.
        if continual.replay_budget_mode not in ("legacy", "fixed_total", "match_current"):
            raise ValueError("Unsupported standalone consolidation replay_budget_mode.")
        # A fixed total cannot infer its required row count from the per-class fallback.
        if continual.replay_budget_mode == "fixed_total" and continual.replay_old_examples is None:
            raise ValueError("fixed_total consolidation replay requires replay_old_examples.")
        replay_identity = {
            "generator": pretrained.identity, "budget_mode": continual.replay_budget_mode, 
            "old_examples": continual.replay_old_examples, 
            "samples_per_class": (continual.generative_model_kwargs or {}).get("samples_per_class", 1000), 
            "batch_size": continual.replay_generation_batch_size or config.training.batch_size
        }
        # Constructing the frozen generator must not select the student's RNG streams.
        configure_runtime(dtype_policy="float32", deterministic_ops=config.training.deterministic_ops, seed=seed)
    wrapper = get_model(factory) if generative_model is None else generative_model
    trainer = TMCLTrainer(wrapper, groups, settings)
    trainer.adapter.readout_spec(readout.last_layers if readout.method == "linear" else 1)
    manifest = {
        "method": "standalone_tmcl", "trainer_identity": trainer.identity, "class_order": class_order, 
        "task_groups": original_groups, "dataset_seed": dataset_seed, "settings": asdict(settings), 
        "runtime": _runtime_identity(config, len(groups)), "generated_replay": replay_identity, 
        "readout": asdict(readout), "evaluation_source": "official_test" if test_enabled else "held_out_training_validation", 
        "labelled_rows": {str(index): rows.tolist() for index, rows in labelled.items()}, 
        "data": {key: _array_identity(value) for key, value in (
            ("train_images", train_x), ("train_labels", train_y), ("eval_images", eval_x), ("eval_labels", eval_y)
        )}
    }
    # A legacy checkpoint binds both cohorts and cannot be resumed as a test-only run.
    if legacy:
        manifest["validation_source"] = "held_out_training_validation"
        manifest["data"].update(validation_images=_array_identity(val_x), validation_labels=_array_identity(val_y))
    resume = find_latest_task_checkpoint(continual.resume_from) if continual.resume_from is not None else None
    # A resumed run must authenticate the exact data/label/readout experiment before restoring.
    if resume is not None:
        checkpoint_root = resume.parent
        previous_manifest = json.loads((checkpoint_root / "experiment.json").read_text(encoding="utf-8"))
        # A boundary may be resumed only under the exact original experiment identity.
        if fingerprint_state(previous_manifest) != fingerprint_state(manifest):
            raise ValueError("Standalone TMCL resume changed its data, schedule, source or evaluation protocol.")
        trainer.restore(resume, verbose=verbose)
        # An earlier checkpoint cannot be rewound to a shorter prefix.
        if len(trainer.records) > len(session_groups):
            raise ValueError("The restored checkpoint already exceeds max_tasks.")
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
    # Each run keeps its semantic events with its configured TensorBoard output.
    if config.training.tensorboard:
        log_root = Path(config.training.tensorboard_path or destination / "tensorboard")
        trainer.tensorboard_path = log_root / (config.training.project_tag or "run") / "semantic"
    train_x = np.asarray(wrapper.preprocess(train_x), dtype="float32")
    eval_x = np.asarray(wrapper.preprocess(eval_x), dtype="float32")
    common = {"task_classes": groups, "feature_batch_size": readout.feature_batch_size}
    # Preprocess the second split once for all boundaries, outside the training bank.
    if legacy:
        common["validation_data"] = (np.asarray(wrapper.preprocess(val_x), dtype="float32"), val_y)
    readouts = []
    matrices = {"": [], "validation_": []} if legacy else {"": []}
    averages = {prefix: [] for prefix in matrices}

    def evaluate_boundary(adapter: object, index: int) -> None:
        """Score the frozen adapter once with the seed for this zero-based boundary."""

        # Identify the representation boundary scored by this frozen readout.
        if verbose:
            print(f"Task {index + 1}/{len(groups)} frozen {readout.method} readout", flush=True)
        # Each estimator has its own declared hyperparameters and finite frozen feature endpoint.
        if readout.method == "linear":
            result = linear_evaluate(
                adapter, train_x, train_y, eval_x, eval_y, classes, 
                epochs=readout.epochs, batch_size=readout.batch_size, last_layers=readout.last_layers, 
                base_learning_rate=readout.base_learning_rate, verbose=verbose, 
                seed=manifest["runtime"]["readout_seeds"][index], **common
            )
        # kNN does not fit a trainable readout head.
        else:
            result = knn_evaluate(adapter, train_x, train_y, eval_x, eval_y, classes, 
                                  neighbors=readout.neighbors, temperature=readout.temperature, verbose=verbose, **common)
        readouts.append(result)
        for prefix, matrix in matrices.items():
            row = [task["accuracy"] for task in result[prefix + "metrics"]["tasks"]]
            matrix.append(row)
            averages[prefix].append(float(np.mean(row[:index + 1])))
        # Display seen-task means separately from the whole-vocabulary probe accuracy.
        if verbose and legacy:
            print(f"Task {index + 1} continual accuracy  |  Validation {averages['validation_'][-1]:.4%}"
                  f"  |  Official test {averages[''][-1]:.4%}", flush=True)
        # Publish only a completed probe after frozen-state verification.
        if on_task_readout is not None:
            on_task_readout(index + 1, result)

    for index in range(len(trainer.records), len(session_groups)):
        current = np.flatnonzero(np.isin(train_y, groups[index]))
        generated = None
        replay_seed = derive_seed(seed, "tmcl_pretrained_replay", index)
        # Task one has no previously introduced class to generate.
        if pretrained is not None and index:
            old_classes = [label for group in groups[:index] for label in group]
            count = int(
                _matched_current_class_count(train_y[current], groups[index]) * len(old_classes)
                if continual.replay_budget_mode == "match_current"
                else continual.replay_old_examples if continual.replay_budget_mode == "fixed_total"
                else replay_identity["samples_per_class"] * len(old_classes)
            )
            # Enabled replay must supply actual old examples to the core phase.
            if count < 1:
                raise ValueError("Enabled standalone consolidation replay needs a nonempty old-image budget.")
            replay_labels = _balanced_generation_labels(old_classes, count, np.random.default_rng(replay_seed))
            external_labels = np.asarray([class_order[label] for label in replay_labels], dtype="int64")
            # Label the generation pass before the sampler starts its reverse updates.
            if verbose:
                print(f"Task {index + 1}/{len(groups)} generating {count} pretrained replay images", flush=True)
            generated = np.asarray(wrapper.preprocess(_native_images(pretrained.sample(
                external_labels, replay_identity["batch_size"], seed=replay_seed
            ), wrapper.network)), dtype="float32")
        joint = {}
        # The primary joint objective receives full labels only when consolidation executes.
        if settings.consolidation_joint_loss_weight != 0 and settings.consolidation_epochs:
            joint = {"joint_images": train_x[current], "joint_labels": train_y[current]}
            # The generator's conditioning labels identify optional supervised replay rows.
            if generated is not None:
                joint["joint_images"] = np.concatenate((joint["joint_images"], generated))
                joint["joint_labels"] = np.concatenate((joint["joint_labels"], replay_labels))
        record = trainer.run_session(
            train_x[current], train_x[labelled[index]], train_y[labelled[index]], 
            generated_images=generated, verbose=verbose, **joint
        )
        # Record source labels and seed only for a pool actually supplied to consolidation.
        if generated is not None:
            record["generated_replay_source"] = {"kind": "pretrained", "seed": replay_seed, 
                                                 "class_ids": external_labels.tolist()}
        trainer.save(checkpoint_root, verbose=verbose)
        # Report fresh legacy boundaries and live callbacks before starting the next task.
        if (legacy or on_task_readout is not None) and resume is None and index + 1 < len(session_groups):
            rng = capture_rng_state()
            try:
                evaluate_boundary(trainer.adapter, index)
            finally:
                restore_rng_state(rng)
            gc.collect()
    records = deepcopy(trainer.records)
    checkpoints = sorted(checkpoint_root.glob("task-[0-9][0-9][0-9][0-9]"))
    del trainer, wrapper, pretrained
    tf.keras.backend.clear_session()
    gc.collect()
    for index in range(len(readouts), len(checkpoints)):
        wrapper = get_model(factory)
        trainer = TMCLTrainer(wrapper, groups, settings)
        trainer.restore(checkpoints[index], verbose=verbose)
        evaluate_boundary(trainer.adapter, index)
        del trainer, wrapper
        tf.keras.backend.clear_session()
        gc.collect()
    # A completed run has one separately evaluated boundary for every task.
    if len(readouts) != len(session_groups):
        raise ValueError("Standalone TMCL checkpoint sequence is incomplete.")
    evidence = {"method": "standalone_tmcl", "sessions": records, "readouts": readouts, 
                "checkpoint_paths": [str(path) for path in checkpoints], 
                "class_order": class_order, "task_classes": original_groups, 
                "official_test_evaluated": test_enabled, "ordinary_joint_fitting_executed": False, 
                "representation_image_replay": any(record["image_replay"] for record in records), "manifest": manifest}
    for prefix, matrix in matrices.items():
        evidence[prefix + "accuracy_matrix"] = matrix
        evidence[prefix + "accuracies"] = averages[prefix]
    (destination / "tmcl_results.json").write_text(json.dumps(json_value(evidence), indent=2, allow_nan=False), encoding="utf-8")
    # Print the location only after the final results are available.
    if verbose:
        print(f"Semantic consolidation results saved to {destination}", flush=True)
    return {"model": {"continual_details": evidence}, "history": {"tmcl_sessions": records}, 
            "evaluations": {"tmcl": evidence}, "results_path": str(destination)}
