"""TMCL VI/MI sessions using the existing DiT, trainer and recovery core.

It implements representation pretraining, modulation acquisition and current-
image consolidation with optional supplied generated images. Classification
readouts are separate downstream objects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from common.callbacks.lr_logger import LrLogger
from common.dataloader import get_dataset
from common.recovery import (
    capture_rng_state, fingerprint_state, load_task_checkpoint, 
    restore_rng_state, save_task_checkpoint
)
from common.runtime import derive_seed
from common.study_artifacts import source_files
from common.trainer import _fit_with_callback_cleanup
from semantic_consolidation.augmentation import native_image_shape
from semantic_consolidation.tmcl_adapter import TMCLDiTAdapter
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_optimizers import TMCLAdamW, tmcl_weight_decay_exclusions
from semantic_consolidation.tmcl_phases import TMCLPhase, build_tmcl_heads
from semantic_consolidation.tmcl_state import json_value, weight_digest
from semantic_consolidation.validation import PhaseEarlyStopping


class _PhaseRate(tf.keras.callbacks.Callback):
    """Set the paper's one-based virtual learning-rate clock before each update."""

    def __init__(self, schedule: object, offset: int) -> None:
        """Bind a session schedule and its completed representation prefix.

        schedule maps phase update numbers to learning rates. offset starts a
        consolidation phase at the appropriate point in the shared representation
        schedule.
        """

        super().__init__()
        self.schedule = schedule
        self.offset = offset

    def on_train_batch_begin(self, batch: int, logs: dict | None = None) -> None:
        """Exclude intervening acquisition updates from the representation clock.

        Keras passes batch and optional logs. The next rate uses the phase's completed
        step count and schedule offset so resuming the shared curve starts at the
        retained representation update.
        """

        step = self.offset + self.model.step_number + 1
        optimizers = [self.model.optimizer, getattr(self.model, "mi_optimizer", None), 
                      getattr(self.model, "si_optimizer", None), 
                      *getattr(self.model, "gate_optimizers", {}).values()]
        for optimizer in optimizers:
            # A disabled MI branch need not own an optimizer.
            if optimizer is not None:
                optimizer.learning_rate.assign(self.schedule(step))


class TMCLTrainer:
    """Own completed-session state while reusing native project components.

    Supply an already built float32 DiT wrapper and a fixed disjoint class
    schedule. ``run_session`` receives current unlabelled images separately
    from the current labelled subset. Optional generated images enter only
    consolidation. This trainer never generates images or uses ordinary wrapper
    optimizers. An optional primary joint loss differentiates through the same
    selected representation variables. The denoiser head can explicitly join
    consolidation; the classifier head stays frozen. Inputs use the wrapper's
    model coordinates; call ``wrapper.preprocess`` on raw pixels first.
    A supplied ``tensorboard_path`` receives the native Keras epoch metrics
    for each executed task and phase, independently of console verbosity.
    Each semantic epoch is one Keras epoch with its own progress and mean losses.
    An optional runtime ``phase_accuracy_callback(phase, epoch)`` observes each
    completed representation epoch and the last frozen-network acquisition epoch.
    A ``phase_end_callback(phase)`` observes each executed semantic phase after
    its selected weights have been restored.
    """

    def __init__(self, wrapper: object, task_classes: list[list[int]], 
                 settings: TMCLSettings | None = None, tensorboard_path: str | Path | None = None) -> None:
        """Bind a built DiT classifier wrapper and the complete ordered task schedule.

        task_classes fixes session order and class membership. Each nonnegative Python
        integer class ID belongs to one task. A growing head admits new IDs at each
        boundary. Fixed heads require IDs compatible with their existing output columns.
        With settings=None, the trainer constructs TMCLSettings() and selects the raw
        network. tensorboard_path=None disables phase event files. A supplied directory
        receives native logs under task-NNNN/phase for each executed fit.

        ValueError identifies an invalid schedule or an enabled denoiser head without a
        trainable output and noise objective.
        """

        self.settings = settings if settings is not None else TMCLSettings()
        self.tensorboard_path = tensorboard_path
        self.phase_accuracy_callback: Callable[[str, int], None] | None = None
        self.phase_validation: Callable[[], dict] | None = None
        self.phase_event_callback: Callable[[str, dict], None] | None = None
        self.phase_end_callback: Callable[[str], None] | None = None
        self.task_classes = [list(group) for group in task_classes]
        self.class_order = [label for group in self.task_classes for label in group]
        # A fixed unambiguous class schedule is also the recovery identity.
        if (not self.task_classes or any(not group for group in self.task_classes)
                or any(type(label) is not int or label < 0 for label in self.class_order)
                or len(self.class_order) != len(set(self.class_order))):
            raise ValueError("TMCL needs a nonempty disjoint schedule of integer classes.")
        self.adapter = TMCLDiTAdapter(
            wrapper, modulation_init_std=self.settings.modulation_init_std, 
            backbone_scope=self.settings.backbone_scope, modulation_blocks=self.settings.modulation_blocks, 
            trainable_blocks=self.settings.trainable_blocks, network_name=self.settings.network_name, seed=self.settings.seed
        )
        # A head-only permission cannot learn denoising without a native head and noise objective.
        if self.settings.consolidation_train_denoiser_head and (
                not self.adapter.denoiser_head_variables or float(wrapper.noise_loss_coef) == 0):
            raise ValueError("consolidation_train_denoiser_head requires a trainable unpatchifier and nonzero noise_loss_coef.")
        self.records: list[dict[str, object]] = []
        self.heads: dict[str, tf.keras.Model] | None = None
        self.representation_optimizer: tf.keras.optimizers.Optimizer | None = None
        self.mi_optimizer: tf.keras.optimizers.Optimizer | None = None
        self.si_optimizer: tf.keras.optimizers.Optimizer | None = None
        self.previous: dict[str, object] | None = None
        self.feature_dim: int | None = None
        self._in_progress = False
        network_config = json_value(self.adapter.network.get_config())
        self._growing_vocabulary = self.adapter.network.dynamic_num_classes
        # A growing schedule has the same experiment identity before and after head expansion.
        if self._growing_vocabulary:
            network_config["num_classes"] = None
        # Keras assigns process-local display suffixes; they do not identify model mathematics.
        network_config.pop("name", None)
        self._joint_identity = self._joint_recipe() if self.settings.consolidation_joint_loss_weight != 0 else None
        self.identity = fingerprint_state({
            "method": "tmcl_dit_vi_mi_v1", "settings": asdict(self.settings), 
            "network": network_config, "tasks": self.task_classes, 
            "network_type": type(self.adapter.network).__module__ + "." + type(self.adapter.network).__qualname__, 
            "wrapper_type": type(wrapper).__module__ + "." + type(wrapper).__qualname__, 
            "preprocess_type": wrapper.preprocess_type, **({"has_ema_network": True} if wrapper.use_ema else {}), 
            "joint_objective": self._joint_identity, 
            "source": source_files()
        })

    def _joint_recipe(self) -> dict[str, object]:
        """Seal native joint-loss mathematics without ordinary optimizer or metric state."""

        wrapper = self.adapter.wrapper
        schedule_keys = sorted(wrapper.schedules)
        return {
            "noise_loss_coef": float(wrapper.noise_loss_coef), "clf_loss_coef": float(wrapper.clf_loss_coef), 
            "barlow_loss_coef": float(wrapper.barlow_loss_coef), "p_uncond": float(wrapper.p_uncond), 
            "train_cfg_scale": None if wrapper.train_cfg_scale is None else float(wrapper.train_cfg_scale), 
            "timestep_bounds": [int(wrapper.train_noisified_min_timesteps), int(wrapper.train_noisified_max_timesteps)], 
            "timesteps": int(wrapper.timesteps), "scheduler_name": wrapper.scheduler_name, 
            "modify_first_t": bool(wrapper.modify_first_t), "use_cfg": bool(wrapper.use_cfg), 
            "swap_noise_image": bool(wrapper.swap_noise_image), "schedule_keys": schedule_keys, 
            "schedule_sha256": weight_digest([wrapper.schedules[key] for key in schedule_keys]), 
            "prediction_loss": tf.keras.losses.serialize(tf.keras.losses.get(wrapper.loss)), 
            "classification_loss": tf.keras.losses.serialize(wrapper.scce_loss_fn)
        }

    def _validate_joint_recipe(self) -> None:
        """Reject a changed native objective before fitting or restoring any session state.

        A change to the stored primary-loss configuration raises ValueError.
        """

        # A disabled auxiliary objective does not constrain unused ordinary wrapper settings.
        if self._joint_identity is not None and self._joint_recipe() != self._joint_identity:
            raise ValueError("Native joint objective changed after TMCLTrainer construction.")

    def vocabulary_state(self) -> list[int] | None:
        """Return native class IDs in classifier-column order for a growing head.

        Return None for a fixed head. ValueError identifies a changed head mode, an
        unexpected network replacement or a broken class-to-column map.
        """

        wrapper = self.adapter.wrapper
        network = self.adapter.current_network()
        # Fixed width and growing width have different output-column semantics.
        if network.dynamic_num_classes != self._growing_vocabulary:
            raise ValueError("TMCL native vocabulary mode changed after construction.")
        # A fixed head must keep its original native weight ownership across tasks.
        if not self._growing_vocabulary:
            # Shape alone cannot authenticate an unrelated replacement.
            if self.adapter.network is not network:
                raise ValueError("TMCL cannot replace a fixed native network.")
            return None
        mapping = wrapper.seen_classes
        # A sparse or duplicated native output column would silently corrupt supervised CE.
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                for value in [*mapping, *mapping.values()]) or sorted(mapping.values()) != list(range(len(mapping)))
                or network.num_classes != len(mapping)):
            raise ValueError("TMCL native class mapping differs from the classifier width.")
        return sorted(mapping, key=mapping.get)

    def prepare_vocabulary(self, completed_tasks: int) -> None:
        """Grow or rebind the native wrapper through the requested schedule prefix.

        completed_tasks counts groups to install, including the task about to train.
        ValueError identifies a cursor or existing vocabulary that does not match a prefix
        of the declared schedule.
        """

        columns = self.vocabulary_state()
        # Fixed-vocabulary models already cover their whole stream.
        if columns is None:
            return
        # The cursor identifies a whole prefix of the declared task schedule.
        if not 0 <= completed_tasks <= len(self.task_classes):
            raise ValueError("TMCL vocabulary must end on a declared task boundary.")
        groups = [sorted(group) for group in self.task_classes[:completed_tasks]]
        expected = [label for group in groups for label in group]
        boundaries = [0, *np.cumsum([len(group) for group in groups]).tolist()]
        # Externally grown wrappers must agree on every class that has already been introduced.
        if len(columns) not in boundaries or expected[:len(columns)] != columns:
            raise ValueError("TMCL native vocabulary differs from the scheduled task columns.")
        wrapper = self.adapter.wrapper
        for group in groups[boundaries.index(len(columns)):]:
            wrapper._check_new_labels(y=np.asarray(group), verbose=False)
        # Check the owner's actual map before attaching a semantic optimizer to it.
        if self.vocabulary_state() != expected:
            raise ValueError("TMCL native discovery produced an unexpected class mapping.")
        # Replay of an already-prepared boundary leaves every native object intact.
        if self.adapter.network is not self.adapter.current_network():
            adapter, sources = self.adapter.rebind_after_growth()
            # Acquisition alone has no representation optimizer to migrate.
            if self.representation_optimizer is not None:
                variables = self._representation_variables(adapter)
                self.representation_optimizer = self.representation_optimizer.rebind_after_growth(
                    variables, sources, [adapter.network, *self.heads.values()]
                )
            self.adapter = adapter

    def _representation_variables(self, adapter: TMCLDiTAdapter) -> list[tf.Variable]:
        """Register the native feature parameters, eligible noise head and shared VI head.

        adapter identifies the live branch and the blocks eligible for semantic gradients.
        """

        variables = adapter.backbone_variables
        # Denoising supervision can opt the prediction head into the representation optimizer.
        if self.settings.consolidation_train_denoiser_head:
            registered_ids = {id(variable) for variable in variables}
            variables += [variable for variable in adapter.denoiser_head_variables if id(variable) not in registered_ids]
        return variables + list(self.heads["vi"].trainable_variables)

    def _build_representation_optimizer(self) -> None:
        """Register stable backbone/projector objects once and preserve Adam moments."""

        # The same native parameter identities persist across pretraining and all sessions.
        if self.representation_optimizer is not None:
            return
        groups = {
            "representation_optimizer": self._representation_variables(self.adapter), 
            "mi_optimizer": list(self.heads["mi"].trainable_variables) + list(self.heads["predictor"].trainable_variables)
        }
        # SI heads begin their own Adam clock only when a previous session exists.
        if self.settings.si_weight != 0:
            groups["si_optimizer"] = list(self.heads["si_predictor"].trainable_variables)
        for name, variables in groups.items():
            optimizer = TMCLAdamW(
                learning_rate=self.settings.learning_rate * self.settings.batch_size / 256., 
                weight_decay=self.settings.weight_decay
            )
            optimizer.exclude_from_weight_decay(var_list=tmcl_weight_decay_exclusions(
                variables, [self.adapter.network, *self.heads.values()]
            ))
            optimizer.build(variables)
            setattr(self, name, optimizer)

    def _fit(self, phase: TMCLPhase, steps: int, epoch_steps: int, 
             schedule_steps: int, schedule_offset: int, verbose: int | str) -> dict[str, object]:
        """Fit exact updates using stable representation moments and a phase clock.

        steps is the planned update count, epoch_steps defines one semantic epoch, and
        schedule_steps and schedule_offset place the phase on its cosine trajectory.
        verbose selects Keras progress. ValueError indicates that warmup consumes the
        trajectory. RuntimeError identifies a mismatch between executed and expected
        updates.
        """

        # Skipped phases neither allocate an optimizer nor consume random draws.
        if steps == 0:
            return {"updates": 0, "seconds": 0., "history": {}, "example_draws": 0, "view_draws": 0}
        acquisition = phase.phase == "acquisition"
        peak = (self.settings.acquisition_learning_rate if acquisition else self.settings.learning_rate) * self.settings.batch_size / 256.
        minimum = self.settings.acquisition_min_learning_rate if acquisition else self.settings.min_learning_rate
        warmup = self.settings.warmup_epochs * epoch_steps
        # A shortened qualification must explicitly choose a shorter warmup.
        if warmup >= schedule_steps and warmup != 0:
            raise ValueError("warmup_epochs must be shorter than the session learning-rate trajectory.")
        rate = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0. if warmup else peak, 
            decay_steps=schedule_steps - warmup, alpha=minimum / peak, 
            warmup_target=peak if warmup else None, warmup_steps=warmup
        )
        # Newly introduced gates have no prior optimizer moments; old gates are never selected.
        if acquisition:
            phase.gate_optimizers = {
                class_id: TMCLAdamW(learning_rate=peak, weight_decay=0.)
                for class_id in phase.classes
            }
            optimizer = next(iter(phase.gate_optimizers.values()))
        # Backbone and all projector moments survive phase and session boundaries.
        else:
            self._build_representation_optimizer()
            optimizer = self.representation_optimizer
            phase.mi_optimizer = self.mi_optimizer
            phase.si_optimizer = self.si_optimizer
        initial_iterations = int(optimizer.iterations.numpy())
        phase.compile(optimizer=optimizer, run_eagerly=True)
        epochs = steps // epoch_steps
        ticks = get_dataset(
            np.arange(epoch_steps, dtype="int32"), batch_size=1, 
            shuffle_buffer=0, drop_remainder=False, prefetch=False
        )
        phase_callbacks = [_PhaseRate(rate, schedule_offset), LrLogger()]
        guard = None
        # Only representation updates can change the native classifier or denoiser.
        if self.settings.early_stopping_patience and not acquisition:
            variables = list(self.adapter.network.variables)
            for owner in [*phase.heads.values(), phase.optimizer, phase.mi_optimizer, phase.si_optimizer]:
                # SI can be disabled for the entire campaign.
                if owner is not None:
                    variables.extend(owner.variables)
            variables.extend(stream.state for stream in getattr(self.adapter.wrapper, "_random_streams", {}).values())
            guard = PhaseEarlyStopping(
                self.phase_validation, variables, epoch_steps, steps, self.settings.early_stopping_patience, 
                self.settings.early_stopping_interval, self.settings.early_stopping_min_delta, 
                observe=(lambda event: self.phase_event_callback(phase.phase, event)) if self.phase_event_callback else None
            )
            phase_callbacks.append(guard)
        # A competitive search can observe complete epochs inside this single phase fit.
        if self.phase_accuracy_callback is not None and guard is None:
            def report_epoch(epoch: int, logs: dict | None = None) -> None:
                """Publish the one-based semantic epoch to the classifier observer."""

                completed = epoch + 1
                # Acquisition trains gates while the deployed network stays frozen.
                if not acquisition or completed == epochs:
                    self.phase_accuracy_callback(phase.phase, completed)

            phase_callbacks.append(tf.keras.callbacks.LambdaCallback(on_epoch_end=report_epoch))
        # TensorBoard records the same epoch summaries as the console.
        if self.tensorboard_path is not None:
            directory = Path(self.tensorboard_path) / f"task-{len(self.records) + 1:04d}" / phase.phase
            phase_callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=str(directory), write_graph=False))
        started = time.perf_counter()
        history = _fit_with_callback_cleanup(
            phase, x=ticks, epochs=epochs, callbacks=phase_callbacks, verbose=verbose
        ).history
        updates = (sum(int(value.iterations.numpy()) for value in phase.gate_optimizers.values())
                   if acquisition else int(optimizer.iterations.numpy()) - initial_iterations)
        # A skipped or incomplete optimizer update invalidates the declared budget.
        if updates != phase.step_number or (updates != steps and (guard is None or not guard.stopped)):
            raise RuntimeError(f"Expected {steps} {phase.phase} updates, observed {updates}.")
        selection = {}
        # Trace and draw counts describe the computation performed; the retained state can be earlier.
        if guard is not None:
            selection = {"early_stopping": guard.restore(), "retained_updates": guard.best_epoch * epoch_steps}
            # Older observers that evaluate the model themselves receive the restored winner once.
            if self.phase_event_callback is None and self.phase_accuracy_callback is not None:
                self.phase_accuracy_callback(phase.phase, guard.best_epoch)
        seconds = time.perf_counter() - started
        # Stage evaluation sees the restored weights and has its own wall time.
        if self.phase_end_callback is not None:
            self.phase_end_callback(phase.phase)
        return {
            **selection, 
            "updates": updates, "seconds": seconds, "history": history, 
            "optimizer_total_updates": (sum(int(value.iterations.numpy()) for value in phase.gate_optimizers.values())
                                        if acquisition else int(optimizer.iterations.numpy())), 
            "optimizer_initial_updates": initial_iterations, 
            "learning_rate_schedule_steps": schedule_steps, "learning_rate_offset": schedule_offset, 
            "example_draws": phase.example_draws, "view_draws": phase.view_draws, 
            "generated_example_draws": phase.generated_example_draws, 
            "joint_example_draws": phase.joint_example_draws, 
            "focus_class_updates": dict(phase.focus_counts), 
            "gradient_variable_names": sorted(phase.updated_names), "trace": list(phase.trace)
        }

    def run_session(self, current_images: np.ndarray, labelled_images: np.ndarray, 
                    labelled_labels: np.ndarray, generated_images: np.ndarray | None = None, 
                    joint_images: np.ndarray | None = None, joint_labels: np.ndarray | None = None, 
                    verbose: int | str = 0) -> dict[str, object]:
        """Learn the next session using current images and its labelled subset.

        Supply finite current_images [N,H,W,C] and labelled_images [L,H,W,C] in the
        wrapper's model coordinates. Both convert to float32. N must be at least two.
        labelled_labels is an aligned integer vector [L]. When acquisition runs, it needs
        at least two new classes with at least two labelled rows each. Phase budgets
        use N even when the labelled subset or replay population differs.

        Leave generated_images=None for task one, disabled replay or a skipped
        consolidation. When generated replay is enabled, every later active consolidation
        requires a nonempty [R,H,W,C] pool in the same model coordinates. VI and MI
        sample the combined current and generated rows uniformly. Generated rows enter
        neither acquisition nor pretraining.

        Leave joint_images and joint_labels at None when the primary joint loss is off.
        An active supervised consolidation requires both. The first N images must equal
        current_images in order, and any extra rows are supervised replay. joint_labels
        gives one seen-class integer ID per row. The classifier output stays frozen.
        An enabled consolidation_train_denoiser_head lets the native denoiser output
        learn. The wrapper's compute_joint_primary_losses recipe is part of checkpoint
        identity.

        The default verbose=0 suppresses phase progress. Enabling verbose reports
        updates, modulations and Keras progress. The returned dictionary records the
        one-based session, cohort sizes, input digests, phase updates and frozen-state
        checks. ValueError identifies misaligned data, incompatible replay/supervision
        or an unusable schedule. RuntimeError identifies a finished/interrupted run,
        missing SI target or broken invariant. Recover an interrupted session from its
        preceding completed boundary.
        """

        session = len(self.records)
        # Never silently rerun completed work or train over a failed partial session.
        if self._in_progress or session >= len(self.task_classes):
            raise RuntimeError("Restore a completed boundary or supply an unfinished schedule.")
        self._validate_joint_recipe()
        images = np.asarray(current_images, dtype="float32")
        labelled = np.asarray(labelled_images, dtype="float32")
        labels = np.asarray(labelled_labels)
        classes = self.task_classes[session]
        # Later SI sessions require the exact preceding representation, not a fresh target.
        if session and self.settings.si_weight != 0 and self.previous is None:
            raise RuntimeError("SI requires a restored preceding-session representation.")
        # Tensor geometry and label alignment are mathematical input contracts.
        if (images.ndim != 4 or images.shape[1:] != native_image_shape(self.adapter.network)
                or len(images) < 2 or labelled.ndim != 4
                or labelled.shape[1:] != images.shape[1:] or labels.ndim != 1
                or len(labelled) != len(labels) or not np.issubdtype(labels.dtype, np.integer)
                or not np.isfinite(images).all() or not np.isfinite(labelled).all()):
            raise ValueError("Supply finite NHWC current/labelled images and aligned integer labels.")
        budgets = self.settings.budgets(len(images), first_session=session == 0)
        generated = None
        # Supplied replay may never be silently ignored or attributed to another phase.
        if generated_images is not None:
            # A first session has no previous-session replay population.
            if not self.settings.consolidation_use_generated_replay or session == 0 or not budgets["consolidation"]:
                raise ValueError("Generated images require enabled replay in a later active consolidation session.")
            generated = np.asarray(generated_images, dtype="float32")
            # Replay must share current model coordinates and the exact native image geometry.
            if (generated.ndim != 4 or generated.shape[1:] != images.shape[1:]
                    or not len(generated) or not np.isfinite(generated).all()):
                raise ValueError("Supply nonempty finite generated NHWC images with current-image geometry.")
        # Enabling replay commits each later executed consolidation to using a supplied pool.
        elif self.settings.consolidation_use_generated_replay and session and budgets["consolidation"]:
            raise ValueError("Enabled generated replay requires generated_images for later consolidation sessions.")
        consolidation_images = images if generated is None else np.concatenate((images, generated), axis=0)
        generated_examples = 0 if generated is None else len(generated)
        joint = None
        joint_classes = None
        joint_callback = None
        joint_enabled = self.settings.consolidation_joint_loss_weight != 0 and bool(budgets["consolidation"])
        # Supplied supervision must never be silently discarded by a disabled auxiliary objective.
        if not joint_enabled and any(value is not None for value in (joint_images, joint_labels)):
            raise ValueError("Joint inputs require a nonzero consolidation_joint_loss_weight and active consolidation.")
        # Supervised joint batches are independent from the sparse acquisition cohort.
        if joint_enabled:
            # Both aligned arrays are required for the native supervised objective.
            if joint_images is None or joint_labels is None:
                raise ValueError("Joint consolidation requires full-current joint_images and joint_labels.")
            joint = np.asarray(joint_images, dtype="float32")
            joint_classes = np.asarray(joint_labels)
            seen = {value for group in self.task_classes[:session + 1] for value in group}
            # The complete current prefix prevents accidentally supervising only the sparse acquisition subset.
            if (joint.ndim != 4 or joint.shape[1:] != images.shape[1:] or len(joint) < len(images)
                    or not np.isfinite(joint).all() or not np.array_equal(joint[:len(images)], images)
                    or joint_classes.ndim != 1 or len(joint_classes) != len(joint)
                    or not np.issubdtype(joint_classes.dtype, np.integer)
                    or not set(joint_classes.tolist()).issubset(seen)
                    or set(joint_classes[:len(images)].tolist()) != set(classes)):
                raise ValueError("Joint images need the full current prefix, matching geometry, and aligned seen-class integer labels.")
            joint_callback = getattr(self.adapter.wrapper, "compute_joint_primary_losses", None)
            # A missing helper must fail before any pretraining or gate mutation.
            if not callable(joint_callback):
                raise ValueError("Joint consolidation requires an optimizer-free compute_joint_primary_losses callback.")
        # Current-task labels can select only newly acquired gates, never old images.
        if budgets["acquisition"] and (set(labels.tolist()) != set(classes)
                or len(classes) < 2 or any(np.sum(labels == value) < 2 for value in classes)):
            raise ValueError("Acquisition needs at least two labelled rows per new class and two classes.")
        epoch_steps = self.settings.steps_per_epoch(len(images))
        # Validate coupled schedules before pretraining or bank changes.
        representation_steps = budgets["pretrain"] + budgets["consolidation"]
        # An enabled validation policy needs its held-out readout before training mutates anything.
        if representation_steps and self.settings.early_stopping_patience and self.phase_validation is None:
            raise ValueError("Semantic early stopping requires a held-out phase_validation callback.")
        # Each nonempty learning-rate trajectory must include a decay interval.
        if any(0 < count <= self.settings.warmup_epochs * epoch_steps
               for count in (representation_steps, budgets["acquisition"])):
            raise ValueError("Executed learning-rate trajectories must be longer than warmup_epochs.")
        self.prepare_vocabulary(session + 1)
        # Bind the selected EMA objective after native growth installs the current branch.
        if joint_enabled and self.settings.network_name == "ema":
            from semantic_consolidation.weight_source import joint_loss_for_network


            joint_callback = joint_loss_for_network(self.adapter.wrapper, "ema")

        def announce_stage(stage: str, title: str) -> None:
            """Identify the active or skipped phase before constructing its model.

            stage selects the budget entry. title is its progress heading.
            """

            # Skipped stages remain visible without triggering model construction or a fit.
            if verbose:
                steps = budgets[stage]
                status = f"epochs={steps // epoch_steps} updates={steps}" if steps else "skipped (0 updates)"
                print(f"TMCL task {session + 1}/{len(self.task_classes)} | {title} | {status}", flush=True)

        # Report cohort sizes before any potentially expensive feature and optimizer setup.
        if verbose:
            print(f"TMCL session {session + 1}/{len(self.task_classes)} classes={classes} "
                  f"current={len(images)} labelled={len(labelled)} generated={generated_examples} "
                  f"joint={0 if joint is None else len(joint)}", flush=True)
        frozen_variables = self.adapter.frozen_backbone_variables
        frozen_digest = weight_digest(frozen_variables)
        head_variables = self.adapter.denoiser_head_variables if self.settings.consolidation_train_denoiser_head else []
        head_digest = weight_digest(head_variables)
        head_ids = {id(variable) for variable in head_variables}
        consolidation_frozen = [variable for variable in frozen_variables if id(variable) not in head_ids]
        consolidation_frozen_digest = weight_digest(consolidation_frozen)
        features = self.adapter.features(tf.convert_to_tensor(images[:2]), training=False)
        self.feature_dim = int(features.shape[-1])
        # Allocate stable head objects before registering persistent optimizer ownership.
        if self.heads is None and representation_steps:
            self.heads = build_tmcl_heads(self.feature_dim, self.settings, seed=self.settings.seed)
        self._in_progress = True
        record = {
            "session": session + 1, "new_classes": list(classes), 
            "current_examples": len(images), "labelled_examples": len(labelled), 
            "generated_examples": generated_examples, 
            "joint_examples": 0 if joint is None else len(joint), "joint_loss_enabled": joint_enabled, 
            "consolidation_examples": len(consolidation_images) if budgets["consolidation"] else 0, 
            "steps_per_epoch": epoch_steps, "settings": asdict(self.settings), 
            "method": "tmcl_dit_vi_mi_v1", "image_replay": generated is not None, 
            "representation_input": "clean, timestep zero, CFG null condition", 
            "classifier_readout": "not fitted by representation phases", 
            "input_sha256": {
                key: fingerprint_state({"shape": list(value.shape), "dtype": str(value.dtype), 
                                        "bytes": hashlib.sha256(value.tobytes()).hexdigest()})
                for key, value in (("current", images), ("labelled", labelled), ("labels", labels))
            }
        }
        # Persist supplied replay identity without fabricating a digest for absent rows.
        if generated is not None:
            record["input_sha256"]["generated"] = fingerprint_state({
                "shape": list(generated.shape), "dtype": str(generated.dtype), 
                "bytes": hashlib.sha256(generated.tobytes()).hexdigest()
            })
        # The supervised pool and its labels are separate scientific inputs from sparse acquisition.
        if joint is not None:
            for key, value in (("joint", joint), ("joint_labels", joint_classes)):
                record["input_sha256"][key] = fingerprint_state({
                    "shape": list(value.shape), "dtype": str(value.dtype), 
                    "bytes": hashlib.sha256(value.tobytes()).hexdigest()
                })
        announce_stage("pretrain", "Stage 1/3: Pre-training")
        # Pretraining occurs once and contains VI only, before acquiring any gates.
        if budgets["pretrain"]:
            pretrain = TMCLPhase(
                self.adapter, images, None, [], self.settings, "pretrain", 
                heads=self.heads, seed=derive_seed(self.settings.seed, session, "tmcl_pretrain")
            )
            record["pretrain"] = self._fit(pretrain, budgets["pretrain"], epoch_steps, representation_steps, 0, verbose)
            self.heads = pretrain.heads
            # Classifier-only pretraining may not update frozen encoder tensors or running state.
            if frozen_digest != weight_digest(frozen_variables):
                raise RuntimeError("TMCL pretraining changed a frozen backbone variable.")
            # Even a classifier that consumes predicted noise must wait for joint consolidation to train this head.
            if head_digest != weight_digest(head_variables):
                raise RuntimeError("TMCL pretraining changed the consolidation-only denoiser head.")
        # Later sessions do not repeat the initial pretraining prefix.
        else:
            record["pretrain"] = {"updates": 0, "seconds": 0.}
        bank = self.adapter.bank
        old_digest = weight_digest(bank.variables_for())
        old_classes = bank.classes
        network_digest = weight_digest(self.adapter.network.variables)
        announce_stage("acquisition", "Stage 2/3: Modulation acquisition")
        # The VI-only ablation retains no unused randomly initialized modulation memory.
        if self.settings.mi_weight != 0:
            bank.add(classes)
            # The acquisition phase below can be skipped even when new gates are initialized.
            if verbose:
                print(f"TMCL initialized class modulations for {classes} across {len(bank.sites)} sites", flush=True)
        # Sparse labels affect acquisition batches, never the declared epoch length.
        if budgets["acquisition"]:
            acquisition = TMCLPhase(
                self.adapter, labelled, labels, classes, self.settings, "acquisition", 
                heads=self.heads, seed=derive_seed(self.settings.seed, session, "tmcl_acquisition")
            )
            record["acquisition"] = self._fit(acquisition, budgets["acquisition"], epoch_steps, budgets["acquisition"], 0, verbose)
        # Skipping acquisition is an explicit budget/MI ablation.
        else:
            record["acquisition"] = {"updates": 0, "seconds": 0.}
        # Frozen encoder state and independently retained old gates must remain exact.
        if (network_digest != weight_digest(self.adapter.network.variables)
                or old_digest != weight_digest(bank.variables_for(old_classes))):
            raise RuntimeError("Acquisition changed the frozen network or an old class modulation.")
        bank_digest = weight_digest(bank.variables_for())
        previous_variables = ([] if self.previous is None else
                              list(self.previous["adapter"].network.variables) + list(self.previous["projector"].variables))
        previous_digest = weight_digest(previous_variables)
        announce_stage("consolidation", "Stage 3/3: Consolidation")
        # Consolidation draws all retained gates independently of the selected image pool.
        if budgets["consolidation"]:
            joint_columns = joint_classes
            # Native joint CE/conditioning accept output columns; class-specific gates retain dataset IDs.
            if joint_enabled and self._growing_vocabulary:
                joint_columns = np.asarray([self.adapter.wrapper.seen_classes[label] for label in joint_classes], dtype="int32")
            consolidation = TMCLPhase(
                self.adapter, consolidation_images, None, bank.classes, self.settings, "consolidation", 
                generated_examples=generated_examples, heads=self.heads, previous=self.previous, 
                joint_images=joint, joint_labels=joint_columns, joint_loss=joint_callback, 
                seed=derive_seed(self.settings.seed, session, "tmcl_consolidation")
            )
            record["consolidation"] = self._fit(
                consolidation, budgets["consolidation"], epoch_steps, representation_steps, 
                record["pretrain"].get("retained_updates", budgets["pretrain"]), verbose
            )
            self.heads = consolidation.heads
        # Zero consolidation is kept visible as an explicit incomplete-method ablation.
        else:
            record["consolidation"] = {"updates": 0, "seconds": 0.}
        # Optimizer momentum and weight decay may not change frozen modulation memory.
        if bank_digest != weight_digest(bank.variables_for()):
            raise RuntimeError("Consolidation changed a frozen class modulation.")
        # Past-model normalization state is part of the stopped SI target identity.
        if previous_digest != weight_digest(previous_variables):
            raise RuntimeError("Consolidation changed the frozen previous-session SI target.")
        # Representation optimization and training-mode forwards must honor the selected scope.
        if consolidation_frozen_digest != weight_digest(consolidation_frozen):
            raise RuntimeError("TMCL consolidation changed a frozen backbone variable.")
        record["retained_classes"] = bank.classes
        record["invariants"] = {
            "acquisition_network_frozen": True, "old_gates_frozen": True, 
            "consolidation_gates_frozen": True, "previous_si_target_frozen": True
        }
        # Preserve the learned VI projector before resetting any session-end head values.
        if self.settings.si_weight != 0:
            self.previous = self._snapshot_previous()
            # SI retains this snapshot across the optional projector reset.
            if verbose:
                print("TMCL saved the frozen state-invariance target", flush=True)
        # Paper Appendix A resets all heads in place; backbone optimizer moments persist.
        if self.settings.reset_projectors and self.heads is not None:
            fresh = build_tmcl_heads(
                self.feature_dim, self.settings, seed=derive_seed(self.settings.seed, session, "tmcl_reset_heads")
            )
            for key, head in self.heads.items():
                head.set_weights(fresh[key].get_weights())
            # Emit the reset only after all projection weights have been installed.
            if verbose:
                print("TMCL reset projection heads", flush=True)
        record = json_value(record)
        self.records.append(record)
        self._in_progress = False
        # Mark the completed session only after its invariants have passed.
        if verbose:
            print(f"TMCL session {session + 1}/{len(self.task_classes)} complete", flush=True)
        return record

    def _snapshot_previous(self) -> dict[str, object]:
        """Clone the native representation and VI projector for stopped SI targets."""

        network = self.adapter.wrapper.snapshot_teacher_network(self.settings.network_name)
        previous_adapter = TMCLDiTAdapter(
            SimpleNamespace(network=network), modulation_init_std=self.settings.modulation_init_std, 
            backbone_scope=self.settings.backbone_scope, modulation_blocks=self.settings.modulation_blocks, 
            trainable_blocks=self.settings.trainable_blocks, seed=self.settings.seed
        )
        projector = build_tmcl_heads(self.feature_dim, self.settings, seed=self.settings.seed)["vi"]
        projector.set_weights(self.heads["vi"].get_weights())
        projector.trainable = False
        return {"adapter": previous_adapter, "projector": projector}

    def _trackables(self) -> dict[str, object]:
        """Use common recovery's complete Keras-variable and bank ownership graph."""

        previous = ({"previous_network": self.previous["adapter"].network, 
                     "previous_projector": self.previous["projector"]} if self.previous is not None else {})
        other = {}
        # The standalone checkpoint must also preserve the other branch of a dual-copy wrapper.
        if self.adapter.wrapper.use_ema:
            branch = "raw" if self.settings.network_name == "ema" else "ema"
            other["other_network"] = self.adapter.wrapper.get_network(branch)
        return {"network": self.adapter.network, "bank": self.adapter.bank, **other, 
                "representation_optimizer": self.representation_optimizer, 
                "mi_optimizer": self.mi_optimizer, 
                "si_optimizer": self.si_optimizer, 
                **{f"head_{key}": value for key, value in (self.heads or {}).items()}, **previous}

    def save(self, checkpoint_root: str | Path, verbose: int | str = 0) -> Path:
        """Return the committed task-directory Path beneath ``checkpoint_root``.

        The boundary includes the native network, modulation bank, available
        semantic heads and optimizer state, session records and RNG state.
        Raises RuntimeError before the first completed session or during a fit.

        The default verbose=0 saves quietly. Enable verbose to print the committed path.
        """

        # Partial fits are not advertised as restartable session boundaries.
        if self._in_progress or not self.records:
            raise RuntimeError("Only completed TMCL sessions can be saved.")
        self.prepare_vocabulary(len(self.records))
        vocabulary = self.vocabulary_state()
        checkpoint = save_task_checkpoint(
            checkpoint_root, len(self.records) - 1, 
            {"records": self.records, "bank": self.adapter.bank.snapshot(), 
             "feature_dim": self.feature_dim, "has_heads": self.heads is not None, 
             "has_previous": self.previous is not None, 
             **({"vocabulary": vocabulary} if vocabulary is not None else {})}, 
            trackables=self._trackables(), class_order=self.class_order, task_groups=self.task_classes, 
            rng_state=capture_rng_state(), fingerprint=self.identity
        )
        # A printed checkpoint path should already be a recoverable boundary.
        if verbose:
            print(f"TMCL saved session {len(self.records)} checkpoint at {checkpoint}", flush=True)
        return checkpoint

    def restore(self, checkpoint_path: str | Path, verbose: int | str = 0) -> None:
        """Load a completed task boundary into this fresh trainer in place.

        Use the original task groups, settings, wrapper configuration and source
        identity. A mismatch fails recovery. A trainer with any history or an
        interrupted session raises RuntimeError. The next run_session consumes
        the next group in the schedule.

        checkpoint_path identifies the committed boundary. The default verbose=0
        restores quietly. Enable verbose to print the restored task and path. ValueError
        identifies incompatible checkpoint identity or vocabulary.
        """

        # Restore into an unused trainer to avoid merging incompatible partial histories.
        if self.records or self._in_progress:
            raise RuntimeError("Create a fresh TMCLTrainer before restoring a boundary.")
        self._validate_joint_recipe()
        checkpoint = load_task_checkpoint(
            checkpoint_path, expected_class_order=self.class_order, 
            expected_task_groups=self.task_classes, expected_fingerprint=self.identity
        )
        state = checkpoint.state
        # Restore dynamic topology before creating optimizer moments or cloning the SI target.
        if self._growing_vocabulary:
            completed = checkpoint.next_task_index
            expected = [label for group in self.task_classes[:completed] for label in sorted(group)]
            # Verify class-to-column identity before allocating any native replacement.
            if (state.get("vocabulary") != expected or len(state["records"]) != completed
                    or state.get("has_previous") is not bool(completed and self.settings.si_weight != 0)
                    or state["bank"]["classes"] != (sorted(expected) if self.settings.mi_weight else [])
                    or any(record.get("new_classes") != group or record.get("session") != index + 1
                           for index, (record, group) in enumerate(zip(state["records"], self.task_classes)))):
                raise ValueError("TMCL checkpoint vocabulary differs from the completed task schedule.")
            self.prepare_vocabulary(completed)
        self._in_progress = True
        self.adapter.bank.restore(state["bank"])
        self.feature_dim = state["feature_dim"]
        # A no-reset recipe retains its trained projection/normalization states.
        if state["has_heads"]:
            self.heads = build_tmcl_heads(self.feature_dim, self.settings, seed=self.settings.seed)
            self._build_representation_optimizer()
        # The checkpoint restores this independent target after matching its native structure.
        if state["has_previous"]:
            self.previous = self._snapshot_previous()
        load_task_checkpoint(
            checkpoint.task_dir, trackables=self._trackables(), expected_class_order=self.class_order, 
            expected_task_groups=self.task_classes, expected_fingerprint=self.identity
        )
        restore_rng_state(checkpoint.rng_state)
        self.records = state["records"]
        self._in_progress = False
        # Report the authenticated task directory after all model and RNG state is restored.
        if verbose:
            print(f"TMCL restored session {len(self.records)} from {checkpoint.task_dir}", flush=True)
