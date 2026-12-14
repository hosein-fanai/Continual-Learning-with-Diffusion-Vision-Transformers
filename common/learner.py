"""Class-incremental experiment orchestration shared by Config and HPO APIs.

This module loads one common array representation, resolves a class schedule, expands
classifier vocabularies, constructs per-task training pools, and fits standalone,
VAE-replay, or diffusion-classifier experiments. A V2 wrapper runs its generator phase and,
when its attached classifier is selected, a separate discriminator phase. Optional
previous-task teachers, replay provenance, deterministic random streams, and committed task
checkpoints keep those phases consistent across task transitions and resumed runs.

Inputs normally arrive through ``continually_learn(Config(...))``; direct calls accept a
dataset loader, model objects, and the controls documented by ``_run_continual_tasks``.
``DatasetArrays`` names the six-array loader return contract ``(x_train, y_train, x_val,
y_val, x_test, y_test)``; validation arrays may be ``None``. ``DatasetLoader`` is a callable
returning that tuple.

Outputs are either a task-accuracy trajectory or a detailed mapping containing trained
models, histories, task matrices, diagnostics, and recovery metadata. Development mode
evaluates validation data only. Legacy and authenticated confirmation modes also evaluate
the held-out test split. Enabling ``use_ensemble_accuracy`` makes task-balanced
EnsembleAccuracy matrices the source of continual metrics; ordinary cumulative accuracy is
example-weighted.

The task runner mutates model weights and runtime random/dtype state. Plotting, callback
artifacts, and checkpoint writes depend on their explicit controls. Importing this module
defines these APIs; it does not start an experiment.
"""

from __future__ import annotations

import tensorflow as tf

import numpy as np

import yaml

from copy import deepcopy
from contextlib import contextmanager, nullcontext

from pathlib import Path

import time
import warnings

from collections.abc import Callable, Iterator, Mapping, Sequence

from common.config import Config, normalize_training_task, resolve_continual_schedule
from common.utils import CL_plot
from common.model_builder import (
    get_model, 
    copy_model, 
    get_callbacks, 
    validate_progressive_classifier_growth
)
from common.replay_buffer import (
    ReplayBuffer, 
    _balanced_generation_labels, 
    _cached_replay_candidates, 
    _replay_cache_path, 
    _restore_replay_label_shape, 
    _sample_exact_rows
)
from common.dataloader import get_dataset, _limit_samples, _pad_images
from common.mechanistic import (
    BALANCED_SCORED_REPLAY, 
    REPLAY_SELECTIONS, 
    SCORED_REPLAY, 
    calibration_metrics, 
    class_centroid_drift, 
    linear_cka, 
    replay_quality_metrics, 
    select_replay_candidates
)
from common.continual_reporting import (
    check_task_average_accuracy, 
    continual_metrics as _continual_metrics, 
    observed_mean as _observed_mean, 
    replay_metric_history, 
    task_accuracy_summaries as _task_accuracy_summaries, 
    write_replay_metrics_csv
)
from common.runtime import configure_runtime, derive_seed
from common.replay_diagnostics import generated_sample_variation
from common.replay_evaluation import FEATURE_METRICS, GeneratedReplayEvaluator
from common.replay_preview import show_generated_replay
from common.recovery import (
    save_task_progress, 
    _array_recovery_descriptor, 
    _artifact_recovery_descriptor, 
    _model_topology_descriptor, 
    _model_weight_descriptor, 
    _progressive_depth_specs, 
    _qualified_name, 
    _recovery_descriptor, 
    _trackable_topology_descriptor, 
    callback_recovery_descriptor, 
    callback_recovery_state, 
    compile_recovery_descriptor, 
    capture_rng_state, 
    fingerprint_state, 
    load_task_checkpoint, 
    optimizer_learning_rate_state, 
    restore_replay_buffer, 
    restore_rng_state, 
    restore_callback_recovery_state, 
    restore_optimizer_learning_rate_state, 
    save_task_checkpoint, 
    validate_checkpoint_destination
)
from common.keras_compat import optimizer_iterations
from common.current_task_teacher import (
    annotate_teacher_task_classes, 
    make_current_task_teacher, 
    student_task_class_ids
)

from autoencoder import VariationalAutoencoder, VAEClassifier

from diffusion import (
    TeacherName, 
    DiffusionModel, 
    DiffusionClassifier, 
    DiffusionClassifierV2, 
    DiffusionTransformer, 
    DiTClassifier, 
    DiTDecoder, 
    DiTEncoderDecoder, 
    DiTEncoderDecoderClassifier, 
    UNet, 
    UNetClassifier
)
from diffusion.models.wrapper.teacher_rebuild import restore_teacher_trainability


DatasetArrays = tuple[
    np.ndarray, np.ndarray, np.ndarray | None, 
    np.ndarray | None, np.ndarray, np.ndarray
]
DatasetLoader = Callable[..., DatasetArrays]


def _fresh_optimizer(value: object) -> object:
    """Clone a configured Keras optimizer for an independent continual run.

    Only instances are cloned. Names and other specifications are forwarded to Keras
    unchanged. Serialization preserves optimizer configuration, not learned slot values or
    iteration state; the caller's optimizer is not trained in place.

    Args:
        value (object): Optimizer instance or another accepted compile specification, such
            as an optimizer name.

    Returns:
        object: A newly deserialized optimizer for a Keras instance; otherwise the original
        value.

    Raises:
        Exception: Keras serialization/deserialization errors propagate when the
            configured optimizer cannot be reconstructed.
    """

    # Pass optimizer names and other non-instance specifications through unchanged.
    if not isinstance(value, tf.keras.optimizers.Optimizer):
        return value

    return tf.keras.optimizers.deserialize(tf.keras.optimizers.serialize(value))


def _optimizer_iteration_metrics(
    classifier: tf.keras.Model | None, 
    generative_model: tf.keras.Model | None
) -> dict[str, int]:
    """Read optimizer update counters for the active model roles.

    Counters are read eagerly without changing model or optimizer state. Shared optimizer
    objects may appear under multiple role names.

    Args:
        classifier (tf.keras.Model | None): Standalone or attached classifier head; None
            omits this role.
        generative_model (tf.keras.Model | None): Replay model or wrapper; None omits this
            role.

    Returns:
        dict[str, int]: Counters keyed as ``<role>_<attribute>``, where role is
        ``classifier``, ``replay``, ``teacher``, or an attached
        ``classifier_teacher``/``noise_teacher`` role. Attribute is an available ``optimizer``,
        ``gen_optimizer``, or ``clf_optimizer``. Missing counters contribute no entry.

    Raises:
        ValueError: If an attached trainable specialist cannot resolve its training owner.
    """

    counters = {}
    owners = [("classifier", classifier), ("replay", generative_model), 
              ("teacher", getattr(generative_model, "_teacher_model", None))]
    # Supplied current specialists retain independent optimization counters.
    if isinstance(generative_model, DiffusionModel) and generative_model.trainable_teacher:
        owners.extend((name + "_teacher", generative_model.get_teacher_model(name))
                      for name in generative_model.get_teacher_names()
                      if name not in ("previous", "current")
                      and generative_model.get_teacher_network(name) is not None)
    for role, model in owners:
        # An absent classifier or generator has no optimizer counters to record.
        if model is None:
            continue

        for attribute in ("optimizer", "gen_optimizer", "clf_optimizer"):
            optimizer = getattr(model, attribute, None)

            iterations = optimizer_iterations(optimizer)
            # Skip optimizer attributes that expose no iteration counter.
            if iterations is None:
                continue

            counters[f"{role}_{attribute}"] = int(iterations.numpy())

    return counters


def _reset_task_optimizer(
    model: tf.keras.Model, 
    task_index: int, 
    steps_per_epoch: int, 
    epochs: int
) -> dict[str, object]:
    """Clone optimizer configuration and resize a cosine schedule for the active task.

    Learned model weights and compile settings carry forward; optimizer variables do
    not. A CosineDecay schedule spans the maximum task batch budget, including any
    configured warmup. Constant rates and other schedules retain their configuration.

    Args:
        model (tf.keras.Model): Compiled student whose optimizer is replaced.
        task_index (int): Zero-based task index in the resolved schedule.
        steps_per_epoch (int): Actual fit-batch budget, including partial batches.
        epochs (int): Maximum epoch budget before optional early stopping.

    Returns:
        dict[str, object]: Task budget and serialized optimizer configuration.

    Raises:
        ValueError: The model is not compiled or cosine warmup exhausts the task budget.
        Exception: Keras optimizer serialization/deserialization errors propagate.
    """

    compile_config = model.get_compile_config()
    # The original compile contract owns the loss and execution settings.
    if not compile_config:
        raise ValueError("Per-task optimizer replacement requires a compiled model.")
    optimizer_config = tf.keras.optimizers.serialize(model.optimizer)
    schedule_owner = optimizer_config
    # Loss scaling owns separate state; its inner optimizer owns the learning-rate policy.
    while schedule_owner.get("class_name") == "LossScaleOptimizer":
        schedule_owner = schedule_owner["config"]["inner_optimizer"]
    learning_rate = schedule_owner["config"].get("learning_rate")
    maximum_updates = int(steps_per_epoch * epochs)
    # Only cosine decay defines the task-length annealing policy owned here.
    if isinstance(learning_rate, dict) and learning_rate.get("class_name") == "CosineDecay":
        schedule_config = learning_rate["config"]
        warmup_steps = schedule_config.get("warmup_steps", 0) \
            if schedule_config.get("warmup_target") is not None else 0
        decay_steps = maximum_updates - warmup_steps
        # Preserve warmup while requiring a nonempty decay interval within this task.
        if decay_steps <= 0:
            raise ValueError("CosineDecay warmup must leave decay steps within the task budget.")
        schedule_config["decay_steps"] = decay_steps
    optimizer = tf.keras.optimizers.deserialize(optimizer_config)
    compile_config = tf.keras.utils.deserialize_keras_object(compile_config)
    compile_config["optimizer"] = optimizer
    model.compile(**compile_config)
    return {
        "task_index": task_index, 
        "steps_per_epoch": int(steps_per_epoch), 
        "epochs": int(epochs), 
        "maximum_updates": maximum_updates, 
        "optimizer": tf.keras.optimizers.serialize(model.optimizer)
    }


def _finite_fixed_step_dataset(
    dataset: tf.data.Dataset, 
    steps_per_epoch: int, 
    epochs: int
) -> tf.data.Dataset:
    """Repeat a finite dataset to supply a requested fit-batch budget.

    The requested budget is at least one batch. A known finite source retains at least one
    complete pass, even when the requested batch count is smaller, so wrapper label
    discovery can see every source class. Unknown cardinality uses the requested budget. An
    empty source remains empty. A source configured to reshuffle on iteration can change
    order on repetition. This helper does not batch, introduce shuffling, or materialize
    data. Fit callbacks may stop before the requested budget is consumed.

    Args:
        dataset (tf.data.Dataset): Re-iterable finite batched training dataset; repetition
            preserves its element structure and shuffle policy.
        steps_per_epoch (int): Requested fit batches per epoch; used to compute the repeated
            batch budget.
        epochs (int): Epoch count for the active ordinary or progressive phase.

    Returns:
        tf.data.Dataset: A repeated stream bounded by take(), with the original element
        specification.

    Raises:
        None.
    """

    required_batches = max(int(steps_per_epoch) * max(int(epochs), 1), 1)
    source_batches = int(tf.data.experimental.cardinality(dataset).numpy())
    # A known finite source must retain a full pass for label discovery.
    if source_batches >= 0:
        required_batches = max(required_batches, source_batches)
    return dataset.repeat().take(required_batches)


def _validate_supplied_model_runtime(
    model: tf.keras.Model | None, 
    role: str, 
    seed: int | None
) -> None:
    """Check that a caller-built model agrees with the requested master seed.

    Only an explicit ``seed`` attribute is checked. A missing or mismatched value on such a
    component cannot be repaired by reseeding after weight initialization. This helper
    checks seeds, not dtype policy or model architecture.

    Args:
        model (tf.keras.Model | None): Prebuilt model or None; a wrapped Keras network is
            inspected as well.
        role (str): Human-readable model role included in an incompatibility message.
        seed (int | None): Required experiment seed, or None to impose no seed contract.

    Returns:
        None: Models without declared seeds, absent models, and matching models pass without
        mutation.

    Raises:
        ValueError: An explicitly seeded component does not match the requested seed.
    """

    # An unseeded experiment imposes no model-seed contract.
    if model is None or seed is None:
        return

    seeded_components = [(role, model)]
    raw_network = getattr(model, "network", None)
    # Wrapped models also carry a raw network whose seed must agree.
    if isinstance(raw_network, tf.keras.Model):
        seeded_components.append((role + " raw network", raw_network))

    for component_role, component in seeded_components:
        # Components without an explicit seed do not declare a seed contract.
        if not hasattr(component, "seed"):
            continue

        component_seed = getattr(component, "seed")
        # Reject a missing or mismatched seed on an explicitly seeded component.
        if component_seed is None or int(component_seed) != int(seed):
            raise ValueError(
                f"{component_role} was built with seed {component_seed!r}, "
                f"but the continual experiment requires seed {seed}. Build "
                "the model through get_model/config or reconstruct it with "
                "the same seed before starting continual learning."
            )


def _derive_generative_callback_seed(
    task_seed: int | None, 
    callback_seed: int | None, 
    task_index: int, 
    callback_index: int, 
    callback: object
) -> int | None:
    """Derive a stable task-local random stream for one generative callback.

    Experiment-seeded and callback-only runs use distinct derivation namespaces. The
    callback object itself is not changed.

    Args:
        task_seed (int | None): Derived experiment task seed; when present it takes
            precedence over the callback seed.
        callback_seed (int | None): Callback-owned base seed used only when the experiment
            supplies no task seed.
        task_index (int): Zero-based task position, included in the callback-only seed
            route.
        callback_index (int): Stable position in the configured generative callback list.
        callback (object): Callback object whose qualified type name separates random
            streams.

    Returns:
        int | None: Deterministic child seed, or None when neither seed source is specified.

    Raises:
        ValueError: If the selected task/callback seed is outside the supported interval.
    """

    callback_name = _qualified_name(callback)
    # Preserve the established experiment-seeded callback stream exactly.
    if task_seed is not None:
        return derive_seed(
            task_seed, 
            "generative_callback", 
            callback_index, 
            callback_name
        )
    # Without an experiment seed, derive the stream from the callback's own seed.
    if callback_seed is not None:
        return derive_seed(
            callback_seed, 
            "continual_task", 
            task_index, 
            "generative_callback", 
            callback_index, 
            callback_name
        )

    return None


def _reset_task_random_streams(
    model: tf.keras.Model | None, 
    task_seed: int | None
) -> None:
    """Reset cached execution functions and stochastic component streams for a task.

    Traversal follows layers and TensorFlow tracked modules while visiting shared objects
    once. Keras train/test/predict functions are cleared; explicit task seeds reset legacy
    random-layer generators and repository layer seeds. The wrapper seed and VAE
    reparameterization seed are also updated when present. Weights and optimizer slots are
    retained. This compensates for Python tracing counters that TensorFlow checkpoints do
    not save.

    Args:
        model (tf.keras.Model | None): Model tree to reset; None performs no work.
        task_seed (int | None): Task master seed; None clears model execution caches without
            installing derived seeds.

    Returns:
        None: The supplied model, nested models, and discovered stochastic layers are
        updated in place.

    Raises:
        ValueError: If a task seed or a delegated stream reset is invalid.
    """

    # An absent optional model has no random streams to reset.
    if model is None:
        return

    components = []
    pending = [model]
    discovered: set[int] = set()
    while pending:
        component = pending.pop()
        # Skip shared components already visited through another parent.
        if id(component) in discovered:
            continue

        discovered.add(id(component))
        components.append(component)
        children = list(getattr(component, "layers", ()))
        # Keras 3 tracks nested Layers separately from TensorFlow modules.
        children.extend(getattr(component, "_layers", ()))
        # Traverse tracked TensorFlow modules; ignore scalar and metadata trackables.
        children.extend(
            child for child in getattr(component, "_self_tracked_trackables", ())
            if isinstance(child, tf.Module)
        )
        pending.extend(reversed(children))

    # Reset children first so a parent's named stream seeds remain authoritative.
    # Retain the original traversal indices used to derive component seeds.
    for component_index, component in reversed(list(enumerate(components))):
        # Keras models need cached functions cleared before task-specific retracing.
        if isinstance(component, tf.keras.Model):
            component.train_function = None
            component.test_function = None
            component.predict_function = None

        component_seed = derive_seed(
            task_seed, 
            "keras_random_component", 
            component_index, 
            _qualified_name(component)
        )
        random_generator = getattr(component, "_random_generator", None)
        seed_generator = getattr(component, "seed_generator", None)
        # Native Keras random layers expose a checkpointed seed/counter pair.
        if seed_generator is not None and component_seed is not None:
            seed_generator.state.assign([component_seed, 0])

        # Seeded Keras random layers carry a private generator counter to reset.
        if random_generator is not None and component_seed is not None:
            # Legacy Keras random layers increment this private Python counter
            # while tracing; checkpoints intentionally omit it.
            random_generator._seed = component_seed
            generator = getattr(random_generator, "_generator", None)
            # Reset the underlying TensorFlow generator when that reset API exists.
            if generator is not None and hasattr(generator, "reset_from_seed"):
                generator.reset_from_seed(component_seed)

        # Reset repository stochastic layers such as DropPath, which use their
        # public seed directly instead of Keras BaseRandomLayer.
        if component_seed is not None and random_generator is None \
        and hasattr(component, "seed"):
            reset_seed = getattr(component, "reset_seed", None)
            # Repository stochastic layers reset their own counters through this API.
            if callable(reset_seed):
                reset_seed(component_seed)
            # Other layers retain the task seed in their serializable configuration.
            else:
                component.seed = component_seed

    # Propagate a defined task seed to wrappers exposing a public seed.
    if task_seed is not None and hasattr(model, "seed"):
        reset_seed = getattr(model, "reset_seed", None)
        # Wrappers with reset APIs own named independent random streams.
        if callable(reset_seed):
            reset_seed(int(task_seed))
        # Models without a reset API still retain the authoritative task seed.
        else:
            model.seed = int(task_seed)

    # VAEs with a reparameterization stream receive a separate derived seed.
    if task_seed is not None and hasattr(model, "reparameterization_seed"):
        model.reparameterization_seed = derive_seed(
            task_seed, 
            "vae", 
            "reparameterization"
        )

        # The serializable sampling layer owns the Keras 3 graph's live seed.
        if isinstance(model, VariationalAutoencoder):
            model.encoder.get_layer("z_sample").reset_seed(model.reparameterization_seed)


def _label_ids(labels: np.ndarray | None) -> np.ndarray | None:
    """Read sparse or one-hot labels as a flat class-ID vector.

    This helper only changes label representation. It does not remap class vocabulary,
    validate probability values, or force an integer dtype.

    Args:
        labels (np.ndarray | None): Sparse vector, sparse single-column array, multi-column
            one-hot/probability array, or None.

    Returns:
        np.ndarray | None: Argmax IDs for multiple columns, flattened values otherwise, or
        None for missing labels. The result has shape [N]; argmax uses
        NumPy integer indices (normally int64), while sparse inputs retain dtype.

    Raises:
        None.
    """

    # An absent split has no labels to convert.
    if labels is None:
        return None
    labels = np.asarray(labels)
    # Decode one-hot rows with argmax; flatten sparse and column-vector labels.
    return labels.argmax(axis=-1) if labels.ndim > 1 and labels.shape[-1] > 1 \
        else labels.reshape(-1)


def _matched_current_class_count(labels: np.ndarray, classes: Sequence[int]) -> int:
    """Require one positive current-data count shared by the requested classes.

    Args:
        labels (np.ndarray): Permitted training labels, sparse or one-hot. Other
            classes may be present when validating the complete stream before fitting.
        classes (Sequence[int]): Current task's class IDs in the remapped vocabulary.

    Returns:
        count (int): Exact number of permitted real examples per current class.

    Raises:
        ValueError: If any class is absent or current class counts are unequal.
    """

    ids = _label_ids(labels)
    counts = [int(np.count_nonzero(ids == class_id)) for class_id in classes]
    # Matching old classes cannot balance absent or unequal current-class pools.
    if not counts or min(counts) <= 0 or len(set(counts)) != 1:
        raise ValueError(
            "match_current replay requires equal positive current-class counts "
            "after the training/validation split and sample caps; got "
            + str(dict(zip(map(int, classes), counts))) + "."
        )
    return counts[0]


def _select_classes(
    x: np.ndarray, 
    y: np.ndarray, 
    classes: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Select examples belonging to specified classes without changing their representation.

    Class membership uses sparse IDs or the argmax of multi-column labels; preprocessing and
    class numbering remain unchanged.

    Args:
        x (np.ndarray): Input array with one row per label.
        y (np.ndarray): Aligned sparse or one-hot label array.
        classes (Sequence[int]): Class IDs to retain in the labels' current vocabulary.

    Returns:
        tuple[np.ndarray, np.ndarray]: Selected inputs and labels in original row order,
        preserving both input dtypes, trailing feature shapes, and label representation. No matches return empty arrays
        with the corresponding trailing dimensions.

    Raises:
        IndexError: If the input and label arrays have different leading lengths.
    """

    selected = np.isin(_label_ids(y), classes)
    return np.asarray(x)[selected], np.asarray(y)[selected]


def _remap_continual_labels(
    labels: np.ndarray | None, 
    class_order: Sequence[int], 
    onehot_labels: bool
) -> np.ndarray | None:
    """Map original dataset classes to contiguous positions in the continual schedule.

    All supplied labels must belong to the schedule. This establishes the same dense
    vocabulary for training, replay, and task evaluation.

    Args:
        labels (np.ndarray | None): Sparse label array, or a multi-column label array when
            onehot_labels=True; None denotes an absent split.
        class_order (Sequence[int]): Original class IDs in their definitive introduction
            order.
        onehot_labels (bool): True emits one-hot rows of total scheduled width; False
            restores the input sparse shape and dtype.

    Returns:
        remapped_labels (np.ndarray | None): Remapped labels in schedule order,
            or None for an absent split. Sparse labels retain their input shape
            and dtype; one-hot output has shape ``(N, len(class_order))`` and
            the input label dtype, including when ``N == 0``.

    Raises:
        ValueError: A dataset row contains an original label absent from class_order.
    """

    # Keep missing validation labels absent during schedule remapping.
    if labels is None:
        return None

    label_array = np.asarray(labels)
    label_ids = _label_ids(label_array)
    mapping = {label: index for index, label in enumerate(class_order)}
    try:
        remapped = np.asarray(
            [mapping[label.item()] for label in label_ids], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(
            f"Dataset returned unscheduled class label {error.args[0]!r}."
        ) from error

    # Recreate one-hot rows only when the loader requested one-hot labels.
    if onehot_labels:
        return np.eye(len(class_order), dtype=label_array.dtype)[remapped]

    return remapped.astype(label_array.dtype).reshape(label_array.shape)


@contextmanager
def _task_readout_random_streams(model: tf.keras.Model, network: tf.keras.Model, seed: int) -> Iterator[None]:
    """Isolate a task readout and pair the native inference draws of matching raw and EMA branches."""

    from common.random import SeedStream
    from common.trainer import _report_evaluation_random_streams


    globals_before = capture_rng_state()
    saved = {}
    try:
        # A standalone Keras classifier can own metrics independent of the wrapper.
        for owner in (model, network):
            for variable in getattr(owner, "metrics_variables", ()):
                # The wrapper and its network can expose the same metric variable.
                if id(variable) not in saved:
                    saved[id(variable)] = (variable, variable.numpy().copy())
        # Some variational layers sample even in inference mode. Corresponding
        # layers across raw and EMA use the same draws regardless of training history.
        for index, layer in enumerate(network._flatten_layers()):
            # Native variational layers draw from project-managed PHILOX counters.
            if isinstance(layer, SeedStream):
                variable = layer.state
                saved[id(variable)] = (variable, variable.numpy().copy())
                variable.assign([0, 0, derive_seed(seed, "native_stream", index)])
            for offset, generator in enumerate(getattr(layer, "_seed_generators", ())):
                variable = generator.state
                # A Keras random generator may be tracked by several nested layers.
                if id(variable) not in saved:
                    saved[id(variable)] = (variable, variable.numpy().copy())
                    variable.assign([derive_seed(seed, "keras_stream", index, offset), 0])
        with _report_evaluation_random_streams(model, seed):
            yield
    finally:
        for variable, original in saved.values():
            variable.assign(original)
        restore_rng_state(globals_before)


def _predict_diffusion_classes(
    model: DiffusionClassifier, 
    x: np.ndarray, 
    y: np.ndarray, 
    batch_size: int, 
    verbose: bool = False
) -> np.ndarray:
    """Predict primary-head class scores using the wrapper-selected evaluation network.

    V1 follows its configured classifier evaluation corruption, retaining clean
    timestep-zero inputs when no explicit noisy cap is active. V2 applies its
    configured classifier test-noising cap through prep_clfv2_inputs. Both select raw or EMA through
    model.test_network_name and call predict_class with training=False. Inputs must be
    nonempty; task orchestration skips empty evaluation splits. This is ordinary inference,
    not timestep ensembling or a combined-head metric.

    Args:
        model (DiffusionClassifier): DiffusionClassifier or V2 wrapper with its current
            vocabulary and test-network selector.
        x (np.ndarray): Raw pixel array [N, H, W] or [N, H, W, C], usually
            uint8 in [0,255]; the wrapper owns preprocessing.
        y (np.ndarray): Aligned sparse class IDs; V2 uses these while preparing classifier
            inputs.
        batch_size (int): Maximum examples per inference call; must permit positive range
            steps.
        verbose (bool): Print each completed classifier inference batch.

    Returns:
        np.ndarray: Concatenated primary class scores shaped [N, current_class_count]
        in the network classifier output dtype; these are not remapped dataset IDs.

    Raises:
        ValueError: If batch_size is zero, no prediction batches exist, or the wrapper/network rejects an input shape or class mapping.
    """

    return _predict_diffusion_classes_on_network(model, x, y, batch_size, model.test_network_name, verbose=verbose)


def _predict_diffusion_classes_on_network(
    model: DiffusionClassifier, x: np.ndarray, y: np.ndarray, batch_size: int, network_name: str, verbose: bool = False
) -> np.ndarray:
    """Run one primary-head prediction per image with the selected native branch.

    Args:
        model (DiffusionClassifier): V1 or V2 wrapper supplying preprocessing
            and the configured evaluation corruption.
        x (np.ndarray): Nonempty batch of raw images in loader coordinates.
        y (np.ndarray): Aligned sparse labels used when preparing V2 inputs.
        batch_size (int): Maximum images per prediction call.
        network_name (str): Wrapper branch passed to get_network.
        verbose (bool): Display image progress. Default False.

    Returns:
        np.ndarray: Concatenated class scores with one row per image and one
            column per active classifier output, in the network's output dtype.
    """

    y = np.asarray(y).reshape(-1)
    network = model.get_network(network_name)
    predictions = []
    progress = tf.keras.utils.Progbar(len(x), unit_name="image") if verbose else None

    for start in range(0, len(x), batch_size):
        end = start + batch_size
        x_batch = x[start:end]

        # V2 prepares classifier inputs with its configured test-time noising limit.
        if isinstance(model, DiffusionClassifierV2):
            t_batch, x_batch, null_labels, _ = model.prep_clfv2_inputs(
                (x_batch, y[start: end]), 
                model.clf_test_noisified_max_timesteps
            )
        # V1 uses the same classifier corruption selector as wrapper evaluation.
        else:
            x_batch = model.preprocess(x_batch)
            # Unchannelled grayscale batches retain the raw network image rank.
            if x_batch.shape.rank == 3:
                x_batch = x_batch[..., None]
            # An explicit classifier cap owns its draw; default/clean policies stay exact.
            if model._classifier_noising_enabled(training=False):
                x_batch, _, t_batch = model.noisify(
                    x_batch, min_timesteps=0, max_timesteps=model.clf_test_noisified_max_timesteps
                )
            # Omitted caps and clean input policies preserve legacy clean inference.
            else:
                t_batch = np.zeros(tuple([len(x_batch)]), dtype="int32")
            null_labels = np.zeros(tuple([len(x_batch)]), dtype="uint8")

        predictions.append(network.predict_class(
            (x_batch, t_batch, null_labels), 
            max_encoder_num=None, 
            training=False
        ).numpy())
        # Keras controls the refresh interval for this native inference loop.
        if progress is not None:
            progress.update(min(end, len(x)))

    return np.concatenate(predictions, axis=0)


def _ordinary_accuracy_row(
    model: tf.keras.Model, inputs: np.ndarray, labels: np.ndarray, learned_groups: Sequence[Sequence[int]], 
    total_group_num: int, batch_size: int, diffusion_classifier: bool, verbose: bool | int, network_name: str | None = None
) -> tuple[float, list[float]]:
    """Score the classifier and return example-weighted and per-task accuracies.

    Args:
        model (tf.keras.Model): Standalone classifier or attached diffusion classifier.
        inputs (np.ndarray): Aligned observations in the model's evaluation coordinates.
        labels (np.ndarray): Sparse or one-hot targets accepted by _label_ids.
        learned_groups (Sequence[Sequence[int]]): Class IDs in each learned task.
        total_group_num (int): Full row width, including any future tasks.
        batch_size (int): Prediction chunk size for the diffusion branch.
        diffusion_classifier (bool): Use wrapper inference and map target IDs to
            head columns when true. Otherwise use the model's predict method.
        verbose (bool | int): Inference progress setting.
        network_name (str | None): Select a native diffusion branch. None uses the wrapper's configured test branch.

    Returns:
        tuple[float, list[float]]: Fraction correct across all examples and a
            task-ordered row with NaN for groups without observations.
    """

    label_ids = _label_ids(labels)
    # A diffusion classifier can map dataset class IDs into a different output-column order.
    if diffusion_classifier:
        # Preserve default routing when a specific native copy was not requested.
        if network_name is None:
            predictions = _predict_diffusion_classes(model, inputs, label_ids, batch_size, verbose=verbose)
        else:  # Score the other native copy without changing the model's evaluation policy.
            predictions = _predict_diffusion_classes_on_network(model, inputs, label_ids, batch_size, network_name, verbose=verbose)
        target_ids = np.asarray(model._map_classes(tf.convert_to_tensor(label_ids)))
    # A standalone classifier uses the dataset's class IDs directly.
    else:
        predictions = model.predict(inputs, verbose=verbose)
        target_ids = label_ids
    return _accuracy_by_task(np.argmax(predictions, axis=-1) == target_ids, label_ids, learned_groups, total_group_num)


def _accuracy_by_task(correct: np.ndarray, label_ids: np.ndarray, learned_groups: Sequence[Sequence[int]], 
                      total_group_num: int) -> tuple[float, list[float]]:
    """Aggregate aligned Boolean correctness values into task accuracies.

    Args:
        correct (np.ndarray): One correctness value per observation.
        label_ids (np.ndarray): Class IDs aligned with correct.
        learned_groups (Sequence[Sequence[int]]): Class sets in task order.
        total_group_num (int): Number of entries in the returned row.

    Returns:
        tuple[float, list[float]]: Mean over observations and one mean per
            observed task. Unseen groups and groups without examples yield NaN.
    """

    row = [np.nan] * total_group_num
    for group_index, group in enumerate(learned_groups):
        selected = np.isin(label_ids, group)
        # A group with no validation examples has no observed accuracy.
        if np.any(selected):
            row[group_index] = float(np.mean(correct[selected]))
    return float(np.mean(correct)), row


def _task_readout_modes(
    model: tf.keras.Model | None, attached_classifier: bool, evaluate_ensemble: bool, 
    ensemble_options: Mapping[str, object], overrides: Mapping[str, bool | None]
) -> tuple[str, str, list[str]]:
    """Resolve the legacy primary branches and the task readouts actually requested."""

    has_ensemble = isinstance(model, DiffusionClassifier)
    has_ema = has_ensemble and model.use_ema
    test_branch = getattr(model, "test_network_name", "raw")
    ordinary_branch = test_branch if attached_classifier and has_ema else "raw"
    ensemble_branch = ensemble_options.get("network_name", test_branch)
    # Existing EMA selectors resolve to the raw network on wrappers created without an EMA copy.
    if ensemble_branch == "ema" and not has_ema:
        ensemble_branch = "raw"
    ordinary_mode = f"{ordinary_branch}_single_pass"
    ensemble_mode = f"{ensemble_branch}_ensemble"
    if evaluate_ensemble and ensemble_branch not in ("raw", "ema"):  # Legacy selectors identify a single native branch.
        raise ValueError("Ensemble accuracy network_name must be raw or ema.")
    modes = []
    for mode, override in overrides.items():
        # A null switch inherits its previous selection; all other choices are actual booleans.
        if override is not None and not isinstance(override, (bool, np.bool_)):
            raise TypeError(f"evaluate_task_{mode} must be a boolean or None.")
        enabled = (mode == ordinary_mode or (evaluate_ensemble and mode == ensemble_mode)) if override is None else override
        if not enabled:  # Disabled paths must never reach inference.
            continue
        if mode.endswith("_ensemble") and not has_ensemble:  # Only a diffusion classifier owns timestep predictions.
            raise ValueError(f"{mode} requires a DiffusionClassifier or DiffusionClassifierV2.")
        if mode.startswith("ema_") and not has_ema:  # An explicit EMA request cannot be filled with raw predictions.
            raise ValueError(f"{mode} requires an available EMA network.")
        if mode == "ema_single_pass" and not attached_classifier:  # Standalone classifiers supply the raw readout.
            raise ValueError("ema_single_pass requires the attached EMA diffusion classifier.")
        modes.append(mode)
    return ordinary_mode, ensemble_mode, modes


def _ensemble_accuracy_row(
    model: DiffusionClassifier, 
    x: np.ndarray, 
    y: np.ndarray, 
    learned_groups: Sequence[Sequence[int]], 
    total_group_num: int, 
    batch_size: int, 
    options: dict[str, object], 
    verbose: bool | int, 
    seed: int | None
) -> list[float]:
    """Evaluate timestep-ensemble accuracy separately for the learned task groups.

    Each group gets an unshuffled raw-image dataset. Options are copied before a
    fallback seed is inserted, so the caller mapping is unchanged. The returned row is later
    macro-averaged across tasks, not weighted by group size.

    Args:
        model (DiffusionClassifier): Diffusion classifier wrapper exposing
            evaluate_ensemble_accuracy.
        x (np.ndarray): Loader-space images from one evaluation split.
        y (np.ndarray): Aligned sparse or one-hot labels in the dense scheduled vocabulary.
        learned_groups (Sequence[Sequence[int]]): Already introduced task groups, in
            schedule order.
        total_group_num (int): Width of the full continual accuracy matrix, including future
            tasks.
        batch_size (int): Evaluation dataset batch size; final partial batches are retained.
        options (dict[str, object]): EnsembleAccuracy options such as network_name, max_t,
            weighting, head coefficients, compute mode, and seed.
        verbose (bool | int): Whether each wrapper ensemble evaluation prints progress.
        seed (int | None): Fallback ensemble seed used only when options has no non-None
            seed.

    Returns:
        list[float]: One scalar per scheduled task. Observed learned groups receive their
        actual ensemble accuracy; future or empty groups remain NaN.

    Raises:
        ValueError: If ensemble options or the wrapper input/label contract are invalid.
        IndexError: If learned_groups exceeds total_group_num or labels do not align with images.
    """

    label_ids = _label_ids(y)
    row = [np.nan] * total_group_num
    ensemble_options = dict(options)
    ensemble_options["verbose"] = bool(verbose)

    # Use the task-derived ensemble seed only when no explicit seed was supplied.
    if ensemble_options.get("seed") is None:
        ensemble_options["seed"] = seed

    for group_index, group in enumerate(learned_groups):
        selected = np.isin(label_ids, group)
        # A task group absent from this split retains its unavailable accuracy cell.
        if not np.any(selected):
            continue

        dataset = get_dataset(
            x[selected], 
            label_ids[selected], 
            shuffle_buffer=0, 
            batch_size=batch_size, 
            drop_remainder=False
        )
        row[group_index] = model.evaluate_ensemble_accuracy(
            dataset, 
            **ensemble_options
        )

    return row


def _has_classifier_distillation_objective(model: DiffusionModel) -> bool:
    """Inspect configured classifier teacher terms before task teachers are attached.

    A positive classifier-KD coefficient enables its explicit prediction loss.
    Token KD additionally requires at least one constructed classifier regularizer
    target; unused regularizer options alone cannot establish a learning objective.
    Role weights and teacher availability are checked by the calling lifecycle.

    Args:
        model (DiffusionModel): Diffusion wrapper with scalar coefficients and raw
            network configuration. Generator-only wrappers have no classifier KD.

    Returns:
        bool: True for positive classifier KD or an actual positive teacher-trained
        classifier-token loss. Reads eager coefficients without changing state.

    Raises:
        None.
    """

    # Plain denoisers have no classifier prediction or token-regularizer objective.
    if not isinstance(model, DiffusionClassifier):
        return False
    regularizer_kwargs = getattr(model.network, "clf_cls_token_regularizer_kwargs", None)
    # Networks lacking classifier-specific options retain the shared configuration.
    if regularizer_kwargs is None:
        regularizer_kwargs = getattr(model.network, "cls_token_regularizer_kwargs", {})
    token_targets = getattr(model.network, "clf_cls_token_regularizer_ids", ()) or ()
    return float(tf.keras.backend.get_value(model.clf_distil_loss_coef)) > 0. or (
        bool(token_targets)
        and float(tf.keras.backend.get_value(model.ctr_loss_coef)) > 0.
        and regularizer_kwargs.get("train_type", "normal") in ("distil", "both")
    )


def _has_positive_distillation_objective(
    model: DiffusionModel, dual_teacher_distillation: bool = False, 
    previous_teacher_available: bool = True
) -> bool:
    """Determine whether a diffusion wrapper has an active teacher-dependent loss.

    Regularizer training modes distil and both require teacher output; normal mode does not.
    Classifier-specific regularizer kwargs take precedence over the raw network's generic
    token-regularizer settings, and token KD needs actual classifier regularizer targets.
    Coefficients are read eagerly and are not changed.

    Args:
        model (DiffusionModel): Compiled diffusion wrapper with noise, classification, and
            token-regularizer coefficients.
        dual_teacher_distillation (bool): Whether the task lifecycle will construct
            a current teacher even when none is attached yet.
            Defaults to ``False``.
        previous_teacher_available (bool): True includes the previous role, including
            a planned future snapshot. False excludes that role when checking a
            no-KD baseline without an attached or trainable previous teacher.
            Defaults to ``True``.

    Returns:
        bool: True for positive noise or classifier distillation, or a positive
        teacher-trained classifier regularizer with a positive effective role weight.

    Raises:
        None.
    """

    noise_distil_loss_coef = float(tf.keras.backend.get_value(
        model.noise_distil_loss_coef
    ))
    current_available = dual_teacher_distillation or getattr(
        model, "current_teacher_network", None
    ) is not None
    noise_available = current_available or getattr(model, "noise_teacher_network", None) is not None
    class_available = current_available or getattr(model, "classifier_teacher_network", None) is not None
    noise_role_enabled = (previous_teacher_available and
        float(getattr(model, "previous_teacher_noise_loss_weight", 1.)) > 0.) or (
        noise_available and float(getattr(model, "current_teacher_noise_loss_weight", 1.)) > 0.
    )
    class_role_enabled = (previous_teacher_available and
        float(getattr(model, "previous_teacher_clf_loss_weight", 1.)) > 0.) or (
        class_available and float(getattr(model, "current_teacher_clf_loss_weight", 1.)) > 0.
    )
    return (noise_distil_loss_coef > 0. and noise_role_enabled) or (
        _has_classifier_distillation_objective(model) and class_role_enabled
    )


def _flatten_example_rows(values: np.ndarray) -> np.ndarray:
    """Flatten feature axes while preserving the example axis, including empty splits.

    An explicit feature count allows N=0, unlike an ambiguous (0, -1) reshape. Values are
    not scaled, copied deliberately, or shuffled.

    Args:
        values (np.ndarray): Array with a leading example axis and trailing feature
            dimensions.

    Returns:
        np.ndarray: View or reshape result shaped (N, product(feature_dimensions)),
        preserving dtype.

    Raises:
        None.
    """

    array = np.asarray(values)
    feature_count = int(np.prod(array.shape[1:], dtype=np.int64))

    return array.reshape((len(array), feature_count))


def _load_continual_arrays(
    load_dataset_fn: DatasetLoader, 
    class_order: Sequence[int], 
    return_features: bool, 
    load_dataset_fn_kwargs: dict[str, object], 
    max_train_samples: int | None, 
    max_val_samples: int | None, 
    pad: int, 
    seed: int | None, 
    dataset_seed: int | None = None, 
    verbose: bool | int = False
) -> tuple[DatasetArrays, np.random.Generator]:
    """Load, cap, pad, and relabel the shared arrays used by every continual task.

    Padding uses -1 for standardize/fixed-standardize preprocessing and zero
    otherwise. Labels are
    remapped to schedule positions while preserving the requested sparse/one-hot
    representation. The returned RNG is subsequently used by the task runner and is included
    in recovery state. Sample caps preserve at least one row per present class.

    Args:
        load_dataset_fn (DatasetLoader): Loader accepting indices, return_features, verbose,
            and the supplied loader options.
        class_order (Sequence[int]): Original class IDs in resolved schedule order, used for
            filtering and dense-label remapping.
        return_features (bool): Whether to request stored features instead of ordinary
            images.
        load_dataset_fn_kwargs (dict[str, object]): Loader options including explicit
            preprocess and onehot_labels entries.
        max_train_samples (int | None): Global training-row cap; None retains all selected
            training rows.
        max_val_samples (int | None): Global validation-row cap; None retains the selected
            validation split.
        pad (int): Symmetric image border width; positive values pad images, zero leaves
            shapes unchanged.
        seed (int | None): NumPy sampling seed; None uses an independently initialized
            generator.
        dataset_seed (int | None): Optional independent seed for fixed capped cohorts.
            None preserves use of the experiment RNG for sample selection.
        verbose (bool | int): Request split and class summaries from the dataset loader.

    Returns:
        tuple[DatasetArrays, np.random.Generator]: Prepared six-array loader tuple and its
        advanced local generator. Validation may remain absent; test rows are neither
        sample-limited nor used to compute these caps.

    Raises:
        ValueError: A requested sample cap cannot retain every present class, or a label is
        outside the schedule.
    """

    (all_x_train, all_y_train, all_x_val, all_y_val, 
     all_x_test, all_y_test) = load_dataset_fn(
        indices=list(class_order), 
        return_features=return_features, 
        **{**load_dataset_fn_kwargs, "verbose": verbose}
    )

    rng = np.random.default_rng(seed)
    cohort_rng = rng if dataset_seed is None else np.random.default_rng(dataset_seed)
    all_x_train, all_y_train = _limit_samples(
        all_x_train, 
        all_y_train, 
        max_train_samples, 
        cohort_rng
    )
    # Limit validation rows only when a validation split exists.
    if all_x_val is not None:
        all_x_val, all_y_val = _limit_samples(
            all_x_val, 
            all_y_val, 
            max_val_samples, 
            cohort_rng
        )

    # Apply spatial padding only when a nonzero border was requested.
    if pad > 0:
        # Use -1 for signed loader-value borders; other preprocessing uses zero.
        pad_value = -1. if str(
            load_dataset_fn_kwargs["preprocess"]
        ).lower() in ("standardize", "fixed-standardize") else 0.
        all_x_train = _pad_images(np.asarray(all_x_train), pad, value=pad_value)
        all_x_test = _pad_images(np.asarray(all_x_test), pad, value=pad_value)
        # Pad validation images only when that optional split exists.
        if all_x_val is not None:
            all_x_val = _pad_images(np.asarray(all_x_val), pad, value=pad_value)

    # Map arbitrary original labels into classifier positions in schedule order.
    label_arrays = [
        _remap_continual_labels(
            labels, 
            class_order, 
            load_dataset_fn_kwargs["onehot_labels"]
        )
        for labels in (all_y_train, all_y_val, all_y_test)
    ]
    all_y_train, all_y_val, all_y_test = label_arrays

    return (
        (all_x_train, all_y_train, all_x_val, all_y_val, all_x_test, all_y_test), 
        rng
    )


def _sample_diffusion_replay(
    generative_model: DiffusionModel, 
    labels: np.ndarray, 
    batch_size: int, 
    empty_samples: np.ndarray, 
    seed: int | None, 
    verbose: bool | int = False
) -> np.ndarray:
    """Generate aligned replay images in bounded label-conditioned batches.

    Each sampling call maps dataset labels to student columns, uses model.test_network_name,
    and adds one to class labels when CFG
    reserves zero for the null label. No generator call occurs for an empty request.

    Args:
        generative_model (DiffusionModel): Diffusion wrapper whose selected test network
            supplies replay samples.
        labels (np.ndarray): Flat old-class IDs in the learner vocabulary, before the
            optional CFG offset.
        batch_size (int): Maximum labels per sampling call.
        empty_samples (np.ndarray): Correctly shaped empty loader array returned by identity
            when no labels are requested.
        seed (int | None): Task/candidate seed from which an independent stream is derived
            for each chunk. None is forwarded to sample, which falls back to the model seed.
        verbose (bool | int): Nonzero values print batch and reverse-step progress.
            Defaults to ``False``; the task runner supplies training verbosity.

    Returns:
        np.ndarray: Generated samples concatenated in label order, or the supplied
        empty_samples object. The wrapper sample API restores raw image values with
        its configured postprocess method; no second learner conversion is applied.
        Nonempty output is floating [N, H, W, C] in the sampler output dtype.

    Raises:
        ValueError: If batch_size is zero, a class is unavailable, or the wrapper rejects a sampling setting.
    """

    chunks = []
    batch_starts = range(0, len(labels), batch_size)
    for chunk_index, start in enumerate(batch_starts):
        chunk_labels = labels[start:start + batch_size]
        mapper = getattr(generative_model, "_map_classes", None)
        # Native dynamic wrappers map dataset labels before the optional CFG offset.
        if callable(mapper):
            chunk_labels = np.asarray(mapper(tf.convert_to_tensor(chunk_labels)))
        # Report each bounded generation batch only when progress output is enabled.
        if verbose:
            print(
                f"  Replay generation batch {chunk_index + 1}/{len(batch_starts)}"
                f"  |  examples {start + 1:,} to {start + len(chunk_labels):,} of {len(labels):,}", 
                flush=True
            )
        chunks.append(generative_model.sample(
            network_name=generative_model.test_network_name, 
            labels=chunk_labels + int(generative_model.use_cfg), 
            verbose=bool(verbose), 
            seed=derive_seed(seed, "replay_sample_chunk", chunk_index)
        ).numpy())

    # Concatenate generated replay chunks; preserve the empty sample shape otherwise.
    return np.concatenate(chunks, axis=0) if chunks else empty_samples


def _predict_teacher_probabilities(
    teacher: tf.keras.Model, 
    x: np.ndarray, 
    model: DiffusionModel, 
    batch_size: int, 
    class_mapping: Mapping[int, int] | None = None, 
    verbose: bool = False
) -> np.ndarray:
    """Score replay or probe images with a fixed native or ordinary classifier teacher.

    Images are transformed to diffusion space and evaluated at timestep zero with null
    labels and training=False. This helper does not change teacher weights, apply
    temperature scaling, or ensemble classifier heads.

    Args:
        teacher (tf.keras.Model): Frozen native predict_class network or ordinary
            image classifier, normally a previous-task snapshot.
        x (np.ndarray): Loader-space images to score, including a valid empty array.
        model (DiffusionModel): Wrapper owning the raw-to-model image conversion.
        batch_size (int): Maximum examples in each inference call.
        class_mapping (Mapping[int, int] | None): Dense learner dataset IDs mapped
            to raw output columns. None uses snapshot metadata when available.
            Defaults to ``None``.
        verbose (bool): Print each completed scoring batch.

    Returns:
        np.ndarray: Primary probabilities in dense learner dataset-label order,
        shaped (N, teacher_class_count). For N=0, an empty float32 matrix uses
        teacher.num_classes when available.

    Raises:
        ValueError: Saved or explicit mapping does not cover a dense learner
            vocabulary and every raw output column exactly once.
    """

    diffusion_x = model.preprocess(x)
    # Raw networks require an explicit final channel axis for grayscale images.
    if diffusion_x.shape.rank == 3:
        diffusion_x = diffusion_x[..., None]
    predictions = []
    progress = tf.keras.utils.Progbar(len(diffusion_x), unit_name="image") if verbose and len(diffusion_x) else None
    for start in range(0, len(diffusion_x), batch_size):
        batch = diffusion_x[start:start + batch_size]
        timesteps = np.zeros(tuple([len(batch)]), dtype="int32")
        null_labels = np.zeros(tuple([len(batch)]), dtype="uint8")
        # Image-only teachers consume restored raw pixels and validated probabilities.
        if not callable(getattr(teacher, "predict_class", None)):
            predictions.append(np.asarray(model._predict_single_teacher_labels(
                batch, timesteps, null_labels, clean_images=batch, teacher_network=teacher
            )))
        # Native snapshot teachers retain their timestep-aware prediction protocol.
        else:
            predictions.append(np.asarray(teacher.predict_class(
                (batch, timesteps, null_labels), 
                max_encoder_num=None, 
                training=False
            )))
        # Scoring calls prediction methods directly and shares Keras's throttled display.
        if progress is not None:
            progress.update(start + len(batch))

    # An empty probe retains the teacher width and the same mapping validation.
    if not predictions:
        output_width = int(getattr(teacher, "num_classes", 0) or (
            teacher.output_shape[-1] if hasattr(teacher, "output_shape") else 0
        ))
        probabilities = np.empty((0, output_width), dtype="float32")
    # Nonempty batches preserve the raw output-column order until mapping below.
    else:
        probabilities = np.concatenate(predictions, axis=0)
    mapping = class_mapping if class_mapping is not None else getattr(
        teacher, "_diffusion_seen_classes", None
    )
    # Fixed or legacy networks without mapping metadata already use dense dataset IDs.
    if not mapping:
        return probabilities
    width = probabilities.shape[1]
    # Continual scoring indexes columns with its contiguous remapped dataset labels.
    if set(mapping) != set(range(width)) or sorted(mapping.values()) != list(range(width)):
        raise ValueError("Teacher scoring requires a complete dense dataset-to-output class mapping.")
    return probabilities[:, [int(mapping[index]) for index in range(width)]]


def _resolve_baseline_controls(
    baseline: str | None, 
    generative_model: tf.keras.Model | None, 
    use_buffer: bool, 
    buffer_kwargs: dict[str, object], 
    remove_prev_classes: bool, 
    use_generative_replay: bool, 
    use_generative_model_classifier: bool, 
    use_distillation: bool
) -> tuple[str | None, bool, bool, bool, bool, bool, dict[str, object]]:
    """Translate a named continual baseline into the existing experiment switches.

    Sequential and cumulative use only a standalone classifier; cumulative keeps old real
    examples. Reservoir ER uses a bounded reservoir. VAE/diffusion replay use generator-only
    models with a standalone classifier. LwF enables an attached diffusion classifier and
    teacher learning without generated rehearsal. Joint none/replay/KD/both select the
    corresponding rehearsal and distillation switches. Without a named baseline, inputs are
    returned as supplied. The task runner also rejects active pre-attached or
    trainable teacher objectives in named no-KD controls before fitting.

    Args:
        baseline (str | None): Named baseline or None to retain all caller-selected
            switches.
        generative_model (tf.keras.Model | None): Replay generator or attached diffusion
            classifier whose family must match a named baseline.
        use_buffer (bool): Caller-selected fixed-buffer replay switch, retained only when no
            baseline overrides it.
        buffer_kwargs (dict[str, object]): Buffer settings; named reservoir_er forces
            strategy=reservoir on a copied mapping.
        remove_prev_classes (bool): Whether task training is restricted to newly introduced
            classes before replay.
        use_generative_replay (bool): Whether previously learned classes receive generated
            rehearsal rows.
        use_generative_model_classifier (bool): Whether the attached diffusion classifier
            supplies task predictions.
        use_distillation (bool): Whether completed diffusion students become frozen teachers
            for subsequent tasks.

    Returns:
        tuple: ``(baseline, remove_prev_classes, use_buffer, use_generative_replay,
        use_generative_model_classifier, use_distillation, buffer_kwargs)``. baseline is
        normalized to lowercase unless it is None.

    Raises:
        ValueError: The baseline name is unsupported or its model family contradicts the
        requested control.
    """

    # Without a named baseline, retain the caller's individual continual switches.
    if baseline is None:
        return (
            None, remove_prev_classes, use_buffer, use_generative_replay, 
            use_generative_model_classifier, use_distillation, buffer_kwargs
        )

    supported = {
        "sequential", "cumulative", "reservoir_er", "lwf", "vae_replay", 
        "diffusion_replay", "joint_none", "joint_replay", "joint_kd", 
        "joint_both"
    }
    baseline = str(baseline).lower()
    # Reject a baseline name outside the implemented research controls.
    if baseline not in supported:
        raise ValueError(f"Unsupported continual baseline: {baseline!r}.")

    buffer_kwargs = dict(buffer_kwargs)
    remove_prev_classes = baseline != "cumulative"

    use_buffer = baseline == "reservoir_er"
    use_generative_replay = baseline in (
        "vae_replay", "diffusion_replay", "joint_replay", "joint_both"
    )
    use_generative_model_classifier = baseline in (
        "lwf", "joint_none", "joint_replay", "joint_kd", "joint_both"
    )
    use_distillation = baseline in ("lwf", "joint_kd", "joint_both")
    # The reservoir baseline fixes the buffer strategy to reservoir sampling.
    if use_buffer:
        buffer_kwargs["strategy"] = "reservoir"

    # Sequential, cumulative, and reservoir controls use a standalone classifier.
    if baseline in ("sequential", "cumulative", "reservoir_er"):
        # A generator would add an undeclared treatment to a classifier-only baseline.
        if generative_model is not None:
            raise ValueError(f"{baseline} requires no generative_model.")
    # LwF and joint controls use the classifier attached to a diffusion model.
    elif use_generative_model_classifier:
        # Reject models without a supported diffusion classifier for these controls.
        if not isinstance(generative_model, (
            DiffusionClassifier, DiTClassifier, 
            DiTEncoderDecoderClassifier, UNetClassifier
        )):
            raise ValueError(f"{baseline} requires a DiffusionClassifier.")
    # VAE replay uses a generator-only VAE with a separate classifier.
    elif baseline == "vae_replay":
        # Keep this baseline generator-only; VAEClassifier adds an unmatched
        # auxiliary classifier objective and belongs in a separate ablation.
        if not isinstance(generative_model, VariationalAutoencoder) \
        or isinstance(generative_model, VAEClassifier):
            raise ValueError("vae_replay requires a generator-only VAE.")
    # Diffusion replay uses a generator-only diffusion model and separate classifier.
    elif baseline == "diffusion_replay":
        # Reject non-diffusion generators and classifier-bearing diffusion variants here.
        if not isinstance(generative_model, (
            DiffusionModel, DiTDecoder, DiTEncoderDecoder, 
            DiffusionTransformer, UNet
        )) or isinstance(generative_model, (
            DiffusionClassifier, DiTClassifier, 
            DiTEncoderDecoderClassifier, UNetClassifier
        )):
            raise ValueError(
                "diffusion_replay requires a generator-only DiffusionModel."
            )
    return (
        baseline, remove_prev_classes, use_buffer, use_generative_replay, 
        use_generative_model_classifier, use_distillation, buffer_kwargs
    )


def _run_continual_tasks(
    class_num: int, 
    load_dataset_fn: DatasetLoader, 
    class_order: Sequence[int] | None = None, 
    task_groups: Sequence[Sequence[int]] | None = None, 
    task_size: int = 1, 
    class_order_mode: str = "fixed", 
    task_order_mode: str = "fixed", 
    load_dataset_fn_kwargs: dict[str, object] | None = None, 
    remove_prev_classes: bool = True, 
    keep_same_model: bool = True, 
    tuned_model_path: str = "", 
    compile_args: dict[str, object] | None = None, 
    use_loaded_opt: bool = False, 
    batch_size: int = 128, 
    epochs: int = 100, 
    fit_method: str = "fit", 
    fit_kwargs: dict[str, object] | None = None, 
    use_buffer: bool = False, 
    buffer_kwargs: dict[str, object] | None = None, 
    baseline: str | None = None, 
    plot_results: bool = True, 
    generative_model: tf.keras.Model | None = None, 
    teacher_network: tf.keras.Model | None = None, 
    generative_model_compile_args: dict[str, object] | None = None, 
    generative_model_kwargs: dict[str, int] | None = None, 
    use_generative_replay: bool = True, 
    replay_budget_mode: str = "legacy", 
    replay_old_examples: int | None = None, 
    replay_current_examples: int | None = None, 
    replay_candidate_multiplier: int = 1, 
    replay_selection: str = "all", 
    replay_surprise_weight: float = 0.5, 
    replay_cache_dir: str | None = None, 
    replay_cache_mode: str = "off", 
    mechanistic_metrics: bool = False, 
    mechanistic_max_samples: int = 512, 
    use_generative_model_classifier: bool = False, 
    train_classifier_separately: bool = False, 
    use_distillation: bool = False, 
    snapshot_network_name: str = "raw", 
    use_ensemble_accuracy: bool = False, 
    evaluate_ensemble_accuracy: bool = False, 
    ensemble_accuracy_kwargs: dict[str, object] | None = None, 
    callbacks_list: Sequence[tf.keras.callbacks.Callback] | None = None, 
    generative_callbacks_list: Sequence[tf.keras.callbacks.Callback] | None = None, 
    return_details: bool = True, 
    use_valset: bool = True, 
    return_features: bool | None = None, 
    max_train_samples: int | None = None, 
    max_val_samples: int | None = None, 
    shuffle_buffer: int | None = None, 
    pad: int = 0, 
    deterministic_ops: bool = False, 
    initial_classifier: tf.keras.Model | None = None, 
    callback_patience: int | None = None, 
    callback_monitor: str | None = None, 
    callback_monitor_mode: str | None = None, 
    save_task_checkpoints: bool = False, 
    checkpoint_dir: str | None = None, 
    resume_from: str | None = None, 
    experiment_phase: str = "legacy", 
    experiment_manifest_path: str | None = None, 
    experiment_manifest_hash: str | None = None, 
    experiment_run_id: str | None = None, 
    optimizer_steps_per_epoch: int | None = None, 
    dtype_policy: str | None = None, 
    show_generated_images: bool = True, 
    show_network_summary: bool | None = True, 
    dual_teacher_distillation: bool = False, 
    current_teacher_init: str = "fresh", 
    classifier_teacher_network: tf.keras.Model | None = None, 
    noise_teacher_network: tf.keras.Model | None = None, 
    dataset_seed: int | None = None, 
    reinstantiate_optimizer: bool = False, 
    current_teacher_factories: Mapping[str, Callable] | None = None, 
    current_teacher_callbacks: Mapping[str, Sequence[tf.keras.callbacks.Callback]] | None = None, 
    replay_generation_batch_size: int | None = None, 
    accuracy_stage: object | None = None, 
    semantic_consolidation: Mapping[str, object] | None = None, 
    max_tasks: int | None = None, 
    min_task_average_accuracy: float | None = None, 
    semantic_tensorboard_path: str | None = None, 
    on_task_accuracy: Callable[[int, float], None] | None = None, 
    joint_prefix: Mapping[str, object] | None = None, 
    replay_mean_image_std: bool | None = None, 
    replay_mean_pixel_std: bool = False, 
    replay_within_class_pixel_std: bool = False, 
    replay_fid: bool = False, 
    replay_kid: bool = False, 
    replay_precision: bool = False, 
    replay_recall: bool = False, 
    replay_conditional_label_consistency: bool = False, 
    replay_tstr: bool = False, 
    replay_tstr_model_kwargs: Mapping[str, object] | None = None, 
    replay_metric_feature_extractor_path: str | None = None, 
    replay_metric_classifier_path: str | None = None, 
    replay_metric_max_samples: int = 512, 
    replay_metric_tstr_epochs: int = 10, 
    replay_metrics_csv_path: str | None = None, 
    evaluate_task_raw_single_pass: bool | None = None, 
    evaluate_task_ema_single_pass: bool | None = None, 
    evaluate_task_raw_ensemble: bool | None = None, 
    evaluate_task_ema_ensemble: bool | None = None, 
    evaluate_after_joint_training: bool = True, 
    evaluate_after_pretraining: bool = True, 
    evaluate_after_modulation: bool = True, 
    evaluate_after_consolidation: bool = True, 
    verbose: bool | int = True, 
    seed: int | None = None
) -> list[float] | dict[str, object]:
    """Train and evaluate a class-incremental schedule with optional replay, distillation, and recovery.

    The schedule establishes dense class order before any generator subsampling. Each task
    selects current real rows, optionally adds buffered or generated old rows, trains the
    appropriate phases, evaluates learned groups, and snapshots the completed student when
    distillation is enabled. V1 trains jointly. V2 fits its generator and, when
    use_generative_model_classifier=True, then fits its discriminator with a separate
    optimizer. Otherwise an external classifier is trained alongside the V2 generator-only
    phase. Replay-only classifier distillation carries an explicit row-provenance mask.

    The hybrid method runs post-task TMCL after ordinary fitting. Hybrid_v2 combines
    task one's native joint fit with TMCL view invariance, then runs acquisition and
    consolidation on every task before evaluation and checkpointing. Its acquisition uses
    current real rows; consolidation can additionally use generated old-class rows.
    Generation after joint fitting feeds the current consolidation, while generation
    after consolidation is retained for the next task. Ordinary task-start replay is
    independent. A fixed native DiT vocabulary preserves separate optimizer state.

    Diffusion runs retain raw loader images across tasks and replay. The wrapper's
    preprocess_type controls its model coordinates; its public preprocess/postprocess
    methods own conversion for training, predictions, and generated replay. No task
    statistics are fitted by the learner.

    Task matrices use per-task accuracies, so derived continual metrics weight tasks
    equally. Ordinary cumulative accuracy weights examples; ensemble trajectory values
    average observed task scores. A one-class softmax's initial classification score is
    unavailable. Development excludes locked test arrays from model calls and recovery
    fingerprints. Confirmation validates its frozen schedule and seed before loading the
    experiment data.

    Models, optimizer state, callback state, and global random/dtype configuration are
    mutated. Plotting and checkpoint writes follow their controls. Resumption reconstructs
    dynamic topology and restores the last committed task boundary; an interrupted task is
    rerun with its original task-local random streams.

    Args:
        class_num (int): Number of scheduled classes; must agree with the resolved schedule
            or checkpoint.
        load_dataset_fn (DatasetLoader): Six-array loader accepting indices,
            return_features, verbose, and loader-specific options.
        class_order (Sequence[int] | None): Original label introduction order; None derives
            it from task_groups or range(class_num). Defaults to ``None``.
        task_groups (Sequence[Sequence[int]] | None): Explicit groups of original labels;
            None partitions class_order by task_size. Defaults to ``None``.
        task_size (int): Classes per automatically formed task; a final short group is
            allowed. Defaults to ``1``.
        class_order_mode (str): fixed preserves class identity order; random permutes
            classes using the master seed. Defaults to ``'fixed'``.
        task_order_mode (str): fixed preserves group order; random permutes complete task
            groups. Defaults to ``'fixed'``.
        load_dataset_fn_kwargs (dict[str, object] | None): Extra loader options; None starts
            with preprocess=None and onehot_labels=False. Diffusion runs require raw
            loader values and configure conversion on the wrapper. Defaults to
            ``None``.
        remove_prev_classes (bool): True trains on new-task real rows plus replay; False
            retains all seen real classes. Defaults to ``True``.
        keep_same_model (bool): True copies the preceding standalone classifier into each
            expanded head; False starts each task from the template or initial_classifier.
            Defaults to ``True``.
        tuned_model_path (str): Saved classifier architecture used for standalone head
            expansion; ignored when the attached diffusion classifier is selected. Defaults
            to ``''``.
        compile_args (dict[str, object] | None): Standalone classifier compile options; None
            uses factory defaults. Explicit optimizer instances are cloned for this run.
            Defaults to ``None``.
        use_loaded_opt (bool): Whether standalone classifier construction rebuilds the
            optimizer configuration from its saved template. Defaults to ``False``.
        batch_size (int): Number of examples per training and evaluation batch. Also
            supplies the default diffusion replay batch size. Defaults to ``128``.
        epochs (int): Ordinary per-phase epochs; progressive generator phases instead use
            their stage/final budgets. Defaults to ``100``.
        fit_method (str): fit uses ordinary training; fit_progressively requires a diffusion
            model and a stage_tasks curriculum. Defaults to ``'fit'``.
        fit_kwargs (dict[str, object] | None): Diffusion generator-fit options only; VAE and
            classifier phases use their own options. None uses an empty mapping.
            Orchestration-owned arguments cannot be overridden; use
            optimizer_steps_per_epoch for a budget shared by all phases. Defaults to
            ``None``.
        use_buffer (bool): Enable bounded real-example replay; mutually exclusive with a
            generative model. Defaults to ``False``.
        buffer_kwargs (dict[str, object] | None): Buffer options. None resolves
            maxlen=10000, sample_num=1000, insert_num=1000, seed=None, and strategy=fifo.
            Defaults to ``None``.
        baseline (str | None): Optional named treatment resolved by
            _resolve_baseline_controls; None preserves explicit switches. Defaults to
            ``None``.
        plot_results (bool): Whether to display the final accuracy trajectory after
            completing tasks. Defaults to ``True``.
        generative_model (tf.keras.Model | None): Conditioned VAE, raw supported diffusion
            network, or diffusion wrapper; None selects standalone classification without a
            generator. Defaults to ``None``.
        teacher_network (tf.keras.Model | None): Optional first-task frozen diffusion
            teacher. None supplies no new teacher and preserves any teacher already attached
            to a supplied wrapper. Later automatic teachers come from completed students.
            Defaults to ``None``.
        generative_model_compile_args (dict[str, object] | None): Compile settings for raw
            diffusion networks wrapped here; None supplies optimizer=adam and loss=mse.
            Existing compiled wrappers retain their own compilation. Defaults to ``None``.
        generative_model_kwargs (dict[str, int] | None): Generator exposure settings. None
            supplies train_num=1000 and samples_per_class=1000. In legacy budgeting,
            diffusion generator train_num resamples the combined pool with replacement; -1
            retains it. fixed_total and match_current force -1. V2 discriminator training retains the full
            combined pool independently of generator resampling. Defaults to ``None``.
        use_generative_replay (bool): Whether a supplied generator produces rehearsal rows
            for previously introduced classes. Defaults to ``True``.
        replay_budget_mode (str): legacy uses per-class generated counts or the buffer
            sample count; fixed_total uses explicit old/current exposure counts.
            match_current preserves every current real row and generates the same positive
            per-class count for each old class. Requires equal current-class counts,
            new-only real data, and enabled generative replay. Defaults to ``'legacy'``.
        replay_old_examples (int | None): Exact old-row budget in fixed_total mode; None is
            valid for legacy budgeting and required by match_current. Defaults to ``None``.
        replay_current_examples (int | None): Current-row exposure budget in fixed_total
            mode; None retains the available current pool and is required by match_current.
            Defaults to ``None``.
        replay_candidate_multiplier (int): Multiplier applied to the old-row budget before
            candidate selection. Defaults to ``1``.
        replay_selection (str): all preserves candidates up to the budget; uniform selects
            by class-balanced quotas; random samples without class balancing. confidence,
            surprise, and confidence_surprise rank teacher scores and require a diffusion
            classifier teacher. Prefix any of the three score names with balanced_
            to keep the top candidates within each old conditioning class's quota.
            Defaults to ``'all'``.
        replay_surprise_weight (float): Relative surprise contribution in
            confidence_surprise selection. Must lie in [0, 1] whenever the selector is
            called; other strategies do not use it in their score. Defaults to ``0.5``.
        replay_cache_dir (str | None): Directory for authenticated generated-candidate
            archives; None disables a cache destination when caching is off. Defaults to
            ``None``.
        replay_cache_mode (str): off generates without caching; read requires a matching
            archive; write stores a pool; read_write reuses a matching pool or generates
            one. Defaults to ``'off'``.
        replay_mean_image_std (bool | None): Mean contrast within each generated image.
            None preserves legacy verbose/semantic diagnostics. Explicit booleans apply even in quiet runs.
        replay_mean_pixel_std (bool): Mean coordinate-wise deviation across generated images. Defaults to ``False``.
        replay_within_class_pixel_std (bool): Mean coordinate-wise deviation within conditioning classes. Defaults to ``False``.
        replay_fid (bool): Fréchet distance between real and generated features.
            Defaults to ``False``.
        replay_kid (bool): Unbiased cubic-kernel MMD between real and generated features.
            Defaults to ``False``.
        replay_precision (bool): Fraction of generated features covered by the real feature manifold.
            Defaults to ``False``.
        replay_recall (bool): Fraction of real features covered by the generated feature manifold.
            Defaults to ``False``.
        replay_conditional_label_consistency (bool): Agreement with requested labels using an independent saved classifier.
            Defaults to ``False``.
        replay_tstr (bool): Accuracy on held-out real data of a fresh classifier trained on generated candidates.
            Defaults to ``False``.
        replay_tstr_model_kwargs (Mapping[str, object] | None): Model and fit settings for a fresh synthetic-only
            CNN or DNN probe. Supply model_type, architecture_kwargs, dropout_rate, compile_args, and a
            training mapping for epochs, batch_size, validation_split, early_stopping, preprocessing and
            shuffling. Defaults to ``None``, which selects the original 128-unit MLP.
        replay_metric_feature_extractor_path (str | None): Optional saved Keras feature model on loader values. None selects ImageNet InceptionV3.
            Defaults to ``None``.
        replay_metric_classifier_path (str | None): Saved independent Keras classifier on loader values with original dataset-ID columns.
            Defaults to ``None``.
        replay_metric_max_samples (int): Maximum rows per population for the optional common.metrics evaluations.
            Defaults to ``512``.
        replay_metric_tstr_epochs (int): Synthetic-only epochs unless replay_tstr_model_kwargs.training.epochs is set.
            Defaults to ``10``.
        replay_metrics_csv_path (str | None): Optional CSV destination for generated replay metrics. Overrides the default reporting.save_csv destination.
            Defaults to ``None``.
        mechanistic_metrics (bool): Whether to compute bounded replay-quality, old-class
            probability drift, and held-out calibration diagnostics. Defaults to ``False``.
        mechanistic_max_samples (int): Maximum retained/probe rows for optional diagnostics
            and quadratic diversity comparisons. Defaults to ``512``.
        use_generative_model_classifier (bool): True uses the attached diffusion classifier
            for prediction; False trains an expanding external classifier. Defaults to
            ``False``.
        train_classifier_separately (bool): Compatibility input. Actual phase selection is
            inferred from the V2 wrapper rather than this value. Defaults to ``False``.
        use_distillation (bool): Whether each completed diffusion student becomes the next
            task's frozen teacher; requires an active teacher-dependent objective.
            Previous-role replay-only classifier KD additionally requires positive old
            replay exposure; current-only and noise-only terms do not. A guaranteed-empty
            previous-only old-class treatment warns without changing its configured scope,
            preserving intentional zero-KD controls. Defaults to ``False``.
        snapshot_network_name (str): raw or ema branch used for automatic teachers and
            teacher-scored replay; ema requires an EMA-enabled wrapper. Defaults to
            ``'raw'``.
        use_ensemble_accuracy (bool): Make ensemble task matrices authoritative for
            continual metrics and public accuracy; also enables ensemble evaluation.
            Defaults to ``False``.
        evaluate_ensemble_accuracy (bool): Record ensemble matrices as diagnostics without
            changing the authoritative metric unless use_ensemble_accuracy is True. Defaults
            to ``False``.
        ensemble_accuracy_kwargs (dict[str, object] | None): Options forwarded to
            evaluate_ensemble_accuracy, including network, timesteps, weighting, heads,
            compute mode, and optional seed; None uses wrapper defaults. Defaults to
            ``None``.
        evaluate_task_raw_single_pass (bool | None): Score the raw classifier once per image.
            None follows the configured ordinary accuracy branch. Applies to every permitted evaluation split.
        evaluate_task_ema_single_pass (bool | None): Score the EMA classifier once per image. True requires its EMA copy.
            None follows the configured ordinary accuracy branch.
        evaluate_task_raw_ensemble (bool | None): Score the raw diffusion classifier with its timestep ensemble.
            None follows the existing ensemble flag and branch. False disables this specific readout.
        evaluate_task_ema_ensemble (bool | None): Score the EMA diffusion classifier with its timestep ensemble.
            None follows the existing ensemble flag and branch. Turning off all four skips task accuracy inference.
            Explicit controls select the task reports instead of the legacy full-model task evaluation.
        callbacks_list (Sequence[tf.keras.callbacks.Callback] | None): Callbacks shared by
            active fit phases; None adds no caller callbacks. Defaults to ``None``.
        generative_callbacks_list (Sequence[tf.keras.callbacks.Callback] | None): Additional
            generator-phase callbacks; None adds none. Supported artifact prefixes and seeds
            are reset per task. Defaults to ``None``.
        return_details (bool): True returns models, matrices, histories, and metadata; False
            returns only the selected task-accuracy trajectory. Defaults to ``True``.
        use_valset (bool): Whether to use the validation arrays returned by the loader;
            False discards them. This switch is not passed to the loader to create a split.
            Development mode requires a nonempty validation set. Defaults to ``True``.
        return_features (bool | None): True requests saved features; False uses images; None
            infers features from dnn in the tuned model path. Attached diffusion
            classification requires images. Defaults to ``None``.
        max_train_samples (int | None): Global cap applied once to scheduled training rows
            before task selection; None keeps all selected rows. Defaults to ``None``.
        max_val_samples (int | None): Global cap on the validation split before task
            selection; None keeps all validation rows. Defaults to ``None``.
        shuffle_buffer (int | None): Training shuffle capacity; None uses the active pool
            size, while zero disables shuffling. Defaults to ``None``.
        pad (int): Symmetric image-border width; zero leaves dimensions unchanged. Saved
            features do not support image padding. Defaults to ``0``.
        deterministic_ops (bool): Whether initial runtime setup requests deterministic
            TensorFlow operations. Defaults to ``False``.
        initial_classifier (tf.keras.Model | None): Optional source weights for the first
            standalone head, or every head when keep_same_model=False; None uses the saved
            template/previous head. Defaults to ``None``.
        callback_patience (int | None): Early-stopping patience override; None uses the
            phase default (five for classifier fits, zero for generators). Nonpositive
            values add no built-in early stopping. Defaults to ``None``.
        callback_monitor (str | None): Metric monitored by built-in phase callbacks; None
            uses the phase-specific accuracy or loss name. Defaults to ``None``.
        callback_monitor_mode (str | None): min/max comparison mode override; None follows
            the phase's accuracy/loss default. Defaults to ``None``.
        save_task_checkpoints (bool): Whether to commit state after each completed task when
            checkpoint_dir is available. A generator with additional Python task
            state may implement all three hooks: get_task_checkpoint_config()
            returns an immutable behavior dict, get_task_checkpoint_state()
            returns its current serializable state dict, and
            restore_task_checkpoint_state(state, completed_tasks) restores that
            state after TensorFlow variables and before random streams. These
            hooks are called only for checkpointed or resumed runs. Defaults
            to ``False``.
        checkpoint_dir (str | None): Task-checkpoint root; None is inferred from resume_from
            when resuming and otherwise supplies no save destination. Defaults to ``None``.
        resume_from (str | None): Checkpoint root or committed task directory; None starts a
            new experiment. Recovery validates descriptor, schedule, topology, and optimizer
            state. Defaults to ``None``.
        experiment_phase (str): development evaluates validation only. Legacy also evaluates
            test. Standalone TMCL additionally supports final for official test only.
            Confirmation and test-informed benchmark additionally authenticate the
            frozen manifest/run identity. Defaults to ``'legacy'``.
        experiment_manifest_path (str | None): Frozen experiment-manifest path required for
            confirmation or benchmark; None is unused in other phases. Defaults to ``None``.
        experiment_manifest_hash (str | None): Expected frozen-manifest digest required for
            confirmation or benchmark; None supplies no authentication digest. Defaults to ``None``.
        experiment_run_id (str | None): Unique planned condition/stream run identifier
            required for confirmation or benchmark; None is unused outside those modes. Defaults to
            ``None``.
        optimizer_steps_per_epoch (int | None): Optional requested fit-batch budget per
            epoch for each active phase; early stopping can shorten training. None normally
            uses finite pool lengths, with fit_kwargs.steps_per_epoch able to override the
            diffusion generator alone. Cannot be combined with fit_kwargs.steps_per_epoch.
            Defaults to ``None``.
        dtype_policy (str | None): Keras precision policy; None retains the current global
            policy. Prebuilt components must already use compatible precision. Defaults to
            ``None``.
        show_generated_images (bool): Display one randomly selected generated replay
            image per represented class, labeled with original dataset IDs, plus a
            separate unconditional preview for CFG diffusion models. Independent of
            verbosity; previews do not enter replay or advance training random streams.
            Defaults to ``True``.
        show_network_summary (bool | None): Print the updated network after this API
            expands its class vocabulary at a task boundary, and print external
            classifier construction summaries. Independent of training verbosity;
            None uses the default True. Config mode supplies model.show_network_summary.
            Defaults to ``True``.
        dual_teacher_distillation (bool): Fit an independent current-task teacher on
            new-class real training rows before each student task, alongside the frozen
            previous-student teacher. Requires use_distillation and excludes
            trainable_teacher and optimizer-step checkpointing. Defaults to False.
        current_teacher_init (str): ``"fresh"`` initializes a task-local current
            teacher; ``"student"`` copies the student's current weights and full
            vocabulary. Both receive a fresh optimizer and only new-class real data.
            Defaults to ``"fresh"``.
        classifier_teacher_network (tf.keras.Model | None): Optional persistent current
            classifier specialist; None preserves an attached specialist.
            Defaults to ``None``.
            None attaches no classifier specialist.
        noise_teacher_network (tf.keras.Model | None): Optional persistent current noise
            specialist. Specialists train on new real rows when trainable_teacher is true.
            Defaults to ``None``.
            None attaches no noise specialist.
        dataset_seed (int | None): Seed for fixed training/validation sample caps,
            independent of model and replay seeds. None preserves the experiment
            RNG's historical sample-selection behavior.
        reinstantiate_optimizer (bool): Clone the compiled optimizer configuration before
            each ordinary diffusion student fit, resetting optimizer state while retaining
            model weights and compile settings. CosineDecay spans epochs times the actual
            task batches, including configured warmup; other schedules and constant rates
            retain their configuration. Steps reflect the final sampled task pool or an
            explicit fit-batch budget. This also supports a LossScaleOptimizer wrapper.
            Supports V1 wrappers with independent current specialists; V2, mutable
            previous teachers, progressive fitting,
            and checkpoint save/resume are unsupported. False retains the existing
            optimizer and schedule across tasks. Defaults to False.
        current_teacher_factories (Mapping[str, Callable] | None): Optional fresh
            specialist constructors keyed by "noise" or "classifier". Each receives
            task_index, new_classes, and seed as keywords and returns an independently
            compiled teacher. Supply an initial specialist for each selected role.
            Replacement occurs before each current-task fit and label discovery uses
            only new real classes. Student weights and previous snapshots are preserved.
            Factories require each-task teacher training and do not support checkpoint
            save/resume. None keeps the existing persistent specialists.
        current_teacher_callbacks (Mapping[str, Sequence[tf.keras.callbacks.Callback]] | None):
            Optional callbacks for each current specialist fit, replacing shared phase
            callbacks for that role. This option does not support checkpoint save/resume.
            None retains the existing callback selection.
        replay_generation_batch_size (int | None): Maximum images per diffusion replay
            sampling call. Defaults to ``None``, which uses ``batch_size``.
        accuracy_stage (object | None): Optional HPO task-boundary owner with
            restore and finish hooks for a fresh-optimizer, accuracy-only V1 run.
        semantic_consolidation (Mapping[str, object] | None): Optional serialized
            enabled standalone, hybrid or hybrid_v2 TMCL configuration. None retains ordinary training.
            Standalone uses a caller-built DiT classifier with num_classes=None
            and the native MNIST or CIFAR loader.
            Set use_generative_model_classifier=True, use_generative_replay=False and
            experiment_phase="development", "legacy" or "final". TMCL owns its phase optimizers and
            always saves task checkpoints. The independent probe scores all declared classes,
            while only learned groups contribute to the task average.
            Acquisition uses the current real classes. Consolidation may include
            generated old-class images when requested. A positive joint loss
            uses current real and selected ordinary replay rows as supervision.
            Checkpoint recovery takes place at completed task boundaries.
        max_tasks (int | None): Stop after this many scheduled tasks, retaining
            the full vocabulary and data split. Metrics cover the executed prefix.
            None executes every task.
        min_task_average_accuracy (float | None): Prune a trial when its mean
            validation accuracy across the learned task groups falls below this
            fraction. Uses the selected classifier readout. None disables pruning.
        semantic_tensorboard_path (str | None): Directory for task and phase TMCL events.
        on_task_accuracy (Callable[[int, float], None] | None): Optional observer
            of the learned task count and task-balanced validation fraction before
            each task-end cutoff check. An observer with a checkpoint method can
            also receive single-pass joint and semantic validation measurements.
            Standalone TMCL reports the primary split without a cutoff. In legacy
            mode a cutoff switches the callback and pruning to validation.
        joint_prefix: An authenticated two-task campaign request to capture or load task one's ordinary V1 fit.
        evaluate_after_joint_training (bool): Evaluate the joint DiT classifier after its fit. Defaults to True.
        evaluate_after_pretraining (bool): Evaluate an executed semantic pretraining stage. Defaults to True.
        evaluate_after_modulation (bool): Evaluate after modulation acquisition. Defaults to True.
        evaluate_after_consolidation (bool): Evaluate the retained consolidation state. Defaults to True.
            Stage evaluations cover seen classes in the validation split during development and in the test
            split during legacy, confirmation and benchmark runs. Details include one stage_evaluations
            mapping per task. Disabled and skipped stages do not have a measurement.
        verbose (bool | int): Show training and replay progress, enabled metric values,
            task summaries and history plots. In ordinary runs it also supplies the
            default for replay_mean_image_std.
            Defaults to ``True``.
        seed (int | None): Master seed for task, data, replay, callback, model, and ensemble
            streams; None leaves stochastic initialization uncontrolled by a master seed.
            Defaults to ``None``.

    Returns:
        result (list[float] | dict[str, object]): With return_details=False, the selected per-task
        accuracy trajectory. Otherwise a mapping containing accuracies,
        ordinary/validation/ensemble accuracy matrices, phase histories/evaluations,
        and task_accuracy_evaluations. Each task maps its permitted splits to the enabled
        raw_single_pass, ema_single_pass, raw_ensemble and ema_ensemble readouts.
        Each readout gives the example-weighted accuracy and task_accuracies in learned-group order.
        A disabled primary view yields unavailable accuracy, and unavailable groups are NaN.
        Standalone TMCL returns frozen probe readouts and seen-task averages in
        accuracies. Legacy uses official test for accuracies and accuracy_matrix,
        and adds validation_accuracies and validation_accuracy_matrix.
        Additional entries include
        resource/mechanistic diagnostics, original schedule, task seeds, continual metrics,
        trained classifier and generator references, run descriptor, and checkpoint
        paths/cursor. accuracy_matrix selects validation in development and test otherwise,
        using the ensemble matrix when requested. Development leaves test matrices empty and
        continual_metrics empty; its optimization targets live in
        validation_continual_metrics. Undefined singleton/future or unobserved task cells
        remain NaN rather than fabricated accuracies.

    Raises:
        ValueError: Schedule, baseline, split, teacher, replay, curriculum, or
            checkpoint compatibility requirements are violated.
        TypeError: The supplied generator is not a supported model family, its
            optional task-checkpoint protocol lacks three callable hooks, or a
            configuration hook, state hook, or saved model task state is not a dict.
        Exception: Dataset, Keras training, callback, artifact, and checkpoint errors
            propagate from their owning APIs.
    """

    # Standalone TMCL owns its task loop, frozen readouts and checkpoint format.
    if semantic_consolidation and semantic_consolidation.get("enabled") and semantic_consolidation.get("method") == "standalone":
        from common.dataloader import load_cifar10, load_cifar100, load_mnist
        from semantic_consolidation.experiment import run_experiment


        # An ordinary joint fit or replay pool would change the representation experiment.
        if (not isinstance(generative_model, DiffusionClassifier) or not use_generative_model_classifier
                or not isinstance(generative_model.network, DiTClassifier) or not keep_same_model
                or use_buffer or use_generative_replay or use_distillation or train_classifier_separately
                or use_ensemble_accuracy or evaluate_ensemble_accuracy or reinstantiate_optimizer
                or any(teacher is not None for teacher in (teacher_network, classifier_teacher_network, noise_teacher_network))):
            raise ValueError("Standalone TMCL requires one DiT classifier without ordinary replay, distillation or ensemble evaluation.")
        _validate_supplied_model_runtime(generative_model, role="standalone DiT classifier", seed=seed)
        # Standalone checkpoints reconstruct a growing head from the task vocabulary.
        if not generative_model.network.dynamic_num_classes:
            raise ValueError("Standalone TMCL requires a growing DiT classifier built with num_classes=None.")
        datasets = {load_mnist: "mnist", load_cifar10: "cifar10", load_cifar100: "cifar100"}
        # Reuse the standalone runner's raw sparse data contract and label remapping.
        if load_dataset_fn not in datasets:
            raise ValueError("Standalone TMCL requires load_mnist, load_cifar10 or load_cifar100.")
        data = dict(load_dataset_fn_kwargs or {})
        loader_seed = data.pop("seed", None)
        options = dict(semantic_consolidation)
        # Keep the semantic split seed independent of the model seed.
        if options.get("dataset_seed") is None:
            options["dataset_seed"] = dataset_seed if dataset_seed is not None else loader_seed
        # Serialize architecture only. The live wrapper owns the training weights.
        network = generative_model.network.get_config()
        wrapper = generative_model.get_config()
        wrapper.pop("network", None)
        for settings in (network, wrapper):
            for key in ("name", "dtype", "dynamic", "trainable"):
                settings.pop(key, None)
        wrapper_name = "diffusion_classifier_v2" if isinstance(generative_model, DiffusionClassifierV2) else "diffusion_classifier"
        config = Config(
            dataset={"validation_ratio": .2, **data, "name": datasets[load_dataset_fn], "batch_size": batch_size, 
                     "max_train_samples": max_train_samples, "max_val_samples": max_val_samples, 
                     "pad": pad, "return_features": bool(return_features)}, 
            model={"name": "dit_classifier", "kwargs": network, "wrapper_name": wrapper_name, "wrapper_kwargs": wrapper}, 
            continually_learn={
                "class_num": class_num, "class_order": class_order, "task_groups": task_groups, "task_size": task_size, 
                "class_order_mode": class_order_mode, "task_order_mode": task_order_mode, "max_tasks": max_tasks, 
                "use_generative_model_classifier": True, "use_generative_replay": False, "experiment_phase": experiment_phase, 
                "replay_budget_mode": replay_budget_mode, "replay_old_examples": replay_old_examples, 
                "replay_generation_batch_size": replay_generation_batch_size, "generative_model_kwargs": generative_model_kwargs or {}, 
                "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None, 
                "resume_from": str(resume_from) if resume_from is not None else None, "seed": seed
            }, 
            semantic_consolidation=options, 
            training={
                "task": "continual", "fit_method": fit_method, "use_valset": use_valset, 
                "results_path": str(Path(checkpoint_dir).parent) if checkpoint_dir else "files/results", 
                "tensorboard": semantic_tensorboard_path is not None, "tensorboard_path": semantic_tensorboard_path, 
                "deterministic_ops": deterministic_ops, "dtype_policy": dtype_policy or generative_model.network.dtype_policy.name, 
                "verbose": verbose, "seed": seed
            }
        )

        config.semantic_consolidation.settings.setdefault("batch_size", batch_size)

        def report_probe(task: int, readout: dict) -> None:
            """Report only the learned prefix of the full-vocabulary frozen readout."""

            # Legacy reports test scores by default but never uses them to prune.
            metrics = readout["metrics"]
            if min_task_average_accuracy is not None:  # The cutoff observes the validation split.
                metrics = readout.get("validation_metrics", metrics)
            scores = [group["accuracy"] for group in metrics["tasks"][:task]]
            # Use the same observer as ordinary training without activating pruning by default.
            if min_task_average_accuracy is not None:
                check_task_average_accuracy(scores, min_task_average_accuracy, on_task_accuracy)
            elif on_task_accuracy is not None:  # Report the seen-task mean even in a full run.
                on_task_accuracy(task, float(np.mean(scores)))

        run = run_experiment(config, on_task_readout=report_probe, generative_model=generative_model)
        evidence = run["evaluations"]["tmcl"]
        # Direct callers may request the trained wrapper for the usual save_weights workflow.
        if return_details:
            return {**evidence, "generative_model": generative_model, "semantic_histories": evidence["sessions"], 
                    "results_path": run["results_path"], "evaluations": run["evaluations"]}
        return evidence["accuracies"]

    # Task pruning requires the ordinary learner's validation matrices at each boundary.
    if min_task_average_accuracy is not None and (not use_valset or accuracy_stage is not None):
        raise ValueError("Task accuracy pruning requires validation data and native task evaluation.")
    # Task-only promotion retains V1 student weights and reconstructs its two fresh phases.
    if accuracy_stage is not None and not (
        reinstantiate_optimizer and use_generative_model_classifier and not train_classifier_separately
        and isinstance(generative_model, DiffusionClassifier) and not use_buffer
    ):
        raise ValueError("Accuracy stages require the V1 joint classifier, fresh optimizer, and generated replay.")

    # Resetting the student cannot silently reset independent phases or recovered state.
    if reinstantiate_optimizer:
        # Current specialists own independent optimizers; a mutable previous teacher does not.
        has_current_specialists = any(
            teacher is not None for teacher in (
                classifier_teacher_network, noise_teacher_network, 
                getattr(generative_model, "classifier_teacher_network", None), 
                getattr(generative_model, "noise_teacher_network", None)
            )
        )
        # Only the ordinary student phase has a supported task-local optimizer reset.
        if not isinstance(generative_model, DiffusionModel) \
        or isinstance(generative_model, DiffusionClassifierV2) \
        or (getattr(generative_model, "trainable_teacher", False) and not has_current_specialists) \
        or fit_method != "fit" \
        or (fit_kwargs or {}).get("fit_method", "fit") != "fit":
            raise ValueError(
                "reinstantiate_optimizer requires an ordinary V1 diffusion fit "
                "without a mutable previous teacher."
            )
        # Exact recovery must reconstruct the task-specific optimizer before restoring slots.
        if save_task_checkpoints or resume_from is not None:
            raise ValueError(
                "reinstantiate_optimizer does not support checkpoint save/resume."
            )

    # Update counts, candidate multipliers and sampling chunks require whole examples.
    for name, value in (
        ("optimizer_steps_per_epoch", optimizer_steps_per_epoch), 
        ("replay_candidate_multiplier", replay_candidate_multiplier), 
        ("replay_generation_batch_size", replay_generation_batch_size)
    ):
        # The update budget and generation batch size have automatic defaults.
        if value is None and name != "replay_candidate_multiplier":
            continue

        # Reject coercions that silently change exposure or remove all replay candidates.
        if isinstance(value, (bool, np.bool_)) or \
        not isinstance(value, (int, np.integer)) or \
        value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    generation_batch_size = (
        batch_size if replay_generation_batch_size is None else int(replay_generation_batch_size)
    )

    # A committed checkpoint owns the already-materialized stochastic
    # schedule. Reading it before schedule construction avoids changing class
    # order merely because NumPy's permutation implementation changes between
    # supported environments. Explicit caller schedules must still agree.
    fit_progress_checkpoint = None
    fit_progress_root = None
    # Resume metadata must be validated before runtime initialization changes caller RNGs.
    if resume_from is not None:
        schedule_checkpoint = load_task_checkpoint(resume_from)
        # Fit progress reconstructs its preceding task boundary before replaying task setup.
        if "active_task_index" in schedule_checkpoint.experiment_state:
            # Active progress needs subsequent durable task boundaries for its continuing fit sequence.
            if not save_task_checkpoints:
                raise ValueError("Active-fit recovery requires save_task_checkpoints=True.")
            
            fit_progress_checkpoint = schedule_checkpoint
            fit_progress_root = schedule_checkpoint.task_dir.parent.parent
            base = schedule_checkpoint.experiment_state.get("base_checkpoint")
            
            # The base remains portable inside the same checkpoint tree.
            if not isinstance(base, str) or Path(base).is_absolute() or ".." in Path(base).parts:
                raise ValueError("Invalid fit-progress base checkpoint locator.")
            # Resolve links as well as lexical components before opening a saved locator.
            if not (fit_progress_root / base).resolve().is_relative_to(fit_progress_root.resolve()):
                raise ValueError("Fit-progress base checkpoint escapes its root.")
            
            progress_validator = getattr(generative_model, "validate_fit_checkpoint", None)
            
            # A phase checkpoint requires its owner's explicit state-validation protocol.
            if not callable(progress_validator):
                raise ValueError("The configured model cannot restore fit progress.")
            
            progress_validator(schedule_checkpoint.experiment_state.get("fit_progress"))
            timing = schedule_checkpoint.experiment_state.get("active_seconds")
            
            # Report only measured committed work; malformed time must not reach reports or controls.
            if (not isinstance(timing, dict) or set(timing) != {"task", "generator_fit"}
                    or any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0
                           for value in timing.values())):
                raise ValueError("Invalid fit-progress active-time accounting.")
            
            resume_from = str(fit_progress_root / base)
            schedule_checkpoint = load_task_checkpoint(resume_from)
        
        restart_index = schedule_checkpoint.experiment_state.get(
            "restart_task_index", 
            schedule_checkpoint.next_task_index
        )
        
        # A progress snapshot must immediately follow the boundary it reconstructs.
        if fit_progress_checkpoint is not None and \
        fit_progress_checkpoint.experiment_state["active_task_index"] != restart_index:
            raise ValueError("Fit-progress task differs from its preceding boundary.")
        
        validator = getattr(generative_model, "validate_task_checkpoint_state", None)
        # Reject malformed owner state before configure_runtime can reseed caller RNGs.
        if callable(validator):
            validator(
                schedule_checkpoint.experiment_state.get("model_task_state"), 
                completed_tasks=restart_index, 
                class_count=sum(map(
                    len, 
                    schedule_checkpoint.task_groups[ :restart_index])
                ))

        saved_order = list(schedule_checkpoint.class_order)
        saved_groups = [list(group) for group in schedule_checkpoint.task_groups]
        
        # The requested class count must match the checkpoint's complete schedule.
        if int(class_num) != len(saved_order):
            raise ValueError(
                "Requested class_num differs from the checkpoint schedule."
            )

        # Compare an explicit order only when no stochastic mode transforms it.
        if class_order is not None and class_order_mode == "fixed" and \
        task_order_mode == "fixed" and fingerprint_state(
            list(class_order)
        ) != fingerprint_state(saved_order):
            raise ValueError(
                "Requested class_order differs from the checkpoint schedule."
            )

        # Explicit fixed task groups must match the saved task boundaries and order.
        if task_groups is not None and task_order_mode == "fixed" \
        and fingerprint_state([
            list(group) for group in task_groups
        ]) != fingerprint_state(saved_groups):
            raise ValueError(
                "Requested task_groups differ from the checkpoint schedule."
            )

        class_order, original_task_groups = saved_order, saved_groups
    # Materialize the requested schedule only for a new experiment.
    else:
        # Copy explicit schedules into lists; leave 
        # omitted schedules for automatic resolution.
        class_order, original_task_groups = resolve_continual_schedule(
            class_num, 
            list(class_order) if class_order is not None else None, 
            [list(group) for group in task_groups]
            if task_groups is not None else None, 
            task_size=task_size, 
            class_order_mode=class_order_mode, 
            task_order_mode=task_order_mode, 
            seed=seed
        )

    task_limit = len(original_task_groups) if max_tasks is None else max_tasks
    # A task budget denotes an exact prefix of the resolved class schedule.
    if isinstance(task_limit, bool) or not isinstance(task_limit, (int, np.integer)) \
    or not 1 <= task_limit <= len(original_task_groups):
        raise ValueError("max_tasks must select between one and all scheduled tasks.")
    authenticated_manifest_hash = None
    # Frozen test-evaluated studies require their exact authenticated stream identity.
    if str(experiment_phase).lower() in ("confirmation", "benchmark"):
        # Both frozen modes require the manifest path, trusted hash, and run ID.
        if not all((
            experiment_manifest_path, 
            experiment_manifest_hash, 
            experiment_run_id
        )):
            raise ValueError(
                f"{str(experiment_phase).lower()} requires experiment_manifest_path, "
                "experiment_manifest_hash, and experiment_run_id."
            )


        from common.experiment import (
            materialize_run_plan, 
            read_experiment_manifest, 
            validate_frozen_experiment
        )


        frozen_manifest = read_experiment_manifest(
            experiment_manifest_path, 
            expected_hash=experiment_manifest_hash
        )
        frozen_manifest = validate_frozen_experiment(
            frozen_manifest, 
            expected_hash=experiment_manifest_hash
        )
        # A benchmark cannot be relabeled as confirmation by the caller.
        if frozen_manifest["phase"] != str(experiment_phase).lower():
            raise ValueError("Requested experiment phase differs from the frozen manifest.")
        # Select only the frozen run whose ID matches the requested study run.
        matching_runs = [
            run for run in materialize_run_plan(
                frozen_manifest, 
                expected_hash=experiment_manifest_hash
            )
            if run["run_id"] == experiment_run_id
        ]
        # A run identifier must name exactly one frozen condition-stream cell.
        if len(matching_runs) != 1:
            raise ValueError("experiment_run_id is not unique in the frozen manifest.")
        planned_run = matching_runs[0]
        planned_stream = planned_run["stream"]
        # Refuse test access if the materialized schedule differs at all.
        if task_limit != len(original_task_groups) or fingerprint_state(planned_stream["class_order"]) \
        != fingerprint_state(list(class_order)) \
        or fingerprint_state(planned_stream["task_groups"]) \
        != fingerprint_state(original_task_groups):
            raise ValueError(
                "Frozen study schedule differs from the frozen manifest run."
            )
        # The execution seed must match the declared frozen stream seed.
        if planned_stream["stream_seed"] != seed:
            raise ValueError("Frozen study seed differs from the frozen manifest run.")
        authenticated_manifest_hash = frozen_manifest["manifest_hash"]

    dtype_policy = dtype_policy or tf.keras.mixed_precision.global_policy().name
    configure_runtime(dtype_policy=dtype_policy, deterministic_ops=deterministic_ops, seed=seed)
    _validate_supplied_model_runtime(generative_model, role="continual replay model", seed=seed)

    # Reject VAEClassifier because its auxiliary objective is not this replay protocol.
    if isinstance(generative_model, VAEClassifier):
        raise ValueError(
            "Continual VAEClassifier is unsupported because its fixed "
            "full-class head exposes future logits. Use a conditioned "
            "VariationalAutoencoder with the expanding external classifier."
        )

    class_num = len(class_order)
    group_sizes = [len(group) for group in original_task_groups]
    boundaries = np.cumsum([0, *group_sizes])
    internal_task_groups = [
        list(range(int(boundaries[index]), int(boundaries[index + 1])))
        for index in range(len(group_sizes))
    ]

    semantic_trainer = None
    # Hybrid TMCL owns a persistent modulation bank across task-boundary class growth.
    if semantic_consolidation is not None and semantic_consolidation.get("enabled", False):
        from semantic_consolidation.experiment import HybridTMCL


        # Topology changes, alternative task promotion and partial recovery need distinct protocols.
        if (not use_generative_model_classifier or use_buffer or not keep_same_model
                or fit_method != "fit" or accuracy_stage is not None
                or getattr(generative_model, "checkpoint_interval", 0) > 0):
            raise ValueError("Hybrid TMCL requires fixed DiT CLF task training and completed-task recovery.")
        semantic_trainer = HybridTMCL(
            generative_model, internal_task_groups, semantic_consolidation, 
            dataset_seed=dataset_seed, seed=seed
        )
        show_network_summary = bool(verbose)
        # Phase callbacks write events independently of console output.
        if semantic_tensorboard_path is not None:
            semantic_trainer.trainer.tensorboard_path = Path(semantic_tensorboard_path)
    hybrid_v2 = semantic_trainer is not None and semantic_trainer.options.method == "hybrid_v2"
    stage_evaluation_enabled = {
        "joint": evaluate_after_joint_training, "pretrain": evaluate_after_pretraining, 
        "acquisition": evaluate_after_modulation, "consolidation": evaluate_after_consolidation
    }
    legacy_variation = bool(verbose) if semantic_trainer is None else mechanistic_metrics
    variation_flags = {
        "mean_image_std": legacy_variation if replay_mean_image_std is None else replay_mean_image_std, 
        "mean_pixel_std": replay_mean_pixel_std, 
        "within_class_pixel_std": replay_within_class_pixel_std
    }
    evaluation_names = [name for name, enabled in {
        "fid": replay_fid, "kid": replay_kid, "precision": replay_precision, "recall": replay_recall, 
        "conditional_label_consistency": replay_conditional_label_consistency, "tstr": replay_tstr
    }.items() if enabled]
    feature_metrics_requested = bool(FEATURE_METRICS.intersection(evaluation_names))
    measure_candidates = bool(evaluation_names) or any(variation_flags.values())
    # A saved ordinary backbone includes its original warmup. A new V2 capture cannot
    # substitute that warmup for the first-task joint fit or omit a trained VI projector.
    if hybrid_v2 and joint_prefix is not None and (semantic_trainer.options.pretrain_vi_weight
            or (joint_prefix.get("mode") != "load" and (fit_kwargs or {}).get("denoiser_warmup_epochs", 0))):
        raise ValueError("The ordinary joint prefix does not match hybrid_v2's combined first-task objective.")
    semantic_batch_progress = semantic_trainer is not None and verbose == 1

    # Only ordinary and progressive fitting are supported by the continual loop.
    if fit_method not in ("fit", "fit_progressively"):
        raise ValueError("fit_method must be 'fit' or 'fit_progressively'.")

    fit_kwargs = dict(fit_kwargs or {})
    reserved_fit_keys = {
        "x", "y", "epochs", "initial_epoch", 
        "validation_data", "callbacks", "verbose"
    }

    conflicting_fit_keys = sorted(reserved_fit_keys.intersection(fit_kwargs))
    # Reject fit arguments whose values are owned by task orchestration.
    if conflicting_fit_keys:
        raise ValueError(
            "fit_kwargs cannot override continual orchestration arguments: "
            + str(conflicting_fit_keys)
        )

    # Progressive fitting needs an explicitly configured stage curriculum.
    if fit_method == "fit_progressively" \
    and fit_kwargs.get("stage_tasks") is None:
        raise ValueError("fit_kwargs must include stage_tasks for fit_progressively.")


    from common.trainer import _PROGRESSIVE_FIT_KEYS, report, train_model


    def _train_task_model(
        model: tf.keras.Model, 
        trainset: object, 
        valset: object | None = None, 
        task_callbacks: Sequence[tf.keras.callbacks.Callback] | None = None, 
        fit_method: str = "fit", 
        fit_kwargs: dict[str, object] | None = None
    ) -> dict[str, list[float]]:
        """Fit one task phase through the shared training API.

        The closure uses outer epochs, verbosity, and optimizer_steps_per_epoch. A requested
        fit-batch budget repeats finite datasets without exposing an infinite public stream;
        progressive stages use their stage/final epoch budgets. Automatic per-call config,
        weight, GIF, and periodic report writes are disabled. Supplied callbacks may still
        perform their configured side effects. Model training and optimizer updates occur in
        place. Early stopping can finish before the requested fit-batch budget has been
        consumed.

        Args:
            model (tf.keras.Model): Standalone classifier, VAE, or diffusion wrapper for
                this phase.
            trainset (object): tf.data.Dataset for ordinary/diffusion training, or VAE array
                input.
            valset (object | None): Optional phase validation dataset or VAE (images,
                labels) pair; None disables validation. Defaults to ``None``.
            task_callbacks (Sequence[tf.keras.callbacks.Callback] | None): Callbacks
                attached to this fit; None supplies no extra phase callbacks. Defaults to
                ``None``.
            fit_method (str): Shared trainer method selector, including fit, train,
                fit_generator, fit_discriminator, or progressive variants. Defaults to
                ``'fit'``.
            fit_kwargs (dict[str, object] | None): Phase-specific Keras/VAE/curriculum
                options; None starts from an empty mapping. Defaults to ``None``.

        Returns:
            dict[str, list[float]]: Epoch histories returned by train_model with its
            normalized metric names.

        Raises:
            ValueError: If the fit selector, curriculum, or data structure is incompatible with the model.
            TrainingDiverged: If an installed nonfinite-loss guard aborts fitting.
            tf.errors.ResourceExhaustedError: If TensorFlow cannot allocate training resources. Caller callbacks may raise their own errors.
        """

        phase_fit_kwargs = dict(fit_kwargs or {})
        phase_trainset = trainset
        # Repeat a finite task dataset only for the explicit fixed-update
        # protocol; VAE's array-based ``train`` method owns its own repetition.
        if optimizer_steps_per_epoch is not None:
            phase_fit_kwargs["steps_per_epoch"] = optimizer_steps_per_epoch
            # Dataset inputs can be repeated to supply the requested optimizer-step budget.
            if isinstance(phase_trainset, tf.data.Dataset):
                fixed_step_epochs = epochs
                # Progressive stages create separate fit iterators and own
                # their epoch budgets instead of using the outer value.
                if "progressively" in phase_fit_kwargs.get("fit_method", fit_method):
                    stage_epochs = int(phase_fit_kwargs.get("stage_epochs", 1))
                    final_epochs = phase_fit_kwargs.get("final_epochs")
                    # Use the stage epoch budget for an omitted final budget; otherwise use
                    # the explicit value.
                    final_epochs = stage_epochs if final_epochs is None \
                        else int(final_epochs)
                    fixed_step_epochs = max(stage_epochs, final_epochs, 1)
                phase_trainset = _finite_fixed_step_dataset(
                    phase_trainset, 
                    optimizer_steps_per_epoch, 
                    fixed_step_epochs
                )

        # Identify the ordinary fit before its native Keras progress bar starts.
        if semantic_trainer is not None and verbose:
            phase = {
                "fit": "joint training", "fit_joint": "joint training", 
                "fit_generator": "generator training", "fit_discriminator": "classifier training", 
                "fit_teacher": f"{phase_fit_kwargs.get('teacher_name', 'previous')} teacher training"
            }.get(fit_method, fit_method.replace("_", " "))
            # A positive VI weight adds the semantic objective to the same student minibatch.
            if hybrid_v2 and fit_method in ("fit", "fit_joint") and semantic_trainer.options.pretrain_vi_weight:
                phase = "joint training with TMCL view invariance"
            print(f"Task {task_index + 1} {phase}", flush=True)

        return train_model(
            None, 
            model, 
            phase_trainset, 
            valset=valset, 
            save_config_=False, 
            extra_callbacks=task_callbacks, 
            epochs=epochs, 
            results_path=None, 
            show_images=True, 
            save_gifs=False, 
            report_every_epoch=False, 
            save_weights=False, 
            fit_method=fit_method, 
            fit_kwargs=phase_fit_kwargs, 
            verbose=verbose
        )


    def _report_task_model(
        history: dict[str, list[float]], 
        model: tf.keras.Model, 
        trainset: object, 
        evaluation_set: object, 
        split_name: str = "testset", 
        fit_method: str = "fit", 
        fit_kwargs: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Evaluate one task phase without producing ordinary report files.

        The closure uses outer verbosity. It disables CSV, final images/GIFs, and duplicate
        generic ensemble evaluation because the learner builds ensemble task matrices
        separately. Verbose mode may still display a history plot.

        Args:
            history (dict[str, list[float]]): Phase metric histories used by optional
                interactive history plots.
            model (tf.keras.Model): Trained phase model passed to the common reporter.
            trainset (object): Training input retained for the reporter signature; train-set
                evaluation is disabled.
            evaluation_set (object): Validation or allowed test split to evaluate through
                the reporter's valset parameter.
            split_name (str): Prefix replacing valset in returned report keys; development
                supplies valset and other phases use testset. Defaults to ``'testset'``.
            fit_method (str): Actual method used for this phase; defaults to ordinary fit.
                Custom/progressive methods do not imply a simple validation epoch cadence.
            fit_kwargs (dict[str, object] | None): Actual phase fit options, including
                validation_freq and initial_epoch; None means validation every epoch.
                Defaults to ``None``.

        Returns:
            dict[str, object]: Nested phase evaluation values with split-appropriate key
            prefixes.

        Raises:
            ValueError: If history coordinates or evaluation inputs/settings violate the selected reporter contract.
        """

        reported = report(
            None, 
            history, 
            model, 
            trainset, 
            valset=evaluation_set, 
            results_path=None, 
            save_history_plot=False, 
            save_csv=False, 
            show_history_plot=bool(verbose) and (semantic_trainer is None or plot_results), 
            plot_without_20percent=False, 
            run_trainset_eval=False, 
            run_valset_eval=True, 
            save_final_images=False, 
            show_final_images=False, 
            save_final_gifs=False, 
            # Per-task ensemble matrices are evaluated explicitly below; the
            # generic cumulative report would duplicate that expensive pass.
            evaluate_ensemble_accuracy=False, 
            ensemble_accuracy_kwargs=ensemble_accuracy_kwargs, 
            fit_method=fit_method, 
            fit_kwargs=dict(fit_kwargs or {}), 
            verbose=verbose
        )
        # The generic reporter always calls its second split ``valset``. Rename
        # it only when this is the locked confirmatory/legacy test split.
        # Rename validation-prefixed report keys for the selected split; preserve other keys.
        return {
            key.replace("valset", split_name, 1)
            if key.startswith("valset") else key: value
            for key, value in reported.items()
        }


    def _phase_callbacks(
        default_monitor: str, 
        default_mode: str = "max", 
        legacy_patience: int = 0, 
        include_generative: bool = False
    ) -> list[tf.keras.callbacks.Callback]:
        """Assemble the callbacks appropriate to one active training phase.

        Positive effective patience creates built-in callbacks; nonpositive patience does
        not. Caller callback objects are reused, not cloned, and their order is retained.

        Args:
            default_monitor (str): Accuracy or loss metric used when the caller did not
                override callback_monitor.
            default_mode (str): Monitor direction used when callback_monitor_mode is absent.
                Defaults to ``'max'``.
            legacy_patience (int): Phase patience used only when the outer callback_patience
                is None. Defaults to ``0``.
            include_generative (bool): Whether to append generator-specific callbacks after
                shared caller callbacks. Defaults to ``False``.

        Returns:
            list[tf.keras.callbacks.Callback]: Built-in patience callbacks followed by the
            requested shared and generator callbacks.

        Raises:
            None: Callback construction supplies its own framework validation.
        """

        # Use legacy patience only when no explicit callback patience was provided.
        patience = legacy_patience if callback_patience is None else callback_patience
        selected = []

        # Positive patience enables early stopping for this training phase.
        if patience > 0:
            selected = get_callbacks(
                monitor=callback_monitor or default_monitor, 
                mode=callback_monitor_mode or default_mode, 
                patience=patience, 
                verbose=verbose
            )

        # Append caller callbacks when a callback collection was supplied.
        if callbacks_list is not None:
            selected += list(callbacks_list)

        # Generator phases also receive their optional generative callbacks.
        if include_generative and generative_callbacks_list is not None:
            selected += list(generative_callbacks_list)

        return selected


    load_dataset_fn_kwargs_default = {"preprocess": None, "onehot_labels": False}
    load_dataset_fn_kwargs = {
        **load_dataset_fn_kwargs_default, 
        **(load_dataset_fn_kwargs or {})
    }

    compile_args = dict(compile_args or {})
    # Clone an explicitly configured optimizer before the task loop mutates it.
    if "optimizer" in compile_args:
        compile_args["optimizer"] = _fresh_optimizer(compile_args["optimizer"])

    ensemble_accuracy_kwargs = dict(ensemble_accuracy_kwargs or {})
    snapshot_network_name = str(snapshot_network_name).lower()
    # Restrict teacher snapshots to actual wrapper network branches.
    if snapshot_network_name not in ("raw", "ema"):
        raise ValueError("snapshot_network_name must be 'raw' or 'ema'.")

    # The legacy flag requests computation; the new flag additionally makes
    # ensemble results authoritative for continual metrics.
    evaluate_ensemble_accuracy = bool(
        evaluate_ensemble_accuracy or use_ensemble_accuracy
    )
    generative_model_compile_args = {
        "optimizer": "adam", 
        "loss": "mse", 
        **(generative_model_compile_args or {})
    }
    generative_model_compile_args["optimizer"] = _fresh_optimizer(
        generative_model_compile_args["optimizer"]
    )

    buffer_kwargs_default = {
        "maxlen": 10_000, 
        "sample_num": 1_000, 
        "insert_num": 1_000, 
        "seed": None, 
        "strategy": "fifo"
    }
    buffer_kwargs = {**buffer_kwargs_default, **(buffer_kwargs or {})}

    generative_model_kwargs_default = {"train_num": 1_000, "samples_per_class": 1_000}
    generative_model_kwargs = {
        **generative_model_kwargs_default, 
        **(generative_model_kwargs or {})
    }

    (
        baseline, 
        remove_prev_classes, 
        use_buffer, 
        use_generative_replay, 
        use_generative_model_classifier, 
        use_distillation, 
        buffer_kwargs
    ) = _resolve_baseline_controls(
        baseline, 
        generative_model, 
        use_buffer, 
        buffer_kwargs, 
        remove_prev_classes, 
        use_generative_replay, 
        use_generative_model_classifier, 
        use_distillation
    )

    experiment_phase = str(experiment_phase).lower()
    # Restrict reporting to legacy, development, and the two frozen study modes.
    if experiment_phase not in ("legacy", "development", "confirmation", "benchmark"):
        raise ValueError(
            "experiment_phase must be 'legacy', "
            "'development', 'confirmation', or 'benchmark'."
        )

    replay_budget_mode = str(replay_budget_mode).lower()
    # Keep replay accounting under an explicitly supported exposure contract.
    if replay_budget_mode not in ("legacy", "fixed_total", "match_current"):
        raise ValueError("replay_budget_mode must be 'legacy', 'fixed_total', or 'match_current'.")

    # Normalize an explicit shared optimizer-step budget before routing it to phases.
    if optimizer_steps_per_epoch is not None:
        optimizer_steps_per_epoch = int(optimizer_steps_per_epoch)
        # Keep the dedicated all-phase control unambiguous with the historical
        # diffusion-only fit mapping.
        if "steps_per_epoch" in fit_kwargs:
            raise ValueError(
                "Set optimizer_steps_per_epoch or fit_kwargs.steps_per_epoch, "
                "not both."
            )

    # A matched old-data budget must be named explicitly in fixed-total mode.
    if replay_budget_mode == "fixed_total" and replay_old_examples is None:
        raise ValueError("fixed_total replay requires replay_old_examples to be set.")

    # Current-matched generation has no explicit budget or historical-real-data source.
    if replay_budget_mode == "match_current" and (
        replay_old_examples is not None or replay_current_examples is not None
        or not remove_prev_classes or use_buffer
        or generative_model is None or not use_generative_replay
    ):
        raise ValueError(
            "match_current replay requires generative replay, remove_prev_classes=True, "
            "no buffer, and replay_old_examples=replay_current_examples=None."
        )

    # Current-matched replay infers a positive quota after loading; other modes already
    # expose an explicit total or historical buffer/per-class generator count.
    old_replay_count = 1 if replay_budget_mode == "match_current" else replay_old_examples \
        if replay_budget_mode == "fixed_total" else (
            buffer_kwargs["sample_num"] if use_buffer
            else generative_model_kwargs["samples_per_class"]
        )
    buffer_can_replay = use_buffer \
        and (buffer_kwargs["maxlen"] is None or buffer_kwargs["maxlen"] > 0) \
        and (baseline == "reservoir_er" or buffer_kwargs["insert_num"] > 0)
    generator_can_replay = generative_model is not None \
        and use_generative_replay
    has_old_replay = old_replay_count > 0 \
        and (buffer_can_replay or generator_can_replay)
    # A discarded singleton first task needs old-data replay to become learnable later.
    if len(original_task_groups[0]) == 1 \
    and remove_prev_classes and not has_old_replay:
        raise ValueError(
            "A new-only singleton-first schedule cannot learn its one-way "
            "softmax before discarding that class. Use cumulative or a "
            "positive buffered/generative replay exposure instead."
        )
    replay_candidate_multiplier = int(replay_candidate_multiplier)
    replay_selection = str(replay_selection).lower()
    # Reject replay selectors outside the implemented candidate-selection methods.
    if replay_selection not in REPLAY_SELECTIONS:
        raise ValueError(
            "replay_selection must be one of "
            f"{sorted(REPLAY_SELECTIONS)}."
        )
    # Only class quotas or an untruncated balanced pool preserve exact match-current exposure.
    if replay_budget_mode == "match_current" and not (
        replay_selection == "uniform" or replay_selection in BALANCED_SCORED_REPLAY
        or replay_selection == "all" and replay_candidate_multiplier == 1
    ):
        raise ValueError(
            "match_current replay requires 'uniform', a balanced scored selector, or 'all' "
            "with replay_candidate_multiplier=1, to preserve equal class counts."
        )
    replay_surprise_weight = float(replay_surprise_weight)
    # Treat False as disabled caching; normalize named cache modes to lowercase.
    replay_cache_mode = "off" if replay_cache_mode is False \
        else str(replay_cache_mode).lower()
    mechanistic_max_samples = int(mechanistic_max_samples)
    # Reject simultaneous buffered and generated replay sources.
    if use_buffer and generative_model is not None:
        raise ValueError(
            "The replay buffer and a generative model cannot be used together."
        )
    # A positive fixed old-data budget requires an enabled replay source.
    if replay_budget_mode == "fixed_total" \
    and replay_old_examples > 0 \
    and not (use_buffer or (generative_model is not None and use_generative_replay)):
        raise ValueError(
            "A positive fixed old-example budget requires buffer or "
            "generative replay."
        )

    # Infer feature inputs from the tuned classifier name when the option is omitted.
    if return_features is None:
        return_features = "dnn" in str(tuned_model_path).lower()
    # An explicit feature-input option takes precedence over filename inference.
    else:
        return_features = bool(return_features)

    # Saved feature vectors cannot receive spatial image padding.
    if pad and return_features:
        raise ValueError("pad is not supported for saved feature inputs.")

    # Construct a replay buffer only for buffered-replay runs.
    if use_buffer:
        # Derive the buffer seed from the experiment when available; otherwise retain its
        # configured seed.
        buffer = ReplayBuffer(
            maxlen=buffer_kwargs["maxlen"], 
            strategy=buffer_kwargs["strategy"], 
            seed=derive_seed(seed, "replay_buffer")
                if seed is not None else buffer_kwargs["seed"]
        )

    # Wrap raw classifier-capable diffusion networks before training or replay.
    if isinstance(generative_model, (
        DiTClassifier, 
        DiTEncoderDecoderClassifier, 
        UNetClassifier
    )):
        # Enable the initial classifier distillation coefficient only for distilled runs.
        generative_model = DiffusionClassifier(
            network=generative_model, 
            teacher_network=teacher_network, 
            classifier_teacher_network=classifier_teacher_network, 
            noise_teacher_network=noise_teacher_network, 
            defer_teacher=use_distillation, 
            clf_distil_loss_coef=8.6e-3 if use_distillation else 0., 
            mask_by_nulls=generative_model.use_cfg, 
            test_steps=min(50, generative_model.timesteps), 
            seed=seed
        )
        generative_model.compile(**generative_model_compile_args)
    # Wrap raw generator-only diffusion networks.
    elif isinstance(generative_model, (
        DiTDecoder, 
        DiTEncoderDecoder, 
        DiffusionTransformer, 
        UNet
    )):
        # Classifier specialists require a classifier-capable wrapper.
        if classifier_teacher_network is not None:
            raise ValueError("classifier_teacher_network requires a DiffusionClassifier.")
        # Enable the initial noise distillation coefficient only for distilled runs.
        generative_model = DiffusionModel(
            network=generative_model, 
            teacher_network=teacher_network, 
            noise_teacher_network=noise_teacher_network, 
            defer_teacher=use_distillation, 
            noise_distil_loss_coef=1. if use_distillation else 0., 
            test_steps=min(50, generative_model.timesteps), 
            seed=seed
        )
        generative_model.compile(**generative_model_compile_args)
    # Install an optional first-task teacher on an existing wrapper.
    elif teacher_network is not None and isinstance(
        generative_model, 
        DiffusionModel
    ) and getattr(generative_model, "teacher_network", None) is not teacher_network:
        generative_model.set_teacher_network(teacher_network)
    # Reject supplied generators outside the supported VAE and diffusion families.
    elif generative_model is not None and not isinstance(
        generative_model, 
        (VariationalAutoencoder, DiffusionModel)
    ):  # Reject objects that cannot provide supported generative replay.
        raise TypeError(
            "generative_model must be a supported VAE, "
            "diffusion network, or diffusion wrapper."
        )

    # Runtime specialists remain separate from the previous-student snapshot.
    for role, teacher in (
        ("classifier", classifier_teacher_network), ("noise", noise_teacher_network)
    ):
        # An explicit specialist is installed only on a compatible diffusion owner.
        if teacher is not None:
            # Non-diffusion generators cannot own noise or classifier distillation roles.
            if not isinstance(generative_model, DiffusionModel):
                raise ValueError("Runtime specialists require a diffusion generative_model.")
            # Pure denoisers expose only previous, current, and noise teacher roles.
            if role not in generative_model.get_teacher_names():
                raise ValueError("classifier_teacher_network requires a DiffusionClassifier.")
            # Preserve a caller's existing selected owner when it is already attached.
            if generative_model.get_teacher_network(role) is not teacher:
                getattr(generative_model, "set_" + role + "_teacher_network")(teacher)

    # Diffusion wrappers own image conversion, including continual and replay data.
    if isinstance(generative_model, DiffusionModel) and load_dataset_fn_kwargs.get(
        "preprocess"
    ) not in (None, ""):
        raise ValueError(
            "Diffusion loaders require preprocess=None; configure "
            "generative_model.preprocess_type instead."
        )

    # Reject teachers for replay models without a diffusion wrapper.
    if teacher_network is not None and not isinstance(generative_model, DiffusionModel):
        raise ValueError("teacher_network requires a diffusion generative_model.")

    # Restrict automatic self-distillation to diffusion wrappers.
    if use_distillation and not isinstance(generative_model, DiffusionModel):
        raise ValueError("use_distillation requires a diffusion generative_model.")

    specialist_names = tuple(
        name for name in generative_model.get_teacher_names()
        if name not in ("previous", "current")
        and generative_model.get_teacher_network(name) is not None
    ) if isinstance(generative_model, DiffusionModel) else ()
    specialist_mode = bool(specialist_names)
    trainable_specialists = specialist_mode and generative_model.trainable_teacher
    trainable_teacher = isinstance(generative_model, DiffusionModel) \
        and generative_model.trainable_teacher and not specialist_mode
    persistent_teacher = trainable_teacher and generative_model.teacher_training == "each_task"
    current_teacher_factories = dict(current_teacher_factories or {})
    current_teacher_callbacks = dict(current_teacher_callbacks or {})
    # Role-specific construction and callbacks must name actual independently fitted specialists.
    for options in (current_teacher_factories, current_teacher_callbacks):
        # A missing role must not silently turn the requested teacher treatment off.
        if set(options) - set(specialist_names):
            raise ValueError("Current teacher options require an attached noise or classifier specialist.")
        # Frozen supplied experts cannot consume fitting callbacks or fresh constructors.
        if options and not trainable_specialists:
            raise ValueError("Current teacher options require trainable current specialists.")
    # Fresh task experts require a constructor at every task boundary.
    if current_teacher_factories:
        # Reject non-callables and schedules that would retain task-one teachers.
        if generative_model.teacher_training != "each_task" \
        or not all(callable(factory) for factory in current_teacher_factories.values()):
            raise ValueError("Current teacher factories require callable constructors and each-task training.")
    # Recovery must not silently omit runtime factories or specialist callback state.
    if (current_teacher_factories or current_teacher_callbacks) and (save_task_checkpoints or resume_from is not None):
        raise ValueError("Current teacher factories/callbacks do not support checkpoint save/resume.")
    # A named no-KD control must not inherit an already active supplied teacher.
    # Unnamed custom runs retain their explicit teacher behavior; unused positive
    # coefficients without an available teacher do not add a distillation objective.
    if baseline in ("joint_none", "joint_replay", "diffusion_replay") \
    and isinstance(generative_model, DiffusionModel) \
    and _has_positive_distillation_objective(
        generative_model, 
        previous_teacher_available=(generative_model.teacher_network is not None or trainable_teacher)
    ):
        raise ValueError(
            f"Named no-KD baseline {baseline!r} cannot include an active "
            "previous/current teacher objective; disable its coefficients "
            "or use an unnamed custom treatment."
        )
    # An explicit Boolean keeps configuration typos from enabling another teacher.
    if not isinstance(dual_teacher_distillation, bool):
        raise ValueError("dual_teacher_distillation must be a bool.")
    # Both supported initializations construct an independent task-local trainer.
    if current_teacher_init not in ("fresh", "student"):
        raise ValueError("current_teacher_init must be 'fresh' or 'student'.")
    # Supplied specialists already own the current roles; the legacy factory must stay off.
    if specialist_mode and dual_teacher_distillation:
        raise ValueError("Supplied specialists cannot use legacy dual_teacher_distillation.")
    # Independent teacher phases require complete task boundaries for exact recovery.
    if specialist_mode and getattr(generative_model, "checkpoint_interval", 0) > 0:
        raise ValueError("Specialist teachers support task-boundary recovery, not optimizer-step checkpointing.")
    # Dual training requires frozen previous snapshots and a separate current trainer.
    if dual_teacher_distillation:
        # Previous-task retention remains owned by the existing distillation lifecycle.
        if not use_distillation or not isinstance(generative_model, DiffusionModel):
            raise ValueError("dual_teacher_distillation requires use_distillation and a diffusion wrapper.")
        # Legacy persistent-teacher training would replace the previous-task role.
        if trainable_teacher:
            raise ValueError("dual_teacher_distillation cannot be combined with trainable_teacher=True.")
        # Active current-teacher fits do not yet have an optimizer-step recovery protocol.
        if getattr(generative_model, "checkpoint_interval", 0) > 0:
            raise ValueError("Dual-teacher training supports task-boundary recovery, not optimizer-step checkpointing.")
        generative_model.set_current_teacher_network(None)
        object.__setattr__(generative_model, "_current_teacher_model", None)
    # Opt-in teacher training can start from an independent copy of the initial student.
    if trainable_teacher:
        # Ordinary heads need an explicit scheduled-label growth contract.
        if isinstance(generative_model, DiffusionClassifier) \
        and generative_model._uses_keras_teacher_fit(generative_model.teacher_network) \
        and not generative_model.teacher_dynamic_classes:
            raise ValueError(
                "Continual Keras teacher training requires teacher_dynamic_classes=True; "
                "use teacher_training='each_task' to grow before each task."
            )
        # Explicit teachers retain their own architecture and initial weights.
        if generative_model.teacher_network is None:
            generative_model.set_teacher_network(generative_model.snapshot_teacher_network("raw"))
        # A runtime teacher can have been attached after the student's compile call.
        if getattr(generative_model, "_teacher_model", None) is None:
            generative_model._compile_teacher()
        generative_model._get_teacher_model()

    # Current specialists train independently without replacing the previous student snapshot.
    if trainable_specialists:
        for name in specialist_names:
            teacher = generative_model.get_teacher_network(name)
            # Ordinary classifier heads need persistent dataset-label discovery across tasks.
            if isinstance(generative_model, DiffusionClassifier) \
            and generative_model._uses_keras_teacher_fit(teacher) and not generative_model.teacher_dynamic_classes:
                raise ValueError("Continual classifier specialists require teacher_dynamic_classes=True.")
            owner = generative_model.get_teacher_model(name)
            # Initial defaults must not reset an already fitted specialist optimizer.
            if not owner.compiled:
                generative_model._compile_teacher(teacher_name=name)
            # Retained compilation still requires independent update state for every role.
            else:
                for optimizer_name in ("optimizer", "gen_optimizer", "clf_optimizer"):
                    optimizer = getattr(owner, optimizer_name, None)
                    generative_model._check_teacher_optimizer(optimizer, generative_model)
                    for other_name in generative_model.get_teacher_names():
                        # A role may share its own owner but never another role's optimizer.
                        if other_name != name:
                            other_owner = getattr(
                                generative_model, generative_model._teacher_state_attribute(other_name), None
                            ) or generative_model.get_teacher_network(other_name)
                            generative_model._check_teacher_optimizer(optimizer, other_owner)

    scored_replay_selection = replay_selection in SCORED_REPLAY
    # Confidence and surprise selection require a diffusion classifier teacher.
    if scored_replay_selection and not isinstance(
        generative_model, DiffusionClassifier
    ):
        raise ValueError(
            "confidence/surprise replay selection "
            "requires a DiffusionClassifier teacher."
        )

    # Candidate caching is available only for enabled generated replay.
    if replay_cache_mode != "off" and not (
        generative_model is not None and use_generative_replay
    ):
        raise ValueError("Replay candidate caching requires enabled generative replay.")

    # Reject a silent raw fallback when an EMA-teacher ablation was requested.
    needs_snapshot_teacher = use_distillation or scored_replay_selection or (
        mechanistic_metrics and isinstance(generative_model, DiffusionClassifier)
    )
    # EMA treatments must never fall back silently to the raw student branch.
    if needs_snapshot_teacher and snapshot_network_name == "ema" \
    and getattr(generative_model, "ema_network", None) is None:
        raise ValueError("snapshot_network_name='ema' requires EMA to be enabled.")

    # A distilled run must actually enable at least one teacher loss.
    if use_distillation and not _has_positive_distillation_objective(
        generative_model, dual_teacher_distillation=dual_teacher_distillation
    ):
        raise ValueError("use_distillation requires a positive distillation objective.")
    # Frozen old-class snapshots cannot supervise new-only rows. Disclose the
    # guaranteed-empty sole treatment without changing intentional ablation controls.
    # Persistent teachers may learn new classes; current/noise objectives and real
    # or replayed old rows may also make the configured treatment nonempty.
    if use_distillation and len(original_task_groups) > 1 and not persistent_teacher \
    and remove_prev_classes and not has_old_replay \
    and isinstance(generative_model, DiffusionClassifier) \
    and generative_model.clf_distil_scope == "old_classes" \
    and _has_classifier_distillation_objective(generative_model) \
    and float(generative_model.previous_teacher_clf_loss_weight) > 0. \
    and not (float(tf.keras.backend.get_value(generative_model.noise_distil_loss_coef)) > 0.
             and float(generative_model.previous_teacher_noise_loss_weight) > 0.) \
    and not _has_positive_distillation_objective(
        generative_model, dual_teacher_distillation=dual_teacher_distillation, 
        previous_teacher_available=False
    ):
        warnings.warn(
            "Guaranteed-empty distillation after the first task: previous-teacher-only "
            "clf_distil_scope='old_classes' excludes every new-only training row, with "
            "no old replay or alternative active teacher objective. Its KD loss and "
            "gradient are zero. Retaining the configured scope for explicit controls; "
            "an active retention treatment requires an explicit scope or exposure change.", 
            RuntimeWarning, stacklevel=2
        )
    # Active previous-role replay-only KD needs actual old-row exposure. Current
    # experts override this scope with their own real-class support, and inactive
    # classifier terms do not impose a replay requirement on noise-only KD.
    if use_distillation \
    and isinstance(generative_model, DiffusionClassifier) \
    and generative_model.clf_distil_scope == "replay_only" \
    and _has_classifier_distillation_objective(generative_model) \
    and float(generative_model.previous_teacher_clf_loss_weight) > 0. \
    and not has_old_replay:
        raise ValueError(
            "Active previous-teacher clf_distil_scope='replay_only' requires "
            "positive generated replay exposure."
        )
    # Prevent a progressive selector from being silently ignored by VAE,
    # classifier-only, or fixed-buffer continual training.
    if fit_method == "fit_progressively" and not isinstance(
        generative_model, DiffusionModel
    ):
        raise ValueError("fit_progressively requires a diffusion replay model.")
    # Continual curricula fail before the first classifier/generator phase starts.
    if fit_method == "fit_progressively":
        validate_progressive_classifier_growth(generative_model, fit_kwargs)

    # Display preferences belong to this run, not to the serializable model.
    show_network_summary = True if show_network_summary is None else bool(show_network_summary)

    # Explicitly sized hybrid recipes also support historical fixed-head experiments.
    if isinstance(generative_model, DiffusionModel) and not getattr(
        generative_model.network, "dynamic_num_classes", False
    ) and semantic_trainer is None:
        raise ValueError(
            "Continual diffusion networks must be initialized with "
            "num_classes=None."
        )

    # Using the generator's classifier requires a classifier-bearing diffusion wrapper.
    if use_generative_model_classifier and not isinstance(
        generative_model, DiffusionClassifier
    ):
        raise ValueError(
            "use_generative_model_classifier requires a "
            "DiffusionClassifier."
        )
    use_diffusion_classifier = use_generative_model_classifier
    readout_overrides = {
        "raw_single_pass": evaluate_task_raw_single_pass, "ema_single_pass": evaluate_task_ema_single_pass, 
        "raw_ensemble": evaluate_task_raw_ensemble, "ema_ensemble": evaluate_task_ema_ensemble
    }
    explicit_readouts = any(value is not None for value in readout_overrides.values())
    ordinary_mode, ensemble_mode, task_modes = _task_readout_modes(
        generative_model, use_diffusion_classifier, evaluate_ensemble_accuracy, ensemble_accuracy_kwargs, readout_overrides
    )
    primary_mode = ensemble_mode if use_ensemble_accuracy else ordinary_mode
    # Native pruning consumes the primary validation matrix; an external stage owner computes its own objective.
    if min_task_average_accuracy is not None and primary_mode not in task_modes:
        raise ValueError(f"The task accuracy objective requires evaluate_task_{primary_mode}.")
    # Attached diffusion classifiers consume images instead of saved dense features.
    if use_diffusion_classifier:
        return_features = False

    # VAE replay has conditioning and label-format requirements of its own.
    if isinstance(generative_model, VariationalAutoencoder):
        # An unconditional VAE cannot generate replay for requested old classes.
        if not generative_model.conditioned:
            raise ValueError("A replay VAE must be conditioned.")
        # The conditioned VAE replay path expects one-hot labels.
        if not load_dataset_fn_kwargs["onehot_labels"]:
            raise ValueError("VAE replay requires one-hot labels.")
    # Diffusion replay uses spatial image inputs.
    elif isinstance(generative_model, DiffusionModel):
        # Reject saved feature vectors for the image-space diffusion path.
        if return_features:
            raise ValueError("Diffusion replay requires image data.")

    # V2 determines its own two-phase training protocol.
    train_classifier_separately = isinstance(generative_model, DiffusionClassifierV2)
    # Use the diffusion network's existing classifier head as the initial head.
    if use_diffusion_classifier:
        prev_model = generative_model.network.classifier
    # Standalone classifiers start from the saved tuned architecture.
    else:
        prev_model = get_model(
            1, 
            model_type="hp-tuned", 
            model_path=tuned_model_path, 
            compile_args=compile_args, 
            use_loaded_opt=use_loaded_opt, 
            show_network_summary=show_network_summary, 
            verbose=0, 
            seed=seed
        )


    def _recovery_trackables() -> dict[str, object]:
        """Collect the current models, optimizers, and frozen teacher for checkpointing.

        The closure reads the current prev_model and generative_model references. V2
        generator and discriminator optimizers are included independently, and the untracked
        teacher is explicitly attached to the checkpoint mapping. Objects are referenced
        directly; this helper neither saves nor clones their state.

        Args:
            None.

        Returns:
            dict[str, object]: Stable role names mapped to TensorFlow trackables. The
            classifier is always represented; absent optimizer, generator, or teacher roles
            are omitted.

        Raises:
            ValueError: If a specialist role cannot resolve its configured training owner.
        """

        objects: dict[str, object] = {"classifier": prev_model}
        classifier_optimizer = getattr(prev_model, "optimizer", None)
        # Checkpoint the standalone classifier optimizer when one is attached.
        if classifier_optimizer is not None:
            objects["classifier_optimizer"] = classifier_optimizer

        # Include replay-model state only when a generator exists.
        if generative_model is not None:
            objects["replay_model"] = generative_model
            replay_optimizer = getattr(generative_model, "optimizer", None)
            # Checkpoint the replay model's primary optimizer when available.
            if replay_optimizer is not None:
                objects["replay_optimizer"] = replay_optimizer

            generator_optimizer = getattr(generative_model, "gen_optimizer", None)
            classifier_phase_optimizer = getattr(
                generative_model, 
                "clf_optimizer", 
                None
            )

            # V2's generator optimizer has separate state to checkpoint.
            if generator_optimizer is not None:
                objects["generator_optimizer"] = generator_optimizer

            # V2's classifier optimizer also has separate state to checkpoint.
            if classifier_phase_optimizer is not None:
                objects["classifier_phase_optimizer"] = (classifier_phase_optimizer)

            teacher = getattr(generative_model, "teacher_network", None)
            # Save the frozen next-task teacher outside wrapper tracking.
            if teacher is not None:
                objects["teacher"] = teacher

            teacher_model = getattr(generative_model, "_teacher_model", None)
            # Persistent teachers keep their own optimizer and wrapper state across tasks.
            if trainable_teacher and teacher_model is not None:
                objects["teacher_model"] = teacher_model
                for name in ("optimizer", "gen_optimizer", "clf_optimizer"):
                    optimizer = getattr(teacher_model, name, None)
                    # V2 exposes phase optimizers in addition to its ordinary optimizer.
                    if optimizer is not None:
                        objects[f"teacher_{name}"] = optimizer

        # Specialist roles persist independently of the frozen previous-student network.
        for name in specialist_names:
            network = generative_model.get_teacher_network(name)
            objects[name + "_teacher"] = network
            # Frozen supplied experts need weights only; trainable owners also retain slots.
            if trainable_specialists:
                owner = generative_model.get_teacher_model(name)
                objects[name + "_teacher_model"] = owner
                for attribute in ("optimizer", "gen_optimizer", "clf_optimizer"):
                    optimizer = getattr(owner, attribute, None)
                    # Native V2 owners may expose multiple independent optimizers.
                    if optimizer is not None:
                        objects[name + "_teacher_" + attribute] = optimizer

        # Include semantic heads, gates, moments and optional SI target in the same atomic boundary.
        if semantic_trainer is not None:
            objects.update(semantic_trainer.checkpoint_trackables())
        return objects


    def _teacher_training_state(teacher_name: TeacherName = "previous") -> dict[str, object]:
        """Serialize one attached teacher's architecture and training metadata.

        Reads the selected cached owner without changing weights or optimizer
        iterations. Native wrappers retain resolution, constructor state and
        their original structural fine-tuning masks;
        ordinary Keras classifiers retain dataset-label-to-column mappings,
        dynamic-head metadata, and the original fine-tuning mask in traversal order.
        TensorFlow checkpoints separately own weights and optimizer slot values.

        Args:
            teacher_name (TeacherName): Role to serialize, normally previous, classifier, or
                noise in this lifecycle. Defaults to 'previous'. The role must be
                attached to the enclosing generative_model.

        Returns:
            dict[str, object]: kind ('native' or 'keras'), safe-YAML config text,
            compile_config (Keras mapping or None for a frozen teacher), and
            role-specific metadata. Native records include wrapper_class and integer
            current_resolution and trainable_mask (structural-path bool mapping or
            None). Keras records include trainable_mask (list[bool] or
            None), seen_classes (ordered label/column pairs), dynamic_classes (bool),
            and task_class_ids (list[int] or None). No model tensors are copied here.

        Raises:
            ValueError: If the selected role is unavailable or the teacher cannot supply a serializable configuration.
            TypeError: If Keras serialization cannot describe a teacher component.
            yaml.representer.RepresenterError: If safe YAML cannot encode the serialized configuration.
        """

        teacher_model = generative_model.get_teacher_model(teacher_name)
        training_enabled = trainable_teacher if teacher_name == "previous" else trainable_specialists
        compile_config = teacher_model.get_compile_config() if training_enabled else None
        # Plain Keras teachers persist their independent graph, mask and vocabulary.
        if isinstance(generative_model, DiffusionClassifier) \
        and generative_model._uses_keras_teacher_fit(teacher_model):
            layer_state = generative_model._get_keras_teacher_fit_state(teacher_name)
            serialized = tf.keras.utils.serialize_keras_object(teacher_model)
            serialized.pop("compile_config", None)
            return {
                "kind": "keras", 
                "config": yaml.safe_dump(serialized, sort_keys=False), 
                "compile_config": compile_config, 
                "trainable_mask": [bool(trainable) for _, trainable in layer_state[1]]
                                  if training_enabled and layer_state is not None else None, 
                "seen_classes": list(getattr(teacher_model, "_diffusion_seen_classes", {}).items()), 
                "dynamic_classes": bool(getattr(teacher_model, "_diffusion_dynamic_classes", False)), 
                "task_class_ids": (
                    list(teacher_model._diffusion_task_class_ids)
                    if getattr(teacher_model, "_diffusion_task_class_ids", None) is not None else None
                )
            }

        native_state = generative_model._get_native_teacher_fit_state(teacher_name)
        return {
            "kind": "native", 
            "wrapper_class": type(teacher_model).__name__, 
            "config": yaml.safe_dump(teacher_model.get_config(), sort_keys=False), 
            "compile_config": compile_config, 
            "current_resolution": teacher_model.current_resolution[0], 
            "trainable_mask": dict(native_state[1]) if native_state is not None else None
        }


    def _restore_teacher_training_state(
        state: dict[str, object], teacher_name: TeacherName = "previous"
    ) -> None:
        """Rebuild and attach a teacher before restoring checkpointed variables.

        Deserializes native wrapper or ordinary Keras architecture, restores label
        mappings and the original fine-tuning mask, and compiles when a saved compile
        configuration is present. It attaches the new owner to the selected role;
        weights, optimizer slots, and random counters are restored by the enclosing
        checkpoint routine afterward. Other teacher roles are unchanged.

        Args:
            state (dict[str, object]): Record emitted by _teacher_training_state.
                Missing kind selects the legacy native-wrapper format. Keras masks
                must match the reconstructed graph's parent-before-child traversal.
            teacher_name (TeacherName): Destination previous, classifier, or noise role.
                Defaults to 'previous', which also updates the legacy owner cache.

        Returns:
            None: Replaces the selected attached teacher and its cached training owner.

        Raises:
            KeyError: If required configuration or vocabulary fields are absent.
            ValueError: If the wrapper class is unsupported, the trainability mask disagrees with the graph, or Keras rejects restored settings.
            yaml.YAMLError: If the saved configuration is not valid safe YAML.
        """

        # Ordinary graphs restore their original fine-tuning mask before compilation.
        if state.get("kind", "native") == "keras":
            owner = tf.keras.utils.deserialize_keras_object(yaml.safe_load(state["config"]))
            flags = state.get("trainable_mask")
            # Frozen-only experts retain their serialized inference flags without optimizer slots.
            if flags is not None:
                layers = []

                def collect(layer: tf.keras.layers.Layer) -> None:
                    """Append a layer tree in the order used to capture teacher trainability.

                    Args:
                        layer (tf.keras.layers.Layer): Current parent, followed recursively by
                            its direct tracked children. No layer is rebuilt or mutated.

                    Returns:
                        None: Appends layer references to the enclosing layers list in preorder.

                    Raises:
                        None.
                    """

                    layers.append(layer)
                    for child in layer._flatten_layers(include_self=False, recursive=False):
                        collect(child)

                collect(owner)
                # A changed graph cannot interpret the saved layer-selection mask safely.
                if len(layers) != len(flags):
                    raise ValueError("Checkpoint teacher trainability mask does not match its graph.")
                for layer, flag in zip(layers, flags):
                    layer.trainable = bool(flag)
            object.__setattr__(owner, "_diffusion_seen_classes", dict(state["seen_classes"]))
            object.__setattr__(owner, "_diffusion_dynamic_classes", bool(state["dynamic_classes"]))
            # Taught output metadata remains distinct from the full classifier capacity.
            if state.get("task_class_ids") is not None:
                object.__setattr__(owner, "_diffusion_task_class_ids", tuple(state["task_class_ids"]))
        # Native specialists can use a noise-only wrapper even with a classifier student.
        else:
            wrapper_types = {value.__name__: value for value in (
                DiffusionModel, DiffusionClassifier, DiffusionClassifierV2, type(generative_model)
            )}
            wrapper_type = wrapper_types.get(state.get("wrapper_class", type(generative_model).__name__))
            # Unknown owners cannot be reconstructed as another scientific training objective.
            if wrapper_type is None:
                raise ValueError("Checkpoint teacher wrapper type is unsupported.")
            owner = wrapper_type.from_config(yaml.safe_load(state["config"]))
            owner.network.trainable = True
            owner.set_current_resolution(state["current_resolution"])
            # New native records preserve deliberately frozen layers before slot creation.
            if state.get("trainable_mask") is not None:
                restore_teacher_trainability(owner.network, state["trainable_mask"])
                object.__setattr__(owner.network, "_teacher_rebuild_trainability", dict(state["trainable_mask"]))

        # Only independently trained roles checkpoint their compile/optimizer state.
        if state.get("compile_config") is not None:
            owner.compile(**tf.keras.utils.deserialize_keras_object(state["compile_config"]))
        # Legacy ownership preserves the established raw-network attachment and cached wrapper.
        if teacher_name == "previous":
            generative_model.set_teacher_network(owner)
            object.__setattr__(generative_model, "_teacher_model", owner)
        # Specialist setters retain the selected owner and the saved output/task maps.
        else:
            getattr(generative_model, "set_" + teacher_name + "_teacher_network")(
                owner, class_ids=state.get("class_ids"), task_class_ids=state.get("task_class_ids")
            )


    def _prepare_optimizer_slots() -> None:
        """Materialize optimizer variables needed for exact checkpoint save or restore.

        The closure reads prev_model and generative_model. Diffusion wrappers first register
        their dynamic variables; V2 additionally prepares both phase-specific variable
        groups. Shared optimizer aliases are handled once. Legacy optimizers use
        _create_all_weights, newer ones use build. No gradient update is applied.

        Args:
            None.

        Returns:
            None: Existing optimizer objects acquire missing slot variables for the
            currently constructed model topology.

        Raises:
            ValueError: If the selected teacher or optimizer cannot accept the current variable topology.
        """

        optimizer_variables = []
        classifier_optimizer = getattr(prev_model, "optimizer", None)
        # Prepare slots for a standalone classifier optimizer when present.
        if classifier_optimizer is not None:
            optimizer_variables.append(
                (classifier_optimizer, prev_model.trainable_variables)
            )

        # Diffusion wrappers register their dynamically expanded optimizer variables.
        if isinstance(generative_model, DiffusionModel):
            generative_model._register_optimizer_variables()
            # V2 needs slots for both generator and classifier variable groups.
            if isinstance(generative_model, DiffusionClassifierV2):
                optimizer_variables.extend([
                    (
                        generative_model.gen_optimizer, 
                        generative_model.gen_trainable_variables or []
                    ), 
                    (
                        generative_model.clf_optimizer, 
                        generative_model.clf_trainable_variables or []
                    )
                ])
        # Other supplied generators use their ordinary optimizer variable list.
        elif generative_model is not None:
            replay_optimizer = getattr(generative_model, "optimizer", None)
            # Prepare generator slots only when an optimizer is attached.
            if replay_optimizer is not None:
                optimizer_variables.append(
                    (replay_optimizer, generative_model.trainable_variables)
                )

        teacher_model = getattr(generative_model, "_teacher_model", None)
        # Teacher weights are frozen between fits, but their optimizer still needs slots.
        if trainable_teacher and teacher_model is not None:
            # Ordinary teachers build slots only for their original fine-tuning mask.
            if isinstance(generative_model, DiffusionClassifier) \
            and generative_model._uses_keras_teacher_fit(teacher_model):
                try:
                    for layer, trainable in generative_model._keras_teacher_fit_state[1]:
                        layer.trainable = trainable
                    optimizer_variables.append((
                        teacher_model.optimizer, list(teacher_model.trainable_variables)
                    ))
                finally:
                    teacher_model.trainable = False
            # Native wrappers own dynamic variable registration and V2 phase groups.
            else:
                generative_model._restore_native_teacher_fit_state("previous")
                try:
                    teacher_model._register_optimizer_variables()
                    # V2 owns separate generator and classification variable selections.
                    if isinstance(teacher_model, DiffusionClassifierV2):
                        optimizer_variables.extend([
                            (teacher_model.gen_optimizer, teacher_model.gen_trainable_variables or []), 
                            (teacher_model.clf_optimizer, teacher_model.clf_trainable_variables or [])
                        ])
                finally:
                    teacher_model.network.trainable = False

        # Specialist slot creation uses each owner's original fine-tuning selection.
        if trainable_specialists:
            for name in specialist_names:
                owner = generative_model.get_teacher_model(name)
                # Ordinary classifiers retain a captured parent-before-child layer mask.
                if isinstance(generative_model, DiffusionClassifier) \
                and generative_model._uses_keras_teacher_fit(owner):
                    try:
                        for layer, trainable in generative_model._get_keras_teacher_fit_state(name)[1]:
                            layer.trainable = trainable
                        optimizer_variables.append((owner.optimizer, list(owner.trainable_variables)))
                    finally:
                        owner.trainable = False
                # Native specialists may own a different wrapper family than the student.
                else:
                    generative_model._restore_native_teacher_fit_state(name)
                    try:
                        owner._register_optimizer_variables()
                        # Joint V2 specialists retain both phase optimizer selections.
                        if isinstance(owner, DiffusionClassifierV2):
                            optimizer_variables.extend([
                                (owner.gen_optimizer, owner.gen_trainable_variables or []), 
                                (owner.clf_optimizer, owner.clf_trainable_variables or [])
                            ])
                    finally:
                        owner.network.trainable = False

        prepared = set()
        for optimizer, variables in optimizer_variables:
            # Skip absent optimizers and aliases already prepared through another role.
            if optimizer is None or id(optimizer) in prepared:
                continue

            prepared.add(id(optimizer))
            variables = list(variables)

            # Legacy Keras optimizers create slots through _create_all_weights.
            if hasattr(optimizer, "_create_all_weights"):
                optimizer._create_all_weights(variables)
            # Newer optimizer APIs create their slots through build.
            elif hasattr(optimizer, "build"):
                optimizer.build(variables)


    # Load the shared arrays once. Their local generator state is checkpointed
    # after every task and restored before the first resumed task.
    dataset_arrays, rng = _load_continual_arrays(
        load_dataset_fn, 
        class_order, 
        return_features, 
        load_dataset_fn_kwargs, 
        max_train_samples, 
        max_val_samples, 
        pad, 
        seed, 
        dataset_seed=dataset_seed, verbose=verbose if semantic_trainer is not None else False
    )

    replay_evaluator = None
    # Validate selected evaluator settings before training. Its networks load on first use.
    if evaluation_names and use_generative_replay and not use_buffer and generative_model is not None and task_limit > 1:
        # A vector loader needs an explicitly compatible representation.
        if feature_metrics_requested and return_features and replay_metric_feature_extractor_path is None:
            raise ValueError("Feature-vector replay requires replay_metric_feature_extractor_path for feature metrics.")
        replay_evaluator = GeneratedReplayEvaluator(
            evaluation_names, feature_extractor_path=replay_metric_feature_extractor_path, 
            classifier_path=replay_metric_classifier_path, max_samples=replay_metric_max_samples, 
            tstr_epochs=replay_metric_tstr_epochs, tstr_model_kwargs=replay_tstr_model_kwargs
        )

    matched_current_counts = None
    # Validate every planned current pool before training or checkpoint publication.
    if replay_budget_mode == "match_current":
        matched_current_counts = [
            _matched_current_class_count(dataset_arrays[1], group)
            for group in internal_task_groups
        ]

    # Semantic generation reuses declared replay quotas, independently of ordinary replay exposure.
    if semantic_trainer is not None and semantic_trainer.trainer.settings.consolidation_use_generated_replay \
    and semantic_trainer.trainer.settings.consolidation_epochs:
        for target_task in range(1, len(internal_task_groups)):
            old_count = sum(map(len, internal_task_groups[:target_task]))
            count = (matched_current_counts[target_task] * old_count if matched_current_counts is not None
                     else replay_old_examples if replay_budget_mode == "fixed_total"
                     else generative_model_kwargs["samples_per_class"] * old_count)
            # Enabling replay requires a nonempty generated population at each consuming task.
            if count <= 0:
                raise ValueError("Semantic generated replay requires a positive existing replay quota for every later task.")

    # Development requires nonempty validation data and cannot substitute locked test rows.
    if experiment_phase == "development" and (
        not use_valset or
        dataset_arrays[2] is None or
        len(dataset_arrays[2]) == 0
    ):
        raise ValueError(
            "development experiments require a nonempty validation split; "
            "the locked test split is never used as a substitute."
        )

    # Remove locked-test contents before fingerprints or task preprocessing can
    # inspect them during development. Empty copies preserve the loader's
    # shapes/dtypes without retaining views into the original test allocation.
    if experiment_phase == "development":
        dataset_arrays = (
            *dataset_arrays[:4], 
            np.asarray(dataset_arrays[4])[:0].copy(), 
            np.asarray(dataset_arrays[5])[:0].copy()
        )
    initial_generator_weight_descriptor = _model_weight_descriptor(generative_model)
    initial_teacher = getattr(generative_model, "teacher_network", teacher_network)
    initial_teacher_runtime = None
    # Runtime teachers are excluded from the student config and need their own identity.
    if trainable_teacher and isinstance(generative_model, DiffusionClassifier) \
    and generative_model._uses_keras_teacher_fit(initial_teacher):
        initial_teacher_runtime = {
            "dynamic_classes": bool(generative_model.teacher_dynamic_classes), 
            "seen_classes": list(getattr(initial_teacher, "_diffusion_seen_classes", {}).items()), 
            "trainable_mask": [bool(value) for _, value in generative_model._keras_teacher_fit_state[1]], 
            "compile_config": _recovery_descriptor(initial_teacher.get_compile_config())
        }
    specialist_descriptors = {}
    for name in specialist_names:
        network = generative_model.get_teacher_network(name)
        owner = generative_model.get_teacher_model(name)
        state = generative_model._get_keras_teacher_fit_state(name) \
                if isinstance(generative_model, DiffusionClassifier) else None
        specialist_descriptors[name] = {
            "topology": _model_topology_descriptor(owner), 
            "initial_weights": _model_weight_descriptor(network), 
            "seen_classes": list(getattr(network, "_diffusion_seen_classes", {}).items()), 
            "class_ids": getattr(generative_model, name + "_teacher_class_ids"), 
            "task_class_ids": getattr(generative_model, name + "_teacher_task_class_ids"), 
            "trainable_mask": [bool(value) for _, value in state[1]] if state is not None else (
                dict(generative_model._get_native_teacher_fit_state(name)[1])
                if generative_model._get_native_teacher_fit_state(name) is not None else None
            ), 
            "compile_config": _recovery_descriptor(owner.get_compile_config()) if trainable_specialists else None
        }
    dataset_names = ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")
    loader_descriptor = _recovery_descriptor(load_dataset_fn)
    loader_kwargs_descriptor = _recovery_descriptor(load_dataset_fn_kwargs)
    array_descriptors = {
        name: _array_recovery_descriptor(array)
        for name, array in zip(dataset_names, dataset_arrays)
    }
    generator_topology_descriptor = _model_topology_descriptor(generative_model)
    diffusion_preprocess_type = generative_model.preprocess_type \
        if isinstance(generative_model, DiffusionModel) else None
    replay_cache_context = fingerprint_state({
        "loader": loader_descriptor, 
        "loader_kwargs": loader_kwargs_descriptor, 
        "train_inputs": array_descriptors["x_train"], 
        "train_labels": array_descriptors["y_train"], 
        "generator_topology": generator_topology_descriptor, 
        "generator_initial_weights": initial_generator_weight_descriptor, 
        "dtype_policy": dtype_policy, 
        "diffusion_preprocess_type": diffusion_preprocess_type
    })

    # Seal every behavior-defining input used after a task boundary. Paths and
    # presentation-only switches are excluded, while model artifacts, configs,
    # data bytes, callbacks, schedules, precision, and replay policy are all
    # represented without process-local repr strings.
    run_descriptor = {
        # Version 7 authenticates wrapper-owned diffusion image coordinates.
        "schema": 7, 
        "schedule": {
            "class_num": class_num, 
            "class_order": class_order, 
            "task_groups": original_task_groups, 
            "task_size": task_size, 
            "class_order_mode": class_order_mode, 
            "task_order_mode": task_order_mode
        }, 
        "runtime": {
            "seed": seed, 
            "dtype_policy": dtype_policy, 
            "deterministic_ops": bool(deterministic_ops)
        }, 
        "data": {
            "loader": loader_descriptor, 
            "loader_kwargs": loader_kwargs_descriptor, 
            "return_features": bool(return_features), 
            "max_train_samples": max_train_samples, 
            "max_val_samples": max_val_samples, 
            "shuffle_buffer": shuffle_buffer, 
            "pad": pad, 
            "use_valset": bool(use_valset), 
            "diffusion_preprocess_type": diffusion_preprocess_type, 
            "arrays": array_descriptors
        }, 
        "training": {
            "remove_prev_classes": bool(remove_prev_classes), 
            "keep_same_model": bool(keep_same_model), 
            "use_loaded_opt": bool(use_loaded_opt), 
            "batch_size": batch_size, 
            "epochs": epochs, 
            "fit_method": fit_method, 
            "fit_kwargs": _recovery_descriptor(fit_kwargs), 
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch, 
            "compile_args": compile_recovery_descriptor(
                compile_args, strict=save_task_checkpoints or resume_from is not None
            ), 
            "generative_compile_args": compile_recovery_descriptor(
                generative_model_compile_args, 
                strict=save_task_checkpoints or resume_from is not None
            ), 
            "callbacks": callback_recovery_descriptor(
                list(callbacks_list or []), strict=save_task_checkpoints or resume_from is not None
            ), 
            "generative_callbacks": callback_recovery_descriptor(
                list(generative_callbacks_list or []), strict=save_task_checkpoints or resume_from is not None
            ), 
            "callback_patience": callback_patience, 
            "callback_monitor": callback_monitor, 
            "callback_monitor_mode": callback_monitor_mode
        }, 
        "replay": {
            "baseline": baseline, 
            "use_buffer": bool(use_buffer), 
            "use_generative_replay": bool(use_generative_replay), 
            "buffer_kwargs": _recovery_descriptor(buffer_kwargs), 
            "generative_model_kwargs": _recovery_descriptor(generative_model_kwargs), 
            "budget_mode": replay_budget_mode, 
            "old_examples": replay_old_examples, 
            "current_examples": replay_current_examples, 
            "candidate_multiplier": replay_candidate_multiplier, 
            "selection": replay_selection, 
            "surprise_weight": replay_surprise_weight, 
            "cache_dir": replay_cache_dir, 
            "cache_mode": replay_cache_mode, 
            "use_generative_model_classifier": bool(use_generative_model_classifier), 
            "train_classifier_separately": bool(train_classifier_separately)
        }, 
        "distillation_and_metrics": {
            "use_distillation": bool(use_distillation), 
            "dual_teacher_distillation": dual_teacher_distillation, 
            "current_teacher_init": current_teacher_init, 
            "snapshot_network_name": snapshot_network_name, 
            "mechanistic_metrics": bool(mechanistic_metrics), 
            "mechanistic_max_samples": mechanistic_max_samples, 
            "experiment_phase": experiment_phase, 
            "use_ensemble_accuracy": bool(use_ensemble_accuracy), 
            "evaluate_ensemble_accuracy": bool(evaluate_ensemble_accuracy), 
            "ensemble_accuracy_kwargs": _recovery_descriptor(ensemble_accuracy_kwargs), 
            "experiment_manifest_hash": authenticated_manifest_hash, 
            "experiment_run_id": experiment_run_id
        }, 
        "models": {
            # Attached heads use the live model descriptors below, never the standalone template.
            "template_artifact": None if use_diffusion_classifier else _artifact_recovery_descriptor(tuned_model_path), 
            "classifier": _model_topology_descriptor(prev_model), 
            "classifier_initial_weights": _model_weight_descriptor(prev_model), 
            "replay": generator_topology_descriptor, 
            "replay_initial_weights": initial_generator_weight_descriptor, 
            "initial_classifier": _model_topology_descriptor(initial_classifier), 
            "initial_classifier_weights": _model_weight_descriptor(initial_classifier), 
            "initial_teacher": _model_topology_descriptor(initial_teacher), 
            "initial_teacher_weights": _model_weight_descriptor(initial_teacher), 
            "initial_teacher_runtime": initial_teacher_runtime
        }
    }
    if explicit_readouts:  # Preserve older checkpoint identities for an unchanged evaluation policy.
        run_descriptor["distillation_and_metrics"]["task_accuracy_modes"] = task_modes
    # Nondefault reporting choices determine which stage records a resumed run can publish.
    if not all(stage_evaluation_enabled.values()):
        run_descriptor["distillation_and_metrics"]["evaluate_after_stage"] = dict(stage_evaluation_enabled)
    # Per-chunk seeds make a separate diffusion generation batch size part of recovery.
    if (use_generative_replay and isinstance(generative_model, DiffusionModel)
            and generation_batch_size != batch_size):
        run_descriptor["replay"]["generation_batch_size"] = generation_batch_size

    # Extra runtime identities enter only new-mode fingerprints, preserving legacy runs.
    if evaluation_names or replay_mean_image_std is not None or replay_mean_pixel_std or replay_within_class_pixel_std:
        metric_descriptor = {"variation": variation_flags, "metrics": evaluation_names}
        # Record only settings that influence the requested measurements.
        if evaluation_names:
            metric_descriptor["max_samples"] = replay_metric_max_samples
        # A custom feature model's contents determine the comparison space.
        if feature_metrics_requested:
            metric_descriptor["extractor"] = _artifact_recovery_descriptor(replay_metric_feature_extractor_path)
        # Classifier weights are part of conditional-label agreement's identity.
        if replay_conditional_label_consistency:
            metric_descriptor["classifier"] = _artifact_recovery_descriptor(replay_metric_classifier_path)
        # TSTR refits its probe for each measured pool.
        if replay_tstr:
            # Retain legacy checkpoint fingerprints when the original probe is used.
            if replay_tstr_model_kwargs is not None:
                metric_descriptor["tstr_model_kwargs"] = _recovery_descriptor(replay_tstr_model_kwargs)
            # Only the fallback epoch budget can influence probes with no explicit epoch setting.
            if replay_tstr_model_kwargs is None or "epochs" not in replay_tstr_model_kwargs.get("training", {}):
                metric_descriptor["tstr_epochs"] = replay_metric_tstr_epochs
        run_descriptor["replay"]["candidate_metrics"] = metric_descriptor
    # A separate dataset seed changes the real examples in the experiment.
    if dataset_seed is not None:
        run_descriptor["data"]["dataset_seed"] = dataset_seed
    # Task-local optimizer resets are opt-in; legacy recovery fingerprints stay unchanged.
    if reinstantiate_optimizer:
        run_descriptor["training"]["reinstantiate_optimizer"] = True
    # Recovery must retain the policy that admitted each previous task boundary.
    if min_task_average_accuracy is not None:
        run_descriptor["training"]["min_task_average_accuracy"] = min_task_average_accuracy
    # Record constructor identity only for the opt-in fresh-specialist lifecycle.
    if current_teacher_factories:
        run_descriptor["training"]["current_teacher_factories"] = {
            role: _qualified_name(factory) for role, factory in current_teacher_factories.items()
        }
    # Preserve the distinct specialist stopping and learning-rate callback recipes.
    if current_teacher_callbacks:
        run_descriptor["training"]["current_teacher_callbacks"] = {
            role: callback_recovery_descriptor(list(callbacks), strict=False)
            for role, callbacks in current_teacher_callbacks.items()
        }
    # Specialist topology and weights are independent of the student's snapshot.
    if specialist_mode:
        run_descriptor["models"]["specialist_teachers"] = specialist_descriptors
    model_task_config = None
    # Bind inferred counts along with the existing source arrays for recovery and caches.
    if matched_current_counts is not None:
        run_descriptor["replay"]["matched_current_examples_per_class"] = matched_current_counts
    model_task_hooks = ()
    # Ordinary training does not inspect or snapshot optional Python recovery state.
    if save_task_checkpoints or resume_from is not None:
        model_task_hooks = tuple(getattr(generative_model, name, None) for name in (
            "get_task_checkpoint_config", "get_task_checkpoint_state", "restore_task_checkpoint_state"
        ))
        # A partially implemented protocol must not silently lose model-specific state.
        if any(hook is not None for hook in model_task_hooks):
            # All three hooks are required to authenticate, save, and restore one owner.
            if not all(callable(hook) for hook in model_task_hooks):
                raise TypeError("Model task recovery requires all three callable checkpoint hooks.")
            config = model_task_hooks[0]()
            # Configuration is a concrete behavior mapping, separate from evolving state.
            if not isinstance(config, dict):
                raise TypeError("get_task_checkpoint_config must return a dict.")
            model_task_config = _recovery_descriptor(config)
            run_descriptor["model_task_config"] = model_task_config
        # Models without the optional protocol retain their existing checkpoint identity.
        else:
            model_task_hooks = ()
    # Semantic phase settings are part of the ordinary run's recovery identity.
    if semantic_trainer is not None:
        run_descriptor["semantic_consolidation"] = deepcopy(dict(semantic_consolidation))
    run_fingerprint = fingerprint_state(run_descriptor)
    # Progress and its base boundary must authenticate the same complete treatment.
    if fit_progress_checkpoint is not None and fit_progress_checkpoint.fingerprint != run_fingerprint:
        raise ValueError("Run fingerprint differs from the fit-progress checkpoint.")

    def _validate_recovery_identity() -> None:
        """Reject changed callback or model task policy before fitting or checkpointing.

        Returns:
            result (None): Current callback and optional model behavior match the frozen run
                descriptor, or checkpointing and recovery are both disabled.
                Persistent runtime state is allowed to evolve independently.

        Raises:
            ValueError: If a callback or model changed its behavior declaration
                or no longer exposes a supported recovery contract.
            TypeError: If a model configuration hook no longer returns a dict.
        """

        # Ordinary runs do not promise authenticated callback recovery.
        if not (save_task_checkpoints or resume_from is not None):
            return
        for key, selected in (("callbacks", callbacks_list), ("generative_callbacks", generative_callbacks_list)):
            # Persistent runtime state is separate from this frozen behavior snapshot.
            if callback_recovery_descriptor(list(selected or []), strict=True) != run_descriptor["training"][key]:
                raise ValueError("Callback behavior changed after the recovery identity was frozen.")
        # Additional Python state may evolve, but its defining configuration remains fixed.
        if model_task_hooks:
            config = model_task_hooks[0]()
            # Retain the declared mapping contract on subsequent hook invocations.
            if not isinstance(config, dict):
                raise TypeError("get_task_checkpoint_config must return a dict.")
            # Compare canonical fingerprints so concrete array-valued configuration is safe.
            if fingerprint_state(_recovery_descriptor(config)) != fingerprint_state(model_task_config):
                raise ValueError("Model task behavior changed after the recovery identity was frozen.")

    task_state = {
        "accuracies": [], 
        "ensemble_accuracies": [], 
        "histories": [], 
        "generative_histories": [], 
        "teacher_histories": [], 
        "classifier_evaluations": [], 
        "generative_evaluations": [], 
        "ordinary_accuracy_matrix": [], 
        "validation_accuracy_matrix": [], 
        "ensemble_accuracy_matrix": [], 
        "validation_ensemble_accuracy_matrix": [], 
        "task_seeds": [], 
        "task_resource_metrics": [], 
        "task_mechanistic_metrics": []
    }
    # Semantic histories remain absent for unchanged ordinary continual experiments.
    if semantic_trainer is not None:
        task_state["semantic_histories"] = []
    acc_list = task_state["accuracies"]
    ensemble_acc_list = task_state["ensemble_accuracies"]
    histories = task_state["histories"]
    generative_histories = task_state["generative_histories"]
    teacher_histories = task_state["teacher_histories"]
    classifier_evaluations_list = task_state["classifier_evaluations"]
    generative_evaluations_list = task_state["generative_evaluations"]
    ordinary_accuracy_matrix = task_state["ordinary_accuracy_matrix"]
    validation_accuracy_matrix = task_state["validation_accuracy_matrix"]
    ensemble_accuracy_matrix = task_state["ensemble_accuracy_matrix"]
    validation_ensemble_accuracy_matrix = task_state[
        "validation_ensemble_accuracy_matrix"
    ]
    task_seeds = task_state["task_seeds"]
    task_resource_metrics = task_state["task_resource_metrics"]
    task_mechanistic_metrics = task_state["task_mechanistic_metrics"]
    previous_replay_samples = None
    previous_replay_labels = None
    checkpoint_paths = []
    start_task_index = 0
    generative_callback_base_seeds = [
        getattr(callback, "base_seed", getattr(callback, "seed", None))
        for callback in generative_callbacks_list or ()
    ]

    # Resume only from an immutable completed-task boundary. The saved
    # canonical schedule is compared before any weights are accepted.
    if resume_from is not None:
        recovered = load_task_checkpoint(
            resume_from, 
            expected_class_order=class_order, 
            expected_task_groups=original_task_groups, 
            expected_fingerprint=run_fingerprint
        )
        saved = recovered.experiment_state
        # Validate ownership before restoring any TensorFlow variables into the caller's model.
        if bool(model_task_hooks) != ("model_task_state" in saved):
            raise ValueError("Checkpoint model task state does not match the configured recovery hooks.")
        # Owner state must remain a concrete mapping accepted by the recovery serializer.
        if model_task_hooks and not isinstance(saved["model_task_state"], dict):
            raise TypeError("Checkpoint model_task_state must be a dict.")
        saved_run_descriptor = saved.get("run_descriptor")
        # Reject missing or changed run descriptors before restoring checkpoint state.
        if saved_run_descriptor is None or fingerprint_state(
            saved_run_descriptor
        ) != run_fingerprint:
            raise ValueError(
                "Checkpoint is incompatible: its complete experiment "
                "descriptor is missing or differs from the run fingerprint."
            )
        start_task_index = saved.get("restart_task_index", recovered.next_task_index)
        # Keep a recovery cursor within the authoritative saved schedule.
        if start_task_index > task_limit:
            raise ValueError("Checkpoint task cursor exceeds the requested task budget.")

        completed_groups = internal_task_groups[:start_task_index]
        validator = getattr(generative_model, "validate_task_checkpoint_state", None)
        # Model-owned payload errors must precede live class growth or variable restoration.
        if model_task_hooks and callable(validator):
            validator(saved["model_task_state"], completed_tasks=start_task_index, 
                      class_count=sum(map(len, completed_groups)))
        # Recreate the exact dynamic topology before object restoration. Class
        # and persistent depth growth are replayed task by task so optimizer
        # slot dependencies follow the uninterrupted structural sequence.
        if isinstance(generative_model, DiffusionModel):
            # Restore stage depth specifications only for progressive training.
            depth_specs = _progressive_depth_specs(fit_kwargs) \
                if fit_method == "fit_progressively" else []
            for completed_group in completed_groups:
                generative_model._check_new_labels(
                    y=np.asarray(completed_group), 
                    verbose=verbose if semantic_trainer is not None else False
                )
                for depth_spec in depth_specs:
                    try:
                        generative_model._add_depths(deepcopy(depth_spec))
                    except Exception as error:
                        raise ValueError(
                            "Checkpoint topology is incompatible: persistent "
                            "progressive depth growth could not be reconstructed "
                            f"after {start_task_index} completed task(s)."
                        ) from error
            # After diffusion topology recovery, reconnect the attached classifier head.
            if use_diffusion_classifier:
                prev_model = generative_model.network.classifier
        # Restore gates and semantic optimizer slots on the reconstructed native vocabulary.
        if semantic_trainer is not None:
            semantic_state = saved.get("semantic_consolidation_state")
            # A resume cursor and semantic history must refer to the same completed task.
            if not isinstance(semantic_state, dict) or len(semantic_state.get("records", [])) != start_task_index:
                raise ValueError("Checkpoint semantic session count does not match its completed tasks.")
            semantic_trainer.prepare_restore(semantic_state)
        # External classifiers need their own restored topology alongside any generator.
        if not use_diffusion_classifier:
            completed_width = 0
            for completed_index, completed_group in enumerate(completed_groups):
                completed_width += len(completed_group)
                prev_model = get_model(
                    completed_width, 
                    model_type="hp-tuned", 
                    model_path=tuned_model_path, 
                    compile_args=compile_args, 
                    use_loaded_opt=use_loaded_opt, 
                    show_network_summary=show_network_summary, 
                    verbose=0, 
                    seed=derive_seed(seed, "task", completed_index)
                )
                # Carry the reconstructed optimizer forward for the shared-instance mode.
                if not use_loaded_opt and isinstance(compile_args.get("optimizer"), tf.keras.optimizers.Optimizer):
                    compile_args["optimizer"] = prev_model.optimizer
                # Match task-local random-layer config before topology validation;
                # checkpoint restoration then reinstates the consumed RNG counters.
                _reset_task_random_streams(
                    prev_model, derive_seed(seed, "task", completed_index)
                )
                # A caller-supplied optimizer instance is intentionally shared
                # across task heads within one run. Recreate each historical
                # slot group so its saved object graph can be consumed exactly.
                _prepare_optimizer_slots()

        teacher_state = saved.get("teacher_training_state")
        # A student snapshot cannot substitute for missing persistent teacher state.
        if persistent_teacher and not isinstance(teacher_state, dict):
            raise ValueError("Checkpoint is missing persistent teacher training state.")
        # Independently trained teachers retain their own topology and class vocabulary.
        if trainable_teacher and teacher_state is not None:
            _restore_teacher_training_state(teacher_state)
        # Frozen snapshot teachers share the completed student's reconstructed topology.
        elif use_distillation and start_task_index > 0:
            restored_teacher = generative_model.snapshot_teacher_network(
                network_name=snapshot_network_name
            )
            annotate_teacher_task_classes(
                restored_teacher, generative_model, 
                [label for group in completed_groups for label in group]
            )
            generative_model.set_teacher_network(restored_teacher)

        # Every supplied specialist is a separate checkpoint dependency, including frozen experts.
        if specialist_mode:
            states = saved.get("specialist_teacher_training_states")
            # Missing or extra roles would silently change the restored distillation objectives.
            if not isinstance(states, dict) or set(states) != set(specialist_names):
                raise ValueError("Checkpoint specialist teacher roles do not match this run.")
            for name in specialist_names:
                _restore_teacher_training_state(states[name], name)

        # Restore authenticated VAE task-local metadata before its config enters topology checks.
        if isinstance(generative_model, VariationalAutoencoder):
            metadata = saved.get("vae_task_state")
            expected_seed = derive_seed(seed, "task", start_task_index - 1)
            expected_sampling_seed = derive_seed(expected_seed, "vae", "reparameterization")
            # The master initialization seed remains independently sealed in run_descriptor.
            if not isinstance(metadata, dict) or metadata.get("seed") != expected_seed or (
                metadata.get("reparameterization_seed") != expected_sampling_seed
            ):
                raise ValueError("Checkpoint VAE task seed metadata is incompatible with its authenticated schedule.")
            observed = metadata.get("seen_classes")
            permitted = {label for group in completed_groups for label in group}
            # Sampling may omit a scheduled class, but cannot observe future or malformed IDs.
            if not isinstance(observed, list) or any(
                isinstance(label, bool) or not isinstance(label, int) or label not in permitted
                for label in observed
            ) or observed != sorted(set(observed)):
                raise ValueError("Checkpoint VAE observed classes are incompatible with the completed tasks.")
            generative_model.seed = metadata["seed"]
            generative_model.reparameterization_seed = metadata["reparameterization_seed"]
            generative_model.seen_classes = list(observed)

        _prepare_optimizer_slots()
        reconstructed_trackables = _recovery_trackables()
        restore_optimizer_learning_rate_state(reconstructed_trackables, saved.get("optimizer_learning_rates"))
        reconstructed_topology = _trackable_topology_descriptor(
            reconstructed_trackables
        )
        expected_topology_fingerprint = saved.get("trackable_topology_fingerprint")
        # Reject any missing model, EMA, teacher, or optimizer dependency.
        if expected_topology_fingerprint is None or fingerprint_state(
            reconstructed_topology
        ) != expected_topology_fingerprint:
            raise ValueError(
                "Checkpoint topology is incompatible with the reconstructed "
                "models, EMA branch, teacher, or optimizer slots."
            )

        recovered = load_task_checkpoint(
            resume_from, 
            trackables=reconstructed_trackables, 
            expected_class_order=class_order, 
            expected_task_groups=original_task_groups, 
            expected_fingerprint=run_fingerprint, 
            assert_consumed=True
        )
        # Python semantic history is restored only after all model/optimizer tensors were consumed.
        if semantic_trainer is not None:
            semantic_trainer.finish_restore(saved["semantic_consolidation_state"])
            # Report a restored boundary after its model and semantic state are ready.
            if verbose:
                print(f"Restored semantic consolidation through task {start_task_index}\n  Checkpoint  {resume_from}", flush=True)
        # Recreate model-owned Python state before reinstating the saved random streams.
        if model_task_hooks:
            model_task_hooks[2](saved["model_task_state"], completed_tasks=start_task_index)
        restore_rng_state(recovered.rng_state, numpy_generator=rng)
        restore_callback_recovery_state(list(callbacks_list or []), saved.get("callback_states", []))
        restore_callback_recovery_state(list(generative_callbacks_list or []), saved.get("generative_callback_states", []))
        # Restore saved buffer contents and RNG state only for buffered replay.
        if use_buffer and recovered.replay_state is not None:
            restore_replay_buffer(buffer, recovered.replay_state)

        for name, values in task_state.items():
            values.extend(saved.get(name, []))

        # Older checkpoints can predate the per-task resource ledger.
        if "task_resource_metrics" not in saved:
            task_resource_metrics.extend({} for _ in range(start_task_index))
        previous_replay_samples = saved.get("previous_replay_samples")
        previous_replay_labels = saved.get("previous_replay_labels")
        checkpoint_paths.append(str(recovered.task_dir))

    # Resumed runs without a new checkpoint root continue beside the recovered task.
    if checkpoint_dir is None and resume_from is not None:
        checkpoint_dir = str(fit_progress_root or recovered.task_dir.parent)

    # Discovery can skip an invalid future slot; reject that occupied root before retraining.
    if save_task_checkpoints and checkpoint_dir is not None:
        validate_checkpoint_destination(checkpoint_dir, start_task_index, len(internal_task_groups))

    # A promoted trial starts at its task boundary with the explicitly fresh optimizer.
    if accuracy_stage is not None:
        start_task_index = accuracy_stage.restore(
            generative_model, internal_task_groups, original_task_groups, rng, use_distillation, snapshot_network_name
        )
        # Each staged job must still have a task to train inside its execution budget.
        if max_tasks is not None and start_task_index >= task_limit:
            raise ValueError("The staged task is outside the requested task budget.")

    phase_accuracy_observer = getattr(on_task_accuracy, "checkpoint", None) if min_task_average_accuracy is not None else None
    phase_event_observer = getattr(on_task_accuracy, "semantic_event", None)

    def evaluate_completed_stage(phase: str) -> None:
        """Record the selected task-end readouts before any later stage changes the model."""

        _completed_stage_scores.clear()
        # A later disabled stage still invalidates scores from earlier weights.
        if not stage_evaluation_enabled[phase]:
            return
        split = "validation" if experiment_phase == "development" else "test"
        inputs, labels, classifier_inputs = (
            (x_val, y_val, classifier_x_val) if split == "validation" else (x_test, y_test, classifier_x_test)
        )
        scores = score_task_readouts(split, inputs, labels, classifier_inputs)
        task_resource["stage_evaluations"][phase] = {"split": split, "num_examples": len(inputs), "readouts": scores}
        _completed_stage_scores[split] = scores
        # Detailed results remain available to quiet runs.
        if verbose:
            values = ", ".join(
                f"{mode}={score['accuracy']:.2%}" for mode, score in scores.items()
                if score["accuracy"] is not None and np.isfinite(score["accuracy"])
            )
            print(f"Task {task_index + 1} after {phase}, {split} ({len(inputs)} seen-class examples): "
                  f"{values or 'accuracy unavailable'}", flush=True)

    def score_task_readouts(
        split: str, inputs: np.ndarray, labels: np.ndarray, classifier_inputs: np.ndarray, isolate_draws: bool = True
    ) -> dict[str, dict[str, object]]:
        """Score each enabled view once and aggregate the same predictions by example and learned group."""

        scores = {}
        learned = internal_task_groups[:task_index + 1]
        if not task_modes:  # No inference, dataset construction or metrics when all readouts are disabled.
            return scores
        ids = _label_ids(labels)
        counts = np.asarray([np.count_nonzero(np.isin(ids, group)) for group in learned])
        report_seed = seed
        if isolate_draws and report_seed is None:  # Unseeded training still needs paired, independent report streams.
            report_seed = int(run_fingerprint[:8], 16) & 0x7fffffff
        for mode in task_modes:
            branch, kind = mode.split("_", 1)
            row = [np.nan] * len(learned)
            pooled = float("nan")
            if classification_objective_defined and len(inputs):  # Singleton heads and missing splits have unavailable accuracy.
                attached = use_diffusion_classifier or kind == "ensemble"
                owner = generative_model if attached else new_model
                network = owner.get_network(branch) if attached else owner
                if kind == "ensemble":  # The ensemble owns its timestep subset and internal corruption policy.
                    draw_seed = ensemble_accuracy_kwargs.get("seed")
                    if draw_seed is None:  # Identical batches and seeds pair raw/EMA evaluation.
                        draw_seed = derive_seed(report_seed, "ensemble", task_index, split)
                    with _task_readout_random_streams(owner, network, draw_seed) if isolate_draws else nullcontext():
                        row = _ensemble_accuracy_row(
                            owner, inputs, labels, learned, len(learned), batch_size, 
                            {**ensemble_accuracy_kwargs, "network_name": branch}, verbose=verbose, seed=draw_seed
                        )
                    present = counts > 0
                    pooled = float(np.average(np.asarray(row)[present], weights=counts[present]))
                else:  # Single-pass views retain the configured wrapper classifier corruption.
                    draw_seed = derive_seed(report_seed, "task_end", task_index, split, "single_pass")
                    with _task_readout_random_streams(owner, network, draw_seed) if isolate_draws else nullcontext():
                        pooled, row = _ordinary_accuracy_row(
                            owner, inputs if attached else classifier_inputs, labels, learned, len(learned), batch_size, attached, 
                            network_name=branch if isolate_draws and attached and branch != owner.test_network_name else None, 
                            verbose=semantic_batch_progress if attached else verbose
                        )
            scores[mode] = {"accuracy": pooled, "task_accuracies": row}
        return scores

    def collect_task_readouts() -> dict[str, dict]:
        """Publish the completed task's selected views on permitted splits before returning to any owner."""

        cohorts = {}
        if experiment_phase != "development":  # Locked test examples become available only in test-enabled modes.
            cohorts["test"] = (x_test, y_test, classifier_x_test)
        if x_val is not None:  # Every available validation split receives the same requested views.
            cohorts["validation"] = (x_val, y_val, classifier_x_val)
        readouts = {}
        for split, (inputs, labels, classifier_inputs) in cohorts.items():
            scores = _completed_stage_scores.get(split) if explicit_readouts else None
            if scores is None:  # A completed final stage can already have scored this exact state and split.
                scores = score_task_readouts(split, inputs, labels, classifier_inputs, isolate_draws=explicit_readouts)
            readouts[split] = scores
        task_resource["accuracy_evaluations"] = readouts
        if explicit_readouts and verbose:  # Staged and ordinary callers see the same pooled-example measurements.
            print(f"\nTask {task_index + 1} complete  |  {selected_split.capitalize()} results")
            for mode, values in readouts[selected_split].items():
                score = values["accuracy"]
                value = f"{score:.2%}" if np.isfinite(score) else "unavailable"
                print(f"  {mode.replace('_', ' ')} accuracy (over seen examples)  {value}", flush=True)
        return readouts

    def report_phase_accuracy(phase: str, epoch: int) -> None:
        """Report single-pass validation accuracy for the named phase and one-based epoch.

        For cached hybrid_v2 acquisition after task one, restrict the validation
        rows and prediction columns to previously learned classes. Other phase
        checks cover all learned groups. The observer receives the measurement.
        """

        from common.trainer import _report_evaluation_random_streams


        learned_groups = internal_task_groups[:task_index + 1]
        # Cached hybrid_v2 has had no supervised fit on the new task at its acquisition endpoint.
        if phase == "acquisition" and hybrid_v2 and task_index > 0 and joint_prefix is not None:
            from semantic_consolidation.validation import make_phase_validation


            old_readout = make_phase_validation(
                generative_model, x_val, y_val, learned_groups[:-1], batch_size, training_data=(all_x_train, all_y_train), 
                class_order=class_order, network_name=semantic_settings.network_name, seed=derive_seed(seed, "phase_validation", task_index)
            )
            metrics = old_readout(restrict_to_group_classes=True)
            # The journal labels the restricted readout separately from full-head consolidation accuracy.
            if phase_event_observer is not None:
                phase_event_observer(task_index + 1, "acquisition_old_only", {"event": "endpoint", "epoch": epoch, **metrics})
            else:  # Ordinary phase observers consume only the previous-task accuracy row.
                phase_accuracy_observer(task_index + 1, "acquisition_old_only", epoch, metrics["task_accuracies"], min_task_average_accuracy)
            return
        # A guarded run can log the frozen acquisition endpoint with one validation pass.
        if phase == "acquisition" and phase_event_observer is not None and semantic_trainer.trainer.phase_validation is not None:
            metrics = semantic_trainer.trainer.phase_validation()
            phase_event_observer(task_index + 1, phase, {"event": "endpoint", "epoch": epoch, **metrics})
            return
        # A missing classification objective or validation split has no measurable row.
        if not classification_objective_defined or x_val is None or not len(x_val):
            row = [np.nan] * len(learned_groups)
        # Reuse the same held-out noise draws across epochs without advancing the training RNG.
        else:
            with _report_evaluation_random_streams(generative_model, seed=derive_seed(seed, "phase_validation", task_index)):
                # Semantic checkpoints follow the weights selected for the representation objective.
                if phase != "joint" and semantic_settings.network_name != generative_model.test_network_name:
                    ids = _label_ids(y_val)
                    scores = _predict_diffusion_classes_on_network(generative_model, x_val, ids, batch_size, semantic_settings.network_name)
                    target = np.asarray(generative_model._map_classes(tf.convert_to_tensor(ids))).reshape(-1)
                    _, row = _accuracy_by_task(np.argmax(scores, axis=-1) == target, ids, learned_groups, len(learned_groups))
                # Joint and matching-branch measurements use the standard classifier accuracy path.
                else:
                    _, row = _ordinary_accuracy_row(
                        generative_model, x_val, y_val, learned_groups, len(learned_groups), batch_size, True, verbose=False
                    )
        phase_accuracy_observer(task_index + 1, phase, epoch, row, min_task_average_accuracy)

    for task_index in range(start_task_index, task_limit):
        _validate_recovery_identity()
        _completed_stage_scores = {}
        fit_student_this_task = not hybrid_v2 or task_index == 0
        # Later v2 tasks consume ordinary replay only for labelled consolidation or requested diagnostics.
        use_replay_pool = (fit_student_this_task or mechanistic_metrics or measure_candidates or
                           (semantic_trainer.trainer.settings.consolidation_epochs > 0 and
                            semantic_trainer.trainer.settings.consolidation_joint_loss_weight > 0))
        # Optional fit checkpoints use the same task serializer and leave ordinary fits unchanged.
        if save_task_checkpoints and checkpoint_dir is not None and getattr(generative_model, "checkpoint_interval", 0) > 0:
            # Task zero needs a durable initial boundary before any training or replay sampling.
            if not checkpoint_paths:
                _prepare_optimizer_slots()
                initial_trackables = _recovery_trackables()
                initial_topology = _trackable_topology_descriptor(initial_trackables)
                initial_state = {
                    "class_order": class_order, "task_groups": original_task_groups, 
                    **task_state, "fingerprint": run_fingerprint, "run_descriptor": run_descriptor, 
                    "trackable_topology": initial_topology, 
                    "trackable_topology_fingerprint": fingerprint_state(initial_topology), 
                    "callback_states": callback_recovery_state(list(callbacks_list or [])), 
                    "generative_callback_states": callback_recovery_state(list(generative_callbacks_list or [])), 
                    "optimizer_learning_rates": optimizer_learning_rate_state(initial_trackables), 
                    "model_task_state": model_task_hooks[1](), "restart_task_index": 0
                }
                # Initial fit recovery also needs the independent teacher's constructor state.
                if trainable_teacher and getattr(generative_model, "_teacher_model", None) is not None:
                    initial_state["teacher_training_state"] = _teacher_training_state()
                initial_root = Path(checkpoint_dir) / ".initial"
                # An interrupted initial commit is never silently replaced.
                if initial_root.exists():
                    try:
                        initial = load_task_checkpoint(initial_root, expected_fingerprint=run_fingerprint).task_dir
                    except FileNotFoundError:
                        # A failed first publication may leave only private, uncommitted staging data.
                        initial = save_task_checkpoint(initial_root, 0, initial_state, initial_trackables, 
                                                       rng_state=capture_rng_state(numpy_generator=rng))
                # A new root publishes the same immutable initial task boundary.
                else:
                    initial = save_task_checkpoint(initial_root, 0, initial_state, initial_trackables, 
                                                   rng_state=capture_rng_state(numpy_generator=rng))
                checkpoint_paths.append(str(initial))
            base_checkpoint = Path(checkpoint_paths[-1])
            # Relocated output roots retain the exact base boundary needed by their progress snapshots.
            if not base_checkpoint.is_relative_to(Path(checkpoint_dir)):
                import shutil


                destination = Path(checkpoint_dir) / ".initial" if task_index == 0 else Path(checkpoint_dir)
                destination.mkdir(parents=True, exist_ok=True)
                copied = destination / base_checkpoint.name
                # Existing destinations must remain immutable and authenticate the same run.
                if copied.exists():
                    load_task_checkpoint(copied, expected_fingerprint=run_fingerprint)
                # Copy only an absent destination; existing committed evidence is immutable.
                else:
                    shutil.copytree(base_checkpoint, copied)
                base_checkpoint = copied

            def commit_fit_progress(state: dict[str, object], iterator: object) -> Path:
                """Commit model-owned fit progress with its exact dataset cursor.

                Args:
                    state (dict[str, object]): Typed model-owned fit/sampler/optimizer
                        state, encoded without pickle by the common serializer.
                    iterator (object): Current checkpointable tf.data iterator.

                Returns:
                    path (Path): Atomic progress checkpoint, retaining one predecessor.

                Raises:
                    ValueError: If configuration changed or checkpoint state is invalid.
                    OSError: If the progress checkpoint cannot be committed.
                """

                _validate_recovery_identity()
                io_seconds = state["checkpoint_seconds"] - checkpoint_io_start
                payload = {"class_order": class_order, "task_groups": original_task_groups, 
                           "fingerprint": run_fingerprint, "run_descriptor": run_descriptor, 
                           "active_task_index": task_index, "fit_progress": state, 
                           "active_seconds": {"task": prior_task_seconds + time.perf_counter() - task_wall_start - io_seconds, 
                               "generator_fit": prior_fit_seconds + task_resource["seconds"]["generator_fit"]
                               + time.perf_counter() - active_model_fit_started - io_seconds}, 
                           "base_checkpoint": base_checkpoint.relative_to(Path(checkpoint_dir)).as_posix()}
                return save_task_progress(checkpoint_dir, task_index, payload, {"iterator": iterator})

            generative_model.configure_fit_checkpoint(
                commit_fit_progress, 
                fit_progress_checkpoint if task_index == start_task_index else None
            )
        task_wall_start = time.perf_counter()
        resumed_timing = fit_progress_checkpoint.experiment_state["active_seconds"] if (
            fit_progress_checkpoint is not None and task_index == start_task_index) else {"task": 0., "generator_fit": 0.}
        prior_task_seconds, prior_fit_seconds = resumed_timing["task"], resumed_timing["generator_fit"]
        fit_checkpoint = getattr(generative_model, "fit_checkpoint", None)
        checkpoint_io_start = fit_checkpoint.state["checkpoint_seconds"] if fit_checkpoint is not None else 0.
        active_model_fit_started = None
        # Record buffered, generated, or absent replay according to the active source.
        task_resource = {
            "task_index": task_index, 
            "stage_evaluations": {}, 
            "task_classes": list(original_task_groups[task_index]), 
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch, 
            "replay": {
                "source": "buffer" if use_buffer else (
                    "generated" if generative_model is not None \
                    and use_generative_replay and use_replay_pool else "none"
                ), 
                "selection": replay_selection, 
                "candidate_count": 0, 
                "selected_count": 0, 
                "storage_offered_count": 0, 
                "cache_path": None
            }, 
            "seconds": {
                "generator_sampling": 0., 
                "replay_diagnostics": 0., 
                "replay_preview": 0., 
                "teacher_scoring": 0., 
                "classifier_fit": 0., 
                "generator_fit": 0., 
                "teacher_fit": 0.
            }
        }
        task_mechanistic = {}
        teacher_history = None
        new_classes = internal_task_groups[task_index]
        task_seed = derive_seed(seed, "task", task_index)
        task_seeds.append(task_seed)


        def _task_dataset(
            x: np.ndarray | None, 
            y: np.ndarray | None, 
            metadata: np.ndarray | None = None, 
            training: bool = False
        ) -> tf.data.Dataset | None:
            """Create a phase dataset using the current task seed and batching settings.

            The closure captures batch_size, shuffle_buffer, and task_seed. A missing
            shuffle_buffer uses the training pool length. Metadata travels with its
            corresponding examples through shuffling and batching.

            Args:
                x (np.ndarray | None): Example array; None returns no dataset for an absent
                    split.
                y (np.ndarray | None): Aligned labels accepted by get_dataset, or None for
                    an unlabeled input.
                metadata (np.ndarray | None): Aligned per-row metadata such as the replay
                    provenance mask; None creates ordinary dataset elements. Defaults to
                    ``None``.
                training (bool): True enables the configured shuffle buffer and task seed;
                    False uses an unshuffled evaluation stream. Defaults to ``False``.

            Returns:
                tf.data.Dataset | None: Batched inputs, (inputs, labels), or (inputs,
                labels, metadata), with partial batches retained. NHW inputs gain a
                singleton channel axis. Returns None when x is absent.

            Raises:
                ValueError: Metadata is provided without labels for a present input array.
            """

            # An absent optional split produces no task dataset.
            if x is None:
                return None
            # Training shuffles with the explicit buffer or full row count and task seed;
            # evaluation stays ordered.
            return get_dataset(
                x, y, 
                shuffle_buffer=(
                    len(x) if shuffle_buffer is None else shuffle_buffer
                ) if training else 0, 
                batch_size=batch_size, 
                drop_remainder=False, 
                metadata=metadata, 
                seed=task_seed if training else None
            )


        for callback_index, callback in enumerate(generative_callbacks_list or ()):
            prefix_setter = getattr(callback, "set_artifact_prefix", None)
            # Callbacks exposing artifact prefixes receive a task-and-class-specific prefix.
            if callable(prefix_setter):
                class_text = "-".join(
                    str(label)
                    for label in original_task_groups[task_index]
                )
                prefix_setter(f"task-{task_index + 1}_classes-{class_text}")

            # Give sampling/report callbacks a task-isolated reproducible stream.
            if hasattr(callback, "seed"):
                callback.seed = _derive_generative_callback_seed(
                    task_seed, 
                    generative_callback_base_seeds[callback_index], 
                    task_index, 
                    callback_index, 
                    callback
                )

        # A restarted incomplete task receives the same process-wide streams,
        # independent of how much randomness the preceding process consumed.
        configure_runtime(dtype_policy=dtype_policy, deterministic_ops=False, seed=task_seed)
        seen_classes = [
            label
            for group in internal_task_groups[:task_index + 1]
            for label in group
        ]
        seen_class_num = len(seen_classes)
        classification_objective_defined = seen_class_num > 1
        task_resource["classification_objective_defined"] = classification_objective_defined

        # Report this task's position/count and all original labels introduced so far.
        if verbose:
            introduced_classes = [
                label
                for group in original_task_groups[:task_index + 1]
                for label in group
            ]
            print(
                f"\nTask {task_index + 1}/{len(original_task_groups)}\n"
                f"  New classes    {len(new_classes):>3}   {original_task_groups[task_index]}\n"
                f"  Classes so far {seen_class_num:>3}   {introduced_classes}", 
                flush=True
            )

        previous_teacher = None
        # Tasks after the first can use a snapshot of the previous completed student.
        if needs_snapshot_teacher and task_index > 0:
            # Distillation reuses its frozen teacher; other teacher-backed diagnostics take a
            # snapshot now.
            previous_teacher = generative_model.teacher_network if use_distillation else (
                generative_model.snapshot_teacher_network(
                    network_name=snapshot_network_name
                )
            )
            # Later hybrid_v2 tasks never refit the independent teacher. The completed
            # student still covers every previous class for replay scoring and diagnostics.
            if persistent_teacher and use_distillation:
                previous_teacher = generative_model.snapshot_teacher_network(
                    snapshot_network_name if hybrid_v2 else "teacher"
                )
            # Snapshot scope uses previously taught student columns, including fixed-width heads.
            if previous_teacher is not None:
                annotate_teacher_task_classes(
                    previous_teacher, generative_model, 
                    [label for group in internal_task_groups[:task_index] for label in group]
                )

        # Expand diffusion vocabularies from the task schedule before subsampling training
        # rows.
        if isinstance(generative_model, DiffusionModel):
            # The schedule owns vocabulary order. A sampled generator pool may
            # omit a new class; discovering it later would reorder class logits.
            previous_class_count = len(generative_model.seen_classes)
            generative_model._check_new_labels(
                y=np.asarray(new_classes), 
                original_labels=dict(zip(new_classes, original_task_groups[task_index])), 
                verbose=verbose
            )
            # Report actual task-boundary expansion after the model has finished it.
            if show_network_summary and len(generative_model.seen_classes) > previous_class_count:
                generative_model.network.summary()

        # Reset the final topology's streams after boundary reconstruction.
        _reset_task_random_streams(generative_model, task_seed)

        # Attached diffusion classifiers reuse the wrapper's newly expanded head.
        if use_diffusion_classifier:
            new_model = generative_model.network.classifier
        # Standalone classifiers rebuild a head sized for all classes seen so far.
        else:
            new_model = get_model(
                seen_class_num, model_type="hp-tuned", 
                model_path=tuned_model_path, 
                compile_args=compile_args, 
                use_loaded_opt=use_loaded_opt, 
                show_network_summary=show_network_summary, 
                verbose=0, 
                seed=task_seed
            )
            # Keep the caller's shared-optimizer semantics across rebuilt task heads.
            if not use_loaded_opt and isinstance(compile_args.get("optimizer"), tf.keras.optimizers.Optimizer):
                compile_args["optimizer"] = new_model.optimizer
            _reset_task_random_streams(new_model, task_seed)

            # Use the supplied initial classifier for the first task or independently
            # restarted heads.
            if initial_classifier is not None and (
                task_index == 0 or not keep_same_model
            ):
                copy_model(initial_classifier, new_model, allow_truncate=True)
            # Continuing heads inherit the preceding task's learned classifier weights.
            elif keep_same_model:
                copy_model(prev_model, new_model)

        optimizer_iterations_before = _optimizer_iteration_metrics(
            new_model, 
            generative_model
        )

        (all_x_train, all_y_train, all_x_val, 
        all_y_val, all_x_test, all_y_test) = dataset_arrays
        # New-only training after the first task excludes original rows from earlier classes.
        if remove_prev_classes and task_index > 0:
            train_classes = new_classes
        # The first task and cumulative training use all classes introduced so far.
        else:
            train_classes = seen_classes

        x_train, y_train = _select_classes(all_x_train, all_y_train, train_classes)
        task_resource["current_examples_available"] = int(len(x_train))

        # Fixed-total designs match current-data exposure across treatments.
        if replay_budget_mode == "fixed_total":
            x_train, y_train = _sample_exact_rows(
                x_train, 
                y_train, 
                replay_current_examples, 
                np.random.default_rng(derive_seed(task_seed, "current_exposure"))
            )

        task_resource["current_examples_exposed"] = int(len(x_train))
        # Keep the dynamically inferred class exposure visible in each task's saved ledger.
        if matched_current_counts is not None:
            task_resource["replay"]["budget_mode"] = replay_budget_mode
            task_resource["replay"]["target_examples_per_class"] = matched_current_counts[task_index]
        x_test, y_test = _select_classes(all_x_test, all_y_test, seen_classes)

        # Select seen-class validation rows when both validation arrays exist.
        if all_x_val is not None and all_y_val is not None:
            x_val, y_val = _select_classes(all_x_val, all_y_val, seen_classes)
        # Without a complete validation split, keep both validation arrays absent.
        else:
            x_val, y_val = None, None

        # An explicitly disabled validation set is not passed to training or evaluation.
        if not use_valset:
            x_val, y_val = None, None

        current_teacher = None
        current_teacher_class_ids = None
        current_teacher_task_class_ids = None
        current_teacher_trainset = None
        current_teacher_valset = None
        fit_specialists = trainable_specialists and (
            generative_model.teacher_training == "each_task" or task_index == 0
        )
        # Prepare current teachers from real new-class rows before any replay mixing.
        if fit_student_this_task and (dual_teacher_distillation or fit_specialists):
            # Select newly introduced real rows independently of cumulative training,
            # replay budgets, replay concatenation, and later generator resampling.
            current_teacher_x, current_teacher_y = _select_classes(
                all_x_train, all_y_train, new_classes
            )
            # An empty new-class pool cannot train a current-task teacher.
            if not len(current_teacher_x):
                raise ValueError("Current-task teacher training requires new-class real examples.")
            current_teacher_x_val, current_teacher_y_val = _select_classes(
                all_x_val, all_y_val, new_classes
            ) if use_valset and all_x_val is not None and all_y_val is not None else (None, None)
            # An absent current-class validation cohort disables validation for this teacher.
            if current_teacher_x_val is not None and not len(current_teacher_x_val):
                current_teacher_x_val, current_teacher_y_val = None, None
            current_teacher_task_class_ids = student_task_class_ids(generative_model, new_classes)
            current_teacher_seed = derive_seed(task_seed, "current_teacher")
            # Legacy shared-current teachers remain freshly constructed for each task.
            if dual_teacher_distillation:
                current_teacher, current_teacher_class_ids = make_current_task_teacher(
                    generative_model, new_classes, 
                    initialization=current_teacher_init, seed=current_teacher_seed
                )
                object.__setattr__(generative_model, "_current_teacher_model", current_teacher)
            current_teacher_trainset = _task_dataset(
                current_teacher_x, 
                _label_ids(current_teacher_y), training=True
            )
            current_teacher_valset = _task_dataset(
                current_teacher_x_val, 
                _label_ids(current_teacher_y_val)
            ) if current_teacher_x_val is not None else None
            task_resource["current_teacher"] = {
                "initialization": current_teacher_init, 
                "seed": current_teacher_seed, 
                "class_ids": None if current_teacher_class_ids is None else list(current_teacher_class_ids), 
                "task_class_ids": list(current_teacher_task_class_ids), 
                "dataset_class_ids": list(new_classes), 
                "training_examples": int(len(current_teacher_x)), 
                "validation_examples": 0 if current_teacher_x_val is None else int(len(current_teacher_x_val))
            }

        # Track the origin of each training row. Diffusion KD consumes this
        # metadata only for the optional replay-only scope.
        replay_mask = np.zeros(tuple([len(x_train)]), dtype=bool)

        old_classes = [
            label
            for group in internal_task_groups[:task_index]
            for label in group
        ]
        old_original_classes = [
            label
            for group in original_task_groups[:task_index]
            for label in group
        ]
        selected_replay_x = x_train[:0]
        selected_replay_y = y_train[:0]
        candidate_probabilities = None

        # Buffered replay samples stored examples from previously learned classes.
        if use_buffer:
            current_x_train, current_y_train = x_train, y_train
            # The first task has no replay; later tasks use the fixed-total or legacy buffer
            # count.
            target_replay_count = int(
                replay_old_examples
                if replay_budget_mode == "fixed_total"
                else buffer_kwargs["sample_num"]
            ) if task_index > 0 else 0
            candidate_count = target_replay_count * replay_candidate_multiplier
            x_buffer, y_buffer = buffer.sample_buffer_and_prepare_dataset(
                candidate_count
            )
            # Fixed-total exposure is exact even before a small reservoir fills;
            # repeated rows are explicit optimizer exposures, not new storage.
            if replay_budget_mode == "fixed_total" and candidate_count:
                x_buffer, y_buffer = _sample_exact_rows(
                    x_buffer, 
                    y_buffer, 
                    candidate_count, 
                    np.random.default_rng(derive_seed(task_seed, "buffer_candidates"))
                )
            candidate_ids = _label_ids(y_buffer)
            selected_replay_x, selected_ids, gate_diagnostics = (
                select_replay_candidates(
                    x_buffer, 
                    candidate_ids, 
                    target_replay_count, 
                    strategy=replay_selection, 
                    surprise_weight=replay_surprise_weight, 
                    seed=derive_seed(task_seed, "replay_selection")
                )
            )
            selected_replay_y = _restore_replay_label_shape(selected_ids, y_train)
            task_resource["replay"].update(gate_diagnostics)
        # Generated replay begins after the first task when a generator and replay are
        # enabled.
        elif use_generative_replay and use_replay_pool and \
        generative_model is not None \
        and task_index > 0:
            # Match every old class to current exposure, or retain fixed/legacy budgets.
            target_replay_count = int(
                matched_current_counts[task_index] * len(old_classes)
                if matched_current_counts is not None
                else replay_old_examples
                if replay_budget_mode == "fixed_total"
                else generative_model_kwargs["samples_per_class"]
                * len(old_classes)
            )
            candidate_count = target_replay_count * replay_candidate_multiplier
            legacy_candidate_path = (
                replay_budget_mode == "legacy"
                and replay_candidate_multiplier == 1
                and replay_selection == "all"
                and replay_cache_mode == "off"
            )
            # Preserve legacy candidate randomness; other candidate pools use a derived replay
            # seed.
            candidate_seed = task_seed if legacy_candidate_path else derive_seed(
                task_seed, "replay_candidates"
            )
            # Legacy unexpanded pools repeat each old label equally; other pools balance the
            # requested total.
            expected_candidate_ids = (
                np.repeat(old_classes, generative_model_kwargs["samples_per_class"])
                if replay_budget_mode == "legacy"
                and replay_candidate_multiplier == 1
                else _balanced_generation_labels(
                    old_classes, 
                    candidate_count, 
                    np.random.default_rng(candidate_seed)
                )
            )
            expected_candidate_y = _restore_replay_label_shape(
                expected_candidate_ids, y_train
            )
            task_replay_cache_context = replay_cache_context
            cache_file = None
            # Cache reuse requires the same learned generator, not only its initialization.
            if replay_cache_mode != "off":
                generator_context = fingerprint_state({
                    "initial_context": replay_cache_context, 
                    "generator_weights": _model_weight_descriptor(generative_model)
                })
                task_replay_cache_context = generator_context
                # Diffusion draws use one random stream per generation batch.
                if isinstance(generative_model, DiffusionModel):
                    task_replay_cache_context = fingerprint_state({
                        "generator_context": generator_context, 
                        "generation_batch_size": generation_batch_size
                    })
                cache_file = _replay_cache_path(
                    replay_cache_dir, task_index, old_original_classes, candidate_count, 
                    context_fingerprint=task_replay_cache_context
                )
                # Older diffusion caches used shared training batches and the generator-only key.
                if (replay_cache_mode in ("read", "read_write") and isinstance(generative_model, DiffusionModel)
                        and generation_batch_size == batch_size and not cache_file.exists()):
                    legacy_cache_file = _replay_cache_path(
                        replay_cache_dir, task_index, old_original_classes, candidate_count, 
                        context_fingerprint=generator_context
                    )
                    # Read an existing legacy archive under its original identity.
                    if legacy_cache_file.is_file():
                        cache_file = legacy_cache_file
                        task_replay_cache_context = generator_context
            read_cached_pool = replay_cache_mode == "read" or (
                replay_cache_mode == "read_write"
                and cache_file is not None and cache_file.is_file()
            )
            sample_started = time.perf_counter()

            # Read mode, or an existing automatic cache, supplies the candidate pool from
            # disk.
            if read_cached_pool:
                # An empty pool needs no cache-loading progress message.
                if verbose and candidate_count:
                    print(f"Loading {candidate_count:,} replay candidates from cache", flush=True)
                # The read branch ignores candidate x bytes; only exact count,
                # stream seed, class set, and archive checksums authenticate it.
                x_buffer, y_buffer, cache_path = _cached_replay_candidates(
                    np.empty((candidate_count, 0), dtype=x_train.dtype), 
                    expected_candidate_y, 
                    replay_cache_dir, 
                    replay_cache_mode, 
                    task_index, 
                    old_original_classes, 
                    candidate_seed, 
                    task_replay_cache_context
                )
            # Without a readable candidate cache, generate a fresh replay pool.
            else:
                # An empty pool needs no generation progress message.
                if verbose and candidate_count:
                    print(f"Generating {candidate_count:,} replay candidates from earlier tasks", flush=True)
                # VAE generation exposes a per-class API; reduce only the
                # opt-in non-divisible fixed-total case to an exact pool.
                # Preserve a correctly shaped pool for an explicit zero budget.
                if candidate_count == 0:
                    x_buffer = x_train[:0]
                    y_buffer = expected_candidate_y
                # VAE replay generates conditioned samples through the VAE API.
                elif isinstance(generative_model, VariationalAutoencoder):
                    per_class = int(np.ceil(candidate_count / len(old_classes)))
                    x_buffer, y_buffer = generative_model.sample(
                        labels=old_classes, 
                        samples_per_label=per_class, 
                        onehot_y_output=load_dataset_fn_kwargs["onehot_labels"], 
                        seed=candidate_seed
                    )

                    # Reduce a non-divisible per-class draw to the exact pool size.
                    if len(x_buffer) != candidate_count:
                        generated_ids = _label_ids(y_buffer)
                        x_buffer, generated_ids, _ = select_replay_candidates(
                            x_buffer, 
                            generated_ids, 
                            candidate_count, 
                            strategy="uniform", 
                            seed=derive_seed(candidate_seed, "vae_exact_pool")
                        )
                        y_buffer = _restore_replay_label_shape(generated_ids, y_train)
                # Diffusion sampling accepts the exact candidate label vector.
                # Use direct label-conditioned diffusion for every non-VAE model.
                else:
                    y_buffer_ids = expected_candidate_ids
                    x_buffer = _sample_diffusion_replay(
                        generative_model, 
                        y_buffer_ids, 
                        generation_batch_size, 
                        empty_samples=x_train[:0], 
                        verbose=verbose, 
                        seed=candidate_seed
                    )
                    y_buffer = _restore_replay_label_shape(y_buffer_ids, y_train)
                x_buffer, y_buffer, cache_path = _cached_replay_candidates(
                    x_buffer, 
                    y_buffer, 
                    replay_cache_dir, 
                    replay_cache_mode, 
                    task_index, 
                    old_original_classes, 
                    candidate_seed, 
                    task_replay_cache_context
                )
            # Dense VAE generations return to the canonical image/feature coordinates.
            if isinstance(generative_model, VariationalAutoencoder):
                x_buffer = np.asarray(x_buffer).reshape((-1, *x_train.shape[1:]))
            # Remove a generated singleton channel when current grayscale inputs have no
            # channel axis.
            if (x_train.ndim == 3 and x_buffer.ndim == 4 and x_buffer.shape[-1] == 1):
                x_buffer = x_buffer[..., 0]
            task_resource["seconds"]["generator_sampling"] = float(
                time.perf_counter() - sample_started
            )
            # Report the realized candidate count and sampling time when requested.
            if verbose and candidate_count:
                print(
                    f"Replay pool ready  |  {len(x_buffer):,} candidates  |  "
                    f"{task_resource['seconds']['generator_sampling']:.1f} s elapsed", 
                    flush=True
                )
            task_resource["replay"]["cache_path"] = cache_path
            candidate_ids = _label_ids(y_buffer)

            # Evaluate the candidate pool before selection, including candidates read from cache.
            if len(x_buffer) and measure_candidates:
                diagnostics_started = time.perf_counter()
                metrics = {"sample_count": len(candidate_ids)}
                # The legacy variation statistics use the full generated pool.
                if any(variation_flags.values()):
                    variation = generated_sample_variation(
                        x_buffer, candidate_ids, batch_size=batch_size, 
                        value_range=255. if isinstance(generative_model, DiffusionModel) else 1., **variation_flags
                    )
                    variation["units"] = "normalized pixel [0, 1]" if isinstance(generative_model, DiffusionModel) else "loader values"
                    task_resource["replay"]["variation"] = variation
                    metrics.update(variation)
                # Feature distances and classifier probes share a bounded evaluation cohort.
                if replay_evaluator is not None:
                    original_ids = np.asarray(class_order)
                    reference_x, reference_y = None, None
                    metrics["evaluated_candidate_count"] = min(replay_metric_max_samples, len(candidate_ids))
                    # Conditional-label consistency only needs the generated images.
                    if feature_metrics_requested or replay_tstr:
                        reference_split = "validation" if experiment_phase == "development" else "test"
                        split_x, split_y = (all_x_val, all_y_val) if reference_split == "validation" else (all_x_test, all_y_test)
                        reference_x, reference_y = _select_classes(split_x, split_y, old_classes)
                        reference_y = original_ids[_label_ids(reference_y)]
                        metrics["reference_split"] = reference_split
                        metrics["evaluated_real_count"] = min(replay_metric_max_samples, len(reference_y))
                    metrics.update(replay_evaluator.evaluate(
                        x_buffer, original_ids[candidate_ids], reference_x, reference_y, old_original_classes, 
                        preprocess_mode=load_dataset_fn_kwargs["preprocess"], batch_size=batch_size, 
                        seed=derive_seed(task_seed, "generated_replay_metrics")
                    ))
                    del reference_x, reference_y
                task_resource["replay"]["metrics"] = metrics
                # Show enabled scores one per line with their units and reference population.
                if verbose:
                    lines = [f"Generated replay metrics | Task {task_index + 1} | {len(candidate_ids):,} candidates"]
                    # Report sample counts separately so the metric values remain easy to scan.
                    if "reference_split" in metrics:
                        lines.append(f"  Reference: {metrics['evaluated_real_count']:,} real {metrics['reference_split']} examples")
                    for names, context in (
                        ([name for name, enabled in variation_flags.items() if enabled], metrics.get("units")), 
                        (evaluation_names, f"{metrics.get('evaluated_candidate_count', 0):,} evaluated candidates")
                    ):
                        # Omit empty metric groups, even if a different group ran.
                        if names:
                            lines.append(f"  {context}")
                            for name in names:
                                value = metrics[name]
                                formatted = "unavailable" if value is None else f"{value:.6f}"
                                lines.append(f"    {name:<28} {formatted}")
                    print("\n".join(lines), flush=True)
                task_resource["seconds"]["replay_diagnostics"] = float(
                    time.perf_counter() - diagnostics_started
                )

            # Render a preview only when requested and candidate images exist.
            if show_generated_images and len(x_buffer):
                preview_started = time.perf_counter()
                preview_min, preview_range = 0., 1.
                # Non-diffusion standardized images also use the signed pixel range.
                if not isinstance(generative_model, DiffusionModel) and load_dataset_fn_kwargs.get(
                    "preprocess"
                ) in ("standardize", "fixed-standardize"):
                    preview_min, preview_range = -1., 2.
                show_generated_replay(
                    x_buffer, candidate_ids, dict(zip(old_classes, old_original_classes)), 
                    generative_model=generative_model, 
                    data_min=preview_min, data_range=preview_range, 
                    verbose=bool(verbose), 
                    seed=derive_seed(task_seed, "generated_replay_preview")
                )
                task_resource["seconds"]["replay_preview"] = float(
                    time.perf_counter() - preview_started
                )

            # Confidence and surprise selectors score candidates with the previous teacher.
            if scored_replay_selection:
                scoring_started = time.perf_counter()
                candidate_probabilities = _predict_teacher_probabilities(
                    previous_teacher, 
                    x_buffer, 
                    generative_model, 
                    batch_size, verbose=semantic_batch_progress
                )
                task_resource["seconds"]["teacher_scoring"] += float(
                    time.perf_counter() - scoring_started
                )
            selected_replay_x, selected_ids, gate_diagnostics = (
                select_replay_candidates(
                    x_buffer, 
                    candidate_ids, 
                    target_replay_count, 
                    strategy=replay_selection, 
                    probabilities=candidate_probabilities, 
                    surprise_weight=replay_surprise_weight, 
                    seed=derive_seed(task_seed, "replay_selection")
                )
            )
            selected_replay_y = _restore_replay_label_shape(selected_ids, y_train)
            task_resource["replay"].update(gate_diagnostics)

        # Append replay rows and their origin mask only when selection retained examples.
        if len(selected_replay_x):
            x_train = np.concatenate([x_train, selected_replay_x], axis=0)
            y_train = np.concatenate([y_train, selected_replay_y], axis=0)
            replay_mask = np.concatenate([
                replay_mask, 
                np.ones(tuple([len(selected_replay_x)]), dtype=bool)
            ])

            # Expensive replay diagnostics remain fully opt-in.
            if mechanistic_metrics:
                selected_probabilities = None
                # Classifier teachers provide probabilities; generator-only teachers do not.
                if previous_teacher is not None and isinstance(
                    generative_model, DiffusionClassifier
                ):
                    scoring_started = time.perf_counter()
                    selected_probabilities = _predict_teacher_probabilities(
                        previous_teacher, 
                        selected_replay_x, 
                        generative_model, 
                        batch_size, verbose=semantic_batch_progress
                    )
                    task_resource["seconds"]["teacher_scoring"] += float(
                        time.perf_counter() - scoring_started
                    )
                selected_ids = _label_ids(selected_replay_y)
                task_mechanistic = replay_quality_metrics(
                    selected_replay_x, 
                    selected_ids, 
                    old_classes, 
                    probabilities=selected_probabilities, 
                    previous_samples=previous_replay_samples, 
                    previous_labels=previous_replay_labels, 
                    max_diversity_samples=mechanistic_max_samples, 
                    seed=derive_seed(task_seed, "mechanistic_metrics")
                )
                retained_count = min(len(selected_replay_x), mechanistic_max_samples)
                previous_replay_samples, previous_replay_labels = (
                    _sample_exact_rows(
                        selected_replay_x, 
                        selected_ids, 
                        retained_count, 
                        np.random.default_rng(derive_seed(
                            task_seed, "mechanistic_replay_reference"
                        ))
                    )
                )

        task_resource["training_examples_total"] = int(len(x_train))
        # Never start a fit with silently unbalanced generated/current class pools.
        if matched_current_counts is not None and use_replay_pool:
            training_ids = _label_ids(y_train)
            class_counts = {
                str(class_id): int(np.count_nonzero(training_ids == class_id))
                for class_id in seen_classes
            }
            target_per_class = matched_current_counts[task_index]
            # Missing, surplus, or wrongly labeled replay invalidates the promised balance.
            if any(count != target_per_class for count in class_counts.values()) \
                    or len(y_train) != target_per_class * len(seen_classes):
                raise ValueError("match_current replay did not produce equal seen-class counts.")
            task_resource["training_class_counts"] = class_counts

        classifier_x_train = x_train
        classifier_x_val = x_val
        classifier_x_test = x_test
        classifier_input_shape = getattr(new_model, "input_shape", None)

        # Flatten image rows when a standalone classifier expects a vector input.
        if not use_diffusion_classifier and isinstance(
            classifier_input_shape, tuple
        ) and len(classifier_input_shape) == 2:
            classifier_x_train = _flatten_example_rows(x_train)
            classifier_x_test = _flatten_example_rows(x_test)
            # Flatten validation rows only when validation inputs exist.
            classifier_x_val = _flatten_example_rows(x_val) \
                if x_val is not None else None

        # Grayscale loaders may omit the singleton channel required by a CNN.
        elif not use_diffusion_classifier and isinstance(classifier_input_shape, tuple) \
        and len(classifier_input_shape) == 4 and x_train.ndim == 3:
            classifier_x_train = x_train[..., None]
            classifier_x_test = x_test[..., None]
            # Keep an absent validation split absent during the image-view conversion.
            classifier_x_val = x_val[..., None] if x_val is not None else None

        classifier_y_train = y_train
        classifier_y_val = y_val
        classifier_y_test = y_test
        # Adapt one-hot loader labels to the classifier's configured loss and current width.
        if load_dataset_fn_kwargs["onehot_labels"]:
            loss = getattr(
                new_model, 
                "loss", 
                compile_args.get("loss", "sparse_categorical_crossentropy")
            )
            loss_name = getattr(
                loss, 
                "name", 
                getattr(loss, "__name__", str(loss))
            ).lower()

            # Sparse classifier losses need integer target IDs instead of one-hot rows.
            if "sparse" in loss_name:
                classifier_y_train = np.argmax(y_train, axis=-1)
                # Decode validation targets only when their optional label array exists.
                classifier_y_val = np.argmax(y_val, axis=-1) if y_val is not None else None
                classifier_y_test = np.argmax(y_test, axis=-1)
            # Other standalone classifiers retain one-hot targets clipped to the seen-class
            # width.
            elif not use_diffusion_classifier:
                classifier_y_train = y_train[..., :seen_class_num]
                # Clip validation one-hot targets only when validation labels exist.
                classifier_y_val = y_val[..., :seen_class_num] \
                    if y_val is not None else None
                classifier_y_test = y_test[..., :seen_class_num]

        # An omitted shuffle buffer spans the task rows; an explicit size is preserved.
        task_shuffle_buffer = len(x_train) if shuffle_buffer is None \
            else shuffle_buffer
        trainset = _task_dataset(classifier_x_train, classifier_y_train, training=True)
        valset = _task_dataset(classifier_x_val, classifier_y_val)
        # Only legacy and confirmation runs construct a locked-test classifier dataset.
        testset = _task_dataset(classifier_x_test, classifier_y_test) \
            if experiment_phase != "development" else None

        history = {}
        # Attach standalone-classifier callbacks only when that fit phase runs.
        if not use_diffusion_classifier:
            # Monitor validation accuracy when available; otherwise monitor training accuracy.
            task_callbacks = _phase_callbacks(
                "val_accuracy" if valset is not None else "accuracy", 
                legacy_patience=5
            )

            fit_started = time.perf_counter()
            history = _train_task_model(
                new_model, 
                trainset, 
                valset, 
                task_callbacks=task_callbacks
            )
            task_resource["seconds"]["classifier_fit"] += float(
                time.perf_counter() - fit_started
            )

        prev_model = new_model

        # Retain completed-task examples for future fixed-buffer replay.
        if use_buffer:
            # The named ER control is Algorithm R over the complete exposed
            # current stream. Independent reservoir ablations retain the
            # historical sampled-insertion ``insert_num`` behavior.
            if baseline == "reservoir_er":
                buffer.extend(zip(current_x_train, current_y_train))
                task_resource["replay"]["storage_offered_count"] = int(
                    len(current_x_train)
                )
            # Other buffer treatments retain the configured sampled insertion policy.
            else:
                buffer.sample_dataset_and_extend_buffer(
                    (current_x_train, current_y_train), 
                    buffer_kwargs["insert_num"]
                )
                task_resource["replay"]["storage_offered_count"] = int(
                    min(len(current_x_train), buffer_kwargs["insert_num"])
                )

        generative_trainset = None
        generative_valset = None
        generative_testset = None
        # Explicit replay exposure modes preserve every row; legacy uses its generator cap.
        phase_train_num = -1 if replay_budget_mode in ("fixed_total", "match_current") \
                        else generative_model_kwargs["train_num"]
        # VAE generators train through their custom array-based training API.
        if isinstance(generative_model, VariationalAutoencoder):
            vae_x_train = _flatten_example_rows(x_train)
            vae_x_test = _flatten_example_rows(x_test)
            # Only the generator sees a flat view; the canonical task arrays stay spatial.
            vae_x_val = _flatten_example_rows(x_val) if x_val is not None else None

            def classify_vae_samples(samples: tf.Tensor) -> tf.Tensor:
                """Evaluate generated vectors through the classifier's geometry.

                Args:
                    samples (tf.Tensor): Generated floating vectors with one
                        flattened image or feature vector per row.

                Returns:
                    scores (tf.Tensor): Class scores in the current classifier's
                        compute dtype, shaped ``(N, seen_class_num)``. Inputs are
                        reshaped to its image/feature geometry and evaluated with
                        training=False.

                Raises:
                    tf.errors.InvalidArgumentError: If vector size is incompatible
                        with the configured classifier input shape.
                """

                shaped = tf.reshape(samples, (-1, *classifier_input_shape[1:]))
                return new_model(shaped, training=False)

            vae_fit_kwargs = {
                "y": y_train, 
                "train_num": phase_train_num, 
                "batch_size": batch_size, 
                "shuffle_buffer": task_shuffle_buffer, 
                "seed": task_seed, 
                "clf": classify_vae_samples
            }

            fit_started = time.perf_counter()
            # Pass and monitor validation loss when validation exists; otherwise train without
            # validation.
            generative_history = _train_task_model(
                generative_model, 
                vae_x_train, 
                (vae_x_val, y_val) if vae_x_val is not None else None, 
                task_callbacks=_phase_callbacks(
                    "val_loss" if x_val is not None else "loss", 
                    default_mode="min", 
                    include_generative=True
                ), 
                fit_method="train", 
                fit_kwargs=vae_fit_kwargs
            )
            task_resource["seconds"]["generator_fit"] += float(
                time.perf_counter() - fit_started
            )
            generative_trainset = _task_dataset(vae_x_train, y_train, training=True)
            generative_valset = _task_dataset(vae_x_val, y_val)
            # Build a VAE test dataset only outside development experiments.
            generative_testset = _task_dataset(vae_x_test, y_test) \
                                if experiment_phase != "development" else None
        # Diffusion generators prepare noised training through dataset-based wrapper APIs.
        elif isinstance(generative_model, DiffusionModel) and fit_student_this_task:
            generative_x = x_train
            generative_y = _label_ids(y_train)

            diffusion_classifier_x = generative_x
            diffusion_classifier_y = generative_y
            diffusion_classifier_replay_mask = replay_mask
            replay_only_distillation = isinstance(
                generative_model, DiffusionClassifier
            ) and generative_model.clf_distil_scope == "replay_only"
            generative_replay_mask = replay_mask

            # Fixed-total experiments must not resample away their exact
            # current/replay exposure ratio; the combined set defines updates.
            train_num = phase_train_num
            # Resample diffusion training rows to the configured exact count.
            if train_num != -1:
                indices = rng.integers(0, len(generative_x), tuple([train_num]))
                generative_x = generative_x[indices]
                generative_y = generative_y[indices]
                generative_replay_mask = generative_replay_mask[indices]

            # Attach replay-origin metadata only when distillation is restricted to replay
            # rows.
            generative_trainset = _task_dataset(
                generative_x, 
                generative_y, 
                metadata=generative_replay_mask if replay_only_distillation else None, 
                training=True
            )
            generative_y_val = _label_ids(y_val)
            # Build validation data only when present; replay-only KD marks all validation
            # rows as non-replay.
            generative_valset = _task_dataset(
                x_val, 
                generative_y_val, 
                metadata=np.zeros(tuple([len(x_val)]), dtype=bool) if replay_only_distillation else None
            ) if x_val is not None else None

            # Locked-test diffusion preprocessing is confirmation-only.
            if experiment_phase != "development":
                generative_y_test = _label_ids(y_test)
                # Replay-only KD marks locked-test rows as non-replay; other scopes need no
                # mask metadata.
                generative_testset = _task_dataset(
                    x_test, 
                    generative_y_test, 
                    metadata=np.zeros(tuple([len(x_test)]), dtype=bool) if replay_only_distillation else None
                )

            # V2 selects a generator-specific fitting method before its classifier phase.
            if hybrid_v2 and isinstance(generative_model, DiffusionClassifierV2):
                generative_fit_method = "fit_joint"
            elif isinstance(generative_model, DiffusionClassifierV2):
                # Use V2's progressive generator method for curricula and its ordinary
                # generator method otherwise.
                generative_fit_method = "fit_generator_progressively" \
                    if fit_method == "fit_progressively" \
                    else "fit_generator"
            # Other diffusion wrappers use the configured ordinary or progressive fit method
            # directly.
            else:
                generative_fit_method = fit_method

            # Specialist fits see only real new-class rows and retain separate training state.
            if fit_specialists:
                teacher_history = {}
                teacher_started = time.perf_counter()
                for name in specialist_names:
                    # Fresh experts see this task's real classes only and keep independent state.
                    if name in current_teacher_factories:
                        teacher_seed = derive_seed(task_seed, name + "_teacher")
                        teacher = current_teacher_factories[name](
                            task_index=task_index, new_classes=list(new_classes), seed=teacher_seed
                        )
                        getattr(generative_model, "set_" + name + "_teacher_network")(teacher)
                        owner = generative_model.get_teacher_model(name)
                        # A native compiled wrapper must not bypass optimizer ownership checks.
                        if not owner.compiled:
                            raise ValueError("Current teacher factories must return independently compiled teachers.")
                        generative_model._validate_teacher_optimizers(name)
                    generative_model._check_new_teacher_labels(
                        y=np.asarray(new_classes if name in current_teacher_factories else seen_classes), 
                        original_labels=dict(enumerate(class_order[:seen_class_num])), 
                        teacher_name=name, verbose=verbose
                    )
                    owner = generative_model.get_teacher_model(name)
                    teacher_fit_options = dict(fit_kwargs or {})
                    # The joint student's coefficient warmup does not apply to single-head experts.
                    teacher_fit_options.pop("denoiser_warmup_epochs", None)
                    # Plain classifiers have no diffusion curriculum and keep raw pixels.
                    if isinstance(generative_model, DiffusionClassifier) \
                    and generative_model._uses_keras_teacher_fit(owner):
                        _reset_task_random_streams(owner, derive_seed(task_seed, name + "_teacher"))
                        teacher_fit_options = {key: value for key, value in teacher_fit_options.items()
                                               if key not in _PROGRESSIVE_FIT_KEYS}
                        teacher_fit_options["fit_method"] = "fit"
                    # Native noise teachers retain their independent diffusion fitting protocol.
                    else:
                        teacher_fit_options["fit_method"] = fit_method
                    teacher_fit_options["teacher_name"] = name
                    teacher_history[name] = _train_task_model(
                        generative_model, current_teacher_trainset, current_teacher_valset if accuracy_stage is None else None, 
                        task_callbacks=current_teacher_callbacks[name] if name in current_teacher_callbacks else _phase_callbacks(
                            "val_loss" if current_teacher_valset is not None else "loss", 
                            default_mode="min", include_generative=name == "noise"
                        ), 
                        fit_method="fit_teacher", fit_kwargs=teacher_fit_options
                    )
                    teacher = generative_model.get_teacher_network(name)
                    getattr(generative_model, "set_" + name + "_teacher_network")(
                        teacher, task_class_ids=current_teacher_task_class_ids
                    )
                task_resource["seconds"]["teacher_fit"] = time.perf_counter() - teacher_started

            # Freeze the independently trained current teacher before the student's own fit.
            if dual_teacher_distillation:
                teacher_started = time.perf_counter()
                try:
                    teacher_history = _train_task_model(
                        current_teacher, current_teacher_trainset, current_teacher_valset, 
                        task_callbacks=_phase_callbacks(
                            "val_loss" if current_teacher_valset is not None else "loss", 
                            default_mode="min", include_generative=True
                        ), 
                        fit_method=fit_method, 
                        fit_kwargs=dict(fit_kwargs or {})
                    )
                finally:
                    current_teacher.network.trainable = False
                generative_model.set_current_teacher_network(
                    current_teacher, 
                    class_ids=current_teacher_class_ids, 
                    task_class_ids=current_teacher_task_class_ids
                )
                task_resource["seconds"]["teacher_fit"] = time.perf_counter() - teacher_started
                task_resource["current_teacher"]["optimizer_updates"] = {
                    name: int(optimizer_iterations(optimizer))
                    for name, optimizer in (
                        ("optimizer", getattr(current_teacher, "optimizer", None)), 
                        ("generator", getattr(current_teacher, "gen_optimizer", None)), 
                        ("classifier", getattr(current_teacher, "clf_optimizer", None))
                    ) if optimizer is not None
                }

            # The constructor selects a one-time warmup or training before every student task.
            if trainable_teacher and (persistent_teacher or task_index == 0):
                # Discover scheduled classes before sampling can omit a class and reorder logits.
                generative_model._check_new_teacher_labels(
                    y=np.asarray(seen_classes), 
                    original_labels=dict(enumerate(class_order[:seen_class_num])), verbose=verbose
                )
                teacher_fit_options = dict(fit_kwargs or {})
                # Ordinary Keras heads do not implement the student's diffusion curriculum.
                if isinstance(generative_model, DiffusionClassifier) \
                and generative_model._uses_keras_teacher_fit(generative_model.teacher_network):
                    _reset_task_random_streams(
                        generative_model.teacher_network, derive_seed(task_seed, "teacher")
                    )
                    teacher_fit_options = {
                        key: value for key, value in teacher_fit_options.items()
                        if key not in _PROGRESSIVE_FIT_KEYS
                    }
                    teacher_fit_options["fit_method"] = "fit"
                # Native teachers retain the selected joint or progressive fit method.
                else:
                    teacher_fit_options["fit_method"] = fit_method
                teacher_started = time.perf_counter()
                teacher_history = _train_task_model(
                    generative_model, 
                    _task_dataset(generative_x, generative_y, training=True), 
                    _task_dataset(
                        x_val, 
                        generative_y_val
                    ) if x_val is not None else None, 
                    task_callbacks=_phase_callbacks(
                        "val_loss" if generative_valset is not None else "loss", 
                        default_mode="min", include_generative=True
                    ), 
                    fit_method="fit_teacher", 
                    fit_kwargs=teacher_fit_options
                )
                task_resource["seconds"]["teacher_fit"] = time.perf_counter() - teacher_started

            # Reset only the student after replay/topology preparation and before fit tracing.
            if reinstantiate_optimizer:
                task_steps = optimizer_steps_per_epoch
                # Explicit fit budgets take precedence over the finite pool cardinality.
                if task_steps is None:
                    task_steps = fit_kwargs.get("steps_per_epoch")
                # Finite datasets retain their final partial batch.
                if task_steps is None:
                    task_steps = (len(generative_x) + batch_size - 1) // batch_size
                task_resource["optimizer_reset"] = _reset_task_optimizer(
                    generative_model, task_index, 
                    int(task_steps), epochs
                )
                task_resource["optimizer_reset"]["training_examples"] = int(len(generative_x))
                optimizer_iterations_before["replay_optimizer"] = int(
                    optimizer_iterations(generative_model.optimizer).numpy()
                )
                # The restarted counter must also be the reference for resource accounting.
                if verbose:
                    print(
                        f"Task {task_index + 1} started a fresh student optimizer\n"
                        f"  {len(generative_x):,} training examples  |  {task_steps:,} batches per epoch  |  "
                        f"up to {epochs * task_steps:,} updates", 
                        flush=True
                    )

            fit_started = time.perf_counter()
            # Monitor validation loss when available and training loss otherwise.
            active_model_fit_started = fit_started
            student_callbacks = _phase_callbacks(
                "val_loss" if generative_valset is not None else "loss", 
                default_mode="min", 
                include_generative=True
            )
            student_fit_kwargs = dict(fit_kwargs or {})
            # The combined phase uses the initialized native loss weights from its first minibatch.
            if hybrid_v2:
                student_fit_kwargs.pop("denoiser_warmup_epochs", None)
            # Only the opted-in student joint fit reports these validation epochs.
            if phase_accuracy_observer is not None and use_diffusion_classifier and generative_fit_method in ("fit", "fit_joint"):
                warmup = student_fit_kwargs.get("denoiser_warmup_epochs", 0)

                def check_joint_epoch(epoch: int, logs: dict | None = None) -> None:
                    """Report a one-based joint checkpoint after denoiser warmup.

                    Keras supplies the zero-based epoch. Its optional logs mapping
                    (default None) is ignored because this callback measures its
                    own held-out readout.
                    """

                    # The classifier starts updating after the denoiser-only prefix.
                    if epoch >= warmup:
                        report_phase_accuracy("joint", epoch + 1)

                student_callbacks.append(tf.keras.callbacks.LambdaCallback(on_epoch_end=check_joint_epoch))

            def fit_student() -> dict:
                """Run this task's ordinary student fit using the already prepared cohorts and callbacks."""

                return _train_task_model(
                    generative_model, generative_trainset, generative_valset if accuracy_stage is None else None, 
                    task_callbacks=student_callbacks, fit_method=generative_fit_method, fit_kwargs=student_fit_kwargs
                )

            # Only the first task starts from a shared ordinary fit.
            if joint_prefix is not None and task_index == 0:
                from common.hpo.mnist_joint_prefix import run_joint_prefix


                # Replay, distillation and semantic state make later joint fits private to each trial.
                if type(generative_model) is not DiffusionClassifier or not reinstantiate_optimizer or semantic_trainer is None:
                    raise ValueError("A task-one joint prefix requires the hybrid V1 student and a fresh optimizer per task.")
                generative_history = run_joint_prefix(
                    joint_prefix, generative_model, fit_student, rng, list(original_task_groups[0]), 
                    fingerprint_state(array_descriptors), x_val, y_val, batch_size, task_resource
                )
                restored_updates = int(optimizer_iterations(generative_model.optimizer).numpy())
                task_resource["joint_prefix"]["restored_optimizer_iterations"] = restored_updates
                optimizer_iterations_before["replay_optimizer"] = restored_updates
            # Both wrapper versions train the first task through one combined objective.
            elif hybrid_v2:
                from semantic_consolidation.joint_pretraining import joint_pretraining


                trainer = semantic_trainer.trainer
                trainer.prepare_vocabulary(1)
                with joint_pretraining(generative_model, trainer, semantic_trainer.options.pretrain_vi_weight):
                    generative_history = fit_student()
            # Subsequent hybrid tasks and ordinary experiments train their student directly.
            else:
                generative_history = fit_student()
            task_resource["seconds"]["generator_fit"] += float(
                time.perf_counter() - fit_started
            )
            # Committed earlier fit segments remain part of the same task; persistence is separate.
            if fit_checkpoint is not None:
                task_resource["seconds"]["generator_fit"] += prior_fit_seconds - (
                    fit_checkpoint.state["checkpoint_seconds"] - checkpoint_io_start)

            # A split V2 generator fit is followed by a separate classifier fit.
            if use_diffusion_classifier and generative_fit_method in ("fit", "fit_joint", "fit_progressively"):
                evaluate_completed_stage("joint")

            # V2's attached classifier trains in a separate discriminator phase.
            if use_diffusion_classifier and not hybrid_v2 and isinstance(
                generative_model, DiffusionClassifierV2
            ): # Train V2 classifier variables in their required separate phase.
                # Monitor total accuracy when active, otherwise primary-head accuracy; prefix
                # validation metrics when available.
                task_callbacks = _phase_callbacks(
                    (
                        "val_total_accuracy" if generative_valset is not None
                        else "total_accuracy"
                    ) if generative_model.use_total_accuracy else (
                        "val_" + generative_model.accuracy_tracker.name
                        if generative_valset is not None
                        else generative_model.accuracy_tracker.name
                    ), 
                    legacy_patience=5
                )

                # Classifier replay-only KD receives row-origin metadata; other scopes omit
                # it.
                diffusion_classifier_trainset = _task_dataset(
                    diffusion_classifier_x, 
                    diffusion_classifier_y, 
                    metadata=(
                        diffusion_classifier_replay_mask
                        if replay_only_distillation else None
                    ), 
                    training=True
                )
                fit_started = time.perf_counter()
                history = _train_task_model(
                    generative_model, 
                    diffusion_classifier_trainset, 
                    generative_valset, 
                    task_callbacks=task_callbacks, 
                    fit_method="fit_discriminator"
                )
                task_resource["seconds"]["classifier_fit"] += float(
                    time.perf_counter() - fit_started
                )
        # Runs without a generator have no generative training history.
        else:
            generative_history = None

        prepare_next_replay = False
        # TMCL acquisition sees newly introduced real rows; optional consolidation replay has its own timing.
        if semantic_trainer is not None:
            semantic_images, semantic_labels = _select_classes(all_x_train, all_y_train, new_classes)
            semantic_settings = semantic_trainer.trainer.settings
            semantic_replay = semantic_settings.consolidation_use_generated_replay and semantic_settings.consolidation_epochs
            semantic_timing = semantic_trainer.options.replay_generation_timing

            def generate_semantic_pool(target_task_index: int) -> tuple[np.ndarray, np.ndarray, dict]:
                """Sample replay for the zero-based destination target_task_index.

                Returns:
                    tuple[np.ndarray, np.ndarray, dict]: Generated images, aligned
                        old-class labels, and generation provenance including the
                        source branch fingerprint, seed and replay timing.
                """

                classes = [label for group in internal_task_groups[:target_task_index] for label in group]
                count = int(matched_current_counts[target_task_index] * len(classes)
                            if matched_current_counts is not None else replay_old_examples
                            if replay_budget_mode == "fixed_total"
                            else generative_model_kwargs["samples_per_class"] * len(classes))
                sample_seed = derive_seed(seed, "semantic_replay", semantic_timing, task_index, target_task_index)
                generated_labels = _balanced_generation_labels(classes, count, np.random.default_rng(sample_seed))
                generation = {
                    "timing": semantic_timing, "source_task_index": task_index, 
                    "target_task_index": target_task_index, "seed": sample_seed, 
                    "source_network_sha256": fingerprint_state(_model_weight_descriptor(
                        generative_model.get_network(generative_model.test_network_name)
                    )), 
                    "generation_batch_size": generation_batch_size, "budget_mode": replay_budget_mode
                }
                # Delayed replay is consumed by a different task from its source.
                if verbose:
                    print(
                        f"Generating {count:,} semantic replay images for task {target_task_index + 1}\n"
                        f"  Source  Task {task_index + 1}, {semantic_timing.replace('_', ' ')}", 
                        flush=True
                    )
                generated_images = _sample_diffusion_replay(
                    generative_model, generated_labels, generation_batch_size, 
                    empty_samples=semantic_images[:0], verbose=verbose, seed=sample_seed
                )
                return generated_images, generated_labels, generation

            semantic_generated, semantic_generated_labels, semantic_generation = None, None, None
            # Same-task samples come from the current student after its completed ordinary phases.
            if semantic_replay and task_index and semantic_timing == "after_joint_training":
                semantic_generated, semantic_generated_labels, semantic_generation = generate_semantic_pool(task_index)
            semantic_joint_images, semantic_joint_labels = None, None
            # The optional primary-loss cohort starts with all real current rows, never the sparse OPL subset.
            if semantic_settings.consolidation_joint_loss_weight != 0 and semantic_settings.consolidation_epochs:
                semantic_joint_images = np.concatenate((semantic_images, selected_replay_x), axis=0)
                semantic_joint_labels = np.concatenate((_label_ids(semantic_labels), _label_ids(selected_replay_y)), axis=0)
            # Attach per-epoch validation for this task's semantic session.
            if phase_accuracy_observer is not None:
                semantic_trainer.trainer.phase_accuracy_callback = report_phase_accuracy
            # The trained-epoch monitor also works for ordinary hybrid fits outside the HPO worker.
            if semantic_settings.early_stopping_patience:
                from semantic_consolidation.validation import make_phase_validation


                semantic_trainer.trainer.phase_validation = make_phase_validation(
                    generative_model, x_val, y_val, internal_task_groups[:task_index + 1], batch_size, 
                    training_data=(all_x_train, all_y_train), class_order=class_order, network_name=semantic_settings.network_name, 
                    seed=derive_seed(seed, "phase_validation", task_index)
                )
                # The worker journals each raw score and checks the cutoff once at phase completion.
                if phase_event_observer is not None:
                    semantic_trainer.trainer.phase_event_callback = lambda phase, event: phase_event_observer(
                        task_index + 1, phase, event
                    )
            try:
                semantic_trainer.trainer.phase_end_callback = evaluate_completed_stage
                semantic_record = semantic_trainer.run_session(
                    task_index, semantic_images, _label_ids(semantic_labels), 
                    generated_images=semantic_generated, generated_labels=semantic_generated_labels, 
                    generation=semantic_generation, joint_images=semantic_joint_images, joint_labels=semantic_joint_labels, 
                    verbose=verbose
                )
            finally:
                # Release this task's observer even when it prunes the session.
                if phase_accuracy_observer is not None:
                    semantic_trainer.trainer.phase_accuracy_callback = None
                semantic_trainer.trainer.phase_validation = None
                semantic_trainer.trainer.phase_event_callback = None
                semantic_trainer.trainer.phase_end_callback = None
            # A resumable checkpoint must also carry the pool for its next scheduled task.
            replay_limit = len(internal_task_groups) if save_task_checkpoints else task_limit
            prepare_next_replay = semantic_replay and semantic_timing == "after_consolidation" and task_index + 1 < replay_limit
            # Unpruned runs retain the immediate post-consolidation sampling boundary.
            if prepare_next_replay and min_task_average_accuracy is None:
                semantic_trainer.set_pending_replay(*generate_semantic_pool(task_index + 1))
            # The combined fit's measured VI history is in generative_histories[0].
            if hybrid_v2 and task_index == 0:
                semantic_record["pretrain"]["joint_fit_vi_weight"] = semantic_trainer.options.pretrain_vi_weight
            task_state["semantic_histories"].append(semantic_record)
            task_resource["semantic_updates"] = {
                phase: semantic_record[phase]["updates"]
                for phase in ("pretrain", "acquisition", "consolidation")
            }

        selected_split = "validation" if experiment_phase == "development" else "test"
        # A staged trial retains ownership of its objective and receives any explicit diagnostic views.
        if accuracy_stage is not None:
            if explicit_readouts:  # Legacy stage owners receive their original resource ledger and evaluation path.
                collect_task_readouts()
            eval_x, eval_y = (x_val, y_val) if experiment_phase == "development" else (x_test, y_test)
            return accuracy_stage.finish(
                generative_model, eval_x, eval_y, internal_task_groups[:task_index + 1], rng, task_resource
            )

        # Compare the frozen slow/previous trace with the updated student on
        # a bounded old-class training probe. This is optional and never reads
        # the locked test split during development.
        if mechanistic_metrics and previous_teacher is not None and old_classes \
        and isinstance(generative_model, DiffusionClassifier):
            probe_x, probe_y = _select_classes(all_x_train, all_y_train, old_classes)
            probe_x, probe_y = _sample_exact_rows(
                probe_x, 
                probe_y, 
                min(len(probe_x), mechanistic_max_samples), 
                np.random.default_rng(derive_seed(task_seed, "representation_probe"))
            )
            probe_ids = _label_ids(probe_y)
            scoring_started = time.perf_counter()
            teacher_probe_probabilities = _predict_teacher_probabilities(
                previous_teacher, 
                probe_x, 
                generative_model, 
                batch_size, verbose=semantic_batch_progress
            )
            student_probe_probabilities = _predict_teacher_probabilities(
                generative_model.network, 
                probe_x, 
                generative_model, 
                batch_size, 
                class_mapping=dict(generative_model.seen_classes), verbose=semantic_batch_progress
            )
            task_resource["seconds"]["teacher_scoring"] += float(
                time.perf_counter() - scoring_started
            )
            old_width = teacher_probe_probabilities.shape[1]
            student_old_probabilities = student_probe_probabilities[:, :old_width]
            # Compute CKA with at least two probe rows; smaller probes leave it unavailable.
            task_mechanistic["representation"] = {
                "old_class_probability_cka": linear_cka(
                    teacher_probe_probabilities, 
                    student_old_probabilities
                ) if len(probe_x) >= 2 else float("nan"), 
                "old_class_probability_centroid_drift": class_centroid_drift(
                    teacher_probe_probabilities, 
                    probe_ids, 
                    student_old_probabilities, 
                    probe_ids
                )
            }

            # Calibration requires held-out labels; never estimate it from the
            # training probe used for prediction-space diagnostics.
            if use_valset and all_x_val is not None and all_y_val is not None:
                calibration_x, calibration_y = _select_classes(
                    all_x_val, 
                    all_y_val, 
                    old_classes
                )
                calibration_x, calibration_y = _sample_exact_rows(
                    calibration_x, 
                    calibration_y, 
                    min(len(calibration_x), mechanistic_max_samples), 
                    np.random.default_rng(derive_seed(task_seed, "calibration_probe"))
                )

                # Estimate teacher calibration only when old-class validation examples remain.
                if len(calibration_x):
                    calibration_ids = _label_ids(calibration_y)
                    scoring_started = time.perf_counter()
                    calibration_probabilities = (
                        _predict_teacher_probabilities(
                            previous_teacher, 
                            calibration_x, 
                            generative_model, 
                            batch_size, verbose=semantic_batch_progress
                        )
                    )
                    task_resource["seconds"]["teacher_scoring"] += float(
                        time.perf_counter() - scoring_started
                    )
                    task_mechanistic["teacher_heldout_probe"] = (
                        calibration_metrics(calibration_probabilities, calibration_ids)
                    )

        generative_evaluations = {}
        # Development reports the validation split; other phases report the locked test split.
        evaluation_split_name = (
            "valset" if experiment_phase == "development" else "testset"
        )
        # Route the generator's validation dataset in development and test dataset otherwise.
        generative_evaluation_set = (
            generative_valset
            if experiment_phase == "development"
            else generative_testset
        )
        # Report a generator phase only when both its history and evaluation dataset exist.
        if not (explicit_readouts and isinstance(generative_model, DiffusionClassifier)) and generative_history is not None \
        and generative_evaluation_set is not None:
            generative_evaluations = _report_task_model(
                generative_history, 
                generative_model, 
                generative_trainset, 
                generative_evaluation_set, 
                split_name=evaluation_split_name, 
                fit_method=generative_fit_method if isinstance(generative_model, DiffusionModel) else "train", 
                fit_kwargs=dict(fit_kwargs or {}) if isinstance(generative_model, DiffusionModel) else vae_fit_kwargs
            )

        classifier_evaluations = {}
        classifier_report_history = history or generative_history
        # Standalone classifiers report their own phase when a training history is available.
        if not explicit_readouts and not use_diffusion_classifier and classifier_report_history:
            # Use validation data for development reporting and locked-test data otherwise.
            classifier_evaluations = _report_task_model(
                classifier_report_history, 
                new_model, 
                trainset, 
                valset if experiment_phase == "development" else testset, 
                split_name=evaluation_split_name
            )

        acc, ensemble_acc = float("nan"), None
        for split, scores in collect_task_readouts().items():
            matrix, ensemble_matrix = (validation_accuracy_matrix, validation_ensemble_accuracy_matrix) \
                if split == "validation" else (ordinary_accuracy_matrix, ensemble_accuracy_matrix)
            missing = [np.nan] * (task_index + 1)
            future = [np.nan] * (len(internal_task_groups) - task_index - 1)
            ordinary = scores.get(ordinary_mode, {"accuracy": float("nan"), "task_accuracies": missing})
            matrix.append(ordinary["task_accuracies"] + future)
            ensemble = scores.get(ensemble_mode)
            if ensemble is not None or evaluate_ensemble_accuracy:  # Preserve the width of the selected legacy matrix.
                ensemble_matrix.append((ensemble["task_accuracies"] if ensemble is not None else missing) + future)
            if split == selected_split:  # The primary trajectory retains its historical aggregation.
                ensemble_acc = _observed_mean(ensemble["task_accuracies"]) if ensemble is not None else None
                acc = _observed_mean(ensemble_matrix[-1]) if use_ensemble_accuracy else ordinary["accuracy"]

        # Use the validation matrix for the deployed readout and only the learned task columns.
        if min_task_average_accuracy is not None:
            matrix = validation_ensemble_accuracy_matrix if use_ensemble_accuracy else validation_accuracy_matrix
            # A missing validation row is an invalid metric, rather than a low score.
            if len(matrix) != task_index + 1:
                raise ValueError("Task accuracy pruning requires a validation row after each learned task.")
            check_task_average_accuracy(matrix[-1][:task_index + 1], min_task_average_accuracy, on_task_accuracy)
            # Only surviving trials need a replay pool for the following consolidation.
            if prepare_next_replay:
                semantic_trainer.set_pending_replay(*generate_semantic_pool(task_index + 1))

        # Joint diffusion fits reuse the generator history when no separate classifier fit
        # ran.
        if use_diffusion_classifier and not history \
        and generative_history is not None:
            history = generative_history

        optimizer_iterations_after = _optimizer_iteration_metrics(
            new_model, 
            generative_model
        )
        task_resource["optimizer_updates"] = {
            name: int(value - optimizer_iterations_before.get(name, 0))
            for name, value in optimizer_iterations_after.items()
        }
        # Record the teacher branch only when this task actually used a previous teacher.
        task_resource["snapshot_network_name"] = snapshot_network_name if previous_teacher is not None \
                                                else None
        task_resource["seconds"]["task_total"] = float(
            prior_task_seconds + time.perf_counter() - task_wall_start
        )
        # Exclude measured persistence overhead and restart downtime from active task work.
        if fit_checkpoint is not None:
            task_resource["seconds"]["task_total"] -= fit_checkpoint.state["checkpoint_seconds"] - checkpoint_io_start
            task_resource["checkpointing"] = {
                "io_seconds": fit_checkpoint.state["checkpoint_seconds"], 
                "resumed_active_seconds": dict(resumed_timing), 
                "time_scope": "Committed earlier active work plus the current attempt; excludes measured progress writes and downtime. Uncommitted interrupted work and an interrupted write's unfinished timer are unavailable."
            }

        histories.append(history)
        generative_histories.append(generative_history)
        teacher_histories.append(teacher_history)
        classifier_evaluations_list.append(classifier_evaluations)
        generative_evaluations_list.append(generative_evaluations)
        task_resource_metrics.append(task_resource)
        task_mechanistic_metrics.append(task_mechanistic)
        acc_list.append(acc)
        # Append ensemble trajectory values only when ensemble evaluation produced a result.
        if ensemble_acc is not None:
            ensemble_acc_list.append(ensemble_acc)

        # Current teacher parameters do not persist across completed task boundaries.
        if dual_teacher_distillation:
            # Current teachers are task-local. Only the completed student snapshot
            # survives into the next task or its task-boundary checkpoint.
            generative_model.set_current_teacher_network(None)
            object.__setattr__(generative_model, "_current_teacher_model", None)
            current_teacher = None

        # Store a frozen copy of the just-completed student, not the narrower
        # teacher that was consumed during this task. It is immediately valid
        # for the next task and has a restorable topology.
        # Create it before saving so teacher weights exist in the checkpoint.
        if use_distillation and not persistent_teacher:
            completed_teacher = generative_model.snapshot_teacher_network(
                network_name=snapshot_network_name
            )
            annotate_teacher_task_classes(completed_teacher, generative_model, seen_classes)
            generative_model.set_teacher_network(completed_teacher)

        # Persist task-boundary state when checkpointing is enabled and has a destination.
        if save_task_checkpoints and checkpoint_dir is not None:
            _validate_recovery_identity()
            # Materialize every optimizer slot at the save boundary. This
            # makes the checkpoint object graph complete even when a phase did
            # not happen to receive gradients in the just-finished task.
            _prepare_optimizer_slots()
            checkpoint_trackables = _recovery_trackables()
            trackable_topology = _trackable_topology_descriptor(checkpoint_trackables)
            checkpoint_state = {
                "class_order": class_order, 
                "task_groups": original_task_groups, 
                **task_state, 
                "previous_replay_samples": previous_replay_samples, 
                "previous_replay_labels": previous_replay_labels, 
                "fingerprint": run_fingerprint, 
                "run_descriptor": run_descriptor, 
                "trackable_topology": trackable_topology, 
                "trackable_topology_fingerprint": fingerprint_state(trackable_topology)
            }
            # Persist semantic Python state beside its tensors in this task's atomic checkpoint.
            if semantic_trainer is not None:
                checkpoint_state["semantic_consolidation_state"] = semantic_trainer.checkpoint_state()
            # A retained teacher can differ from the student in vocabulary and depth.
            if trainable_teacher and getattr(generative_model, "_teacher_model", None) is not None:
                checkpoint_state["teacher_training_state"] = _teacher_training_state()
            # Current specialists survive alongside the completed previous-student snapshot.
            if specialist_mode:
                checkpoint_state["specialist_teacher_training_states"] = {
                    name: {
                        **_teacher_training_state(name), 
                        "class_ids": getattr(generative_model, name + "_teacher_class_ids"), 
                        "task_class_ids": getattr(generative_model, name + "_teacher_task_class_ids")
                    } for name in specialist_names
                }
            checkpoint_state["callback_states"] = callback_recovery_state(list(callbacks_list or []))
            checkpoint_state["generative_callback_states"] = callback_recovery_state(list(generative_callbacks_list or []))
            checkpoint_state["optimizer_learning_rates"] = optimizer_learning_rate_state(checkpoint_trackables)
            # Commit additional model-owned Python state with the same atomic task checkpoint.
            if model_task_hooks:
                model_task_state = model_task_hooks[1]()
                # Reject opaque runtime objects instead of producing an incomplete checkpoint.
                if not isinstance(model_task_state, dict):
                    raise TypeError("get_task_checkpoint_state must return a dict.")
                checkpoint_state["model_task_state"] = model_task_state
            # VAE vocabulary and task seeds are runtime metadata, separate from initial config.
            if isinstance(generative_model, VariationalAutoencoder):
                checkpoint_state["vae_task_state"] = {
                    "seed": generative_model.seed, 
                    "reparameterization_seed": generative_model.reparameterization_seed, 
                    "seen_classes": list(generative_model.seen_classes)
                }
            # Include replay-buffer state for buffered runs; other runs save no buffer.
            checkpoint_path = save_task_checkpoint(
                checkpoint_dir, 
                task_index, 
                checkpoint_state, 
                checkpoint_trackables, 
                rng_state=capture_rng_state(numpy_generator=rng), 
                replay_buffer=buffer if use_buffer else None, 
                fingerprint=run_fingerprint
            )
            checkpoint_paths.append(str(checkpoint_path))
            # Every completed hybrid boundary includes the ordinary and TMCL state.
            if semantic_trainer is not None and verbose:
                print(f"Saved semantic consolidation for task {task_index + 1}\n  Checkpoint  {checkpoint_path}", flush=True)

        # Verbose runs print the completed task's selected accuracy.
        if verbose and not explicit_readouts:
            print(f"\nTask {task_index + 1} complete  |  {selected_split.capitalize()} results")
            ensemble_label = "Ensemble accuracy (mean across learned tasks)"
            primary_label = ensemble_label if use_ensemble_accuracy else "Accuracy over examples from learned classes"
            scores = [(primary_label, acc)]
            if ensemble_acc is not None and not use_ensemble_accuracy:  # The ordinary trajectory already has its own line.
                scores.append((ensemble_label, ensemble_acc))
            for label, score in scores:
                value = f"{score:.2%}" if np.isfinite(score) else "unavailable"
                print(f"  {label}  {value}", flush=True)

    # Checkpoints keep full-width rows for continuation; public results cover evaluated tasks.
    if task_limit < len(internal_task_groups):
        for matrix in (ordinary_accuracy_matrix, validation_accuracy_matrix, 
                       ensemble_accuracy_matrix, validation_ensemble_accuracy_matrix):
            matrix[:] = [row[:task_limit] for row in matrix]
    # Draw the continual accuracy curve only when plotting is enabled.
    if plot_results:
        CL_plot(
            class_num, 
            [(acc_list, " ")], 
            class_counts=[
                sum(group_sizes[:index + 1])
                for index in range(task_limit)
            ]
        )

    # Select ensemble test metrics when requested; otherwise select ordinary test metrics.
    selected_test_matrix = ensemble_accuracy_matrix \
                        if use_ensemble_accuracy else ordinary_accuracy_matrix
    # Select ensemble validation metrics when requested; otherwise use ordinary validation
    # metrics.
    selected_validation_matrix = validation_ensemble_accuracy_matrix \
                                if use_ensemble_accuracy else validation_accuracy_matrix
    # Expose the validation matrix in development and the selected test matrix otherwise.
    accuracy_matrix = selected_validation_matrix \
                    if experiment_phase == "development" else selected_test_matrix
    # Compute locked-test summaries only outside development; development has no test
    # summaries.
    continual_metrics = _continual_metrics(selected_test_matrix) \
                        if experiment_phase != "development" else {}
    # Compute validation summaries only when a validation matrix was collected.
    validation_continual_metrics = _continual_metrics(
        selected_validation_matrix
    ) if selected_validation_matrix else {}
    new_task_accuracy, old_task_accuracy = _task_accuracy_summaries(accuracy_matrix)

    task_replay_metrics = replay_metric_history(task_resource_metrics)
    # Direct and configured runs share one writer, including accuracy-only returns.
    if replay_metrics_csv_path is not None:
        replay_metrics_csv_path = str(write_replay_metrics_csv(task_replay_metrics, replay_metrics_csv_path))

    # Detailed callers receive models, matrices, histories, and recovery metadata.
    if return_details:
        return {
            **task_state, 
            "stage_evaluations": [resource.get("stage_evaluations", {}) for resource in task_resource_metrics], 
            "task_replay_metrics": task_replay_metrics, 
            "task_accuracy_evaluations": [resource.get("accuracy_evaluations", {}) for resource in task_resource_metrics], 
            "replay_metrics_csv_path": replay_metrics_csv_path, 
            "class_order": class_order[:int(boundaries[task_limit])], 
            "task_classes": original_task_groups[:task_limit], 
            "accuracy_matrix": accuracy_matrix, 
            "new_task_accuracy": new_task_accuracy, 
            "old_task_accuracy": old_task_accuracy, 
            "continual_metrics": continual_metrics, 
            "validation_continual_metrics": validation_continual_metrics, 
            "use_ensemble_accuracy": use_ensemble_accuracy, 
            "baseline": baseline, 
            "experiment_phase": experiment_phase, 
            "experiment_manifest_hash": authenticated_manifest_hash, 
            "experiment_run_id": experiment_run_id, 
            "test_evaluated": experiment_phase != "development", 
            "snapshot_network_name": snapshot_network_name, 
            "dual_teacher_distillation": dual_teacher_distillation, 
            "current_teacher_init": current_teacher_init, 
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch, 
            "checkpoint_dir": checkpoint_dir, 
            "checkpoint_paths": checkpoint_paths, 
            "resumed_from": resume_from, 
            "next_task_index": task_limit, 
            "run_descriptor": run_descriptor, 
            "model": prev_model, 
            "generative_model": generative_model, 
            "dtype_policy": dtype_policy, 
            "seed": seed
        }
    return acc_list


def continually_learn(
    config: Config | dict[str, object] | None = None, 
    teacher_network: tf.keras.Model | None = None, 
    classifier_teacher_network: tf.keras.Model | None = None, 
    noise_teacher_network: tf.keras.Model | None = None, 
    **kwargs: object
) -> list[float] | dict[str, object]:
    """Run continual learning through a typed Config, configuration mapping, or direct keywords.

    Config mode requires training.task='continual' and delegates model/data construction,
    fitting, reporting, and artifact handling to common.trainer.main. Direct mode calls the
    task runner with existing objects and does not merge keyword overrides into a supplied
    Config. Model mutations, split isolation, random streams, plotting, and checkpoint
    effects follow the selected mode.

    Args:
        config (Config | dict[str, object] | None): Config object or section mapping passed
            to Config(**config); None selects direct _run_continual_tasks mode. Defaults to
            ``None``.
        teacher_network (tf.keras.Model | None): Optional runtime first-task diffusion
            teacher, forwarded independently of serializable configuration. None supplies no
            override for a teacher already attached to a direct-mode wrapper. Defaults to
            ``None``.
        classifier_teacher_network (tf.keras.Model | None): Runtime current classifier
            specialist, forwarded in both configured and direct modes.
            Defaults to ``None``.
            None attaches no classifier specialist.
        noise_teacher_network (tf.keras.Model | None): Runtime current noise specialist.
            Live teachers remain outside configuration YAML.
            Defaults to ``None``.
            None attaches no noise specialist.
        **kwargs (object): Direct-mode arguments documented by _run_continual_tasks,
            including required class_num and load_dataset_fn. Set replay_metrics_csv_path
            to write a replay CSV in direct mode. Configured runs also write replay_metrics.csv
            beside other tables when reporting.save_csv is enabled. Empty by default;
            ignored when config is supplied.

    Returns:
        list[float] | dict[str, object]: Direct mode returns only accuracies unless
        return_details=True is passed. Config mode follows
        config.continually_learn.return_details; detailed output additionally includes the
        common main pipeline's evaluations mapping. Standalone TMCL details contain
        the frozen readouts, accuracy_matrix, accuracies, sessions and checkpoint_paths.
        Direct standalone calls also return the trained generative_model and results_path.
        Ordinary and hybrid runs include
        task_replay_metrics, a list in task order. Each dictionary contains the enabled
        measurements for replay generated at that task. Tasks without measurements use {}.
        task_accuracy_evaluations records the enabled ordinary and ensemble classifier
        results per task and split, including example-weighted and per-group accuracies.

    Raises:
        ValueError: A supplied configuration selects a non-continual task. Other
        construction/training errors propagate from the delegated pipeline.
    """

    # Direct keyword calls bypass Config construction and invoke the task loop.
    if config is None:
        kwargs.setdefault("return_details", False)

        return _run_continual_tasks(
            teacher_network=teacher_network, 
            classifier_teacher_network=classifier_teacher_network, 
            noise_teacher_network=noise_teacher_network, 
            **kwargs
        )

    # Convert mapping-based configuration into the typed Config API.
    if isinstance(config, dict):
        config = Config(**config)

    task = normalize_training_task(config.training.task)

    # Reject configurations that select a non-continual training task.
    if task != "continual":
        raise ValueError(
            "continually_learn(config) requires training.task='continual'."
        )


    from common.trainer import main


    run = main(
        config, 
        teacher_network=teacher_network, 
        classifier_teacher_network=classifier_teacher_network, 
        noise_teacher_network=noise_teacher_network
    )
    model = run["model"]

    details = model["continual_details"]
    details["evaluations"] = run["evaluations"]

    # Configured detailed output returns the full run; 
    # other calls return the accuracy trajectory.
    if config.continually_learn.return_details:
        return details
    return details["accuracies"]
