"""Orchestrate Config/direct-mode dataset loading, training, and reporting.

``main`` installs the runtime seed and dtype policy before loading datasets and
constructing models, then delegates to ``train_model`` and ``report``. Raw
diffusion networks implement a neural forward pass; their wrappers own noising,
schedules, EMA, optimization, evaluation, and iterative generation. This module
chooses the appropriate wrapper training/reporting entry point.

Ordinary runs pass a compiled Keras model plus datasets. Continual runs pass a
classifier/generator bundle plus a callable loader; task scheduling, replay,
distillation, and per-task evaluation are delegated to ``common.learner``.
Config calls may update the supplied configuration with materialized schedules,
grown network topology, concrete artifact directories, and weight paths.
Direct calls retain historical keyword defaults and return their concrete
artifact directory through ``main``. File output, callbacks, plotting, and
sampling follow their explicit training/reporting switches."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import callbacks

import numpy as np

import pandas as pd

import os

import json
import shutil

import h5py

from copy import deepcopy
from contextlib import contextmanager
from dataclasses import asdict

from collections.abc import Callable, Iterator, Mapping, Sequence

from common.utils import plot_images, plot_history, create_gif
from common.callbacks.lr_logger import LrLogger
from common.callbacks.plateau_lr import PlateauLearningRate, ValidationEnsembleAccuracy
from common.training_errors import TrainingDiverged, TrialPerformancePruned
from common.config import (
    Config, 
    normalize_training_task, 
    load_config, 
    resolve_continual_schedule, 
    save_config
)
from common.dataloader import get_datasets, get_dataset_spec, _resolve_dataset_options
from common.model_builder import get_model, validate_progressive_classifier_growth
from common.runtime import configure_runtime, derive_seed, effective_seed
from common.recovery import (
    _artifact_recovery_descriptor, 
    find_latest_task_checkpoint, 
    load_task_checkpoint
)
from common.continual_reporting import (
    observed_mean, 
    write_continual_csv_artifacts, 
    write_continual_tensorboard_summaries
)

from autoencoder.variational_autoencoder import VariationalAutoencoder

from diffusion import TeacherName
from diffusion.models.wrapper.diffusion_model import DiffusionModel
from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier
from diffusion.models.wrapper.diffusion_classifier_v2 import DiffusionClassifierV2
from diffusion.callbacks.image_generator import ImageGenerator


_PROGRESSIVE_FIT_KEYS = frozenset({
    "stage_tasks", "stages_num", "stages_verbose", "stage_epochs", 
    "final_epochs", "timestep_boundaries", "timestep_clustering_type", 
    "resolutions", "depths", "pacing_type", "earlystopping_type", 
    "monitor", "patience", "min_delta", "stopper_mode"
})
"""Arguments owned by the progressive diffusion training API."""


def _normalize_results_path(
    results_path: object, 
    required_for: Sequence[str] = ()
) -> str | bytes | None:
    """Resolve a filesystem path and reject its absence when a consumer needs it.

    Args:
        results_path (object): String, bytes, or ``os.PathLike`` artifact root.
            None is accepted only when ``required_for`` is empty. This function
            does not create the path, resolve it absolutely, or decode byte paths.
        required_for (Sequence[str]): Enabled features requiring an artifact root.
            Default ``()`` permits None. Names are converted to text and included
            together in the missing-path error.

    Returns:
        str | bytes | None: ``os.fspath(results_path)`` for a supplied path, or
        None when no consumer requires a destination.

    Raises:
        TypeError: If a required path is None or the supplied object does not
            implement the filesystem-path protocol."""

    requirements = tuple(str(name) for name in required_for)
    # Permit no artifact root only when every active consumer can work without it.
    if results_path is None:
        # Explain all active consumers instead of failing later in os.path.join.
        if requirements:
            raise TypeError(
                "results_path is required for " + ", ".join(requirements) + "."
            )

        return None

    return os.fspath(results_path)


def _resolve_training_options(
    config: Config | None, 
    model: tf.keras.Model | dict[str, object], 
    kwargs: Mapping[str, object]
) -> dict[str, object]:
    """Combine typed or direct settings into the training orchestrator's options.

    Config mode reads the training, dataset, model, continual, and HPO sections;
    direct-mode keywords do not override those values. A restored standalone
    classifier is recognized from the bundle and saved weight paths so subsequent
    task heads can inherit it. Resolving options itself does not mutate the model
    or configuration.

    Args:
        config (Config | None): Typed settings, or None to use the direct keyword
            contract. Config defaults are those of its dataclass sections, which
            intentionally differ from some historical direct defaults.
        model (tf.keras.Model | dict[str, object]): Compiled model or continual
            bundle. Only bundles are inspected for ``classifier`` and
            ``generative_model`` when recovering a standalone classifier.
        kwargs (Mapping[str, object]): Direct options when config is None. Image
            switches ``show_images``/``report_every_epoch`` default True and
            ``save_gifs``/``save_weights`` default False. ``results_path`` defaults
            to ``"./files/results"`` and ``project_tag`` to ``""``. Early stopping uses
            ``patience=0``, ``monitor=None``, ``monitor_mode="auto"``.
            Plateau reduction uses ``reduce_lr_patience=0`` (disabled),
            ``reduce_lr_factor=0.5`` and ``min_learning_rate=1e-6``.
            ``ensemble_monitor=False`` optionally enables an epoch validation
            score using ``ensemble_accuracy_kwargs``. Logging uses
            ``tensorboard=False``, with optional ``tensorboard_run_name`` and
            ``tensorboard_path`` both defaulting to None. ``hpo`` and
            ``continually_learn_kwargs`` default to empty mappings.
            Dataset defaults are ``dataset_name="mnist"``,
            ``preprocess=None`` for diffusion, ``features_path=""``,
            ``onehot_labels=False``, ``validation_ratio=0.0``, and ``use_valset=True``.
            Runtime defaults are ``seed=None``, the current global ``dtype_policy``,
            and ``deterministic_ops=False``. Fit defaults are ``verbose=1``,
            ``epochs=20``, ``batch_size=128``, ``fit_method="fit"``, and empty
            ``fit_kwargs``. ``return_features``, ``max_train_samples``,
            ``max_val_samples``, ``shuffle_buffer``, and ``initial_classifier``
            default None; ``pad`` defaults 0. Optional
            ``classifier_kwargs["compile_args"]`` supplies classifier compile
            overrides, otherwise an empty mapping is used.

    Returns:
        dict[str, object]: Flat resolved options consumed by ``train_model``.
        Names such as ``tensorboard``, ``preprocess``, ``verbose``, and
        ``continually_learn_kwargs`` become ``use_tensorboard``,
        ``loader_preprocess``, ``training_verbose``, and ``continual_kwargs``.
        Continual dataset controls receive ``continual_`` prefixes. The continual
        and classifier compile mappings are detached; model/callback references
        and other returned values may still refer to caller-owned objects.

    Raises:
        ValueError: If the effective configured or direct seed is invalid.
    """

    # Preserve the established direct-mode defaults.
    if config is None:
        data_contract = _resolve_dataset_options(None, kwargs)
        direct_seed = None
        # Direct bundle training gives an explicit stream seed the same precedence as Config.
        if isinstance(model, dict):
            direct_seed = kwargs.get("continually_learn_kwargs", {}).get("seed")
        # An omitted stream seed inherits the ordinary direct experiment seed.
        if direct_seed is None:
            direct_seed = kwargs.get("seed")
        return {
            "show_images": kwargs.get("show_images", True), 
            "save_gifs": kwargs.get("save_gifs", False), 
            "results_path": kwargs.get("results_path", "./files/results"), 
            "project_tag": kwargs.get("project_tag", ""), 
            "report_every_epoch": kwargs.get("report_every_epoch", True), 
            "patience": kwargs.get("patience", 0), 
            "monitor": kwargs.get("monitor"), 
            "monitor_mode": kwargs.get("monitor_mode", "auto"), 
            "reduce_lr_patience": kwargs.get("reduce_lr_patience", 0), 
            "reduce_lr_factor": kwargs.get("reduce_lr_factor", 0.5), 
            "min_learning_rate": kwargs.get("min_learning_rate", 1e-6), 
            "ensemble_monitor": kwargs.get("ensemble_monitor", False), 
            "ensemble_accuracy_kwargs": dict(kwargs.get("ensemble_accuracy_kwargs") or {}), 
            "use_tensorboard": kwargs.get("tensorboard", False), 
            "tensorboard_run_name": kwargs.get("tensorboard_run_name"), 
            "tensorboard_path": kwargs.get("tensorboard_path"), 
            "hpo": kwargs.get("hpo", {}), 
            "continual_kwargs": deepcopy(data_contract["continual_kwargs"]), 
            "dataset_name": kwargs.get("dataset_name", "mnist"), 
            "loader_preprocess": data_contract["preprocess"], 
            "features_path": kwargs.get("features_path", ""), 
            "onehot_labels": data_contract["onehot_labels"], 
            "validation_ratio": kwargs.get("validation_ratio", 0.), 
            "use_valset": kwargs.get("use_valset", True), 
            "seed": effective_seed(seed=direct_seed), 
            "dtype_policy": kwargs.get(
                "dtype_policy", 
                tf.keras.mixed_precision.global_policy().name
            ), 
            "deterministic_ops": kwargs.get("deterministic_ops", False), 
            "training_verbose": kwargs.get("verbose", 1), 
            "epochs": kwargs.get("epochs", 20), 
            "batch_size": kwargs.get("batch_size", 128), 
            "continual_return_features": kwargs.get("return_features"), 
            "continual_max_train_samples": kwargs.get("max_train_samples"), 
            "continual_max_val_samples": kwargs.get("max_val_samples"), 
            "continual_shuffle_buffer": kwargs.get("shuffle_buffer"), 
            "continual_pad": kwargs.get("pad", 0), 
            "initial_classifier": kwargs.get("initial_classifier"), 
            "save_weights": kwargs.get("save_weights", False), 
            "classifier_compile_overrides": deepcopy(
                kwargs.get("classifier_kwargs", {}).get("compile_args", {})
            ), 
            "fit_method": kwargs.get("fit_method", "fit"), 
            "fit_kwargs": dict(kwargs.get("fit_kwargs", {}))
        }

    initial_classifier = None
    paired_classifier_path = config.hpo.get("classifier_weights_path")
    uses_replay_classifier = config.continually_learn.use_generative_model_classifier
    # Only continual model bundles can resume a standalone classifier from saved weights.
    resume_classifier = (
        model.get("generative_model") is None
        and config.model.weights_path is not None
        or paired_classifier_path is not None
        and not uses_replay_classifier
    ) if isinstance(model, dict) else False

    # Seed task heads from any restored standalone continual classifier.
    if resume_classifier:
        initial_classifier = model.get("classifier")

    return {
        "show_images": config.training.show_images, 
        "save_gifs": config.training.save_gifs, 
        "results_path": config.training.results_path, 
        "project_tag": config.training.project_tag, 
        "report_every_epoch": config.training.report_every_epoch, 
        "patience": config.training.patience, 
        "monitor": config.training.monitor, 
        "monitor_mode": config.training.monitor_mode, 
        "reduce_lr_patience": config.training.reduce_lr_patience, 
        "reduce_lr_factor": config.training.reduce_lr_factor, 
        "min_learning_rate": config.training.min_learning_rate, 
        "ensemble_monitor": config.training.ensemble_monitor, 
        "ensemble_accuracy_kwargs": dict(config.reporting.ensemble_accuracy_kwargs or {}), 
        "use_tensorboard": config.training.tensorboard, 
        "tensorboard_run_name": config.training.tensorboard_run_name, 
        "tensorboard_path": config.training.tensorboard_path, 
        "hpo": config.hpo, 
        "continual_kwargs": config.continually_learn.kwargs(), 
        "dataset_name": config.dataset.name, 
        "loader_preprocess": config.dataset.preprocess, 
        "features_path": config.dataset.features_path, 
        "onehot_labels": config.dataset.onehot_labels, 
        "validation_ratio": config.dataset.validation_ratio, 
        "use_valset": config.training.use_valset, 
        "seed": effective_seed(config), 
        "dtype_policy": config.training.dtype_policy, 
        "deterministic_ops": config.training.deterministic_ops, 
        "training_verbose": config.training.verbose, 
        "epochs": config.training.epochs, 
        "batch_size": config.dataset.batch_size, 
        "continual_return_features": config.dataset.return_features, 
        "continual_max_train_samples": config.dataset.max_train_samples, 
        "continual_max_val_samples": config.dataset.max_val_samples, 
        "continual_shuffle_buffer": config.dataset.shuffle_buffer, 
        "continual_pad": config.dataset.pad, 
        "initial_classifier": initial_classifier, 
        "save_weights": config.training.save_weights, 
        "classifier_compile_overrides": deepcopy(
            config.model.classifier_kwargs.get("compile_args", {})
        ), 
        "fit_method": config.training.fit_method, 
        "fit_kwargs": dict(config.training.fit_kwargs)
    }


def _resolve_reporting_options(
    config: Config | None, 
    kwargs: Mapping[str, object]
) -> dict[str, object]:
    """Resolve report controls from Config or the historical direct keyword API.

    Args:
        config (Config | None): Typed reporting/dataset/training settings. None
            selects direct mode; a supplied Config takes precedence over kwargs.
        kwargs (Mapping[str, object]): Direct report options. Defaults are
            ``results_path="./files/results"``, ``save_history_plot=False``,
            ``save_csv=False``, ``show_history_plot=True``,
            ``plot_without_20percent=True``, ``run_trainset_eval=True``,
            ``run_valset_eval=True``, ``evaluate_ensemble_accuracy=False``, and
            empty ``ensemble_accuracy_kwargs``. ``verbose`` defaults to
            ``training_verbose`` when supplied, otherwise True. Final sample
            defaults are ``dataset_name="mnist"``, ``save_final_images=False``,
            ``show_final_images=True``, ``final_images_steps=1000``,
            ``final_images_cfg_scale=3.0``, and ``save_final_gifs=False``.
            ``final_generation_modes=[]`` optionally replaces the single diffusion
            setting with named scale/steps/eta mappings. Their network defaults to
            ``final_generation_network_name=None`` (wrapper test network) and
            ``final_generation_add_null_label=True`` includes its CFG-null row.
            ``seed``/``task`` are optional inputs to ``effective_seed``; omitted
            seed behavior therefore follows the selected runtime task contract.

    Returns:
        dict[str, object]: Flat report options including the effective seed and a
        copied ensemble-options mapping. No directories, plots, evaluations, or
        model mutations are performed by this resolver.

    Raises:
        ValueError: If the effective configured or direct seed is invalid.
    """

    # Preserve the interactive defaults used by direct notebook calls.
    if config is None:
        return {
            "results_path": kwargs.get("results_path", "./files/results"), 
            "save_history_plot": kwargs.get("save_history_plot", False), 
            "save_csv": kwargs.get("save_csv", False), 
            "show_history_plot": kwargs.get("show_history_plot", True), 
            "plot_without_20percent": kwargs.get(
                "plot_without_20percent", True
            ), 
            "run_trainset_eval": kwargs.get("run_trainset_eval", True), 
            "verbose": kwargs.get(
                "verbose", kwargs.get("training_verbose", True)
            ), 
            "run_valset_eval": kwargs.get("run_valset_eval", True), 
            "evaluate_ensemble_accuracy": kwargs.get(
                "evaluate_ensemble_accuracy", False
            ), 
            "ensemble_accuracy_kwargs": dict(
                kwargs.get("ensemble_accuracy_kwargs") or {}
            ), 
            "dataset_name": kwargs.get("dataset_name", "mnist"), 
            "save_final_images": kwargs.get("save_final_images", False), 
            "show_final_images": kwargs.get("show_final_images", True), 
            "final_images_steps": kwargs.get("final_images_steps", 1_000), 
            "final_images_cfg_scale": kwargs.get(
                "final_images_cfg_scale", 3.0
            ), 
            "save_final_gifs": kwargs.get("save_final_gifs", False), 
            "final_generation_modes": deepcopy(kwargs.get("final_generation_modes") or []), 
            "final_generation_network_name": kwargs.get("final_generation_network_name"), 
            "final_generation_add_null_label": kwargs.get("final_generation_add_null_label", True), 
            "seed": effective_seed(
                task=kwargs.get("task"), 
                seed=kwargs.get("seed")
            )
        }

    return {
        "results_path": config.training.results_path, 
        "save_history_plot": config.reporting.save_history_plot, 
        "save_csv": config.reporting.save_csv, 
        "show_history_plot": config.reporting.show_history_plot, 
        "plot_without_20percent": config.reporting.plot_without_20percent, 
        "run_trainset_eval": config.reporting.run_trainset_eval, 
        "verbose": config.training.verbose, 
        "run_valset_eval": config.reporting.run_valset_eval, 
        "evaluate_ensemble_accuracy": (
            config.reporting.evaluate_ensemble_accuracy
        ), 
        "ensemble_accuracy_kwargs": dict(
            config.reporting.ensemble_accuracy_kwargs or {}
        ), 
        "dataset_name": config.dataset.name, 
        "save_final_images": config.reporting.save_final_images, 
        "show_final_images": config.reporting.show_final_images, 
        "final_images_steps": config.reporting.final_images_steps, 
        "final_images_cfg_scale": config.reporting.final_images_cfg_scale, 
        "save_final_gifs": config.reporting.save_final_gifs, 
        "final_generation_modes": deepcopy(config.reporting.final_generation_modes), 
        "final_generation_network_name": config.reporting.final_generation_network_name, 
        "final_generation_add_null_label": config.reporting.final_generation_add_null_label, 
        "seed": effective_seed(config)
    }


def _plain_metric_values(metrics: Mapping[str, object]) -> dict[str, object]:
    """Copy evaluation metrics, converting tensor/NumPy scalars to Python values.

    Keeping scalar cells numeric lets pandas write usable metric columns instead
    of TensorFlow object representations. Non-scalar values are left unchanged.

    Args:
        metrics (Mapping[str, object]): Named evaluation values, including eager
            tensors and NumPy scalar/array objects; the input mapping is not mutated.

    Returns:
        dict[str, object]: A shallow copy with scalar tensors/arrays unboxed through
        NumPy item(). Non-scalar values and other Python objects retain identity.

    Raises:
        None.
    """

    result = {}
    for name, value in metrics.items():
        # Materialize tensor/NumPy scalars while preserving structured metric values.
        if tf.is_tensor(value) or isinstance(value, (np.ndarray, np.generic)):
            array = np.asarray(value.numpy() if tf.is_tensor(value) else value)
            # Keep CSV metric cells numeric instead of serializing tensor representations.
            if array.ndim == 0:
                value = array.item()
        result[name] = value
    return result


@contextmanager
def _report_evaluation_random_streams(model: DiffusionModel, seed: int | None) -> Iterator[None]:
    """Use fixed report draw counters without consuming the caller's RNG state.

    SeedStream combines its configured base seed with a tracked draw counter.
    A deterministic counter offset gives seeded final reports their own draws
    without changing Python seeds or retracing cached TensorFlow functions.
    Equal model/report seeds and identical batching yield equal draws across raw/EMA
    branches and candidates, independently of their completed training epochs.
    Unseeded reports retain the existing advancing-stream behavior.

    Args:
        model (DiffusionModel): Wrapper exposing named checkpointed SeedStreams.
            Only these streams are reset; datasets and global RNGs are not modified.
        seed (int | None): Report seed used for deterministic per-stream counter
            offsets. None yields without resetting or restoring advancing streams.

    Yields:
        None: Evaluation may consume temporary draws. Seeded stream states are
        restored exactly on context exit, including when evaluation raises.

    Raises:
        ValueError: If seed is outside the supported interval. Exceptions from the context body propagate after seeded streams are restored.
    """

    streams = getattr(model, "_random_streams", {})
    saved = []
    try:
        # Seeded reporting temporarily isolates corruption draws from training state.
        if seed is not None and isinstance(streams, Mapping):
            for name, stream in streams.items():
                state = stream.state.numpy().copy()
                saved.append((stream, state))
                # PHILOX skip(1) advances the low counter by 256. Keep its key
                # intact: explicit model seeds are already fixed by the study.
                counter = derive_seed(seed, "report_evaluation", name)
                stream.state.assign([int(counter) << 8, 0, state[2]])
        yield
    finally:
        for stream, state in saved:
            stream.state.assign(state)


def _evaluate_diffusion(
    model: DiffusionModel, 
    dataset: tf.data.Dataset, 
    network_name: str, 
    evaluate_ensemble_accuracy: bool, 
    ensemble_accuracy_kwargs: Mapping[str, object], 
    verbose: int | bool
) -> dict[str, object]:
    """Evaluate one diffusion network branch and optionally its timestep ensemble.

    Args:
        model (DiffusionModel): Trained diffusion wrapper. V2 uses
            ``evaluate(eval_both=True)`` so generator and classifier phases are
            represented; other wrappers use ordinary dictionary-valued evaluation.
        dataset (tf.data.Dataset): Batched evaluation inputs in the wrapper's
            expected format. Classification ensembles additionally require labels.
        network_name (str): Explicit ``"raw"`` or ``"ema"`` branch forwarded to
            wrapper evaluation and overriding any branch in ensemble options.
        evaluate_ensemble_accuracy (bool): Whether to add a scalar ensemble result.
            It is acted on only for DiffusionClassifier-compatible wrappers.
        ensemble_accuracy_kwargs (Mapping[str, object]): Additional ensemble
            options, such as timestep count/chunking, weighting, head coefficients,
            and seed. Copied before the branch and default verbosity are inserted.
        verbose (int | bool): Keras evaluation verbosity. Its truth value is also
            the ensemble verbosity unless explicitly provided in its option mapping.

    Returns:
        dict[str, object]: Wrapper evaluation metrics, with ``ensemble_accuracy``
        added when requested and supported. V2 may prefix colliding phase metrics.
        Evaluation resets/updates model metric state and may select its test phase;
        the supplied options mapping is unchanged.

    Raises:
        ValueError: If the wrapper rejects a branch, dataset format, or ensemble
            setting. Errors from its evaluation methods propagate."""

    # Ask V2 wrappers to evaluate generator and classifier together.
    if isinstance(model, DiffusionClassifierV2):
        results = model.evaluate(
            eval_both=True, 
            x=dataset, 
            network_name=network_name, 
            verbose=verbose
        )
    # Use the standard wrapper evaluation path for other diffusion models.
    else:
        results = model.evaluate(
            dataset, 
            network_name=network_name, 
            return_dict=True, 
            verbose=verbose
        )

    # Add ensemble accuracy beside the ordinary evaluation metrics.
    if evaluate_ensemble_accuracy and isinstance(
        model, DiffusionClassifier
    ):
        selected_kwargs = dict(ensemble_accuracy_kwargs)
        # Report each evaluation against its selected network.
        selected_kwargs["network_name"] = network_name
        selected_kwargs.setdefault("verbose", bool(verbose))
        results["ensemble_accuracy"] = model.evaluate_ensemble_accuracy(
            dataset, **selected_kwargs
        )

    return _plain_metric_values(results)


def _plain_config_value(value: object) -> object:
    """Convert tracked configuration containers to ordinary serializable containers.

    Args:
        value (object): A Keras configuration value. Mappings are copied recursively;
            sets/frozensets and non-text Sequences become lists. Strings, bytes,
            bytearrays, and other leaf values are left unchanged.

    Returns:
        object: Converted container or unchanged leaf. This removes tracked Keras
        container wrappers but does not serialize arbitrary tensors/live models or
        guarantee that unsupported leaf objects are YAML-safe. Set iteration order
        is retained as encountered rather than canonically sorted.

    Raises:
        None.
    """

    # Convert TensorFlow dictionary wrappers and ordinary mappings alike.
    if isinstance(value, Mapping):
        return {
            key: _plain_config_value(item)
            for key, item in value.items()
        }

    # Give unordered constructor collections a plain YAML sequence form.
    if isinstance(value, (set, frozenset)):
        return [_plain_config_value(item) for item in value]

    # Convert TensorFlow list wrappers, tuples, and ordinary sequences.
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_plain_config_value(item) for item in value]

    return value


def _fit_control_callbacks(options: Mapping[str, object], valset: object, 
                           phase: str | None = None) -> list:
    """Build independent epoch controls, with generator-specific V2 monitoring.

    Ensemble evaluation precedes early stopping and plateau control, so both
    consume the same epoch's held-out score. V2 generator/classifier calls use
    separate callback instances and never share best-weight or patience state.

    Args:
        options (Mapping[str, object]): Resolved training options containing
            ensemble_monitor, ensemble_accuracy_kwargs, monitor/monitor_mode,
            patience, reduce_lr_patience/factor, min_learning_rate and verbosity.
            Zero patience disables the corresponding control.
        valset (object): Held-out dataset, or None for training-only monitor names.
        phase (str | None): 'generator' minimizes noise_loss/val_noise_loss;
            'discriminator' defaults to classifier accuracy; None uses ordinary
            loss monitoring. An explicit monitor overrides non-generator defaults.

    Returns:
        list[tf.keras.callbacks.Callback]: New callback instances in ensemble,
        early-stopping, then plateau order. The caller adds logging callbacks last.
        No model is fitted and no options or dataset are modified.

    Raises:
        KeyError: If options omits a required resolved callback setting.
        ValueError: If a callback rejects the requested monitor mode.
    """

    ensemble = bool(options["ensemble_monitor"]) and phase != "generator"
    # Generator-only phases minimize denoising error, which is their logged objective.
    if phase == "generator":
        monitor, mode = ("val_noise_loss" if valset is not None else "noise_loss"), "min"
    # Classifier and ordinary fits use the caller monitor or a phase-specific default.
    else:
        default_metric = "classifier_accuracy" if phase == "discriminator" else "loss"
        monitor = options["monitor"] or (
            "val_ensemble_accuracy" if ensemble else
            ("val_" if valset is not None else "") + default_metric
        )
        mode = options["monitor_mode"]
        # Resolve the direction for custom accuracy names before Keras sees them.
        if mode == "auto" and (phase == "discriminator" or ensemble):
            mode = "max" if "acc" in monitor or "auc" in monitor else "min"
    selected = []
    # Populate the ensemble score before stopping and plateau callbacks consume it.
    if ensemble:
        selected.append(ValidationEnsembleAccuracy(
            valset, **options["ensemble_accuracy_kwargs"]
        ))
    # Enable best-weight restoration only when early stopping is requested.
    if options["patience"] > 0:
        selected.append(callbacks.EarlyStopping(
            monitor=monitor, mode=mode, patience=options["patience"], 
            restore_best_weights=True
        ))
    # Add rate reduction only when a positive plateau patience is configured.
    if options["reduce_lr_patience"] > 0:
        selected.append(PlateauLearningRate(
            monitor=monitor, mode=mode, patience=options["reduce_lr_patience"], 
            factor=options["reduce_lr_factor"], 
            min_learning_rate=options["min_learning_rate"], 
            verbose=options["training_verbose"]
        ))
    return selected


class _RecordedHistory(dict):
    """Keep ordinary metric lists and their observed one-based epochs together.

    The mapping remains compatible with JSON and existing dict consumers. Its
    metric_epochs attribute survives in-memory reporting; converting to plain
    dict or JSON discards that metadata, so external sparse histories must also
    preserve/pass their coordinates explicitly.
    """

    def __init__(
        self, 
        history: Mapping[str, Sequence[float]], 
        metric_epochs: Mapping[str, Sequence[int]]
    ) -> None:
        """Copy metric mappings and epoch coordinates without copying metric values.

        Args:
            history (Mapping[str, Sequence[float]]): Ordered scalar metric series.
            metric_epochs (Mapping[str, Sequence[int]]): Actual one-based integer
                epochs, with one coordinate for every retained observation.

        Returns:
            None: Initialize a dict-compatible history and copied coordinate lists.

        Raises:
            None.
        """

        super().__init__(history)
        self.metric_epochs = {name: list(epochs) for name, epochs in metric_epochs.items()}


class _MetricEpochRecorder(callbacks.Callback):
    """Observe actual log occurrences across ordinary or progressive Keras fits."""

    def __init__(self) -> None:
        """Initialize an empty metric-to-observation-epoch mapping.

        The recorder deliberately does not clear this mapping on train begin, so
        successive progressive stages can retain their earlier observations.

        Returns:
            None: Creates metric_epochs as a new dict[str, list[int]].

        Raises:
            None.
        """

        super().__init__()
        self.metric_epochs: dict[str, list[int]] = {}

    def get_recovery_config(self) -> dict[str, int]:
        """Return the fixed schema identity used by strict callback recovery.

        Returns:
            dict[str, int]: A fresh {'metric_epoch_schema': 1} mapping. Observation
            coordinates belong to get_recovery_state, not constructor identity.

        Raises:
            None.
        """

        return {"metric_epoch_schema": 1}

    def get_recovery_state(self) -> dict[str, list[int]]:
        """Copy sparse observation coordinates for checkpoint continuation.

        Returns:
            dict[str, list[int]]: Metric names mapped to copied one-based epoch
            numbers, one per observation. Copying does not alter training state.

        Raises:
            None.
        """

        return {name: list(epochs) for name, epochs in self.metric_epochs.items()}

    def set_recovery_state(self, state: Mapping[str, Sequence[int]]) -> None:
        """Restore authenticated observation coordinates without changing model state.

        Args:
            state (Mapping[str, Sequence[int]]): Checkpointed metric names and
                one-based integer epochs previously emitted by this observer.

        Returns:
            None: Replace local lists with copies of the restored coordinate lists.

        Raises:
            None.
        """

        self.metric_epochs = {name: list(epochs) for name, epochs in state.items()}

    def on_epoch_end(self, epoch: int, logs: Mapping[str, object] | None = None) -> None:
        """Record each emitted metric at its actual Keras epoch plus one.

        Args:
            epoch (int): Zero-based Keras epoch; progressive fits use a shared cursor.
            logs (Mapping[str, object] | None): Final scalar logs after user callbacks,
                or None when this epoch emitted no metric values.
                Defaults to ``None``.

        Returns:
            None: Append coordinates without modifying logs or training state.

        Raises:
            None.
        """

        for name in logs or ():
            self.metric_epochs.setdefault(name, []).append(int(epoch) + 1)


def _fit_with_callback_cleanup(
    model: tf.keras.Model, 
    method_name: str = "fit", 
    teacher: bool = False, 
    teacher_name: TeacherName = "previous", 
    **fit_kwargs: object
) -> object:
    """Close TensorBoard writers after pruning/divergence/OOM, preserving the fit error.

    Keras does not invoke callback ``on_train_end`` when a fit raises. Only
    TensorBoard receives that cleanup hook here: restoring early-stopping
    weights or invoking unrelated successful-fit hooks would be misleading.
    V2's nested phase callbacks are included, with shared instances deduplicated.
    Successful fits retain Keras History objects and callback lifecycle. A final
    observer records each metric's actual epochs, including validation-only metrics
    and independent V2 phases, in a dict-compatible history mapping. Returned
    History.epoch coordinates take precedence for dense series, including scheduled
    block histories padded with NaN. Observer state participates in fit recovery.
    method_name selects the existing fit entry point; teacher delegates it through
    fit_teacher without changing the selected model's training protocol.

    Args:
        model (tf.keras.Model): Compiled model whose fit entry point is invoked.
        method_name (str): Existing fitting method, normally fit or fit_progressively.
            Defaults to ``'fit'``.
        teacher (bool): Route through fit_teacher(fit_method=method_name) when true.
            Defaults to ``False``.
        teacher_name (TeacherName): Previous, current, classifier, or noise training role.
            Defaults to ``'previous'``.
        **fit_kwargs (object): Fit arguments, including callbacks and optional V2
            gen_kwargs/clf_kwargs callback groups. Each callback list is copied before
            appending the epoch observer; caller-owned lists are unchanged.

    Returns:
        object: The invoked fitting method's return value. History.history or a
            direct history mapping gains a metric_epochs attribute after observed fits.

    Raises:
        TrialPerformancePruned: Re-raised after closing each owned TensorBoard writer once.
        TrainingDiverged: Re-raised after closing each owned TensorBoard writer once.
        tf.errors.ResourceExhaustedError: Re-raised with the same cleanup. Cleanup
            failures are exception notes; other fitting exceptions propagate normally.
        ValueError: A returned metric series has a different length from its
            recorded epoch coordinates.
    """

    phase_groups = [(key, fit_kwargs[key]) for key in ("gen_kwargs", "clf_kwargs")
                    if isinstance(fit_kwargs.get(key), Mapping)]
    recorders = []
    for key, options in phase_groups or [(None, fit_kwargs)]:
        recorder = _MetricEpochRecorder()
        group = dict(options)
        group["callbacks"] = list(group.get("callbacks") or ()) + [recorder]
        recorders.append(recorder)
        # Nested V2 phases require independent observers and callback containers.
        if key is not None:
            fit_kwargs[key] = group
        # Ordinary and progressive fits share a single chronological observer.
        else:
            fit_kwargs = group

    try:
        # Teacher training shares the same phase dispatch and callback cleanup.
        if teacher:
            fitted = model.fit_teacher(
                fit_method=method_name, teacher_name=teacher_name, **fit_kwargs
            )
        # Ordinary fitting dispatches directly to the selected public method.
        else:
            fitted = getattr(model, method_name)(**fit_kwargs)
    except (TrialPerformancePruned, TrainingDiverged, tf.errors.ResourceExhaustedError) as error:
        closed: set[int] = set()
        for group in (fit_kwargs, fit_kwargs.get("gen_kwargs"), fit_kwargs.get("clf_kwargs")):
            # Skip absent phase dictionaries while collecting failed-fit callbacks.
            if not isinstance(group, Mapping):
                continue
            for callback in group.get("callbacks") or ():
                # Close each TensorBoard writer once and leave unrelated callbacks untouched.
                if not isinstance(callback, callbacks.TensorBoard) or id(callback) in closed:
                    continue
                closed.add(id(callback))
                try:
                    callback.on_train_end()
                except Exception as cleanup_error:
                    # Retain diagnostics without masking the original failure or
                    # preventing cleanup of another phase's event writer.
                    error.add_note(f"TensorBoard cleanup failed: {cleanup_error!r}")
        raise

    metric_maps = [recorder.metric_epochs for recorder in recorders]
    values = getattr(fitted, "history", fitted)
    # Custom methods and mocked fits without actual epoch events retain their return identity.
    if not isinstance(values, Mapping) or not any(metric_maps):
        return fitted
    owner = model.get_teacher_model(teacher_name) if teacher else model
    epochs = owner.merge_result_dicts(metric_maps) if phase_groups else metric_maps[0]
    coordinates = {name: epochs[name] for name in values if name in epochs}
    returned_epochs = getattr(fitted, "epoch", ())
    # A returned History owns its dense axis, including scheduled blocks with NaN padding.
    # Such blocks restart local Keras epochs, so the producer's merged axis takes precedence.
    if returned_epochs:
        full_axis = [int(epoch) + 1 for epoch in returned_epochs]
        for name, series in values.items():
            # Sparse series still use actual callback occurrences rather than a length-derived cadence.
            if len(series) == len(full_axis):
                coordinates[name] = list(full_axis)
    # A callback/history disagreement cannot safely label exported observations.
    if any(len(coordinates.get(name, ())) != len(series) for name, series in values.items()):
        raise ValueError("Recorded metric epochs disagree with returned fit history.")
    recorded = _RecordedHistory(values, coordinates)
    # Keras History identity is retained while its mapping carries the observation metadata.
    if hasattr(fitted, "history"):
        fitted.history = recorded
        return fitted
    return recorded


def train_model(
    config: Config | None = None, 
    model: tf.keras.Model | dict[str, object] | None = None, 
    trainset: tf.data.Dataset | Callable[..., object] | None = None, 
    valset: tf.data.Dataset | None = None, 
    save_config_: bool = True, 
    extra_callbacks: Sequence[tf.keras.callbacks.Callback] | None = None, 
    _run_state: dict[str, object] | None = None, 
    on_task_accuracy: Callable[[int, float], None] | None = None, 
    **kwargs: object
) -> dict[str, list[float]]:
    """Train a supplied model or continual bundle and persist the requested artifacts.

    Ordinary Keras models use ``fit``. V2 uses generator/classifier phases;
    progressive V2 training applies its curriculum to the generator and retains a
    separate ordinary classifier phase. Direct-mode custom methods are also
    routed, including array adaptation for VAE ``train``. Continual bundles save a
    classifier template, materialize a task schedule, and delegate replay/KD and
    task training to the learner before updating the bundle with final models and
    ``continual_details``.

    Early stopping and opt-in plateau control use the active V2 phase's metrics
    and TensorBoard directory. Combined fits have separate callback state for
    both phases; standalone fits create only the selected phase's controls.
    The generator monitors noise loss while the classifier uses the requested
    monitor. The cosine virtual
    clock requires optimizer.plateau_jump and does not alter actual iterations.
    An HPO pruning exchange adds an epoch callback after logging and caller
    callbacks. A pruned trial closes its TensorBoard writers and propagates the
    stop before final weight saving or downstream reporting/evaluation.

    Configured external-classifier recovery keeps one immutable initial template
    beside the task checkpoints. Its HDF5 metadata records the model, optimizer,
    and effective runtime settings; the learner authenticates the complete file.
    Resume reuses that template even when input configs and run outputs move.
    Older factory checkpoints without this template must use their original
    artifact through the lower-level learner API instead of recreating it.

    Args:
        config (Config | None): Typed settings. Default None selects direct mode.
            A supplied Config is updated with its concrete artifact directory,
            realized schedule, and, when weights are saved, reconstruction topology
            and weight paths. Typed fit methods are ``fit``/``fit_progressively``.
        model (tf.keras.Model | dict[str, object] | None): Compiled training target.
            Default None is a signature placeholder; this function does not build
            the model. Continual bundles provide ``classifier_name``, ``classifier``,
            and their optional ``generative_model`` as produced by ``get_model``.
        trainset (tf.data.Dataset | Callable[..., object] | None): Batched training
            data, or the continual loader callable for a bundle. Default None;
            usable training input must be supplied for the chosen model method.
        valset (tf.data.Dataset | None): Optional batched validation data. Default
            None disables ordinary validation; continual splits come from the loader.
        save_config_ (bool): Save input/resolved YAML for Config runs. Default True.
            Saving dynamic or progressive diffusion weights can force this True so
            their grown topology remains reconstructable. Direct mode has no YAML.
        extra_callbacks (Sequence[tf.keras.callbacks.Callback] | None): Extra
            callbacks appended to standard logging callbacks and forwarded to task
            phases. Default None adds none. Callback objects are reused, not cloned.
        _run_state (dict[str, object] | None): Internal mutable output holder.
            Default None. When supplied, receives the concrete ``results_path``
            so direct ``main`` calls can report into the same run directory.
        on_task_accuracy (Callable[[int, float], None] | None): Optional observer
            of the learned task count and mean validation accuracy in [0, 1]
            before the continual learner applies its configured threshold.
        **kwargs (object): Direct-mode settings described by
            ``_resolve_training_options``, including epochs/batching, runtime seed,
            callbacks/logging, artifact switches, ``fit_method``/``fit_kwargs``, and
            ``continually_learn_kwargs``. Config mode reads its typed fields instead.
            Direct ``fit_method="train"`` adapts unweighted VAE datasets into arrays.
            Weighted datasets require ``fit_method="fit"``. Reserved
            orchestration arguments cannot be duplicated in typed ``fit_kwargs``.

    Returns:
        history (dict[str, list[float]]): Epoch histories for ordinary training, merged phase
        histories for V2, or task trajectories for continual training:
        ``continual_accuracy``, optional ``continual_ensemble_accuracy``, and
        ``task_val_accuracy``. Continual validation values use the selected matrix
        row means; when no matrix exists, available validation history keys provide
        the fallback. Missing observations remain NaN. Ordinary/progressive fit mappings
        retain actual per-metric epochs in a metric_epochs attribute for reporting;
        plain-dict/JSON conversion does not preserve that attribute. The model is trained in place.

    Raises:
        TypeError: If an enabled file consumer has no result path, or dynamic
            diffusion weight saving lacks the Config needed to reconstruct it.
            Also raised when configured external recovery contains model or
            optimizer declarations that cannot be serialized as JSON.
        ValueError: If typed fit controls conflict, progressive training lacks
            stages/a diffusion target, a resume schedule differs, or VAE array
            adaptation receives an empty or sample-weighted dataset. Also raised
            when a resumed external classifier changes its initial model,
            optimizer, or runtime declaration, or lacks that declaration.
        FileExistsError: If a new immutable input-config artifact would overwrite
            an existing file, or a new checkpoint root already has a template.
        FileNotFoundError: If configured external-classifier resume cannot find
            the original immutable template beside its task checkpoints.
        TrialPerformancePruned: The HPO coordinator rejects the current validation
            trajectory; completed epoch logs remain available in TensorBoard.
        OSError: If template, configuration, logging, or weight artifacts cannot
            be written. Model/dataset/learner errors otherwise propagate."""

    training_options = _resolve_training_options(config, model, kwargs)
    show_images = training_options["show_images"]
    save_gifs = training_options["save_gifs"]
    results_path = training_options["results_path"]
    project_tag = training_options["project_tag"]
    report_every_epoch = training_options["report_every_epoch"]
    patience = training_options["patience"]
    monitor = training_options["monitor"]
    monitor_mode = training_options["monitor_mode"]
    use_tensorboard = training_options["use_tensorboard"]
    tensorboard_run_name = training_options["tensorboard_run_name"]
    tensorboard_path = training_options["tensorboard_path"]
    hpo = training_options["hpo"]
    continual_kwargs = training_options["continual_kwargs"]
    dataset_name = training_options["dataset_name"]
    loader_preprocess = training_options["loader_preprocess"]
    features_path = training_options["features_path"]
    onehot_labels = training_options["onehot_labels"]
    validation_ratio = training_options["validation_ratio"]
    use_valset = training_options["use_valset"]
    seed = training_options["seed"]
    dtype_policy = training_options["dtype_policy"]
    deterministic_ops = training_options["deterministic_ops"]
    training_verbose = training_options["training_verbose"]
    epochs = training_options["epochs"]
    batch_size = training_options["batch_size"]
    continual_return_features = training_options[
        "continual_return_features"
    ]
    continual_max_train_samples = training_options[
        "continual_max_train_samples"
    ]
    continual_max_val_samples = training_options[
        "continual_max_val_samples"
    ]
    continual_shuffle_buffer = training_options["continual_shuffle_buffer"]
    continual_pad = training_options["continual_pad"]
    initial_classifier = training_options["initial_classifier"]
    save_weights = training_options["save_weights"]
    classifier_compile_overrides = training_options[
        "classifier_compile_overrides"
    ]
    fit_method = training_options["fit_method"]
    fit_kwargs = training_options["fit_kwargs"]
    is_continual = isinstance(model, dict)
    teacher_fit = fit_method == "fit_teacher"
    teacher_name = "previous"
    fit_owner = model
    # The inner selector uses the same ordinary/progressive dispatch as student fitting.
    if teacher_fit:
        fit_kwargs = dict(fit_kwargs)
        fit_method = fit_kwargs.pop("fit_method", "fit")
        teacher_name = fit_kwargs.pop("teacher_name", "previous")
        # Teacher fitting requires a diffusion wrapper with its explicit opt-in enabled.
        if is_continual or not isinstance(model, DiffusionModel):
            raise ValueError("fit_teacher requires a diffusion wrapper.")
        # A teacher can have a different topology; student artifact settings cannot save it.
        if save_weights:
            raise ValueError("fit_teacher requires save_weights=False; save the teacher explicitly.")
        fit_owner = model.get_teacher_model(teacher_name)

    # Ordinary training must not save untouched weights after an empty fit budget.
    if not is_continual and fit_method == "fit":
        effective_epochs = fit_kwargs.get("epochs", epochs)
        # Direct fit overrides also participate in the actual epoch count.
        if isinstance(effective_epochs, (bool, np.bool_)) or not isinstance(
            effective_epochs, (int, np.integer)
        ) or effective_epochs <= 0:
            raise ValueError("Ordinary training epochs must be a positive integer.")

    # Apply stricter selector and fit-ownership checks to typed configurations.
    if config is not None:
        # Restrict the typed selector to the two documented training methods.
        if fit_method not in ("fit", "fit_progressively"):
            raise ValueError(
                "training.fit_method must be 'fit' or 'fit_progressively'."
            )

        reserved_fit_keys = {
            "x", "y", "epochs", "initial_epoch", 
            "validation_data", "callbacks", "verbose"
        }
        # Assemble the existing progressive API from its typed config fields.
        if fit_method == "fit_progressively":
            # Require an explicit curriculum instead of inventing hidden stages.
            if config.training.stage_tasks is None:
                raise ValueError(
                    "training.stage_tasks is required when "
                    "fit_method='fit_progressively'."
                )

            reserved_fit_keys.update(_PROGRESSIVE_FIT_KEYS)

        conflicting_fit_keys = sorted(reserved_fit_keys.intersection(fit_kwargs))
        # Keep orchestration-owned arguments out of the free-form fit mapping.
        if conflicting_fit_keys:
            raise ValueError(
                "training.fit_kwargs contains reserved keys: "
                + str(conflicting_fit_keys)
            )

        # Materialize progressive controls only for the progressive method.
        if fit_method == "fit_progressively":
            fit_kwargs = {
                "stage_tasks": config.training.stage_tasks, 
                "stages_num": config.training.stages_num, 
                "stages_verbose": config.training.stages_verbose, 
                "stage_epochs": config.training.stage_epochs, 
                "final_epochs": config.training.final_epochs, 
                "timestep_boundaries": config.training.timestep_boundaries, 
                "timestep_clustering_type": (
                    config.training.timestep_clustering_type
                ), 
                "resolutions": config.training.resolutions, 
                "depths": config.training.depths, 
                "pacing_type": config.training.pacing_type, 
                "earlystopping_type": config.training.earlystopping_type, 
                "monitor": config.training.progressive_monitor, 
                "patience": config.training.progressive_patience, 
                "min_delta": config.training.min_delta, 
                "stopper_mode": config.training.stopper_mode, 
                **fit_kwargs
            }

    progressive_fit = fit_method.endswith("progressively")
    # Fractional or negative epoch counts would silently change the control schedule.
    if isinstance(training_options["reduce_lr_patience"], (bool, np.bool_)) or not isinstance(
        training_options["reduce_lr_patience"], (int, np.integer)
    ) or training_options["reduce_lr_patience"] < 0:
        raise ValueError("reduce_lr_patience must be a nonnegative integer.")
    controlled_fit = training_options["reduce_lr_patience"] > 0 or training_options["ensemble_monitor"]
    # These epoch controls do not implement continual or progressive phase semantics.
    if controlled_fit and (is_continual or progressive_fit):
        raise ValueError("Epoch plateau/ensemble controls require ordinary non-continual fit.")
    # An ensemble stopping signal requires held-out labels and a classifier head.
    if training_options["ensemble_monitor"] and (
        valset is None or not isinstance(fit_owner, DiffusionClassifier)
    ):
        raise ValueError("ensemble_monitor requires a diffusion classifier and validation data.")
    # V2 phase metrics differ even when early stopping is the only enabled control.
    phase_callbacks_enabled = (
        isinstance(fit_owner, DiffusionClassifierV2) and fit_method != "fit_joint" and not is_continual
        and not progressive_fit and (controlled_fit or patience > 0)
    )
    primary_phase = (
        "discriminator" if fit_method == "fit_discriminator" else "generator"
    ) if phase_callbacks_enabled else None
    # Only a combined fit owns two independent sets of phase callbacks.
    separate_phase_callbacks = phase_callbacks_enabled and fit_method == "fit"

    # Continual bundles checkpoint their generator; ordinary runs checkpoint the supplied
    # model.
    checkpoint_model = model.get("generative_model") \
        if is_continual else fit_owner
    # Reject unsupported progressive targets before callbacks or files exist.
    if progressive_fit and not isinstance(checkpoint_model, DiffusionModel):
        raise ValueError(
            "Progressive fitting requires a DiffusionModel wrapper."
        )
    # Reject unsupported future growth before any epoch or artifact reservation.
    if progressive_fit:
        validate_progressive_classifier_growth(checkpoint_model, fit_kwargs)

    dynamic_diffusion_checkpoint = save_weights and isinstance(
        checkpoint_model, DiffusionModel
    ) and getattr(
        checkpoint_model.network, "dynamic_num_classes", False
    )
    # Never write dynamic diffusion weights without their reconstruction state.
    if dynamic_diffusion_checkpoint and config is None:
        raise TypeError(
            "Dynamic diffusion weight saving requires a Config so its "
            "num_classes and seen_classes can be saved."
        )
    # A reconstructable dynamic checkpoint always includes its paired YAML.
    if dynamic_diffusion_checkpoint:
        save_config_ = True
    # Persist the final serializable topology beside progressive weights.
    if save_weights and progressive_fit and config is not None:
        save_config_ = True

    result_path_consumers = []
    # The callback needs a save destination when images are not displayed.
    if not show_images:
        result_path_consumers.append("training without interactive image display")
    # GIFs are always file artifacts.
    if save_gifs:
        result_path_consumers.append("training GIF saving")
    # Final weights are written beneath the callback's concrete result path.
    if save_weights:
        result_path_consumers.append("weight saving")
    # Typed config snapshots are written beneath the result path.
    if save_config_ and config is not None:
        result_path_consumers.append("configuration saving")
    # Continual bundles always persist their classifier template.
    if is_continual:
        result_path_consumers.append("continual training")
    # An explicit TensorBoard root is independent of the result directory.
    if use_tensorboard and tensorboard_path is None:
        result_path_consumers.append("default TensorBoard logging")
    results_path = _normalize_results_path(results_path, result_path_consumers)

    base_callbacks = [
        LrLogger(), 
        callbacks.ProgbarLogger()
    ]
    callbacks_list = list(base_callbacks)
    classifier_callbacks = [LrLogger(), callbacks.ProgbarLogger()] if separate_phase_callbacks else None
    # Create independent controls for each enabled ordinary training phase.
    if controlled_fit or phase_callbacks_enabled:
        callbacks_list = _fit_control_callbacks(
            training_options, valset, primary_phase
        ) + callbacks_list
        # Classifier controls monitor classifier scores independently of generator progress.
        if separate_phase_callbacks:
            classifier_callbacks = _fit_control_callbacks(
                training_options, valset, "discriminator"
            ) + classifier_callbacks
    forwarded_callbacks = []
    generative_forwarded_callbacks = []

    image_callback = ImageGenerator(
        show_images=show_images, 
        save_gifs=save_gifs, 
        results_path=results_path, 
        project_tag=project_tag, 
        verbose=bool(training_verbose), 
        seed=seed
    )
    # Sample diffusion trajectories only for compatible wrappers.
    if isinstance(checkpoint_model, DiffusionModel) and \
    report_every_epoch and not checkpoint_model.swap_noise_image:
        # Continual bundles use this callback only during their compatible
        # replay-model phase, never during standalone classifier fitting.
        if is_continual:
            generative_forwarded_callbacks.append(image_callback)
        # Ordinary diffusion training uses the single shared callback list.
        else:
            callbacks_list.append(image_callback)

    # Add ordinary early stopping outside continual bundle training.
    if not is_continual and patience > 0 and not progressive_fit \
    and not controlled_fit and not phase_callbacks_enabled:
        # Default to validation loss when validation exists and training loss otherwise.
        callbacks_list.append(callbacks.EarlyStopping(
            monitor=monitor or ("val_loss" if valset is not None else "loss"), 
            mode=monitor_mode, 
            patience=patience, 
            restore_best_weights=True
        ))

    # Publish the callback's concrete timestamped results directory.
    if _run_state is not None:
        _run_state["results_path"] = image_callback.results_path
    # Configured callers retain the established in-place path update.
    if config is not None:
        config.training.results_path = image_callback.results_path

    # Each fit phase records its own nonfinite loss evidence.
    if hpo.get("prune_nonfinite_losses", False) and not is_continual:
        from common.callbacks.nonfinite_loss import NonFiniteLossGuard


        callbacks_list.append(NonFiniteLossGuard(
            phase=primary_phase, 
            evidence_dir=image_callback.results_path
        ))
        # Record classifier divergence under its own phase and evidence filename.
        if separate_phase_callbacks:
            classifier_callbacks.append(NonFiniteLossGuard(
                phase="discriminator", evidence_dir=image_callback.results_path
            ))

    # Give configured continual runs a stable task-checkpoint root before the
    # initial resolved config is written. A resumed run continues the same
    # immutable checkpoint sequence unless an explicit new root was supplied.
    if is_continual and continual_kwargs.get("save_task_checkpoints", False) \
    and continual_kwargs.get("checkpoint_dir") is None:
        resume_path = continual_kwargs.get("resume_from")
        # Continue the checkpoint sequence selected by the caller.
        if resume_path is not None:
            resolved_checkpoint_dir = str(
                find_latest_task_checkpoint(resume_path).parent
            )
        # Start a new checkpoint sequence inside the result directory.
        else:
            resolved_checkpoint_dir = os.path.join(
                image_callback.results_path, 
                "checkpoints"
            )
        continual_kwargs["checkpoint_dir"] = resolved_checkpoint_dir
        # Persist the resolved recovery root in typed configurations.
        if config is not None:
            config.continually_learn.checkpoint_dir = (
                resolved_checkpoint_dir
            )

    # Configure TensorBoard metrics and hyperparameter metadata when requested.
    if use_tensorboard:
        tensorboard_name = tensorboard_run_name or "run"
        tensorboard_root = tensorboard_path or os.path.join(
            image_callback.results_path, 
            "tensorboard"
        )
        tensorboard_path = os.path.join(
            tensorboard_root, 
            project_tag or "run"
        )

        tensorboard_callback = callbacks.TensorBoard(
            log_dir=os.path.join(tensorboard_path, primary_phase) if primary_phase is not None else tensorboard_path, 
            histogram_freq=0, 
            write_graph=False
        )
        callbacks_list.append(tensorboard_callback)
        forwarded_callbacks.append(tensorboard_callback)
        # Keep classifier event streams separate from generator epoch counters.
        if separate_phase_callbacks:
            classifier_callbacks.append(callbacks.TensorBoard(
                log_dir=os.path.join(tensorboard_path, "discriminator"), 
                histogram_freq=0, write_graph=False
            ))

        writer = tf.summary.create_file_writer(
            tensorboard_path, 
            filename_suffix="." + tensorboard_name
        )
        try:
            with writer.as_default():
                tf.summary.text(
                    "hyperparameters", 
                    json.dumps(hpo.get("params", {}), sort_keys=True), 
                    step=0
                )
            writer.flush()
        finally:
            # Release the event writer before task-level writers are created.
            writer.close()

    # Append caller-provided callbacks after the shared defaults.
    if extra_callbacks is not None:
        extra_callbacks = list(extra_callbacks)
        callbacks_list += extra_callbacks
        # Explicit caller callbacks are forwarded to both requested phases.
        if separate_phase_callbacks:
            classifier_callbacks += extra_callbacks
        forwarded_callbacks += extra_callbacks

    # Report after logging and consume the runtime-only channel before saving configs.
    if hpo.get("pruning_exchange") is not None:
        from common.hpo.callbacks.hpo_pruning import EpochPruningCallback


        callbacks_list.append(EpochPruningCallback(
            hpo.pop("pruning_exchange"), evidence_dir=image_callback.results_path
        ))

    # Write the resolved configuration before training when requested.
    if save_config_ and config is not None:
        config_path = os.path.join(
            image_callback.results_path, 
            "config.yaml"
        )
        declared_input_path = config.hpo.get("input_config_path")

        # Ordinary runs retain one pre-training config that final artifact-path
        # rewrites cannot invalidate as a task-checkpoint recovery input. HPO
        # already supplies its own immutable per-trial input config.
        if declared_input_path is None:
            input_config_path = os.path.join(
                image_callback.results_path, 
                "input_config.yaml"
            )
            config.hpo["input_config_path"] = input_config_path
            # A timestamped result directory should be fresh; refuse to replace
            # a purported immutable recovery specification if it is not.
            if os.path.exists(input_config_path):
                raise FileExistsError(
                    f"Immutable input config already exists: {input_config_path}"
                )

            save_config(config, input_config_path)

        save_config(config, config_path)

    fit_call_kwargs = {
        "x": trainset, 
        "validation_data": valset, 
        "callbacks": callbacks_list, 
        "verbose": training_verbose, 
        **fit_kwargs
    }
    standard_fit_kwargs = {
        "epochs": epochs, 
        **fit_call_kwargs
    }

    # Delegate continual bundles to the incremental-learning workflow.
    if is_continual:
        classifier_name = model["classifier_name"]
        template_path = os.path.join(
            image_callback.results_path, 
            classifier_name + "-template.h5"
        )
        resume_path = continual_kwargs.get("resume_from")
        external_checkpoint = config is not None and not continual_kwargs.get(
            "use_generative_model_classifier", False
        ) and (continual_kwargs.get("save_task_checkpoints", False) or resume_path is not None)

        # Keep the exact initial external artifact independent of per-run paths.
        if external_checkpoint:
            template_root = str(find_latest_task_checkpoint(resume_path).parent) \
                if resume_path is not None else continual_kwargs["checkpoint_dir"]
            template_path = os.path.join(template_root, "classifier-template.h5")
            declaration = json.dumps({
                "model": asdict(config.model), 
                "optimizer": asdict(config.optimizer), 
                "runtime": {"seed": seed, "dtype_policy": dtype_policy, 
                            "deterministic_ops": deterministic_ops}
            }, sort_keys=True)

            # Reuse authenticated bytes; never serialize a newly named graph on resume.
            if resume_path is not None:
                # An older or incomplete run cannot be reconstructed by guessing a template.
                if not os.path.isfile(template_path):
                    raise FileNotFoundError(
                        "External-classifier resume requires its original "
                        "classifier-template.h5 beside the task checkpoints."
                    )
                with h5py.File(template_path, "r") as artifact:
                    saved_declaration = artifact.attrs.get("continual_factory_config")
                # The declaration is inside the existing byte-authenticated artifact.
                if saved_declaration != declaration:
                    raise ValueError(
                        "External-classifier template model, optimizer, or runtime "
                        "declaration is missing or differs from the current Config."
                    )
                destination_root = continual_kwargs.get("checkpoint_dir")
                # A new checkpoint sequence must retain the same initial artifact.
                if continual_kwargs.get("save_task_checkpoints", False) and destination_root is not None:
                    destination = os.path.join(destination_root, "classifier-template.h5")
                    # Reject a conflicting destination instead of changing its identity.
                    if os.path.exists(destination) and _artifact_recovery_descriptor(
                        template_path
                    ) != _artifact_recovery_descriptor(destination):
                        raise FileExistsError(
                            f"Conflicting immutable classifier template: {destination}"
                        )
                    # Copy the original bytes only when starting in a fresh location.
                    if not os.path.exists(destination):
                        os.makedirs(destination_root, exist_ok=True)
                        shutil.copyfile(template_path, destination)
            # Publish the initial artifact once, before any task can be committed.
            else:
                # Refuse to overwrite a previous run's initial identity.
                if os.path.exists(template_path):
                    raise FileExistsError(
                        f"Immutable classifier template already exists: {template_path}"
                    )
                os.makedirs(template_root, exist_ok=True)
                model["classifier"].save(template_path)
                with h5py.File(template_path, "a") as artifact:
                    artifact.attrs["continual_factory_config"] = declaration
        # Ordinary and attached-head runs retain their existing template behavior.
        else:
            model["classifier"].save(template_path)

        continual_kwargs = deepcopy(continual_kwargs)
        save_replay_csv = config.reporting.save_csv if config is not None else kwargs.get("save_csv", False)
        # An explicit replay destination takes precedence over the shared run directory.
        if save_replay_csv and continual_kwargs.get("replay_metrics_csv_path") is None:
            continual_kwargs["replay_metrics_csv_path"] = os.path.join(image_callback.results_path, "replay_metrics.csv")
        # The worker owns this live observer separately from the serializable training configuration.
        if on_task_accuracy is not None:
            continual_kwargs["on_task_accuracy"] = on_task_accuracy
        # The task loop runs optional TMCL phases before evaluation and checkpointing.
        if config is not None and config.semantic_consolidation.enabled:
            continual_kwargs["semantic_consolidation"] = asdict(config.semantic_consolidation)
        # The successor's bank request must match the ordinary training settings resolved here.
        if config is not None and config.hpo.get("search_profile") == "mnist_two_task_prefix":
            from common.hpo.mnist_joint_prefix import prefix_request, saved_prefix_request


            request = config.hpo["joint_prefix"]
            # A previously sealed campaign must authenticate the same capture under its original source identity.
            if "captured_campaign" in request:
                checked = saved_prefix_request(config, request["captured_campaign"], config.hpo["backbone"])
            else:  # New captures and same-source loads derive their identity from the current worker.
                checked = prefix_request(config, request["path"], request["mode"], request.get("legacy_directory"))
            # A mismatched request would resume from another ordinary fit.
            if request != checked:
                raise ValueError("The task-one prefix request differs from the resolved ordinary configuration.")
            continual_kwargs["joint_prefix"] = checked
        # Place each semantic fit beneath the same run as its ordinary training events.
        if use_tensorboard and (continual_kwargs.get("semantic_consolidation") or {}).get("enabled"):
            continual_kwargs["semantic_tensorboard_path"] = os.path.join(tensorboard_path, "semantic")
        # main resolves serialized artifacts before constructing the student bundle.
        continual_kwargs.pop("specialist_teacher_descriptors", None)
        # Explicit HPO cohorts remain paired when confirmation model seeds differ.
        if config is not None and "continual_dataset_seed" in config.hpo:
            continual_kwargs["dataset_seed"] = effective_seed(seed=config.hpo["continual_dataset_seed"])
        dataset_class_num, _, _ = get_dataset_spec(dataset_name)
        configured_class_num = continual_kwargs.pop("class_num", None)
        task_size = continual_kwargs.pop("task_size", 1)
        class_order_mode = continual_kwargs.pop("class_order_mode", "fixed")
        task_order_mode = continual_kwargs.pop("task_order_mode", "fixed")
        schedule_seed = seed
        resume_path = continual_kwargs.get("resume_from")

        # Reuse the authoritative materialized schedule on configured resume.
        if resume_path is not None:
            recovered_schedule = load_task_checkpoint(resume_path)
            class_order = list(recovered_schedule.class_order)
            task_groups = [
                list(group) for group in recovered_schedule.task_groups
            ]
            # Keep a configured class count compatible with the saved schedule.
            if configured_class_num is not None \
            and int(configured_class_num) != len(class_order):
                raise ValueError(
                    "Configured class_num differs from the checkpoint schedule."
                )

            requested_order = continual_kwargs.get("class_order")

            # Compare explicit order only when stochastic modes cannot alter it.
            if requested_order is not None and class_order_mode == "fixed" and \
            task_order_mode == "fixed" and list(requested_order) != class_order:
                raise ValueError(
                    "Configured class_order differs from the checkpoint schedule."
                )

            requested_groups = continual_kwargs.get("task_groups")

            # Compare explicit groups when whole-task order remains fixed.
            if requested_groups is not None and task_order_mode == "fixed" \
            and [list(group) for group in requested_groups] != task_groups:
                raise ValueError(
                    "Configured task_groups differ from the checkpoint schedule."
                )

            # Prevent a foreign checkpoint from exceeding dataset vocabulary.
            if len(class_order) > dataset_class_num:
                raise ValueError(
                    "Checkpoint schedule exceeds the selected dataset classes."
                )
        # Resolve stochastic/fixed scheduling normally for a new experiment.
        else:
            class_order, task_groups = resolve_continual_schedule(
                configured_class_num, 
                continual_kwargs.get("class_order"), 
                continual_kwargs.get("task_groups"), 
                available_class_num=dataset_class_num, 
                task_size=task_size, 
                class_order_mode=class_order_mode, 
                task_order_mode=task_order_mode, 
                seed=schedule_seed
            )

        class_num = len(class_order)
        # Forward one canonical schedule to the lower-level continual loop.
        continual_kwargs["class_order"] = class_order
        continual_kwargs["task_groups"] = task_groups
        # The schedule is already materialized above. Prevent the lower-level
        # API from randomizing it again or rejecting explicit groups under a
        # stale stochastic mode; the original request remains in metadata.
        continual_kwargs["class_order_mode"] = "fixed"
        continual_kwargs["task_order_mode"] = "fixed"
        # Materialize stochastic schedules in the final typed configuration.
        if config is not None:
            config.hpo.setdefault("schedule_request", {
                "task_size": task_size, 
                "class_order_mode": class_order_mode, 
                "task_order_mode": task_order_mode, 
                "seed": schedule_seed
            })
            # The final saved config is independently reproducible: it carries
            # the realized stochastic schedule rather than relying on a future
            # Python shuffle implementation.
            config.continually_learn.class_num = class_num
            config.continually_learn.class_order = list(class_order)
            config.continually_learn.task_groups = [
                list(group) for group in task_groups
            ]
            config.continually_learn.class_order_mode = "fixed"
            config.continually_learn.task_order_mode = "fixed"

        generative_kwargs = continual_kwargs.pop(
            "generative_model_kwargs", {}
        )
        use_buffer = continual_kwargs.get("use_buffer", False)
        baseline_name = str(continual_kwargs.get("baseline") or "").lower()
        no_generator_baselines = {"sequential", "cumulative", "reservoir_er"}
        omit_generative_model = use_buffer or (
            baseline_name in no_generator_baselines
        )
        use_loaded_opt = continual_kwargs.pop("use_loaded_opt", True)
        continual_kwargs.pop("return_details", None)

        for factory_owned_key in (
            "load_dataset_fn", 
            "load_dataset_fn_kwargs", 
            "tuned_model_path", 
            "batch_size", 
            "epochs", 
            "generative_model", 
            "callbacks_list", 
            "verbose", 
            "show_network_summary", 
            "return_features", 
            "max_train_samples", 
            "max_val_samples", 
            "shuffle_buffer", 
            "pad", 
            "initial_classifier", 
            "callback_patience", 
            "callback_monitor", 
            "callback_monitor_mode", 
            "fit_method", 
            "fit_kwargs", 
            "seed"
        ):
            continual_kwargs.pop(factory_owned_key, None)

        # Choose categorical loss for one-hot targets and sparse categorical loss for integer
        # IDs.
        classifier_compile_args = {
            "loss": "categorical_crossentropy" if onehot_labels else
                    "sparse_categorical_crossentropy", 
            "metrics": ["accuracy"], 
            **classifier_compile_overrides
        }
        continual_kwargs.setdefault(
            "compile_args", 
            classifier_compile_args
        )
        continual_kwargs.setdefault(
            "use_valset", 
            use_valset
        )

        loader_kwargs = {
            "preprocess": loader_preprocess, 
            "onehot_labels": onehot_labels, 
            "validation_ratio": validation_ratio, 
            "features_path": features_path, 
            "seed": effective_seed(seed=config.hpo.get("continual_dataset_seed", seed)) \
                    if config is not None else seed
        }

        from common.learner import _run_continual_tasks


        # Omit the generator for buffer/classifier-only controls; pass the bundle's generator
        # otherwise.
        details = _run_continual_tasks(
            class_num=class_num, 
            load_dataset_fn=trainset, 
            load_dataset_fn_kwargs=loader_kwargs, 
            tuned_model_path=template_path, 
            use_loaded_opt=use_loaded_opt, 
            batch_size=batch_size, 
            epochs=epochs, 
            generative_model=None if omit_generative_model \
                            else model["generative_model"], 
            generative_model_kwargs=generative_kwargs, 
            callbacks_list=forwarded_callbacks, 
            generative_callbacks_list=generative_forwarded_callbacks, 
            return_details=True, 
            return_features=continual_return_features, 
            max_train_samples=continual_max_train_samples, 
            max_val_samples=continual_max_val_samples, 
            shuffle_buffer=continual_shuffle_buffer, 
            pad=continual_pad, 
            dtype_policy=dtype_policy, 
            deterministic_ops=deterministic_ops, 
            initial_classifier=initial_classifier, 
            callback_patience=patience, 
            callback_monitor=monitor, 
            callback_monitor_mode=monitor_mode, 
            fit_method=fit_method, 
            fit_kwargs=fit_kwargs, 
            show_network_summary=(
                config.model.show_network_summary if config is not None
                else kwargs.get("show_network_summary", True)
            ), 
            verbose=training_verbose, 
            seed=seed, 
            **continual_kwargs
        )

        model["classifier"] = details["model"]
        model["generative_model"] = details["generative_model"]
        model["continual_details"] = details
        # Export task/class/phase metrics after all task fits have completed.
        if use_tensorboard:
            write_continual_tensorboard_summaries(
                details, 
                tensorboard_path
            )

        history = {"continual_accuracy": details["accuracies"]}
        # Preserve optional ensemble scores beside ordinary continual accuracy.
        if details["ensemble_accuracies"]:
            history["continual_ensemble_accuracy"] = details[
                "ensemble_accuracies"
            ]

        # Use the ensemble validation matrix when selected and the ordinary matrix otherwise.
        selected_validation_matrix = (
            details.get("validation_ensemble_accuracy_matrix", [])
            if details.get("use_ensemble_accuracy", False)
            else details.get("validation_accuracy_matrix", [])
        )
        final_val_accuracy = [
            observed_mean(np.asarray(row)[:index + 1])
            for index, row in enumerate(selected_validation_matrix)
        ]

        # Fall back to task histories when no validation matrix is available.
        if not final_val_accuracy:
            # For each task, take the first available validation-accuracy history metric.
            final_val_accuracy = [
                next((
                    task_history[name][-1]
                    for name in (
                        "val_total_accuracy", 
                        "val_classifier_accuracy", 
                        "val_cls_token_accuracy", 
                        "val_avg_pooling_accuracy", 
                        "val_accuracy"
                    )
                    if task_history.get(name)
                ), np.nan)
                for task_history in details["histories"]
            ]

        history["task_val_accuracy"] = final_val_accuracy
    # Train V2's generator progressively, then retain its ordinary classifier
    # phase so the configured selector mirrors the existing combined fit.
    elif fit_method == "fit_progressively" and isinstance(
        fit_owner, DiffusionClassifierV2
    ):
        discriminator_kwargs = dict(fit_kwargs)

        # Remove curriculum-only values before the ordinary discriminator fit.
        for name in _PROGRESSIVE_FIT_KEYS:
            discriminator_kwargs.pop(name, None)

        generator_history = _fit_with_callback_cleanup(
            model, method_name="fit_generator_progressively", teacher=teacher_fit, teacher_name=teacher_name, 
            **fit_call_kwargs
        ).history
        discriminator_history = _fit_with_callback_cleanup(
            model, method_name="fit_discriminator", teacher=teacher_fit, teacher_name=teacher_name, 
            x=trainset, 
            epochs=epochs, 
            validation_data=valset, 
            callbacks=callbacks_list, 
            verbose=training_verbose, 
            **discriminator_kwargs
        ).history
        history = fit_owner.merge_result_dicts(
            (generator_history, discriminator_history), 
            ("generator", "discriminator")
        )
        phase_epochs = [getattr(item, "metric_epochs", {})
                        for item in (generator_history, discriminator_history)]
        # Preserve independent observed epoch axes when combining progressive V2 phases.
        if any(phase_epochs):
            history = _RecordedHistory(history, fit_owner.merge_result_dicts(phase_epochs))
    # Invoke a caller-selected training method when it is not standard fit.
    elif fit_method != "fit":
        method = getattr(fit_owner, fit_method)

        # Adapt shared arguments to the project's custom train API.
        if fit_method == "train":
            method_kwargs = {
                "epochs": epochs, 
                "validation_data": valset, 
                "callbacks_list": callbacks_list, 
                "verbose": training_verbose, 
                **fit_kwargs
            }
            method_input = trainset
            # VAE train calls need explicit batching and runtime seed arguments.
            if isinstance(model, VariationalAutoencoder):
                method_kwargs.setdefault("batch_size", batch_size)
                method_kwargs.setdefault("seed", seed)
                # Forward a caller-selected VAE shuffle buffer when one was supplied.
                if continual_shuffle_buffer is not None:
                    method_kwargs.setdefault(
                        "shuffle_buffer", continual_shuffle_buffer
                    )
            # The VAE resampling API operates on rows, while orchestration
            # supplies an already-batched dataset. Materialize those finite
            # batches once so ``train_num`` still samples individual examples.
            if isinstance(model, VariationalAutoencoder) and isinstance(
                trainset, tf.data.Dataset
            ):
                _, _, sample_weight_spec = tf.keras.utils.unpack_x_y_sample_weight(
                    trainset.element_spec
                )
                # The array-only VAE train API cannot preserve dataset row weights.
                if sample_weight_spec is not None:
                    raise ValueError(
                        "Weighted VAE datasets require fit_method='fit'; "
                        "fit_method='train' only accepts unweighted rows."
                    )
                batches = [
                    tf.keras.utils.unpack_x_y_sample_weight(batch)
                    for batch in trainset.as_numpy_iterator()
                ]
                # An empty dataset cannot supply the arrays required by the VAE train API.
                if not batches:
                    raise ValueError("Training dataset must contain at least one batch.")

                method_input = np.concatenate([
                    np.asarray(batch_x) for batch_x, _, _ in batches
                ], axis=0)
                # Conditioned VAEs need dataset labels when explicit y was not supplied.
                if model.conditioned and "y" not in method_kwargs:
                    labels = [batch_y for _, batch_y, _ in batches]
                    # Concatenate complete batch labels; keep y absent if any batch lacks
                    # labels.
                    method_kwargs["y"] = None if any(
                        label is None for label in labels
                    ) else np.concatenate(labels, axis=0)

            trained = method(
                method_input, 
                **method_kwargs
            )
        # Progressive methods own their stage and final epoch budgets.
        elif progressive_fit:
            trained = _fit_with_callback_cleanup(
                model, method_name=fit_method, teacher=teacher_fit, teacher_name=teacher_name, **fit_call_kwargs
            )
        # Adapt shared arguments to other Keras-like training methods.
        else:
            trained = _fit_with_callback_cleanup(
                model, method_name=fit_method, teacher=teacher_fit, teacher_name=teacher_name, **standard_fit_kwargs
            )

        history = getattr(trained, "history", trained)
    # Train V2 generator and classifier phases with separate fit mappings.
    elif isinstance(fit_owner, DiffusionClassifierV2):
        classifier_fit_kwargs = dict(standard_fit_kwargs)
        # Override shared callbacks with the classifier phase controls when separated.
        if separate_phase_callbacks:
            classifier_fit_kwargs["callbacks"] = classifier_callbacks
        history = _fit_with_callback_cleanup(
            model, teacher=teacher_fit, teacher_name=teacher_name, 
            gen_kwargs=standard_fit_kwargs, 
            clf_kwargs=classifier_fit_kwargs
        )
    # Use ordinary Keras fit for remaining model families.
    else:
        history = _fit_with_callback_cleanup(model, teacher=teacher_fit, teacher_name=teacher_name, **standard_fit_kwargs).history

    # Persist final trained weights when requested.
    if save_weights:
        weights_name = "model.weights.h5"
        weights_path = os.path.join(
            image_callback.results_path, 
            weights_name
        )

        # Inspect the continual generator for topology changes; ordinary runs inspect the
        # model itself.
        checkpoint_model = model.get("generative_model") \
            if is_continual else fit_owner
        # Store the final progressive network topology before saving weights.
        if progressive_fit and config is not None and isinstance(
            checkpoint_model, DiffusionModel
        ):
            network_config = dict(_plain_config_value(
                checkpoint_model.network.get_config()
            ))
            # An unnamed configured network defaults to DiTClassifier with a classifier, or
            # DiffusionTransformer without one.
            configured_model_name = str(
                config.model.name or (
                    "dit_classifier" if config.model.with_classifier
                    else "diffusion_transformer"
                )
            ).lower()

            # Give a named model an exact constructor mapping on reload.
            if config.model.name is not None:
                config.model.kwargs = network_config
            # Update only supported fields on the compact typed model section.
            else:
                raw_config = getattr(config.model, configured_model_name)
                for name in raw_config.__dataclass_fields__:
                    # Copy constructor values represented by the typed section.
                    if name in network_config:
                        setattr(
                            raw_config, 
                            name, 
                            deepcopy(network_config[name])
                        )

        # Store the topology and label map required to reload dynamic weights.
        if dynamic_diffusion_checkpoint:
            current_num_classes = checkpoint_model.network.num_classes or None
            # Resolve an unnamed dynamic network to the classifier or generator DiT
            # configuration section.
            configured_model_name = str(
                config.model.name or (
                    "dit_classifier" if config.model.with_classifier
                    else "diffusion_transformer"
                )
            ).lower()

            # Update the same raw-model source that get_model will read.
            if config.model.name is not None and config.model.kwargs:
                raw_config = config.model.kwargs
                raw_config["num_classes"] = current_num_classes
                decoder_config = raw_config.get("decoder_kwargs")
                # Keep an explicitly configured composite decoder aligned.
                if isinstance(decoder_config, dict):
                    decoder_config["num_classes"] = current_num_classes
            # Otherwise update the selected typed raw-model section.
            else:
                raw_config = getattr(config.model, configured_model_name)
                raw_config.num_classes = current_num_classes
                decoder_config = getattr(raw_config, "decoder_kwargs", None)
                # Keep an explicitly configured composite decoder aligned.
                if isinstance(decoder_config, dict):
                    decoder_config["num_classes"] = current_num_classes

            saved_seen_classes = dict(checkpoint_model.seen_classes)
            # Update a generic wrapper mapping only when it already has precedence.
            if config.model.name is not None and config.model.wrapper_kwargs:
                config.model.wrapper_kwargs["seen_classes"] = saved_seen_classes
            # Otherwise update the typed section matching the actual wrapper.
            else:
                # Save wrapper metadata in the matching V2, V1 classifier, or generator-only
                # config section.
                wrapper_section_name = "diffusion_classifier_v2" \
                    if isinstance(checkpoint_model, DiffusionClassifierV2) \
                    else "diffusion_classifier" \
                    if isinstance(checkpoint_model, DiffusionClassifier) \
                    else "diffusion_model"
                getattr(
                    config.model, wrapper_section_name
                ).seen_classes = saved_seen_classes

        # Save continual classifier and optional replay-model weights separately.
        if is_continual:
            model["classifier"].save_weights(weights_path)
            replay_weights_name = "replay-model.weights.h5"
            replay_weights_path = os.path.join(
                image_callback.results_path, 
                replay_weights_name
            )

            # Persist replay-model weights when generative replay was used.
            if model["generative_model"] is not None:
                model["generative_model"].save_weights(replay_weights_path)
                # Record both continual artifact paths in configuration metadata.
                if config is not None:
                    config.model.weights_path = replay_weights_path
                    config.hpo["classifier_weights_path"] = weights_path
            # Record classifier weights when no replay model exists.
            elif config is not None:
                config.model.weights_path = weights_path
        # Save a standalone model's weights directly.
        else:
            model.save_weights(weights_path)
            # Record the standalone model's weight path.
            if config is not None:
                config.model.weights_path = weights_path

    # Rewrite configuration after training to include resolved artifact paths.
    if save_config_ and config is not None:
        save_config(config, config_path)

    return history


def _report_generation_modes(
    model: DiffusionModel, 
    modes: Sequence[Mapping[str, object]], 
    network_name: str | None, 
    add_null_label: bool, 
    results_path: str | os.PathLike[str] | None, 
    show_images: bool, 
    save_images: bool, 
    save_gifs: bool, 
    seed: int | None, 
    verbose: bool = False
) -> None:
    """Render named sampler comparisons, sharing each mode's PNG/GIF samples.

    Omitted steps/eta resolve against the trained wrapper, exactly as sample().
    Seeded modes temporarily restart only the sampling stream and restore its
    state even on failure. Repeated reports therefore produce the same samples
    without consuming the model's future sampling or training draws.

    Args:
        model (DiffusionModel): Trained denoising wrapper with a sample method.
        modes (Sequence[Mapping[str, object]]): Ordered mappings with unique safe
            name, finite scale, and optional steps/eta. None steps/eta use wrapper
            defaults; unknown keys and unsupported sampling ranges fail in preflight.
        network_name (str | None): raw/ema; None selects model.test_network_name.
            An unavailable EMA resolves to raw and both names appear in the manifest.
        add_null_label (bool): Include the CFG null row when supported by the network.
        results_path (str | os.PathLike[str] | None): Existing artifact directory;
            may be None only when both saving switches are false.
        show_images (bool): Display the final image grid for each mode.
        save_images (bool): Save one PNG per mode and a JSON mode manifest.
        save_gifs (bool): Request both trajectories and save one GIF per mode.
        seed (int | None): Derive a seed from each mode name. Seeded sampling resets
            then restores the sampling counter; None retains advancing behavior.
        verbose (bool): Forward sampling and GIF-writing progress output.
            Defaults to ``False``.

    Returns:
        None: May display or write images/animations and final-generation-modes.json.
        PNG and GIF outputs share exactly one generated batch per mode.

    Raises:
        TypeError: The mode sequence or null-label flag has the wrong type.
        ValueError: A name, network, key, or sampler setting is invalid.
        OSError: A requested artifact cannot be written.
    """

    # A sequence of mappings makes each sampler mode independently reproducible.
    if not isinstance(modes, (list, tuple)):
        raise TypeError("final_generation_modes must be a list of mode mappings.")
    requested_network = model.test_network_name if network_name is None else network_name
    # Reject misspelled network branches before sampling or artifact creation.
    if requested_network not in ("raw", "ema"):
        raise ValueError("final_generation_network_name must be raw, ema, or None.")
    # The wrapper falls back to raw when EMA is unavailable; record the actual branch.
    selected_network = "raw" if requested_network == "ema" and not model.use_ema else requested_network
    network = model.get_network(selected_network)
    # Require an explicit flag so textual values cannot silently enable null rows.
    if not isinstance(add_null_label, bool):
        raise TypeError("final_generation_add_null_label must be boolean.")
    names, resolved = set(), []
    for entry in modes:
        # Reject unknown mode fields instead of silently ignoring sampler settings.
        if not isinstance(entry, Mapping) or set(entry) - {"name", "steps", "scale", "eta"}:
            raise ValueError("Generation modes accept only name, steps, scale, and eta.")
        name = entry.get("name")
        # Keep user mode names safe and unambiguous in artifact filenames.
        if not isinstance(name, str) or not name or len(name) > 80 or not name.isascii() or not all(
            char.isalnum() or char in "-_" for char in name
        ):
            raise ValueError("Generation mode names must use 1-80 ASCII letters, digits, '-' or '_'.")
        # Prevent later modes from overwriting an earlier mode with the same name.
        if name in names:
            raise ValueError("Generation mode names must be unique.")
        names.add(name)
        steps = model.test_steps if entry.get("steps") is None else entry["steps"]
        eta = model.test_eta if entry.get("eta") is None else entry["eta"]
        scale = entry.get("scale")
        # Preflight all timestep grids before any mode generates files.
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or not 2 <= steps <= model.timesteps:
            raise ValueError(f"Generation mode {name!r} steps must be in [2, {model.timesteps}].")
        # Nonfinite guidance would contaminate every generated image.
        if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, (int, float, np.number)) or not np.isfinite(scale):
            raise ValueError(f"Generation mode {name!r} requires a finite scale.")
        # Keep the stochastic variance coefficient in the sampler-supported interval.
        if isinstance(eta, (bool, np.bool_)) or not isinstance(eta, (int, float, np.number)) or not np.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError(f"Generation mode {name!r} eta must be in [0, 1].")
        resolved.append({"name": name, "steps": int(steps), "scale": float(scale), "eta": float(eta)})

    manifest = []
    stream = getattr(model, "_random_streams", {}).get("sampling")
    has_null = bool(add_null_label and network.use_cfg)
    for mode in resolved:
        # Identify which requested comparison owns the upcoming reverse steps.
        if verbose:
            print(f"Generating final images for mode {mode['name']} on {selected_network}", flush=True)
        mode_seed = derive_seed(seed, "final_report", "generation_mode", mode["name"])
        sampling_kwargs = {
            "network_name": selected_network, 
            "add_null_label": add_null_label, 
            "steps": mode["steps"], "scale": mode["scale"], "eta": mode["eta"], 
            "seed": mode_seed, "verbose": bool(verbose)
        }
        # Request both trajectories only when an animation will consume them.
        if save_gifs:
            sampling_kwargs.update(return_x_ts=True, return_x0s=True)
        saved_state = stream.state.numpy().copy() if stream is not None and mode_seed is not None else None
        try:
            # Restart seeded mode sampling without changing the saved base seed.
            if saved_state is not None:
                stream.state.assign([0, 0, saved_state[2]])
            generated = model.sample(**sampling_kwargs)
        finally:
            # Restore future sampling draws even when generation raises.
            if saved_state is not None:
                stream.state.assign(saved_state)
        # Unpack the final image and both trajectories returned for GIF output.
        if save_gifs:
            imgs, frames1, frames2 = generated
            frames1 = [model.preprocess(frame, "min-max") for frame in frames1]
            frames2 = [model.preprocess(frame, "min-max") for frame in frames2]
        # The image-only sampler returns a single tensor.
        else:
            imgs = generated
        imgs = model.preprocess(imgs, "min-max")
        basename = (
            f"final-{mode['name']}_network-{selected_network}_steps-{mode['steps']}"
            f"_scale-{mode['scale']:g}_eta-{mode['eta']:g}"
        )
        image_name = basename + ".png" if save_images else None
        gif_name = basename + ".gif" if save_gifs else None
        # Render the generated image batch when either display or saving is enabled.
        if show_images or save_images:
            plot_images(
                imgs, has_null_label=has_null, show_images=show_images, 
                save_path=os.path.join(results_path, image_name) if save_images else None
            )
        # Build the animation from the same generation used for the still image.
        if save_gifs:
            create_gif(os.path.join(results_path, gif_name), frames1, frames2, verbose=verbose)
        manifest.append({**mode, "network_name": selected_network, 
                         "requested_network_name": requested_network, 
                         "add_null_label": has_null, "seed": mode_seed, 
                         "sample_count": int(np.shape(imgs)[0]), 
                         "image": image_name, "gif": gif_name})
        # Do not retain one mode's potentially long trajectories while sampling the next.
        del generated, imgs
        # Release large trajectory tensors before generating the next mode.
        if save_gifs:
            del frames1, frames2
    # Persist resolved sampler settings beside the generated image artifacts.
    if save_images or save_gifs:
        with open(os.path.join(results_path, "final-generation-modes.json"), "w", encoding="utf-8") as stream_file:
            json.dump(manifest, stream_file, indent=2, sort_keys=True, allow_nan=False)


def _report_final_visuals(
    model: tf.keras.Model | None, 
    dataset_name: str, 
    results_path: str | os.PathLike[str] | None, 
    show_final_images: bool, 
    save_final_images: bool, 
    save_final_gifs: bool, 
    final_images_steps: int, 
    final_images_cfg_scale: float, 
    seed: int | None, 
    final_generation_modes: Sequence[Mapping[str, object]] | None = None, 
    final_generation_network_name: str | None = None, 
    final_generation_add_null_label: bool = True, 
    verbose: bool = False
) -> None:
    """Generate requested final VAE images or diffusion images/trajectories.

    Unsupported/non-generative models and fully disabled output switches return
    without sampling. VAE output supports images: conditional models use their
    seen classes and unconditional models use the dataset class count. Flat VAE
    samples are reshaped/displayed only when their width matches the dataset image
    shape. Diffusion output can request final images and/or GIF trajectories using
    the wrapper's configured test network. Derived seeds isolate final sampling
    from other report streams.

    Args:
        model (tf.keras.Model | None): Trained VAE or diffusion wrapper. None and
            other model families are no-ops rather than errors.
        dataset_name (str): Dataset identifier used to obtain VAE image shape and
            unconditional sample count.
        results_path (str | os.PathLike[str] | None): Existing artifact directory.
            None is permitted for display-only output; file saving requires a path.
        show_final_images (bool): Display the final image grid when available.
        save_final_images (bool): Write the final image grid beneath results_path.
        save_final_gifs (bool): Save diffusion x_t/x0 sampling trajectories as a GIF.
            VAEs do not produce trajectories, so this flag alone performs no VAE work.
        final_images_steps (int): Reverse diffusion sampling steps. Ignored by VAEs;
            validity against the trained horizon is enforced by the wrapper.
        final_images_cfg_scale (float): Diffusion classifier-free guidance scale,
            also encoded in output filenames. Ignored by VAEs.
        seed (int | None): Master report seed used to derive separate VAE/diffusion
            final-sampling seeds. None supplies no new seed override, leaving the
            model's generation method to use its own configured seed behavior.
        final_generation_modes (Sequence[Mapping[str, object]] | None): Optional
            named steps/scale/eta modes. None or empty preserves legacy reporting.
            Defaults to ``None``.
        final_generation_network_name (str | None): Named modes' raw/EMA branch;
            None uses the wrapper's test network.
            Defaults to ``None``.
        final_generation_add_null_label (bool): Include the CFG-null row in named
            modes alongside all real classes. Defaults to True.
        verbose (bool): Print generation progress for final samples and saved GIFs.
            Defaults to ``False``.

    Returns:
        None: May sample the model, display plots, and write PNG/GIF files. Existing
        output names follow plotting/GIF writer behavior; no metric values are returned.

    Raises:
        TypeError: If file output is enabled without a filesystem path.
        ValueError: If diffusion GIFs are requested for ``swap_noise_image=True``
            or a dataset/sampling option is invalid.
        OSError: If a requested image or GIF cannot be written.
    """

    # Ordinary classifiers have no sample-generation reporting protocol.
    if not isinstance(model, (VariationalAutoencoder, DiffusionModel)):
        return
    # Avoid any sampling work when no compatible output was requested.
    if not any((show_final_images, save_final_images, save_final_gifs)):
        return

    # VAEs produce final samples but no iterative denoising GIF trajectory.
    if isinstance(model, VariationalAutoencoder):
        # Ignore a GIF-only request because a VAE has no denoising trajectory.
        if not (show_final_images or save_final_images):
            return

        # Require a result directory for saved VAE images; display-only images need no path.
        results_path = _normalize_results_path(
            results_path, 
            tuple(["final image saving"]) if save_final_images else ()
        )

        final_seed = derive_seed(seed, "final_report", "vae_generation")
        class_num, image_shape, _ = get_dataset_spec(dataset_name)
        # VAE images are generated in a single decoder pass.
        if verbose:
            print("Generating final VAE images", flush=True)
        # Generate one example for each known conditional class.
        if model.conditioned:
            classes = model.seen_classes or list(range(model.class_num or 0))
            imgs, _ = model.sample(
                labels=classes, 
                samples_per_label=1, 
                seed=final_seed
            )
        # Generate one unconditional example per dataset class.
        else:
            imgs = model.sample(
                samples_per_label=class_num, 
                seed=final_seed
            )

        imgs = np.asarray(imgs)
        expected_width = int(np.prod(image_shape))
        # Plot only flattened samples compatible with the configured dataset.
        if imgs.ndim == 2 and len(imgs) > 0 and imgs.shape[-1] == expected_width:
            imgs = imgs.reshape((-1, *image_shape))
            # Choose a VAE image file only when saving is enabled; display-only output has no
            # path.
            imgs_save_path = os.path.join(
                results_path, 
                "final-images.png"
            ) if save_final_images else None
            plot_images(
                imgs, 
                show_images=show_final_images, 
                save_path=imgs_save_path
            )

        return

    # Swapped-noise wrappers cannot expose intermediate denoising frames.
    if save_final_gifs and model.swap_noise_image:
        raise ValueError(
            "Final GIF trajectories are unavailable when swap_noise_image=True."
        )

    diffusion_file_outputs = []
    # PNG output requires a destination independently of GIF output.
    if save_final_images:
        diffusion_file_outputs.append("final image saving")
    # A denoising animation is likewise a file-only output.
    if save_final_gifs:
        diffusion_file_outputs.append("final GIF saving")
    results_path = _normalize_results_path(results_path, diffusion_file_outputs)

    # Named sampler comparisons replace the single legacy final-image request.
    if final_generation_modes:
        # Swapped-noise generation has no compatible reverse-diffusion mode contract.
        if model.swap_noise_image:
            raise ValueError("Named diffusion generation modes require a denoising sampler.")
        _report_generation_modes(
            model, final_generation_modes, final_generation_network_name, 
            final_generation_add_null_label, results_path, 
            show_final_images, save_final_images, save_final_gifs, seed, verbose
        )
        return

    final_seed = derive_seed(seed, "final_report", "diffusion_sampling")
    # Identify the raw or EMA source of the final image batch.
    if verbose:
        print(f"Generating final images on {model.test_network_name}", flush=True)

    # Sample and save the full denoising trajectory when GIF output is enabled.
    if save_final_gifs:
        imgs, frames1, frames2 = model.sample(
            network_name=model.test_network_name, 
            scale=final_images_cfg_scale, 
            steps=final_images_steps, 
            return_x_ts=True, 
            return_x0s=True, 
            verbose=verbose, 
            seed=final_seed
        )
        create_gif(
            os.path.join(
                results_path, 
                f"final-gifs_steps-{final_images_steps}"
                f"_scale-{final_images_cfg_scale:.1f}.gif"
            ), 
            [model.preprocess(frame, "min-max") for frame in frames1], 
            [model.preprocess(frame, "min-max") for frame in frames2], 
            verbose=verbose
        )
    # Sample only final images when a trajectory is unnecessary.
    else:
        imgs = model.sample(
            network_name=model.test_network_name, 
            scale=final_images_cfg_scale, 
            steps=final_images_steps, 
            verbose=verbose, 
            seed=final_seed
        )

    # Plotting consumes unit-range pixels, independently of model coordinates.
    imgs = model.preprocess(imgs, "min-max")
    # Choose a diffusion image file only for enabled image saving.
    imgs_save_path = os.path.join(
        results_path, 
        f"final-images_steps-{final_images_steps}"
        f"_scale-{final_images_cfg_scale:.1f}.png"
    ) if save_final_images else None

    # Render final samples only when display or PNG output was requested.
    if show_final_images or save_final_images:
        plot_images(
            imgs, 
            show_images=show_final_images, 
            save_path=imgs_save_path
        )


def _report_history_epochs(
    config: Config | None, 
    history: Mapping[str, Sequence[float]], 
    model: object, 
    kwargs: Mapping[str, object], 
    explicit: Mapping[str, Sequence[int]] | None
) -> Mapping[str, Sequence[int]] | None:
    """Use observed fit epochs or derive cadence for a known ordinary single fit.

    Args:
        config (Config | None): Typed training settings, or None for direct kwargs.
        history (Mapping[str, Sequence[float]]): Recorded numeric metric sequences;
            orchestration histories also carry observed metric_epochs metadata.
        model (object): Reported model; continual bundles and V2 merged fits are excluded
            from schedule inference, except explicitly selected V2 generator/discriminator
            single-phase fits.
        kwargs (Mapping[str, object]): Direct fit_method and fit_kwargs when config is None.
        explicit (Mapping[str, Sequence[int]] | None): Caller-supplied epoch coordinates,
            which override derived coordinates for the corresponding metric.

    Returns:
        Mapping[str, Sequence[int]] | None: Per-metric one-based integer coordinates.
            Dense ordinary training starts after initial_epoch; validation follows Keras
            integer/list validation_freq. Observed metadata covers merged/progressive
            fits; otherwise these require explicit coordinates. Validation-only metrics
            can use the common training axis only when all training axes agree.

    Raises:
        ValueError: If a claimed ordinary validation cadence/cursor is invalid or its
            scheduled observation count disagrees with the recorded validation values.
    """

    observed = getattr(history, "metric_epochs", None)
    # Actual callback observations identify each phase/stage independently of fit configuration.
    if observed is not None:
        return {**observed, **({} if explicit is None else explicit)}

    fit_method = config.training.fit_method if config is not None else kwargs.get("fit_method", "fit")
    options = dict(config.training.fit_kwargs if config is not None else kwargs.get("fit_kwargs", {}))
    # Teacher delegation retains the selected inner fit method's epoch semantics.
    if fit_method == "fit_teacher":
        fit_method = options.get("fit_method", "fit")
    single_v2_phase = isinstance(model, DiffusionClassifierV2) and fit_method in (
        "fit_generator", "fit_discriminator", "fit_joint"
    )
    # Merged, staged, custom and continual histories do not establish one Keras epoch axis.
    if (isinstance(model, dict) or (isinstance(model, DiffusionClassifierV2) and not single_v2_phase)
            or (fit_method != "fit" and not single_v2_phase)):
        return explicit
    supplied = {} if explicit is None else dict(explicit)
    initial_epoch = options.get("initial_epoch", 0)
    # A fractional cursor would silently relabel the actual training observations.
    if isinstance(initial_epoch, (bool, np.bool_)) or not isinstance(initial_epoch, (int, np.integer)) or initial_epoch < 0:
        raise ValueError("History initial_epoch must be a nonnegative integer.")
    frequency = options.get("validation_freq", 1)
    # Match the ordinary Keras integer or explicit-list validation schedule.
    if not isinstance(frequency, (int, np.integer, list)) or isinstance(frequency, (bool, np.bool_)):
        raise ValueError("History validation_freq must be a positive integer or epoch list.")
    # A zero/negative period cannot identify the actual validation observations.
    if isinstance(frequency, (int, np.integer)) and frequency <= 0:
        raise ValueError("History validation_freq must be a positive integer or epoch list.")
    coordinates = {
        name: list(range(initial_epoch + 1, initial_epoch + len(values) + 1))
        for name, values in history.items() if not name.startswith("val_")
    }
    coordinates.update(supplied)
    for name, values in history.items():
        # Explicit epochs supersede inferred cadence, and training is already resolved.
        if not name.startswith("val_") or name in supplied:
            continue
        partner = name[4:]
        training_epochs = coordinates.get(partner)
        # Validation-only auxiliaries share a known ordinary fit's unambiguous training axis.
        if training_epochs is None:
            axes = {tuple(coordinates[key]) for key in history if not key.startswith("val_")}
            # Missing or conflicting training axes cannot establish a stopping epoch.
            if len(axes) != 1:
                continue
            training_epochs = list(next(iter(axes)))
        # Integer frequencies validate on divisible one-based epochs.
        if isinstance(frequency, (int, np.integer)):
            observed = [epoch for epoch in training_epochs if epoch % frequency == 0]
        # Explicit Keras schedules validate only on the requested one-based epochs.
        else:
            observed = [epoch for epoch in training_epochs if epoch in frequency]
        # A mismatching schedule must not place measurements at invented epochs.
        if len(observed) != len(values):
            raise ValueError(f"Validation history {name!r} disagrees with fit cadence; supply metric_epochs.")
        coordinates[name] = observed
    return coordinates


def report(
    config: Config | None = None, 
    history: Mapping[str, Sequence[float]] | None = None, 
    model: tf.keras.Model | dict[str, object] | None = None, 
    trainset: tf.data.Dataset | Callable[..., object] | None = None, 
    valset: tf.data.Dataset | None = None, 
    metric_epochs: Mapping[str, Sequence[int]] | None = None, 
    **kwargs: object
) -> dict[str, object]:
    """Plot training history, evaluate models, and emit final metric/sample artifacts.

    Ordinary models can evaluate training and validation datasets. Diffusion models
    evaluate raw and, when enabled, EMA branches; V2 includes both optimization
    phases. Continual bundles reuse the learner's completed details and trajectories
    instead of rerunning its callable loader. Their validation metric mapping stays
    separate from ordinary/test summaries, including development runs without test
    observations. Optional CSV output also exports all five continual report tables.
    Seeded final diffusion evaluations use fixed per-split corruption draws for
    paired raw/EMA branches and restore the model's random streams afterward.

    Args:
        config (Config | None): Typed report/training/dataset settings. Default None
            selects the direct keyword defaults in ``_resolve_reporting_options``.
        history (Mapping[str, Sequence[float]] | None): Metric trajectories. Default
            None skips ordinary history plotting. A continual bundle must supply
            ``continual_accuracy`` and may supply ``continual_ensemble_accuracy``.
        model (tf.keras.Model | dict[str, object] | None): Trained model or continual
            bundle. Default None is a signature placeholder; enabled evaluation
            requires the corresponding model. Bundles may include ``continual_details``.
        trainset (tf.data.Dataset | Callable[..., object] | None): Training dataset
            for optional ordinary evaluation. Default None; continual loaders are
            not invoked by this reporting function.
        valset (tf.data.Dataset | None): Optional validation data. Default None
            skips ordinary validation evaluation even if its report switch is True.
        metric_epochs (Mapping[str, Sequence[int]] | None): Optional
            per-metric actual one-based epochs, one coordinate per value. Overrides
            ordinary fit_kwargs validation_freq/initial_epoch inference. Sparse staged,
            merged or standalone validation needs explicit coordinates. Ignored when
            all history outputs are disabled.
            Defaults to ``None``.
        **kwargs (object): Direct report switches/path/sampling settings described
            by ``_resolve_reporting_options``. They include history plots/CSV,
            train/validation evaluation, ``evaluate_ensemble_accuracy`` plus its
            option mapping, final image/GIF switches, steps, CFG scale, and seed.
            Direct fit_method/fit_kwargs also identify ordinary history epoch cadence.
            Typed Config settings take precedence when config is supplied.

    Returns:
        dict[str, object]: Ordinary ``trainset_eval``/``valset_eval`` dictionaries;
        diffusion ``<split>_network_eval`` and optional ``<split>_ema_eval`` results;
        or continual trajectory summaries, final metric dictionaries, selected
        schedule/matrix fields, and optional ensemble summaries. Disabled ordinary
        evaluations return an empty mapping. Plotting/writing and evaluation metric
        updates are side effects; no model training is performed.

    Raises:
        TypeError: If an enabled file output requires a missing artifact path.
        ValueError: If ensemble evaluation is incompatible with the selected
            ordinary model, final sampling/GIF controls are unsupported, or active
            history output lacks unambiguous epoch coordinates.
        OSError: If requested report files cannot be written.
        KeyError: If a continual history omits its required accuracy trajectory.
    """

    reporting_options = _resolve_reporting_options(config, kwargs)
    results_path = reporting_options["results_path"]
    save_history_plot = reporting_options["save_history_plot"]
    save_csv = reporting_options["save_csv"]
    show_history_plot = reporting_options["show_history_plot"]
    plot_without_20percent = reporting_options["plot_without_20percent"]
    run_trainset_eval = reporting_options["run_trainset_eval"]
    verbose = reporting_options["verbose"]
    run_valset_eval = reporting_options["run_valset_eval"]
    evaluate_ensemble_accuracy = reporting_options[
        "evaluate_ensemble_accuracy"
    ]
    ensemble_accuracy_kwargs = reporting_options[
        "ensemble_accuracy_kwargs"
    ]
    dataset_name = reporting_options["dataset_name"]
    save_final_images = reporting_options["save_final_images"]
    show_final_images = reporting_options["show_final_images"]
    final_images_steps = reporting_options["final_images_steps"]
    final_images_cfg_scale = reporting_options["final_images_cfg_scale"]
    save_final_gifs = reporting_options["save_final_gifs"]
    seed = reporting_options["seed"]
    generation_options = {"verbose": bool(verbose)}
    # Forward named-generation settings only when those modes are active.
    if reporting_options["final_generation_modes"]:
        generation_options.update({
            "final_generation_modes": reporting_options["final_generation_modes"], 
            "final_generation_network_name": reporting_options["final_generation_network_name"], 
            "final_generation_add_null_label": reporting_options["final_generation_add_null_label"]
        })
    is_continual = isinstance(model, dict)

    # Continual visual reports use the replay generator; ordinary reports use the supplied
    # model.
    visual_model = model.get("generative_model") if is_continual else model
    result_path_consumers = []
    # History and evaluation CSV paths are prepared before model reporting.
    if save_history_plot:
        result_path_consumers.append("history-plot saving")
    # Both ordinary and continual CSV reporters require the same artifact root.
    if save_csv:
        result_path_consumers.append("CSV saving")
    # Final PNGs are meaningful only for supported generative models.
    if save_final_images and isinstance(
        visual_model, (VariationalAutoencoder, DiffusionModel)
    ):
        result_path_consumers.append("final image saving")
    # Preserve the more specific swapped-noise error for unsupported GIFs.
    if save_final_gifs and isinstance(visual_model, DiffusionModel) \
    and not visual_model.swap_noise_image:
        result_path_consumers.append("final GIF saving")
    results_path = _normalize_results_path(results_path, result_path_consumers)

    # Restrict ensemble evaluation to wrappers that expose the classifier API.
    if evaluate_ensemble_accuracy and not isinstance(
        model, (dict, DiffusionClassifier)
    ):
        raise ValueError(
            "evaluate_ensemble_accuracy requires "
            "DiffusionClassifier or DiffusionClassifierV2."
        )

    # Prepare history-plot output paths when saving is enabled.
    if save_history_plot:
        plot_save_path = os.path.join(
            results_path, 
            "train history.png"
        )
        plot_save_path_without_20percent = os.path.join(
            results_path, 
            "train history without first 20percent.png"
        )
    # Disable history-plot file output when saving is off.
    else:
        plot_save_path = None
        plot_save_path_without_20percent = None

    # Prepare training and evaluation CSV paths when saving is enabled.
    if save_csv:
        csv_train_save_path = os.path.join(
            results_path, 
            "train history.csv"
        )
        csv_evals_save_path = os.path.join(
            results_path, 
            "evals history.csv"
        )
    # Disable training-history CSV output when saving is off.
    else:
        csv_train_save_path = None

    # Resolve and plot history only when a display, plot file or CSV was requested.
    if history and (show_history_plot or save_history_plot or save_csv):
        history_epochs = _report_history_epochs(config, history, model, kwargs, metric_epochs)
        plot_history(
            history, 
            show_plots=show_history_plot, 
            plot_path=plot_save_path, 
            csv_path=csv_train_save_path, 
            metric_epochs=history_epochs
        )
        # Optionally plot a second view excluding the first training fifth.
        if plot_without_20percent:
            epochs = len(next(iter(history.values())))
            plot_history(
                history, 
                range_=(int(0.2*epochs), None), 
                show_plots=show_history_plot, 
                plot_path=plot_save_path_without_20percent, 
                metric_epochs=history_epochs
            )

    # Summarize continual bundles from their recorded task accuracies.
    if is_continual:
        eval_results = {
            "average_accuracy": observed_mean(history["continual_accuracy"]), 
            "final_accuracy": float(history["continual_accuracy"][-1])
        }

        details = model.get("continual_details", {})
        # Expose task-balanced CL metrics and the complete evaluation matrix.
        eval_results.update(details.get("continual_metrics", {}))
        eval_results["validation_continual_metrics"] = details.get(
            "validation_continual_metrics", {}
        )
        for name in (
            "class_order", 
            "task_classes", 
            "accuracy_matrix", 
            "new_task_accuracy", 
            "old_task_accuracy", 
            "seed"
        ):
            # Copy only schedule metadata recorded by the continual learner.
            if name in details:
                eval_results[name] = details[name]

        # Add ensemble summaries when the continual learner produced them.
        if "continual_ensemble_accuracy" in history \
        and len(history["continual_ensemble_accuracy"]) > 0:
            eval_results.update({
                "average_ensemble_accuracy": observed_mean(
                    history["continual_ensemble_accuracy"]
                ), 
                "final_ensemble_accuracy": float(
                    history["continual_ensemble_accuracy"][-1]
                )
            })

        # Persist continual summary metrics when requested.
        if save_csv:
            pd.DataFrame([eval_results]).to_csv(
                csv_evals_save_path, 
                index=False
            )
            write_continual_csv_artifacts(
                details, 
                results_path, 
                metadata={
                    "dtype_policy": details.get("dtype_policy"), 
                    "seed": details.get("seed"), 
                    "snapshot_network_name": details.get(
                        "snapshot_network_name"
                    ), 
                    "use_ensemble_accuracy": details.get(
                        "use_ensemble_accuracy", False
                    )
                }
            )

        # Continual bundles still honor final visual reporting for their
        # trained replay model; classifier-only runs are ignored safely.
        _report_final_visuals(
            model.get("generative_model"), 
            dataset_name, 
            results_path, 
            show_final_images, 
            save_final_images, 
            save_final_gifs, 
            final_images_steps, 
            final_images_cfg_scale, 
            seed, 
            **generation_options
        )

        return eval_results

    # Evaluate non-diffusion models through their standard Keras API.
    if not isinstance(model, DiffusionModel):
        eval_results = {}

        # Evaluate training data when requested.
        if run_trainset_eval:
            eval_results["trainset_eval"] = _plain_metric_values(model.evaluate(
                trainset, 
                return_dict=True, 
                verbose=verbose
            ))

        # Evaluate available validation data when requested.
        if run_valset_eval and valset is not None:
            eval_results["valset_eval"] = _plain_metric_values(model.evaluate(
                valset, 
                return_dict=True, 
                verbose=verbose
            ))

        # Persist any standard-model evaluations when requested.
        if eval_results and save_csv:
            pd.DataFrame(eval_results).T.to_csv(
                csv_evals_save_path, 
                index=True
            )

        _report_final_visuals(
            model, 
            dataset_name, 
            results_path, 
            show_final_images, 
            save_final_images, 
            save_final_gifs, 
            final_images_steps, 
            final_images_cfg_scale, 
            seed, 
            **generation_options
        )

        return eval_results

    evaluation_datasets = []
    # Include training data when its evaluation is enabled.
    if run_trainset_eval:
        evaluation_datasets.append(("Trainset", "trainset", trainset))
    # Include available validation data when its evaluation is enabled.
    if run_valset_eval and valset is not None:
        evaluation_datasets.append(("Valset", "valset", valset))

    network_evaluations = []
    # Evaluate EMA first to preserve the established report order.
    if model.use_ema:
        network_evaluations.append(("EMA", "ema", "ema_eval"))
    network_evaluations.append(("Raw", "raw", "network_eval"))

    eval_results = {}
    # Evaluate each requested dataset using each available network copy.
    for dataset_title, dataset_key, dataset in evaluation_datasets:
        # Quiet reports still compute the complete evaluation.
        if verbose:
            print(f"{dataset_title} evaluation:")
        # Keep network labels and result-key suffixes aligned.
        for network_title, network_name, result_suffix in network_evaluations:
            # Display the selected branch alongside its Keras evaluation progress.
            if verbose:
                print(f"{network_title} Network:")
            # Pair raw/EMA corruption draws and separate them from training and
            # other data splits without advancing checkpointed random streams.
            evaluation_seed = derive_seed(seed, "final_report", "evaluation", dataset_key)
            with _report_evaluation_random_streams(model, evaluation_seed):
                eval_results[f"{dataset_key}_{result_suffix}"] = (
                    _evaluate_diffusion(
                        model, 
                        dataset, 
                        network_name, 
                        evaluate_ensemble_accuracy=evaluate_ensemble_accuracy, 
                        ensemble_accuracy_kwargs=ensemble_accuracy_kwargs, 
                        verbose=verbose
                    )
                )

    # Persist nonempty diffusion evaluations when requested.
    if len(eval_results) > 0 and save_csv:
        eval_results_df = pd.DataFrame(eval_results).T
        eval_results_df.index.name = "dataset + network type"
        eval_results_df.to_csv(
            csv_evals_save_path, 
            index=True
        )

    _report_final_visuals(
        model, 
        dataset_name, 
        results_path, 
        show_final_images, 
        save_final_images, 
        save_final_gifs, 
        final_images_steps, 
        final_images_cfg_scale, 
        seed, 
        **generation_options
    )

    return eval_results


def main(
    config: Config | None = None, 
    teacher_network: tf.keras.Model | None = None, 
    classifier_teacher_network: tf.keras.Model | None = None, 
    noise_teacher_network: tf.keras.Model | None = None, 
    on_task_accuracy: Callable[[int, float], None] | None = None, 
    **kwargs: object
) -> dict[str, object]:
    """Run the complete Config/direct-mode training pipeline and return its artifacts.

    Normalize the task first, install the effective seed and numeric policy, obtain
    datasets, construct the model, train it, and report into the same concrete run
    directory. Continual datasets are loader callables and models are bundles;
    ordinary tasks use prepared datasets and a model. Training may materialize
    schedule/topology/weight paths back into a supplied Config.

    Args:
        config (Config | None): Complete typed project settings. Default None uses
            kwargs throughout the pipeline. Its training task is normalized in place
            before dataset/model construction; other resolved fields can be updated
            by training.
        teacher_network (tf.keras.Model | None): Optional independent runtime teacher
            forwarded to model construction for supported diffusion distillation.
            Default None. Live teacher objects are not embedded in config YAML;
            continual self-distillation can create later-task teachers automatically.
        classifier_teacher_network (tf.keras.Model | None): Runtime current classifier
            specialist forwarded independently of the previous student teacher.
            Defaults to ``None``.
            None supplies no classifier specialist.
        noise_teacher_network (tf.keras.Model | None): Runtime current native noise
            specialist. Live specialists are excluded from configuration YAML.
            Defaults to ``None``.
            None supplies no noise specialist.
        on_task_accuracy (Callable[[int, float], None] | None): Optional callback
            receiving the completed task count and task-balanced validation accuracy
            (a fraction) before the continual learner applies its configured cutoff.
        **kwargs (object): Direct dataset/model/training/reporting settings. Task
            defaults to ``"legacy"``; continual calls use ``task="continual"``
            and ``continually_learn_kwargs``. Direct runtime defaults include
            ``dtype_policy="float32"`` and ``deterministic_ops=False``; effective
            seed behavior is delegated to the runtime task contract. The factory,
            training, and reporting functions document their remaining defaults.
            An explicit continual seed in continually_learn_kwargs takes precedence
            before runtime, dataset, and model initialization, matching Config mode.

    Returns:
        dict[str, object]: ``model`` (trained model or updated bundle), ``history``
        (epoch/task metrics), ``evaluations`` (final report mapping), and
        ``results_path`` (the resolved artifact directory, possibly None for direct
        calls with every file consumer disabled). Standalone TMCL returns the
        same four keys: ``model["continual_details"]`` holds checkpoint paths
        and readout evidence, ``history["tmcl_sessions"]`` holds session records,
        and ``evaluations["tmcl"]`` holds the measured results. Its training and
        readout model instances are released after use.
        The call can load data/weights, set process-wide runtime state, train,
        display plots, and write the configured artifacts.

    Raises:
        TypeError: If the task is not a string or a downstream API receives an
            unsupported parameter/path type.
        ValueError: If task normalization or dataset/model/training validation fails.
        OSError: If requested data/weight reads or artifact writes fail. Exceptions
            from model training and reporting otherwise propagate without rollback.
    """

    # Revalidate mutable typed configs at the complete-pipeline boundary.
    if config is not None:
        config.training.task = normalize_training_task(config.training.task)
        config.dataset.__post_init__()
        # Semantic experiments validate their distinct training contract before loading data.
        if config.semantic_consolidation.enabled:
            from semantic_consolidation.experiment import run_experiment, validate_experiment_config


            validate_experiment_config(config)
            # Standalone TMCL owns representation fitting and separate frozen readouts.
            if config.semantic_consolidation.method == "standalone":
                return run_experiment(config)
    # Canonicalize direct task selection before dataset/model side effects.
    else:
        kwargs["task"] = normalize_training_task(kwargs.get("task", "legacy"))
        # Resolve the stream's authoritative seed before dataset/model initialization.
        if kwargs["task"] == "continual":
            continual_seed = kwargs.get("continually_learn_kwargs", {}).get("seed")
            # A missing nested seed retains the direct top-level seed.
            if continual_seed is not None:
                kwargs["seed"] = continual_seed

    # Announce typed configuration and obtain its seed.
    if config is not None:
        # Console verbosity covers the initial configuration as well as training.
        if config.training.verbose:
            print(f"Initiating training process with the following settings:\n{config}")

        seed = effective_seed(config)
        dtype_policy = config.training.dtype_policy
        deterministic_ops = config.training.deterministic_ops
    # Announce direct settings and obtain their seed.
    else:
        # Direct experiments use the same console switch as their configured counterparts.
        if kwargs.get("verbose", 1):
            print(f"Initiating training process with the following settings:\n{kwargs}")

        seed = effective_seed(
            task=kwargs.get("task"), 
            seed=kwargs.get("seed")
        )
        dtype_policy = kwargs.get("dtype_policy", "float32")
        deterministic_ops = kwargs.get("deterministic_ops", False)

    data_contract = _resolve_dataset_options(config, kwargs)
    # Direct calls carry inferred values through all subsequent public adapters.
    if config is None:
        kwargs.update({key: data_contract[key] for key in (
            "model_name", "preprocess", "onehot_labels", "seed", "return_features"
        )})

    # Install policy and seed before constructing datasets, models, layers, or
    # optimizers. Keras seeds Python, NumPy, and TensorFlow together.
    configure_runtime(dtype_policy=dtype_policy, deterministic_ops=deterministic_ops, seed=seed)

    trainset, valset = get_datasets(
        config, 
        **kwargs
    )

    # Supply direct model construction with the prepared batch count.
    if config is None and "trainset_len" not in kwargs \
    and not callable(trainset):
        kwargs["trainset_len"] = len(trainset)

    # Serialized specialists are loaded independently in each isolated trial worker.
    descriptors = config.continually_learn.specialist_teacher_descriptors if config is not None else {}
    # Ordinary runtime-only calls preserve their existing teacher construction path.
    if descriptors:
        # Artifact-backed teachers currently belong to the continual specialist lifecycle.
        if normalize_training_task(config.training.task) != "continual":
            raise ValueError("specialist_teacher_descriptors require continual training.")
        # Each role must have one unambiguous construction and recovery identity.
        if ("classifier" in descriptors and classifier_teacher_network is not None) \
        or ("noise" in descriptors and noise_teacher_network is not None):
            raise ValueError("A specialist role cannot use both an artifact descriptor and a runtime teacher.")

        from common.specialist_teacher_artifacts import load_specialist_teacher_descriptors


        specialists = load_specialist_teacher_descriptors(descriptors, seed=seed)
        classifier_teacher_network = specialists.get("classifier", classifier_teacher_network)
        noise_teacher_network = specialists.get("noise", noise_teacher_network)
        # Teacher construction must not change the student's initialization draw.
        configure_runtime(dtype_policy=dtype_policy, deterministic_ops=deterministic_ops, seed=seed)

    model = get_model(
        config, 
        teacher_network=teacher_network, 
        classifier_teacher_network=classifier_teacher_network, 
        noise_teacher_network=noise_teacher_network, 
        **kwargs
    )

    run_state = {}
    history = train_model(
        config, 
        model, 
        trainset, 
        valset=valset, 
        _run_state=run_state, 
        on_task_accuracy=on_task_accuracy, 
        **kwargs
    )

    # Direct calls have no mutable Config through which training can publish
    # the timestamped child used for every artifact.
    if config is None:
        kwargs["results_path"] = run_state["results_path"]

    evaluations = report(
        config, 
        history, 
        model, 
        trainset, 
        valset=valset, 
        **kwargs
    )

    # Return the resolved Config path when configured and the resolved direct-mode path
    # otherwise.
    return {
        "model": model, 
        "history": history, 
        "evaluations": evaluations, 
        "results_path": config.training.results_path if config is not None
                        else kwargs["results_path"]
    }


# Both command-line entry points consume the same YAML path and explicit training switch.
if __name__ == "__main__":
    import runpy
    from pathlib import Path


    runpy.run_path(str(Path(__file__).resolve().parents[1] / "__main__.py"), run_name="__main__")
