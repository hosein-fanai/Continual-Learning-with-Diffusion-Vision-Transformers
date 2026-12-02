"""Construct, compile, initialize, and copy the project's model families.

The factories support legacy CNN/DNN classifiers, pretrained or saved classifier
trunks, VAEs, and diffusion wrappers including DiffusionClassifierV2. Config mode
resolves data dimensions, optimizer schedules, dtype policy, seeds, and continual
classifier/replay bundles. Model implementations remain in their own packages.
Optional actions include weight loading and architecture summaries; constructing
a pretrained model may download its ImageNet weights through Keras.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import losses

from copy import deepcopy

from numbers import Integral
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from common.config import Config, normalize_training_task, resolve_continual_schedule
from common.dataloader import get_dataset_spec, _resolve_dataset_options
from common.keras_compat import register_optimizer_variables
from common.runtime import configure_runtime, derive_seed


_CLASSIFIER_MODELS = {"cnn", "dnn", "pretrained", "hp-tuned"}
_PRETRAINED_CONV_BASES = {
    name.lower(): name for name in (
        "Xception", "EfficientNetV2B0", "EfficientNetV2B1", 
        "EfficientNetV2B2", "EfficientNetV2B3", "EfficientNetV2S", 
        "EfficientNetV2M", "EfficientNetV2L"
    )
}
_DIFFUSION_MODELS = {
    "diffusion_transformer", "dit_classifier", "dit_decoder", 
    "dit_encoder_decoder", "dit_encoder_decoder_classifier", 
    "unet", "unet_classifier"
}
_DIFFUSION_CLASSIFIER_MODELS = {
    "dit_classifier", "dit_encoder_decoder_classifier", 
    "unet_classifier"
}
_VAE_MODELS = {"vae", "variational_autoencoder", "vae_classifier"}
_MODEL_SECTION_NAMES = {
    "diffusion_transformer": "diffusion_transformer", 
    "dit_classifier": "dit_classifier", 
    "dit_decoder": "dit_decoder", 
    "dit_encoder_decoder": "dit_encoder_decoder", 
    "dit_encoder_decoder_classifier": "dit_encoder_decoder_classifier", 
    "unet": "unet", 
    "unet_classifier": "unet_classifier", 
    "vae": "variational_autoencoder", 
    "variational_autoencoder": "variational_autoencoder", 
    "vae_classifier": "vae_classifier"
}
_DIFFUSION_CLASSIFIER_WRAPPERS = {
    "diffusion_classifier", 
    "diffusion_classifier_v2"
}


def validate_progressive_depth_growth(model: object, fit_kwargs: Mapping[str, object]) -> None:
    """Validate native persistent depth additions on an independent configuration clone.

    Args:
        model (object): Raw network or wrapper exposing a network. A built network
            must support get_config, from_config, add_depths, and build. Unbuilt
            networks retain their own construction-time validation.
        fit_kwargs (Mapping[str, object]): Existing progressive stage/depth settings.
            None, empty containers, and sequences containing only None add no depth.

    Returns:
        None: All requested stages build together without changing the live network,
            weights, optimizer, or model-owned random streams.

    Raises:
        ValueError: A native depth specification or resulting topology is incompatible.
    """

    from common.recovery import _progressive_depth_specs


    network = getattr(model, "network", model)
    requested_specs = []
    for specification in _progressive_depth_specs(dict(fit_kwargs)):
        # Disabled stages and empty containers leave native topology unchanged.
        if specification is None or (
            isinstance(specification, (list, tuple, dict)) and not specification
        ):
            continue
        # Lists of disabled placeholders likewise request no added layers.
        if isinstance(specification, (list, tuple)) and all(
            item is None for item in specification
        ):
            continue
        requested_specs.append(specification)

    # Validate the completed schedule before any live stage can fit or save artifacts.
    if requested_specs and getattr(network, "built", False):
        config = network.get_config()
        config["build"] = False
        candidate = type(network).from_config(config)
        for specification in requested_specs:
            candidate.add_depths(specification)
        candidate.build()


def validate_progressive_classifier_growth(model: object, fit_kwargs: Mapping[str, object]) -> None:
    """Validate every persistent depth change before progressive training starts.

    Resolve the existing stage grammar and apply its depth changes to a separate
    unbuilt configuration clone. Building the completed clone checks layer and
    output-shape compatibility without changing the live network. Time and
    resolution curricula and empty depth requests require no clone.

    Args:
        model (object): Raw model or wrapper exposing a network. Built networks
            are validated through their existing get_config/from_config and
            add_depths APIs. Unbuilt objects retain construction-time validation.
            Zero-depth classifier growth is rejected independently of build status.
        fit_kwargs (Mapping[str, object]): Progressive settings containing
            optional stage tasks and depth specifications. None, an empty list,
            and lists containing only None request no added depths.

    Returns:
        result (None): The complete depth schedule is compatible. Live model
            weights, metadata, optimizers and model-owned random streams are unchanged.

    Raises:
        ValueError: If a requested addition is invalid, targets a zero-depth
            classifier, or violates a layer/output-shape contract.
    """

    from common.recovery import _progressive_depth_specs
    from diffusion.models.convolution.unet_classifier import UNetClassifier


    network = getattr(model, "network", model)
    requested_specs = []
    for specification in _progressive_depth_specs(dict(fit_kwargs)):
        # Targeted mappings describe independent denoiser/classifier/decoder requests.
        if isinstance(specification, dict) and any(
            key in specification for key in ("network", "classifier", "decoder")
        ):
            branches = {key: specification.get(key, []) for key in ("classifier", "network", "decoder")}
        # An unscoped specification adds denoiser stages.
        else:
            branches = {"network": specification}

        for branch, requested in branches.items():
            # The existing UNet classifier API treats an empty classifier mapping as a no-op.
            if branch == "classifier" and isinstance(network, UNetClassifier) \
            and isinstance(requested, dict) and not requested:
                continue
            requested = requested if isinstance(requested, list) else [requested]
            # Disabled placeholders and empty lists do not change topology.
            if not any(item is not None for item in requested):
                continue
            # Preserve the more specific depth-zero classifier diagnostic.
            if branch == "classifier" and getattr(network, "clf_depth", None) == 0:
                raise ValueError(
                    "Classifier depth growth from clf_depth=0 is unsupported; " 
                    "configure the complete depth before construction."
                )
            requested_specs.append(specification)
            break

    validate_progressive_depth_growth(model, {
        "stage_tasks": "depths_only", "depths": requested_specs
    })


def get_compile_args(
    optimizer: object = "adam", 
    metrics: Sequence[object] = tuple(["accuracy"]), 
    loss: str | losses.Loss | Callable = "sparse_categorical_crossentropy"
) -> dict[str, object]:
    """Build the standard keyword mapping used by ``keras.Model.compile``.

    Args:
        optimizer (str | tf.keras.optimizers.Optimizer): Optimizer identifier or
            instance accepted by Keras.  The default is ``"adam"``.
        metrics (Sequence[str | tf.keras.metrics.Metric]): Metrics evaluated by
            Keras.  ``["accuracy"]`` selects accuracy appropriate to the loss
            and target representation; ``[]`` disables extra metrics.
            Defaults to ``('accuracy',)``.
        loss (str | tf.keras.losses.Loss | Callable): Keras loss identifier,
            object, or callable. Defaults to
            ``"sparse_categorical_crossentropy"``, which expects integer labels.

    Returns:
        dict[str, object]: Compile settings that leave JIT selection to Keras.

    Raises:
        None.
    """

    return {
        "optimizer": optimizer, 
        "loss": loss, 
        "metrics": list(metrics)
    }


def get_callbacks(
    indices: Sequence[int] = tuple([0]), 
    monitor: str = "val_accuracy", 
    mode: str = "max", 
    patience: int = 5, 
    min_delta: float = 1e-2, 
    reducelr_factor: float = 0.6, 
    verbose: int = 1
) -> list[object]:
    """Construct selected early-stopping and learning-rate callbacks.

    Args:
        indices (Sequence[int]): Positions selected from ``[EarlyStopping,
            ReduceLROnPlateau]``.  ``[0]`` returns only early stopping, ``[1]``
            only learning-rate reduction, and ``[0, 1]`` both.  Normal Python
            negative indexing and duplicates are honored.
            Defaults to ``(0,)``.
        monitor (str): Key expected in epoch logs, such as ``"val_accuracy"``,
            ``"val_loss"``, or the project's ``"decoder_accuracy"``.
            Defaults to ``'val_accuracy'``.
        mode (str): ``"min"``, ``"max"``, or ``"auto"`` direction used by
            both callbacks.
            Defaults to ``'max'``.
        patience (int): Number of non-improving epochs tolerated by both
            callbacks.
            Defaults to ``5``.
        min_delta (float): Minimum absolute change counted as improvement by
            both callbacks.
            Defaults to ``0.01``.
        reducelr_factor (float): Multiplier applied by ``ReduceLROnPlateau``;
            normally a float strictly between 0 and 1.
            Defaults to ``0.6``.
        verbose (int): Keras callback verbosity, commonly ``0`` or ``1``.
            Defaults to ``1``.

    Returns:
        list[tf.keras.callbacks.Callback]: Newly created callbacks in the exact
        order requested by ``indices``.  Early stopping restores best weights.

    Raises:
        IndexError: If an index does not address either of the two callbacks.
    """

    from tensorflow.keras import callbacks


    callbacks_list = [
        callbacks.EarlyStopping(
            monitor=monitor, 
            mode=mode, 
            restore_best_weights=True, 
            patience=patience, 
            min_delta=min_delta, 
            verbose=verbose
        ), 
        callbacks.ReduceLROnPlateau(
            monitor=monitor, 
            mode=mode, 
            patience=patience, 
            min_delta=min_delta, 
            factor=reducelr_factor, 
            verbose=verbose
        )
    ]

    return [callbacks_list[idx] for idx in indices]


def _make_optimizer(config: Config | None = None, 
                    **kwargs: object) -> object:
    """Build a Keras optimizer and optional learning-rate schedule.

    Args:
        config (Config | None): Typed optimizer/training settings.  When
            supplied, direct keyword values are ignored.
            Defaults to ``None``, using direct optimizer options.
        **kwargs (object): Direct optimizer settings. ``name`` defaults to
            ``"adam"`` and accepts ``adam``, ``nadam``, ``rmsprop``, ``sgd``,
            ``adamw``, or an optimizer object to return unchanged.
            ``initial_learning_rate`` defaults to ``0.005``. ``schedule``
            defaults to ``"constant"``; None is also constant, and ``"cosine"``
            uses ``decay_steps`` (default None). An omitted cosine duration
            is ``epochs`` (default 10) times ``trainset_len`` (default None,
            required for this inference). ``weight_decay`` defaults to None
            (zero for AdamW); nonzero decay requires AdamW. ``momentum``
            defaults to ``0.0`` and applies only to SGD/RMSprop. ``clipnorm``
            defaults to None and otherwise enables Keras per-gradient clipping.
            ``global_clipnorm`` defaults to None and otherwise clips gradients
            together by their combined norm. Keras requires at most one of
            ``clipnorm`` and ``global_clipnorm`` to be set.
            ``plateau_jump=False`` preserves ordinary cosine decay; True uses an
            independently tracked virtual-step offset and ``min_learning_rate``
            (default 1e-6) as its floor for plateau reductions.

    Returns:
        tf.keras.optimizers.Optimizer | object: The requested Keras optimizer,
        or a non-string optimizer object passed by the caller unchanged.

    Raises:
        ValueError: If a schedule/optimizer is unsupported, cosine decay lacks
            a positive duration, or weight decay is paired with a non-AdamW
            optimizer, or Keras rejects incompatible clipping settings.

    Side Effects:
        Config mode records an inferred cosine duration in
        ``config.optimizer.decay_steps``. Every constructed optimizer starts
        with fresh iteration/slot state.
    """

    from tensorflow.keras import optimizers


    # Resolve optimizer settings from direct keyword arguments.
    if config is None:
        epochs = kwargs.get("epochs", 10)
        initial_learning_rate = kwargs.get("initial_learning_rate", 5e-3)
        decay_steps = kwargs.get("decay_steps")
        name = kwargs.get("name", "adam")
        schedule = kwargs.get("schedule", "constant")
        plateau_jump = kwargs.get("plateau_jump", False)
        min_learning_rate = kwargs.get("min_learning_rate", 1e-6)
        weight_decay = kwargs.get("weight_decay")
        momentum = kwargs.get("momentum", 0.)
        clipnorm = kwargs.get("clipnorm")
        global_clipnorm = kwargs.get("global_clipnorm")
        trainset_len = kwargs.get("trainset_len", None)
    # Resolve optimizer settings from typed project configuration.
    else:
        epochs = config.training.epochs
        initial_learning_rate = config.optimizer.initial_learning_rate
        decay_steps = config.optimizer.decay_steps
        name = config.optimizer.name
        schedule = config.optimizer.schedule
        plateau_jump = config.optimizer.plateau_jump
        min_learning_rate = config.training.min_learning_rate
        weight_decay = config.optimizer.weight_decay
        momentum = config.optimizer.momentum
        clipnorm = config.optimizer.clipnorm
        global_clipnorm = config.optimizer.global_clipnorm
        trainset_len = config.dataset.trainset_len

    # Preserve an optimizer object supplied directly by the caller.
    if not isinstance(name, str):
        return name

    # Normalize a string schedule name while preserving the None constant-rate choice.
    schedule = schedule.lower() if isinstance(schedule, str) else schedule
    # Derive a cosine duration from epochs and prepared dataset length.
    if schedule == "cosine" and decay_steps is None:
        # The number of updates cannot be inferred without dataset length.
        if trainset_len is None:
            raise ValueError(
                "trainset_len is required when decay_steps is not provided."
            )

        decay_steps = epochs * trainset_len
        # Record the resolved cosine duration in typed configuration.
        if config is not None:
            config.optimizer.decay_steps = decay_steps


    learning_rate = initial_learning_rate
    # Construct the requested cosine learning-rate schedule.
    if schedule == "cosine":
        if plateau_jump:  # Opt-in schedules expose their offset to plateau callbacks.
            from common.callbacks.plateau_lr import OffsetCosineDecay


            learning_rate = OffsetCosineDecay(
                initial_learning_rate, decay_steps, 
                min_learning_rate=min_learning_rate
            )
        else:  # Ordinary cosine decay keeps its fixed step-based trajectory.
            learning_rate = optimizers.schedules.CosineDecay(
                initial_learning_rate=initial_learning_rate, 
                decay_steps=decay_steps
            )

    # Reject misspelled schedules instead of silently using a constant rate.
    elif schedule not in ("constant", None):
        raise ValueError(
            "schedule must be None, 'cosine', or 'constant'."
        )

    name = name.lower()
    optimizer_kwargs = {"learning_rate": learning_rate}
    # Forward optional gradient clipping to the optimizer.
    if clipnorm is not None:
        optimizer_kwargs["clipnorm"] = clipnorm
    # Global clipping is independent from the optional per-variable clip norm.
    if global_clipnorm is not None:
        optimizer_kwargs["global_clipnorm"] = global_clipnorm

    # AdamW is the only supported optimizer with decoupled weight decay.
    if name == "adamw":
        # Use zero AdamW decay when no explicit regularization strength was supplied.
        return optimizers.AdamW(
            weight_decay=0. if weight_decay is None else weight_decay, 
            **optimizer_kwargs
        )

    optimizer_type = {
        "adam": optimizers.Adam, 
        "nadam": optimizers.Nadam, 
        "rmsprop": optimizers.RMSprop, 
        "sgd": optimizers.SGD
    }.get(name)
    # Keep unsupported names explicit at this public factory boundary.
    if optimizer_type is None:
        raise ValueError("Unsupported optimizer name: " + str(name))
    # Avoid silently discarding a scientifically meaningful regularizer.
    if weight_decay not in (None, 0, 0.):
        raise ValueError("weight_decay requires optimizer name 'adamw'.")
    # Only the momentum-based optimizers consume this option.
    if name in {"rmsprop", "sgd"}:
        optimizer_kwargs["momentum"] = momentum
    return optimizer_type(**optimizer_kwargs)


def _get_classifier_model(
    class_num: int, 
    model_type: str = "CNN", 
    model_path: str = "", 
    dropout_rate: float = 0., 
    num_last_not_frozen: int | None = 3, 
    resize: tuple[int, int] = (299, 299), 
    compile_args: Mapping[str, object] | None = None, 
    use_loaded_opt: bool = False, 
    architecture_kwargs: Mapping[str, object] | None = None, 
    conv_base_name: str = "Xception", 
    verbose: bool | int = 1, 
    seed: int | None = None
) -> Any:
    """Build and compile one of four legacy image/feature classifiers.

    Args:
        class_num (int): Positive output class count and final softmax width.
        model_type (str): Case-insensitive ``"pretrained"``, ``"hp-tuned"``,
            ``"CNN"``, or ``"DNN"`` selection. ``pretrained`` resizes
            raw ``32x32x3`` RGB images in [0, 255]; ``CNN`` consumes
            ``32x32x3`` images; ``DNN``
            consumes 2,048-element feature vectors; ``hp-tuned`` clones a saved
            model's architecture except for its original output layer.
            Defaults to ``'CNN'``.
        model_path (str | os.PathLike): Keras model path required by
            ``"hp-tuned"`` and ignored by other model types.
            Defaults to ``''``.
        dropout_rate (float): Fraction dropped before the final classifier;
            normally in ``[0, 1)``.
            Defaults to ``0.0``.
        num_last_not_frozen (int | None): Number of trailing base layers eligible
            for training. Earlier layers and all BatchNormalization layers are
            frozen; ``0`` freezes the complete base and ``None`` enables every
            non-BatchNormalization layer. Oversized tails enable the whole base
            except BatchNormalization. Recompile after changing trainability.
            Defaults to ``3``.
        resize (tuple[int, int]): ``(height, width)`` used to resize images and
            define the base's input size. Minimum dimension: 71 for Xception,
            32 for EfficientNetV2.
            Defaults to ``(299, 299)``.
        compile_args (Mapping[str, object] | None): Overrides or extends defaults
            ``{"optimizer": "adam", "loss":
            "sparse_categorical_crossentropy", "metrics": ["accuracy"]}``.
            Valid additional keys are those accepted by ``Model.compile``, for
            example ``{"optimizer": Adam(1e-4), "run_eagerly": True}``.
            Defaults to ``None``, which uses the default compile mapping.
        use_loaded_opt (bool): In ``"hp-tuned"`` mode, replace any requested
            optimizer with a fresh optimizer reconstructed from the serialized
            optimizer configuration in ``model_path``. Slot variables and the
            iteration counter are intentionally not reused because the output
            head changes the optimized variable set. A saved model without a
            compiled optimizer is rejected. Ignored by other modes.
            Defaults to ``False``.
        architecture_kwargs (Mapping[str, object] | None): Optional architecture
            controls for ``CNN`` or ``DNN``.  An empty mapping preserves the
            original models exactly.  CNN controls are ``input_shape``
            (default ``(32, 32, 3)``), ``conv_filters`` (``(64, 128, 128,
            256)``), ``conv_depths`` (``(2, 2, 2, 1)``), ``kernel_size`` (3),
            ``first_kernel_size`` (7), ``activation`` (``"relu"``),
            ``use_batch_norm`` (false), ``pooling`` (``"max"``), and
            ``global_pooling`` (``"avg"``).  DNN controls are ``input_shape``
            (default ``(2048,)``), ``hidden_dims`` (empty), ``activation``
            (``"relu"``), ``use_batch_norm`` (false), and
            ``kernel_initializer`` (``"glorot_uniform"``).  Multidimensional
            DNN inputs are flattened before the dense blocks.  Nonempty
            mappings are rejected for ``pretrained`` and ``hp-tuned`` models.
            Defaults to ``None``, which selects the original architecture.
        conv_base_name (str): Case-insensitive ImageNet backbone for
            ``pretrained``: Xception (default), EfficientNetV2B0/B1/B2/B3,
            EfficientNetV2S/M/L. Xception rescales pixels externally;
            EfficientNetV2 retains its built-in preprocessing. Ignored for
            other model types. Weights may be downloaded by Keras.
        verbose (bool | int): Truthy values print ``model.summary()``.
            Defaults to ``1``.
        seed (int | None): Optional experiment seed used to derive independent
            dropout streams for each constructed classifier branch.
            Defaults to ``None``, leaving dropout seeds unspecified.

    Returns:
        tf.keras.Sequential: A built, compiled classifier mapping a batch of
        images/features to stable policy-variable-dtype probabilities shaped
        ``[batch, class_num]``.

    Raises:
        TypeError: If ``architecture_kwargs`` contains an unsupported key.
        ValueError: If a pretrained backbone, fine-tuning depth, or resize is
            invalid, an hp-tuned model path or optimizer is unavailable, CNN
            filter/depth lengths differ, or a pooling/model option is unsupported.

    Note:
        Fit a fresh pretrained head with ``num_last_not_frozen=0`` before
        unfreezing a tail; keep BatchNormalization frozen and recompile with
        a fresh low-learning-rate optimizer (for example Adam(1e-5)).
        ``hp-tuned`` preserves every loaded non-output layer and its weights,
        while replacing the saved output head with a freshly initialized head
        of width ``class_num``.
    """

    from tensorflow.keras import models, layers, applications


    class_num = int(class_num)
    model_type = str(model_type).lower()
    dropout_rate = float(dropout_rate)

    # Reject lossy coercion of layer counts, which changes the experiment.
    if num_last_not_frozen is not None:
        # A fractional, boolean, or text count is not a layer selection.
        if model_type == "pretrained" and (
            isinstance(num_last_not_frozen, bool)
            or not isinstance(num_last_not_frozen, Integral)
        ):
            raise ValueError("num_last_not_frozen must be a nonnegative integer or None.")
        num_last_not_frozen = int(num_last_not_frozen)
        # A negative tail would silently freeze the complete pretrained base.
        if num_last_not_frozen < 0:
            raise ValueError("num_last_not_frozen must be nonnegative or None.")

    # Other classifier modes retain their historical unused-option coercion.
    if model_type == "pretrained":
        try:
            resize = tuple(resize)
        except TypeError as error:
            raise ValueError("resize must contain two integers.") from error
        # Keep image geometry integral before constructing application weights.
        if len(resize) != 2 or any(
            isinstance(size, bool) or not isinstance(size, Integral)
            for size in resize
        ):
            raise ValueError("resize must contain two integers.")

    resize = tuple(int(size) for size in resize)

    compile_args = {
        **get_compile_args(), 
        **(compile_args or {})
    }
    architecture_kwargs = dict(architecture_kwargs or {})
    stable_dtype = tf.keras.mixed_precision.global_policy().variable_dtype

    # Keep custom local architectures separate from saved/pretrained models.
    if architecture_kwargs and model_type in ("pretrained", "hp-tuned"):
        raise ValueError(
            "architecture_kwargs is only supported for CNN and DNN models."
        )
    # Require a saved model path for the tuned-model family.
    if model_type == "hp-tuned" and not model_path:
        raise ValueError("model_path is required for an hp-tuned classifier.")

    # Only resolve known application constructors with a defined pixel contract.
    if model_type == "pretrained":
        canonical_name = _PRETRAINED_CONV_BASES.get(
            conv_base_name.lower() 
            if isinstance(conv_base_name, str) 
            else None
        )

        # Reject unknown names without evaluating arbitrary attributes.
        if canonical_name is None:
            raise ValueError(
                f"Unsupported conv_base_name {conv_base_name!r}; choose from "
                + ", ".join(_PRETRAINED_CONV_BASES.values()) + "."
            )


        base_kwargs = {} if canonical_name == "Xception" else {
            "include_preprocessing": True
        }
        conv_base = getattr(applications, canonical_name)(
            include_top=False, 
            weights="imagenet", 
            input_shape=(resize[0], resize[1], 3), 
            **base_kwargs
        )
        # Frozen BN uses its pretrained statistics even during model.fit().
        frozen_layers = 0 if num_last_not_frozen is None else (
            len(conv_base.layers) - num_last_not_frozen
        )
        for index, layer in enumerate(conv_base.layers):
            layer.trainable = index >= max(0, frozen_layers) and not isinstance(
                layer, layers.BatchNormalization
            )

        preprocessing = [
            layers.Input(shape=(32, 32, 3)), 
            layers.Resizing(resize[0], resize[1], name="resize")
        ]
        # EfficientNetV2 already owns its input scaling inside the base.
        if canonical_name == "Xception":
            preprocessing.append(layers.Rescaling(
                scale=1. / 127.5, 
                offset=-1., 
                name="xception_preprocess"
            ))
        model = models.Sequential([
            *preprocessing, 
            conv_base, 
            layers.GlobalAveragePooling2D(), 
            layers.Dropout(
                dropout_rate, 
                seed=derive_seed(
                    seed, 
                    "classifier", 
                    "pretrained", 
                    "dropout"
                )
            ), 
            layers.Dense(
                class_num, 
                activation="softmax", 
                dtype=stable_dtype
            )
        ])
    # Restore the requested hyperparameter-tuned classifier.
    elif model_type == "hp-tuned":
        loaded_model = models.load_model(model_path)

        # Rebuild only optimizer configuration for the changed variable topology.
        if use_loaded_opt:
            loaded_optimizer = getattr(loaded_model, "optimizer", None)
            # A model saved without compilation has no optimizer to reconstruct.
            if loaded_optimizer is None:
                raise ValueError(
                    "use_loaded_opt=True requires a saved compiled optimizer."
                )
            try:
                optimizer_config = tf.keras.optimizers.serialize(loaded_optimizer)
                compile_args["optimizer"] = tf.keras.optimizers.deserialize(
                    optimizer_config
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "The saved optimizer configuration could not be reconstructed."
                ) from error

        cloned_model = models.clone_model(loaded_model)
        # Restore learned trunk parameters before replacing the output head.
        cloned_model.set_weights(loaded_model.get_weights())
        outputs = layers.Dense(
            class_num, 
            activation="softmax", 
            dtype=stable_dtype, 
            name=cloned_model.layers[-1].name
        )(cloned_model.layers[-1].input)
        model = models.Model(
            cloned_model.inputs, 
            outputs, 
            name=cloned_model.name
        )
    # Build CNN and DNN families from their shared configurable architecture path.
    elif model_type in {"cnn", "dnn"}:
        defaults = {
            "cnn": {
                "input_shape": (32, 32, 3), 
                "conv_filters": (64, 128, 128, 256), 
                "conv_depths": (2, 2, 2, 1), 
                "kernel_size": 3, 
                "first_kernel_size": 7, 
                "activation": "relu", 
                "use_batch_norm": False, 
                "pooling": "max", 
                "global_pooling": "avg"
            }, 
            "dnn": {
                "input_shape": tuple([2048]), 
                "hidden_dims": (), 
                "activation": "relu", 
                "use_batch_norm": False, 
                "kernel_initializer": "glorot_uniform"
            }
        }[model_type]
        unknown = sorted(set(architecture_kwargs) - set(defaults))
        # Reject architecture keys outside the selected classifier family's options.
        if unknown:
            raise TypeError(
                f"Unsupported {model_type.upper()} architecture options: {unknown}"
            )
        architecture = {**defaults, **architecture_kwargs}
        input_shape = tuple(architecture["input_shape"])
        model_layers = [layers.InputLayer(input_shape=input_shape)]

        # Construct convolutional stages for a CNN.
        if model_type == "cnn":
            conv_filters = architecture["conv_filters"]
            conv_depths = architecture["conv_depths"]
            # Require one depth entry for every convolutional filter stage.
            if len(conv_filters) != len(conv_depths):
                raise ValueError("conv_filters and conv_depths must have equal lengths.")
            # Reject unsupported intermediate pooling methods.
            if architecture["pooling"] not in ("max", "avg"):
                raise ValueError("pooling must be 'max' or 'avg'.")
            # Reject unsupported final spatial pooling methods.
            if architecture["global_pooling"] not in ("max", "avg"):
                raise ValueError("global_pooling must be 'max' or 'avg'.")
            pooling_layer = {
                "max": layers.MaxPooling2D, 
                "avg": layers.AveragePooling2D
            }[architecture["pooling"]]
            global_pooling_layer = {
                "max": layers.GlobalMaxPooling2D, 
                "avg": layers.GlobalAveragePooling2D
            }[architecture["global_pooling"]]
            for stage_id, (filters, depth) in enumerate(zip(conv_filters, conv_depths)):
                for block_id in range(depth):
                    # Use the initial kernel size for the first convolution and the regular size thereafter.
                    model_layers.append(layers.Conv2D(
                        filters, 
                        architecture["first_kernel_size"] if stage_id == block_id == 0
                        else architecture["kernel_size"], 
                        padding="same", 
                        activation=architecture["activation"]
                    ))
                    # Append batch normalization only when enabled for the convolutional trunk.
                    if architecture["use_batch_norm"]:
                        model_layers.append(layers.BatchNormalization())
                # Downsample between stages, leaving the final stage at its current resolution.
                if stage_id < len(conv_filters) - 1:
                    model_layers.append(pooling_layer(2))
            model_layers.append(global_pooling_layer())
        # Construct dense hidden layers for the DNN family.
        else:
            # Flatten structured DNN inputs before applying dense layers.
            if len(input_shape) > 1:
                model_layers.append(layers.Flatten())
            for hidden_dim in architecture["hidden_dims"]:
                model_layers.append(layers.Dense(
                    hidden_dim, 
                    activation=architecture["activation"], 
                    kernel_initializer=architecture["kernel_initializer"]
                ))
                # Append batch normalization only when enabled for dense hidden layers.
                if architecture["use_batch_norm"]:
                    model_layers.append(layers.BatchNormalization())

        # Retain the established child seeds for legacy and configured calls.
        dropout_stream = ("legacy", "dropout") if not architecture_kwargs else tuple(["dropout"])
        model_layers.extend([
            layers.Dropout(
                dropout_rate, 
                seed=derive_seed(seed, "classifier", model_type, *dropout_stream)
            ), 
            layers.Dense(
                class_num, 
                activation="softmax", 
                kernel_initializer=architecture.get("kernel_initializer", "glorot_uniform"), 
                dtype=stable_dtype
            )
        ])
        model = models.Sequential(model_layers)
    # Reject classifier families outside the supported implementations.
    else:
        raise ValueError(
            "model_type needs to be one of pretrained, hp-tuned, CNN, or DNN."
        )

    model.compile(**compile_args)
    # Reconstructed heads have new variable identities even when names/shapes match.
    # Preserve compatible state when a caller supplies an already built optimizer.
    model.optimizer = register_optimizer_variables(
        model.optimizer, 
        model.trainable_variables
    )

    # Print the constructed classifier architecture when requested.
    if verbose:
        model.summary()

    return model


def get_model(
    config: Config | dict[str, object] | int | None = None, 
    teacher_network: Any | None = None, 
    classifier_teacher_network: Any | None = None, 
    noise_teacher_network: Any | None = None, 
    **kwargs: object
) -> Any | dict[str, object]:
    """Build any classifier, VAE, or diffusion model used by the project.

    Pass a :class:`common.config.Config` object for configured experiments, or
    pass the same settings directly as keyword arguments.  The original
    ``get_model(class_num, model_type=...)`` classifier API remains supported.

    Args:
        config (Config | int | dict[str, object] | None): A complete config,
            legacy positional class count, compatible root mapping, or ``None``
            for direct keywords.
            Defaults to ``None``.
        teacher_network (tf.keras.Model | None): Runtime-only frozen teacher
            forwarded to a diffusion-classifier wrapper. In automatic
            continual distillation it is optional and applies only to task one.
            It is deliberately separate from ``Config`` so YAML serialization
            remains safe.
            Defaults to ``None``, providing no explicit initial teacher;
            continual automatic distillation can create later task teachers.
        classifier_teacher_network (tf.keras.Model | None): Runtime current-task
            classifier specialist, such as a compiled EfficientNet. Requires a
            DiffusionClassifier or V2 wrapper. Defaults to None.
        noise_teacher_network (tf.keras.Model | None): Runtime current-task native
            noise specialist. Defaults to None. Both specialists remain outside YAML.
        **kwargs (object): Direct selections such as ``model_name``/``name``,
            ``model_kwargs``, ``wrapper_name``, ``wrapper_kwargs``,
            ``classifier_name``, ``classifier_kwargs``, dataset shape/count
            values (including raw-image ``pad``), optimizer values, ``task``,
            ``loss_function``, summary/weight settings, and the documented
            legacy classifier options. Typed configured VAE/diffusion sections
            inherit dataset dimensions. Fresh and restored continual diffusion
            construction always passes raw ``num_classes=None``; a paired
            checkpoint's zero-based ``seen_classes`` mapping then replays the saved class
            growth before weights are loaded.

    Direct Defaults:
        ``task="legacy"`` selects ordinary construction; ``continual`` returns
        the classifier/replay bundle. ``model_name`` (aliases ``model_type``
        and ``name``) defaults to ``dit_classifier`` when
        ``with_classifier=True`` and ``diffusion_transformer`` otherwise.
        ``dataset_name="mnist"``, ``return_features=False``, and ``pad=0``
        supply class count, image geometry, and flattened width; explicit
        ``class_num``, ``image_shape``, and ``flat_dim`` replace those defaults.
        ``model_kwargs`` (alias ``kwargs``), ``wrapper_kwargs``, and
        ``classifier_kwargs`` default to empty mappings and are copied before
        use. ``wrapper_name=None`` infers the appropriate diffusion wrapper.
        ``classifier_name=None`` selects DNN for VAE replay and CNN otherwise.
        ``conv_base_name="Xception"`` selects the ImageNet backbone for pretrained
        classifiers; EfficientNetV2B0/B1/B2/B3/S/M/L are also supported. Config mode
        uses ``model.conv_base_name`` unless the matching model/classifier keyword
        mapping overrides it. Direct top-level settings override ``model_kwargs``.
        ``onehot_labels=False`` selects sparse classifier loss; conditioned
        VAEs require their separate one-hot conditioning inputs.
        ``loss_function="mse"`` selects mean squared error.
        ``show_network_summary=True`` prints architecture summaries after construction;
        continual learning APIs separately control summaries after expansion.
        ``weights_path=None`` skips initial weight restoration.
        Optimizer arguments follow ``_make_optimizer``; the optimizer name
        comes from ``optimizer_name`` or ``optimizer`` (default ``"adam"``).
        ``seed=None`` keeps unseeded behavior, ``dtype_policy`` retains the
        active Keras policy unless supplied, and ``deterministic_ops=False``
        leaves process-wide determinism unchanged. For continual generative
        families, ``use_buffer=False`` and
        ``use_generative_model_classifier=False`` select generative replay
        with an external classifier. ``use_distillation=False`` can also be
        enabled through ``continually_learn_kwargs`` (default empty mapping).
        The legacy positional classifier form follows ``_get_classifier_model``.

    Returns:
        tf.keras.Model | dict[str, object]: A constructed and compiled classifier,
            VAE, or diffusion wrapper; some wrappers build lazily on first use.
            Continual tasks return ``classifier``,
            ``classifier_name``, and ``generative_model``. A classifier-family
            ``model.name`` creates a classifier-only bundle; buffer replay and
            classifier-only bundles set ``generative_model`` to ``None``.
            Configured weights initialize the replay model when present,
            otherwise the returned classifier. For VAE continual replay, choose
            ``vae`` with an external classifier that grows as classes arrive.

    Raises:
        TypeError: If positional/direct options conflict or a model option is
            unsupported.
        ValueError: If a model, wrapper, optimizer, schedule, or architecture
            selection is unsupported, lacks required dataset sizing, or
            ``pad`` is negative/incompatible with the selected input type.
            Continual ``vae_classifier`` is rejected because its fixed attached
            head exposes classes outside the current task vocabulary.

    Side Effects:
        Configured runtime settings install global RNG/dtype/determinism
        controls before construction. Optimizer inference may update Config;
        requested weight paths are read and selected summaries are printed.
        Newly constructed optimizer state is not reused from a replaced head.
    """

    # Preserve the legacy positional class-count API.
    if isinstance(config, int):
        # Reject duplicate positional and keyword class counts.
        if "class_num" in kwargs:
            raise TypeError("class_num was supplied both positionally and by keyword.")
        kwargs = {"class_num": config, **kwargs}
        config = None

    # Convert compatible configuration mappings to typed configuration.
    if isinstance(config, dict):
        config = Config(**config)

    # Validate the task before runtime policy changes or model imports/builds.
    # Read the configured task when present; otherwise use the direct task or legacy default.
    task = normalize_training_task(
        config.training.task
        if config is not None
        else kwargs.get("task", "legacy")
    )
    data_contract = _resolve_dataset_options(config, kwargs)
    runtime_seed = data_contract["seed"]
    semantic_options = getattr(config, "semantic_consolidation", None)
    hybrid_tmcl = (
        task == "continual" and bool(getattr(semantic_options, "enabled", False))
        and getattr(semantic_options, "method", "hybrid") in ("hybrid", "hybrid_v2")
    )
    # Explicitly sized hybrid recipes can still reconstruct their historical fixed heads.
    hybrid_fixed_vocabulary = hybrid_tmcl and config.model.kwargs.get("num_classes") is not None

    # Configured factories own the policy. Internal direct calls preserve the
    # installed policy unless runtime controls were supplied explicitly.
    if config is not None or runtime_seed is not None or any(
        key in kwargs for key in ("seed", "dtype_policy", "deterministic_ops")
    ):
        # Configured runs own dtype and determinism; direct runs use their explicit overrides.
        configure_runtime(
            dtype_policy=config.training.dtype_policy if config is not None else kwargs.get(
                "dtype_policy", 
                tf.keras.mixed_precision.global_policy().name
            ), 
            deterministic_ops=config.training.deterministic_ops if config is not None else bool(
                kwargs.get("deterministic_ops", False)
            ), 
            seed=runtime_seed
        )
  
    legacy_keys = {
        "class_num", "model_type", "model_path", "dropout_rate", 
        "num_last_not_frozen", "resize", "compile_args", "conv_base_name", 
        "use_loaded_opt", "verbose", "architecture_kwargs", "seed", 
        "dtype_policy", "deterministic_ops"
    }

    # Route calls using only legacy classifier options to the original builder.
    if config is None and "class_num" in kwargs and set(kwargs) <= legacy_keys:
        legacy_type = kwargs.get("model_type", "CNN")

        # Use legacy construction only for classifier families.
        if str(legacy_type).lower() in _CLASSIFIER_MODELS:
            # Reject a teacher that this legacy classifier cannot consume.
            if any(value is not None for value in (
                teacher_network, classifier_teacher_network, noise_teacher_network
            )):
                raise ValueError("Runtime teachers require a diffusion model family.")

            legacy_kwargs = dict(kwargs)
            class_num = legacy_kwargs.pop("class_num")
            for runtime_key in ("dtype_policy", "deterministic_ops"):
                legacy_kwargs.pop(runtime_key, None)

            legacy_kwargs["seed"] = runtime_seed

            return _get_classifier_model(class_num, **legacy_kwargs)


    from autoencoder import VAEClassifier, VariationalAutoencoder

    from diffusion import (
        UNet, 
        UNetClassifier, 
        DiTClassifier, 
        DiTDecoder, 
        DiTEncoderDecoder, 
        DiTEncoderDecoderClassifier, 
        DiffusionTransformer, 
        DiffusionClassifier, 
        DiffusionClassifierV2, 
        DiffusionModel
    )


    using_typed_model_config = False
    # Resolve model settings from direct keyword arguments.
    if config is None:
        # Default to a classifier-capable diffusion network when with_classifier is enabled.
        default_model_name = "dit_classifier" if kwargs.get(
            "with_classifier", True
        ) else "diffusion_transformer"
        model_name = str(kwargs.get(
            "model_name", kwargs.get("model_type", kwargs.get("name"))
        ) or default_model_name).lower()
        dataset_name = kwargs.get("dataset_name", "mnist")
        return_features = kwargs.get("return_features", False)
        pad = kwargs.get("pad", 0)
        class_num, image_shape, flat_dim = get_dataset_spec(
            dataset_name, 
            return_features
        )
        dataset_class_num = class_num
        class_num = kwargs.get("class_num", class_num)
        image_shape = tuple(kwargs.get("image_shape", image_shape))
        flat_dim = kwargs.get("flat_dim", flat_dim)
        model_kwargs = deepcopy(
            kwargs.get("model_kwargs", kwargs.get("kwargs", {}))
        )
        wrapper_name = kwargs.get("wrapper_name")
        wrapper_kwargs = deepcopy(kwargs.get("wrapper_kwargs", {}))
        classifier_name = kwargs.get("classifier_name")
        classifier_kwargs = deepcopy(kwargs.get("classifier_kwargs", {}))
        trainset_len = kwargs.get("trainset_len")
        onehot_labels = data_contract["onehot_labels"]
        loss_function = kwargs.get("loss_function", "mse")
        show_network_summary = kwargs.get("show_network_summary", True)
        weights_path = kwargs.get("weights_path")

        # A direct continual bundle uses the same declared vocabulary as its learner.
        if task == "continual":
            schedule = data_contract["continual_kwargs"]
            class_order, _ = resolve_continual_schedule(
                schedule.get("class_num"), schedule.get("class_order"), 
                schedule.get("task_groups"), available_class_num=dataset_class_num, 
                task_size=schedule.get("task_size", 1), 
                class_order_mode=schedule.get("class_order_mode", "fixed"), 
                task_order_mode=schedule.get("task_order_mode", "fixed"), 
                seed=runtime_seed
            )
            class_num = len(class_order)

        for key in (
            "model_path", "dropout_rate", "num_last_not_frozen", "resize", 
            "compile_args", "use_loaded_opt", "architecture_kwargs"
        ):
            # Forward documented classifier shortcuts into model options.
            if key in kwargs:
                model_kwargs[key] = kwargs[key]
        # A backbone shortcut targets classifiers, never the raw replay network.
        if "conv_base_name" in kwargs and model_name in _CLASSIFIER_MODELS:
            model_kwargs["conv_base_name"] = kwargs["conv_base_name"]
    # Resolve model settings from typed project configuration.
    else:
        dataset_name = config.dataset.name
        return_features = config.dataset.return_features
        pad = config.dataset.pad
        class_num, image_shape, flat_dim = get_dataset_spec(
            dataset_name, 
            return_features
        )
        trainset_len = config.dataset.trainset_len
        onehot_labels = config.dataset.onehot_labels
        loss_function = config.model.loss_function
        # Size continual heads from the validated selected-class schedule.
        if task == "continual":
            # Prefer the continual seed override and fall back to the training seed.
            continual_seed = config.continually_learn.seed if config.continually_learn.seed is not None \
                            else config.training.seed
            class_order, _ = resolve_continual_schedule(
                config.continually_learn.class_num, 
                config.continually_learn.class_order, 
                config.continually_learn.task_groups, 
                available_class_num=class_num, 
                task_size=config.continually_learn.task_size, 
                class_order_mode=config.continually_learn.class_order_mode, 
                task_order_mode=config.continually_learn.task_order_mode, 
                seed=continual_seed
            )
            class_num = len(class_order)
        show_network_summary = bool(config.training.verbose) if hybrid_tmcl else config.model.show_network_summary
        weights_path = config.model.weights_path
        classifier_name = config.model.classifier_name
        classifier_kwargs = deepcopy(config.model.classifier_kwargs)

        # An omitted family retains the legacy DiT choice without hiding explicit options.
        if config.model.name is None:
            model_name = "dit_classifier" if config.model.with_classifier else "diffusion_transformer"
        # An explicit family takes precedence over the legacy classifier flag.
        else:
            model_name = str(config.model.name).lower()
        wrapper_name = config.model.wrapper_name
        # Give generic model options precedence when explicitly supplied.
        if config.model.kwargs:
            model_kwargs = deepcopy(config.model.kwargs)
        # Otherwise obtain options from the matching typed model section.
        else:
            section_name = _MODEL_SECTION_NAMES.get(model_name)
            using_typed_model_config = section_name is not None
            # Read a recognized typed model section; classifier-only families use empty options.
            model_kwargs = getattr(config.model, section_name).kwargs() \
                if section_name is not None else {}

        # Give generic wrapper options precedence when explicitly supplied.
        if config.model.wrapper_kwargs:
            wrapper_kwargs = deepcopy(config.model.wrapper_kwargs)
        # Otherwise obtain options from the matching typed wrapper section.
        else:
            # Classifier networks default to classifier wrappers; generators use DiffusionModel.
            default_wrapper_name = "diffusion_classifier" \
                if model_name in _DIFFUSION_CLASSIFIER_MODELS \
                else "diffusion_model"
            # Resolve a wrapper section only for diffusion families.
            wrapper_section_name = str(
                wrapper_name or default_wrapper_name
            ).lower() if model_name in _DIFFUSION_MODELS else None
            # Look up the selected wrapper section when its name exists.
            wrapper_section = getattr(
                config.model, wrapper_section_name, None
            ) if wrapper_section_name is not None else None
            # Use typed wrapper arguments when available; otherwise retain empty defaults.
            wrapper_kwargs = wrapper_section.kwargs() \
                if wrapper_section is not None else {}

    wrapper_name = None if wrapper_name is None else str(wrapper_name).lower()
    classifier_name = None if classifier_name is None else str(classifier_name).lower()

    # Reject continual VAEClassifier because its fixed head would expose future classes.
    if task == "continual" and model_name == "vae_classifier":
        raise ValueError(
            "Continual VAEClassifier is unsupported because its attached "
            "full-class head exposes future logits. Use model_name='vae' "
            "with the learner's expanding external classifier."
        )

    pad = int(pad)
    # Keep the frequent invalid padding case explicit at the public boundary.
    if pad < 0:
        raise ValueError("pad must be nonnegative.")

    # Resolve the automatic previous-task teacher mode for continual wrappers.
    if config is not None:
        continual_self_distillation = bool(
            task == "continual"
            and config.continually_learn.use_distillation
        )
    # Direct mode reads continual-only options from the canonical nested map.
    else:
        continual_options = kwargs.get("continually_learn_kwargs", {})
        # Read nested continual options only from a mapping; otherwise use empty defaults.
        continual_options = continual_options \
            if isinstance(continual_options, Mapping) else {}
        continual_self_distillation = bool(
            task == "continual" and (
                kwargs.get("use_distillation", False)
                or continual_options.get("use_distillation", False)
            )
        )

    # Prevent image padding from being applied to saved feature vectors.
    if pad and return_features:
        raise ValueError("pad is not supported for saved feature inputs.")
    # Reject saved features for families whose constructors require images.
    if return_features and model_name in (
        _DIFFUSION_MODELS | {"cnn", "pretrained"}
    ):
        raise ValueError(
            f"return_features is not supported for model {model_name!r}."
        )
    # Keep pretrained image geometry unchanged.
    if pad and model_name in {"pretrained", "hp-tuned"}:
        raise ValueError("pad is not supported for pretrained/hp-tuned models.")
    # Propagate raw-image padding into model input dimensions.
    if pad > 0:
        image_shape = (
            image_shape[0] + 2 * pad, 
            image_shape[1] + 2 * pad, 
            image_shape[2]
        )
        flat_dim = image_shape[0] * image_shape[1] * image_shape[2]

    # Runtime teachers require diffusion wrappers; classifier slots are checked below.
    if any(value is not None for value in (
        teacher_network, classifier_teacher_network, noise_teacher_network
    )) and model_name not in _DIFFUSION_MODELS:
        raise ValueError(
            "teacher_network requires a diffusion model family."
        )

    optimizer_options = dict(kwargs)
    optimizer_options.pop("trainset_len", None)
    # Separate the model-family alias from the optimizer's own name field.
    optimizer_options.pop("name", None)
    optimizer_options["name"] = kwargs.get(
        "optimizer_name", kwargs.get("optimizer", "adam")
    )


    def build_classifier(
        options: Mapping[str, object], 
        name: str
    ) -> Any:
        """Build one configured standalone classifier.

        Captures the resolved class count, geometry, seed, target encoding, and
        optimizer settings from ``get_model``. Constructor mappings are copied;
        CNN/DNN input shapes default to the resolved image/feature dimensions.

        Args:
            options (Mapping[str, object]): Overrides for the matching
                ``_get_classifier_model`` arguments/defaults. ``class_num`` is
                ignored in favor of the outer resolved count. Missing or
                ``None`` architecture/compile mappings become empty mappings;
                compile overrides replace inferred loss, optimizer, or metrics.
            name (str): ``"cnn"``, ``"dnn"``, ``"pretrained"``, or
                ``"hp-tuned"`` classifier family.

        Returns:
            tf.keras.Model: Built and compiled classifier.

        Raises:
            TypeError: If options contain unsupported constructor keys.
            ValueError: If pretrained inputs lack three channels or model/
                optimizer construction receives incompatible settings.
        """

        options = deepcopy(options)
        options.pop("class_num", None)
        model_path = options.pop("model_path", "")
        dropout_rate = options.pop("dropout_rate", 0.)
        num_last_not_frozen = options.pop("num_last_not_frozen", 3)
        resize = options.pop("resize", (299, 299))
        conv_base_name = options.pop(
            "conv_base_name", 
            config.model.conv_base_name if config is not None else kwargs.get(
                "conv_base_name", 
                "Xception"
            )
        )
        architecture_kwargs = deepcopy(
            options.pop("architecture_kwargs", {}) or {}
        )
        compile_args = deepcopy(options.pop("compile_args", {}) or {})
        use_loaded_opt = options.pop("use_loaded_opt", False)

        # Reject classifier options not consumed by this builder.
        if options:
            raise TypeError(
                f"Unsupported {name} model options: {sorted(options)}"
            )

        # Supply the resolved flattened input width to dense classifiers.
        if name == "dnn":
            architecture_kwargs = {
                "input_shape": tuple([flat_dim]), 
                **architecture_kwargs
            }
        # Supply the resolved image shape to convolutional classifiers.
        elif name == "cnn":
            architecture_kwargs = {
                "input_shape": image_shape, 
                **architecture_kwargs
            }
        # Enforce the three-channel input contract of ImageNet backbones.
        elif name == "pretrained" and image_shape[-1] != 3:
            raise ValueError(
                "The pretrained classifier requires three-channel inputs."
            )

        # Choose categorical cross-entropy for one-hot targets and sparse loss for IDs.
        loss = "categorical_crossentropy" if onehot_labels else \
            "sparse_categorical_crossentropy"
        compile_args = {
            "optimizer": _make_optimizer(
                config, 
                trainset_len=trainset_len, 
                **optimizer_options
            ), 
            "loss": loss, 
            "metrics": ["accuracy"], 
            **compile_args
        }

        return _get_classifier_model(
            class_num, 
            model_type=name, 
            model_path=model_path, 
            dropout_rate=dropout_rate, 
            num_last_not_frozen=num_last_not_frozen, 
            conv_base_name=conv_base_name, 
            resize=resize, 
            compile_args=compile_args, 
            use_loaded_opt=use_loaded_opt, 
            architecture_kwargs=architecture_kwargs, 
            verbose=0, 
            seed=runtime_seed
        )


    def build_selected(name: str) -> Any:
        """Build the selected raw family and, when needed, its wrapper.

        Uses copied outer model/wrapper options and the resolved geometry,
        optimizer, seed, class count, teacher, and target encoding. Classifier
        families use ``build_classifier``; VAEs receive dense dimensions;
        diffusion backbones are wrapped according to the selected wrapper mode.

        Args:
            name (str): Normalized classifier, VAE, or diffusion family accepted
                by ``get_model``. Aliases are resolved by that enclosing API.

        Returns:
            tf.keras.Model: Compiled classifier, VAE, or diffusion wrapper with
            fresh optimizer state. Lazy wrappers may not yet have built weights.

        Raises:
            ValueError: If family/wrapper/teacher settings are incompatible.
            TypeError: If constructor options are unsupported.
        """

        selected_kwargs = deepcopy(model_kwargs)
        # Delegate standalone classifier families to their shared builder.
        if name in _CLASSIFIER_MODELS:
            return build_classifier(options=selected_kwargs, name=name)

        optimizer = _make_optimizer(
            config, 
            trainset_len=trainset_len, 
            **optimizer_options
        )
        # Prepare the common VAE dimensions and compilation settings.
        if name in _VAE_MODELS:
            selected_kwargs.pop("class_num", None)
            selected_kwargs.pop("compile", None)

            # Replace typed ``None`` with the authoritative runtime seed.
            if selected_kwargs.get("seed") is None:
                selected_kwargs["seed"] = runtime_seed
            # Make dataset-derived width authoritative for typed sections.
            if using_typed_model_config:
                selected_kwargs["data_dim"] = flat_dim
            # Preserve a direct data width while providing a dataset default.
            else:
                selected_kwargs.setdefault("data_dim", flat_dim)

            vae_compile_args = {
                "optimizer": optimizer, 
                "loss": loss_function, 
                **deepcopy(selected_kwargs.pop("compile_args", {}) or {})
            }

            # Construct the joint VAE-classifier family.
            if name == "vae_classifier":
                selected_kwargs.pop("conditioned", None)
                selected_classifier_name = classifier_name or "dnn"
                classifier = build_classifier(
                    options=classifier_kwargs, 
                    name=selected_classifier_name
                )

                return VAEClassifier(
                    class_num=class_num, 
                    classifier=classifier, 
                    compile_args=vae_compile_args, 
                    **selected_kwargs
                )

            conditioned = selected_kwargs.pop(
                "conditioned", task == "continual"
            )
            # Require class conditioning for generative replay.
            if task == "continual" and not conditioned:
                # Supply the required conditioning automatically in typed mode.
                if using_typed_model_config:
                    conditioned = True
                # Respect direct explicit input by rejecting incompatible mode.
                else:
                    raise ValueError("Continual VAE replay requires conditioned=True.")

            # Attach a class width only when the VAE uses class conditioning.
            model = VariationalAutoencoder(
                conditioned=conditioned, 
                class_num=class_num if conditioned else None, 
                compile=False, 
                **selected_kwargs
            )
            model.compile(**vae_compile_args)

            return model

        # Reject model names outside classifier, VAE, and diffusion families.
        if name not in _DIFFUSION_MODELS:
            raise ValueError("Unsupported model type: " + name)

        diffusion_compile_args = deepcopy(
            selected_kwargs.pop("compile_args", {}) or {}
        )
        continual_diffusion = str(task).lower() == "continual"
        saved_seen_classes = wrapper_kwargs.get("seen_classes") or {}
        restoring_dynamic_diffusion = bool(saved_seen_classes)
        dynamic_vocabulary = not hybrid_fixed_vocabulary and (
            continual_diffusion or restoring_dynamic_diffusion
            or (using_typed_model_config and selected_kwargs.get("num_classes") is None)
        )
        # A growing head receives its columns in the learner's task order.
        dataset_dimensions = {
            "num_classes": None if dynamic_vocabulary else class_num, 
            "image_size": image_shape[0], 
            "channels": image_shape[-1]
        }

        # Make every dataset-derived diffusion dimension authoritative in typed mode.
        if using_typed_model_config:
            selected_kwargs.update(dataset_dimensions)
        # Preserve direct dimensions while supplying missing dataset defaults.
        else:
            for key, value in dataset_dimensions.items():
                selected_kwargs.setdefault(key, value)
            # Dynamic construction replays any saved width from seen_classes.
            if restoring_dynamic_diffusion or continual_diffusion:
                selected_kwargs["num_classes"] = dataset_dimensions[
                    "num_classes"
                ]

        # Infer the geometry required by a standalone decoder.
        if name == "dit_decoder":
            # Reject encoder aggregation options without an attached encoder.
            if selected_kwargs.get("feature_aggregation_ids_dict") or \
            selected_kwargs.get("cross_attention_aggregation_ids_dict"):
                raise ValueError(
                    "Standalone dit_decoder cannot use encoder aggregation; "
                    "use dit_encoder_decoder instead."
                )

            patch_size = selected_kwargs.get("patch_size", 2)

            # Infer the decoder's source grid from image and patch sizes.
            if selected_kwargs.get("encoder_output_grid_size") is None:
                selected_kwargs["encoder_output_grid_size"] = (
                    image_shape[0] // patch_size
                )

            # Default decoder source width to the transformer embedding width.
            if selected_kwargs.get("encoder_output_dim") is None:
                selected_kwargs["encoder_output_dim"] = selected_kwargs.get(
                    "dim", 32
                )

            # Enforce standalone-decoder conditioning settings in typed mode.
            if using_typed_model_config:
                selected_kwargs["decoder_separate_cond"] = True
                selected_kwargs["shift_inputs"] = False
                selected_kwargs["use_causal_mask"] = False
            # Provide safe standalone defaults without overriding direct choices.
            else:
                selected_kwargs.setdefault("decoder_separate_cond", True)
                selected_kwargs.setdefault("shift_inputs", False)
                selected_kwargs.setdefault("use_causal_mask", False)
        # Keep attached decoders on the existing non-shifted default.
        elif name in {
            "dit_encoder_decoder", "dit_encoder_decoder_classifier"
        }:
            decoder_kwargs = selected_kwargs.get("decoder_kwargs") or {}
            decoder_kwargs.setdefault("shift_inputs", False)
            selected_kwargs["decoder_kwargs"] = decoder_kwargs

        network_types = {
            "diffusion_transformer": DiffusionTransformer, 
            "dit_classifier": DiTClassifier, 
            "dit_decoder": DiTDecoder, 
            "dit_encoder_decoder": DiTEncoderDecoder, 
            "dit_encoder_decoder_classifier": DiTEncoderDecoderClassifier, 
            "unet": UNet, 
            "unet_classifier": UNetClassifier
        }
        # Replace typed ``None`` before raw-network sublayers are constructed.
        if selected_kwargs.get("seed") is None:
            selected_kwargs["seed"] = runtime_seed

        # The native transformer loader restores numeric depth keys after JSON/YAML transport.
        if issubclass(network_types[name], DiffusionTransformer):
            network = network_types[name].from_config(selected_kwargs)
        # Convolutional constructors already normalize their native routing mappings.
        else:
            network = network_types[name](**selected_kwargs)

        selected_wrapper_name = wrapper_name
        selected_wrapper_kwargs = deepcopy(wrapper_kwargs)

        # Wrapper noising, label dropout, replay sampling, and inference all
        # inherit the canonical experiment seed unless explicitly overridden.
        if selected_wrapper_kwargs.get("seed") is None:
            selected_wrapper_kwargs["seed"] = runtime_seed
        # Resolve the typed automatic value after the raw timestep count is known.
        if selected_wrapper_kwargs.get("test_steps") is None:
            selected_wrapper_kwargs["test_steps"] = min(50, network.timesteps)
        # Select the wrapper implied by the raw network family.
        if selected_wrapper_name is None:
            # Infer a classifier wrapper for classifier networks and a generator wrapper otherwise.
            selected_wrapper_name = "diffusion_classifier" \
                if name in _DIFFUSION_CLASSIFIER_MODELS else "diffusion_model"
        # Prevent classifier wrappers from receiving generator-only networks.
        if selected_wrapper_name in _DIFFUSION_CLASSIFIER_WRAPPERS \
        and name not in _DIFFUSION_CLASSIFIER_MODELS:
            raise ValueError(
                f"Wrapper {selected_wrapper_name!r} requires a classifier network."
            )

        # A pure denoising wrapper has no classifier teacher slot.
        if classifier_teacher_network is not None \
        and selected_wrapper_name not in _DIFFUSION_CLASSIFIER_WRAPPERS:
            raise ValueError("classifier_teacher_network requires a DiffusionClassifier wrapper.")

        # Keep live teacher objects out of serializable wrapper configuration.
        for role_name, teacher in (
            ("teacher_network", teacher_network), 
            ("classifier_teacher_network", classifier_teacher_network), 
            ("noise_teacher_network", noise_teacher_network)
        ):
            # Explicit live teachers bypass the copied serializable options.
            if teacher is not None:
                selected_wrapper_kwargs[role_name] = teacher

        # Permit task one to train before an automatic past-version teacher exists.
        if continual_self_distillation:
            selected_wrapper_kwargs["defer_teacher"] = True

        # Resolve automatic null masking from the raw network's CFG convention.
        if selected_wrapper_name == "diffusion_classifier_v2":
            selected_wrapper_kwargs["mask_by_nulls"] = False
        # Infer null masking independently of classifier input conditioning.
        elif selected_wrapper_name in _DIFFUSION_CLASSIFIER_WRAPPERS \
        and selected_wrapper_kwargs.get("mask_by_nulls") is None:
            selected_wrapper_kwargs["mask_by_nulls"] = bool(network.use_cfg)

        wrapper_types = {
            "diffusion_classifier": DiffusionClassifier, 
            "diffusion_classifier_v2": DiffusionClassifierV2, 
            "diffusion_model": DiffusionModel
        }
        wrapper_type = wrapper_types.get(selected_wrapper_name)
        # Reject wrapper names outside the three supported implementations.
        if wrapper_type is None:
            raise ValueError(
                "Unsupported model wrapper: " + str(selected_wrapper_name)
            )
        model = wrapper_type(
            network=network, 
            **selected_wrapper_kwargs
        )

        model.compile(**{
            "optimizer": optimizer, 
            "loss": loss_function, 
            **diffusion_compile_args
        })

        return model


    def finalize_selected(selected_model: Any) -> Any:
        """Optionally summarize and initialize a selected model from weights.

        Captures ``weights_path`` and ``show_network_summary`` from the factory.
        An unbuilt VAE receives a correctly shaped dummy input before loading;
        summaries use the wrapper when built and built components otherwise.
        A missing weight path leaves initialization unchanged. Loading mutates
        the selected model and summary requests print to standard output.

        Args:
            selected_model (tf.keras.Model): Newly constructed model.

        Returns:
            tf.keras.Model: The same model after optional weight loading.

        Raises:
            ValueError: If the selected model cannot be built/summarized or the weight shapes do not match its topology.
            OSError: If the configured weight file cannot be read.
        """

        # Build an uninitialized VAE before loading shape-dependent weights.
        if weights_path is not None \
        and isinstance(selected_model, VariationalAutoencoder) \
        and not getattr(selected_model, "built", False):
            import tensorflow as tf


            input_dtype = tf.as_dtype(selected_model.compute_dtype)
            x = tf.zeros((1, flat_dim), dtype=input_dtype)
            # Supply one-hot conditioning to conditioned VAEs; use inputs alone otherwise.
            inputs = (
                x, 
                tf.one_hot([0], class_num, dtype=input_dtype)
            ) if selected_model.conditioned else x

            selected_model(inputs, training=False)

        # Print the most useful available architecture summary when requested.
        if show_network_summary:
            # Summarize the wrapper directly once it is built.
            if getattr(selected_model, "built", False):
                selected_model.summary()
            # Fall back to built subcomponent summaries for lazy wrappers.
            else:
                summarized = False
                for attribute in (
                    "network", "encoder", 
                    "decoder", "classifier"
                ):
                    component = getattr(selected_model, attribute, None)
                    # Summarize each built component that exposes Keras summary.
                    if component is not None and getattr(component, "built", False) \
                    and hasattr(component, "summary"):
                        component.summary()
                        summarized = True

                # Let Keras report the wrapper when no component was available.
                if not summarized:
                    selected_model.summary()

        # Restore configured weights after the model has been initialized.
        if weights_path is not None:
            selected_model.load_weights(weights_path)

        return selected_model


    # Return the classifier/generator bundle required by continual learning.
    if task == "continual":
        # Return classifier-only continual bundles without a replay model.
        if model_name in _CLASSIFIER_MODELS:
            classifier = finalize_selected(build_selected(model_name))
            return {
                "classifier": classifier, 
                "classifier_name": model_name, 
                "generative_model": None
            }

        # Default VAE replay to a dense classifier and image replay to a CNN.
        selected_classifier_name = classifier_name or (
            "dnn" if model_name in _VAE_MODELS else "cnn"
        )
        # Keep continual pretrained classifiers on their required geometry.
        if pad and selected_classifier_name in {"pretrained", "hp-tuned"}:
            raise ValueError(
                "pad is not supported for pretrained/hp-tuned classifiers."
            )

        # Configured continual runs read their buffer flag; direct runs use the keyword flag.
        use_buffer = config.continually_learn.use_buffer \
                    if config is not None else kwargs.get("use_buffer", False)
        # Dynamic checkpoints need their paired persisted label mapping; fixed hybrid heads do not.
        if not use_buffer and weights_path is not None \
        and not hybrid_fixed_vocabulary \
        and model_name in _DIFFUSION_MODELS \
        and not wrapper_kwargs.get("seen_classes"):
            raise ValueError(
                "Continual diffusion weights require a paired config "
                "containing seen_classes."
            )
        classifier = build_classifier(
            options=classifier_kwargs, 
            name=selected_classifier_name
        )
        # Skip generator construction for buffer replay; build it for generative replay.
        generative_model = None if use_buffer else build_selected(model_name)
        # Apply configured weights to the classifier in buffer-only mode.
        if generative_model is None:
            classifier = finalize_selected(classifier)
        # Otherwise apply configured weights to the replay model.
        else:
            generative_model = finalize_selected(generative_model)

            # Restore a paired classifier weight path only when it is recorded in a Config.
            classifier_weights_path = config.hpo.get(
                "classifier_weights_path"
            ) if config is not None else None
            # Read attached-classifier selection from Config or the direct keyword flag.
            use_replay_classifier = (
                config.continually_learn.use_generative_model_classifier
                if config is not None
                else bool(kwargs.get("use_generative_model_classifier", False))
            )
            # Restore the separately trained classifier paired with replay weights.
            if classifier_weights_path is not None and not use_replay_classifier:
                classifier.load_weights(classifier_weights_path)

        return {
            "classifier": classifier, 
            "classifier_name": selected_classifier_name, 
            "generative_model": generative_model
        }

    return finalize_selected(build_selected(model_name))


def expand_classifier_head(
    model: tf.keras.Model, 
    class_num: int
) -> tf.keras.Model:
    """Grow a classifier Dense head while retaining its learned columns.

    The supported model is a built, serializable Functional or Sequential graph
    with one input and one rank-two output supplied directly by its final Dense
    layer. The head must use a bias and must not use LoRA or quantization. The
    cloned trunk is independent of the source and preserves layer names, dtype,
    configuration, and trainability. New head columns retain their initializer.
    No source weights, optimizer state, or compile configuration are changed.

    Args:
        model (tf.keras.Model): Source classifier with a standard Dense head.
        class_num (int): Total destination class count, at least the old width.
            Existing classes keep the same leading output indices.

    Returns:
        expanded_model (tf.keras.Model): The original model when the width is
            unchanged, otherwise an independent, uncompiled Keras graph. Compile
            a grown model with a suitable optimizer before training. The optional
            ``preserve_slot_prefixes`` mode of ``register_optimizer_variables``
            can migrate the old optimizer to its trainable variables.

    Raises:
        ValueError: If the model topology or head is unsupported, the requested
            width would shrink the head, or a layer cannot be reconstructed.
    """

    graph_type = type(model)
    is_functional = (
        graph_type.__name__ == "Functional" and
        graph_type.__module__.startswith("keras.")
    )
    # Restrict reconstruction to the built graph types supported by this helper.
    if not (graph_type is tf.keras.Sequential or is_functional) or not model.built:
        raise ValueError("Head expansion requires a built Functional or Sequential model.")
    # A single class vocabulary requires one input tensor and one output tensor.
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Head expansion requires one model input and one model output.")
    # Custom head layers require their own expansion contract.
    if not model.layers or type(model.layers[-1]) is not tf.keras.layers.Dense:
        raise ValueError("Head expansion requires a final standard Dense classifier layer.")

    head = model.layers[-1]
    output = model.outputs[0]
    # Accept a batch of class scores emitted directly by the terminal Dense.
    if len(output.shape) != 2 or output._keras_history.operation is not head:
        raise ValueError("The model output must be supplied directly by its final Dense head.")
    # Prefix copying supports exactly the ordinary floating kernel and bias.
    if not head.use_bias or getattr(head, "lora_rank", None) is not None \
    or getattr(head, "quantization_mode", None) is not None or len(head.weights) != 2:
        raise ValueError("Head expansion requires an unquantized Dense kernel and bias without LoRA.")
    # Expanding a shared head could change other uses of its output width.
    if len(head._inbound_nodes) != 1:
        raise ValueError("Head expansion does not support a reused output Dense layer.")
    # Preserve all learned class indices and reject inexact width requests.
    if isinstance(class_num, bool) or not isinstance(class_num, Integral) \
    or class_num < head.units:
        raise ValueError("class_num must be an integer at least as large as the existing head.")
    # A validated unchanged vocabulary keeps its model, compilation, and optimizer.
    if class_num == head.units:
        return model

    # Architecture-only reconstruction leaves compilation to the caller. Keras
    # clone_model also reconstructs compiled optimizer/loss state in Keras 3.
    config = deepcopy(model.get_config())
    for layer_config in config["layers"]:
        # Change only the serialized output head; all other settings survive.
        if layer_config["config"]["name"] == head.name:
            layer_config["config"]["units"] = int(class_num)
            break
    else:
        raise ValueError("The output Dense head is missing from the serialized graph.")
    expanded = graph_type.from_config(config)
    copy_model(model, expanded)
    return expanded


def copy_model(
    prev_model: tf.keras.Model, 
    new_model: tf.keras.Model, 
    allow_truncate: bool = False
) -> None:
    """Copy a classifier while preserving its existing softmax-head prefix.

    All non-final layers receive exact copies of their predecessors' weights.
    The old output weights and biases are copied into the matching leading
    columns of ``new_model``; every newly added class retains its initializer.
    Optimizer state is not copied. All shapes and the output width are checked
    before changing destination weights, so an incompatible architecture leaves
    the destination unchanged.

    Args:
        prev_model (tf.keras.Model): Built source classifier with ``L`` layers
            and final kernel shape ``[..., old_classes]``.
        new_model (tf.keras.Model): Built destination with the same ``L`` layer
            count and final width at least ``old_classes``. Corresponding
            non-final layer weight shapes must match.
        allow_truncate (bool): Copy only the destination-width prefix when the
            source is a full-width initializer.
            Defaults to ``False``.

    Returns:
        result (None): ``new_model`` is modified in place. Weight values are
            converted to each destination variable's dtype by Keras.

    Raises:
        ValueError: If layer counts, corresponding weights, or output-head
            widths are incompatible, a model has no layers, or the final layer
            does not expose one rank-two kernel and one rank-one bias.
    """

    layers_num = len(prev_model.layers)
    # Require matching layer structures before copying classifier weights.
    if layers_num == 0 or layers_num != len(new_model.layers):
        raise ValueError("Source and destination models must have equal layer counts.")

    source_weights = [layer.get_weights() for layer in prev_model.layers]
    destination_weights = [layer.get_weights() for layer in new_model.layers]
    # Validate every shared layer before copying any learned state.
    for old_weights, new_weights in zip(source_weights[:-1], destination_weights[:-1]):
        # An incompatible trunk must fail before any earlier layer is assigned.
        if len(old_weights) != len(new_weights) or any(
            old.shape != new.shape for old, new in zip(old_weights, new_weights)
        ):
            raise ValueError("Corresponding non-final layer weight shapes must match.")

    # The supported classifier head is a Dense kernel and its bias.
    for head in (source_weights[-1], destination_weights[-1]):
        # Output width and bias length must agree within both candidate heads.
        if len(head) != 2 or head[0].ndim != 2 or head[1].ndim != 1 \
        or head[0].shape[-1] != head[1].shape[0]:
            raise ValueError("Classifier heads must contain one Dense kernel and bias.")

    old_last_layer_weights, old_last_layer_bias = source_weights[-1]
    new_last_layer_weights, new_last_layer_bias = destination_weights[-1]
    # Class expansion may change only the output axis of the Dense kernel.
    if old_last_layer_weights.shape[0] != new_last_layer_weights.shape[0]:
        raise ValueError("Classifier head input widths must match.")

    old_width = old_last_layer_bias.shape[0]
    # A truncating initializer must already contain every destination class.
    if allow_truncate and old_width < new_last_layer_bias.shape[0]:
        raise ValueError(
            "A truncating initializer must cover every destination class."
        )
    # Refuse to truncate learned classes when a destination head is too narrow.
    if new_last_layer_bias.shape[0] < old_width and not allow_truncate:
        raise ValueError("Destination classifier head is narrower than the source.")

    copy_width = min(old_width, new_last_layer_bias.shape[0])
    new_last_layer_weights[..., :copy_width] = old_last_layer_weights[
        ..., :copy_width
    ]
    new_last_layer_bias[:copy_width] = old_last_layer_bias[:copy_width]

    # All compatibility checks succeeded; copy the shared trunk and prepared head.
    for layer, weights in zip(new_model.layers[:-1], source_weights[:-1]):
        layer.set_weights(weights)
    new_model.layers[-1].set_weights([new_last_layer_weights, new_last_layer_bias])
