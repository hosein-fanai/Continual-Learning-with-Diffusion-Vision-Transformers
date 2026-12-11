"""Initialize notebook paths, plot outputs, extract features, and persist samples.

The plotting helpers display figures or save static images, CSV histories, and
GIF trajectories. Replay evaluators can use a fitted CNN or DNN and its frozen
hidden features. The Xception feature exporter can save label-split metadata.
Numeric sample archives default to non-pickled storage;
legacy object arrays require explicit trust opt-in when loading. File writers
use their supplied paths and generally expect parent directories to exist.
"""

from __future__ import annotations

import numpy as np

import os

import json

import warnings

from pathlib import Path
from runpy import run_path

from collections.abc import Iterable, Mapping, Sequence


models_path = "./files/models"


def init(gpu_mem_limit: int | None = None) -> None:
    """Set notebook import paths and load TensorFlow for an existing checkout.

    Resolve the checkout from this module, change the working directory to its
    root, and add the root and ``files/notebooks`` to ``sys.path`` without
    duplicate entries. Reuse the shared standard-library notebook path setup
    before importing TensorFlow through Python's normal module cache.

    Args:
        gpu_mem_limit (int | None): Optional TensorFlow logical-device memory
            limit in MB for the first physical GPU. The default ``None`` skips
            device configuration. A host without a GPU also skips this step.
            Call before GPU initialization to apply the limit. If TensorFlow
            raises RuntimeError during configuration, this helper prints the
            error and returns.

    Returns:
        None: The working directory and import paths point to the checkout.

    Raises:
        OSError: The shared initializer cannot be read or the checkout cannot
            become the working directory.
        ImportError: TensorFlow or one of its dependencies is unavailable.
    """

    run_path(
        str(Path(__file__).resolve().parents[1] / "files" / "notebooks" / "init.py"), 
        run_name="init"
    )

    import tensorflow as tf


    if gpu_mem_limit is not None:
        # Enable incremental allocation only when a GPU is available.
        if gpus:=tf.config.list_physical_devices("GPU"):
            try:
                tf.config.set_logical_device_configuration(
                    gpus[0], 
                    [tf.config.LogicalDeviceConfiguration(memory_limit=gpu_mem_limit)]
                )
            except RuntimeError as e:
                print(e)
                print("Could not limit gpu memory.")


def _save_evaluation_network(model: object, path: Path) -> Path:
    """Publish a complete Keras model only after serialization succeeds."""

    from tempfile import TemporaryDirectory


    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        model.save(candidate)
        candidate.replace(path)
    return path


def create_pretrained_network(
    x_train: np.ndarray, y_train: np.ndarray, path: str | os.PathLike[str], class_num: int, 
    network_type: str = "CNN", epochs: int = 10, batch_size: int = 128, 
    validation_data: tuple[np.ndarray, np.ndarray] | None = None, 
    model_kwargs: Mapping[str, object] | None = None, fit_kwargs: Mapping[str, object] | None = None, 
    input_scale: float = 1., input_offset: float = 0., shuffle_buffer: int | None = None, 
    verbose: bool | int = 1, seed: int | None = None, **validation_options: object
) -> Path:
    """Fit an independent CNN or DNN on supplied arrays and save the complete classifier.

    ``path`` is a .keras or .h5 file. Outputs are probabilities in original
    class-ID order. Supply sparse IDs or full-width one-hot targets and use the
    same encoding for validation. No dataset or test split is loaded here.
    ``network_type``, ``class_num``, and ``model_kwargs`` select the classifier
    through :func:`common.model_builder.get_model`. Model options include
    ``architecture_kwargs``, ``dropout_rate``, and Keras ``compile_args``.
    A DNN defaults to a 128-unit hidden layer for feature extraction.

    ``input_scale`` and ``input_offset`` implement ``x * scale + offset`` in
    the saved graph. Supply arrays in the same coordinates used for inference.
    CNN inputs can be grayscale images without their trailing channel axis.
    ``epochs``, ``batch_size``, ``validation_data`` and additional ``fit_kwargs``
    (e.g. callbacks) go to Keras fit. ``shuffle_buffer=None`` passes arrays
    directly to Keras. A buffer size uses the project's seeded dataset pipeline
    with partial batches retained and validation in its original order.
    ``verbose`` controls training output. ``seed`` configures the builder's seed.
    Optional ``validation_split`` reserves a stratified fraction of the supplied
    training rows. An ``early_stopping`` mapping configures a fresh Keras
    EarlyStopping callback. Returns the fitted classifier's path.
    """

    path = Path(path)
    # Fail before a potentially long fit when Keras could not load the saved file.
    if path.suffix not in {".keras", ".h5", ".hdf5"}:
        raise ValueError("The classifier path must name a .keras or .h5 model file.")
    classifier = _fit_evaluation_classifier(
        x_train, y_train, class_num, network_type, epochs, batch_size, validation_data, model_kwargs, 
        fit_kwargs, input_scale, input_offset, shuffle_buffer, isolated_seed=False, 
        verbose=verbose, seed=seed, **validation_options
    )
    return _save_evaluation_network(classifier, path)


def _fit_evaluation_classifier(
    x_train: np.ndarray, y_train: np.ndarray, class_num: int, network_type: str = "CNN", 
    epochs: int = 10, batch_size: int = 128, validation_data: tuple[np.ndarray, np.ndarray] | None = None, 
    model_kwargs: Mapping[str, object] | None = None, fit_kwargs: Mapping[str, object] | None = None, 
    input_scale: float = 1., input_offset: float = 0., shuffle_buffer: int | None = None, 
    validation_split: float = 0., early_stopping: Mapping[str, object] | None = None, 
    isolated_seed: bool = False, verbose: bool | int = 1, seed: int | None = None
) -> object:
    """Fit the same builder classifier for a reusable evaluator or a fresh synthetic-only probe.

    With isolated_seed the caller owns the initializer RNG scope. The builder
    leaves the global TF seed alone and the dataset uses the supplied shuffle seed.
    """

    from copy import deepcopy
    from sklearn.model_selection import train_test_split
    from tensorflow import keras
    from common.dataloader import get_dataset
    from common.model_builder import get_model


    network_type = network_type.lower()
    # Other model families expose different inputs and output-head contracts.
    if network_type not in {"cnn", "dnn"}:
        raise ValueError("network_type must be CNN or DNN.")
    # Validation rows always come from the supplied population unless passed explicitly.
    if validation_split:
        if validation_data is not None:  # Both sources would make checkpoint selection ambiguous.
            raise ValueError("Choose either validation_data or a stratified validation_split.")
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=validation_split, random_state=seed, stratify=y_train
        )
        validation_data = (x_val, y_val)

    input_shape = tuple(x_train.shape[1:])
    options = dict(model_kwargs or {})
    architecture = dict(options.pop("architecture_kwargs", {}))
    # The loader stores grayscale MNIST without the channel dimension used by Conv2D.
    model_shape = (*input_shape, 1) if network_type == "cnn" and len(input_shape) == 2 else input_shape
    model_shape = tuple(architecture.setdefault("input_shape", model_shape))
    # The builder's linear DNN default has no learned hidden representation.
    if network_type == "dnn":
        architecture.setdefault("hidden_dims", tuple([128]))
    # Keras normalizes serialized optimizer names in place. Keep the shared recipe intact.
    compile_args = deepcopy(options.pop("compile_args", {}))
    # Sparse targets already match the builder's default cross-entropy loss.
    if y_train.ndim == 2 and y_train.shape[1] > 1:
        # A missing class column changes the interpretation of all subsequent IDs.
        if y_train.shape[1] != class_num:
            raise ValueError("One-hot targets must have one column per original class ID.")
        compile_args.setdefault("loss", "categorical_crossentropy")
    base = get_model(
        class_num=class_num, model_type=network_type, architecture_kwargs=architecture, 
        compile_args=compile_args, verbose=False, seed=None if isolated_seed else seed, **options
    )

    # Keep preprocessing in both the classifier and any embedding graph derived from it.
    inputs = keras.Input(shape=input_shape, dtype="float32")
    values = keras.layers.Rescaling(input_scale, offset=input_offset, dtype="float32")(inputs)
    # Make the raw inputs match the builder's configured input shape.
    if input_shape != model_shape:
        values = keras.layers.Reshape(model_shape)(values)
    for layer in base.layers:
        values = layer(values)
    classifier = keras.Model(inputs, values)
    classifier.compile_from_config(base.get_compile_config())
    fit_options = dict(fit_kwargs or {})
    # Construct a separate callback for each fit so its retained weights never cross pools.
    if early_stopping is not None:
        # A validation monitor cannot select a checkpoint without held-out rows.
        if early_stopping.get("monitor", "val_loss").startswith("val_") and validation_data is None:
            raise ValueError("Validation-based early stopping requires validation_data or validation_split.")
        fit_options["callbacks"] = [*fit_options.get("callbacks", []), keras.callbacks.EarlyStopping(**early_stopping)]
    # A configured TSTR probe always uses an explicitly seeded input pipeline.
    if isolated_seed and shuffle_buffer is None:
        shuffle_buffer = len(x_train)
    # The optional dataset route implements the archived bounded-shuffle protocol.
    if shuffle_buffer is not None:
        # Training and validation use separate pipelines so only training is shuffled.
        x_train = get_dataset(
            x_train, y_train, shuffle_buffer=min(len(x_train), shuffle_buffer), batch_size=batch_size, 
            drop_remainder=False, seed=seed
        )
        if validation_data is not None:  # Keep all validation rows in their original order.
            validation_data = get_dataset(
                validation_data[0], validation_data[1], shuffle_buffer=0, batch_size=batch_size, drop_remainder=False
            )
        y_train, batch_size = None, None
        fit_options.setdefault("shuffle", False)
    classifier.fit(
        x_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=validation_data, 
        verbose=verbose, **fit_options
    )
    return classifier


def create_feature_extractor(
    classifier_path: str | os.PathLike[str], path: str | os.PathLike[str], layer_name: str | None = None
) -> Path:
    """Save a frozen embedding model from a classifier made by create_pretrained_network.

    The default embedding is the input to the final dropout, immediately before
    the softmax head. This selects the CNN's global pooling output or the DNN's
    last hidden representation. ``layer_name`` can select another trained
    representation with one feature vector per input. The output model keeps the
    classifier's input preprocessing and fitted weights. Returns its saved path.
    """

    from tensorflow import keras


    path = Path(path)
    # The two artifacts serve independent roles and must both survive conversion.
    if Path(classifier_path).resolve() == path.resolve():
        raise ValueError("Save the feature extractor to a different path from its classifier.")
    classifier = keras.models.load_model(classifier_path, compile=False)
    # The builder adds dropout immediately before its class head.
    features = classifier.layers[-2].input if layer_name is None else classifier.get_layer(layer_name).output
    # The replay evaluator consumes one embedding row per image.
    if len(features.shape) != 2 or features is classifier.outputs[0]:
        raise ValueError("Select a hidden layer that returns one feature vector per example.")
    extractor = keras.Model(classifier.inputs[0], features)
    # Flattening or rescaling alone would only expose a copy of the input pixels.
    if not extractor.trainable_weights:
        raise ValueError("A learned embedding needs a trained hidden layer. For a DNN, set hidden_dims.")
    extractor.trainable = False
    return _save_evaluation_network(extractor, path)


def extract_features(
    dataset_list: Iterable[object], 
    batch_size: int = 128, 
    file_name: str | os.PathLike[str] | None = None, 
    split_seed: int = 42, 
    validation_ratio: float = 0.2
) -> list[np.ndarray]:
    """Extract 2,048-wide Xception features for multiple sample arrays.

    Args:
        dataset_list (Iterable[numpy.ndarray | tf.Tensor]): Image arrays, each
            normally shaped ``[samples, 32, 32, 3]`` with numeric raw
            [0,255] pixels; the selected backbone owns float casting and scaling.  Every array is passed to
            a frozen resize/preprocess/Xception/global-pooling model.
        batch_size (int): Positive prediction batch size; defaults to 128.
        file_name (str | os.PathLike | None): Optional base path without
            ``.npy``. When supplied, the feature arrays are saved as an ordered,
            non-pickled NumPy container via :func:`save_samples`.
            Defaults to ``None``, returning features without saving an archive.
        split_seed (int): Seed that produced the label-aligned train/validation
            feature split. It is saved beside three-array archives so loading
            can reconstruct the identical label ordering.
            Defaults to ``42``.
        validation_ratio (float): Fraction assigned to the saved validation
            feature array. It is stored with ``split_seed``.
            Defaults to ``0.2``.

    Returns:
        list[numpy.ndarray]: One floating feature array per input dataset,
        normally shaped ``[samples, 2048]`` in the extractor's compute
        dtype. Constructing the extractor can download pretrained weights; prediction
        runs with frozen backbone weights and can print Keras progress output.

    Raises:
        ValueError: If an input image shape is incompatible with the pretrained feature model or a saved bundle contains unsupported arrays.
        OSError: If pretrained weights cannot be read/downloaded or requested feature/metadata files cannot be written.
    """

    from tensorflow.keras import models

    from common.model_builder import get_model


    conv_base = models.Sequential(
        get_model(10, model_type="pretrained", verbose=0).layers[:4]
    )
    conv_base.trainable = False

    features_list = []
    for dataset in dataset_list:
        features = conv_base.predict(dataset, batch_size=batch_size)
        features_list.append(features)

    del conv_base

    # Persist extracted features when an output prefix is supplied.
    if file_name is not None:
        feature_bundle = np.empty(len(features_list), dtype=object)
        feature_bundle[:] = features_list
        save_samples(feature_bundle, file_name, ".npy")

        # The project feature loader consumes exactly train/validation/test
        # archives. Record their split contract beside the safe array container.
        if len(features_list) == 3:
            save_feature_split_metadata(
                file_name, 
                split_seed=split_seed, 
                validation_ratio=validation_ratio
            )

    return features_list


def save_feature_split_metadata(
    path: str | os.PathLike[str], 
    split_seed: int, 
    validation_ratio: float = 0.2
) -> Path:
    """Save the label-split contract beside a train/val/test feature archive.

    Args:
        path (str | os.PathLike): Feature-archive base path without ``.npy``.
        split_seed (int): Seed used for the stratified train/validation split.
        validation_ratio (float): Fraction assigned to validation features.
            Defaults to ``0.2``.

    Returns:
        pathlib.Path: Written ``.metadata.json`` sidecar path.

    Raises:
        OSError: If the sidecar parent directory is absent or the file cannot be opened/written.
    """

    metadata_path = Path(os.fspath(path) + ".metadata.json")
    payload = {
        "format_version": 1, 
        "label_split": {
            "random_state": int(split_seed), 
            "validation_ratio": float(validation_ratio)
        }
    }

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(payload, metadata_file, indent=2, sort_keys=True)
        metadata_file.write("\n")

    return metadata_path


def load_feature_split_metadata(
    path: str | os.PathLike[str]
) -> tuple[int, float] | None:
    """Load a feature archive's label-split seed and ratio when available.

    Legacy NPY archives have no sidecar and return ``None`` so callers can
    retain their historical seed-42 interpretation.

    Args:
        path (str | os.PathLike): Feature-archive base path without ``.npy``.

    Returns:
        tuple[int, float] | None: Stored split seed and validation fraction, or
        ``None`` when a legacy archive has no metadata sidecar.

    Raises:
        ValueError: If a sidecar has an unsupported or incomplete schema, or
            contains an invalid split seed/fraction.
        OSError: If an existing sidecar cannot be opened.
    """

    metadata_path = Path(os.fspath(path) + ".metadata.json")
    # Preserve the established interpretation of metadata-free archives.
    if not metadata_path.is_file():
        return None

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        payload = json.load(metadata_file)

    # Accept only the versioned schema written by the paired save helper.
    if not isinstance(payload, Mapping) or payload.get("format_version") != 1:
        raise ValueError("Unsupported feature split metadata format.")

    label_split = payload.get("label_split")

    # Require a nested mapping before looking up its fields.
    if not isinstance(label_split, Mapping):
        raise ValueError("Feature metadata must contain a label_split mapping.")
    # Reject partial metadata rather than guessing an archive layout.
    if "random_state" not in label_split \
    or "validation_ratio" not in label_split:
        raise ValueError(
            "Feature label_split metadata requires random_state and "
            "validation_ratio."
        )

    return int(label_split["random_state"]), float(label_split["validation_ratio"])


def CL_plot(
    class_num: int, 
    pairs: Iterable[tuple[Sequence[float], str]], 
    class_counts: Sequence[int] | None = None
) -> None:
    """Plot continual-learning accuracy against the number of seen classes.

    Args:
        class_num (int): Final class count.  The x-axis is integer values from
            2 through this value inclusive.
        pairs (Iterable[tuple[Sequence[float], str]]): Accuracy series and
            legend labels.  Each series should contain ``class_num - 1``
            values; multiple pairs create comparison curves.
        class_counts (Sequence[int] | None): Optional seen-class count for each
            configured task. ``None`` preserves the legacy two-through-N axis.
            Defaults to ``None``.

    Returns:
        None: Matplotlib displays the figure interactively.

    Raises:
        ValueError: If an accuracy series length differs from the x-axis length.
    """

    from matplotlib import pyplot as plt


    # Use the legacy two-through-N class axis unless explicit task class counts were supplied.
    x_values = list(range(2, class_num+1)) if class_counts is None else list(class_counts)

    for accs, label in pairs:
        plt.plot(x_values, accs, label=label)

    plt.legend()
    plt.xlabel("#classes")
    plt.ylabel("accuracy")
    plt.show()


def _training_history_metric(name: str) -> str | None:
    """Return the training key for a validation metric name, or None for other keys.

    For example, val_loss maps to loss and gen_val_loss maps to gen_loss.
    """

    # Ordinary Keras validation metrics prepend val_ to their training names.
    if name.startswith("val_"):
        return name[4:]

    prefix, separator, metric = name.partition("_val_")
    # Merged histories may prepend any phase name before the validation prefix.
    if separator:
        return prefix + "_" + metric

    return None


def _history_training_epochs(
    metric: str, 
    epochs_by_metric: Mapping[str, np.ndarray]
) -> np.ndarray | None:
    """Look up a validation metric's training axis in epochs_by_metric.

    Use the longest training series if the matching metric is absent. Return
    None when the mapping contains no training series.
    """

    partner = _training_history_metric(metric)
    # A matching training metric supplies the most specific timeline.
    if partner in epochs_by_metric:
        return epochs_by_metric[partner]

    return max(
        (epochs for key, epochs in epochs_by_metric.items() if _training_history_metric(key) is None), 
        key=len, default=None
    )


def _history_metric_epochs(
    history: Mapping[str, Sequence[float]], 
    metric_epochs: Mapping[str, Sequence[int]] | None, 
    validation_freq: int | list[int] | None = None, 
    initial_epoch: int = 0
) -> dict[str, np.ndarray]:
    """Resolve recorded epochs, dense pairs, and supplied or estimated validation cadence.

    Recorded coordinates take precedence. Equal-length validation pairs share their
    training axis. Shorter validation series use validation_freq when supplied;
    otherwise their regular integer interval is estimated from the training count
    divided by their own count, rounded down. A missing counterpart uses the longest
    training series. Lengths cannot identify irregular schedules; pass metric_epochs
    to preserve those observations' actual dates.

    Args:
        history (Mapping[str, Sequence[float]]): Metric values ordered by observation.
            An attached metric_epochs mapping supplies recorded coordinates.
        metric_epochs (Mapping[str, Sequence[int]] | None): Per-metric coordinates
            overriding recorded metadata, with exactly one entry per value.
        validation_freq (int | list[int] | None): Positive validation interval or
            list of one-based validation epochs. None estimates sparse cadence and
            leaves equal-length pairs dense.
        initial_epoch (int): Nonnegative zero-based starting epoch of an ordinary fit.
            Training coordinates without metadata start at initial_epoch + 1.

    Returns:
        dict[str, np.ndarray]: Int64 epoch vector for every history key.

    Raises:
        ValueError: If explicit epoch coordinates are invalid or cannot align with
            their observations. Scalar cadence/count differences are not rejected.
    """

    provided = dict(getattr(history, "metric_epochs", None) or {})
    provided.update({} if metric_epochs is None else metric_epochs)
    # A misspelled metric key would silently discard the caller's intended alignment.
    if set(provided) - set(history):
        raise ValueError("metric_epochs contains keys absent from history.")

    resolved = {}
    for name, coordinates in provided.items():
        values = np.asarray(coordinates)
        # Epoch coordinates must preserve observation identity and chronological order.
        if (values.shape != tuple([len(history[name])]) or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all() or np.any(values < 1)
                or np.any(values >= 2 ** 63) or np.any(values != np.floor(values))
                or np.any(values[1:] <= values[:-1])):
            raise ValueError("metric_epochs must contain aligned, increasing positive integer epochs.")

        resolved[name] = values.astype(np.int64)

    for name, values in history.items():
        # Dense training observations use the supplied fit's starting epoch.
        if name not in resolved and _training_history_metric(name) is None:
            resolved[name] = np.arange(initial_epoch + 1, initial_epoch + len(values) + 1, dtype=np.int64)

    for name, values in history.items():
        # Explicit coordinates and resolved training series need no further inference.
        if name in resolved:
            continue

        count = len(values)
        # An empty validation series has no observation coordinates to invent.
        if not count:
            resolved[name] = np.empty(0, dtype=np.int64)
            continue

        training_epochs = _history_training_epochs(name, resolved)
        # Equal-length pairs remain dense even when other metrics validate less often.
        if training_epochs is not None and count == len(training_epochs):
            resolved[name] = training_epochs.copy()
            continue

        frequency = validation_freq
        # Infer a regular cadence only for validation that is shorter than training.
        if frequency is None:
            # With no shorter series to explain, observations retain a dense axis.
            if training_epochs is None or count >= len(training_epochs):
                resolved[name] = np.arange(initial_epoch + 1, initial_epoch + count + 1, dtype=np.int64)
                continue

            frequency = len(training_epochs) // count

        # Explicit epoch lists preserve exact observation identity, including resumes.
        if isinstance(frequency, list):
            coordinates = np.asarray(frequency)
            # A schedule may include epochs outside the recorded training interval.
            if training_epochs is not None and len(training_epochs):
                coordinates = coordinates[
                    (coordinates >= training_epochs[0]) & (coordinates <= training_epochs[-1])
                ]
            # An explicit list must supply one valid coordinate per observed value.
            if (coordinates.shape != tuple([count]) or coordinates.dtype.kind not in "iuf"
                    or not np.isfinite(coordinates).all() or np.any(coordinates < 1)
                    or np.any(coordinates >= 2 ** 63) or np.any(coordinates != np.floor(coordinates))
                    or np.any(coordinates[1:] <= coordinates[:-1])):
                raise ValueError("Validation epoch lists must contain aligned, increasing positive integer epochs.")
            resolved[name] = coordinates.astype(np.int64)
            continue

        start_epoch = initial_epoch
        # Recorded training coordinates also determine the schedule after a resume.
        if training_epochs is not None and len(training_epochs):
            start_epoch = int(training_epochs[0]) - 1
        first_epoch = (start_epoch // frequency + 1) * frequency
        resolved[name] = np.asarray(first_epoch + np.arange(count) * frequency, dtype=np.int64)

    return resolved


def _history_range_indices(
    epochs: np.ndarray, 
    reference_epochs: np.ndarray, 
    selection: slice
) -> np.ndarray:
    """Select observation indices for a slice of the reference training timeline.

    Args:
        epochs (np.ndarray): Epoch coordinates carrying observations of one metric.
        reference_epochs (np.ndarray): Training timeline to which the slice applies.
        selection (slice): Requested interval, direction and stride. Dense series
            use ordinary positional slicing. Sparse series retain every observation
            within the selected time window in the requested direction.

    Returns:
        np.ndarray: Integer positions into epochs, possibly empty.
    """

    # Dense pairs retain positional slicing, including its step.
    if np.array_equal(epochs, reference_epochs):
        return np.arange(len(epochs))[selection]

    reverse = selection.step is not None and selection.step < 0
    window = reference_epochs[slice(selection.start, selection.stop, -1 if reverse else None)]
    # An empty interval must not restore observations preceding the requested start.
    if not len(window):
        return np.empty(0, dtype=np.int64)

    # Reversed slices traverse the same epoch window in descending order.
    if reverse:
        selected = epochs <= window[0]
        # An explicit stop bounds the earlier end of a reversed interval.
        if selection.stop is not None:
            selected &= epochs >= window[-1]
        return np.flatnonzero(selected)[::-1]

    selected = epochs >= window[0]
    # An open upper bound retains all later observations, including the last epoch.
    if selection.stop is not None:
        selected &= epochs <= window[-1]
    return np.flatnonzero(selected)


def plot_history(
    history: Mapping[str, Sequence[float]], 
    range_: tuple[int | None, ...] = (0, None), 
    metrics: Sequence[str] | None = None, 
    row: int | None = None, 
    col: int = 3, 
    figsize: tuple[float, float] | None = None, 
    x_ticks_rotation: float = 90, 
    y_ticks_rotation: float = 0, 
    show_all_x_ticks: bool = True, 
    y_ticks_num: int | None = None, 
    show_plots: bool = True, 
    plot_path: str | os.PathLike[str] | None = None, 
    csv_path: str | os.PathLike[str] | None = None, 
    metric_epochs: Mapping[str, Sequence[int]] | None = None, 
    validation_freq: int | list[int] | None = None, 
    initial_epoch: int = 0
) -> None:
    """Plot metric observations by epoch and optionally export aligned CSV.

    Training and matching validation metrics share a subplot. Ordinary val_ keys and
    arbitrary phase_val_ keys are recognized. Recorded epochs take precedence;
    otherwise shorter validation series use a supplied or automatically estimated
    cadence. Equal-length pairs share their training axis.

    Args:
        history (Mapping[str, Sequence[float]]): Numeric scalar observations ordered
            by epoch for each metric. Dense nonvalidation series default to epochs
            initial_epoch + 1 onward; equal-length validation partners inherit that
            axis unless recorded metadata specifies different coordinates.
        range_ (tuple[int | None, ...]): Two or three slice arguments selecting training
            observation positions, not absolute epoch labels. Dense paired validation
            retains the same slice and step. Sparse validation retains every point in
            the selected epoch interval, regardless of step. An open stop retains all
            later observations. Unpaired validation uses the longest training axis;
            without training it uses the dense epoch span through its last observation.
            An empty range stays empty. CSV contains the complete unsliced history.
            Defaults to ``(0, None)``.
        metrics (Sequence[str] | None): Requested metric keys; None selects all.
            Validation partners are overlaid even when omitted from this sequence.
            Defaults to ``None``.
        row (int | None): Subplot rows; None chooses enough rows for all selected metrics.
            Defaults to ``None``.
        col (int): Subplot columns, default 3.
        figsize (tuple[float, float] | None): Figure width/height in inches; None uses
            (20, row * 5).
            Defaults to ``None``.
        x_ticks_rotation (float): X tick label rotation in degrees, default 90.
        y_ticks_rotation (float): Y tick label rotation in degrees, default 0.
        show_all_x_ticks (bool): Label all displayed epochs when at most 50 are shown.
            Defaults to ``True``.
        y_ticks_num (int | None): Optional number of evenly spaced y ticks across the
            displayed values; None preserves Matplotlib's automatic ticks.
            Defaults to ``None``.
        show_plots (bool): Display the figure when true; otherwise close it after saving.
            Defaults to ``True``.
        plot_path (str | os.PathLike | None): Optional figure destination; None skips saving.
            Defaults to ``None``.
        csv_path (str | os.PathLike | None): Optional CSV destination. Its epoch column
            is the sorted union of resolved coordinates; unobserved cells remain missing.
            None skips CSV output.
            Defaults to ``None``.
        metric_epochs (Mapping[str, Sequence[int]] | None): Per-metric
            positive, strictly increasing integer-valued epochs with one coordinate
            per value. Overrides history.metric_epochs for the supplied keys.
            Recorded metadata is read automatically; None adds no overrides.
            Defaults to ``None``.
        validation_freq (int | list[int] | None): Positive validation interval or
            list of one-based epoch numbers for sparse series. With None, each shorter
            validation series estimates its interval as training count // validation
            count; equal-length pairs stay dense. Missing counterparts use the longest
            training series. Lengths alone cannot recover irregular schedules, so use
            metric_epochs for exact dates.
            Defaults to ``None``.
        initial_epoch (int): Nonnegative zero-based starting epoch used in fit, for histories
            without recorded training coordinates. Defaults to ``0``.

    Returns:
        None: Creates a figure and optional files without changing history or coordinates.

    Raises:
        KeyError: If a requested metric is absent.
        ValueError: If explicit epoch metadata is invalid, the subplot grid is
            insufficient, or no metric remains.
    """

    import matplotlib


    # Select a noninteractive backend for file-only rendering.
    if not show_plots:
        matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    import pandas as pd


    epochs_by_metric = _history_metric_epochs(history, metric_epochs, validation_freq, initial_epoch)
    range_ = slice(*range_)
    # Plot every recorded metric when no subset is supplied.
    if metrics is None:
        metrics = list(history.keys())

    plotted_metrics = []
    for metric in metrics:
        # Avoid plotting the same metric more than once.
        if metric in plotted_metrics:
            continue

        partner = _training_history_metric(metric)
        # Validation selected beside its training counterpart shares that subplot.
        if partner is not None and partner in metrics:
            continue

        plotted_metrics.append(metric)

    # Require at least one history series to plot.
    if not plotted_metrics:
        raise ValueError("At least one history metric is required for plotting.")

    # Infer the minimum row count needed for all selected metrics.
    if row is None:
        row = -(len(plotted_metrics) // -col)

    # Require a positive grid large enough for every metric.
    elif row <= 0 or row * col < len(plotted_metrics):
        raise ValueError("row and col must provide a cell for every metric.")

    # Scale the default figure size with the subplot grid.
    if figsize is None:
        figsize = (20, row * 5)

    fig, axes = plt.subplots(row, col, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for i, metric in enumerate(plotted_metrics):
        ax = axes[i]
        partner = _training_history_metric(metric)
        full_epochs = epochs_by_metric[metric]
        reference_axis = full_epochs
        # Validation-only panels use the same timeline as paired training panels.
        if partner is not None:
            reference_axis = _history_training_epochs(metric, epochs_by_metric)
            # Without training values, the range still addresses epoch positions.
            if reference_axis is None:
                last_epoch = int(full_epochs[-1]) if len(full_epochs) else initial_epoch
                first_epoch = min(initial_epoch + 1, int(full_epochs[0])) if len(full_epochs) else initial_epoch + 1
                reference_axis = np.arange(first_epoch, last_epoch + 1, dtype=np.int64)

        reference_epochs = reference_axis[range_]
        selected = _history_range_indices(full_epochs, reference_axis, range_)
        epochs = full_epochs[selected]
        values = np.asarray(history[metric])[selected]

        shown_values = list(values)
        ax.plot(
            epochs, 
            values, 
            label="Validation" if partner is not None else "Training", 
            marker="o" if len(values) == 1 else None
        )
        for val_metric, val_values in history.items():
            # Overlay only nonempty validation partners of this training metric.
            if _training_history_metric(val_metric) != metric or not len(val_values):
                continue

            val_epochs = epochs_by_metric[val_metric]
            selected = _history_range_indices(val_epochs, reference_axis, range_)
            selected_epochs = val_epochs[selected]
            selected_values = np.asarray(val_values)[selected]
            shown_values.extend(selected_values)
            ax.plot(
                selected_epochs, selected_values, label="Validation", 
                marker="o" if len(selected_values) == 1 else None
            )

        ax.legend()
        ax.set_xlabel("epochs")
        ax.set_ylabel(metric)
        ax.grid(True)
        ax.tick_params(axis="x", rotation=x_ticks_rotation)
        ax.tick_params(axis="y", rotation=y_ticks_rotation)

        # Label every reference epoch on the x-axis when requested.
        if show_all_x_ticks and len(reference_epochs) <= 50:
            ax.set_xticks(reference_epochs)

        # Empty sparse views contain no measured range from which to derive y ticks.
        if y_ticks_num and shown_values:
            ax.set_yticks(np.linspace(min(shown_values), max(shown_values), y_ticks_num))

    for i in range(len(plotted_metrics), row * col):
        axes[i].set_visible(False)

    plt.tight_layout()

    # Save the rendered history figure when a path is supplied.
    if plot_path:
        fig.savefig(plot_path, dpi=500, bbox_inches="tight")

    # Display the history figure in interactive mode.
    if show_plots:
        plt.show()
    # Release the file-only figure without opening a window.
    else:
        plt.close(fig)

    # Use the same resolved epoch coordinates for unsliced CSV and plotted observations.
    if csv_path:
        history_df = pd.DataFrame({
            name: pd.Series(values, index=epochs_by_metric[name], dtype=float)
            for name, values in history.items()
        }).sort_index()
        history_df.index.name = "epoch"
        history_df.to_csv(csv_path, index=True)


def create_gif(
    output_path: str | os.PathLike[str], 
    images1: Iterable[np.ndarray], 
    images2: Iterable[np.ndarray] | None = None, 
    duration: int = 100, 
    loop: int = 0, 
    verbose: bool | int = 1
) -> None:
    """Tile diffusion trajectories and write an animated RGBA GIF.

    Args:
        output_path (str | os.PathLike): Destination including the ``.gif``
            suffix; parent directories must exist.
        images1 (Iterable[numpy.ndarray]): Nonempty frame sequence.  Each frame
            is shaped ``[samples, height, width, channels]`` with display values
            expected in ``[0, 1]``; grayscale and RGB samples are tiled
            horizontally.
        images2 (Iterable[numpy.ndarray] | None): Optional second trajectory.
            Paired frames (using truncating ``zip``) are stacked vertically per
            sample with a 10-pixel white separator before horizontal tiling.
            Defaults to ``None``, rendering only the first trajectory.
        duration (int): Milliseconds per frame passed to Pillow.
            Defaults to ``100``.
        loop (int): GIF repeat count; ``0`` requests infinite looping.
            Defaults to ``0``.
        verbose (bool | int): Print the destination when truthy.
            Defaults to ``1``.

    Returns:
        None.

    Raises:
        ValueError: If the resulting frame sequence is empty or paired frame
            shapes cannot be concatenated.
        OSError: If Pillow cannot write the destination.
    """

    from PIL import Image


    # Animate the single supplied image sequence by itself.
    if images2 is None:
        images = images1
    # Concatenate paired sequences horizontally for comparison.
    else:
        images = []
        for image1, image2 in zip(images1, images2):
            images.append(
                np.concatenate([
                    image1, 
                    np.ones((
                        image1.shape[0], 
                        10, 
                        image1.shape[2], 
                        image1.shape[3]
                    )), 
                    image2
                ], axis=1)
            )

    frames = []
    for image in images:
        image = np.asarray(image)
        # Require nonempty rank-four image sequences with displayable channels.
        if image.ndim != 4 or image.shape[0] == 0 \
        or image.shape[-1] not in (1, 3, 4):
            raise ValueError(
                "Every GIF frame must be a nonempty [samples, H, W, C] array "
                "with 1, 3, or 4 channels."
            )
        # Remove the singleton channel expected by grayscale rendering.
        if image.shape[-1] == 1:
            image = image[..., 0]

        image = (np.clip(image, 0., 1.) * 255).astype("uint8")
        image = np.concatenate(image, axis=1)
        image = Image.fromarray(image)

        frames.append(image.convert("RGBA"))

    # Reject an empty frame sequence before selecting the first GIF frame.
    if not frames:
        raise ValueError("At least one GIF frame is required.")

    frames[0].save(
        output_path, 
        save_all=True, 
        append_images=frames[1:], 
        duration=duration, 
        loop=loop
    )

    # Report the written GIF path when requested.
    if verbose:
        print(f"GIF saved to '{output_path}'.")


def show_img(
    x: object, 
    y: Sequence[object] | None = None
) -> None:
    """Display one image without axes and optionally add a label title.

    Args:
        x (numpy.ndarray | tf.Tensor): Matplotlib-compatible image shaped
            ``[height, width]`` or ``[height, width, channels]``.
        y (Sequence[object] | None): Optional indexable label container.
            ``y[0]`` is displayed when present and non-``None``.
            Defaults to ``None``.

    Returns:
        None: The image is shown interactively.

    Raises:
        TypeError: If Matplotlib cannot display the image shape or numeric dtype.
    """

    from matplotlib import pyplot as plt


    plt.imshow(x)
    plt.axis("off")

    # Add a label title when the caller supplied one.
    if y is not None and len(y) > 0 and y[0] is not None:
        plt.title(f"Label: {y[0]}")

    plt.show()


def plot_images(
    imgs: np.ndarray, 
    row: int = 1, 
    col: int = 11, 
    has_null_label: bool = False, 
    show_images: bool = True, 
    save_path: str | os.PathLike[str] | None = None, 
    titles: Sequence[str] | None = None, 
    value_range: tuple[float, float] | None = None
) -> None:
    """Scale and display or save an image batch as a labeled subplot grid.

    Args:
        imgs (numpy.ndarray): Images shaped
            ``[samples, height, width, channels]`` with one, three, or four
            channels.
        row (int): Positive minimum subplot row count. Additional rows are
            added when needed to fit every image.
            Defaults to ``1``.
        col (int): Positive maximum number of subplot columns.
            Defaults to ``11``.
        has_null_label (bool): Whether the first image is a null-condition
            preview. Titles then start at -1, followed by zero-based indices
            for the remaining images. Defaults to ``False``.
        show_images (bool): Display the figure interactively.
            Defaults to ``True``.
        save_path (str | os.PathLike | None): Optional image destination.  At
            least one of ``show_images`` or ``save_path`` must be enabled.
            Defaults to ``None``, skipping figure-file output.
        titles (Sequence[str] | None): Optional title for each image, overriding
            sample-index titles. Defaults to ``None``.
        value_range (tuple[float, float] | None): Minimum and maximum mapped to
            0 and 1, clipping values outside those bounds. Defaults to ``None``,
            using the minimum and maximum of the entire batch. Equal bounds
            produce zeros. Use ``(0, 255)`` to preserve raw pixel brightness.

    Returns:
        None.

    Raises:
        ValueError: If neither display nor saving is requested or ``imgs`` has
            an invalid shape or the title count differs from the image count.

    Note:
        Default titles are sample indices starting at 0, or -1 with ``has_null_label``;
        class IDs are not inferred from image content or sampling labels.
    """

    import matplotlib


    # Select a noninteractive backend for file-only rendering.
    if not show_images:
        matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt


    # Require either a visible display or an output file.
    if not show_images and save_path is None:
        raise ValueError("Enable image display or provide save_path.")
    imgs = np.asarray(imgs, dtype=np.float32)
    # Require a nonempty rank-four batch with displayable channels.
    if imgs.ndim != 4 or len(imgs) == 0 or imgs.shape[-1] not in (1, 3, 4):
        raise ValueError(
            "imgs must be a nonempty [samples, H, W, C] array with "
            "1, 3, or 4 channels."
        )

    # Custom labels must identify every image in the grid.
    if titles is not None and len(titles) != len(imgs):
        raise ValueError("titles must contain one title per image.")

    min_value, max_value = (imgs.min(), imgs.max()) if value_range is None else value_range
    # Constant batches display as zero instead of dividing by zero.
    imgs = np.clip((imgs - min_value) / (max_value - min_value), 0., 1.) \
        if max_value != min_value else np.zeros_like(imgs)

    col = min(col, len(imgs))
    row = max(row, -(len(imgs) // -col))
    fig, axes = plt.subplots(row, col, figsize=(20, max(6, 2 * row)))
    axes = np.atleast_1d(axes).ravel()

    for i in range(len(imgs)):
        # Remove a singleton grayscale channel; preserve RGB/RGBA channels.
        image = imgs[i, :, :, 0] if imgs.shape[-1] == 1 else imgs[i]
        # Use a grayscale colormap for one-channel images and native colors otherwise.
        axes[i].imshow(image, cmap="gray" if imgs.shape[-1] == 1 else None, vmin=0., vmax=1.)
        axes[i].set_title(
            titles[i] if titles is not None else f"{i - int(has_null_label)}"
        )
        axes[i].axis("off")

    for j in range(len(imgs), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()

    # Save the image grid when an output path is supplied.
    if save_path:
        fig.savefig(
            save_path, 
            dpi=200, 
            bbox_inches="tight"
        )

    # Display the image grid in interactive mode.
    if show_images:
        plt.show()
    # Release the file-only figure without opening a window.
    else:
        plt.close(fig)


def plot_noisy_images(
    model: object, 
    imgs: object, 
    interval: int = 10, 
    show_images: bool = True, 
    save_path: str | os.PathLike[str] | None = None, 
    col: int = 10, 
    seed: int = 42
) -> None:
    """Plot one image through diffusion, reading left to right and top to bottom.

    Every panel uses the same source image and Gaussian draw. The first panel
    in reading order is t=0 and the last is t=timesteps-1. With 1000 timesteps,
    interval=10, and col=10, the grid has 100 panels: t=0 at the top left and
    t=999 at the bottom right. Including both endpoints gives gaps of 10 or 11
    timesteps. Timestep zero follows the schedule and need not be clean.

    Args:
        model (DiffusionModel): Wrapper owning the schedule and pixel preprocessing.
        imgs (numpy.ndarray | tf.Tensor): A single raw ``[1, H, W, C]`` image
            in ``[0,255]``, with 1, 3, or 4 channels.
        interval (int): Positive nominal spacing. The panel count is
            ``max(2, ceil(timesteps / interval))``; integer timesteps are
            evenly spaced over the full inclusive range, retaining both ends.
            Defaults to ``10``.
        show_images (bool): Display the grid; defaults to ``True``.
        save_path (str | os.PathLike | None): Optional grid image destination;
            defaults to ``None``. Required when ``show_images`` is false.
        col (int): Positive maximum columns per row; defaults to 10.
            A partially filled final row occupies its leftmost cells.
        seed (int): Stateless Gaussian seed, default 42. Repeated calls reuse
            the same noise without advancing a training model's random stream.

    Returns:
        None: The existing image grid helper displays or saves the result.

    Raises:
        ValueError: The schedule, interval, column count, image, or output is invalid.
        TypeError: Timestep count, interval, or column count is not an integer.
    """

    import tensorflow as tf


    # Reject empty or backwards timestep selections before generating noise.
    if interval <= 0:
        raise ValueError("interval must be a positive integer.")
    # Require a usable row width for the timestep grid.
    if col <= 0:
        raise ValueError("col must be a positive integer.")

    timesteps = model.timesteps
    steps = range(0, timesteps, interval)
    imgs = np.asarray(imgs)

    # Each grid follows exactly one source image through the entire schedule.
    if imgs.ndim != 4 or len(imgs) != 1 or imgs.shape[-1] not in (1, 3, 4):
        raise ValueError(
            "imgs must contain one [1, H, W, C] image with 1, 3, or 4 channels."
        )

    steps = np.linspace(0, timesteps - 1, max(2, len(steps)), dtype=np.int32)
    images = model.preprocess(imgs)
    noise = tf.random.stateless_normal(tf.shape(images), seed=[seed, 0], dtype=images.dtype)
    noisy_images = model.q_sample(
        tf.repeat(images, len(steps), axis=0), 
        tf.constant(steps, dtype=tf.int32), 
        tf.repeat(noise, len(steps), axis=0)
    )
    plot_images(
        model.preprocess(model.postprocess(noisy_images, clip=True), "min-max").numpy(), 
        col=col, 
        show_images=show_images, 
        save_path=save_path, 
        titles=[f"t={step}" for step in steps], 
        value_range=(0, 1)
    )


def save_samples(
    arr: object, 
    path: str | os.PathLike[str], 
    type_: str
) -> None:
    """Save a NumPy-compatible array as CSV or NPY using a base path.

    Args:
        arr (numpy.ndarray | array-like): Values to persist. CSV generally
            requires a one- or two-dimensional numeric array. A numeric NPY
            array is saved normally; a one-dimensional object array is treated
            as an ordered heterogeneous bundle whose members must each convert
            to a non-object NumPy array. Such bundles use safe NPZ container
            content while retaining the public ``.npy`` filename convention.
        path (str | os.PathLike): Base path without an extension.
        type_ (str): Exactly ``".csv"`` or ``".npy"``.

    Returns:
        None.

    Raises:
        ValueError: If ``type_`` is unsupported or an object bundle is not a
            one-dimensional sequence of non-object arrays.
        OSError: If the destination cannot be opened or written.
    """

    path = os.fspath(path)

    # Serialize tabular values as comma-separated text.
    if type_ == ".csv":
        np.savetxt(path+type_, arr, delimiter=',')
    # Serialize numeric arrays or safe heterogeneous numeric bundles.
    elif type_ == ".npy":
        array = np.asarray(arr)
        members = None

        # Validate pickle-backed inputs before opening/truncating the destination.
        if array.dtype.hasobject:
            # One outer axis is required to preserve member boundaries safely.
            if array.ndim != 1:
                raise ValueError(
                    "Object sample bundles must be one-dimensional."
                )

            members = [np.asarray(member) for member in array]

            # No member may smuggle a pickle-backed object payload.
            if any(member.dtype.hasobject for member in members):
                raise ValueError(
                    "Object sample bundle members must have non-object dtypes."
                )

        with open(path+type_, "wb") as file:
            # Replace pickle-backed object arrays with an ordered ZIP container.
            if members is not None:
                np.savez(file, *members)
            # Ordinary homogeneous arrays retain the original NPY encoding.
            else:
                np.save(file, array, allow_pickle=False)
    # Reject artifact formats outside CSV and NPY.
    else:
        raise ValueError("type_ must be '.csv' or '.npy'.")


def load_samples(
    path: str | os.PathLike[str], 
    type_: str, 
    allow_pickle: bool = False
) -> np.ndarray:
    """Load a CSV or NPY sample archive from a base path.

    Args:
        path (str | os.PathLike): Base path without an extension.
        type_ (str): ``".csv"`` loads comma-delimited numeric data;
            ``".npy"`` loads NumPy binary data.
        allow_pickle (bool): NPY trust policy. The safe default ``False`` rejects
            legacy object arrays. ``True`` explicitly permits a trusted legacy
            pickle payload and emits ``RuntimeWarning`` with a migration path.
            New heterogeneous bundles are ordered NPZ containers whose members
            are always loaded with pickle disabled. CSV loading ignores this
            option after its type has been validated.

    Returns:
        numpy.ndarray: Loaded values.

    Raises:
        ValueError: If ``type_`` is unsupported, CSV contents are invalid, or a
            strict NPY load encounters an object array, or a safe bundle has
            malformed keys/object-valued members.
        OSError: If the selected path cannot be opened.

    Warns:
        RuntimeWarning: If explicit compatibility mode enables pickle for a
            trusted legacy object-array archive. Re-save the returned array with
            :func:`save_samples` to migrate it to the safe container format.
    """

    path = os.fspath(path)

    # Parse comma-separated numeric values.
    if type_ == ".csv":
        arr = np.loadtxt(path + type_, delimiter=",")
    # Restore a binary NumPy array under the selected trust policy.
    elif type_ == ".npy":
        with open(path+type_, "rb") as file:
            magic = file.read(4)
            file.seek(0)
            is_safe_bundle = magic == b"PK\x03\x04"
            # Make every legacy pickle load an explicit, visible trust decision.
            if allow_pickle and not is_safe_bundle:
                warnings.warn(
                    "allow_pickle=True can execute code from this archive. "
                    "Only load trusted legacy files, then migrate by calling "
                    "save_samples(loaded, new_path, '.npy').", 
                    RuntimeWarning, 
                    stacklevel=2
                )

            try:
                # Always disable pickle for safe bundles; use the explicit trust flag for legacy NPY.
                loaded = np.load(
                    file, 
                    allow_pickle=False if is_safe_bundle else allow_pickle
                )
            except ValueError as error:
                is_legacy_object_archive = (
                    "Object arrays" in str(error)
                    and "allow_pickle=False" in str(error)
                )
                # Explain the safe migration path without silently executing code.
                if is_legacy_object_archive:
                    raise ValueError(
                        "Legacy object-array NPY loading is disabled. If and "
                        "only if the file is trusted, retry with "
                        "allow_pickle=True and re-save it with save_samples."
                    ) from error
                raise

            # Safe heterogeneous bundles use ordered default NPZ member names.
            if isinstance(loaded, np.lib.npyio.NpzFile):
                try:
                    expected_keys = [
                        f"arr_{index}" for index in range(len(loaded.files))
                    ]
                    # Reject missing, reordered, duplicated, or injected members.
                    if loaded.files != expected_keys:
                        raise ValueError(
                            "Sample bundle members must be ordered arr_0..arr_n."
                        )
                    try:
                        members = [loaded[key] for key in expected_keys]
                    except ValueError as error:
                        # Convert NumPy's lazy object-member error into our contract.
                        if "allow_pickle=False" in str(error):
                            raise ValueError(
                                "Sample bundle members must have non-object dtypes."
                            ) from error
                        raise
                    # Container members remain non-pickled even under legacy mode.
                    if any(member.dtype.hasobject for member in members):
                        raise ValueError(
                            "Sample bundle members must have non-object dtypes."
                        )
                    arr = np.empty(len(members), dtype=object)
                    arr[:] = members
                finally:
                    loaded.close()
            # Ordinary numeric and explicitly trusted legacy NPY arrays pass through.
            else:
                arr = loaded
    # Reject artifact formats outside CSV and NPY.
    else:
        raise ValueError("type_ must be '.csv' or '.npy'.")

    return arr
