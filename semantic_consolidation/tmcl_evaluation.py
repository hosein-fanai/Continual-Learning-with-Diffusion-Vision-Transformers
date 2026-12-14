"""Separate frozen-feature TMCL linear and weighted-kNN evaluation.

These readouts use all supplied training labels, independently of the sparse
labels used to acquire modulations. The declared vocabulary may include future
representation tasks: the paper's offline full-benchmark readout uses their
training labels as well. The caller owns the train/evaluation split
and must supply clean images in wrapper model coordinates. No diffusion noise,
modulation, replay, classifier finetuning or test-time augmentation is applied.
The DiT endpoint is declared by the adapter rather than represented as ConViT.
Reference: Dendritic-Learning-Group/tmcl at
2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b, main_linear.py and main_knn.py.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import tensorflow as tf

from common.dataloader import get_dataset
from common.model_builder import _get_classifier_model
from common.runtime import derive_seed
from common.trainer import train_model
from semantic_consolidation.tmcl_optimizers import TMCLSGD


def _state(adapter: object) -> list[tuple[object, np.ndarray]]:
    """Snapshot every native and modulation variable before frozen evaluation.

    adapter supplies the network and bank whose current variable objects and copied arrays
    form the reference.
    """

    variables = list(adapter.network.variables) + adapter.bank.variables_for()
    return [(variable, variable.numpy().copy()) for variable in variables]


def _require_frozen(before: list[tuple[object, np.ndarray]], adapter: object) -> None:
    """Reject variable growth or mutations including nontrainable normalization state.

    Compare before to the live state of adapter. A changed value, variable count or object
    identity raises RuntimeError.
    """

    current = list(adapter.network.variables) + adapter.bank.variables_for()
    # A readout cannot change either the model state or the retained modulation bank.
    if (len(current) != len(before) or any(left is not right for (left, _), right in zip(before, current))
            or any(not np.array_equal(value, variable.numpy()) for variable, value in before)):
        raise RuntimeError("Frozen TMCL evaluation changed the backbone or modulation state.")


def _image_progress(rows: int, verbose: int | str) -> tf.keras.utils.Progbar | None:
    """Use Keras's normal refresh interval and verbosity modes for manual image batches.

    rows is the full cohort size and verbose selects the Keras display mode. Quiet
    operation returns None.
    """

    # Quiet readouts can bypass the progress object and its updates altogether.
    if not verbose:
        return None
    return tf.keras.utils.Progbar(rows, unit_name="image", verbose=1 if verbose == "auto" else verbose)


def extract_frozen_features(adapter: object, images: np.ndarray, last_layers: int = 4, 
                            batch_size: int = 256, flip: bool = False, verbose: int | str = 0) -> np.ndarray:
    """Return a float32 [N,F] cache for N finite, model-coordinate NHWC images.

    Args:
        adapter: Supplies readout_spec, frozen block features and model state.
        images (np.ndarray): Nonempty NHWC batch in the wrapper's model
            coordinates. Inputs are cast to float32 before extraction.
        last_layers (int): Count of trailing blocks to pool and concatenate.
            Defaults to 4, subject to the adapter's available feature path.
        batch_size (int): Positive extraction chunk size. Defaults to 256.
        flip (bool): Horizontally reverse each input before extraction.
            Defaults to False.
        verbose (int | str): Keras-style progress setting. Default 0 is silent.

    Returns:
        np.ndarray: Float32 matrix [N, F], in input order. The adapter's
            readout_spec(last_layers) supplies F.

    Raises:
        ValueError: Images or returned features are empty, malformed or nonfinite.
        RuntimeError: Extraction changed the native network or modulation bank.
    """

    images = np.asarray(images, dtype="float32")
    spec = adapter.readout_spec(last_layers)
    # Feature rows must correspond to an explicitly nonempty aligned image cohort.
    if images.ndim != 4 or len(images) == 0 or not np.isfinite(images).all():
        raise ValueError("Frozen feature extraction requires finite nonempty NHWC images.")
    stage = "flipped frozen features" if flip else "clean frozen features"
    # Distinguish each cache build before the first frozen encoder pass.
    if verbose:
        print(f"TMCL extracting {stage} for {len(images)} images", flush=True)
    before = _state(adapter)
    chunks = []
    progress = _image_progress(len(images), verbose)
    try:
        for start in range(0, len(images), batch_size):
            inputs = tf.convert_to_tensor(images[start:start + batch_size])
            # Horizontal flips are cached separately and selected only during probe training.
            if flip:
                inputs = tf.reverse(inputs, axis=[2])
            output = np.asarray(adapter.readout_features(inputs, last_layers).numpy(), dtype="float32")
            # A malformed layer endpoint must not silently enter the linear/kNN protocol.
            if output.shape != (len(inputs), spec["width"]) or not np.isfinite(output).all():
                raise ValueError("Frozen readout returned nonfinite or misaligned feature vectors.")
            chunks.append(output)
            # The native bar refreshes at its normal interval, including the final partial batch.
            if progress is not None:
                progress.add(len(output))
    finally:
        _require_frozen(before, adapter)
    return np.concatenate(chunks, axis=0)


def _labels(values: np.ndarray, classes: list[int], count: int) -> np.ndarray:
    """Map exact external IDs to the shared declared benchmark vocabulary.

    Map count integer values through the ordered classes into an int32 column vector of
    shape [count]. ValueError identifies an invalid vocabulary, misalignment or undeclared
    ID.
    """

    values = np.asarray(values)
    # Distinct integer vocabulary and aligned integer labels prevent task-aware relabelling.
    if (not classes or len(set(classes)) != len(classes) or any(type(value) is not int for value in classes)
            or values.shape != tuple([count]) or not np.issubdtype(values.dtype, np.integer)
            or not np.isin(values, classes).all()):
        raise ValueError("Readout labels must align with the distinct declared integer class vocabulary.")
    lookup = {value: index for index, value in enumerate(classes)}
    return np.asarray([lookup[int(value)] for value in values], dtype="int32")


def classification_metrics(predictions: np.ndarray, labels: np.ndarray, classes: list[int], 
                           task_classes: list[list[int]] | None = None) -> dict[str, object]:
    """Summarize two aligned integer vectors of dataset class IDs.

    The returned overall accuracy weights each example equally. Per-class and
    optional per-task records include count, correct and accuracy, with None
    for an empty group. Task groups must partition the declared vocabulary.

    Args:
        predictions (np.ndarray): Predicted external class IDs, integer vector [N].
        labels (np.ndarray): Ground-truth external class IDs in the same row order.
        classes (list[int]): Ordered, distinct class vocabulary for both vectors.
        task_classes (list[list[int]] | None): Optional disjoint, complete
            partition. None leaves the per-task list empty.

    Returns:
        dict: Count, correct and accuracy at the overall, class and optional
            task levels. Accuracies are fractions in [0, 1].

    Raises:
        ValueError: The cohort is empty, the IDs are invalid or misaligned,
            or the task groups do not partition the vocabulary.
    """

    truth = _labels(labels, classes, len(labels))
    predicted = _labels(predictions, classes, len(labels))
    correct = predicted == truth
    # Empty endpoints cannot define an observed accuracy.
    if len(correct) == 0:
        raise ValueError("Readout evaluation requires a nonempty endpoint.")
    per_class = {}
    for index, value in enumerate(classes):
        selected = truth == index
        count = int(selected.sum())
        per_class[str(value)] = {"count": count, "correct": int(correct[selected].sum()), 
                                 "accuracy": float(correct[selected].mean()) if count else None}
    task_results = []
    # Optional tasks must form a disjoint partition of the same declared vocabulary.
    if task_classes is not None:
        flattened = [value for task in task_classes for value in task]
        # Duplicated/missing classes would change the meaning of average continual accuracy.
        if sorted(flattened) != sorted(classes) or any(not task for task in task_classes):
            raise ValueError("Readout task classes must partition the complete class vocabulary.")
        for task in task_classes:
            selected = np.isin(labels, task)
            count = int(selected.sum())
            task_results.append({"classes": list(task), "count": count, 
                                 "correct": int(correct[selected].sum()), 
                                 "accuracy": float(correct[selected].mean()) if count else None})
    return {"accuracy": float(correct.mean()), "correct": int(correct.sum()), 
            "count": len(correct), "per_class": per_class, "tasks": task_results, 
            "prediction_scope": "all_declared_classes"}


def paper_transfer_metrics(accuracy_matrix: np.ndarray, 
                           independent_baselines: np.ndarray) -> dict[str, object]:
    """Compute TMCL Appendix B equations 9 and 10 from a full global-vocabulary matrix.

    Rows of the complete T-by-T matrix are completed representation sessions;
    columns are evaluation tasks, including future tasks at earlier sessions.
    Every cell uses the same full-benchmark classifier vocabulary. Baseline i
    is the task-agnostic kNN accuracy of an independently trained, from-scratch
    task-i-only VI/Barlow encoder, with the same full-label evaluation bank.
    It is neither A[i,i] nor the random-initialization accuracy. Callers must
    authenticate those data/training identities; arrays alone cannot prove them.

    Inputs are finite accuracy fractions in [0,1]. BT averages each task's
    later-session differences from its independent baseline, then averages
    tasks. FT analogously uses each task's earlier sessions. No conventional
    final-minus-diagonal backward-transfer metric is substituted.
    Source: https://arxiv.org/html/2505.14125v3#A2.SS1

    accuracy_matrix is [T,T]. independent_baselines is a length-T vector in matching task
    order. ValueError identifies incomplete shapes, fewer than two tasks or values outside
    the finite accuracy-fraction scale.
    """

    matrix = np.asarray(accuracy_matrix, dtype="float64")
    baseline = np.asarray(independent_baselines, dtype="float64")
    # Both off-diagonal directions and every independent baseline must be observed.
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2
            or baseline.shape != tuple([matrix.shape[0]])
            or not np.isfinite(matrix).all() or not np.isfinite(baseline).all()):
        raise ValueError("Paper transfer requires a complete finite T-by-T matrix and T independent baselines, T>=2.")
    # Accuracy normalization prevents mixing fractions and percentage-point inputs.
    if np.any((matrix < 0.) | (matrix > 1.)) or np.any((baseline < 0.) | (baseline > 1.)):
        raise ValueError("Paper transfer accuracies and baselines must be fractions in [0,1].")
    tasks = matrix.shape[0]
    backward = [float(np.mean(matrix[index + 1:, index] - baseline[index]))
                for index in range(tasks - 1)]
    forward = [float(np.mean(matrix[:index, index] - baseline[index]))
               for index in range(1, tasks)]
    bt = float(np.mean(backward))
    ft = float(np.mean(forward))
    return {"paper_bt": bt, "paper_ft": ft, 
            "paper_bt_percentage_points": 100. * bt, "paper_ft_percentage_points": 100. * ft, 
            "backward_by_task": backward + [None], "forward_by_task": [None] + forward, 
            "tasks": tasks, "units": "accuracy_fraction", 
            "baseline_definition": "independent_task_only_VI_Barlow_encoder_global_vocabulary_kNN", 
            "matrix_definition": "all_sessions_by_all_tasks_global_vocabulary", 
            "equations": "TMCL_v3_Appendix_B_9_10"}


class _EpochCosine(tf.keras.callbacks.Callback):
    """Apply reference CosineAnnealingLR's epoch clock with no minibatch decay."""

    def __init__(self, initial_rate: float, epochs: int) -> None:
        """Bind the fresh probe's scaled initial rate and total epoch horizon.

        initial_rate is the peak probe rate and epochs gives the cosine horizon.
        """

        super().__init__()
        self.initial_rate = initial_rate
        self.epochs = epochs
        self.rates: list[float] = []

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        """Set one rate shared by every complete batch in this epoch.

        The zero-based epoch sets the cosine position. Optional Keras logs are unused.
        """

        rate = self.initial_rate * .5 * (1. + np.cos(np.pi * epoch / self.epochs))
        self.model.optimizer.learning_rate.assign(rate)
        self.rates.append(float(rate))


def _readout_metrics(predict: Callable[[np.ndarray], np.ndarray], features: np.ndarray, labels: np.ndarray, 
                     classes: list[int], task_classes: list[list[int]] | None, adapter: object, 
                     last_layers: int, feature_batch_size: int, 
                     validation_data: tuple[np.ndarray, np.ndarray] | None = None, verbose: int | str = 0) -> dict:
    """Score the primary features and optional validation images with one fixed predictor.

    Both splits use the same class IDs, task partition and frozen feature settings.
    Keep the counts and accuracies separate even when the split sizes differ.
    """

    scores = {"metrics": classification_metrics(predict(features), labels, classes, task_classes)}
    # Only legacy requests a second split at the same representation boundary.
    if validation_data is not None:
        images, targets = validation_data
        validation = extract_frozen_features(adapter, images, last_layers, feature_batch_size, verbose=verbose)
        scores["validation_metrics"] = classification_metrics(predict(validation), targets, classes, task_classes)
    return scores


def linear_evaluate(adapter: object, train_images: np.ndarray, train_labels: np.ndarray, 
                    eval_images: np.ndarray, eval_labels: np.ndarray, classes: list[int], 
                    task_classes: list[list[int]] | None = None, epochs: int = 100, 
                    batch_size: int = 1024, last_layers: int = 4, 
                    feature_batch_size: int = 256, base_learning_rate: float = .1, 
                    verbose: int | str = 0, seed: int = 101, **kwargs: object) -> dict[str, object]:
    """Fit a fresh native linear probe on all training labels and evaluate clean images.

    The fixed encoder permits exact caching of both horizontal-flip states;
    each shuffled training row chooses a new Bernoulli(.5) flip on each epoch.
    This preserves online flip semantics without rerunning a frozen backbone.
    Native MNIST (28x28 grayscale) uses only clean features, without reflections.
    ``base_learning_rate`` is scaled by batch_size/256, as in the reference.
    The last incomplete training batch is dropped; evaluation retains all rows.

    Args:
        adapter: Frozen native backbone and modulation bank for feature extraction.
        train_images, eval_images (np.ndarray): Finite NHWC arrays in model coordinates.
        train_labels, eval_labels (np.ndarray): Aligned one-dimensional integer
            IDs. The training labels must cover all classes.
        classes (list[int]): Ordered external vocabulary for the probe columns.
        task_classes (list[list[int]] | None): Optional complete partition for
            task-wise evaluation. None returns overall and class results only.
        epochs (int): Positive number of full probe epochs. Defaults to 100.
        batch_size (int): Probe training batch. Default 1024 requires at least
            1024 training examples. Each epoch uses floor(N / batch_size) updates.
        last_layers (int): Number of trailing blocks whose pooled features are
            concatenated. Default 4.
        feature_batch_size (int): Extraction and evaluation-prediction chunk size.
            Default 256.
        base_learning_rate (float): SGD's reference rate at batch size 256.
            Default 0.1. The scaled peak follows an epoch cosine schedule with momentum 0.9.
        verbose (int | str): Progress setting, silent by default (0).
        seed (int): Seed for head initialization, shuffling and applicable flips.
            Default 101.
        **kwargs: Optional validation_data=(images, labels) in the same format as
            the evaluation split. Adds validation_metrics from the same fitted head.

    Returns:
        dict: Classification metrics, feature specification, optimizer update
            count, rates, training history and serialized linear head weights.

    Raises:
        ValueError: The training set misses a class or full batch, the epoch
            budget is invalid, or the feature/label contract is violated.
        RuntimeError: The backbone changes or the number of updates differs
            from the full-budget count.
    """

    train_labels = _labels(train_labels, classes, len(train_images))
    _labels(eval_labels, classes, len(eval_images))
    # Dropping every training row or using a fractional horizon cannot fit the stated probe.
    if type(epochs) is not int or epochs < 1 or len(train_images) < batch_size:
        raise ValueError("Linear evaluation requires positive integer epochs and at least one full batch.")
    # An absent declared class would silently replace the full-benchmark readout with a sparse one.
    if set(train_labels.tolist()) != set(range(len(classes))):
        raise ValueError("Linear training labels must cover every declared class.")
    # Show the two distinct cohorts before building their feature caches.
    if verbose:
        print(f"TMCL linear readout training={len(train_images)} evaluation={len(eval_images)} epochs={epochs}", flush=True)
    before = _state(adapter)
    clean = extract_frozen_features(adapter, train_images, last_layers, feature_batch_size, verbose=verbose)
    mnist = np.asarray(train_images).shape[1:] == (28, 28, 1)
    # Native digit identity is not invariant to horizontal reflection; cache only clean features.
    if mnist:
        variants = tf.constant(clean)
        rng = None
    # Preserve the original RGB feature cache and random stream exactly.
    else:
        flipped = extract_frozen_features(adapter, train_images, last_layers, feature_batch_size, flip=True, verbose=verbose)
        variants = tf.constant(np.stack([clean, flipped], axis=1))
        rng = tf.random.Generator.from_seed(derive_seed(seed, "tmcl_linear_flip"))
    evaluation = extract_frozen_features(adapter, eval_images, last_layers, feature_batch_size, verbose=verbose)

    def choose_flip(indices: tf.Tensor) -> tf.Tensor:
        """Select clean digit features or one independently flipped RGB feature per row.

        indices addresses rows of the fixed training feature cache.
        """

        # Native MNIST has one feature variant and consumes no flip randomness.
        if mnist:
            return tf.gather(variants, indices)
        choice = tf.cast(rng.uniform(tf.shape(indices), dtype=tf.float32) < .5, tf.int32)
        return tf.gather_nd(variants, tf.stack([tf.cast(indices, tf.int32), choice], axis=1))

    dataset = get_dataset(
        np.arange(len(clean), dtype="int32"), train_labels, 
        shuffle_buffer=len(clean), batch_size=batch_size, drop_remainder=True, 
        augment_fn=choose_flip, num_parallel_calls=1, prefetch=False, 
        seed=derive_seed(seed, "tmcl_linear_shuffle")
    )
    rate = base_learning_rate * batch_size / 256.
    model = _get_classifier_model(
        len(classes), model_type="DNN", dropout_rate=0., 
        compile_args={"optimizer": TMCLSGD(learning_rate=rate, momentum=.9), 
                      "loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]}, 
        architecture_kwargs={"input_shape": tuple([clean.shape[1]]), "hidden_dims": (), 
                             "use_batch_norm": False}, verbose=verbose, seed=seed
    )
    # Native Linear initialization uses independent uniform kernel and bias distributions.
    initializer = np.random.default_rng(derive_seed(seed, "tmcl_linear_initialization"))
    bound = 1. / np.sqrt(clean.shape[1])
    model.layers[-1].set_weights([
        initializer.uniform(-bound, bound, (clean.shape[1], len(classes))).astype("float32"), 
        initializer.uniform(-bound, bound, len(classes)).astype("float32")
    ])
    schedule = _EpochCosine(rate, epochs)

    def predict(features: np.ndarray) -> np.ndarray:
        """Map frozen features to external class IDs using the fitted linear head."""

        probabilities = model.predict(features, batch_size=feature_batch_size, verbose=verbose)
        return np.asarray(classes)[np.argmax(probabilities, axis=1)]

    try:
        history = train_model(
            None, model, dataset, save_config_=False, extra_callbacks=[schedule], 
            epochs=epochs, results_path=None, show_images=True, save_gifs=False, 
            report_every_epoch=False, save_weights=False, use_tensorboard=False, verbose=verbose
        )
        expected_updates = epochs * (len(clean) // batch_size)
        # Full-budget probes do not permit early stopping or missing training batches.
        if int(model.optimizer.iterations.numpy()) != expected_updates:
            raise RuntimeError("Linear probe optimizer count differs from the declared full budget.")
        # Prediction runs on cached features after the separate linear fit has completed.
        if verbose:
            print("TMCL linear readout prediction", flush=True)
        scores = _readout_metrics(predict, evaluation, np.asarray(eval_labels), classes, task_classes, 
                                  adapter, last_layers, feature_batch_size, verbose=verbose, **kwargs)
    finally:
        _require_frozen(before, adapter)
    # Report accuracy only after the frozen state and predictions have been verified.
    if verbose:
        metrics = scores["metrics"]
        print(f"TMCL linear readout accuracy={metrics['accuracy']:.6g} ({metrics['correct']}/{metrics['count']})", flush=True)
    return {"method": "linear", **scores, 
            "feature_spec": adapter.readout_spec(last_layers), "classes": list(classes), 
            "epochs": epochs, "batch_size": batch_size, "optimizer_updates": expected_updates, 
            "learning_rates": schedule.rates, "history": history, "seed": seed, 
            "train_rows": len(clean), "train_labels": "all_supplied_training_labels", 
            "augmentation": "none_mnist" if mnist else "independent_horizontal_flip_p0.5", "l2_normalize": False, 
            "head_weights": [value.tolist() for value in model.get_weights()]}


def weighted_knn_predict(bank: np.ndarray, bank_labels: np.ndarray, queries: np.ndarray, 
                         classes: list[int], neighbors: int = 20, 
                         temperature: float = .07, batch_size: int = 256, verbose: int | str = 0) -> np.ndarray:
    """Predict an int64 class-ID vector for finite [Q,F] query features.

    Supply a finite [N,F] bank and N integer labels covering the declared
    classes. Features are converted to float32 and L2-normalized. Each query
    votes using its top neighbors weighted by exp(cosine / temperature).
    A neighborhood exceeding the bank size raises ValueError.

    Args:
        bank (np.ndarray): Finite [N, F] matrix of training features.
        bank_labels (np.ndarray): Integer vector [N] containing every declared class.
        queries (np.ndarray): Finite nonempty [Q, F] matrix with the same width.
        classes (list[int]): Distinct external IDs in output-column order.
        neighbors (int): Number of votes per query, from 1 to N. Default 20.
        temperature (float): Positive cosine-vote temperature, default 0.07.
            Smaller values emphasize the closest neighbor.
        batch_size (int): Number of query rows per similarity matrix. Default 256.
            Each query still uses the entire bank.
        verbose (int | str): Progress setting, silent by default (0).

    Returns:
        np.ndarray: Int64 [Q] vector of external class IDs. An exact tie in
            aggregate votes uses the first tied class in classes.

    Raises:
        ValueError: The neighborhood, feature matrices, labels or vocabulary
            violate the bank/query contract.
    """

    bank = np.asarray(bank, dtype="float32")
    queries = np.asarray(queries, dtype="float32")
    labels = _labels(bank_labels, classes, len(bank))
    # A silently clipped neighborhood changes the published readout and is not permitted.
    if type(neighbors) is not int or neighbors < 1 or neighbors > len(bank):
        raise ValueError("kNN requires an integer neighborhood no larger than its complete bank.")
    # Malformed and nonfinite matrices cannot define the reference feature bank.
    if (bank.ndim != 2 or queries.ndim != 2 or len(queries) == 0 or bank.shape[1] != queries.shape[1]
            or not np.isfinite(bank).all() or not np.isfinite(queries).all()):
        raise ValueError("kNN features must be aligned finite vectors.")
    # A bank missing a declared class cannot represent the stated full-benchmark evaluation.
    if set(labels.tolist()) != set(range(len(classes))):
        raise ValueError("kNN bank must contain every declared class.")
    # F.normalize's norm floor 1e-12 is a squared-norm floor 1e-24 in TensorFlow.
    normalized = tf.math.l2_normalize(tf.constant(bank), axis=1, epsilon=1e-24)
    predictions = []
    progress = _image_progress(len(queries), verbose)
    # Identify the query pass after the two feature extractions.
    if verbose:
        print("TMCL kNN prediction", flush=True)
    for start in range(0, len(queries), batch_size):
        current = tf.math.l2_normalize(tf.constant(queries[start:start + batch_size]), axis=1, epsilon=1e-24)
        cosine = tf.linalg.matmul(current, normalized, transpose_b=True)
        similarity, indices = tf.math.top_k(cosine, k=neighbors, sorted=True)
        weights = tf.exp((similarity - similarity[:, :1]) / temperature)
        votes = tf.reduce_sum(tf.one_hot(tf.gather(labels, indices), len(classes)) * weights[..., None], axis=1)
        predictions.extend(np.asarray(classes)[tf.argmax(votes, axis=1).numpy()].tolist())
        # Update the native bar with the actual number of completed query rows.
        if progress is not None:
            progress.update(len(predictions))
    return np.asarray(predictions, dtype="int64")


def knn_evaluate(adapter: object, train_images: np.ndarray, train_labels: np.ndarray, 
                 eval_images: np.ndarray, eval_labels: np.ndarray, classes: list[int], 
                 task_classes: list[list[int]] | None = None, neighbors: int = 20, 
                 temperature: float = .07, feature_batch_size: int = 256, verbose: int | str = 0, 
                 **kwargs: object) -> dict[str, object]:
    """Evaluate clean last-layer features with a full-label bank and no learned probe.

    Args:
        adapter: Frozen native model supplying its final block's pooled features.
        train_images, eval_images (np.ndarray): Training-bank and query images,
            respectively, as finite NHWC arrays in model coordinates.
        train_labels, eval_labels (np.ndarray): Aligned one-dimensional integer
            vectors of external class IDs. The bank must contain all classes.
        classes (list[int]): Ordered class vocabulary for voting and reporting.
        task_classes (list[list[int]] | None): Optional complete partition for
            per-task accuracy. Defaults to None.
        neighbors (int): Number of bank rows per vote, default 20. The bank
            must contain at least this many rows.
        temperature (float): Positive vote temperature, default 0.07.
        feature_batch_size (int): Extraction and query chunk size, default 256.
        verbose (int | str): Progress setting. Default 0 is silent.
        **kwargs: Optional validation_data=(images, labels) in the same format as
            the query split. Adds validation_metrics using the same feature bank.

    Returns:
        dict: Classification metrics, feature specification, bank size,
            vote settings and counts of zero-norm bank and query vectors.
    """

    # Announce the bank and query cohorts before the two clean feature passes.
    if verbose:
        print(f"TMCL kNN readout bank={len(train_images)} queries={len(eval_images)} neighbors={neighbors}", flush=True)
    bank = extract_frozen_features(adapter, train_images, 1, feature_batch_size, verbose=verbose)
    queries = extract_frozen_features(adapter, eval_images, 1, feature_batch_size, verbose=verbose)

    def predict(features: np.ndarray) -> np.ndarray:
        """Vote on the supplied features against the same full training bank."""

        return weighted_knn_predict(
            bank, train_labels, features, classes, neighbors, temperature, feature_batch_size, verbose=verbose
        )

    scores = _readout_metrics(predict, queries, np.asarray(eval_labels), classes, task_classes, 
                              adapter, 1, feature_batch_size, verbose=verbose, **kwargs)
    # Report the count as well as the fraction for bounded query cohorts.
    if verbose:
        metrics = scores["metrics"]
        print(f"TMCL kNN readout accuracy={metrics['accuracy']:.6g} ({metrics['correct']}/{metrics['count']})", flush=True)
    return {"method": "weighted_knn", **scores, 
            "feature_spec": adapter.readout_spec(1), "classes": list(classes), 
            "neighbors": neighbors, "temperature": temperature, "bank_rows": len(bank), 
            "zero_norm_bank_rows": int(np.sum(np.linalg.norm(bank, axis=1) == 0)), 
            "zero_norm_query_rows": int(np.sum(np.linalg.norm(queries, axis=1) == 0)), 
            "train_labels": "all_supplied_training_labels", "augmentation": None, "l2_normalize": True}
