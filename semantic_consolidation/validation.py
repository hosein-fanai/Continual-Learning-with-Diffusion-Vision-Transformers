"""Single-pass semantic validation, noise telemetry and trained-state selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import tensorflow as tf

from common.runtime import derive_seed


def make_phase_validation(
    model: tf.keras.Model, inputs: np.ndarray, labels: np.ndarray, groups: Sequence[Sequence[int]], 
    batch_size: int, training_data: tuple[np.ndarray, np.ndarray] | None = None, 
    class_order: Sequence[int] | None = None, network_name: str | None = None, seed: int | None = None
) -> Callable[..., dict]:
    """Build a repeatable, single-pass validation callback for a semantic phase.

    inputs contains raw validation images in native NHWC geometry or MNIST [N,28,28].
    labels supplies N sparse IDs or N rows of class scores encoded by argmax. groups
    names classes in learner coordinates. With class_order=None, metric keys use
    these IDs. Pass an ordered sequence to report original dataset IDs instead.
    network_name=None evaluates model.test_network_name. batch_size bounds classifier
    and denoising batches. Supply an integer seed to repeat probe rows, classifier
    draws and denoising corruptions. The placeholder None raises ValueError.

    With training_data=None the result contains validation diagnostics only. A raw
    (images, labels) pair additionally measures a fixed balanced training sample of
    up to 32 rows per class. Every class in groups needs at least one row in each
    requested split. Missing data or a missing class raises ValueError.

    Call the returned function without arguments to score all native output columns.
    Passing True restricts competing columns to the class IDs in groups. Both modes
    use the same group-filtered validation images. The result gives task and class
    accuracy fractions, the unweighted mean across tasks, and noise_loss on up to
    32 validation rows per class. A nonfinite noise probe is reported as None.
    """

    from common.learner import _label_ids, _predict_diffusion_classes_on_network
    from common.trainer import _report_evaluation_random_streams
    from semantic_consolidation.weight_source import joint_loss_for_network


    # Stable samples and corruptions make change across semantic epochs interpretable.
    if seed is None or inputs is None or labels is None:
        raise ValueError("Semantic early stopping requires a validation split and a reproducible seed.")
    class_ids = [label for group in groups for label in group]
    original_labels = {label: label if class_order is None else int(class_order[label]) for label in class_ids}
    ids = _label_ids(labels)
    selected = np.isin(ids, class_ids)
    images, ids = np.asarray(inputs)[selected], ids[selected]

    def balanced_indices(pool_labels: np.ndarray, purpose: str) -> np.ndarray:
        """Select up to 32 real examples per seen class once per task.

        pool_labels supplies class IDs, and purpose identifies the deterministic sampling
        stream. A missing group class raises ValueError.
        """

        by_class = [np.flatnonzero(pool_labels == label) for label in class_ids]
        # Every class needs at least one observation to enter a balanced subset.
        if not by_class or any(len(indices) == 0 for indices in by_class):
            raise ValueError("Semantic validation needs examples for every seen class.")
        count = min(32, min(len(indices) for indices in by_class))
        rng = np.random.default_rng(derive_seed(seed, purpose))
        return np.concatenate([rng.choice(rows, count, replace=False) for rows in by_class])

    indices = balanced_indices(ids, "noise_probe")
    probe = model.preprocess(images[indices])
    # Native MNIST arrays may omit the singleton channel.
    if probe.shape.rank == 3:
        probe = probe[..., None]
    columns = model._map_classes(tf.convert_to_tensor(ids[indices]))
    train_images, train_ids = None, None
    # Training diagnostics use a small fixed subset of real examples.
    if training_data is not None:
        train_ids = _label_ids(training_data[1])
        chosen = balanced_indices(train_ids, "training_probe")
        train_images, train_ids = np.asarray(training_data[0])[chosen], train_ids[chosen]
    network_name = model.test_network_name if network_name is None else network_name

    def accuracies(batch_images: np.ndarray, batch_labels: np.ndarray, draw_seed: int, candidates: np.ndarray | None) -> tuple[list, dict]:
        """Reduce one classifier forward per image to both per-task and per-class accuracies.

        batch_images and batch_labels form the aligned raw cohort. draw_seed fixes
        classifier randomness. candidates optionally limits argmax to the supplied output
        columns.
        """

        with _report_evaluation_random_streams(model, seed=draw_seed):
            scores = _predict_diffusion_classes_on_network(model, batch_images, batch_labels, batch_size, network_name, verbose=False)
        expected = np.asarray(model._map_classes(tf.convert_to_tensor(batch_labels))).reshape(-1)
        # A retention probe restricts competition to the mapped columns of previously learned groups.
        predicted = np.argmax(scores, axis=-1) if candidates is None else candidates[np.argmax(scores[:, candidates], axis=-1)]
        correct = predicted == expected
        return ([float(np.mean(correct[np.isin(batch_labels, group)])) for group in groups], 
                {str(original_labels[label]): float(np.mean(correct[batch_labels == label])) for label in class_ids})

    def measure(restrict_to_group_classes: bool = False) -> dict:
        """Return classifier and denoising measurements without advancing training RNGs.

        The default restrict_to_group_classes=False scores all native output columns.
        True limits argmax to the selected groups. The image cohort is identical.
        """

        candidates = np.asarray(model._map_classes(tf.constant(class_ids))).reshape(-1) if restrict_to_group_classes else None
        row, by_class = accuracies(images, ids, seed, candidates)
        total = 0.
        loss_fn = joint_loss_for_network(model, network_name)
        for start in range(0, len(indices), batch_size):
            end = min(start + batch_size, len(indices))
            losses = loss_fn(probe[start:end], columns[start:end], seed=derive_seed(seed, "corruption", start), training=False)
            total += (end - start) * float(losses["noise_loss"])
        noise = total / len(indices)
        result = {"accuracy": float(np.mean(row)), "task_accuracies": row, "class_accuracies": by_class, "network_name": network_name, 
                  "task_classes": [[original_labels[label] for label in group] for group in groups], 
                  "noise_loss": noise if np.isfinite(noise) else None}
        # Optional training diagnostics reuse one ordinary classifier pass on the subset.
        if train_images is not None:
            train_row, train_classes = accuracies(train_images, train_ids, derive_seed(seed, "training_accuracy"), candidates)
            result.update(training_subset_task_accuracies=train_row, training_subset_class_accuracies=train_classes, 
                          training_subset_size=len(train_ids))
        return result

    return measure


class PhaseEarlyStopping(tf.keras.callbacks.Callback):
    """Restore the highest measured validation accuracy among trained epochs.

    Record phase entry at epoch zero for comparison. At each scheduled check
    and at the final epoch, score the updated model. A strict new best saves
    the supplied variables. Patience counts checks since the last accuracy
    gain of at least ``min_delta`` in fractional units. Checkpoint selection
    uses accuracy alone. The observer receives entry, epoch and restored events.
    """

    def __init__(
        self, measure: Callable[[], dict], variables: Sequence[tf.Variable], epoch_steps: int, 
        total_steps: int, patience: int, interval: int, min_delta: float, observe: Callable[[dict], None] | None = None
    ) -> None:
        """Bind the phase budget, restorable variables and optional durable event observer.

        measure returns validation metrics. variables supplies the state to snapshot.
        epoch_steps and total_steps describe virtual epochs and the fit limit. patience
        counts checks, interval specifies the frequency and min_delta specifies the gain
        needed to reset patience. With observe=None events stay in this callback's
        history. A supplied observer receives each event as soon as it is recorded.
        """

        super().__init__()
        self.measure = measure
        self.observe = observe
        self.variables = list({id(variable): variable for variable in variables}.values())
        self.epoch_steps = epoch_steps
        self.total_steps = total_steps
        self.patience = patience
        self.interval = interval
        self.min_delta = min_delta
        self.best_epoch = 0
        self.best_accuracy = self.patience_accuracy = -np.inf
        self.wait = 0
        self.history: list[dict] = []
        self.stopped = False

    def _record(self, event: str, epoch: int, metrics: dict) -> dict:
        """Append the full validation record and notify the observer immediately.

        Tag metrics with event and epoch, keeping the complete row in history.
        """

        entry = {"event": event, "epoch": epoch, **metrics}
        self.history.append(entry)
        # HPO uses an atomic journal even when a worker later prunes or hits OOM.
        if self.observe is not None:
            self.observe(entry)
        return entry

    def on_train_begin(self, logs: dict | None = None) -> None:
        """Record the incoming model as a diagnostic reference.

        Keras supplies optional logs. Validation uses the held-out measurement callable.
        """

        self._record("entry", 0, self.measure())

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Measure trained checkpoints and apply patience at each scheduled check.

        epoch is the zero-based Keras epoch. Add measured validation accuracy and
        available noise loss to the epoch logs. Nonfinite accuracy raises ValueError.
        """

        epoch += 1
        completed = epoch * self.epoch_steps
        # Always include the final epoch even if it is between the scheduled checks.
        if epoch % self.interval and completed != self.total_steps:
            return
        metrics = self.measure()
        accuracy = metrics["accuracy"]
        # Invalid classification results cannot be treated as ordinary accuracy observations.
        if not np.isfinite(accuracy):
            raise ValueError("Semantic early stopping needs finite trained validation accuracy.")
        # Keras shares this mapping with the progress bar, History and TensorBoard.
        if logs is not None:
            logs["val_accuracy"] = accuracy
            # Some validation probes supply classifier accuracy alone.
            if metrics.get("noise_loss") is not None:
                logs["val_noise_loss"] = metrics["noise_loss"]
        self._record("epoch", epoch, metrics)
        # Preserve every strict accuracy improvement, including those smaller than min_delta.
        if accuracy > self.best_accuracy:
            self.best_accuracy, self.best_epoch, self.best_metrics = accuracy, epoch, metrics
            self.values = [variable.numpy() for variable in self.variables]
        # Compare to the last significant gain so smaller gains can accumulate.
        if accuracy > self.patience_accuracy and accuracy - self.patience_accuracy >= self.min_delta:
            self.patience_accuracy = accuracy
            self.wait = 0
        # Ties count as checks without progress, even when min_delta is zero.
        else:
            self.wait += 1
            # The restored winner proceeds into the next phase.
            if self.wait >= self.patience and completed < self.total_steps:
                self.model.stop_training = True
                self.stopped = True

    def restore(self) -> dict:
        """Restore the best trained state and publish its metrics and retained update count."""

        for variable, value in zip(self.variables, self.values):
            variable.assign(value)
        last_epoch = self.history[-1]["epoch"]
        metrics = {**self.best_metrics, "last_epoch": last_epoch, "applied_updates": last_epoch * self.epoch_steps, 
                   "retained_updates": self.best_epoch * self.epoch_steps}
        self._record("restored", self.best_epoch, metrics)
        return {"best_epoch": self.best_epoch, "best_accuracy": self.best_accuracy, 
                "stopped_early": self.stopped, "checks": self.history}
