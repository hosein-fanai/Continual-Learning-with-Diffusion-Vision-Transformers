"""Evaluate selected generative metrics on an old-class replay candidate pool."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import tensorflow as tf

from common.mechanistic import _label_ids
from common.metrics import ConditionalLabelConsistency, FID, GenerativePrecisionRecall, KID, TSTR
from common.metrics._features import positive_count
from common.recovery import capture_rng_state, restore_rng_state
from common.runtime import derive_seed


FEATURE_METRICS = frozenset({"fid", "kid", "precision", "recall"})
GENERATIVE_METRICS = FEATURE_METRICS | {"conditional_label_consistency", "tstr"}


def _bounded_population(
    images: np.ndarray, labels: np.ndarray, classes: np.ndarray, limit: int, seed: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample aligned rows without replacement using a private stream."""

    labels = _label_ids(labels)
    # Keep every requested or real label aligned with an eligible old-class image.
    if len(images) != len(labels) or not np.all(np.isin(labels, classes)):
        raise ValueError("Replay metric inputs require aligned rows from the declared old classes.")
    # Small pools keep their entire population, with no copy or permutation.
    if len(labels) <= limit:
        return np.asarray(images), labels
    indices = np.random.default_rng(seed).choice(len(labels), limit, replace=False)
    return np.asarray(images)[indices], labels[indices]


def _inception_inputs(images: np.ndarray | tf.Tensor, preprocess_mode: str | None) -> tf.Tensor:
    """Convert raw, unit or signed loader pixels into Inception's RGB input space."""

    images = tf.cast(images, tf.float32)
    # The grayscale loader can omit the channel axis.
    if images.shape.rank == 3:
        images = images[..., None]
    # Reshaping embeddings into image pixels would give meaningless Inception scores.
    if images.shape.rank != 4 or images.shape[-1] not in (1, 3):
        raise ValueError("Default Inception requires grayscale or RGB images. Supply a custom feature extractor for other inputs.")
    # Unit and signed loader coordinates have distinct conversions to nominal RGB intensities.
    if preprocess_mode in ("min-max", "fixed-min-max"):
        images = images * 255.
    # Map signed loader coordinates to the same range before Inception preprocessing.
    elif preprocess_mode in ("standardize", "fixed-standardize"):
        images = (images + 1.) * 127.5
    # Raw loader pixels already have the required scale. Other transforms need a domain extractor.
    elif preprocess_mode not in (None, ""):
        raise ValueError("Default Inception requires raw, unit, or signed pixels. Supply a custom feature extractor otherwise.")
    # Inception's pretrained first layer expects three channels.
    if images.shape[-1] == 1:
        images = tf.image.grayscale_to_rgb(images)
    images = tf.image.resize(images, (299, 299), antialias=True)
    return tf.keras.applications.inception_v3.preprocess_input(images)


def _load_evaluation_model(path: str | Path | None) -> tf.keras.Model:
    """Load fixed inference weights without consuming training's Python or NumPy seeds."""

    random_state = capture_rng_state()
    try:
        # A supplied Keras model owns its input domain, preprocessing and output vocabulary.
        if path is not None:
            return tf.keras.models.load_model(path, compile=False)
        return tf.keras.applications.InceptionV3(include_top=False, weights="imagenet", pooling="avg")
    finally:
        restore_rng_state(random_state)


def _tstr_score(
    generated: np.ndarray, generated_labels: np.ndarray, real: np.ndarray, real_labels: np.ndarray, classes: np.ndarray, 
    epochs: int, batch_size: int, seed: int | None
) -> float:
    """Fit a fresh seeded MLP only on synthetic rows, then score real rows in batches."""

    rng = np.random.default_rng(seed)
    inputs = tf.keras.Input(shape=generated.shape[1:], dtype="float32", name="replay_tstr_input")
    flattened = tf.keras.layers.Flatten(dtype="float32", name="replay_tstr_flatten")(inputs)
    hidden = tf.keras.layers.Dense(
        128, activation="relu", 
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=int(rng.integers(2 ** 31))), 
        dtype="float32", name="replay_tstr_hidden"
    )(flattened)
    outputs = tf.keras.layers.Dense(
        len(classes), kernel_initializer=tf.keras.initializers.GlorotUniform(seed=int(rng.integers(2 ** 31))), 
        dtype="float32", name="replay_tstr_logits"
    )(hidden)
    classifier = tf.keras.Model(inputs, outputs, name="replay_tstr")
    classifier.compile(optimizer="adam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    # Fit the synthetic-only input normalization as part of the auxiliary classifier.
    generated = np.asarray(generated, dtype=np.float32)
    mean = float(np.mean(generated, dtype=np.float64))
    scale = float(np.std(generated, dtype=np.float64)) or 1.
    generated = (generated - mean) / scale
    generated_targets = np.searchsorted(classes, generated_labels)
    for _ in range(epochs):
        order = rng.permutation(len(generated))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            classifier.train_on_batch(generated[batch], generated_targets[batch])
    # Using TSTR's ordinary accuracy interface keeps batch shuffling on its local stream.
    metric = TSTR(dtype="float32")
    real_targets = np.searchsorted(classes, real_labels)
    for start in range(0, len(real), batch_size):
        stop = start + batch_size
        metric.test_step((np.asarray(real[start:stop], dtype=np.float32) - mean) / scale, real_targets[start:stop], classifier)
    return float(metric.result())


class GeneratedReplayEvaluator:
    """Cache fixed inference models across tasks, with fresh metric state per pool.

    Custom Keras feature and classifier models consume loader-space batches and
    return a single matrix. Feature columns are embeddings, classifier columns
    are original dataset class IDs. With no custom extractor, image metrics use
    pooled ImageNet Inception-v3 features. Each population is independently
    capped at max_samples; the cap also bounds synthetic classifier training.
    """

    def __init__(
        self, metric_names: Iterable[str], feature_extractor_path: str | Path | None = None, 
        classifier_path: str | Path | None = None, max_samples: int = 512, tstr_epochs: int = 10
    ) -> None:
        """Select metric names and sources without constructing or loading a model."""

        self.metric_names = tuple(dict.fromkeys(metric_names))
        unknown = set(self.metric_names) - GENERATIVE_METRICS
        # A misspelled metric must not become a permanently empty report column.
        if unknown:
            raise ValueError(f"Unknown generative replay metrics: {sorted(unknown)}.")
        # The model under study cannot also serve as its independent label evaluator.
        if "conditional_label_consistency" in self.metric_names and not classifier_path:
            raise ValueError("conditional_label_consistency requires replay_metric_classifier_path for an independent classifier.")
        self.max_samples = positive_count(max_samples, "replay_metric_max_samples")
        self.tstr_epochs = positive_count(tstr_epochs, "replay_metric_tstr_epochs") if "tstr" in self.metric_names else tstr_epochs
        self.feature_extractor_path = feature_extractor_path
        self.classifier_path = classifier_path
        self._extractor = None
        self._classifier = None

    def _features(self, images: np.ndarray, preprocess_mode: str | None, batch_size: int) -> tf.Tensor:
        """Extract finite embedding rows in inference batches from one population."""

        batches = []
        for start in range(0, len(images), batch_size):
            inputs = images[start:start + batch_size]
            # Custom extractors own all preprocessing for their input domain.
            if self.feature_extractor_path is None:
                inputs = _inception_inputs(inputs, preprocess_mode)
            # Instantiate weights only on the first actually measurable feature population.
            if self._extractor is None:
                self._extractor = _load_evaluation_model(self.feature_extractor_path)
            features = tf.convert_to_tensor(self._extractor(inputs, training=False))
            # A spatial map or batch-reduced activation is not a matrix of sample embeddings.
            if features.shape.rank != 2 or features.shape[0] != len(inputs):
                raise ValueError("The replay feature extractor must return one [batch, feature_dim] matrix aligned with its inputs.")
            batches.append(features)
        return tf.concat(batches, axis=0)

    def evaluate(
        self, generated_images: np.ndarray, generated_labels: np.ndarray, real_images: np.ndarray | None, 
        real_labels: np.ndarray | None, old_classes: Sequence[int], preprocess_mode: str | None = None, 
        batch_size: int = 32, seed: int | None = None
    ) -> dict[str, float | None]:
        """Return requested scores, using None where their populations are insufficient.

        Supply held-out real data from the same old classes as the generated
        candidates, or a pair of None values if the split does not exist. Labels
        and old_classes use original dataset IDs. TSTR uses dense output columns
        for those classes, and requires at least two old classes. No metric here
        trains on the held-out real reference.
        """

        results = dict.fromkeys(self.metric_names)
        # Disabled reports need no dataset transformations or model creation.
        if not results:
            return results
        batch_size = positive_count(batch_size, "batch_size")
        classes = np.unique(_label_ids(old_classes))
        generated, generated_y = _bounded_population(
            generated_images, generated_labels, classes, self.max_samples, seed=derive_seed(seed, "generated")
        )
        # Every score requires at least one generated candidate.
        if not len(generated):
            return results
        # Intended-label agreement can be measured without a held-out real split.
        if "conditional_label_consistency" in results:
            # Reuse the same frozen comparison model across pools.
            if self._classifier is None:
                self._classifier = _load_evaluation_model(self.classifier_path)
            metric = ConditionalLabelConsistency(dtype="float32")
            results["conditional_label_consistency"] = float(metric.evaluate(
                generated, generated_y, self._classifier, batch_size=batch_size
            ))
        # A partially supplied reference cannot preserve label alignment.
        if (real_images is None) != (real_labels is None):
            raise ValueError("Real replay metric images and labels must be supplied together.")
        # All remaining methods compare with held-out real samples.
        if real_images is None or not results.keys() - {"conditional_label_consistency"}:
            return results
        real, real_y = _bounded_population(real_images, real_labels, classes, self.max_samples, seed=derive_seed(seed, "real"))
        # A split can exist but contain no examples of these old classes.
        if not len(real):
            return results
        features_needed = set(results) & FEATURE_METRICS
        # Both squared MMD and sample covariance require at least two rows per population.
        if min(len(real), len(generated)) < 2:
            features_needed -= {"fid", "kid"}
        # A directional manifold score needs k+1 centers but only one query.
        if len(real) <= 3:
            features_needed.discard("precision")
        # Recall estimates radii from generated centers instead.
        if len(generated) <= 3:
            features_needed.discard("recall")
        # Share the fixed embeddings only among selected and defined metrics.
        if features_needed:
            real_features = self._features(real, preprocess_mode, batch_size)
            generated_features = self._features(generated, preprocess_mode, batch_size)
            width = real_features.shape[1]
            capacity = max(len(real), len(generated))
            # Fréchet distance uses the feature means and covariances.
            if "fid" in features_needed:
                fid = FID(feature_dim=width)
                fid.update_state(real_features, generated_features)
                results["fid"] = float(fid.result())
            # The unbiased kernel score also uses the full retained feature populations.
            if "kid" in features_needed:
                kid = KID(feature_dim=width, max_samples=capacity)
                kid.update_state(real_features, generated_features)
                results["kid"] = float(kid.result())
            # Store a single pair of feature populations for both manifold directions.
            if features_needed & {"precision", "recall"}:
                manifold = GenerativePrecisionRecall(feature_dim=width, max_samples=capacity, num_neighbors=3)
                manifold.update_state(real_features, generated_features)
                for component in ("precision", "recall"):
                    # Estimate radii only for an enabled direction with sufficient centers.
                    if component in features_needed:
                        results[component] = float(manifold.result_for(component))
        # A one-class classifier has trivial accuracy regardless of image content.
        if "tstr" in results and len(classes) >= 2:
            results["tstr"] = _tstr_score(
                generated, generated_y, real, real_y, classes, self.tstr_epochs, batch_size, seed=derive_seed(seed, "tstr")
            )
        return results
