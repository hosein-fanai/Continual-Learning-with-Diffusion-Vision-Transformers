"""Evaluate one-step image reconstructions with frozen feature and classifier models."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import tensorflow as tf

from common.metrics.generative_precision_recall import squared_feature_distances
from common.replay_evaluation import FEATURE_METRICS, _inception_inputs, _load_evaluation_model
from diffusion.metrics.image_metrics import _accuracy, _membership, minibatch_fid, minibatch_kid


RECONSTRUCTION_METRICS = FEATURE_METRICS | {"conditional_label_consistency", "tstr"}


class ReconstructionImageMetrics:
    """Own fixed evaluation models and produce graph-safe per-batch scores and weights.

    Supply raw external pixels in [0,255] units to both populations. Custom
    models consume those external inputs directly, with preprocessing included
    in the saved model. The default extractor uses RGB ImageNet Inception-v3
    pooled features. FID and KID preserve gradients to reconstructed pixels.
    """

    def __init__(
        self, metric_names: Iterable[str], feature_extractor_path: str | Path | None = None, 
        classifier_path: str | Path | None = None, tstr_classifier_path: str | Path | None = None
    ) -> None:
        """Build only the inference models required by the union of configured metrics."""

        self.names = frozenset(metric_names)
        self.use_inception = feature_extractor_path is None
        self.extractor = None
        self.classifier = None
        self.tstr_classifier = None
        # Reject unknown names before resolving model files or pretrained weights.
        if self.names - RECONSTRUCTION_METRICS:
            raise ValueError(f"Unknown reconstruction metrics: {sorted(self.names - RECONSTRUCTION_METRICS)}")
        # A separate classifier, with known output vocabulary, defines label consistency.
        if "conditional_label_consistency" in self.names:
            if classifier_path is None:  # The wrapper classifier shares weights with the generator.
                raise ValueError("Reconstruction label consistency requires an independent classifier path.")
            self.classifier = _load_evaluation_model(classifier_path)
            self.classifier.trainable = False
        # TSTR evaluates real rows using a separate externally trained synthetic-only classifier.
        if "tstr" in self.names:
            if tstr_classifier_path is None:  # Auxiliary model training is outside the denoiser step.
                raise ValueError("TSTR requires a separate classifier trained only on synthetic data.")
            self.tstr_classifier = _load_evaluation_model(tstr_classifier_path)
            self.tstr_classifier.trainable = False
        # Label-only evaluations do not need feature weights.
        if self.names & FEATURE_METRICS:
            self.extractor = _load_evaluation_model(feature_extractor_path)
            self.extractor.trainable = False

    def _features(self, images: tf.Tensor) -> tf.Tensor:
        """Run the same frozen representation and preprocessing for either population."""

        # Custom feature models receive the raw external pixels for which they were saved.
        if self.use_inception:
            images = _inception_inputs(images, preprocess_mode=None)
        features = tf.convert_to_tensor(self.extractor(images, training=False))
        features = tf.ensure_shape(features, [None, None])
        tf.debugging.assert_equal(tf.shape(features)[0], tf.shape(images)[0], message="Feature extraction must preserve image rows.")
        feature_dtype = tf.float64 if features.dtype == tf.float64 else tf.float32
        return tf.debugging.check_numerics(tf.cast(features, feature_dtype), "Nonfinite reconstruction features.")

    def compute(
        self, real_pixels: tf.Tensor, reconstructed_pixels: tf.Tensor, labels: tf.Tensor, 
        metric_names: Iterable[str]
    ) -> dict[str, tuple[tf.Tensor, tf.Tensor]]:
        """Compute requested minibatch scores; an undefined statistic has zero aggregation weight.

        Supply a diffusion minibatch aligned across both images and labels.
        Both classifiers use the wrapper's unshifted target IDs. Every result
        is (scalar, eligible example count), both float32. TSTR uses real
        pixels and a previously synthetic-trained classifier; its held-out
        interpretation requires the caller to supply held-out real data.
        """

        names = set(metric_names)
        # A phase may select a subset of configured metrics but never an unconstructed evaluator.
        if names - self.names:
            raise ValueError(f"Unconfigured reconstruction metrics: {sorted(names - self.names)}")
        # A phase with no requested metrics never touches example or evaluator tensors.
        if not names:
            return {}
        zero = tf.constant(0., tf.float32)
        n = tf.shape(reconstructed_pixels)[0]
        tf.debugging.assert_equal(tf.shape(real_pixels)[0], n, message="Clean and reconstructed image rows must align.")
        tf.debugging.assert_equal(tf.shape(labels)[0], n, message="Image metrics need one target per reconstruction.")
        weight = tf.cast(n, tf.float32)
        results = {}
        feature_names = sorted(names & FEATURE_METRICS)
        # The same two extraction passes serve every selected feature metric.
        if feature_names:
            def feature_scores() -> dict[str, tuple[tf.Tensor, tf.Tensor]]:
                """Evaluate only valid distances after extracting both feature populations."""

                real = tf.stop_gradient(self._features(real_pixels))
                generated = self._features(reconstructed_pixels)
                scores = {}
                # FID and KID require two examples to define covariance/pair terms.
                if "fid" in names:
                    scores["fid"] = (tf.cast(minibatch_fid(real, generated), tf.float32), weight)
                if "kid" in names:  # MMD shares features but has its own estimation formula.
                    scores["kid"] = (tf.cast(minibatch_kid(real, generated), tf.float32), weight)
                # Manifold radii exclude self and need four rows for the third neighbour.
                if names & {"precision", "recall"}:
                    distances = squared_feature_distances(generated, real)
                    for direction in sorted(names & {"precision", "recall"}):
                        centers = real if direction == "precision" else generated
                        queries = distances if direction == "precision" else tf.transpose(distances)
                        scores[direction] = tf.cond(n >= 4, lambda: (_membership(centers, queries), weight), lambda: (zero, zero))
                return scores

            minimum = 2 if names & {"fid", "kid"} else 4
            results.update(tf.cond(n >= minimum, feature_scores, lambda: {key: (zero, zero) for key in feature_names}))
        # Score the intended dataset class of each reconstruction with the independent evaluator.
        if "conditional_label_consistency" in names:
            results["conditional_label_consistency"] = tf.cond(
                n > 0, lambda: (_accuracy(self.classifier, reconstructed_pixels, labels), weight), lambda: (zero, zero)
            )
        # TSTR scores real targets; it never fits a classifier or consumes reconstructed validation rows.
        if "tstr" in names:
            results["tstr"] = tf.cond(n > 0, lambda: (_accuracy(self.tstr_classifier, real_pixels, labels), weight), lambda: (zero, zero))
        return results
