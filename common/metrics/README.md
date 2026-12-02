# Generative replay metrics

Each public class lives in its own module and is available from `common.metrics`.
They follow the existing Keras `update_state`, `result`, `reset_state` and
`get_config` interfaces and are registered for Keras serialization.

| Class | `update_state(y_true, y_pred)` inputs | `result()` |
| --- | --- | --- |
| `FID` | Real and generated feature matrices | Scalar Fréchet distance, lower is better |
| `KID` | Real and generated feature matrices | Scalar unbiased cubic-kernel MMD squared, lower is better |
| `GenerativePrecisionRecall` | Real and generated feature matrices | Dictionary containing `precision` and `recall`, higher is better |
| `ConditionalLabelConsistency` | Requested sparse labels and independent classifier scores | Scalar accuracy |
| `TSTR` | Real sparse labels and scores from a classifier trained on synthetic data | Scalar real-test accuracy |

Importing or constructing these metrics does not download a network, generate
samples, or train a classifier. TSTR training occurs only in its explicit
`evaluate` method. `reset_state` clears accumulated observations; serializing a
configuration recreates an empty metric.

## Feature population metrics

Pass finite floating feature matrices shaped `[sample_count, feature_dim]`.
The real and generated populations may have different sizes. All updates belong
to one evaluation population until `reset_state` is called. Image tensors are
not flattened automatically. For FID/KID, use fixed Inception-v3 pooled features;
other embeddings produce a Fréchet/MMD feature distance rather than a directly
comparable Inception score.

```python
from common.metrics import FID, KID, GenerativePrecisionRecall


# Features come from the same fixed extractor and preprocessing for both sets.
fid = FID(feature_dim=2048)
kid = KID(feature_dim=2048, max_samples=10000)
coverage = GenerativePrecisionRecall(
    feature_dim=2048, max_samples=10000, num_neighbors=3
)

for real_features, generated_features in feature_batches:
    fid.update_state(real_features, generated_features)
    kid.update_state(real_features, generated_features)
    coverage.update_state(real_features, generated_features)

scores = {"fid": fid.result(), "kid": kid.result(), **coverage.result()}
```

FID streams counts, feature sums and outer-product sums, using sample covariance
with denominator `n - 1`. It defaults to float64 and uses a symmetric covariance
square root that also handles singular covariance matrices. Use float32 or
float64 for its state. FID needs at least two real and two generated samples.

KID evaluates the unbiased estimator with kernel `(x @ y / feature_dim + 1)^3`.
It excludes within-population self pairs and retains negative finite-sample
estimates. Results are unscaled; multiply by 1000 only when clearly labelling a
report as `KID × 1000`. It needs at least two samples in each population.

Generative precision/recall follows the kth-neighbour manifold definition:
precision counts generated features inside real feature balls; recall counts
real features inside generated feature balls. Self indices are excluded when
finding radii, while duplicate observations remain legitimate neighbours. Both
populations must contain more than `num_neighbors` samples. The returned dictionary
is intended for explicit reporting; its keys are `precision` and `recall`.

KID and precision/recall retain up to `max_samples` features **per population**.
Overflow raises before updating either population; samples are never silently
discarded. Memory for the two feature buffers is
`2 * max_samples * feature_dim * bytes_per_value`. Pairwise computation is
quadratic in sample count, with temporary matrices bounded by `block_size` rows.
Call `result` once after collecting features rather than after every input batch.
Use these buffered metrics on a single device; cross-replica population merging
is not implemented. TensorFlow graph updates are supported, but XLA is not
required or promised. Feature metrics reject `sample_weight` because weighted
population estimators are not implemented.

### Explicit image feature extraction

This is one TensorFlow/Keras extraction recipe. Creating the extractor may
download ImageNet weights, so do it explicitly in the chosen compute environment.
Reuse the same extractor across batches and metrics.

```python
import tensorflow as tf


extractor = tf.keras.applications.InceptionV3(
    include_top=False, weights="imagenet", pooling="avg"
)
extractor.trainable = False


def image_features(images: tf.Tensor) -> tf.Tensor:
    """Extract pooled features from RGB pixels in [0, 255]."""

    images = tf.image.resize(tf.cast(images, tf.float32), (299, 299), antialias=True)
    images = tf.keras.applications.inception_v3.preprocess_input(images)
    return extractor(images, training=False)
```

Apply this to both held-out real images and generated images, in inference
batches that fit available memory. Convert model-space images to the documented
pixel range first. Record the feature weights, resizing, normalization, reference
split and sample counts; this recipe is not a claim of numerical equivalence
to every published FID implementation. Per-class evaluation uses independent
metric instances or resets between classes.

## Conditional label consistency

Labels must be exact zero-based integers shaped `[N]` or `[N, 1]`. Predictions
are finite logits or probabilities shaped `[N, C]`; accuracy uses argmax. Map
classifier-free-guidance condition IDs to the classifier's output IDs explicitly.
The metric does not guess offsets or label vocabularies.

```python
from common.metrics import ConditionalLabelConsistency


consistency = ConditionalLabelConsistency()
consistency.update_state(requested_labels, independent_classifier_scores)
score = consistency.result()

# Or run a caller-owned classifier on already preprocessed generated images.
consistency.reset_state()
score = consistency.evaluate(
    generated_images, requested_labels, independent_classifier, batch_size=64
)
```

`test_step(images, labels, classifier, sample_weight=None)` and `evaluate` call
the classifier with `training=False`; neither resets prior state. `evaluate`
accepts eager arrays/tensors and batches inference. `update_state`/`test_step`
accept scalar or per-example weights. An independent classifier should be
validated on real images. Its architecture, preprocessing and weights remain
caller-owned and are not serialized inside the metric.

## Train on synthetic, test on real

`TSTR.evaluate` creates a fresh classifier through a factory, fits only synthetic
images and their **intended** labels, and scores real held-out data. Each call
resets the previous TSTR score. The factory must return a newly initialized,
compiled Keras model that accepts sparse labels and returns `[N, C] scores.
The zero-optimizer-iteration guard catches ordinary accidental reuse; ensuring
that initial weights have not already been trained remains the factory's contract.

```python
from common.metrics import TSTR


# make_classifier returns a fresh compiled classifier on every call.
metric = TSTR()
accuracy = metric.evaluate(
    synthetic_images, synthetic_labels, real_test_images, real_test_labels, 
    make_classifier, epochs=10, batch_size=64, verbose=0
)
```

TSTR performs no training in `update_state` or `result`. Use the ordinary metric
interface when managing synthetic classifier training yourself. Compare with a
real-data-trained classifier using the same architecture and training budget;
do not pass the real test set to classifier fitting or label synthetic images
using the evaluator's predictions. Factory-created classifiers are not retained
by the metric. Set model initialization/data-order seeds outside the evaluator
when reproducible repeated runs are needed.

## Project model integration

Diffusion wrapper constructor options enable FID and KID training objectives
and validation measurements on one-step reconstructions. The wrapper can also
score a classifier trained on synthetic images against clean real inputs.
[Wrapper configuration and metric definitions](../../diffusion/models/wrapper/README.md#reconstruction-losses-and-evaluation-metrics).

For reverse-diffusion replay, the continual learner scores generated candidates
before selection. Its feature metrics compare populations from the old classes.
For independent evaluations, generate samples, extract features and call the
metrics explicitly as above. Each metric's `update_state` and `result` operate
on TensorFlow tensors. For a multi-output classifier, pass an inference adapter
that returns the class scores to `ConditionalLabelConsistency.test_step` or
`evaluate`. The adapter must accept `training=False`.

## Focused checks

Run these in the compute environment authorized for the task:

```bash
python -m unittest common.tests.test_generative_feature_metrics common.tests.test_label_replay_metrics
```

The tests use small analytic feature sets and a tiny synthetic classifier;
they require no downloaded feature weights or datasets.

## Metric definitions

- FID: [Heusel et al., 2017](https://arxiv.org/abs/1706.08500).
- KID: [Bińkowski et al., 2018](https://arxiv.org/abs/1801.01401).
- Generative precision/recall: [Kynkäänniemi et al., 2019](https://arxiv.org/abs/1904.06991).
- Conditional consistency: [DeVries et al., 2019](https://arxiv.org/abs/1907.08175).
- TSTR/CAS: [Ravuri and Vinyals, 2019](https://papers.neurips.cc/paper_files/paper/2019/file/fcf55a303b71b84d326fb1d06e332a26-Paper.pdf).
