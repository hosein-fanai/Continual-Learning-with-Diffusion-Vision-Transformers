# Autoencoder APIs

`autoencoder` provides dense variational autoencoders for feature replay in
continual learning. These models operate on flat vectors such as 2,048-wide
Xception features; they do not contain convolutional image encoders.
The supported runtime is TensorFlow 2.20 with native Keras 3.

## `VariationalAutoencoder`

The encoder produces `z_mean`, `z_log_var`, and a reparameterized sample `z`.
The decoder reconstructs the original vector. Training minimizes:

```text
reconstruction_loss + beta * KL(q(z | x, y) || N(0, I))
```

The decoder reconstructs values in the units supplied by the caller. With
the default `last_activation="tanh"`, choose inputs in a compatible range.
For unbounded features a linear output is available. The conditional model
expects one-hot rows for training and integer class IDs for sampling.

| Mode | Constructor | Call/training input | `sample` return |
| --- | --- | --- | --- |
| Unconditional | `conditioned=False, class_num=None` | `x: [B, data_dim]` | `x_gen: [samples_per_label, data_dim]` |
| Conditional | `conditioned=True, class_num=C` | `(x, one_hot_y)` with labels `[B, C]` | `(x_gen, y_gen)` with `samples_per_label * len(labels)` rows |

```python
import tensorflow as tf
from autoencoder import VariationalAutoencoder


x_train = tf.reshape(tf.linspace(-1., 1., 8 * 16), (8, 16))
one_hot_y_train = tf.one_hot([0, 1, 0, 1, 0, 1, 0, 1], depth=2)
vae = VariationalAutoencoder(
    data_dim=16, 
    latent_dim=4, 
    hiddens_dims=(12, 8), 
    hiddens_kwargs={
        "actv": "relu", 
        "use_batch_norm": False, 
        "kernel_init": "glorot_uniform"
    }, 
    last_activation="linear", 
    beta=0.25, 
    conditioned=True, 
    class_num=2, 
    compile_args={"optimizer": "adam", "loss": "mean_squared_error"}, 
    name="feature_vae"
)

history = vae.train(
    x_train, one_hot_y_train, 
    train_num=-1, 
    epochs=1, 
    batch_size=4, 
    verbose=0
)

x_replay, y_replay = vae.sample(
    labels=[0, 1], 
    samples_per_label=3, 
    onehot_y_output=True
)
# x_replay.shape == (6, 16) and y_replay.shape == (6, 2)
```

`train()` returns a dictionary of per-epoch lists. Read the total loss as
`history["loss"]`, with reconstruction and KL losses in `"recon_loss"` and
`"kl_loss"`. The classifier example below also records `"clf_accuracy"`.

### Dictionary and keyword contracts

`hiddens_kwargs` is forwarded to every hidden block and accepts only:

- `actv`: a Keras activation name/callable; `"prelu"` creates a `PReLU` layer;
- `use_batch_norm`: bool; when true, Dense bias is disabled and the implemented
  order is Dense, activation, then batch normalization;
- `kernel_init`: a Keras initializer name or object.

Do not include `units`; widths come from `hiddens_dims`.
Each Dense block receives an independent clone of the selected initializer;
this prevents one reused unseeded initializer object from repeating the same
draw across encoder and decoder layers.

`compile_args` starts with Nadam at learning rate `0.1` and MSE, then accepts
any `tf.keras.Model.compile` key such as `optimizer`, `loss`, `metrics`,
`run_eagerly`, or `jit_compile` when supported by the installed TensorFlow.
Top-level `**kwargs` goes to `tf.keras.Model`, so common valid examples are
`name`, `dtype`, and `trainable`; unknown keys fail in Keras.

### Serialization

`VariationalAutoencoder` is registered with Keras and its `get_config()` records
the complete encoder/decoder topology, conditioning, activation/initializer,
dtype/name, and seed settings. `from_config(...)` and `clone_model(...)` rebuild
an independent, uncompiled architecture. Architecture config deliberately does
not carry learned weights, optimizer slots/iterations, or compile arguments;
use normal model/weight persistence for learned state and compile a direct clone
explicitly.
Observed conditional `seen_classes` IDs are retained as replay metadata, so full
model loading preserves the default `sample(labels=None)` class set. Older
artifacts without this metadata require explicit generation class IDs.

The model package exports are lazy and cached: `from autoencoder import
VariationalAutoencoder, VAEClassifier` avoids eagerly importing every
registered Keras module. The decoder callback now lives at
`common.callbacks.decoder_accuracy.DecoderAccuracy`; the compatibility export
`autoencoder.DecoderAccuracyCallback` resolves to that same class.
Importing the package installs lazy Keras registry proxies for both model
classes. Consequently, `import autoencoder` before `load_model(...)` restores
the canonical Python class (including `isinstance` and custom methods), while
direct `python -m autoencoder.<module>` execution still loads each module once.

`VAEClassifier` follows the same rule and additionally serializes its nested
classifier through Keras object serialization while omitting the inherited
`conditioned` key that its constructor fixes internally. Its classifier must
therefore be a registered/serializable Keras object for a portable config
round-trip; an arbitrary callable may still run but is not promised to
deserialize.

`train` accepts `train_num`, `epochs`, `batch_size`, `shuffle_buffer`, `seed`,
`validation_data`, `callbacks_list`, `callbacks_monitor`, `clf`, `verbose`, and
the optional positive `steps_per_epoch`. Setting the latter repeats the
prepared dataset and fixes the optimizer updates in each epoch; its default
`None` preserves finite-dataset fitting.
Its `train_num` behavior is:

- `-1`: use each supplied row once, with no manual resampling;
- any positive value: sample exactly that many rows with replacement.

Counts and architecture dimensions must be integers; fractions and booleans are
rejected. `epochs`, `batch_size`, and an explicit `steps_per_epoch` must be
positive. `shuffle_buffer=0` disables shuffling. Invalid counts fail before
fitting or changing observed-class metadata.

Automatic early stopping minimizes loss monitors and maximizes accuracy monitors.
For a custom metric with another direction, supply an explicit callback list.
Reconstruction losses are computed in the policy's variable dtype before
reduction, so mixed-float16 training avoids half-precision squared-error overflow.
Optional sample weights are relative, finite, nonnegative row weights normalized
to mean one within each batch. Rescaling them therefore preserves the balance of
reconstruction, KL and classification; an all-zero mask gives zero data losses.
Loss trackers summarize batch objectives using batch size. Keras regularization
penalties remain independent of the row mask.

To compare models trained with different reconstruction losses or KL weights,
evaluate held-out reconstruction mean squared error with the same preprocessing.
This metric measures how closely the model reconstructs a given input.

Conditional training records argmax label IDs in `seen_classes`. Calling
`sample(labels=None)` replays all recorded classes. An explicit empty class
list returns two empty Python lists; unconditional generation returns only the
sample array and ignores `labels`/`onehot_y_output`. Pass an integer
`samples_per_label`; the sampler no longer coerces floating counts to integers.
Seeded sampling now derives its stream using `"vae", "sample"`, so the same
seed and weights do not reproduce the previous `generate` stream.

Use `sample(labels=..., samples_per_label=...)` for generation. Replay,
decoder-accuracy callbacks, and final-image reporting use this API. The old
`generate(classes=..., samples_per_class=...)` spelling has no compatibility
alias. Conditional class IDs must be integers in `[0, class_num)`; sampling
never truncates a fractional class ID. A zero sampling count returns an empty
batch, while a negative count is rejected.

## `VAEClassifier`

`VAEClassifier` fixes conditional mode, attaches a classifier, and adds
`alpha * categorical_crossentropy` plus accuracy trackers. Its VAE reconstructs
from `(x, y)`, but its classifier predicts directly from `x`; ground-truth
labels therefore cannot leak into predictions through a label-conditioned
reconstruction. Classification cross-entropy is averaged over each batch.

The following example reuses the 16-feature inputs and two-class labels above.

```python
from autoencoder import VAEClassifier


classifier = tf.keras.Sequential([
    tf.keras.Input(shape=tuple([16])), 
    tf.keras.layers.Dense(2, activation="softmax")
])
model = VAEClassifier(
    class_num=2, 
    classifier=classifier, 
    alpha=0.01, 
    data_dim=16, 
    latent_dim=8, 
    compile_args={"optimizer": "adam"}
)
history = model.train(x_train, one_hot_y_train, epochs=1, train_num=-1, verbose=0)
```

Its `**kwargs` accepts the VAE architecture keys, `compile_args`, `compile`, and
Keras model keys. Pass the required `class_num` once as a constructor argument.
The model sets `conditioned=True` internally. Set `compile=False`
to construct without compiling, for example before supplying a custom compile
configuration later.

`VAEClassifier.train(**kwargs)` accepts only the base training controls
`train_num`, `epochs`, `batch_size`, `shuffle_buffer`, `seed`,
`validation_data`, `callbacks_list`, `verbose`, and `steps_per_epoch`. It
supplies `clf` and monitors `val_clf_accuracy` when validation is supplied,
otherwise `clf_accuracy`.

## Decoder accuracy callback

`common.callbacks.decoder_accuracy.DecoderAccuracy(classifier,
samples_per_label=500, seed=None)` is attached by `train(..., clf=...)` and
`VAEClassifier.train`. It samples every observed class, classifies
the generated features, and adds `decoder_accuracy` to Keras logs.

The callback calls `sample(samples_per_label=...)`. Keras classifiers receive
`training=False`; ordinary callables receive the generated vectors. Empty
generation and incompatible label/prediction batches are rejected before
accuracy is computed. Epoch-derived seeds keep callback sampling independent
from the encoder's reparameterization stream.

## Continual-learning integration

In direct mode, pass a conditional `VariationalAutoencoder` to
`common.learner.continually_learn` with `generative_model=model`. In config
mode, select `model.name="vae"`; `get_model` creates the VAE and expanding
standalone classifier, while `get_datasets` supplies one-hot labels through the
loader. The continual loop generates prior-class features before each task and
routes both VAE training and evaluation through `common.trainer`.

The dataset loader must return one-hot labels, and `data_dim` must match the
loaded image/feature width. `VAEClassifier` is intentionally unsupported in the
continual loop: its fixed full-class head exposes future logits. Use the
generator-only conditional VAE with the learner's expanding external
classifier instead.

See individual class and method docstrings with `help(...)` for tracker initial
state, exact tensor shapes, return dictionaries, callback composition, and
failure conditions.
