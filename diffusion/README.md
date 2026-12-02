# Diffusion package

The `diffusion` package provides conditional image-diffusion architectures,
Keras training/sampling wrappers, reusable transformer and spatial layers,
noise schedules, callbacks, and metrics. The package targets TensorFlow 2.20
with native Keras 3
and uses channels-last image tensors.

Regression suites live in [`tests/`](tests/README.md). Run them from the project
root with `python -m unittest discover -s diffusion/tests -t .`.
`python common/test.py` also runs these suites through the project-wide class
coverage registry. Production module `__main__` blocks demonstrate their classes
with default settings and small synthetic inputs; for example,
`python -m diffusion.models.transformer.diffusion_transformer` runs one forward
pass. Required dimensions or companion objects are supplied where a class needs
them, while optional architecture and schedule settings retain their defaults.

Models support class growth through the wrapper's task-boundary reconstruction.
Direct `network.add_class()` on a built model remains unsupported. Progressive
depth growth uses the existing `add_depths()` API and retains trained layers;
wrappers also preserve optimizer state and existing EMA values. See
[progressive depth API](models/transformer/README.md#progressive-depth-api).

Its existing package-level public exports are lazy and cached. Imports such as
`from diffusion import DiffusionModel, UNet` keep the same API while a plain
`import diffusion` avoids eagerly importing implementation modules. The package
installs lazy registry proxies for its Keras-serializable convolution objects,
so package-only `load_model(...)` resolves canonical classes while registered
submodules still run exactly once through `python -m`.

## Architecture and wrapper roles

The two model directories form one API boundary:

1. `models/transformer/` and `models/convolution/` define raw neural networks.
   They transform noisy images and conditions into predictions, but do not own
   the diffusion process.
2. `models/wrapper/` accepts a raw network and supplies schedule arrays,
   noising, classifier-free label masking, objectives, optimizer steps, EMA
   synchronization, Keras `train_step`/`test_step`, and reverse sampling.

Compile and train the wrapper. Inspect or call its `network` when direct raw
predictions are needed; use `ema_network` for the smoothed copy when EMA is
enabled. The model and wrapper READMEs document their complete input
dictionaries and state.

The raw `DiTEncoderDecoder` and `DiTEncoderDecoderClassifier` remain compatible
with their standard three-input wrapper workflows and use the noisy encoder
image as the decoder input. A four-input call may instead provide a distinct
teacher-forcing image. `DiffusionModel` uses the ordinary three-input wrapper
pipeline; the raw model reuses `x_t` for its decoder, so
training, evaluation, and sampling stay aligned and the target noise is never
exposed to the network.
Encoder and decoder depth are owned separately. Targeted `add_depths` requests
can extend either branch, with both branches validated before the change.
See the transformer README for the construction contracts.

## Basic conditional model

```python
import tensorflow as tf

from diffusion import DiffusionModel, DiffusionTransformer


network = DiffusionTransformer(
    num_classes=10, 
    use_cfg=True, 
    timesteps=1_000, 
    image_size=28, 
    channels=1, 
    patch_size=2, 
    dim=64, 
    depth=4 
)
model = DiffusionModel(
    network, 
    scheduler_name="clipped_cosine", 
    test_steps=50, 
    test_cfg_scale=4.0 
)
model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")

# A dataset element is (images, class_ids): raw [B, 28, 28, 1] in [0,255]
# and integer [B]. The wrapper owns pixel preprocessing, noise, and CFG IDs.
# model.fit(dataset, epochs=...)

images = model.sample(labels=[1, 2, 3], steps=50, scale=4.0)
display_images = model.preprocess(images, "min-max")
```

When classifier-free guidance is active, wrappers reserve condition ID `0` as
the null label and shift real zero-based dataset labels to `1..num_classes`
during training. `sample(labels=...)` and direct raw-network calls consume
those already-shifted embedding IDs, so the example IDs generate real classes
0, 1, and 2. Without CFG, use the ordinary IDs `0..num_classes-1`.

## Convolutional model family

`UNet` follows the same depth-based raw-network contract as
`DiffusionTransformer`. Depth `0` is its projected image plus broadcast
timestep/label condition; every later depth is one tracked `LayerDict` in
`layers_dicts`. The standard hierarchy uses residual encoder stacks,
downsampling, a bottleneck, then upsampling with encoder skips. Its real
`full_return=True` result is
`(noise, condition, features_list, regs_list, z_vals_list)`.

Set a KL bottleneck directly on the model:

```python
import tensorflow as tf

from diffusion import DiffusionModel, UNet


network = UNet(
    image_size=32, 
    channels=3, 
    widths=(32, 64, 96), 
    reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [0.5]}
)
model = DiffusionModel(network, kl_loss_coef=1e-4)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
# model.fit(dataset, epochs=...)
images = model.sample_vae(labels=[1, 2], network_name="ema")
```

KL mode inserts the computed flatten/unflatten depths and disables skips by
default, ensuring the decoder cannot route around the latent. Ordinary U-Net
mode keeps the standard skip hierarchy. Both modes support active-resolution
changes. `add_depths(...)` appends shape-preserving residual stages after build;
the training wrapper initializes new EMA weights and registers optimizer variables.
The ratio list has exactly one entry per contiguous flatten/unflatten pair in
ascending flatten-depth order; if omitted, every pair uses ratio `1.0`.
Convolutional multiscale U-Net places stochastic pairs at successive encoder
scales. A transformer VAE can keep its adjacent pair or pairs together
as a central bridge after real encoder computation and before real
decoder/up-sampling computation.
Its flatten-stage encoder routes run during training but are bypassed by
`sample_vae` when the matching latents are injected.

`UNetClassifier` adds a feature-based convolutional classifier while retaining
the denoising branch. It can be passed unchanged to `DiffusionClassifier` for
joint optimization or to `DiffusionClassifierV2` for separate generator and
classifier optimizers. Use a separate raw network instance for each wrapper.
The [convolution model guide](models/convolution/README.md) documents feature
routing, classifier returns, progressive branch growth, and training calls.

`DiffusionClassifierV2.fit(gen_kwargs, clf_kwargs)` runs the generator and
classifier sequentially and returns a merged metric-history dictionary.
`fit_joint(x=dataset, epochs=...)` computes both objectives per batch and
returns a Keras `History`. Each variable group uses its own optimizer in both
training modes. `DiffusionClassifierV2` requires CFG. Its classifier train/test noising caps
mean clean timestep 0 for `None`, the full horizon for `-1`, or an exclusive
`[0, cap)` draw for a positive cap; they do not inherit a progressive
generator's current lower bound. Call `evaluate_generator`,
`evaluate_discriminator`, `evaluate(test_part=...)`, or
`evaluate(eval_both=True)`; evaluating without a selected phase is rejected,
while `common.trainer.report` selects both. For continual
`clf_distil_scope="replay_only"`, an explicit third replay-provenance tensor is
preserved through raw and mapped V2 discriminator batches so teacher-targeted
losses and their accuracy metric use replay rows only.

## Schedule API

```python
from diffusion import make_schedule


schedule = make_schedule(
    "clipped_cosine", 
    num_steps=1_000, 
    min_sqrt_alpha_bar=0.02, 
    max_sqrt_alpha_bar=0.95 
)
```

`make_schedule` returns six `float64` NumPy arrays of shape `tuple([num_steps])`:
`betas`, `alpha_bar`, `sqrt_alpha_bar`, `sqrt_one_minus_alpha_bar`, `sigmas`,
and normalized `timesteps`. Supported names are `linear`, `scaled_linear`,
`squaredcos_cap_v2`, `clipped_cosine`, `sigmoid`, `quadratic`, `ve`, `karras`,
`sub_vp`, and `logistic`. See `schedulers.py` for every valid keyword and the
difference between native sigma-space and beta-equivalent outputs.
`sigmoid` directly interpolates per-step beta between `beta_start` and
`beta_end`; `logistic` instead shapes decreasing cumulative signal power
`alpha_bar` and converts it to beta. They share `logistic_k` as a steepness
control but are not aliases.

### Schedule comparisons

The figures below compare all supported schedules over 1,000 normalized
timesteps. Each figure uses shared axes across its ten panels. Standalone beta
and SNR use logarithmic y-axes, while native sigma uses a symmetric-log axis so
that both zero and the large VE/Karras ranges remain visible. Click a plot to
open it at full resolution.

<table>
<tr>
<td width="50%" valign="top"><a href="sqrt_alpha_bar_with_sqrt_one_minus_alpha_bar.png"><img src="sqrt_alpha_bar_with_sqrt_one_minus_alpha_bar.png" alt="Signal and noise coefficients across diffusion schedules" width="100%"></a><br><sub>Forward-process coefficients: <code>sqrt_alpha_bar</code> (signal) and <code>sqrt_one_minus_alpha_bar</code> (noise).</sub></td>
<td width="50%" valign="top"><a href="betas_with_one_minus_betas.png"><img src="betas_with_one_minus_betas.png" alt="Beta and one-minus-beta across diffusion schedules" width="100%"></a><br><sub>Per-step noise and retained-signal factors: <code>betas</code> and <code>one_minus_betas</code> (<code>alphas</code>).</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="snr.png"><img src="snr.png" alt="Signal-to-noise ratio across diffusion schedules" width="100%"></a><br><sub>Signal-to-noise ratio derived from <code>alpha_bar</code>.</sub></td>
<td width="50%" valign="top"><a href="betas.png"><img src="betas.png" alt="Per-step beta across diffusion schedules" width="100%"></a><br><sub>Per-step noise variance, <code>betas</code>.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="alpha_bar.png"><img src="alpha_bar.png" alt="Cumulative alpha across diffusion schedules" width="100%"></a><br><sub>Cumulative retained-signal power, <code>alpha_bar</code>.</sub></td>
<td width="50%" valign="top"><a href="native_sigmas.png"><img src="native_sigmas.png" alt="Native sigma across diffusion schedules" width="100%"></a><br><sub>Native noise scale, including VE/Karras magnitudes.</sub></td>
</tr>
</table>

Regenerate this focused set from the repository root with:

```python
from diffusion.schedulers import save_schedule_plots


save_schedule_plots(
    "diffusion", 
    dpi=120, 
    metrics=(
        "sqrt_alpha_bar_with_sqrt_one_minus_alpha_bar", 
        "betas_with_one_minus_betas", 
        "snr", 
        "betas", 
        "alpha_bar", 
        "native_sigmas"
    )
)
```

## Noisy image grids

Each grid follows **one source image** through 100 noise levels, arranged in
10 rows and 10 columns. Read **left to right, then top to bottom**: the top-left
panel is `t=0`, and the bottom-right panel is `t=999`. All panels retain the same
source image and Gaussian noise draw, so changes show the scheduler's effect.

The six grids compare two datasets across three schedulers: `clipped_cosine`,
`linear`, and standard cosine (`squaredcos_cap_v2` in the scheduler API).
For each dataset, all three use the same source image and Gaussian draw.
Every grid uses 1,000 schedule entries, `interval=10`, `col=10`, and seed 42.
The 100 integer timesteps are evenly spaced from 0 to 999 inclusive. Their
gaps are 10 or 11 steps: exactly 10-step gaps cannot include both endpoints
in a 100-panel grid. Each panel is labeled with its actual timestep. The
first panel follows its scheduler at zero; it is not forced to be clean.

The sources are the first class-filtered test image in dataset order for
CIFAR-10 horse (class 7, RGB, 32 by 32 pixels) and MNIST digit 3 (grayscale,
28 by 28 pixels). The loaders supply raw pixels. Each wrapper applies its
`preprocess_type="standardize"` setting before noising; `postprocess` returns
raw pixels, then `preprocess(..., "min-max")` maps them to `[0,1]` for display. These are forward-noised
real dataset images; no trained model is used. The table has one row per
dataset and one column per scheduler. Click any grid for full size.

<table>
<thead>
<tr>
<th width="33%">Clipped cosine<br><code>clipped_cosine</code></th>
<th width="33%">Linear<br><code>linear</code></th>
<th width="33%">Cosine<br><code>squaredcos_cap_v2</code></th>
</tr>
</thead>
<tbody>
<tr>
<td valign="top"><strong>CIFAR-10: horse</strong><br><a href="cifar10_horse_clipped_cosine_noisy.png"><img src="cifar10_horse_clipped_cosine_noisy.png" alt="One CIFAR-10 horse under clipped cosine, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
<td valign="top"><strong>CIFAR-10: horse</strong><br><a href="cifar10_horse_linear_noisy.png"><img src="cifar10_horse_linear_noisy.png" alt="The same CIFAR-10 horse and noise draw under linear, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
<td valign="top"><strong>CIFAR-10: horse</strong><br><a href="cifar10_horse_cosine_noisy.png"><img src="cifar10_horse_cosine_noisy.png" alt="The same CIFAR-10 horse and noise draw under cosine, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
</tr>
<tr>
<td valign="top"><strong>MNIST: digit 3</strong><br><a href="mnist_3_clipped_cosine_noisy.png"><img src="mnist_3_clipped_cosine_noisy.png" alt="One MNIST digit 3 under clipped cosine, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
<td valign="top"><strong>MNIST: digit 3</strong><br><a href="mnist_3_linear_noisy.png"><img src="mnist_3_linear_noisy.png" alt="The same MNIST digit 3 and noise draw under linear, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
<td valign="top"><strong>MNIST: digit 3</strong><br><a href="mnist_3_cosine_noisy.png"><img src="mnist_3_cosine_noisy.png" alt="The same MNIST digit 3 and noise draw under cosine, with 100 panels from t=0 at top left to t=999 at bottom right." width="100%"></a></td>
</tr>
</tbody>
</table>

Regenerate all six grids from the repository root using the existing dataset
loaders and plotting helper:

```python
from common.dataloader import load_cifar10, load_mnist
from common.utils import plot_noisy_images
from diffusion import DiffusionModel, DiffusionTransformer


for name, loader, class_id in (
    ("cifar10_horse", load_cifar10, 7), 
    ("mnist_3", load_mnist, 3)
):
    _, _, _, _, images, _ = loader(
        indices=[class_id], 
        validation_ratio=0.0, 
        preprocess=None, 
        verbose=0
    )
    images = images[:1]
    # The MNIST loader returns grayscale images without a channel axis.
    if images.ndim == 3:
        images = images[..., None]
    for scheduler_name, suffix in (
        ("clipped_cosine", "_clipped_cosine"), 
        ("linear", "_linear"), 
        ("squaredcos_cap_v2", "_cosine")
    ):
        network = DiffusionTransformer(
            image_size=images.shape[1], channels=images.shape[-1], 
            timesteps=1000, patch_size=2, dim=4, depth=1, 
            mha_num_heads=1, vit_block_mlp_ratio=1.
        )
        model = DiffusionModel(
            network, scheduler_name=scheduler_name, use_ema=False, 
            preprocess_type="standardize", modify_first_t=False, seed=42
        )
        plot_noisy_images(
            model=model, 
            interval=10, 
            imgs=images, 
            show_images=False, 
            save_path=f"diffusion/{name}{suffix}_noisy.png", 
            col=10, 
            seed=42
        )
```

## Ensemble classifier accuracy

`EnsembleAccuracy` averages unconditional classifier predictions across
timesteps in either bounded-memory `"chunked"` or single-call `"batched"` mode.
Use `network_name="raw"|"ema"`; omitting it defaults to `"ema"`, which the
wrapper resolves to raw when EMA is disabled. Optional `t_range_drop_rate`
removes a fraction of timestep IDs without replacement, favoring noisier,
lower-SNR timesteps through reciprocal normalized SNR sampling weights. For
example, `max_t=128, t_range_drop_rate=0.25` evaluates 96 timesteps. The default
`0` evaluates the full horizon; at least one timestep is always retained, and
both uniform and SNR-weighted means normalize over the retained IDs. This
reduces classifier work; preserving accuracy requires measurement.

An explicit seed, or the wrapper's seed when omitted, fixes both the subset
and stateless noise derived per original timestep ID, making batched and
chunked results invariant to chunk size and prior RNG use. With neither seed
set, each prediction uses advancing TensorFlow randomness to select its
subset and noise. See the [metric guide](metrics/README.md) for selection
semantics, model requirements, and memory bounds.

## Package map

- `layers/`: patch/condition embeddings, DiT blocks, adaptive normalization,
  feature routing, stochastic depth, and reusable convolutional stages.
- `models/`: raw architectures and training/sampling wrappers.
- `callbacks/`: image generation, validation, and batch-loss control hooks.
- `metrics/`: ensemble classification accuracy.
- `schedulers.py`: NumPy schedule generation and conversion.

The package root re-exports the supported high-level convolution API:

```python
from diffusion import (
    DiffusionClassifier, 
    DiffusionClassifierV2, 
    DiffusionModel, 
    ImageDownsample, 
    ImageUpsample, 
    LayerDict, 
    ResidualConvBlock, 
    ResidualConvStack, 
    UNet, 
    UNetClassifier, 
    VariationalReshaper 
)
```

The same layers are available from `diffusion.layers.convolution`; the raw
models are also available from `diffusion.models.convolution`.
