# Notebook examples

Choose an example by the training API you want to exercise. These notebooks
can download datasets, fit models and produce checkpoints or plots. For a
software check, use the commands under [Verification](#verification).

| What you want to run | Starting point |
| --- | --- |
| Train and sample a diffusion model | [MNIST DiT](MNIST%20DiT.ipynb) or [CIFAR-10 U-Net](CIFAR10%20UNet%20Diffusion.ipynb) |
| Train a diffusion classifier | [MNIST DiT CLF](MNIST%20DiT%20CLF.ipynb) and [the V2 example](MNIST%20DiT%20CLFV2.ipynb) show the two wrapper APIs. |
| Train a classifier over a sequence of tasks | [MNIST simple Continual DiT CLF](MNIST%20simple%20Continual%20DiT%20CLF.ipynb) calls `continually_learn`. |
| Train TMCL representations and evaluate their readout | [CIFAR-10 Semantic Consolidation](CIFAR10%20Semantic%20Consolidation%20Continual%20DiT%20CLF.ipynb) calls `TMCLTrainer` directly. For hybrid training through `continually_learn`, see [Continual DiT CLF schedules](../../semantic_consolidation/README.md#continual-dit-clf-schedules). |

Use a fresh TensorFlow 2.20.0 / Keras 3.11.2 kernel when reproducing a run.
Saved output belongs to the run that produced it. The `legacy/` examples
retain earlier APIs and optional dependencies.

## Execution

When starting from this directory, `import init` resolves the repository root,
changes the working directory, and adds the root and `files/notebooks` to
`sys.path`. This path-only setup uses the standard library and does not import
TensorFlow. The shared first cell calls `prepare_notebook()` in
[`init.py`](init.py), which performs checkout setup and calls its own
`prepare_runtime()` for dependency verification/preparation.
See the [initialization section](#shared-notebook-initialization)
for provider controls. Device settings belong to the runtime setup described in the
[development-container guide](../../.devcontainer/README.md).

`DiffusionModel` and `DiffusionClassifier` use ordinary `fit` keyword arguments.
`DiffusionClassifierV2.fit` takes separate `gen_kwargs` and `clf_kwargs` mappings
and returns a merged history dictionary. Its `evaluate(eval_both=True, x=...)`
checks both phases. For a single fit that updates both groups on each batch,
use `fit_joint(x=..., epochs=...)`, which returns a Keras `History`.
Supported depth curricula use the existing `fit_progressively`
API. See the [progressive depth contract](../../diffusion/models/transformer/README.md#progressive-depth-api).

## Shared notebook initialization

[`init.py`](init.py) provides the canonical first-cell text through
`notebook_setup_source()`. Notebook generators copy this returned string into
the first code cell. Importing the qualified module
`files.notebooks.init` and reading that source does not prepare a runtime or
import scientific packages.

The first-cell loader reads the local initializer or downloads that single file
when the checkout is absent. `prepare_notebook()` handles checkout discovery,
download and import paths, then calls `prepare_runtime()` in the same module to
verify or prepare dependencies before scientific imports. Datasets and model
training belong to later cells.

GitHub reports the canonical repository as
[`hosein-fanai/Continual-Learning-with-Diffusion-Vision-Transformers`](https://github.com/hosein-fanai/Continual-Learning-with-Diffusion-Vision-Transformers).
`CHECKOUT_NAME` uses that exact spelling and `REPOSITORY` is an f-string built
from it. The old underscore URL redirects to this repository.

The shared first code cell exposes `REVISION`, `RUNTIME` and `CUDA`.
`RUNTIME="auto"` detects Colab, Kaggle or Binder and otherwise verifies the
local environment. Explicit `hosted` or `studiolab` selects preparation for
another compatible hosted interpreter. Hosted preparation can install missing
requirements; local preparation only verifies them unless installation is
explicitly enabled. With `CUDA=None`, Colab/Kaggle use their managed CUDA
libraries, Binder omits CUDA dependencies, and other runtimes retain the
manifest's platform-dependent CUDA extra. Select the provider's GPU runtime
before running a GPU experiment.
An existing checkout is reused without pulling updates or changing its revision.
The loader needs Internet access only if its local initializer is absent;
dependency installation and missing dataset downloads may also need Internet.

Notebook launch buttons, where present, select a provider and a published
notebook path. The current checkout also includes examples with local-only
setup, a later setup cell, or no shared loader. When using one of these from an
existing checkout, start a kernel at the repository root and run this before
the scientific imports to prepare the local paths and verify the dependencies.

```python
from files.notebooks.init import prepare_notebook


root, versions = prepare_notebook(runtime="local", install=False)
```

For hosted launch links, publish the notebook, shared setup files and
`.binder` configuration together. An uploaded notebook that uses the shared
loader needs the initializer to be available locally or on GitHub.
Binder is for small CPU checks, and Studio Lab requires an existing account.

For an existing checkout with dependencies prepared, use
[`common.utils.init()`](../../common/README.md#local-initialization).
It sets the working directory to the checkout root,
adds the root and `files/notebooks` to `sys.path` without duplicates, then
imports TensorFlow.

## Verification

Run these commands from the checkout root in a separate interpreter. Each
answers a different question about a checkout.

| Question | Command and coverage |
| --- | --- |
| Which test directories will run? | `python common/test.py --list` lists directory names and module counts without importing TensorFlow. |
| Will the notebook start with the expected loader? | `python common/test.py --tests-only --directory files/notebooks/tests` compares the first code cell in each tracked or nonignored notebook to the shared source. It exercises checkout, runtime detection and dependency handling with local fixtures and mocks. |
| Does a diffusion component behave as expected? | `python -m unittest diffusion.tests.test_layers_drop_path` runs one component suite in a fresh interpreter. The [diffusion tests guide](../../diffusion/tests/README.md) covers the other components. |
| Does the full regression suite pass? | `python common/test.py` runs source checks, class coverage and maintained test directories. Some tests train small synthetic models or execute selected notebook helpers. |

To measure accuracy, forgetting or sample quality, run the experiment cells
on the intended data split and record the per-task metrics or samples. The test
commands above exercise software behavior and do not run the notebooks end to end.

## Data and interpretation

Many MNIST and CIFAR diffusion image examples use local batching helpers
that preserve raw `[0,255]` pixels. Their wrappers apply the saved
`preprocess_type="standardize"` setting, and plotted samples use
`model.preprocess(samples, "min-max")` to display raw generated pixels in `[0,1]`.
Check the source of `validation_data` in the example you run.
[MNIST DiT](MNIST%20DiT.ipynb) and [CIFAR-10 distilled DiT CLF](CIFAR10%20distilled%20DiT%20CLF.ipynb)
use the official test arrays for validation, so those validation scores are
exploratory. The [CIFAR-10 U-Net example](CIFAR10%20UNet%20Diffusion.ipynb)
holds out 20% of the training data and passes that split to `fit`.
For controlled studies, choose an explicit split and experiment phase through
the [common data pipeline](../../common/README.md). The
[configuration guide](../configs/README.md) describes the YAML settings. The
[TMCL guide](../../semantic_consolidation/README.md#entry-point-and-inputs) defines its representation
training, labelled subset and frozen-readout protocol.
