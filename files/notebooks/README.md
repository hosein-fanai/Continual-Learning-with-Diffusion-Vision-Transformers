# Notebook examples

Codex joint-classifier experiment notebooks, completed downloads, results and
conclusions are collected in [DiT HPO Codex](<DiT HPO Codex/README.md>).

The root-level DiT, U-DiT, classifier, and variational examples explore the
project's existing model APIs. Their saved code and outputs may describe
different experiments. Select a TensorFlow 2.20 kernel and use a fresh process
when checking reproducibility; historical outputs are not new validation results.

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
checks both phases. Supported depth curricula use the existing `fit_progressively`
API; see the [growth contract](../../diffusion/README.md).

## Shared notebook initialization

[`init.py`](init.py) provides the canonical first-cell text through
`notebook_setup_source()`. Notebook generators copy this returned string into
maintained notebooks and generated HPO notebooks. Importing the qualified module
`files.notebooks.init` and reading that source does not prepare a runtime or
import scientific packages.

The first-cell loader loads the local initializer or downloads that single file
when the checkout is absent. `prepare_notebook()` handles checkout discovery,
download and import paths, then calls `prepare_runtime()` in the same module to
verify or prepare dependencies before scientific imports. Existing notebook
first cells continue to load `init.py` and call `prepare_notebook()`; their
runtime and CUDA selections retain the same meaning.
The experiment's own code then runs with its original settings and outputs.

GitHub reports the canonical repository as
[`hosein-fanai/Continual-Learning-with-Diffusion-Vision-Transformers`](https://github.com/hosein-fanai/Continual-Learning-with-Diffusion-Vision-Transformers).
`CHECKOUT_NAME` uses that exact spelling and `REPOSITORY` is an f-string built
from it. The old underscore URL redirects to this repository.

Their first code cell exposes `REVISION`, `RUNTIME` and `CUDA`.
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

Tracked notebooks begin with three Markdown launch buttons for Colab,
Kaggle and Binder, plus a Studio Lab text link for existing accounts. Each link
targets that notebook's own path on GitHub
`main`, including URL-encoded spaces. Publish the notebook, shared setup files
and `.binder` configuration together before using the remote launch links.
Unpublished notebooks can instead be uploaded to Colab or Kaggle; their setup
still requires the shared initializer to be available locally or on GitHub.
Binder is for small CPU checks, and Studio Lab requires an existing account.

For an existing checkout with dependencies prepared, use
[`common.utils.init()`](../../common/README.md#local-initialization).
It sets the working directory to the checkout root,
adds the root and `files/notebooks` to `sys.path` without duplicates, then
imports TensorFlow.

When starting in `files/notebooks`, local `import init` provides the same
path-only setup without importing TensorFlow.
Explicit `prepare_notebook()` owns checkout discovery and runtime preparation
before the notebook's scientific imports.

Older notebooks retain their original scientific code and optional dependencies,
including Hyperas or Avalanche where used. Shared startup does not establish
that those historical experiments fully run with TensorFlow 2.20.

The startup regression inventory follows Git's tracked and nonignored notebooks.
Ignored run copies, checkpoint notebooks and scratch artifacts are historical
execution evidence and are not rewritten by maintenance. The test checks every
selected loader against `notebook_setup_source()`; a copied notebook can still be run
independently because the loader is embedded in its first cell and resolves the
shared initializer before preparing the runtime.

Run `python -m unittest discover -s files/notebooks/tests` in a separate prepared
interpreter for checkout/path setup, runtime detection, dependency preparation
and shared notebook-loader checks. Full multi-seed research runs are a separate
experiment, and passing software tests does not establish their outcomes.

## Data and interpretation

The included MNIST and CIFAR diffusion image examples use local batching helpers
that preserve raw `[0,255]` pixels. Their wrappers apply the saved
`preprocess_type="standardize"` setting, and plotted samples use
`model.preprocess(samples, "min-max")` to display raw generated pixels in `[0,1]`.
The examples use the official test arrays as validation. That workflow is exploratory: displayed
validation results must not be presented as an untouched final test evaluation.
For controlled studies, choose an explicit split and experiment phase through
the [common data pipeline](../../common/README.md). The
[single-YAML guide](../configs/EXPERIMENTS.md) provides generation, continual
learning and hybrid/standalone TMCL recipes; the
[TMCL guide](../../semantic_consolidation/TMCL.md) defines its representation
training, labelled subset and frozen-readout protocol.
The root image-example helper functions and V2 calls have targeted synthetic
checks; their hundreds of training epochs are not run by the software suite.
`legacy/` retains earlier experiment APIs and optional Hyperas dependencies.
Its shared startup and cell syntax are checked, but historical training cells
are archival and are not supported TensorFlow 2.20 entry points.

The root `test.ipynb` is a historical Avalanche/PyTorch and legacy API scratchpad;
it is not a TensorFlow 2.20 entry point. Use the
[TMCL API guide](../../semantic_consolidation/README.md) for supported semantic
experiments. Notebook schema and syntax checks do not make those historical cells,
kernel metadata, or links current.
