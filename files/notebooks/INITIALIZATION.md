# Shared notebook initialization

[`setup_cell.py`](setup_cell.py) is the canonical first-cell source copied into
maintained notebooks and generated HPO notebooks. [`init.py`](init.py) handles
checkout discovery, download and import paths, then calls
[`bootstrap.py`](bootstrap.py) to verify or prepare runtime dependencies before
scientific imports. The standalone loader loads the local initializer or
downloads that file first when the checkout is absent.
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
selected loader against `setup_cell.py`; a copied notebook can still be run
independently because the loader is embedded in its first cell and resolves the
shared initializer before preparing the runtime.

Run `python -m unittest discover -s files/notebooks/tests` in a separate prepared
interpreter for checkout/path setup, runtime detection, dependency preparation
and shared notebook-loader checks. Full multi-seed research runs are a separate
experiment, and passing software tests does not establish their outcomes.
