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
[`init.py`](init.py), which delegates runtime verification/preparation to
[`bootstrap.py`](bootstrap.py). See the [initializer guide](INITIALIZATION.md)
for provider controls. Device settings belong to the runtime setup described in the
[development-container guide](../../.devcontainer/README.md).

`DiffusionModel` and `DiffusionClassifier` use ordinary `fit` keyword arguments.
`DiffusionClassifierV2.fit` takes separate `gen_kwargs` and `clf_kwargs` mappings
and returns a merged history dictionary. Its `evaluate(eval_both=True, x=...)`
checks both phases. Supported depth curricula use the existing `fit_progressively`
API; see the [growth contract](../../diffusion/README.md).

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
