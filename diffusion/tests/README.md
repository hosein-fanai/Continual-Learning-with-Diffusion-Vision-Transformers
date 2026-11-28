# Diffusion regression tests

These files contain the model, layer, callback, metric and scheduler regression
suites. Each file exposes both `run_self_tests()` and a standard unittest case,
preserving the exact production-class result mappings.

Run from the project root in the configured TensorFlow environment:

```bash
python -m unittest discover -s diffusion/tests -t .
python -m unittest diffusion.tests.test_layers_drop_path
```

Test filenames mirror the production module path with underscores, such as
`diffusion.layers.convolution.downsample` and
`diffusion.tests.test_layers_convolution_downsample`.

The shared unittest base resets Keras state and random seeds before each suite
and releases models afterward. The full project entry point, `python common/test.py`,
discovers these suites once in their own process while continuing to verify exact
class coverage against the production modules in the registry phase. Run tests in a separate process from notebook
kernels, with Python assertions enabled.

Production module entry points contain default-settings demonstrations. They
use synthetic inputs or minimal callback setup, and print shapes or results.
They do not invoke regression suites or start full training campaigns.
