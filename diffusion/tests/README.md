# Diffusion regression tests

These suites exercise diffusion models, layers, callbacks, metrics and schedules.
For example, the V2 wrapper suite fits a small model on synthetic images and
checks optimizer separation and fit/evaluate dispatch. A pass establishes those
behaviors on the fixtures. Accuracy on MNIST or CIFAR requires training and
evaluating on the chosen dataset.

From the project root in the configured TensorFlow environment, choose the
command that matches the change.

```bash
# One layer
python -m unittest diffusion.tests.test_layers_drop_path

# All diffusion regressions
python common/test.py --tests-only --directory diffusion/tests
```

Test filenames mirror the production module path with underscores, such as
`diffusion.layers.convolution.downsample` and
`diffusion.tests.test_layers_convolution_downsample`.

Each test module exposes `run_self_tests()` and a unittest case that checks its
class-result mapping. The shared unittest base resets Keras and seeds Python,
NumPy and TensorFlow before each case. Run tests in a separate process from
notebook kernels with Python assertions enabled. The full repository command
`python common/test.py` also verifies registered class coverage, then runs this
directory once in its own process.

To see a production example, `python -m diffusion.models.wrapper.diffusion_model`
compiles the default wrapper, runs a forward pass on a synthetic batch and
prints the output shapes. For dataset training examples, see the
[notebook guide](../../files/notebooks/README.md).
