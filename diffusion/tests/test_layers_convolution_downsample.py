"""Focused regression checks for ImageDownsample."""

import unittest
import tensorflow as tf
from diffusion.layers.convolution.downsample import ImageDownsample
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Exercise every scaling method, projection, condition, and config path.

    Args:
        None.

    Returns:
        dict[str, str]: One success entry after all checks pass.
    """

    x = tf.random.normal((2, 9, 7, 3))
    condition = tf.random.normal((2, 4))
    methods = ("avg_pooling", "max_pooling", "cnn_stride")
    for method in methods:
        layer = ImageDownsample(
            filters=5, 
            scaling_method=method, 
            name=f"down_{method}" 
        )
        output = layer((x, condition))
        assert output.shape == (2, 5, 4, 5)
        assert layer.output_dim == 5
        clone = ImageDownsample.from_config(layer.get_config())
        assert clone(x).shape == output.shape

    inferred = ImageDownsample(filters=None)
    assert inferred(x).shape == (2, 5, 4, 3)
    assert inferred.output_dim == 3

    try:
        ImageDownsample(scaling_method="unknown")
    except ValueError:
        pass
    # This invalid case should already have raised: Unknown downsampling methods must fail.
    else:
        raise AssertionError("Unknown downsampling methods must fail.")

    return {"ImageDownsample": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"ImageDownsample": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
