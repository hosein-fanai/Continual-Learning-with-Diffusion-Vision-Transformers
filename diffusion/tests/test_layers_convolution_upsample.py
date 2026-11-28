"""Focused regression checks for ImageUpsample."""

import unittest
import tensorflow as tf
from diffusion.layers.convolution.upsample import ImageUpsample
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Exercise every scaling method, projection, condition, and config path.

    Args:
        None.

    Returns:
        dict[str, str]: One success entry after all checks pass.
    """

    x = tf.random.normal((2, 4, 5, 3))
    condition = tf.random.normal((2, 4))
    methods = ("interpolate", "cnn_interpolate", "cnn_transpose")
    for method in methods:
        layer = ImageUpsample(
            filters=5, 
            scaling_method=method, 
            name=f"up_{method}"
        )
        output = layer((x, condition))
        assert output.shape == (2, 8, 10, 5)
        assert layer.output_dim == 5
        clone = ImageUpsample.from_config(layer.get_config())
        assert clone(x).shape == output.shape

    inferred = ImageUpsample(filters=None)
    assert inferred(x).shape == (2, 8, 10, 3)
    assert inferred.output_dim == 3

    try:
        ImageUpsample(scaling_method="unknown")
    except ValueError:
        pass
    # This invalid case should already have raised: Unknown upsampling methods must fail.
    else:
        raise AssertionError("Unknown upsampling methods must fail.")

    return {"ImageUpsample": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"ImageUpsample": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
