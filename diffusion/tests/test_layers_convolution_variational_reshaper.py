"""Focused regression checks for VariationalReshaper."""

import unittest
import tensorflow as tf
from diffusion.layers.convolution.variational_reshaper import VariationalReshaper
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test deterministic, KL, projected-latent, and unflatten branches.

    Args:
        None.

    Returns:
        dict[str, str]: One success entry after all checks pass.
    """

    tf.random.set_seed(103)
    x = tf.random.normal((2, 4, 4, 3))

    plain = VariationalReshaper(
        "flatten", 
        (4, 4, 3), 
        name="depth_1_reshaper"
    )
    flat, mean, log_var = plain(x)
    assert flat.shape == (2, 48)
    assert mean.shape == log_var.shape == tf.TensorShape([])

    variational = VariationalReshaper(
        "flatten", 
        (4, 4, 3), 
        add_kl=True, 
        latent_dim_ratio=0.5, 
        seed=37, 
        name="depth_2_reshaper"
    )
    z, mean, log_var = variational(x)
    assert z.shape == (2, 48)
    assert mean.shape == log_var.shape == (2, 24)
    assert variational.output_shape[1][-1] == 24
    assert variational.get_layer("depth_2_reshaper__z") is not None
    assert variational.get_config()["seed"] == 37

    unflatten = VariationalReshaper(
        "unflatten", 
        (4, 4, 3), 
        add_kl=True, 
        name="depth_3_reshaper"
    )
    restored, _, _ = unflatten(flat)
    assert restored.shape == x.shape

    clone = VariationalReshaper.from_config(variational.get_config())
    assert clone(x)[0].shape == z.shape
    assert clone.output_shape[1][-1] == 24
    assert clone.seed == 37

    try:
        VariationalReshaper("flatten", tuple([1]), add_kl=True, latent_dim_ratio=0.1)
    except ValueError:
        pass
    # This invalid case should already have raised: An empty latent width must fail.
    else:
        raise AssertionError("An empty latent width must fail.")

    return {"VariationalReshaper": "passed"}


class LayerSelfTests(DiffusionSelfTestCase):
    """Run the preserved layer checks through unittest discovery."""

    def test_run_self_tests(self) -> None:
        """Require every original check to return its complete success mapping."""

        self.assertEqual(run_self_tests(), {"VariationalReshaper": "passed"})


# Run this test module directly when invoked as a script.
if __name__ == "__main__":
    unittest.main()
