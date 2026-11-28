"""Isolate Keras state and random streams between discovered diffusion suites."""

import gc
import random
import unittest


class DiffusionSelfTestCase(unittest.TestCase):
    """Apply the project registry's runtime isolation to unittest discovery."""

    def setUp(self) -> None:
        """Start each suite with a fresh Keras session and deterministic seeds."""

        import numpy as np
        import tensorflow as tf


        tf.keras.backend.clear_session()
        random.seed(1729)
        np.random.seed(1729)
        tf.random.set_seed(1729)

    def tearDown(self) -> None:
        """Release models and graphs before the next suite is constructed."""

        import tensorflow as tf


        tf.keras.backend.clear_session()
        gc.collect()
