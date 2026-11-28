"""Check TMCL record serialization, frozen-state identity and public exports."""

import json
import unittest

import numpy as np
import tensorflow as tf

import semantic_consolidation
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_state import json_value, weight_digest


class TMCLStateTests(unittest.TestCase):
    """Keep serializable session records and ordered state fingerprints exact."""

    def test_strict_records_preserve_numpy_values_and_null_nonfinite_statistics(self) -> None:
        """JSON serialization handles nested arrays, scalars and unavailable values."""

        value = {1: np.asarray([2., np.nan, np.inf]), "nested": (np.int32(3), np.float32(0.5))}
        actual = json_value(value)
        self.assertEqual(actual, {"1": [2., None, None], "nested": [3, 0.5]})
        self.assertEqual(json.loads(json.dumps(actual, allow_nan=False)), actual)

    def test_digest_binds_values_order_shape_and_dtype(self) -> None:
        """Equal bytes alone cannot equate different tensor structures or orders."""

        first = tf.constant([1., 2.])
        second = tf.constant([3., 4.])
        expected = weight_digest([first, second])
        self.assertEqual(expected, weight_digest([tf.identity(first), tf.identity(second)]))
        self.assertNotEqual(expected, weight_digest([second, first]))
        self.assertNotEqual(expected, weight_digest([tf.reshape(first, [2, 1]), second]))
        self.assertNotEqual(expected, weight_digest([tf.cast(first, tf.float64), second]))

    def test_public_api_exposes_settings_and_trainer(self) -> None:
        """The package exports the same trainer class used by session integration tests."""

        self.assertEqual(set(semantic_consolidation.__all__), {"TMCLTrainer", "TMCLSettings"})
        self.assertIs(semantic_consolidation.TMCLTrainer, TMCLTrainer)
