"""Independent exact-byte recovery oracles from the H100 audit."""

import hashlib
import unittest

import ml_dtypes
import numpy as np

from common.recovery import _array_recovery_descriptor


class AuditConfigRecoveryRepairTests(unittest.TestCase):
    """Check checkpoint array fingerprints without loading datasets or training models."""

    def _assert_descriptor(self, array: np.ndarray) -> None:
        """Assemble the documented hash independently from exact C-order bytes."""

        before = array.tobytes(order="C")
        payload = array.dtype.str.encode("ascii") + str(tuple(array.shape)).encode("ascii") + before
        self.assertEqual(_array_recovery_descriptor(array), {
            "shape": list(array.shape), 
            "dtype": array.dtype.str, 
            "sha256": hashlib.sha256(payload).hexdigest()
        })
        self.assertEqual(array.tobytes(order="C"), before)

    def test_bfloat16_hashes_preserve_scalar_strided_and_raw_bit_patterns(self) -> None:
        """Hash bfloat16 without conversion, including signed zero and NaN payloads."""

        bits = np.asarray([0, 32768, 16256, 49024, 32641, 32642], dtype=np.uint16)
        values = bits.view(ml_dtypes.bfloat16)
        for array in (
            values, values[2].reshape(()), values.reshape(2, 3).T, 
            values[::-2], np.empty((0, 2), dtype=ml_dtypes.bfloat16)
        ):
            with self.subTest(shape=array.shape, strides=array.strides):
                self._assert_descriptor(array)
        self.assertNotEqual(
            _array_recovery_descriptor(values[0])["sha256"], 
            _array_recovery_descriptor(values[1])["sha256"]
        )
        self.assertNotEqual(
            _array_recovery_descriptor(values[4])["sha256"], 
            _array_recovery_descriptor(values[5])["sha256"]
        )

    def test_existing_numeric_hashes_and_object_rejection_are_unchanged(self) -> None:
        """Retain dtype, byte order, shape, empty and pointer-array identity contracts."""

        for dtype in ("float16", "float32", "float64", "int8", "int32", "uint64", 
                      ">f4", ">i8", "complex64", "bool"):
            for array in (
                np.asarray(1, dtype=dtype), np.asarray([1, 0], dtype=dtype), 
                np.asarray([[1, 0], [0, 1]], dtype=dtype).T, 
                np.empty((0, 2), dtype=dtype)
            ):
                with self.subTest(shape=array.shape, dtype=dtype):
                    self._assert_descriptor(array)
        self.assertIsNone(_array_recovery_descriptor(None))
        for array in (np.asarray([object()], dtype=object), 
                      np.empty(0, dtype=object), np.empty(1, dtype=[("value", object)])):
            with self.assertRaisesRegex(TypeError, "Object-dtype"):
                _array_recovery_descriptor(array)


# Direct execution runs these focused regression cases.
if __name__ == "__main__":
    unittest.main()
