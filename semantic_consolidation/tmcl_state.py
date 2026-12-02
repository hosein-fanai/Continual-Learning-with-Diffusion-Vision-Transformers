"""Strict record serialization and frozen-state identity for TMCL sessions."""

from __future__ import annotations

import hashlib

import numpy as np
import tensorflow as tf


def weight_digest(variables: list[tf.Variable]) -> str:
    """Hash ordered tensor shapes, dtypes and values without depending on names.

    The order of variables defines the digest. The result is a hexadecimal SHA-256 string.
    """

    digest = hashlib.sha256()
    for variable in variables:
        values = np.asarray(variable.numpy())
        digest.update(str(values.shape).encode())
        digest.update(values.dtype.str.encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def json_value(value: object) -> object:
    """Convert a numeric record value to objects accepted by strict JSON encoding.

    Recursively convert NumPy scalars to Python scalars, arrays and tuples to lists,
    and mapping keys in dictionaries to strings. Nonfinite Python or NumPy real
    floats map to None. Other object types pass through to the caller's encoder.
    """

    # Preserve mapping fields while recursively converting their values.
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    # Preserve ordered sequence contents using JSON-compatible lists.
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    # Arrays can contain scalars requiring another conversion pass.
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    # Convert NumPy scalars before checking native float finiteness.
    if isinstance(value, np.generic):
        return json_value(value.item())
    # Strict JSON represents unavailable numerical values as null.
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
