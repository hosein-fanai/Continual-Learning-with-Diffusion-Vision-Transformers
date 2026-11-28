"""Retain float64 attention-scale precision with native Keras attention."""

from __future__ import annotations

from tensorflow.keras import layers

import numpy as np

from common.keras_registry import register_canonical_keras_serializable


@register_canonical_keras_serializable(package="continual_learning")
class PolicyMultiHeadAttention(layers.MultiHeadAttention):
    """Correct float64 scaling while inheriting native Keras attention behavior.

    Keras 3 propagates dtype policies and manages seeded dropout itself. Only
    the attention scaling constant needs a float64 correction. The registered
    class name is retained for loading existing serialized configurations.
    """

    def _build_attention(self, rank: int) -> None:
        """Build native attention and preserve its float64 scaling constant.

        Args:
            rank (int): Rank of the projected query/key/value tensors, including
                batch, attention, head, and feature axes, supplied by Keras build.

        Returns:
            result (None): Creates native attention equations/normalization and
                stores a NumPy float64 scale when the variable dtype is float64.

        Raises:
            None: This override adds no validation to the inherited attention-build
                routine; the optional float64 cast only changes its stored scalar.
        """

        super()._build_attention(rank)
        # Keras 3 casts a Python float through float32 before float64. Keep the
        # cached scale typed so the existing double-precision equation is exact.
        if self.variable_dtype == "float64":
            self._inverse_sqrt_key_dim = np.float64(self._inverse_sqrt_key_dim)


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    import tensorflow as tf


    layer = PolicyMultiHeadAttention(num_heads=1, key_dim=4)
    tokens = tf.ones((1, 2, 4))
    output = layer(tokens, tokens)
    print(output.shape)
