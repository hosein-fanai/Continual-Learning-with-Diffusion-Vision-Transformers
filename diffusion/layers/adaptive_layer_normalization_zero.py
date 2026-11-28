"""Conditioned, zero-initialized adaptive layer-normalization primitives.

AdaLNZero combines non-affine layer normalization with condition-derived shifts,
scales, and optional residual gates. Its final conditioning projection starts at
zero; plain-normalization mode omits adaptation and supplies an identity gate.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from typing import Any

from common.argument_saver import ArgumentSaverLayer


class AdaLNZero(ArgumentSaverLayer):
    """Normalize token features and modulate them from a condition vector.

    The layer performs non-affine layer normalization on ``x`` and predicts a
    per-example shift, scale, and optionally residual gate from ``cond``.  The
    final conditioning projection is initialized to zero, so a newly created
    adaptive layer initially returns ordinary normalized features and a zero
    gate.  Transformer blocks use that gate to introduce their residual branch
    gradually during training.

    Args:
        dim (int | None): Size of the last axis of ``x`` and of the shift/scale vectors.
            It may be ``None`` only when ``no_adaptation=True``.
        gate_dim (int | None): Number of gate channels. ``None`` uses ``dim``. It may differ
            from ``dim`` when the gated branch projects to another width.
            Defaults to ``None``.
        mlp_ratio (float | None): If provided, insert a dense hidden layer of width
            ``int(dim * mlp_ratio)`` before the zero-initialized projection.
            ``None`` applies only a Swish activation before that projection.
            Defaults to ``None``.
        return_gate (bool): Whether :meth:`call` returns ``(features, gate)`` instead
            of only the modulated features.
            Defaults to ``True``.
        no_adaptation (bool): If true, omit the conditioning MLP, ignore ``cond``, and
            return plain normalized features. The accompanying gate, when
            requested, is the scalar ``1.0`` rather than a learned tensor.
            Defaults to ``False``.
        epsilon (float): Small positive float added to the normalization variance.
            Defaults to ``1e-06``.
        **kwargs (Any): Standard ``tf.keras.layers.Layer`` options, including
            ``name``, ``dtype``, and ``trainable``.

    Inputs:
        A pair ``(x, cond)``. ``x`` is normally a floating tensor shaped
        ``[batch, tokens, dim]``. ``cond`` is a floating tensor shaped
        ``[batch, condition_dim]``; it is unused when ``no_adaptation=True``.

    Outputs:
        A floating tensor shaped like ``x``. If ``return_gate=True``, the
        output is ``(features, gate)`` where an adaptive gate has shape
        ``[batch, 1, gate_dim]`` and is intended to broadcast over tokens.

    Attributes:
        norm (tf.keras.layers.LayerNormalization): Non-affine normalizer using the layer
            policy.
        mlp (tf.keras.Sequential | None): Condition-to-shift/scale/gate projection, absent
            in plain mode.
        gate_dim (int | None): Resolved residual-gate width; unused when adaptation is
            disabled.
    """

    def __init__(
        self, 
        dim: int | None, 
        gate_dim: int | None = None, 
        mlp_ratio: float | None = None, 
        return_gate: bool = True, 
        no_adaptation: bool = False, 
        epsilon: float = 1e-6, 
        **kwargs: Any
    ) -> None:
        """Initialize the normalization and optional conditioning network.

        Args:
            dim (int | None): Feature width normalized and modulated by the
                layer, or ``None`` for inferred-width plain normalization.
            gate_dim (int | None): Optional residual-gate width; ``None`` uses
                ``dim``.
                Defaults to ``None``.
            mlp_ratio (float | None): Conditioning-MLP hidden-width ratio. Defaults to ``None``, using Swish
                and the final zero-initialized projection without a hidden Dense layer.
            return_gate (bool): Whether :meth:`call` returns a residual gate.
                Defaults to ``True``.
            no_adaptation (bool): Whether to omit condition-driven modulation.
                Defaults to ``False``.
            epsilon (float): Positive variance stabilizer for normalization.
                Defaults to ``1e-06``.
            **kwargs (Any): Standard Keras layer options.

        Returns:
            None: No value is returned.

        Raises:
            TypeError: If adaptive mode receives dim=None and cannot size its projection.
            ValueError: If Keras rejects feature widths or normalization settings.
        """

        super().__init__(**kwargs)
        self._save_init_args(locals())

        self.gate_dim = self.gate_dim if self.gate_dim is not None else self.dim

        self.norm = layers.LayerNormalization(
            center=False, 
            scale=False, 
            epsilon=self.epsilon, 
            dtype=self.dtype_policy, 
            name="layer_norm"
        )

        # Plain normalization infers its width from the input and has no MLP.
        if self.no_adaptation:
            self.mlp_output_dim = None
            self.mlp = None
        # Adaptive normalization constructs the condition-to-modulation network.
        else:
            self.mlp_output_dim = self.dim * 2 + (
                self.gate_dim if self.return_gate else 0
            )
            # Use activation-only conditioning when no hidden-width ratio is set.
            if self.mlp_ratio is None:
                mlp_first_layer = layers.Activation(
                    "swish", 
                    dtype=self.dtype_policy, 
                    name=f"{self.name}__mlp__first_layer"
                )
            # Otherwise add the configured hidden conditioning projection.
            else:
                mlp_first_layer = layers.Dense(
                    int(self.dim * self.mlp_ratio), 
                    activation="swish", 
                    # kernel_initializer="zeros", 
                    dtype=self.dtype_policy, 
                    name=f"{self.name}__mlp__first_layer"
                )
            self.mlp = models.Sequential([
                mlp_first_layer, 
                layers.Dense(
                    self.mlp_output_dim, 
                    kernel_initializer="zeros", 
                    dtype=self.dtype_policy, 
                    name=f"{self.name}__mlp__final_layer"
                )
            ], name="mlp")

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor | None], 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor | tuple[tf.Tensor, tf.Tensor]:
        """Apply conditional normalization.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor | None]): Pair ``(x, cond)``
                following the class-level input
                contract. The feature dtype must be supported by Keras layer
                normalization; the condition must be compatible with the
                layer's compute dtype.
            training (bool | tf.Tensor | None): Optional Python boolean or
                symbolic Keras training flag forwarded to the nested layers.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: with the shape and dtype of normalized ``x``, or a
            ``tuple[tf.Tensor, tf.Tensor]`` when ``return_gate`` is
            enabled. See the class-level output contract for gate shapes.

        Raises:
            ValueError: inputs does not unpack into a feature/condition pair, or
                a known feature width is incompatible with the normalization or MLP.
            TypeError: Adaptive mode receives a missing or nonnumeric condition.
            tf.errors.InvalidArgumentError: Dynamic condition batch/feature dimensions
                cannot broadcast to x or cannot be split into the configured widths.

        Notes:
            x is floating [B, T, dim] and the adaptive condition is floating
            [B, condition_width]. The output follows the layer compute dtype.
            Adaptive gates are [B, 1, gate_dim]; plain normalization returns a
            scalar one when return_gate=True. No running statistics are updated.
        """

        x, cond = inputs

        h = self.norm(x, training=training)

        # Bypass condition-driven modulation in plain-normalization mode.
        if self.no_adaptation:
            # Supply an identity residual gate when the caller requests one.
            if self.return_gate:
                return h, tf.ones((), dtype=h.dtype)
            return h

        params = self.mlp(cond, training=training)
        params = tf.expand_dims(params, 1)

        # Split out the learned residual gate when gated output is enabled.
        if self.return_gate:
            shift, scale, gate = tf.split(
                params, 
                [self.dim, self.dim, self.gate_dim], 
                axis=-1
            )
            return h * (1 + scale) + shift, gate
        shift, scale = tf.split(
            params, 
            2, 
            axis=-1
        )
        return h * (1 + scale) + shift


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = AdaLNZero(dim=4)
    features, gate = layer((tf.ones((1, 2, 4)), tf.ones((1, 3))))
    print({"features": features.shape, "gate": gate.shape})
