"""Decoder block combining causal self-attention and cross-attention.

DiTDecoderBlock extends the shared transformer block with a second attention
branch for encoder/source features. Its public call applies an optional causal
mask only to the first self-attention branch, then cross-attention, optional local mixing, and the MLP.
"""

import tensorflow as tf
from tensorflow.keras import layers

from typing import Any

from common.runtime import derive_seed

from diffusion.layers.block.vision_transformer_block import VisionTransformerBlock
from diffusion.layers.drop_path import DropPath
from diffusion.layers.policy_multi_head_attention import PolicyMultiHeadAttention


class DiTDecoderBlock(VisionTransformerBlock):
    """Decode tokens with self-attention, cross-attention, and an MLP.

    The first inherited attention branch always uses ``x`` for both query and
    value and may receive a causal mask. The second branch attends from the
    normalized decoder state (or explicit ``queries``) to normalized decoder
    state (or explicit ``values``). The cross-attention branch currently does
    not expose a mask. Both attention outputs and the MLP use adaptive gates
    and independent DropPath layers.

    Args:
        **kwargs (Any): :class:`VisionTransformerBlock` constructor options such as
            ``dim``, ``query_dim``, ``num_heads``, ``key_dim``, ``value_dim``,
            ``mlp_ratio``, ``droppath_rate``, ``drop_per_sample``,
            ``dropout_rate``, ``attention_dropout_rate``,
            ``ln_mlp_ratio``, ``ln_no_adaptation``, ``mlp_output_dim``, ``local_mixer_kwargs``, ``local_mixer_circumvent_tokens``, and
            standard Keras layer options. ``gate_query_flag`` is ignored and
            fixed to false.

    Inputs:
        Pair ``(x, cond)`` with decoder tokens ``[batch, target_tokens, dim]``
        and conditions ``[batch, condition_dim]``. Optional cross-attention
        values are ``[batch, source_tokens, source_channels]``.

    Outputs:
        Floating decoder tokens shaped
        ``[batch, target_tokens, mlp_output_dim]``.

    Serialization:
        ``from_config(get_config())`` is supported. The decoder discards the
        serialized ``gate_query_flag`` because this branch always fixes it to
        ``False``; its parent handles normalization keys similarly.

    Attributes:
        mha2 (tf.keras.layers.MultiHeadAttention): Second attention branch, output width
            query_dim.
        mha_layer_norm2 (AdaLNZero): Normalizer and gate for cross-attention.
        mha_drop_path2 (DropPath): Independent stochastic-depth layer for cross-attention.
    """

    def __init__(
        self, 
        **kwargs: Any
    ) -> None:
        """Create the inherited branches and a second attention branch.

        Args:
            **kwargs (Any): Typed :class:`VisionTransformerBlock` and Keras
                layer options documented by the class contract.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: The inherited block rejects its seed or Keras layer options.

        Notes:
            gate_query_flag supplied in kwargs is discarded and forced to False
            for the first branch. The second attention, output-dropout and
            stochastic-depth layers have independently derived seed streams.
        """

        kwargs.pop("gate_query_flag", None)
        super().__init__(
            gate_query_flag=False, 
            **kwargs
        )

        self.mha_layer_norm2 = self._create_layer_norm(
            gate_dim=self.query_dim, 
            name=f"{self.name}__mha_layer_norm_2"
        )
        self.mha2 = PolicyMultiHeadAttention(
            num_heads=self.num_heads, 
            key_dim=self.key_dim, 
            value_dim=self.value_dim, 
            output_shape=self.query_dim, 
            dropout=self.attention_dropout_rate, 
            seed=derive_seed(self.seed, "mha_attention_dropout_2"), 
            dtype=self.dtype_policy, 
            name="mha_2"
        )
        self.mha_dropout2 = layers.Dropout(
            self.dropout_rate, 
            seed=derive_seed(self.seed, "mha_output_dropout_2"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__mha_output_dropout_2"
        ) if self.dropout_rate > 0. else None
        self.mha_drop_path2 = DropPath(
            drop_prob=self.droppath_rate, 
            per_sample=self.drop_per_sample, 
            seed=derive_seed(self.seed, "mha_drop_path_2"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__mha_drop_path_2"
        )

    def _call_cross_attention(
        self, 
        x: tf.Tensor, 
        cond: tf.Tensor, 
        queries: tf.Tensor | None, 
        values: tf.Tensor | None, 
        mask: tf.Tensor | None, 
        training: bool | tf.Tensor | None
    ) -> tf.Tensor:
        """Apply condition-gated cross-attention as a residual update.

        Args:
            x (tf.Tensor): Decoder residual tensor ``[batch, target_tokens, dim]``.
            cond (tf.Tensor): Per-example condition tensor ``[batch, condition_dim]``.
            queries (tf.Tensor | None): Optional query tensor
                ``[batch, target_tokens, query_dim]``. ``None`` uses normalized
                ``x``.
            values (tf.Tensor | None): Optional source tensor
                ``[batch, source_tokens, source_channels]``. ``None`` uses
                normalized ``x``, reducing this branch to another self-attention
                update.
            mask (tf.Tensor | None): Optional Keras attention mask broadcastable to
                ``[batch, target_tokens, source_tokens]``. The public
                :meth:`call` currently passes ``None``.
            training (bool | tf.Tensor | None): Optional Keras training flag.

        Returns:
            tf.Tensor: with the residual shape, normally
            ``[batch, target_tokens, query_dim]``.

        Raises:
            ValueError: Known token, condition or attention-mask dimensions are
                incompatible with the configured projections.
            tf.errors.InvalidArgumentError: Dynamic attention/residual dimensions
                cannot broadcast or be combined.

        Notes:
            Tokens and conditions are floating tensors; child computations follow
            the block's compute policy. cond may be None only with plain
            normalization. Active training consumes dropout/stochastic-depth
            streams; child weights may be built on first use. No input is mutated.
        """

        h, gate = self.mha_layer_norm2(
            (x, cond), 
            training=training
        )
        h = self.mha2(
            query=h if queries is None else queries, 
            value=h if values is None else values, 
            attention_mask=mask, 
            training=training
        )
        h = tf.cast(h, x.dtype)
        h = self.mha_dropout2(h, training=training) if self.mha_dropout2 is not None else h
        x = self.mha_residual_projector(
            x, 
            training=training
        ) if x.shape[-1] != h.shape[-1] else x
        x = x + self.mha_drop_path2(
            gate * h, 
            training=training
        )

        return x

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor], 
        queries: tf.Tensor | None = None, 
        values: tf.Tensor | None = None, 
        causal_mask: tf.Tensor | None = None, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Run causal self-attention, cross-attention, then the MLP.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor]): Pair ``(x, cond)`` following
                the class input contract.
            queries (tf.Tensor | None): Optional replacement queries for only the second attention
                branch; token count must match the residual sequence.
                Defaults to ``None``.
                None selects the normalized current token sequence.
            values (tf.Tensor | None): Optional encoder/source values for the second attention
                branch. ``None`` uses the current decoder tokens.
                Defaults to ``None``.
                None selects normalized current tokens as keys/values.
            causal_mask (tf.Tensor | None): Optional self-attention mask broadcastable to
                ``[batch, target_tokens, target_tokens]``. A lower-triangular
                boolean mask implements autoregressive attention.
                Defaults to ``None``.
                None leaves the attention branch unmasked; causal masking is not enabled automatically.
            training (bool | tf.Tensor | None): Optional flag controlling dropout and stochastic depth.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: Floating decoder tokens shaped
            ``[batch, target_tokens, mlp_output_dim]``.

        Raises:
            ValueError: Known token, condition or attention-mask dimensions are
                incompatible with the configured projections.
            tf.errors.InvalidArgumentError: Dynamic attention/residual dimensions
                cannot broadcast or be combined.

        Notes:
            Tokens and conditions are floating tensors; child computations follow
            the block's compute policy. cond may be None only with plain
            normalization. Active training consumes dropout/stochastic-depth
            streams; child weights may be built on first use. No input is mutated.
        """

        x, cond = inputs

        x = self._call_self_attention(
            x, cond, 
            None, None, 
            causal_mask, 
            training
        )
        x = self._call_cross_attention(
            x, cond, 
            queries, 
            values, 
            None, 
            training
        )
        x = self._call_local_mixer(x, cond, training)
        x = self._call_mlp(
            x, cond, 
            training
        )

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = DiTDecoderBlock()
    output = layer((tf.ones((1, 2, layer.dim)), tf.ones((1, 4))))
    print(output.shape)
