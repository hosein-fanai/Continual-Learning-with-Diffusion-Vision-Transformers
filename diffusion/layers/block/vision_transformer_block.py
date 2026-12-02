"""Condition-adaptive vision-transformer residual blocks.

VisionTransformerBlock composes adaptive normalization, multi-head attention, and
an MLP with gated residuals and independent stochastic-depth streams. Optional
external queries/values support cross-attention, and learned projections reconcile
configured residual widths.
"""

import tensorflow as tf
from tensorflow.keras import layers

from typing import Any

from common.runtime import derive_seed
from common.validation import require

from diffusion.layers.base_layer import BaseLayer
from diffusion.layers.drop_path import DropPath
from diffusion.layers.policy_multi_head_attention import PolicyMultiHeadAttention
from diffusion.layers.manipulation.local_mixer import LocalMixer


class VisionTransformerBlock(BaseLayer):
    """Apply gated attention and feed-forward residual transformations.

    Each branch starts with :class:`~diffusion.layers.AdaLNZero`, uses a
    zero-initialized condition gate, and finishes with stochastic depth. With
    adaptive normalization enabled, a newly initialized block is therefore an
    identity when its input/output widths agree. Optional residual projectors
    make attention and MLP width changes possible.

    Although normally used for self-attention, :meth:`call` can substitute
    external ``queries`` and/or ``values``. Their token counts must remain
    compatible with the residual ``x`` because the attention result is added
    back to it.

    Args:
        mlp_ratio (float | None): Hidden-width ratio for the feed-forward branch. ``4`` gives
            a ``4 * query_dim`` hidden layer; ``None`` leaves only its final
            dense projection.
            Defaults to ``4``.
        mlp_activation_func (str): Keras activation for the feed-forward hidden layer.
            Defaults to ``'gelu'``.
        dim (int): Input token width and adaptive-normalization width.
            Defaults to ``32``.
        key_dim (int | None): Per-head query/key width. ``None`` uses ``dim // num_heads``;
            the resolved value must be positive.
            Defaults to ``None``.
        value_dim (int | None): Optional per-head value width accepted by Keras
            ``MultiHeadAttention``. ``None`` uses ``key_dim``.
            Defaults to ``None``.
        query_dim (int | None): Attention residual/output width. ``None`` uses ``dim``.
            Defaults to ``None``.
        num_heads (int): Positive number of attention heads.
            Defaults to ``4``.
        gate_query_flag (bool): If true, size the attention gate to ``query_dim``;
            otherwise size it to ``dim``. External-query attention normally
            needs the former, while decoder self-attention uses the latter.
            Defaults to ``True``.
        droppath_rate (float): Stochastic-depth probability in ``[0, 1)`` for each branch.
            Defaults to ``0.0``.
        drop_per_sample (bool): Use independent path masks per example when true, or
            one path decision for the full batch when false.
            Defaults to ``True``.
        grid_size (int | None): Optional square token-grid side retained as architecture
            metadata for later spatial reshapers. It does not alter attention.
            Defaults to ``None``.
        dropout_rate (float): Dropout after attention's output projection and after
            each MLP dense layer (after the hidden activation), before gates and
            residual addition. Defaults to ``0.0``; valid range is ``[0, 1)``.
        attention_dropout_rate (float): Independent dropout on softmax attention
            probabilities. Defaults to ``0.0``; valid range is ``[0, 1)``.
        local_mixer_kwargs (dict | None): Optional LocalMixer options for spatial mixing
            after attention and before the FFN. None disables this branch. Empty
            options enable a depthwise/pointwise 3x3 residual without positions.
            Stride/padding must preserve the grid; channel expansion is projected
            back to query_dim. Defaults to None.
        local_mixer_circumvent_tokens (bool | int): Prefix tokens excluded from spatial
            convolution. Defaults to False.
        **kwargs (Any): Remaining :class:BaseLayer/Keras options. Supported layer
            keys include ``ln_mlp_ratio``, ``ln_no_adaptation``, and
            ``mlp_output_dim``; Keras keys include ``name``, ``dtype``, and
            ``trainable``. ``use_layer_norm``, ``ln_dim``, ``mlp_ratio``, and
            ``mlp_activation_func`` are set explicitly here. Serialized
            ``use_layer_norm`` is ignored and fixed to true; any supplied ``ln_dim``
            is discarded and reconstructed from ``dim``. ``ln_no_adaptation=True``
            replaces zero gates with scalar-one gates and makes the initial
            block non-identity.
        seed (int | None): Optional component seed used to derive distinct
            attention and MLP stochastic-depth streams.
            Defaults to ``None``.

    Inputs:
        Pair ``(x, cond)`` where ``x`` is floating
        ``[batch, tokens, dim]`` and ``cond`` is floating
        ``[batch, condition_dim]``.

    Outputs:
        Floating token tensor ``[batch, tokens, mlp_output_dim]``; by default
        the shape matches ``x``.

    Serialization:
        ``from_config(get_config())`` is supported. Constructor-controlled
        normalization keys are discarded before the base class is initialized.

    Attributes:
        mha (tf.keras.layers.MultiHeadAttention): First attention branch with the
            configured gate/output width.
        mha_layer_norm (AdaLNZero): Pre-attention normalizer and condition gate.
        mlp (tf.keras.Sequential): Feed-forward branch with resolved mlp_output_dim.
        mha_drop_path (DropPath): Stochastic depth for attention residuals.
        mlp_drop_path (DropPath): Independent stochastic depth for feed-forward residuals.
        mha_dropout (tf.keras.layers.Dropout | None): Optional attention-output
            dropout, independent of the probability dropout inside ``mha``.
        output_dim (int): Final MLP width used by later architecture stages.
    """

    def __init__(
        self, 
        mlp_ratio: float | None = 4, 
        mlp_activation_func: str = "gelu", 
        dim: int = 32, 
        key_dim: int | None = None, 
        value_dim: int | None = None, 
        query_dim: int | None = None, 
        num_heads: int = 4, 
        gate_query_flag: bool = True, 
        droppath_rate: float = 0., 
        drop_per_sample: bool = True, 
        grid_size: int | None = None, 
        dropout_rate: float = 0., 
        attention_dropout_rate: float = 0., 
        local_mixer_kwargs: dict | None = None, 
        local_mixer_circumvent_tokens: bool | int = False, 
        seed: int | None = None, 
        **kwargs: Any
    ) -> None:
        """Build attention, feed-forward, residual, and DropPath sublayers.

        Args:
            mlp_ratio (float | None): Optional feed-forward hidden-width ratio.
                Defaults to ``4``.
            mlp_activation_func (str): Keras feed-forward activation name.
                Defaults to ``'gelu'``.
            dim (int): Input and normalization feature width.
                Defaults to ``32``.
            key_dim (int | None): Per-head query/key width. Defaults to ``None``, resolving to dim //
                num_heads; the effective width must be positive.
            value_dim (int | None): Per-head value width. Defaults to ``None``, letting Keras use key_dim.
            query_dim (int | None): Width used for the attention-to-MLP residual. Defaults to ``None``,
                using dim.
            num_heads (int): Positive attention-head count.
                Defaults to ``4``.
            gate_query_flag (bool): Whether the attention gate uses query width.
                Defaults to ``True``.
            droppath_rate (float): Stochastic-depth probability in ``[0, 1)``.
                Defaults to ``0.0``.
            drop_per_sample (bool): Whether each example receives its own path mask.
                Defaults to ``True``.
            grid_size (int | None): Spatial-grid metadata for later reshape stages. Defaults to ``None``,
                leaving grid metadata unspecified; attention itself does not use it.
            dropout_rate (float): Caller-supplied MLP and attention-output dropout
                probability in ``[0, 1)``.
                Defaults to zero, independently of stochastic depth ``droppath_rate``.
            attention_dropout_rate (float): Caller-supplied attention dropout in
                ``[0, 1)``. Defaults to zero, independently of output dropout.
            local_mixer_kwargs (dict | None): Optional shape-preserving LocalMixer
                options after attention and before the FFN; None disables it.
            local_mixer_circumvent_tokens (bool | int): Leading non-spatial tokens
                excluded from local convolution. Defaults to False.
            seed (int | None): Optional component seed used to derive distinct
                attention and MLP stochastic-depth streams.
                Defaults to ``None``.
                None leaves component operation/initializer seeds unspecified; global
                TensorFlow RNG state can still affect draws.
            **kwargs (Any): Typed :class:`BaseLayer` and Keras layer options.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: The seed is invalid or a native Keras layer rejects its options.
            ZeroDivisionError: num_heads is zero while key_dim is inferred.
        """

        kwargs.pop("use_layer_norm", None)
        kwargs.pop("ln_dim", None)
        super().__init__(
            use_layer_norm=True, 
            ln_dim=dim, 
            mlp_ratio=mlp_ratio, 
            mlp_activation_func=mlp_activation_func, 
            **kwargs
        )
        self._save_init_args(locals())
        derive_seed(
            self.seed, 
            "vision_transformer_block", 
            "validation"
        )

        self.seed = None if self.seed is None else int(self.seed)
        self.key_dim = self.dim // self.num_heads if self.key_dim is None else self.key_dim
        self.mlp_output_dim = self.dim if self.mlp_output_dim is None else self.mlp_output_dim
        self.query_dim = self.dim if self.query_dim is None else self.query_dim

        self.mha_layer_norm = self._create_layer_norm(
            gate_dim=self.query_dim if self.gate_query_flag else self.dim, 
            name=f"{self.name}__mha_layer_norm"
        )
        self.mha = PolicyMultiHeadAttention(
            num_heads=self.num_heads, 
            key_dim=self.key_dim, 
            value_dim=self.value_dim, 
            output_shape=self.query_dim if self.gate_query_flag else self.dim, 
            dropout=self.attention_dropout_rate, 
            seed=derive_seed(self.seed, "mha_attention_dropout"), 
            dtype=self.dtype_policy, 
            name="mha"
        )
        self.mha_dropout = layers.Dropout(
            self.dropout_rate, 
            seed=derive_seed(self.seed, "mha_output_dropout"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__mha_output_dropout"
        ) if self.dropout_rate > 0. else None
        self.mha_residual_projector = layers.Dense(
            self.query_dim, 
            dtype=self.dtype_policy, 
            name="mha_residual_projector"
        ) if self.query_dim != self.dim else None
        self.mha_drop_path = DropPath(
            drop_prob=self.droppath_rate, 
            per_sample=self.drop_per_sample, 
            seed=derive_seed(self.seed, "mha_drop_path"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__mha_drop_path"
        )

        self.mlp_layer_norm = self._create_layer_norm(
            dim=self.query_dim, 
            gate_dim=self.mlp_output_dim, 
            name=f"{self.name}__mlp_layer_norm"
        )
        self.mlp = self._create_mlp(
            self.query_dim, 
            dropout_rate=self.dropout_rate, 
            dropout_seed=derive_seed(self.seed, "mlp_dropout")
        )
        self.mlp_residual_projector = layers.Dense(
            self.mlp_output_dim, 
            dtype=self.dtype_policy, 
            name="mlp_residual_projector"
        ) if self.mlp_output_dim != self.query_dim else None
        self.mlp_drop_path = DropPath(
            drop_prob=self.droppath_rate, 
            per_sample=self.drop_per_sample, 
            seed=derive_seed(self.seed, "mlp_drop_path"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__mlp_drop_path"
        )

        self.local_mixer = self._create_block_local_mixer()

    def _create_block_local_mixer(self) -> LocalMixer | None:
        """Create optional shape-preserving spatial mixing before the FFN.

        Returns:
            LocalMixer | None: Disabled for None options; otherwise a mixer
            with the attention output grid and width.

        Raises:
            ValueError: A supplied option changes the block grid or final width.
            AssertionError: The enabled mixer has no spatial grid metadata.
        """

        # Preserve the original block path when spatial mixing is disabled.
        if self.local_mixer_kwargs is None:
            return None

        require(
            self.grid_size is not None, 
            "A block local mixer requires grid_size."
        )

        options = dict(self.local_mixer_kwargs)
        required = {
            "dim": self.query_dim, 
            "grid_size": self.grid_size, 
            "strides": 1, 
            "padding": "same", 
            "circumvent_tokens": self.local_mixer_circumvent_tokens
        }

        for key, value in required.items():
            # Reject options that alter the block's spatial or residual structure.
            if key in options and options[key] != value:
                raise ValueError(f"Block local mixing requires {key}={value!r}.")

        options.update(required)
        options.setdefault("ln_mlp_ratio", self.ln_mlp_ratio)
        options.setdefault("ln_no_adaptation", self.ln_no_adaptation)
        options.setdefault("pos_embed_type", None)
        expanded_dim = self.query_dim * (
            options.get("pointwise_dim_ratio", 1)
            if options.get("use_pointwise", True)
            else options.get("depth_multiplier", 1)
        )

        # Positional concatenation contributes another full feature width.
        if options["pos_embed_type"] is not None and options.get("pos_merger_type", "add") == "concat":
            expanded_dim *= 2
        
        # The following FFN consumes the fixed attention output width.
        if options.get("mlp_output_dim") not in (None, self.query_dim):
            raise ValueError("Block local mixing must preserve the attention output width.")
        
        # Restore the required width after channel expansion or an explicit MLP.
        if expanded_dim != self.query_dim or options.get("mlp_ratio") is not None:
            options["mlp_output_dim"] = self.query_dim
        
        return LocalMixer(
            dtype=self.dtype_policy, 
            name=f"{self.name}__local_mixer", 
            **options
        )

    def _call_local_mixer(
        self, x: tf.Tensor, 
        cond: tf.Tensor, 
        training: bool | tf.Tensor | None
    ) -> tf.Tensor:
        """Mix attention tokens before the feed-forward branch.

        With a local mixer, pass the token sequence ``x``, its per-example
        condition ``cond`` and Keras ``training`` flag to that layer. With no
        mixer, return ``x`` directly.
        """

        return x if self.local_mixer is None else self.local_mixer(
            (x, cond), 
            training=training
        )

    def _call_self_attention(
        self, 
        x: tf.Tensor, 
        cond: tf.Tensor, 
        queries: tf.Tensor | None, 
        values: tf.Tensor | None, 
        mask: tf.Tensor | None, 
        training: bool | tf.Tensor | None
    ) -> tf.Tensor: # also can perform cross attention
        """Execute the block's first attention residual branch.

        Args:
            x (tf.Tensor): Residual token tensor shaped ``[batch, tokens, dim]``.
            cond (tf.Tensor): Per-example condition tensor ``[batch, condition_dim]``.
            queries (tf.Tensor | None): Optional attention query tensor. ``None`` uses normalized
                ``x``. A supplied tensor should have shape
                ``[batch, tokens, query_dim]`` so residual shapes align.
            values (tf.Tensor | None): Optional key/value tensor ``[batch, source_tokens,
                value_channels]``. ``None`` uses normalized ``x``.
            mask (tf.Tensor | None): Optional boolean or numeric Keras attention mask broadcastable
                to ``[batch, query_tokens, source_tokens]``; one permits and
                zero blocks attention.
            training (bool | tf.Tensor | None): Optional Keras training flag.

        Returns:
            tf.Tensor: Floating gated attention residual,
            normally shaped ``[batch, tokens, query_dim]``.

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

        h, gate = self.mha_layer_norm(
            (x, cond), 
            training=training
        )
        h = self.mha(
            query=h if queries is None else queries, 
            value=h if values is None else values, 
            attention_mask=mask, 
            training=training
        )
        h = tf.cast(h, x.dtype)
        h = self.mha_dropout(
            h, 
            training=training
        ) if self.mha_dropout is not None else h
        x = self.mha_residual_projector(
            x, 
            training=training
        ) if x.shape[-1] != h.shape[-1] else x
        x = x + self.mha_drop_path(
            gate * h, 
            training=training
        )

        return x

    def _call_mlp(
        self, 
        x: tf.Tensor, 
        cond: tf.Tensor, 
        training: bool | tf.Tensor | None
    ) -> tf.Tensor:
        """Execute the condition-gated feed-forward residual branch.

        Args:
            x (tf.Tensor): Floating token tensor shaped
                ``[batch, tokens, query_dim]``.
            cond (tf.Tensor): Floating condition tensor ``[batch, condition_dim]``.
            training (bool | tf.Tensor | None): Optional Keras training flag forwarded to normalization,
                dense layers, and DropPath.

        Returns:
            tf.Tensor: shaped ``[batch, tokens, mlp_output_dim]``.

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

        x = self.mha_residual_projector(
            x, 
            training=training
        ) if x.shape[-1] != self.query_dim else x
        h, gate = self.mlp_layer_norm(
            (x, cond), 
            training=training
        )
        h = self.mlp(
            h, 
            training=training
        )
        x = self.mlp_residual_projector(
            x, 
            training=training
        ) if x.shape[-1] != h.shape[-1] else x
        x = x + self.mlp_drop_path(
            gate * h, 
            training=training
        )

        return x

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor], 
        queries: tf.Tensor | None = None, 
        values: tf.Tensor | None = None, 
        mask: tf.Tensor | None = None, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Apply attention followed by the feed-forward branch.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor]): Pair ``(x, cond)`` following
                the class input contract.
            queries (tf.Tensor | None): Optional replacement attention queries. ``None`` selects
                normalized ``x`` (ordinary self-attention).
                Defaults to ``None``.
                None selects the normalized current token sequence.
            values (tf.Tensor | None): Optional replacement values. ``None`` selects normalized
                ``x``; supplying values enables cross-attention-like behavior.
                Defaults to ``None``.
                None selects normalized current tokens as keys/values.
            mask (tf.Tensor | None): Optional Keras attention mask broadcastable to
                ``[batch, query_tokens, value_tokens]``.
                Defaults to ``None``.
                None leaves the attention branch unmasked; causal masking is not enabled automatically.
            training (bool | tf.Tensor | None): Optional training flag. Dropout and stochastic depth run only when
                this is true.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: Floating tokens shaped
            ``[batch, tokens, mlp_output_dim]``.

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

        # Keras 3 supplies one automatic mask per input, even when both are absent.
        if isinstance(mask, (tuple, list)) and all(
            value is None for value in tf.nest.flatten(mask)
        ):
            mask = None

        x = self._call_self_attention(
            x, cond, 
            queries, 
            values, 
            mask, 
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
    layer = VisionTransformerBlock()
    output = layer((tf.ones((1, 2, layer.dim)), tf.ones((1, 4))))
    print(output.shape)
