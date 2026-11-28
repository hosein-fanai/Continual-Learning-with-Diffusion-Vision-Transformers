"""Depthwise-convolutional local mixing for transformer token sequences.

LocalMixer introduces spatial locality through depthwise and optional pointwise
convolution over square patch grids. Shape-preserving paths add a gated residual;
resized paths return local features directly. Prefix tokens, positional merging,
and final projections follow the shared token-layer protocols.
"""

import tensorflow as tf
from tensorflow.keras import layers

from typing import Any

from common.validation import require

from diffusion.layers.embedding.base_embedding import BaseEmbedding


class LocalMixer(BaseEmbedding):
    """Inject convolutional locality into a flattened patch-token sequence.

    The layer reshapes square spatial tokens to an image, applies a depthwise
    convolution and optional 1x1 pointwise projection, then flattens the result.
    When stride and padding preserve the spatial grid, it adds the local
    correction to a residual path; otherwise it returns only the resized local
    features. Position and MLP processing occur after this mixing.

    Args:
        use_layer_norm (bool): Whether to apply condition-adaptive normalization before
            convolution. Disabled normalization uses ``x`` and a scalar-one
            gate directly.
            Defaults to ``True``.
        kernel_size (int): Positive depthwise kernel side length.
            Defaults to ``3``.
        strides (int): Positive depthwise stride. ``1`` enables a residual only when
            the configured padding and kernel preserve the grid; larger values
            spatially reduce the sequence.
            Defaults to ``1``.
        padding (str): Keras padding mode, normally ``"same"`` or ``"valid"``. A
            stride-one residual requires output and input token counts to match,
            so use ``"same"`` (or an effectively size-preserving kernel).
            Defaults to ``'same'``.
        depth_multiplier (int): Positive number of depthwise filters per input channel.
            Defaults to ``1``.
        pointwise_dim_ratio (int): Positive output multiplier for the optional 1x1
            convolution.
            Defaults to ``1``.
        use_pointwise (bool): If true, project depthwise channels to
            ``dim * pointwise_dim_ratio``; otherwise retain
            ``dim * depth_multiplier`` channels.
            Defaults to ``True``.
        zero_init (bool): Keep the initial residual correction at zero. Adaptive
            residual mixing uses its learned zero gate; other configurations
            zero-initialize the depthwise kernel.
            Defaults to ``True``.
        circumvent_tokens (bool | int): Number of leading non-spatial tokens excluded from
            convolution. ``True`` retains the original one-token mode.
            Defaults to ``False``.
        **kwargs (Any): :class:`BaseEmbedding` options. Required keys are ``dim`` and
            ``grid_size``. Positional/MLP options can change the final channel
            width. ``use_layer_norm`` is supplied here. A serialized ``ln_dim`` must
            equal ``dim`` (or be None) when present.
            Enabled positions are resized to the runtime grid, including for
            ``"new_weight"``. Keras disables XLA for resize methods other than
            ``"nearest"`` and ``"bilinear"``; the default is ``"bicubic"``.

    Inputs:
        Pair ``(x, cond)`` with floating tokens ``[batch, tokens, dim]``. The
        spatial token count must be a perfect square after removing an optional
        leading special tokens. ``cond`` has shape ``[batch, condition_dim]``
        when adaptive normalization is enabled.

    Outputs:
        Floating token tensor at the inferred convolutional grid size. A
        stride-one, same-padded, additive-position configuration preserves the
        input shape; strides, positional concatenation, pointwise ratios, and
        MLP projection can change it.

    Serialization:
        ``from_config(get_config())`` is supported; inherited normalization
        width is reconstructed from ``dim``.

    Attributes:
        add_residual (bool): Whether configured stride and padding preserve the source grid.
        depthwise (tf.keras.layers.DepthwiseConv2D): Spatial mixing of each input channel.
        pointwise (tf.keras.layers.Conv2D | None): Optional channel mixing after depthwise
            convolution.
        output_grid_size (int): Configured spatial output side.
        output_dim (int): Final feature width after all projections and positional merging.
    """

    def __init__(
        self, 
        use_layer_norm: bool = True, 
        kernel_size: int = 3, 
        strides: int = 1, 
        padding: str = "same", 
        depth_multiplier: int = 1, 
        pointwise_dim_ratio: int = 1, 
        use_pointwise: bool = True, 
        zero_init: bool = True, # make this arg enforcing towards every layer for zero output (pos_embed)
        circumvent_tokens: bool | int = False, 
        **kwargs: Any
    ) -> None:
        """Create local convolutions, residual projections, and position data.

        Args:
            use_layer_norm (bool): Whether to normalize before convolution.
                Defaults to ``True``.
            kernel_size (int): Positive depthwise kernel size.
                Defaults to ``3``.
            strides (int): Positive depthwise stride.
                Defaults to ``1``.
            padding (str): Keras ``"same"`` or ``"valid"`` padding.
                Defaults to ``'same'``.
            depth_multiplier (int): Positive depthwise channel multiplier.
                Defaults to ``1``.
            pointwise_dim_ratio (int): Positive pointwise channel multiplier.
                Defaults to ``1``.
            use_pointwise (bool): Whether to apply the pointwise convolution.
                Defaults to ``True``.
            zero_init (bool): Whether to initialize the local correction at
                zero.
                Defaults to ``True``.
            circumvent_tokens (bool | int): Number of leading tokens to
                preserve; ``True`` preserves one.
                Defaults to ``False``.
            **kwargs (Any): Typed :class:`BaseEmbedding` and Keras options.

        Returns:
            None: No value is returned.

        Raises:
            AssertionError: grid_size is None.
            ValueError: Keras rejects convolution, position or projection settings.
        """

        super().__init__(
            use_layer_norm=use_layer_norm, 
            **kwargs
        )
        self._save_init_args(locals())
        require(
            self.grid_size is not None, 
            "LocalMixer requires grid_size."
        )

        # Every positional mode is resized to the runtime convolution grid.
        if self.pos_embed_type is not None and \
        self.pos_interpolation_method not in ("nearest", "bilinear"):
            self.supports_jit = False

        self.output_dim = self.dim * self.pointwise_dim_ratio if self.use_pointwise \
                        else self.dim * self.depth_multiplier
        self.output_grid_size = (
            self.grid_size + self.strides - 1
        ) // self.strides if self.padding == "same" \
        else (self.grid_size - self.kernel_size) // self.strides + 1
        self.add_residual = self.strides == 1 and self.output_grid_size == self.grid_size
        self.prefix_tokens_num = int(self.circumvent_tokens)

        self.layer_norm = self._create_layer_norm(
            gate_dim=self.output_dim if self.add_residual else 0, 
            return_gate=True
        )

        zero_kernel = self.zero_init and not (
            self.add_residual
            and self.layer_norm is not None
            and not self.ln_no_adaptation
        )

        self.depthwise = layers.DepthwiseConv2D(
            kernel_size=self.kernel_size, 
            strides=self.strides, 
            padding=self.padding, 
            depth_multiplier=self.depth_multiplier, 
            depthwise_initializer="zeros" if zero_kernel else "glorot_uniform", 
            dtype=self.dtype_policy, 
            name=f"{self.name}__depthwise"
        )
        self.pointwise = layers.Conv2D(
            filters=self.output_dim, 
            kernel_size=1, 
            padding="same", 
            dtype=self.dtype_policy, 
            name=f"{self.name}__pointwise"
        ) if self.use_pointwise else None
        self.residual_projector = layers.Dense(
            self.output_dim, 
            dtype=self.dtype_policy, 
            name=f"{self.name}__residual_projector"
        ) if self.dim != self.output_dim and self.add_residual else None
        self.pos_embed = self._create_embeddings(
            embed_dim=self.output_dim, 
            output_grid_size=self.output_grid_size
        )

        residual_token_dim = self.output_dim if self.residual_projector is not None \
                            else self.dim
        self.output_dim = self.output_dim * 2 if self.pos_embed_type is not None and \
                        self.pos_merger_type == "concat" else self.output_dim

        self.residual_token_projector = layers.Dense(
            self.output_dim, 
            dtype=self.dtype_policy, 
            name=f"{self.name}__residual_token_projector"
        ) if residual_token_dim != self.output_dim and self.circumvent_tokens else None
        self.mlp = self._create_mlp(
            self.output_dim
        )

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor | None], 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Mix neighboring spatial tokens and apply the configured residual.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor | None]): Pair ``(x, cond)``
                following the class input contract.
            training (bool | tf.Tensor | None): Optional Keras training flag forwarded to normalization,
                convolutions, positional projection, and MLP layers.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: with floating compute dtype. For input grid side
            ``g``, ``same`` padding produces ``ceil(g / strides)``; ``valid``
            produces ``floor((g - kernel_size) / strides) + 1``. A leading
            class token is added back when configured.

        Raises:
            ValueError: inputs cannot unpack into (x, cond), or known feature/condition
                dimensions disagree with the normalizer or configured channel widths.
            tf.errors.InvalidArgumentError: The non-prefix token count is not a square,
                or dynamic reshape/position/residual dimensions are incompatible.

        Notes:
            x is floating [B, prefix_tokens + g*g, dim] and cond is [B, D] when
            adaptive normalization is enabled; cond may be None for plain/no
            normalization. Output uses the layer compute dtype, with preserved
            prefix count and the spatial token count described above. Child layers
            may build weights; enabled inherited MLP dropout follows training.
        """

        x, cond = inputs

        h, gate = self.layer_norm(
            (x, cond), 
            training=training
        ) if self.layer_norm is not None else (x, 1.)
        h = h[:, self.prefix_tokens_num:, :] if self.circumvent_tokens else h

        h_shape = tf.shape(h)
        stable_dtype = tf.as_dtype(
            self.dtype_policy.variable_dtype
        )
        input_grid_size = tf.cast(
            tf.sqrt(tf.cast(h_shape[1], dtype=stable_dtype)), 
            dtype=tf.int32
        )

        h = tf.reshape(h, (
            h_shape[0], 
            input_grid_size, 
            input_grid_size, 
            self.dim
        ))
        h = self.depthwise(
            h, 
            training=training
        )
        h = self.pointwise(
            h, 
            training=training
        ) if self.pointwise is not None else h

        h_shape = tf.shape(h)

        h = tf.reshape(h, (
            h_shape[0], 
            h_shape[1] * h_shape[1], 
            h.shape[-1]
        ))
        x = self.residual_projector(
            x, 
            training=training
        ) if self.residual_projector is not None else x
        x, x_token = (
            x[:, self.prefix_tokens_num:, :], 
            x[:, :self.prefix_tokens_num, :]
        ) if self.circumvent_tokens else (x, None)
        x = x + gate * h if self.add_residual else h

        x = self._pos_merger(
            x, 
            output_grid_size=h_shape[1], 
            training=training
        )
        x_token = self.residual_token_projector(
            x_token, 
            training=training
        ) if self.residual_token_projector is not None else x_token
        x = tf.concat([
            x_token, 
            x
        ], axis=1) if self.circumvent_tokens else x
        x = self.mlp(
            x, 
            training=training
        ) if self.mlp is not None else x

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = LocalMixer(dim=4, grid_size=2)
    output = layer((tf.ones((1, 4, 4)), tf.ones((1, 3))))
    print(output.shape)
