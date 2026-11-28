"""Spatial upsampling for flattened square token grids.

Upsample doubles a square token grid along both spatial axes through interpolation
or learned convolution. Optional prefix tokens bypass resizing and are projected
to the merged channel width before the final MLP.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from typing import Any, Literal, TypeAlias

from common.validation import require

from diffusion.layers.embedding.base_embedding import BaseEmbedding


ScalingMethod: TypeAlias = Literal[
    "cnn_transpose", 
    "interpolate", 
    "cnn_interpolate"
]
"""Available transposed-convolution and interpolation upsampling modes."""


class Upsample(BaseEmbedding):
    """Double a square patch-token grid, optionally preserving a class token.

    Spatial tokens are reshaped to an image-like grid and expanded by a factor
    of two. ``"cnn_transpose"`` learns the resize directly;
    ``"interpolate"`` performs parameter-free interpolation; and
    ``"cnn_interpolate"`` follows interpolation with a learned convolution.
    Positional merging and an optional MLP run after resizing.

    Args:
        use_layer_norm (bool): Whether to normalize/adapt tokens before resizing.
            Defaults to ``True``.
        scaling_method (ScalingMethod): One of ``"cnn_transpose"``, ``"interpolate"``, or
            ``"cnn_interpolate"``.
            Defaults to ``'cnn_transpose'``.
        scaling_interpolation_method (str): Keras ``UpSampling2D`` method used by the
            interpolation modes, commonly ``"nearest"`` or ``"bilinear"``.
            Defaults to ``'nearest'``.
        cnn_dim_ratio (int): Positive integer channel multiplier for modes containing
            a convolution. Pure interpolation preserves ``dim`` channels.
            Defaults to ``1``.
        cnn_kernel_size (int): Positive kernel side for the transposed or post-resize
            convolution.
            Defaults to ``2``.
        cnn_activation_func (str): Keras convolution activation; ``"linear"`` leaves
            results unbounded.
            Defaults to ``'linear'``.
        circumvent_tokens (bool | int): Number of leading non-spatial tokens excluded from
            resizing and prepended afterward. ``True`` preserves one token.
            Defaults to ``False``.
        **kwargs (Any): :class:`BaseEmbedding` options. ``dim`` and positive
            ``grid_size`` are required. Positional, MLP, normalization, and
            standard Keras options are accepted; ``use_layer_norm`` is supplied here. A serialized ``ln_dim`` must
            equal ``dim`` (or be None) when present.

    Inputs:
        Pair ``(x, cond)``. ``x`` is floating ``[batch, tokens, dim]`` and its
        spatial token count must be a perfect square (after removing an optional
        leading class token). ``cond`` is required only for adaptive
        normalization.

    Outputs:
        Floating tensor with four times as many spatial tokens and configured
        ``output_dim`` channels. An excluded class token is prepended unchanged
        in count; positional concatenation and an MLP may alter channel width.

    Serialization:
        ``from_config(get_config())`` is supported; inherited normalization
        width is reconstructed from ``dim``.

    Attributes:
        scaling_layer (tf.keras.layers.Layer): Factor-two spatial
            interpolation/convolution pipeline.
        output_grid_size (int): Twice the configured source-grid side.
        token_projector (tf.keras.layers.Dense | None): Optional width adjustment for
            bypassed prefix tokens.
        output_dim (int): Final channel count after position merging and optional MLP.
    """

    def __init__(
        self, 
        use_layer_norm: bool = True, 
        scaling_method: ScalingMethod = "cnn_transpose", 
        scaling_interpolation_method: str = "nearest", 
        cnn_dim_ratio: int = 1, 
        cnn_kernel_size: int = 2, 
        cnn_activation_func: str = "linear", 
        circumvent_tokens: bool | int = False, 
        **kwargs: Any
    ) -> None:
        """Create the factor-two scaler, position table, and projections.

        Args:
            use_layer_norm (bool): Whether to normalize before scaling.
                Defaults to ``True``.
            scaling_method (ScalingMethod): Learned or interpolation resize mode.
                Defaults to ``'cnn_transpose'``.
            scaling_interpolation_method (str): Keras interpolation method.
                Defaults to ``'nearest'``.
            cnn_dim_ratio (int): Positive convolutional channel multiplier.
                Defaults to ``1``.
            cnn_kernel_size (int): Positive convolution kernel size.
                Defaults to ``2``.
            cnn_activation_func (str): Keras convolution activation.
                Defaults to ``'linear'``.
            circumvent_tokens (bool | int): Number of leading tokens to
                preserve; ``True`` preserves one.
                Defaults to ``False``.
            **kwargs (Any): Typed :class:`BaseEmbedding` and Keras options.

        Returns:
            None: No value is returned.

        Raises:
            AssertionError: grid_size is None or below one.
            ValueError: The scaling mode is unsupported or Keras rejects convolution,
                pooling, interpolation, position or projection settings.
        """

        super().__init__(
            use_layer_norm=use_layer_norm, 
            **kwargs
        )
        self._save_init_args(locals())
        require(
            self.grid_size is not None and self.grid_size >= 1, 
            "grid_size must be positive."
        )

        self.output_grid_size = self.grid_size * 2
        self.prefix_tokens_num = int(self.circumvent_tokens)
        # Disable XLA when positional resizing needs an unsupported kernel.
        if self.pos_embed_type is not None and self.pos_interpolation_method not in ("nearest", "bilinear"):
            self.supports_jit = False
        # Disable XLA when feature resizing needs an unsupported kernel.
        if self.scaling_method != "cnn_transpose" and self.scaling_interpolation_method not in ("nearest", "bilinear"):
            self.supports_jit = False

        self.layer_norm = self._create_layer_norm(
            return_gate=False
        )

        name = f"{self.name}__scaling_layer"
        # Learn spatial and channel enlargement with transposed convolution.
        if self.scaling_method == "cnn_transpose":
            self.output_dim = self.dim * self.cnn_dim_ratio
            self.scaling_layer = layers.Conv2DTranspose(
                filters=self.output_dim, 
                kernel_size=self.cnn_kernel_size, 
                strides=2, 
                padding="same", 
                activation=self.cnn_activation_func, 
                dtype=self.dtype_policy, 
                name=name
            )
        # Preserve channels for parameter-free interpolation.
        elif self.scaling_method == "interpolate":
            self.output_dim = self.dim
            self.scaling_layer = layers.UpSampling2D(
                size=(2, 2), 
                interpolation=self.scaling_interpolation_method, 
                dtype=self.dtype_policy, 
                name=name
            )
        # Refine interpolated features with a learned channel projection.
        elif self.scaling_method == "cnn_interpolate":
            self.output_dim = self.dim * self.cnn_dim_ratio
            self.scaling_layer = models.Sequential([
                layers.UpSampling2D(
                    size=(2, 2), 
                    interpolation=self.scaling_interpolation_method, 
                    dtype=self.dtype_policy, 
                    name=f"{name}_interpolation"
                ), 
                layers.Conv2D(
                    filters=self.output_dim, 
                    kernel_size=self.cnn_kernel_size, 
                    padding="same", 
                    activation=self.cnn_activation_func, 
                    dtype=self.dtype_policy, 
                    name=f"{name}_convolution"
                )
            ], name=name)
        # Reject any scaling strategy outside the implemented modes.
        else:
            raise ValueError(
                f"scaling_method method can only be one of {ScalingMethod}."
            )

        self.pos_embed = self._create_embeddings(
            embed_dim=self.output_dim, 
            output_grid_size=self.output_grid_size
        )

        self.output_dim = self.output_dim * 2 if self.pos_embed_type is not None and \
                        self.pos_merger_type == "concat" else self.output_dim

        self.token_projector = layers.Dense(
            self.output_dim, 
            dtype=self.dtype_policy, 
            name=f"{self.name}__token_projector"
        ) if self.dim != self.output_dim else None
        self.mlp = self._create_mlp(
            self.output_dim
        )

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor | None], 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Upsample a token grid by a factor of two per spatial axis.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor | None]): Pair ``(x, cond)``
                following the class input contract.
            training (bool | tf.Tensor | None): Optional Keras training flag forwarded to every nested
                normalization, convolution, and dense layer.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: Floating tokens shaped
            ``[batch, (2 * grid) ** 2, output_dim]``, plus one token when
            ``circumvent_tokens=True`` (or the configured integer count).
            ``grid`` is inferred dynamically from the patch-token count.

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
    
        x = self.layer_norm(
            (x, cond), 
            training=training
        ) if self.layer_norm is not None else x
        x, token = (
            x[:, self.prefix_tokens_num:, :], 
            x[:, :self.prefix_tokens_num, :]
        ) if self.circumvent_tokens else (x, None)

        x_shape = tf.shape(x)
        stable_dtype = tf.as_dtype(
            self.dtype_policy.variable_dtype
        )
        input_grid_size = tf.cast(
            tf.sqrt(tf.cast(x_shape[1], dtype=stable_dtype)), 
            dtype=tf.int32
        )
    
        x = tf.reshape(x, (
            x_shape[0], 
            input_grid_size, 
            input_grid_size, 
            self.dim
        ))
        x = self.scaling_layer(
            x, 
            training=training
        )

        x_shape = tf.shape(x)

        x = tf.reshape(x, (
            x_shape[0], 
            x_shape[1] * x_shape[1], 
            x.shape[-1]
        ))
        x = self._pos_merger(
            x, 
            output_grid_size=x_shape[1], 
            training=training
        )
        x = tf.concat([
            self.token_projector(
                token, 
                training=training
            ) if self.token_projector is not None else token, 
            x
        ], axis=1) if self.circumvent_tokens else x
        x = self.mlp(
            x, 
            training=training
        ) if self.mlp is not None else x

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = Upsample(dim=4, grid_size=2)
    output = layer((tf.ones((1, 4, 4)), tf.ones((1, 3))))
    print(output.shape)
