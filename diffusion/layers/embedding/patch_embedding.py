"""Convert image feature maps into transformer patch-token sequences.

PatchEmbedding projects channels-last images with a direct patch convolution or
a two-convolution stem, flattens the spatial grid, and merges positional data.
An optional learned BOS token shifts decoder inputs without changing token count.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from typing import Any

from common.runtime import derive_seed

from diffusion.layers.embedding.base_embedding import BaseEmbedding
from diffusion.layers.single_token_layer import SingleTokenLayer


class PatchEmbedding(BaseEmbedding):
    """Patchify a channels-last image and merge spatial position features.

    Standard patchification uses one ``patch_size`` convolution with matching
    stride and ``valid`` padding. CNN patchification first applies a 3x3 Swish
    convolution and then a 3x3 stride-``patch_size`` convolution with ``same``
    padding. Both paths flatten the resulting square feature map in row-major
    order.

    Args:
        patch_size (int): Positive integer convolution stride and, for standard
            patchification, kernel side length.
            Defaults to ``2``.
        patchify_with_cnn (bool): Select the two-convolution ``same``-padding stem
            instead of the single ``valid``-padding projection.
            Defaults to ``False``.
        shift_right_token (bool): Prepend a learned BOS token and discard the last
            patch token, preserving sequence length. The learned token is
            repeated across the runtime batch, so every example receives the
            same trainable BOS value.
            Defaults to ``False``.
        **kwargs (Any): :class:`BaseEmbedding` options. Required keys are ``dim`` and
            ``grid_size``. Common keys include ``pos_embed_type``,
            ``pos_merger_type``, ``pos_interpolation_method``,
            ``embed_freq_dim``, ``mlp_ratio``, and ``mlp_output_dim``. An
            additive table must match the patch projection width; concatenation
            allocates ``dim // 2`` channels to content before merging.
        seed (int | None): Optional component seed for the learned BOS
            token used by shifted-input decoders.
            Defaults to ``None``.

    Inputs:
        Floating image tensor shaped ``[batch, height, width, channels]``. The
        projected height and width must be equal because tokens are treated as
        a square grid. At the native size they should equal ``grid_size`` so
        positional token counts match.

    Outputs:
        Floating tensor shaped ``[batch, output_grid_size ** 2, output_dim]``.
        ``output_dim`` is normally ``dim`` and may be changed by concatenation
        or an explicit MLP output width.

    Serialization:
        ``from_config(get_config())`` is supported; inherited normalization
        width is reconstructed from ``dim``.

    Attributes:
        patch_projector (tf.keras.layers.Layer): Convolution or Sequential stem mapping
            images to patch features.
        shift_right_token (SingleTokenLayer | None): BOS provider; the constructor boolean
            is replaced with this layer or None.
        pos_embed (tf.Variable | tf.Tensor | np.ndarray | None): Configured position table
            before runtime resizing.
        output_grid_size (int): Native patch-grid side used to interpret positional tables.
        output_dim (int): Content plus optional positional channel width.
    """

    def __init__(
        self, 
        patch_size: int = 2, 
        patchify_with_cnn: bool = False, 
        shift_right_token: bool = False, 
        seed: int | None = None, 
        **kwargs: Any
    ) -> None:
        """Create the convolutional patch projector and positional table.

        Args:
            patch_size (int): Positive patch-projection stride.
                Defaults to ``2``.
            patchify_with_cnn (bool): Whether to use the two-convolution stem.
                Defaults to ``False``.
            shift_right_token (bool): Whether to prepend a learned BOS token
                and discard the final patch token.
                Defaults to ``False``.
            seed (int | None): Optional component seed for the learned BOS
                token used by shifted-input decoders.
                Defaults to ``None``.
                None leaves component operation/initializer seeds unspecified; global
                TensorFlow RNG state can still affect draws.
            **kwargs (Any): Typed :class:`BaseEmbedding` and Keras options.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: grid_size is None, the seed is outside the supported seed
                interval, or Keras rejects convolution or projection settings.
        """

        derive_seed(seed, "patch_embedding", "validation")
        seed = None if seed is None else int(seed)
        super().__init__(**kwargs)
        self._save_init_args(locals())

        # Patch positions require a known spatial token grid.
        if self.grid_size is None:
            raise ValueError("PatchEmbedding requires grid_size.")

        self.mlp_ratio = 1 if self.mlp_ratio is None and self.embed_freq_dim is not None \
                        else self.mlp_ratio
        self.hidden_dim = self.dim // 2 if self.pos_embed_type is not None \
                        and self.pos_merger_type == "concat" else self.dim
        self.mlp_output_dim = self.hidden_dim if self.mlp_output_dim is None \
                            and self.embed_freq_dim is not None else self.mlp_output_dim
        self.embed_dim = self.hidden_dim if self.embed_freq_dim is None else self.embed_freq_dim
        self.output_grid_size = self.grid_size

        # Use the two-convolution patch stem when requested.
        if self.patchify_with_cnn:
            self.patch_projector = models.Sequential([
                layers.Conv2D(
                    max(1, self.hidden_dim // 2), 
                    kernel_size=3, 
                    strides=1, 
                    padding="same", 
                    activation="swish", 
                    dtype=self.dtype_policy, 
                    name=f"{self.name}__patch_projector__conv_1"
                    
                ), 
                layers.Conv2D(
                    self.hidden_dim, 
                    kernel_size=3, 
                    strides=self.patch_size, 
                    padding="same", 
                    dtype=self.dtype_policy, 
                    name=f"{self.name}__patch_projector__conv_2"
                    
                )
            ], name="patch_projector")
        # Otherwise use one non-overlapping patch projection convolution.
        else:
            self.patch_projector = layers.Conv2D(
                self.hidden_dim, 
                self.patch_size, 
                strides=self.patch_size, 
                dtype=self.dtype_policy, 
                name="patch_projector"
            )

        self.shift_right_token = SingleTokenLayer(
            dim=self.hidden_dim, 
            with_pos_embed=False, 
            seed=derive_seed(self.seed, "bos_token"), 
            dtype=self.dtype_policy, 
            name=f"{self.name}__bos_token"
        ) if self.shift_right_token else None
        self.pos_embed = self._create_embeddings(
            output_grid_size=self.grid_size 
        ) if self.pos_merger_type is not None else None
        self.pos_embed_mlp = self._create_mlp(
            self.embed_dim
        ) if self.pos_embed is not None else None

        self.output_dim = self.hidden_dim + self.output_dim if self.pos_embed is not None and \
                        self.pos_merger_type == "concat" else self.hidden_dim

    def call(
        self, 
        x: tf.Tensor, 
        output_grid_size: int | None = None, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Project an image to patch tokens.

        Args:
            x (tf.Tensor): Floating TensorFlow tensor shaped
                ``[batch, height, width, channels]``.
            output_grid_size (int | None): Optional positive target side for positional-table
                resizing. It does not resize image patches and must equal the
                projected spatial side for elementwise addition/concatenation.
                ``None`` uses the configured/native positional behavior.
                Defaults to ``None``.
            training (bool | tf.Tensor | None): Optional Keras training flag forwarded to convolutions,
                token handling, and positional projection layers.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: of patch tokens with floating compute dtype and shape
            ``[batch, projected_height * projected_width, output_dim]``.
            Standard projection uses ``floor(height / patch_size)`` for
            positive valid-patch inputs; the CNN stem uses ``ceil(height / patch_size)``.

        Raises:
            ValueError: A known image shape is incompatible with the convolution
                or the position table.
            tf.errors.InvalidArgumentError: Dynamic patch and positional token counts
                disagree during reshaping or merging.

        Notes:
            The optional BOS token replaces the last patch without changing token
            count. Child layers may build weights on first use; the input tensor
            and stored position table are not overwritten.
        """

        x = self.patch_projector(
            x, 
            training=training
        )

        x_shape = tf.shape(x)

        x = tf.reshape(x, (
            x_shape[0], 
            x_shape[1] * x_shape[2], 
            x_shape[3]
        ))
        x = tf.concat([
            self.shift_right_token(
                (x, None), 
                training=training
            ), 
            x[:, :-1, :]
        ], axis=1) if self.shift_right_token is not None else x
        x = self._pos_merger(
            x, 
            output_grid_size=output_grid_size, 
            training=training
        )

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = PatchEmbedding(dim=4, grid_size=2)
    output = layer(tf.ones((1, 4, 4, 3)))
    print(output.shape)
