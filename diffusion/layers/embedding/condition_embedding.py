"""Discrete timestep and class-condition embedding layers.

ConditionEmbedding maps integer class/timestep IDs through learned or sinusoidal
lookup tables and an optional dense projection. It preserves all index axes and
appends the resolved output width; spatial positional modes are rejected.
"""

import tensorflow as tf

from typing import Any

from diffusion.layers.embedding.base_embedding import BaseEmbedding


class ConditionEmbedding(BaseEmbedding):
    """Map integer condition IDs to learned or sinusoidal vectors.

    The practical condition-table modes are ``"new_weight"`` and
    ``"1d_sincos"``. The former is a trainable Keras embedding initialized in
    the usual way. The latter initializes all ``embed_steps`` rows from fixed
    frequencies and remains fixed unless ``embed_trainable=True``. Spatial and
    interpolation modes produce rank-three/four tables and are therefore not
    valid weights for this rank-two lookup layer.

    When ``embed_freq_dim`` is supplied, the class defaults to a
    one-hidden-layer projection with ratio ``1`` and output width ``dim``.
    Explicit ``mlp_ratio`` or ``mlp_output_dim`` values override those defaults.

    Args:
        **kwargs (Any): :class:`BaseEmbedding` constructor arguments. ``dim`` and
            positive ``embed_steps`` are required. Set
            ``pos_embed_type="new_weight"`` for learned labels, or
            ``pos_embed_type="1d_sincos"`` for timestep-style initialization.
            ``embed_freq_dim`` selects the raw table width; ``embed_trainable``
            controls only non-new initialized tables. Standard Keras ``name``,
            ``dtype``, and ``trainable`` options are also accepted.

    Inputs:
        An integer ``tf.Tensor`` of any shape. Every value must be in
        ``[0, embed_steps)``.

    Outputs:
        A floating tensor with the input shape followed by the embedding or MLP
        output width, normally ``[..., dim]``.

    Serialization:
        ``from_config(get_config())`` is supported; inherited normalization
        width is reconstructed from ``dim``.

    Attributes:
        embed (tf.keras.layers.Embedding): Discrete condition lookup table.
        embed_mlp (tf.keras.Sequential | None): Optional projection of lookup values.
        output_dim (int): Raw or projected output width appended to the input index shape.
    """

    def __init__(
        self, 
        **kwargs: Any
    ) -> None:
        """Create the lookup table and optional frequency projection MLP.

        Args:
            **kwargs (Any): Typed :class:`BaseEmbedding` and Keras options.
                ``dim`` and positive ``embed_steps`` are required; supported
                table modes are ``"new_weight"`` and ``"1d_sincos"``.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: embed_steps is None, the mode is not new_weight/1d_sincos,
                or Keras rejects lookup or projection dimensions.
        """

        super().__init__(**kwargs)
        self._save_init_args(locals())

        # Condition lookup requires a finite vocabulary size.
        if self.embed_steps is None:
            raise ValueError("ConditionEmbedding requires positive embed_steps.")
        # Condition IDs support learned or fixed one-dimensional lookup tables.
        if self.pos_embed_type not in ("new_weight", "1d_sincos"):
            raise ValueError(
                "ConditionEmbedding supports new_weight or 1d_sincos only."
            )

        self.mlp_ratio = 1 if self.mlp_ratio is None and self.embed_freq_dim is not None \
                        else self.mlp_ratio
        self.mlp_output_dim = self.dim if self.mlp_output_dim is None \
                            and self.embed_freq_dim is not None \
                            else self.mlp_output_dim

        self.embed = self._create_embedding_layer()
        self.embed_mlp = self._create_mlp(
            self.embed_dim
        )

    def call(
        self, 
        x: tf.Tensor, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Look up and optionally project discrete conditions.

        Args:
            x (tf.Tensor): Integer TensorFlow tensor with values in
                ``[0, self.embed_steps)``. For diffusion batches it is commonly
                shaped ``[batch]``.
            training (bool | tf.Tensor | None): Optional Keras training flag forwarded to the lookup and
                projection layers. No stochastic operation is introduced here.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor: with floating compute dtype and shape
            ``x.shape + (output_dim,)``. ``output_dim`` is the raw
            ``embed_dim`` when no MLP exists and otherwise ``mlp_output_dim``.

        Raises:
            ValueError: A known input/lookup/projection shape is incompatible.
            tf.errors.InvalidArgumentError: An index lies outside the embedding
                table's accepted index range.

        Notes:
            Child weights may be built on first use. If an inherited MLP has
            dropout configured, training controls that child's random draws.
        """

        x = self.embed(
            x, 
            training=training
        )
        x = self.embed_mlp(
            x, 
            training=training
        ) if self.embed_mlp is not None else x

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = ConditionEmbedding(dim=4, embed_steps=3)
    output = layer(tf.constant([0, 2], dtype=tf.int32))
    print(output.shape)
