"""Selection, merging, normalization, and projection of saved features.

FeatureHandler selects stored activations by Python indices, appends optional
secondary features, and combines them by concatenation or addition. Shared
normalization and MLP factories can transform the merged tensor for skip
connections; an empty selection produces None.
"""

import tensorflow as tf

from typing import Any, Sequence, get_args

from diffusion.layers.embedding import MergeType
from diffusion.layers.base_layer import BaseLayer


class FeatureHandler(BaseLayer):
    """Select and combine intermediate feature tensors.

    Transformer builders use this layer for skip connections and feature
    aggregation. ``ids`` indexes the ordered feature list using ordinary
    Python list rules: ``0`` is the first feature, ``-1`` the most recent,
    ordering is preserved, and repeated IDs repeat a feature. Additional
    tensors from ``second_list`` are appended after the selected features.

    Args:
        ids (list[int] | None): Default list of integer feature indices. ``None`` defers the
            choice to :meth:`call`; in that case every call must pass ``ids``.
            An empty list plus an empty ``second_list`` returns ``None``.
            Defaults to ``None``.
        connect_axis (int): Feature-concatenation axis; only ``-1`` is supported.
            All dimensions other than the last axis must match.
            Defaults to ``-1``.
        connect_type (MergeType): ``"concat"`` concatenates selected tensors;
            ``"add"`` sums them and therefore requires broadcast-compatible
            shapes.
            Defaults to ``'concat'``.
        grid_size (int | None): Optional square token-grid side produced by the merge. This
            is metadata for downstream spatial-shape inference and does not
            alter feature selection or merging.
            Defaults to ``None``.
        **kwargs (Any): :class:`BaseLayer` options. Useful keys include
            ``use_layer_norm``, ``ln_dim``, ``ln_mlp_ratio``,
            ``ln_no_adaptation``, ``mlp_ratio``, ``mlp_activation_func``, and
            ``mlp_output_dim``, followed by standard Keras layer options.
            ``ln_dim`` is required only when normalization or an output MLP is
            enabled. In those cases it must match the merged last-axis width;
            adaptive normalization also requires ``cond`` at call time.

    Inputs:
        A sequence of same-rank tensors, normally each shaped
        ``[batch, tokens, channels]``. Optional secondary tensors follow the
        same merge-compatibility rules.

    Outputs:
        The merged floating ``tf.Tensor``, optionally normalized/projected, or
        ``None`` when no tensors were selected.

    Attributes:
        layer_norm (AdaLNZero | None): Optional normalizer applied after merging.
        mlp (tf.keras.Sequential | None): Optional projection of merged features.
        output_dim (int | None): Resolved projected width or configured input width.
        grid_size (int | None): Optional spatial-grid metadata; does not alter computation.
    """

    def __init__(
        self, 
        ids: list[int] | None = None, 
        connect_axis: int = -1, 
        connect_type: MergeType = "concat", 
        grid_size: int | None = None, 
        **kwargs: Any
    ) -> None:
        """Initialize feature-selection and post-merge processing options.

        Args:
            ids (list[int] | None): Default feature indices, or ``None`` to
                require call-specific indices.
                Defaults to ``None``.
            connect_axis (int): Concatenation axis; only ``-1`` is supported.
                Defaults to ``-1``.
            connect_type (MergeType): Either ``"concat"`` or ``"add"``.
                Defaults to ``'concat'``.
            grid_size (int | None): Optional output spatial-grid metadata. Defaults to ``None``, leaving
                shape metadata unspecified; no tensor transformation depends on it.
            **kwargs (Any): Typed :class:`BaseLayer` and Keras options.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: connect_axis is not -1, connect_type is not add/concat,
                projected output lacks ln_dim, or adaptive normalization lacks its width.
        """

        super().__init__(**kwargs)
        self._save_init_args(locals())
        self._check_fh_assertions(locals())

        self.layer_norm = self._create_layer_norm(
            return_gate=False
        )
        self.mlp = self._create_mlp(
            self.ln_dim
        )

    def _check_fh_assertions(self, local_vars: dict[str, Any]) -> None:
        """Validate merge mode and projection dimensions.

        Args:
            local_vars (dict[str, Any]): Constructor-local mapping containing
                ``connect_type``.

        Returns:
            None: Invalid modes or a projected MLP without ``ln_dim`` raise
            ``ValueError``.

        Raises:
            ValueError: connect_axis is not -1, connect_type is unsupported, or
                mlp_output_dim is set without ln_dim.
            KeyError: local_vars omits the required connect_type entry.
        """

        # Reject axes outside the supported last-axis feature connections.
        if self.connect_axis != -1:
            raise ValueError("Only connect_axis == -1 is supported.")

        # Restrict feature merging to concatenation or addition.
        if local_vars["connect_type"] not in get_args(MergeType):
            raise ValueError(
                f"connect_type must be one of {get_args(MergeType)}."
            )

        # A configured projection requires a known merged input width.
        if self.mlp_output_dim is not None:
            # Reject projection setup when that merged width is missing.
            if self.ln_dim is None:
                raise ValueError(
                    "ln_dim cannot be None when mlp_output_dim is not None."
                )

    def call(
        self, 
        features_list: Sequence[tf.Tensor], 
        second_list: Sequence[tf.Tensor] | None = None, 
        ids: list[int] | None = None, 
        cond: tf.Tensor | None = None, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor | None:
        """Select, merge, and optionally transform feature tensors.

        Args:
            features_list (Sequence[tf.Tensor]): Indexable feature sequence.
            second_list (Sequence[tf.Tensor] | None): Optional tensors appended to the selected
                primary features. ``None`` means no secondary features.
                Defaults to ``None``.
            ids (list[int] | None): Call-specific feature indices. Defaults to ``None``, inheriting
                self.ids; if both are None, raise ValueError. Negative and repeated indices follow Python
                list semantics.
            cond (tf.Tensor | None): Condition shaped [batch, condition_dim]. Defaults to ``None``, valid
                with disabled/plain normalization; adaptive normalization requires a compatible condition.
            training (bool | tf.Tensor | None): Optional Keras training flag.
                Defaults to ``None``. Keras resolves the surrounding call context; this flag is
                forwarded to child layers.

        Returns:
            tf.Tensor | None:. Concatenation preserves tensor dtype and
            changes only ``connect_axis``; addition follows TensorFlow
            broadcasting. A configured MLP changes the last dimension to
            ``mlp_output_dim``.

        Raises:
            ValueError: Neither call nor constructor provides ids, or known selected
                feature shapes cannot be concatenated/normalized/projected.
            IndexError: A selected index is outside features_list.
            tf.errors.InvalidArgumentError: Dynamic feature dimensions disagree along
                nonconcatenated axes or cannot broadcast for addition.

        Notes:
            Features are floating [B, T, D_i] or other compatible same-rank
            tensors. Empty primary and secondary selections return None before
            normalization. Without child transformations the tensor dtype is
            preserved; configured layers use their compute policy. No list or
            source tensor is modified; child dropout follows training.
        """

        # Use no secondary features when the caller omits the secondary list.
        second_list = [] if second_list is None else second_list
        # Inherit constructor feature indices unless the call supplies its own selection.
        ids = self.ids if ids is None else ids

        # Require call-time IDs when selection was deferred at construction.
        if ids is None:
            raise ValueError("ids must be supplied either at construction or call time.")

        # Return no feature when both primary and secondary selections are empty.
        if len(ids) == 0 and len(second_list) == 0:
            return None

        selected_features = [
            features_list[id_] for id_ in ids
        ] + list(second_list)

        # Concatenate selected features along the configured axis.
        if self.connect_type == "concat":
            x = tf.concat(
                selected_features, 
                axis=self.connect_axis
            )
        # Otherwise combine the selected features by elementwise addition.
        else:
            x = sum(selected_features)

        # Use configured normalization; otherwise preserve incoming features and any
        # identity gate.
        x = self.layer_norm(
            (x, cond), 
            training=training
        ) if self.layer_norm is not None else x
        # Apply the final feature projection only when an MLP is configured.
        x = self.mlp(
            x, 
            training=training
        ) if self.mlp is not None else x

        return x


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    layer = FeatureHandler()
    output = layer([tf.ones((1, 2, 4))], ids=[0])
    print(output.shape)
