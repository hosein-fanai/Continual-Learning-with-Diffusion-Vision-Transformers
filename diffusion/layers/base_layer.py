"""Shared factories for condition-aware normalization and feed-forward layers.

BaseLayer stores shared normalization and MLP settings and creates policy-aware
AdaLNZero or dense projection sublayers for token processors. Optional overrides
resolve against instance defaults, and disabled factories return None to denote
an identity path.
"""

from tensorflow.keras import layers, models

from typing import Any

from common.argument_saver import ArgumentSaverLayer
from common.runtime import derive_seed

from diffusion.layers.adaptive_layer_normalization_zero import AdaLNZero


class BaseLayer(ArgumentSaverLayer):
    """Base class for configurable diffusion token-processing layers.

    ``BaseLayer`` centralizes construction of :class:`AdaLNZero` and the small
    dense networks used throughout the transformer, embedding, and token
    manipulation layers. Its direct call preserves Keras 2's identity behavior;
    concrete token processors override it.

    Args:
        use_layer_norm (bool): Whether :meth:`_create_layer_norm` creates an adaptive
            normalization layer. If false, the factory returns ``None``.
            Defaults to ``False``.
        ln_dim (int | None): Default normalized feature width. It is required when layer
            normalization is enabled unless ``ln_no_adaptation=True``.
            Defaults to ``None``.
        ln_mlp_ratio (float | None): Optional hidden-width ratio for the conditioning MLP in
            each adaptive normalization layer. ``None`` uses only Swish and a
            final projection.
            Defaults to ``None``.
        ln_no_adaptation (bool): Make created normalizers ordinary non-affine layer
            normalization layers and ignore their condition input.
            Defaults to ``False``.
        mlp_ratio (float | None): Optional hidden-width ratio for :meth:`_create_mlp`. ``None``
            produces a single output projection when ``mlp_output_dim`` is set.
            Defaults to ``None``.
        mlp_activation_func (str): Keras activation name or callable for the optional
            hidden dense layer, for example ``"swish"``, ``"gelu"``, or
            ``"relu"``.
            Defaults to ``'swish'``.
        mlp_output_dim (int | None): Default output width. ``None`` disables the MLP and
            makes the factory represent an identity operation.
            Defaults to ``None``.
        **kwargs (Any): Standard ``tf.keras.layers.Layer`` options such as ``name``,
            ``dtype``, and ``trainable``.

    Attributes:
        prev_output_dim (int | None): Input width recorded by the latest MLP factory call.
        output_dim (int | None): Effective output width recorded by that call.

    Inputs:
        No direct tensor input; subclasses call the protected layer factories.

    Outputs:
        No direct tensor output. Factories return ``AdaLNZero``, Keras
        ``Sequential``, or ``None`` as documented on each method.
    """

    def __init__(
        self, 
        use_layer_norm: bool = False, 
        ln_dim: int | None = None, 
        ln_mlp_ratio: float | None = None, 
        ln_no_adaptation: bool = False, 
        mlp_ratio: float | None = None, 
        mlp_activation_func: str = "swish", 
        mlp_output_dim: int | None = None, 
        **kwargs: Any
    ) -> None:
        """Store shared layer configuration and validate normalization use.

        Args:
            use_layer_norm (bool): Whether normalization factories create
                :class:`AdaLNZero` layers.
                Defaults to ``False``.
            ln_dim (int | None): Normalized feature width. Defaults to ``None``, valid when normalization is
                disabled or plain normalization infers width; adaptive normalization requires an explicit
                width.
            ln_mlp_ratio (float | None): Conditioning hidden-width ratio. Defaults to ``None``, using Swish
                followed directly by the modulation projection.
            ln_no_adaptation (bool): Whether created normalizers ignore their
                condition input.
                Defaults to ``False``.
            mlp_ratio (float | None): Feed-forward hidden-width ratio. Defaults to ``None``, omitting the
                hidden layer while retaining any requested final projection.
            mlp_activation_func (str): Keras hidden-layer activation name.
                Defaults to ``'swish'``.
            mlp_output_dim (int | None): Feed-forward output width. Defaults to ``None``, so the factory
                returns None for an identity transformation.
            **kwargs (Any): Standard Keras layer options.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: Adaptive normalization is enabled without ln_dim, or Keras
                rejects an unsupported base-layer option.
        """

        super().__init__(**kwargs)
        self._check_assertions(locals())
        self._save_init_args(locals())

    def call(self, inputs: Any) -> Any:
        """Return the supplied tensor structure without applying a transform.

        Args:
            inputs (Any): Tensor or nested tensor structure accepted by Keras.
                The direct method preserves its dtype, shape, and identity;
                Keras may apply the layer's dtype policy before invoking it.

        Returns:
            outputs (Any): The unchanged ``inputs`` object. Subclasses override
                this method to implement their configured transformations.

        Raises:
            None: This identity implementation performs no validation.
        """

        return inputs

    def _check_assertions(self, local_vars: dict[str, Any]) -> None:
        """Validate base constructor arguments.

        Args:
            local_vars (dict[str, Any]): Constructor-local mapping containing
                at least
                ``use_layer_norm``, ``ln_no_adaptation``, and ``ln_dim``.

        Returns:
            None: Valid settings return normally.

        Raises:
            ValueError: If adaptive normalization is requested without a feature width.
        """

        # Adaptive normalization needs an explicitly configured feature width.
        if local_vars["use_layer_norm"] and not local_vars["ln_no_adaptation"]:
            # Reject a missing width before constructing the modulation layers.
            if local_vars["ln_dim"] is None:
                raise ValueError(
                    "ln_dim cannot be None when use_layer_norm is true."
                )

    def _create_layer_norm(
        self, 
        dim: int | None = None, 
        gate_dim: int | None = None, 
        mlp_ratio: float | None = None, 
        return_gate: bool = True, 
        no_adaptation: bool | None = None, 
        use_layer_norm: bool | None = None, 
        name: str | None = None 
    ) -> AdaLNZero | None:
        """Create a configured adaptive normalizer or return ``None``.

        Args:
            dim (int | None): Normalized channel width. ``None`` uses
                ``self.ln_dim``.
                Defaults to ``None``.
            gate_dim (int | None): Gate width. ``None`` uses ``self.ln_dim``; callers that
                override ``dim`` and need a matching gate should pass it too.
                Defaults to ``None``.
            mlp_ratio (float | None): Conditioning hidden-width ratio. ``None`` uses
                ``self.ln_mlp_ratio``. A supplied zero also falls back to the
                instance ratio because the factory resolves it with boolean or.
                Defaults to ``None``.
            return_gate (bool): Whether the normalizer also returns a residual gate.
                Defaults to ``True``.
            no_adaptation (bool | None): Plain-normalization override. Defaults to ``None``, inheriting
                self.ln_no_adaptation; True ignores conditions and uses scalar-one gates.
            use_layer_norm (bool | None): Whether to construct a normalizer. Defaults to ``None``,
                inheriting self.use_layer_norm; False returns None.
            name (str | None): Optional Keras name; ``None`` derives one from this layer.
                Defaults to ``None``.

        Returns:
            AdaLNZero | None: A new layer using this layer's dtype policy and
                resolved feature/gate widths. It consumes ``(features, condition)``;
            ``None`` tells the caller to leave features unchanged.

        Raises:
            ValueError: The resolved adaptive normalizer has no feature width,
                or its Dense/normalization configuration is rejected by Keras.
        """

        dim = self.ln_dim if dim is None else dim
        gate_dim = self.ln_dim if gate_dim is None else gate_dim
        mlp_ratio = None if mlp_ratio is None and self.ln_mlp_ratio is None \
                    else mlp_ratio or self.ln_mlp_ratio
        no_adaptation = self.ln_no_adaptation if no_adaptation is None else no_adaptation
        use_layer_norm = self.use_layer_norm if use_layer_norm is None else use_layer_norm
        name = f"{self.name}__layer_norm" if name is None else name

        layer_norm = AdaLNZero(
            dim=dim, 
            gate_dim=gate_dim, 
            mlp_ratio=mlp_ratio, 
            return_gate=return_gate, 
            no_adaptation=no_adaptation, 
            dtype=self.dtype_policy, 
            name=name
        ) if use_layer_norm else None

        return layer_norm

    def _create_mlp(
        self, 
        prev_output_dim: int | None, 
        mlp_ratio: float | None = None, 
        mlp_activation_func: str | None = None, 
        mlp_output_dim: int | None = None, 
        dropout_rate: float = 0., 
        dropout_seed: int | None = None
    ) -> models.Sequential | None:
        """Create an optional dense projection network.

        Args:
            prev_output_dim (int | None): Positive input width. ``None`` is
                permitted only when no output projection is configured.
            mlp_ratio (float | None): Hidden-width ratio. Defaults to ``None``, inheriting self.mlp_ratio;
                if both are None, only the final projection is created. A resolved ratio gives
                int(prev_output_dim * ratio) hidden units.
            mlp_activation_func (str | None): Hidden-layer activation. Defaults to ``None``, inheriting
                self.mlp_activation_func; unused when the resolved hidden ratio is None.
            mlp_output_dim (int | None): Final projection width. Defaults to ``None``, inheriting
                self.mlp_output_dim; the MLP is disabled only if the resolved instance/call width is None.
            dropout_rate (float): Caller-supplied probability in ``[0, 1)`` for
                dropout after the hidden activation and final projection. Defaults
                to zero, which creates no dropout layers. Native Keras layers
                retain their own validation when instantiated.
            dropout_seed (int | None): Base seed for independent hidden/output
                dropout streams. Defaults to ``None``; derive_seed passes an
                unspecified seed to each constructed Keras Dropout.

        Returns:
            tf.keras.Sequential | None: A new projection using this layer's
                dtype policy, mapping floating inputs [..., prev_output_dim] to
                [..., mlp_output_dim]. A configured ratio produces
            ``Dense(hidden, activation) -> Dense(output)``; a ``None`` ratio
            produces one ``Dense(output)``; a ``None`` output width returns
            ``None``. The factory also records ``prev_output_dim`` and the
            effective ``output_dim`` on this object. A positive dropout rate
            appends dropout after each dense layer's activation.

        Raises:
            ValueError: An output projection is requested with prev_output_dim=None,
                or Keras rejects the resolved Dense units, activation or dropout value.
        """

        mlp_ratio = self.mlp_ratio if mlp_ratio is None else mlp_ratio
        mlp_activation_func = self.mlp_activation_func if mlp_activation_func is None \
                            else mlp_activation_func
        mlp_output_dim = self.mlp_output_dim if mlp_output_dim is None else mlp_output_dim

        # An absent input width is valid only when no projection is requested.
        if prev_output_dim is None:
            # Reject a projection whose input feature width is unknown.
            if mlp_output_dim is not None:
                raise ValueError(
                    "prev_output_dim is required when mlp_output_dim is set."
                )

            self.prev_output_dim = None
            self.output_dim = None

            return None

        self.prev_output_dim = prev_output_dim
        # Build the requested output projection when an output width is set.
        if mlp_output_dim is not None:
            self.output_dim = mlp_output_dim
            mlp = models.Sequential(name=f"{self.name}__mlp")

            # Add a hidden dense layer when a hidden-width ratio is configured.
            if mlp_ratio is not None:
                mlp.add(layers.Dense(
                    int(prev_output_dim * mlp_ratio), 
                    activation=mlp_activation_func, 
                    dtype=self.dtype_policy, 
                    name=f"{mlp.name}__first_layer"
                ))
                # Regularize hidden activations only when explicitly enabled.
                if dropout_rate > 0.:
                    mlp.add(layers.Dropout(
                        dropout_rate, 
                        seed=derive_seed(dropout_seed, "hidden"), 
                        dtype=self.dtype_policy, 
                        name=f"{mlp.name}__hidden_dropout"
                    ))

            mlp.add(layers.Dense(
                mlp_output_dim, 
                dtype=self.dtype_policy, 
                name=f"{mlp.name}__final_layer"
            ))
            # Apply output dropout before the caller's condition gate and residual.
            if dropout_rate > 0.:
                mlp.add(layers.Dropout(
                    dropout_rate, 
                    seed=derive_seed(dropout_seed, "output"), 
                    dtype=self.dtype_policy, 
                    name=f"{mlp.name}__output_dropout"
                ))
        # Otherwise expose an identity transformation with unchanged width.
        else:
            self.output_dim = prev_output_dim
            mlp = None

        return mlp


# Demonstrate the default layer settings on a small synthetic input.
if __name__ == "__main__":
    import tensorflow as tf


    layer = BaseLayer()
    output = layer(tf.ones((1, 2, 4)))
    print(output.shape)
