"""Dense variational autoencoder with optional class conditioning and replay.

VariationalAutoencoder builds dense Gaussian encoder/decoder models for flat
features, optionally conditioned on one-hot class labels. Training combines the
compiled reconstruction objective with beta-weighted KL; generation samples the
standard-normal prior for continual replay. Import registers serialization names,
and the executable self-tests cover mathematics, weighting, and orchestration.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import metrics, layers, models, optimizers

import numpy as np

from inspect import signature
from operator import index

from types import GeneratorType
from collections.abc import Callable, Iterator, Mapping, Sequence

from common.dataloader import get_dataset
from common.gradients import apply_policy_gradients
from common.keras_compat import compute_compiled_loss
from common.keras_registry import register_canonical_keras_serializable
from common.model_builder import get_callbacks
from common.runtime import derive_seed
from common.random import SeedStream
from common.callbacks.decoder_accuracy import DecoderAccuracy


def _integer_count(value: int, name: str, minimum: int = 0) -> int:
    """Validate a count without truncating fractions or accepting booleans.

    Args:
        value (int): Python or NumPy integer count to normalize.
        name (str): Parameter name included in a validation error.
        minimum (int): Inclusive lower bound; zero permits an empty result.
            Defaults to ``0``.

    Returns:
        count (int): The unchanged count represented as a Python integer.

    Raises:
        ValueError: If ``value`` is not an integer, is a boolean, or is below
            ``minimum``. Floating values are rejected even when integral.
    """

    try:
        count = index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from error
    # Reject Boolean pseudo-counts and values below the permitted minimum.
    if isinstance(value, (bool, np.bool_)) or count < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return count


@register_canonical_keras_serializable(package="continual_learning")
class _GaussianSampling(layers.Layer):
    """Keep TensorFlow reparameterization inside a serializable layer call."""

    def __init__(self, seed: int | None = None, **kwargs: object) -> None:
        """Create the serializable Gaussian layer and its advancing random stream.

        Args:
            seed (int | None): Reproducible base seed, or ``None`` for a fresh
                stream initialized from the process's random state.
                Defaults to ``None``.
            **kwargs (object): Standard Keras layer options, including dtype.

        Returns:
            result (None): Initializes the layer in place.

        Raises:
            ValueError: If the seed or Keras layer options are invalid.
        """

        super().__init__(**kwargs)
        self.seed = seed
        self.seed_stream = SeedStream(seed=seed, name=f"{self.name}__random_stream")

    def reset_seed(self, seed: int) -> None:
        """Restart the advancing, checkpointed stream at a task boundary.

        Args:
            seed (int): Base seed used for the next reparameterization draw.

        Returns:
            result (None): Resets the stored seed and counter in place.

        Raises:
            ValueError: If the random stream cannot accept ``seed``.
        """

        self.seed = int(seed)
        self.seed_stream.reset_seed(self.seed)

    def call(self, inputs: Sequence[tf.Tensor]) -> tf.Tensor:
        """Draw one Gaussian latent tensor while advancing the saved counter.

        Args:
            inputs (Sequence[tf.Tensor]): Floating mean and log-variance
                tensors with matching ``[batch, latent_dim]`` shapes.

        Returns:
            z (tf.Tensor): Reparameterized samples with the mean's shape and
                compute dtype. Exponentiation uses the policy variable dtype.

        Raises:
            TypeError: If ``inputs`` does not contain exactly two tensors.
            tf.errors.InvalidArgumentError: If tensor shapes are incompatible.
        """

        return VariationalAutoencoder.compute_z(
            seed=self.seed_stream.next_seed(), 
            dtype=self.dtype_policy.variable_dtype, 
            *inputs
        )

    def get_config(self) -> dict[str, object]:
        """Include the sampling seed alongside standard Keras layer settings.

        Returns:
            config (dict[str, object]): Constructor configuration. Random
                counters are weights and are saved separately from this mapping.

        Raises:
            None: Standard Keras layer settings and the Python seed are copied;
                no tensor evaluation or random draw occurs.
        """

        return {**super().get_config(), "seed": self.seed}


@register_canonical_keras_serializable(package="continual_learning")
class VariationalAutoencoder(models.Model):
    """Encode dense samples into a Gaussian latent space and reconstruct them.

    The model is designed for flat feature vectors rather than image tensors.
    In unconditional mode it maps ``x`` directly through the encoder and
    decoder.  In conditional mode both networks concatenate a one-hot class
    vector to their input, so calls and training data use ``(x, y)`` pairs.
    Training minimizes reconstruction loss plus ``beta * KL``.

    Attributes:
        latent_dim (int): Width of ``z_mean``, ``z_log_var``, and sampled ``z``;
            initialized from ``latent_dim``.
            Defaults to ``8``.
        beta (float): KL-divergence multiplier initialized from ``beta``.
            Defaults to ``0.25``.
        conditioned (bool): Whether one-hot labels condition both networks.
            Defaults to ``False``.
        class_num (int | None): One-hot label width in conditional mode;
            otherwise ``None``.
            Defaults to ``None``.
        encoder (tf.keras.Model): Maps ``x`` or ``(x, y)`` to
            ``(z_mean, z_log_var, z)``.
        decoder (tf.keras.Model): Maps ``z`` or ``(z, y)`` to reconstructed
            vectors.
        seen_classes (list[int]): Unique class IDs observed by :meth:`train`;
            initialized empty and used by :meth:`sample` when classes are not
            specified.
        total_loss_tracker (tf.keras.metrics.Mean): Running total-loss mean,
            initialized with value/count zero.
        kl_loss_tracker (tf.keras.metrics.Mean): Running KL-loss mean,
            initialized with value/count zero.
        recon_loss_tracker (tf.keras.metrics.Mean): Running reconstruction-loss
            mean, initialized with value/count zero.
    """

    def __init__(
        self: VariationalAutoencoder, 
        data_dim: int = 2048, 
        latent_dim: int = 8, 
        hiddens_dims: Sequence[int] = tuple([16]), 
        hiddens_kwargs: Mapping[str, object] | None = None, 
        last_activation: str | Callable | None = "tanh", 
        beta: float = 0.25, 
        conditioned: bool = False, 
        class_num: int | None = None, 
        compile: bool = True, 
        compile_args: Mapping[str, object] | None = None, 
        seen_classes: Sequence[int] | None = None, 
        seed: int | None = None, 
        **kwargs: object
    ) -> None:
        """Build the encoder, decoder, metric state, and optional optimizer.

        Dense layers inherit this model's Keras dtype policy. Their floating
        outputs use the compute dtype, while latent exponential/KL calculations
        and local loss trackers use the variable dtype. Construction allocates
        weights and a checkpointed random stream; no input data is normalized.

        Args:
            data_dim (int): Positive feature width for input and reconstruction;
                the expected sample shape is ``[batch, data_dim]``.
                Defaults to ``2048``.
            latent_dim (int): Positive number of Gaussian latent features.
                Defaults to ``8``.
            hiddens_dims (Sequence[int]): Encoder hidden widths in forward
                order.  The decoder uses the reverse order.  ``()`` creates
                direct latent/output projections with no hidden block.
                Defaults to ``(16,)``.
            hiddens_kwargs (Mapping[str, object] | None): Per-hidden-block options actv, use_batch_norm, and
                kernel_init accepted by _dense_layer. Defaults to ``None``, using actv="selu",
                use_batch_norm=True, and kernel_init="he_normal". An empty mapping has the same effect;
                units comes from hiddens_dims and cannot be overridden.
            last_activation (str | Callable | None): Keras activation for the
                final reconstruction.  Use ``"tanh"`` for data scaled to
                ``[-1, 1]``, ``"sigmoid"`` for ``[0, 1]``, or ``None``/
                ``"linear"`` for unbounded features.
                Defaults to ``'tanh'``.
            beta (float): Caller-supplied KL-loss multiplier applied directly to
                the latent regularization term.
                Defaults to ``0.25``.
            conditioned (bool): Require one-hot labels and concatenate them to
                encoder/decoder inputs when true.
                Defaults to ``False``.
            class_num (int | None): Positive one-hot width when conditioned.
                It must be ``None`` when ``conditioned=False`` and non-``None``
                when ``conditioned=True``.
                Defaults to ``None``.
            compile (bool): Whether to call ``Model.compile`` during
                construction.  False leaves compilation to the caller.
                Defaults to ``True``.
            compile_args (Mapping[str, object] | None): Keras compile overrides. Defaults to ``None``, using
                a fresh Nadam(learning_rate=0.1) and loss="mean_squared_error". Empty mappings
                preserve these defaults; compile=False leaves the model uncompiled regardless of this
                mapping.
            seen_classes (Sequence[int] | None): Previously observed conditional
                class IDs restored with model configuration. None starts empty.
                Defaults to ``None``.
            seed (int | None): Optional experiment seed for the VAE's explicit
                reparameterization operation and default generation/training
                streams. Continual task-level reseeding restarts its advancing,
                checkpointed reparameterization stream.
                Defaults to ``None``.
                None leaves component operation/initializer seeds unspecified; global
                TensorFlow RNG state can still affect draws.
            **kwargs (object): Standard ``tf.keras.Model`` constructor options,
                such as ``name``, ``trainable``, and ``dtype``.

        Returns:
            None.

        Raises:
            ValueError: If conditioning settings are inconsistent, widths are not
                positive integers, seen_classes contains unsupported original IDs,
                or Keras rejects the activation, initializer, dtype policy, or
                compilation configuration; or seed cannot be parsed as an integer
                in [0,2**32).
            TypeError: If hidden/compile mappings are malformed, hidden-block
                options are unsupported, seed has an unsupported conversion type,
                or a forwarded Keras option is invalid.
        """

        dynamic = kwargs.pop("dynamic", False)
        super().__init__(**kwargs)
        # Retain legacy configuration metadata without passing a removed Keras argument.
        self._legacy_dynamic = bool(dynamic)

        conditioned = bool(conditioned)
        compile = bool(compile)
        # Keep class metadata consistent with the conditioning mode.
        if (conditioned and class_num is None) \
        or (not conditioned and class_num is not None):
            raise ValueError(
                "When conditioned is True, class_num cannot be None, and when "
                "conditioned is False, class_num needs to be None."
            )
        data_dim = _integer_count(data_dim, "data_dim", minimum=1)
        latent_dim = _integer_count(latent_dim, "latent_dim", minimum=1)
        hiddens_dims = tuple(
            _integer_count(hidden_dim, "hidden dimension", minimum=1)
            for hidden_dim in hiddens_dims
        )
        # Normalize conditional class width while preserving the unconditional None
        # sentinel.
        class_num = _integer_count(class_num, "class_num", minimum=1) \
            if class_num is not None else None

        hiddens_kwargs = dict(hiddens_kwargs or {})
        allowed_hidden_kwargs = {
            "actv", "use_batch_norm", "kernel_init"
        }
        unknown_hidden_kwargs = set(hiddens_kwargs) - allowed_hidden_kwargs
        # Validate the public hidden-block mapping even when no hidden layer is
        # requested; otherwise an empty architecture silently accepts typos.
        if unknown_hidden_kwargs:
            raise TypeError(
                "Unsupported hiddens_kwargs: "
                f"{sorted(unknown_hidden_kwargs)}."
            )
        # Normalize NumPy boolean scalars into a stable Python config value.
        if "use_batch_norm" in hiddens_kwargs:
            hiddens_kwargs["use_batch_norm"] = bool(
                hiddens_kwargs["use_batch_norm"]
            )


        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.hiddens_dims = hiddens_dims
        # Constructor callables/configuration are metadata, not additional
        # checkpoint dependencies beyond the layers built from them below.
        self.hiddens_kwargs = self._no_dependency(dict(hiddens_kwargs))
        self.last_activation = self._no_dependency(last_activation)
        self.beta = beta
        self.conditioned = conditioned
        self.class_num = class_num
        # Keep the checkpointed reparameterization stream independent from
        # dataset shuffling and callback generation. Task-level reseeding
        # resets its deterministic sequence at each recovery boundary.
        self.reparameterization_seed = derive_seed(
            seed, 
            "vae", 
            "reparameterization"
        )
        # Keep an omitted component seed unseeded; otherwise normalize it to a Python
        # integer.
        self.seed = None if seed is None else int(seed)

        self.encoder = self._build_encoder(data_dim, latent_dim, hiddens_dims, 
                                        hiddens_kwargs, class_num)
        self.decoder = self._build_decoder(data_dim, latent_dim, hiddens_dims[::-1], 
                                        hiddens_kwargs, class_num, last_activation)

        restored_classes = [] if seen_classes is None else list(seen_classes)
        # Retained replay metadata must describe valid integer IDs of this conditional model.
        if (restored_classes and not conditioned) or any(
            isinstance(class_id, (bool, np.bool_))
            or not isinstance(class_id, (int, np.integer))
            or not 0 <= int(class_id) < class_num
            for class_id in restored_classes
        ):
            raise ValueError("seen_classes must contain valid conditional integer class IDs.")
        self.seen_classes = sorted(set(int(class_id) for class_id in restored_classes))

        stable_dtype = self.dtype_policy.variable_dtype
        self.total_loss_tracker = metrics.Mean(
            dtype=stable_dtype, 
            name="total_loss"
        )
        self.kl_loss_tracker = metrics.Mean(
            dtype=stable_dtype, 
            name="kl_loss"
        )
        self.recon_loss_tracker = metrics.Mean(
            dtype=stable_dtype, 
            name="recon_loss"
        )

        compile_args_default = {
            "optimizer": optimizers.Nadam(learning_rate=0.1), 
            "loss": "mean_squared_error"
        }
        compile_args = {**compile_args_default, **(compile_args or {})}

        # Compile immediately when requested by the caller.
        if compile:
            self.compile(**compile_args)

    @property
    def dynamic(self) -> bool:
        """Return the retained constructor flag without changing execution.

        Returns:
            dynamic (bool): Legacy configuration metadata; Keras 3 execution
                is controlled by its ordinary compile and call settings.

        Raises:
            None: Reading initialized model metadata adds no validation or state changes.
        """

        return self._legacy_dynamic

    @staticmethod
    def _serialize_activation(
        activation: str | Callable | None
    ) -> object:
        """Serialize one activation while preserving simple public values.

        String identifiers and None pass through unchanged. Other inputs produce
        Keras serialization metadata, normally a string or dictionary; no tensor
        dtype applies and the activation is not evaluated.

        Args:
            activation (str | Callable | None): Constructor activation value.

        Returns:
            object: JSON-compatible Keras activation configuration.

        Raises:
            TypeError: If Keras cannot serialize a supplied callable activation.
            ValueError: If the activation object cannot be represented by Keras.
        """

        # Strings (including the special hidden-block ``prelu`` spelling) and
        # None are already stable constructor values.
        if activation is None or isinstance(activation, str):
            return activation
        return tf.keras.activations.serialize(activation)

    @staticmethod
    def _deserialize_activation(config: object) -> object:
        """Restore an activation serialized by :meth:`_serialize_activation`.

        String identifiers and None pass through unchanged; structured metadata
        is resolved to a callable activation. This performs no numeric evaluation.

        Args:
            config (object): Serialized activation configuration.

        Returns:
            object: Activation value accepted by Keras Dense/Activation.

        Raises:
            TypeError: If a structured custom activation cannot be reconstructed.
            ValueError: If Keras cannot resolve the serialized activation.
        """

        # Preserve already-stable public activation spellings unchanged.
        if config is None or isinstance(config, str):
            return config
        return tf.keras.activations.deserialize(config)

    def get_config(self: VariationalAutoencoder) -> dict[str, object]:
        """Return a complete, architecture-preserving Keras configuration.

        The mapping records policy and seed settings but does not contain learned
        weights, optimizer slots, metric accumulators, or the random-stream counter.
        Mutating the returned top-level mapping does not modify this model.

        Compilation state is intentionally excluded from architecture config;
        Keras serializes it separately for full-model formats. Direct
        ``from_config`` and ``clone_model`` reconstruction therefore produce an
        uncompiled model with the same encoder/decoder topology.

        Returns:
            dict[str, object]: Standard model state and every constructor value
            required to recreate the VAE architecture.

        Raises:
            TypeError: If a custom activation/initializer cannot be serialized.
            ValueError: If Keras cannot resolve a configured activation or initializer.
        """

        config = super().get_config()
        # TensorFlow 2.10 can omit these fields for subclassed models.
        config.setdefault("name", self.name)
        config.setdefault("trainable", self.trainable)
        config.setdefault("dtype", self.dtype_policy.name)
        config.setdefault("dynamic", self.dynamic)

        hidden_kwargs = dict(self.hiddens_kwargs)
        # Encode an optional callable activation for Keras reconstruction.
        if "actv" in hidden_kwargs:
            hidden_kwargs["actv"] = self._serialize_activation(
                hidden_kwargs["actv"]
            )
        # Encode an optional initializer through Keras' registered format.
        if "kernel_init" in hidden_kwargs:
            hidden_kwargs["kernel_init"] = tf.keras.initializers.serialize(
                tf.keras.initializers.get(hidden_kwargs["kernel_init"])
            )

        config.update({
            "data_dim": self.data_dim, 
            "latent_dim": self.latent_dim, 
            "hiddens_dims": list(self.hiddens_dims), 
            "hiddens_kwargs": hidden_kwargs, 
            "last_activation": self._serialize_activation(
                self.last_activation
            ), 
            "beta": float(self.beta), 
            "conditioned": self.conditioned, 
            "class_num": self.class_num, 
            "compile": False, 
            "compile_args": None, 
            "seed": self.seed, 
            "seen_classes": list(self.seen_classes)
        })

        return config

    @classmethod
    def _deserialize_constructor_config(
        cls: type[VariationalAutoencoder], 
        config: Mapping[str, object]
    ) -> dict[str, object]:
        """Normalize serialized activation/initializer values for construction.

        Args:
            config (Mapping[str, object]): Output of :meth:`get_config`.

        Returns:
            dict[str, object]: Independent keyword mapping accepted by
            :meth:`__init__`.

        Raises:
            TypeError: If config or hiddens_kwargs cannot form a mapping, or a
                custom Keras activation/initializer cannot be reconstructed.
            ValueError: If a serialized activation or initializer is not recognized.
        """

        restored = dict(config)
        hidden_kwargs = dict(restored.get("hiddens_kwargs") or {})
        # Restore an encoded hidden activation before constructor dispatch.
        if "actv" in hidden_kwargs:
            hidden_kwargs["actv"] = cls._deserialize_activation(
                hidden_kwargs["actv"]
            )
        # Restore an encoded initializer while retaining stable string names.
        if "kernel_init" in hidden_kwargs:
            initializer_config = hidden_kwargs["kernel_init"]
            # Keep a named initializer unchanged; deserialize a structured initializer
            # configuration.
            hidden_kwargs["kernel_init"] = (
                initializer_config
                if isinstance(initializer_config, str)
                else tf.keras.initializers.deserialize(initializer_config)
            )
        restored["hiddens_kwargs"] = hidden_kwargs
        # Restore the output activation when the serialized field is present.
        if "last_activation" in restored:
            restored["last_activation"] = cls._deserialize_activation(
                restored["last_activation"]
            )

        return restored

    @classmethod
    def from_config(
        cls: type[VariationalAutoencoder], 
        config: Mapping[str, object]
    ) -> VariationalAutoencoder:
        """Recreate a VAE from its complete architecture configuration.

        Args:
            config (Mapping[str, object]): Output of :meth:`get_config`.

        Returns:
            VariationalAutoencoder: Independent architecture with fresh weights and state.
            A get_config() mapping requests an uncompiled clone; an explicitly
            supplied compile=True is honored.

        Raises:
            TypeError: If configuration mappings or constructor keywords are invalid,
                or a custom Keras object cannot be deserialized.
            ValueError: If the restored widths, conditioning settings, seed, dtype
                policy, activation, or initializer are invalid.
        """

        return cls(**cls._deserialize_constructor_config(config))

    def _dense_layer(
        self: VariationalAutoencoder, 
        units: int, 
        actv: str | Callable = "selu", 
        use_batch_norm: bool = True, 
        kernel_init: object = "he_normal"
    ) -> tf.keras.Sequential:
        """Create one dense activation/normalization block.

        All layers use self.dtype_policy: floating inputs/outputs use its compute
        dtype, and trainable/statistical variables use its variable dtype. A new
        initializer object is created for each Dense layer so hidden blocks do not
        share a mutable initializer instance.

        Args:
            units (int): Positive output feature width.
            actv (str | Callable): Keras activation.  ``"prelu"`` creates a
                trainable ``PReLU`` layer; other values use ``Activation`` when
                batch normalization is enabled or the Dense activation itself
                when it is disabled.
                Defaults to ``'selu'``.
            use_batch_norm (bool): Append ``BatchNormalization`` and omit the
                Dense bias when true.  The implemented order is Dense,
                activation, then batch normalization.
                Defaults to ``True``.
            kernel_init (str | tf.keras.initializers.Initializer): Dense kernel
                initializer accepted by Keras.
                Defaults to ``'he_normal'``.

        Returns:
            tf.keras.Sequential: An unbuilt block mapping ``[..., input_dim]``
            to ``[..., units]``.

        Raises:
            TypeError: If initializer serialization or forwarded layer options
                cannot be interpreted by Keras.
            ValueError: If Keras rejects units, the activation, or the initializer.
        """

        dlayer = models.Sequential()
        # Give every Dense layer an independent initializer instance. Keras
        # 2.10 otherwise repeats draws when one deserialized unseeded
        # initializer object is reused across encoder and decoder blocks.
        dense_initializer = tf.keras.initializers.deserialize(
            tf.keras.initializers.serialize(
                tf.keras.initializers.get(kernel_init)
            )
        )

        # Fuse activation into Dense only when no separate batch-normalized or PReLU
        # activation is needed.
        dlayer.add(layers.Dense(
            units, 
            activation=actv if not(use_batch_norm or actv == "prelu") else "linear", 
            kernel_initializer=dense_initializer, 
            use_bias=not use_batch_norm, 
            dtype=self.dtype_policy
        ))
        # Add an ordinary activation after Dense only for batch-normalized, non-PReLU
        # blocks.
        dlayer.add(
            layers.Activation(actv, dtype=self.dtype_policy)
        ) if (use_batch_norm and actv != "prelu") else None
        # Use a trainable PReLU layer only for the special prelu activation mode.
        dlayer.add(
            layers.PReLU(dtype=self.dtype_policy)
        ) if actv == "prelu" else None
        # Append batch normalization only when the hidden block requests it.
        dlayer.add(
            layers.BatchNormalization(dtype=self.dtype_policy)
        ) if use_batch_norm else None

        return dlayer

    def _build_encoder(
        self: VariationalAutoencoder, 
        input_dim: int, 
        latent_dim: int, 
        hiddens_dims: Sequence[int], 
        hiddens_kwargs: Mapping[str, object] | None = None, 
        class_num: int | None = None
    ) -> tf.keras.Model:
        """Build the functional Gaussian encoder.

        Numeric feature and one-hot label inputs are cast to self.compute_dtype.
        The mean, log variance and sampled latent outputs use that dtype; the
        sampling layer evaluates its exponential in the policy variable dtype.
        No data is encoded until the returned model is called.

        Args:
            input_dim (int): Width of each flat input sample.
            latent_dim (int): Width of each latent statistic/sample.
            hiddens_dims (Sequence[int]): Hidden block widths in encoder order.
            hiddens_kwargs (Mapping[str, object] | None): Per-block actv, use_batch_norm, and kernel_init
                options. Defaults to ``None``, using _dense_layer defaults for every hidden width.
            class_num (int | None): One-hot label width. Defaults to ``None``, valid only for an
                unconditional encoder; conditional mode needs a positive width.

        Returns:
            tf.keras.Model: A model accepting ``x`` shaped
            ``[batch, input_dim]`` or ``(x, y)`` with ``y`` shaped
            ``[batch, class_num]``.  It returns three tensors, each shaped
            ``[batch, latent_dim]``: mean, log variance, and sampled latent.

        Raises:
            TypeError: If hiddens_kwargs contains an unsupported block option or
                cannot be converted into a mapping.
            ValueError: If Keras rejects input/latent widths, conditional geometry,
                activation, initializer, or a hidden-layer configuration.
        """

        hiddens_kwargs = dict(hiddens_kwargs or {})
        x_inputs = layers.Input(
            shape=tuple([input_dim]), 
            dtype=self.compute_dtype, 
            name="x_input"
        )

        # Concatenate one-hot labels into a conditional encoder input.
        if self.conditioned:
            y_inputs = layers.Input(
                shape=tuple([class_num]), 
                dtype=self.compute_dtype, 
                name="y_input"
            )
            x = layers.Concatenate(dtype=self.dtype_policy)([x_inputs, y_inputs])
            inputs = [x_inputs, y_inputs]
        # Use only data features for an unconditional encoder.
        else:
            x = x_inputs
            inputs = x_inputs

        for hidden_dim in hiddens_dims:
            x = self._dense_layer(hidden_dim, **hiddens_kwargs)(x)

        z_mean = layers.Dense(
            latent_dim, 
            dtype=self.dtype_policy, 
            name="z_mean"
        )(x)
        z_log_var = layers.Dense(
            latent_dim, 
            dtype=self.dtype_policy, 
            name="z_log_var"
        )(x)
        z = _GaussianSampling(
            seed=self.reparameterization_seed, 
            dtype=self.dtype_policy, 
            name="z_sample"
        )([z_mean, z_log_var])

        encoder = models.Model(
            inputs, 
            [z_mean, z_log_var, z], 
            name="encoder"
        )

        return encoder

    def _build_decoder(
        self: VariationalAutoencoder, 
        output_dim: int, 
        latent_dim: int, 
        hiddens_dims: Sequence[int], 
        hiddens_kwargs: Mapping[str, object], 
        class_num: int | None, 
        last_activation: str | Callable | None
    ) -> tf.keras.Model:
        """Build the functional reconstruction decoder.

        Latent inputs, conditional one-hot labels [batch, class_num], and decoder
        outputs use self.compute_dtype. The output range is determined solely by
        last_activation; this builder adds no pixel scaling or clipping.

        Args:
            output_dim (int): Reconstructed vector width.
            latent_dim (int): Input latent-vector width.
            hiddens_dims (Sequence[int]): Hidden widths in decoder order,
                normally the reversed encoder widths.
            hiddens_kwargs (Mapping[str, object]): Per-block keys accepted by
                :meth:`_dense_layer`.
            class_num (int | None): One-hot label width in conditional mode.
            last_activation (str | Callable | None): Final Dense activation.

        Returns:
            tf.keras.Model: A model accepting ``z`` shaped
            ``[batch, latent_dim]`` or conditional ``(z, y)`` and returning a
            tensor shaped ``[batch, output_dim]``.

        Raises:
            TypeError: If hidden-block keyword options cannot be interpreted.
            ValueError: If Keras rejects latent/output/conditional widths, activation,
                initializer, or a hidden-layer configuration.
        """

        z_inputs = layers.Input(
            shape=tuple([latent_dim]), 
            dtype=self.compute_dtype, 
            name="z_input"
        )

        # Concatenate one-hot labels into a conditional decoder input.
        if self.conditioned:
            y_inputs = layers.Input(
                shape=tuple([class_num]), 
                dtype=self.compute_dtype, 
                name="y_input"
            )
            z = layers.Concatenate(dtype=self.dtype_policy)([z_inputs, y_inputs])
            inputs = [z_inputs, y_inputs]
        # Decode directly from latent samples in unconditional mode.
        else:
            z = z_inputs
            inputs = z_inputs

        for hidden_dim in hiddens_dims:
            z = self._dense_layer(hidden_dim, **hiddens_kwargs)(z)

        outputs = layers.Dense(
            output_dim, 
            activation=last_activation, 
            dtype=self.dtype_policy
        )(z)

        decoder = models.Model(
            inputs, 
            outputs, 
            name="decoder"
        )

        return decoder

    @staticmethod
    def compute_z(
        z_mean: tf.Tensor, 
        z_log_var: tf.Tensor, 
        seed: int | tf.Tensor | None = None, 
        dtype: tf.dtypes.DType | str | None = None
    ) -> tf.Tensor:
        """Sample a Gaussian latent tensor using reparameterization.

        Computes mean + exp(0.5 * log_variance) * epsilon in a selected stable
        floating dtype, then casts the result back to the original mean dtype.
        The tensor-seed path is stateless: the same seed and shape reproduce the
        same epsilon. Python integer seeds and None use TensorFlow's stateful
        normal operation; repeated calls can advance process RNG state.

        Args:
            z_mean (tf.Tensor): Floating Gaussian means [batch, latent_dim].
            z_log_var (tf.Tensor): Floating log variances broadcast-compatible
                with z_mean; normally the same [batch, latent_dim] shape.
            seed (int | tf.Tensor | None): Stateful operation seed, or an int32/
                int64 tensor [2] for a stateless draw. Defaults to None, leaving
                the operation seed unset. Any tensor selects the stateless path.
            dtype (tf.dtypes.DType | str | None): Floating calculation dtype.
                Defaults to None, retaining z_mean.dtype. Mixed-precision callers
                pass their policy's variable dtype for exponential arithmetic.

        Returns:
            tf.Tensor: Reparameterized values in z_mean.dtype, with the
                broadcast result shape (normally [batch, latent_dim]). No
                clipping or explicit nonfinite-value validation is applied.

        Raises:
            TypeError: If dtype or an input/seed dtype is unsupported by the
                selected TensorFlow operation.
            ValueError: If statically known tensor or stateless seed shapes
                are invalid.
            tf.errors.InvalidArgumentError: If runtime shapes cannot broadcast,
                or a tensor seed is not an integer vector of length two.
        """

        output_dtype = z_mean.dtype
        stable_dtype = tf.as_dtype(dtype or output_dtype)
        stable_mean = tf.cast(z_mean, stable_dtype)
        stable_log_var = tf.cast(z_log_var, stable_dtype)
        random_normal = tf.random.stateless_normal if tf.is_tensor(seed) \
                        else tf.random.normal

        epsilon = random_normal(
            shape=tf.shape(stable_mean), 
            seed=seed, 
            dtype=stable_dtype
        )
        z = stable_mean + tf.exp(0.5 * stable_log_var) * epsilon

        return tf.cast(z, output_dtype)

    @staticmethod
    def compute_kl(
        z_mean: tf.Tensor | Sequence[tuple[tf.Tensor, tf.Tensor]], 
        z_log_var: tf.Tensor | None = None, 
        sample_weight: tf.Tensor | None = None, 
        dtype: tf.dtypes.DType | str | None = None
    ) -> tf.Tensor:
        """Compute weighted KL divergence from one or more Gaussian latents.

        This helper casts to the selected floating dtype but does not separately
        validate nonnegative/finitely valued weights. Public fit/evaluate paths
        validate weights before invoking it. Nonfinite latent statistics can yield
        nonfinite KL values rather than a project-level validation exception.

        Args:
            z_mean (tf.Tensor | Sequence[tuple[tf.Tensor, tf.Tensor]]): One
                rank-two mean tensor, or an ordered sequence of
                ``(mean, log_variance)`` pairs for multiple latent sites.
            z_log_var (tf.Tensor | None): Log variances matching a single mean tensor. Defaults to ``None``,
                so z_mean must instead be an iterable of (mean, log_variance) pairs; an empty iterable
                returns zero.
            sample_weight (tf.Tensor | None): Nonnegative row weights shaped [batch] or flattenable [batch,
                1]. Defaults to ``None``, averaging row KL values uniformly. Supplied weights divide their
                weighted sum by total weight; an all-zero vector returns zero.
            dtype (tf.dtypes.DType | str | None): Stable calculation/output dtype. Defaults to ``None``,
                using the first latent mean dtype or Keras floatx for an empty site sequence.

        Returns:
            tf.Tensor: Scalar floating tensor. Divergence is summed over every
            latent dimension and site, then averaged across batch rows.
            An empty sequence returns zero.

        Notes:
            Each site contributes -0.5 * sum(1 + log_variance - mean**2 -
            exp(log_variance)) per row, the analytic KL from its diagonal Gaussian to
            a standard normal prior. Sites must share batch size; widths may differ.

        Raises:
            TypeError: If dtype is invalid or the latent collection cannot be iterated.
            ValueError: If a latent site does not unpack into a mean/log-variance pair
                or TensorFlow detects incompatible static shapes.
            tf.errors.InvalidArgumentError: If latent sites disagree in batch shape
                or row weights cannot broadcast to the per-row KL values.
        """

        z_vals_list = tuple(z_mean) if z_log_var is None else tuple([(z_mean, z_log_var)])
        stable_dtype = tf.as_dtype(
            dtype or (
                z_vals_list[0][0].dtype
                if z_vals_list else tf.keras.backend.floatx()
            )
        )

        # An empty collection of latent sites contributes zero KL.
        if not z_vals_list:
            return tf.constant(0., dtype=stable_dtype)

        kl_rows = tf.add_n([
            -0.5 * tf.reduce_sum(
                1. + tf.cast(log_var, stable_dtype)
                - tf.square(tf.cast(mean, stable_dtype))
                - tf.exp(tf.cast(log_var, stable_dtype)), 
                axis=-1
            )
            for mean, log_var in z_vals_list
        ])

        # Use the ordinary batch mean when no sample weighting is requested.
        if sample_weight is None:
            return tf.reduce_mean(kl_rows)

        sample_weight = tf.cast(
            tf.reshape(sample_weight, tuple([-1])), 
            stable_dtype
        )

        return tf.math.divide_no_nan(
            tf.reduce_sum(kl_rows * sample_weight), 
            tf.reduce_sum(sample_weight)
        )

    def _relative_row_weights(
        self: VariationalAutoencoder, 
        sample_weight: tf.Tensor | None, 
        x: tf.Tensor
    ) -> tf.Tensor | None:
        """Normalize finite nonnegative row weights to preserve all loss coefficients.

        The default Keras reconstruction loss divides by batch size, while KL
        and classifier losses divide by total weight. Mean-one weights make
        these objectives use the same weighted empirical distribution. An
        all-zero mask remains zero; regularization losses retain Keras semantics.

        Args:
            sample_weight (tf.Tensor | None): Scalar or one weight per row;
                ``None`` preserves the unweighted loss.
            x (tf.Tensor): Batch whose first dimension determines row count.

        Returns:
            weights (tf.Tensor | None): Variable-dtype vector with mean one,
                zeros for an all-zero mask, or ``None`` when weights are omitted.

        Raises:
            tf.errors.InvalidArgumentError: If weights are nonfinite, negative,
                or cannot broadcast to the batch length in ordinary execution.
        """

        # An omitted weight preserves the compiled objective's ordinary reduction.
        if sample_weight is None:
            return None
        weights = tf.broadcast_to(
            tf.reshape(tf.cast(sample_weight, self.dtype_policy.variable_dtype), tuple([-1])), 
            tf.shape(x)[:1]
        )
        tf.debugging.assert_all_finite(weights, "Sample weights must be finite.")
        tf.debugging.assert_non_negative(weights, "Sample weights must be nonnegative.")
        scaled = tf.math.divide_no_nan(weights, tf.reduce_max(weights))
        return tf.math.divide_no_nan(scaled, tf.reduce_mean(scaled))

    def _checked_sample_weights(
        self, sample_weight: tf.Tensor | np.ndarray | Sequence[float] | None
    ) -> tf.Tensor | None:
        """Validate weights before they enter an XLA-compiled training step.

        Args:
            sample_weight (tf.Tensor | np.ndarray | Sequence[float] | None):
                Numeric weights, or ``None`` for an unweighted batch.

        Returns:
            weights (tf.Tensor | None): Identity tensor preserving the input
                shape and dtype, or ``None``. Checks use the variable dtype.

        Raises:
            tf.errors.InvalidArgumentError: If a weight is nonfinite or negative.
        """

        # An omitted sample-weight argument leaves the default reduction unchanged.
        if sample_weight is None:
            return None
        weights = tf.cast(sample_weight, self.dtype_policy.variable_dtype)
        with tf.control_dependencies([
            tf.debugging.assert_all_finite(weights, "Sample weights must be finite."), 
            tf.debugging.assert_non_negative(weights, "Sample weights must be nonnegative.")
        ]):
            return tf.identity(sample_weight)

    def _checked_weight_data(self, data: object) -> object:
        """Keep dataset weight checks in the input pipeline, outside XLA.

        Args:
            data (object): Keras data, including datasets, Python generators,
                and ``(x, y, sample_weight)`` batches.

        Returns:
            checked_data (object): The original data or a lazy dataset/generator
                with equivalent batches and checks on third-component weights.

        Raises:
            tf.errors.InvalidArgumentError: If supplied weights are nonfinite
                or negative; lazy inputs raise when the batch is consumed.
        """

        # Validate weights lazily on re-iterable dataset inputs.
        if isinstance(data, tf.data.Dataset):
            # Only three-element dataset batches carry explicit sample weights.
            if isinstance(data.element_spec, tuple) and len(data.element_spec) == 3:
                def check_batch(
                    x: object, y: object, sample_weight: tf.Tensor
                ) -> tuple[object, object, tf.Tensor | None]:
                    """Return an unchanged input/target pair and validated weights.

                    Args:
                        x (object): Dataset input structure.
                        y (object): Dataset target structure.
                        sample_weight (tf.Tensor): Numeric batch weights.

                    Returns:
                        batch (tuple): Input, target, and same-dtype weights.

                    Raises:
                        tf.errors.InvalidArgumentError: If weights are invalid.
                    """

                    return x, y, self._checked_sample_weights(sample_weight)
                return data.map(check_batch)
        # Wrap Python generators so each yielded batch is checked before model execution.
        elif isinstance(data, GeneratorType):
            def checked_batches() -> Iterator[object]:
                """Yield the source generator's batches with validated weights.

                Yields:
                    batch (object): The original batch structure and dtypes.

                Raises:
                    tf.errors.InvalidArgumentError: If a batch has invalid weights.
                """

                for batch in data:
                    yield self._checked_weight_data(batch)
            return checked_batches()
        # Validate the third element of an explicit feature-label-weight tuple.
        elif isinstance(data, (tuple, list)) and len(data) == 3:
            self._checked_sample_weights(data[2])
        return data

    def _call_with_checked_weights(
        self, method: Callable[..., object], args: tuple[object, ...], 
        kwargs: Mapping[str, object]
    ) -> object:
        """Bind a public Keras call and validate explicit and lazy input weights.

        Args:
            method (Callable[..., object]): Bound Keras training/evaluation method.
            args (tuple[object, ...]): Positional arguments for that method.
            kwargs (Mapping[str, object]): Keyword arguments, including optional
                sample/class weights and validation data.

        Returns:
            result (object): The delegated method's unmodified result.

        Raises:
            TypeError: If argument binding does not match the Keras signature.
            tf.errors.InvalidArgumentError: If an explicit or consumed lazy
                batch contains nonfinite or negative weights.
        """

        bound = signature(method).bind(*args, **kwargs)
        arguments = bound.arguments
        self._checked_sample_weights(arguments.get("sample_weight"))
        class_weight = arguments.get("class_weight")
        # Class-level weights obey the same finite, nonnegative contract.
        if class_weight is not None:
            self._checked_sample_weights(list(class_weight.values()))
        # Wrap streamed training inputs before Keras builds compiled batch functions.
        if "x" in arguments and isinstance(arguments["x"], (tf.data.Dataset, GeneratorType)):
            arguments["x"] = self._checked_weight_data(arguments["x"])
        # Validation inputs need the same checks as training inputs.
        if "validation_data" in arguments:
            arguments["validation_data"] = self._checked_weight_data(arguments["validation_data"])
        return method(*bound.args, **bound.kwargs)

    def fit(self, *args: object, **kwargs: object) -> tf.keras.callbacks.History:
        """Fit the VAE through Keras after validating explicit and streamed weights.

        The method binds the installed Model.fit signature, checks explicit sample
        and class weights, and wraps supported dataset/generator batches and
        validation data so consumed weights are checked before compiled execution.
        Conditional fitting takes numeric feature rows [N,data_dim] and one-hot
        labels [N,class_num]; unconditional fitting ignores any supplied labels.
        For datasets/generators, elements contain (x,y) or (x,y,sample_weight).
        Inputs are not rescaled: their intended reconstruction range must match
        the decoder activation. Keras casts floating forward inputs to the model
        compute dtype; local loss calculations and trackers use the variable dtype.

        Args:
            *args (object): Positional Model.fit arguments, beginning with x and y.
                x accepts numeric arrays/tensors or supported Keras data adapters;
                conditional labels are supplied in y or the data-adapter elements.
                The inherited x/y defaults are None.
            **kwargs (object): Unchanged Keras fit options. In the supported Keras
                environment, epochs defaults to 1, initial_epoch to 0, shuffle to
                True, verbose to "auto", validation_split to 0.0, and
                validation_freq to 1. batch_size, callbacks, validation_data,
                class_weight, sample_weight, steps_per_epoch, validation_steps,
                and validation_batch_size default to None. Keras resolves an
                omitted batch size for arrays and uses streamed batch sizes as-is.
                Weights must be finite and nonnegative; row weights are normalized
                to mean one by the VAE step. A zero-total-weight batch contributes
                no weighted reconstruction or KL term. Remaining adapter,
                callback, and compilation behavior follows Model.fit.

        Returns:
            tf.keras.callbacks.History: Keras epoch history with loss, kl_loss,
            recon_loss, configured metric entries, and validation counterparts when
            evaluated. Values are logged numeric scalars. Fitting updates trainable
            weights, optimizer slots, metric state, and the latent random stream;
            it does not replace this object with a new model.

        Raises:
            TypeError: If arguments do not bind to Model.fit or an adapter rejects
                an input type.
            ValueError: If Keras rejects data shapes, conditioning labels,
                compilation settings, or incompatible fit options.
            tf.errors.InvalidArgumentError: If explicit/consumed weights are
                nonfinite or negative, cannot broadcast to rows, or a dynamic
                input/loss shape is incompatible.
        """

        return self._call_with_checked_weights(super().fit, args, kwargs)

    def evaluate(self, *args: object, **kwargs: object) -> object:
        """Evaluate reconstruction and KL objectives through the Keras data loop.

        Numeric feature rows have shape [N,data_dim]; a conditional model also
        requires one-hot labels [N,class_num]. A supported dataset/generator can
        supply (x,y) or (x,y,sample_weight) batches. No feature scaling is added.
        Forward tensors use the model compute dtype and local loss/metric
        accumulators use the variable dtype. Weight checks run before each
        consumed supported batch enters compiled evaluation.

        Args:
            *args (object): Positional Model.evaluate arguments, beginning with x
                and y; both inherited defaults are None. Unconditional evaluation
                ignores labels.
            **kwargs (object): Keras evaluation options. batch_size, sample_weight,
                steps, and callbacks default to None; verbose defaults to "auto"
                and return_dict to False. Array batch sizing and metric reset
                behavior follow Model.evaluate. Sample weights must be finite,
                nonnegative, and broadcastable to rows; the step normalizes them
                to mean one.

        Returns:
            float | list[float] | dict[str, float]: Keras metric results, returned
            without further conversion. return_dict=True selects named loss,
            kl_loss, recon_loss, and configured metric results. Evaluation changes
            metric state and advances the latent random stream; weights and
            optimizer slots are not trained. Configured metrics may use their own
            numeric result types.

        Raises:
            TypeError: If arguments do not bind to Model.evaluate or an adapter
                rejects an input type.
            ValueError: If Keras rejects input shapes, conditional labels,
                compilation, or evaluation settings.
            tf.errors.InvalidArgumentError: If supplied weights are nonfinite,
                negative, or cannot broadcast to rows, or a dynamic model/loss
                shape is incompatible.
        """

        return self._call_with_checked_weights(super().evaluate, args, kwargs)

    def train_on_batch(self, *args: object, **kwargs: object) -> object:
        """Train one batch through Keras with explicit weight validation.

        Numeric x has shape [N,data_dim]; conditional models require one-hot y
        with shape [N,class_num], while unconditional models ignore y. No input
        scaling is applied. Forward tensors use the compute dtype; local losses
        and running trackers use the variable dtype. Row weights are normalized
        to mean one by the VAE step.
        One optimizer update changes trainable weights and optimizer slots; the
        latent random stream and running metrics also advance.

        Args:
            *args (object): Positional Model.train_on_batch arguments, beginning
                with the required numeric feature batch x.
            **kwargs (object): Unmodified Keras batch arguments. y, sample_weight, and class_weight default to None, and
                return_dict defaults to False. Keras rejects simultaneous
                sample_weight and class_weight. Effective row weights must be
                finite, nonnegative, and broadcastable to the batch.
                Metrics retain Keras's batch-call accumulation behavior; use
                reset_metrics() when independent batch reports are required.

        Returns:
            np.ndarray | list[np.ndarray] | dict[str, np.ndarray]: Keras batch
            results, returned unchanged. In the supported TensorFlow/Keras
            environment, each scalar metric is a zero-dimensional NumPy array.
            Local loss trackers retain the model variable dtype, and configured
            metrics retain their own result dtypes. return_dict=True selects names
            instead of the normal scalar/list metric ordering.

        Raises:
            TypeError: If arguments do not bind to Model.train_on_batch or
                Keras rejects a supplied input type.
            ValueError: If compilation, conditional labels, batch shapes, or Keras
                options are incompatible.
            tf.errors.InvalidArgumentError: If weights are nonfinite, negative, or
                cannot broadcast to rows, or a dynamic model/loss shape is invalid.
        """

        return self._call_with_checked_weights(super().train_on_batch, args, kwargs)

    def test_on_batch(self, *args: object, **kwargs: object) -> object:
        """Evaluate one batch through Keras with explicit weight validation.

        Numeric x has shape [N,data_dim]; conditional models require one-hot y
        with shape [N,class_num], while unconditional models ignore y. No input
        scaling is applied. Forward tensors use the compute dtype; local losses
        and running trackers use the variable dtype. Row weights are normalized
        to mean one by the VAE step.
        Weights and optimizer slots are not trained. Evaluation still advances
        the latent random stream and updates the running metrics.

        Args:
            *args (object): Positional Model.test_on_batch arguments, beginning
                with the required numeric feature batch x.
            **kwargs (object): Unmodified Keras batch arguments. y and sample_weight default to None; return_dict defaults
                to False. Sample weights must be finite, nonnegative, and
                broadcastable to the batch.
                Metrics retain Keras's batch-call accumulation behavior; use
                reset_metrics() when independent batch reports are required.

        Returns:
            np.ndarray | list[np.ndarray] | dict[str, np.ndarray]: Keras batch
            results, returned unchanged. In the supported TensorFlow/Keras
            environment, each scalar metric is a zero-dimensional NumPy array.
            Local loss trackers retain the model variable dtype, and configured
            metrics retain their own result dtypes. return_dict=True selects names
            instead of the normal scalar/list metric ordering.

        Raises:
            TypeError: If arguments do not bind to Model.test_on_batch or
                Keras rejects a supplied input type.
            ValueError: If compilation, conditional labels, batch shapes, or Keras
                options are incompatible.
            tf.errors.InvalidArgumentError: If weights are nonfinite, negative, or
                cannot broadcast to rows, or a dynamic model/loss shape is invalid.
        """

        return self._call_with_checked_weights(super().test_on_batch, args, kwargs)

    def _reconstruction_metric_container(self) -> object | None:
        """Locate the compiled reconstruction-metric container.

        Returns:
            container (object | None): Keras' compiled metric container, or
                ``None`` before metrics are configured. Loss trackers are excluded.

        Raises:
            None: The native Keras metric-container attribute is returned without
                building metrics or evaluating tensors.
        """

        # Native Keras exposes the compiled metric container through this attribute.
        if hasattr(self, "_compile_metrics"):
            return self._compile_metrics
        return self.compiled_metrics

    def _reconstruction_metrics(self) -> list[tf.keras.metrics.Metric]:
        """List the configured reconstruction metrics for Keras reset handling.

        Returns:
            metrics (list[tf.keras.metrics.Metric]): Built metric instances,
                or an empty list when no metric container is available.

        Raises:
            None: Initialized metric objects are returned without updating their
                values or adding validation.
        """

        container = self._reconstruction_metric_container()
        return [] if container is None else list(container.metrics)

    def _update_reconstruction_metrics(
        self, x: tf.Tensor, reconstruction: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> dict[str, tf.Tensor]:
        """Update reconstruction metrics without updating custom loss trackers.

        Args:
            x (tf.Tensor): Floating reconstruction targets ``[batch, data_dim]``.
            reconstruction (tf.Tensor): Predictions matching the target shape.
            sample_weight (tf.Tensor | None): Relative row weights, or ``None``
                for unweighted metric accumulation.
                Defaults to ``None``.

        Returns:
            results (dict[str, tf.Tensor]): Metric names mapped to scalar results
                in each metric's dtype; empty when no metrics are configured.

        Raises:
            ValueError: If a configured metric rejects the supplied tensors.
            tf.errors.InvalidArgumentError: If shapes are incompatible.
        """

        container = self._reconstruction_metric_container()
        # No configured reconstruction metrics produce an empty result mapping.
        if container is None:
            return {}
        container.update_state(x, reconstruction, sample_weight=sample_weight)
        # Native metric containers already return their complete named results.
        if hasattr(container, "result"):
            return container.result()
        return {metric.name: metric.result() for metric in container.metrics}

    @property
    def metrics(
        self: VariationalAutoencoder
    ) -> list[tf.keras.metrics.Metric]:
        """Expose loss trackers that Keras resets between epochs/evaluations.

        Returns:
            list[tf.keras.metrics.Metric]: Total, KL, and reconstruction
            trackers followed by any reconstruction metrics supplied to
            :meth:`compile`.

        Raises:
            None: Initialized metric objects are returned without updating their
                values or adding validation.
        """

        # Include compiled metrics once their container exists; otherwise expose only local
        # trackers.
        compiled_metrics = self._reconstruction_metrics()

        return [
            self.total_loss_tracker, 
            self.kl_loss_tracker, 
            self.recon_loss_tracker, 
            *compiled_metrics
        ]

    def call(
        self: VariationalAutoencoder, 
        inputs: tf.Tensor | tuple[tf.Tensor, tf.Tensor], 
        training: bool | tf.Tensor = False 
    ) -> tuple[tuple[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor]:
        """Encode, sample, and reconstruct a batch.

        Feature and one-hot inputs may use numeric dtypes accepted by Keras; the
        encoder casts them to self.compute_dtype. This method does not normalize
        feature values or validate that label rows sum to one.

        Args:
            inputs (tf.Tensor | tuple[tf.Tensor, tf.Tensor]): In unconditional
                mode, feature tensor ``x`` shaped ``[batch, data_dim]``.  In
                conditional mode, ``(x, y)`` where ``y`` is one-hot and shaped
                ``[batch, class_num]``.
            training (bool | tf.Tensor): Keras training flag forwarded to both
                submodels, affecting batch normalization.
                Defaults to ``False``.

        Returns:
            tuple[tuple[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor]:
            ``((z_mean, z_log_var, z), reconstruction)``.  Latent tensors have
            shape ``[batch, latent_dim]`` and reconstruction matches
            ``[batch, data_dim]``.

        Notes:
            Gaussian reparameterization remains stochastic in evaluation; training=False
            affects normalization, not latent sampling. Latents/reconstructions follow
            the submodels' compute dtype, with latent exponentiation in variable dtype.

        Raises:
            ValueError: If conditional inputs do not unpack into an (x, y) pair or
                Keras rejects feature/label widths and input structure.
            tf.errors.InvalidArgumentError: If input shapes are incompatible at runtime.
        """

        z_mean, z_log_var, z = self.encoder(inputs, training=training)

        # Reattach labels to latent samples for conditional decoding.
        if self.conditioned:
            _, y = inputs
            decoder_inputs = (z, y)
        # Decode only the latent sample in unconditional mode.
        else:
            decoder_inputs = z

        return ((z_mean, z_log_var, z), 
                self.decoder(decoder_inputs, training=training))

    def train_step(
        self: VariationalAutoencoder, 
        data: tf.Tensor | tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Run one optimizer step for reconstruction plus beta-weighted KL.

        Feature rows are numeric [batch, data_dim]; conditional labels are
        one-hot [batch, class_num]. Forward inputs use the compute dtype. Loss
        calculations and local scalar tracker results use the policy variable
        dtype; configured reconstruction metrics keep their own result dtypes.

        Args:
            data (tf.Tensor | tuple[tf.Tensor, tf.Tensor]): Unconditional
                feature batch (with optional ignored labels), or conditional
                ``(x, one_hot_y)`` as supplied by Keras ``fit``.

        Returns:
            dict[str, tf.Tensor]: Scalar running means under ``loss``,
            ``kl_loss``, and ``recon_loss``, plus configured reconstruction
            metrics.

        Notes:
            Keras (x, y, sample_weight) triples are also accepted; weights broadcast to
            rows and are normalized to mean one. Reconstruction follows the compiled
            loss reduction and KL divides by total weight, preserving beta when all
            weights are rescaled. Trackers average batch objectives using actual batch
            size, and reconstruction metrics receive row weights. Evaluation still
            samples latents and updates metric state; only train_step applies gradients
            and training-mode batch-normalization updates.

        Raises:
            ValueError: If no reconstruction loss was compiled, Keras cannot unpack
                the batch, or model/loss input structures are incompatible.
            tf.errors.InvalidArgumentError: If batch shapes or supplied row weights
                are incompatible, negative, or nonfinite.
            AttributeError: If this direct step is called before compilation installs
                the loss container or optimizer.
        """

        x, y, sample_weight = tf.keras.utils.unpack_x_y_sample_weight(data)
        # Pass labels into conditional reconstruction; unconditional reconstruction receives
        # only features.
        model_inputs = (x, y) if self.conditioned else x

        with tf.GradientTape() as tape:
            (z_mean, z_log_var, _), x_recon = self(
                model_inputs, training=True
            )

            stable_dtype = tf.as_dtype(self.dtype_policy.variable_dtype)
            # Use unweighted rows when no weights are supplied; otherwise broadcast weights
            # across the batch.
            row_sample_weight = self._relative_row_weights(sample_weight, x)
            # Compute reconstruction error before reduction in stable precision.
            recon_loss = compute_compiled_loss(
                self, 
                tf.cast(x, stable_dtype), 
                tf.cast(x_recon, stable_dtype), 
                sample_weight=row_sample_weight, 
                regularization_losses=self.losses
            )
            kl_loss = VariationalAutoencoder.compute_kl(
                z_mean, 
                z_log_var, 
                sample_weight=row_sample_weight, 
                dtype=stable_dtype
            )

            total_loss = recon_loss + tf.cast(self.beta, stable_dtype) * kl_loss

        apply_policy_gradients(
            tape, 
            self.optimizer, 
            total_loss, 
            self.trainable_weights
        )

        batch_weight = tf.cast(tf.shape(x)[0], stable_dtype)
        self.total_loss_tracker.update_state(
            total_loss, sample_weight=batch_weight
        )
        self.recon_loss_tracker.update_state(
            recon_loss, sample_weight=batch_weight
        )
        self.kl_loss_tracker.update_state(
            kl_loss, sample_weight=batch_weight
        )
        reconstruction_metrics = self._update_reconstruction_metrics(
            x, x_recon, sample_weight=row_sample_weight
        )

        results = {
            "loss": self.total_loss_tracker.result(), 
            "kl_loss": self.kl_loss_tracker.result(), 
            "recon_loss": self.recon_loss_tracker.result()
        }
        results.update(reconstruction_metrics)

        return results

    def test_step(
        self: VariationalAutoencoder, 
        data: tf.Tensor | tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Evaluate reconstruction and KL losses without updating weights.

        Forward tensors use the model's compute dtype. Reconstruction/KL math
        and the three local scalar tracker results use the variable dtype;
        configured reconstruction metrics retain their own result dtypes.

        Args:
            data (tf.Tensor | tuple[tf.Tensor, tf.Tensor]): Unconditional
                feature batch (with optional ignored labels), or conditional
                ``(x, one_hot_y)``.

        Returns:
            dict[str, tf.Tensor]: Scalar running means under ``loss``,
            ``kl_loss``, and ``recon_loss``, plus configured reconstruction
            metrics.

        Notes:
            Keras (x, y, sample_weight) triples are also accepted; weights broadcast to
            rows and are normalized to mean one. Reconstruction follows the compiled
            loss reduction and KL divides by total weight, preserving beta when all
            weights are rescaled. Trackers average batch objectives using actual batch
            size, and reconstruction metrics receive row weights. Evaluation still
            samples latents and updates metric state; only train_step applies gradients
            and training-mode batch-normalization updates.

        Raises:
            ValueError: If no reconstruction loss was compiled, Keras cannot unpack
                the batch, or model/loss input structures are incompatible.
            tf.errors.InvalidArgumentError: If batch shapes or supplied row weights
                are incompatible, negative, or nonfinite.
            AttributeError: If this direct step is called before a loss container has
                been installed by compilation.
        """

        x, y, sample_weight = tf.keras.utils.unpack_x_y_sample_weight(data)
        # Pass labels into conditional reconstruction; unconditional reconstruction receives
        # only features.
        model_inputs = (x, y) if self.conditioned else x
        (z_mean, z_log_var, _), x_recon = self(
            model_inputs, training=False
        )

        stable_dtype = tf.as_dtype(self.dtype_policy.variable_dtype)
        # Use unweighted rows when no weights are supplied; otherwise broadcast weights
        # across the batch.
        row_sample_weight = self._relative_row_weights(sample_weight, x)
        # Compute reconstruction error before reduction in stable precision.
        recon_loss = compute_compiled_loss(
            self, 
            tf.cast(x, stable_dtype), 
            tf.cast(x_recon, stable_dtype), 
            sample_weight=row_sample_weight, 
            regularization_losses=self.losses
        )
        kl_loss = VariationalAutoencoder.compute_kl(
            z_mean, 
            z_log_var, 
            sample_weight=row_sample_weight, 
            dtype=stable_dtype
        )

        total_loss = tf.cast(self.beta, stable_dtype) * kl_loss + recon_loss

        batch_weight = tf.cast(tf.shape(x)[0], stable_dtype)
        self.total_loss_tracker.update_state(total_loss, sample_weight=batch_weight)
        self.kl_loss_tracker.update_state(kl_loss, sample_weight=batch_weight)
        self.recon_loss_tracker.update_state(
            recon_loss, sample_weight=batch_weight
        )
        reconstruction_metrics = self._update_reconstruction_metrics(
            x, x_recon, sample_weight=row_sample_weight
        )

        results = {
            "loss": self.total_loss_tracker.result(), 
            "kl_loss": self.kl_loss_tracker.result(), 
            "recon_loss": self.recon_loss_tracker.result()
        }
        results.update(reconstruction_metrics)

        return results

    def sample(
        self: VariationalAutoencoder, 
        labels: Sequence[int] | None = None, 
        samples_per_label: int = 500, 
        onehot_y_output: bool = False, 
        seed: int | None = None
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray] | tuple[list, list]:
        """Decode random normal latents into synthetic replay samples.

        Args:
            labels (Sequence[int] | None): Conditional
                class IDs. ``None``
                uses ``seen_classes``; ``[]`` returns ``([], [])`` immediately.
                IDs should lie in ``[0, class_num)``.  In unconditional mode
                this argument is ignored.
                Defaults to ``None``.
            samples_per_label (int): Number of examples per class in
                conditional mode, or total examples in unconditional mode.
                Zero returns an empty batch. Fractions and booleans are invalid.
                Defaults to ``500``.
            onehot_y_output (bool): In conditional mode, return labels as
                one-hot rows in the policy's stable variable dtype when true,
                or NumPy integer IDs when false. Ignored in unconditional mode.
                Defaults to ``False``.
            seed (int | None): Latent sampling seed. Defaults to ``None``, inheriting self.seed; if both are
                None, use fresh stateful normal draws. A resolved seed selects repeatable stateless draws
                for fixed classes/count and current decoder weights.

        Returns:
            samples (numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray] |
                tuple[list, list]): Unconditional mode returns samples shaped
            ``[samples_per_label, data_dim]``.  Conditional mode returns
            ``(x, y)`` with ``len(labels) * samples_per_label`` rows, ordered
            in contiguous class groups.  With no conditional classes, both
            outputs are empty Python lists rather than arrays. Samples use the
            decoder's compute dtype; one-hot labels use the variable dtype and
            sparse labels are NumPy integer IDs.

        Raises:
            ValueError: If a count is not a nonnegative integer, or a conditional
                class ID is not an integer in [0,class_num), or the resolved seed cannot
                be parsed as an integer in [0,2**32).
            TypeError: If the seed or decoder inputs have unsupported types.
            tf.errors.InvalidArgumentError: If latent/condition shapes do not
                satisfy the decoder contract.
        """

        samples_per_label = _integer_count(samples_per_label, "samples_per_label")
        # Resolve the model seed only when the caller does not provide a
        # task/callback-specific stream.
        generation_seed = self.seed if seed is None else seed
        conditional_seed = derive_seed(
            generation_seed, 
            "vae", 
            "sample", 
            "conditional"
        )
        unconditional_seed = derive_seed(
            generation_seed, 
            "vae", 
            "sample", 
            "unconditional"
        )

        # Generate and label each requested class in conditional mode.
        if self.conditioned:
            # Default to classes observed during training.
            if labels is None:
                labels = self.seen_classes

            # Return an empty result when no class is available to generate.
            if len(labels) == 0:
                return [], []

            labels = [_integer_count(class_id, "class ID") for class_id in labels]
            # Integer normalization already excludes negative IDs; retain the
            # vocabulary bound so one_hot cannot silently produce an all-zero label.
            if any(class_id >= int(self.class_num) for class_id in labels):
                raise ValueError("Every class ID must lie in [0, class_num).")

            latent_shape = (samples_per_label * len(labels), self.latent_dim)
            stable_dtype = tf.as_dtype(self.dtype_policy.variable_dtype)
            # Draw fresh stateful conditional latents without a seed, or a repeatable
            # stateless batch with one.
            z = tf.random.normal(
                shape=latent_shape, 
                dtype=stable_dtype
            ) if conditional_seed is None else tf.random.stateless_normal(
                latent_shape, 
                seed=[conditional_seed, 0], 
                dtype=stable_dtype
            )
            y = tf.concat([
                tf.one_hot(
                    tf.cast([i]*samples_per_label, tf.int32), 
                    depth=self.class_num, 
                    dtype=stable_dtype
                ) 
            for i in labels], axis=0)
            x = self.decoder((z, y), training=False)

            x = x.numpy()
            y = y.numpy()

            # Convert generated labels to sparse IDs when requested.
            if not onehot_y_output:
                y = np.argmax(y, axis=-1)

            return x, y

        latent_shape = (samples_per_label, self.latent_dim)
        stable_dtype = tf.as_dtype(self.dtype_policy.variable_dtype)
        # Draw fresh stateful prior noise without a seed, or a repeatable stateless batch
        # with one.
        z = tf.random.normal(
            shape=latent_shape, 
            dtype=stable_dtype
        ) if unconditional_seed is None else tf.random.stateless_normal(
            latent_shape, 
            seed=[unconditional_seed, 0], 
            dtype=stable_dtype
        )
        x = self.decoder(z, training=False)

        x = x.numpy()
        
        return x

    def train(
        self: VariationalAutoencoder, 
        x: np.ndarray | tf.Tensor, 
        y: np.ndarray | tf.Tensor | None = None, 
        train_num: int = 10_000, 
        epochs: int = 10, 
        batch_size: int = 512, 
        shuffle_buffer: int = 10_000, 
        validation_data: (
            tf.data.Dataset
            | np.ndarray
            | tf.Tensor
            | tuple[np.ndarray | tf.Tensor, np.ndarray | tf.Tensor]
            | None
        ) = None, 
        callbacks_list: Sequence[tf.keras.callbacks.Callback] | None = None, 
        callbacks_monitor: str = "", 
        clf: models.Model | Callable | None = None, 
        steps_per_epoch: int | None = None, 
        verbose: bool | int = 1, 
        seed: int | None = None
    ) -> dict[str, list[float]]:
        """Fit the VAE and optionally monitor generated-sample accuracy.

        Numeric features are not rescaled. Model forward tensors use the compute
        dtype and local loss/metric calculations use the variable dtype; callbacks
        and configured metrics may use their own dtypes. The resulting history
        contains logged numeric values rather than image or latent tensors.

        Args:
            x (numpy.ndarray | tf.Tensor): Nonempty numeric features shaped
                ``[samples, data_dim]``. Forward computation uses the model's
                compute dtype. The helper does not normalize the features.
            y (numpy.ndarray | tf.Tensor | None): Leave at the default
                ``None`` for an unconditional VAE. A conditional VAE requires
                numeric one-hot rows shaped ``[samples, class_num]``.
                Classes present after resampling update ``seen_classes``.
            train_num (int): ``-1`` uses the input once
                without resampling.
                Any positive value samples exactly that many indices with
                replacement, so smaller values downsample and larger values
                oversample the supplied rows.
                Defaults to ``10000``.
            epochs (int): Positive maximum number of Keras training
                epochs.
                Defaults to ``10``.
            batch_size (int): Positive examples per
                ``tf.data.Dataset`` batch.
                Defaults to ``512``.
            shuffle_buffer (int): Nonnegative training shuffle
                capacity passed to :func:`common.dataloader.get_dataset`; ``0``
                disables shuffling.
                Defaults to ``10000``.
            validation_data (tf.data.Dataset | numpy.ndarray | tf.Tensor | tuple | None): Validation input.
                Defaults to ``None``, skipping validation. A tf.data.Dataset is reused; conditional (x_val,
                one_hot_y_val) tuples or unconditional x_val arrays are converted without shuffling. Tuple
                validation is rejected for unconditional models.
            callbacks_list (Sequence[tf.keras.callbacks.Callback] | None): Callbacks copied before fitting.
                Defaults to ``None``, constructing early stopping. An empty list suppresses automatic early
                stopping; a supplied clf always prepends DecoderAccuracyCallback.
            callbacks_monitor (str): Metric for automatically constructed callbacks. Defaults to ``""``:
                classifier monitoring selects decoder_accuracy; otherwise validation selects val_loss and no
                validation selects loss. Explicit callback lists keep their own monitor settings.
            clf (tf.keras.Model | Callable | None): Classifier from generated vectors to class scores.
                Defaults to ``None``, omitting decoder-accuracy monitoring. A supplied classifier affects
                callback evaluation, not the reconstruction/KL objective.
            steps_per_epoch (int | None): Fixed updates per epoch. Defaults to ``None``, consuming the
                finite prepared dataset once per epoch. A supplied positive count repeats the dataset to
                make that many updates available.
            verbose (int | bool): Keras verbosity and callback verbosity.
                Defaults to ``1``.
            seed (int | None): Optional task seed for resampling, dataset
                shuffling, and decoder-accuracy sampling. ``None`` uses the
                model constructor seed when available.
                Defaults to ``None``.
                None leaves component operation/initializer seeds unspecified; global
                TensorFlow RNG state can still affect draws.

        Returns:
            dict[str, list[float]]: ``History.history`` with per-epoch total,
            KL, reconstruction, validation, learning-rate, and/or callback
            metrics depending on the supplied data and callbacks.

        Raises:
            ValueError: If label presence does not match conditional mode, the
                input is empty, ``x``/``y`` lengths differ, or a count is not an
                integer in its documented range. In particular, ``train_num``
                must be -1 or positive and ``steps_per_epoch`` must be positive
                when supplied. Also raised if the resolved seed cannot be parsed
                as an integer in [0,2**32), or Keras rejects compilation/data settings.
            TypeError: If input/seed types or forwarded callback settings are
                unsupported by the delegated data/Keras APIs.
            tf.errors.InvalidArgumentError: If a dynamic feature/label or loss
                shape is incompatible during fitting.

        Side Effects:
            Updates model/optimizer/metric state through fit and extends seen_classes
            from the resampled conditional population. Input arrays and callback lists
            are not modified; callback objects may update their own state or artifacts.

        Notes:
            Automatically constructed callbacks minimize names ending in "loss"
            and maximize names ending in "accuracy" or "acc". Other names use
            Keras mode="auto"; supply callbacks_list when a custom metric needs
            an explicit direction.
        """

        # Validate before repeating a dataset or mutating observed-class metadata.
        if steps_per_epoch is not None:
            steps_per_epoch = _integer_count(
                steps_per_epoch, "steps_per_epoch", minimum=1
            )
        train_num = _integer_count(train_num, "train_num", minimum=-1)
        # Zero requested rows cannot produce a valid VAE training set.
        if train_num == 0:
            raise ValueError("train_num must be -1 or a positive integer.")
        epochs = _integer_count(epochs, "epochs", minimum=1)
        batch_size = _integer_count(batch_size, "batch_size", minimum=1)
        shuffle_buffer = _integer_count(shuffle_buffer, "shuffle_buffer")
        # Inherit the VAE constructor seed when no task-specific training seed is supplied.
        seed = self.seed if seed is None else seed
        # Validate and normalize the effective task seed.
        derive_seed(seed, "vae", "train", "validation")
        # Normalize a supplied seed for downstream APIs.
        if seed is not None:
            seed = int(seed)
        # Keep label presence consistent with the conditioning mode.
        if (self.conditioned and y is None) \
        or (not self.conditioned and y is not None):
            raise ValueError("Label presence must match the VAE conditioning mode.")
        # Reject an empty training population before sampling or fitting.
        if len(x) == 0:
            raise ValueError("Training input must contain at least one sample.")
        # Keep conditional labels aligned with their input samples.
        if y is not None and len(x) != len(y):
            raise ValueError("x and y must contain the same number of samples.")

        # Copy explicit callbacks in order; preserve None so default callbacks can be
        # constructed.
        callbacks_list = list(callbacks_list) if callbacks_list is not None else None

        # Resample to the requested training size.
        if train_num != -1:
            input_size = len(x)
            rng = np.random.default_rng(seed)
            indices = rng.integers(0, input_size, size=train_num)
            # Gather resampled TensorFlow inputs with tf.gather; use indexed selection for
            # NumPy arrays.
            x = tf.gather(
                x, 
                indices
            ) if isinstance(x, tf.Tensor) else x[indices]
            # Apply the same sampled indices to conditional labels.
            if y is not None:
                # Gather resampled TensorFlow labels with tf.gather; use indexed selection
                # for NumPy arrays.
                y = tf.gather(
                    y, 
                    indices
                ) if isinstance(y, tf.Tensor) else y[indices]

        # Record classes available for conditional generation.
        if y is not None:
            new_classes = np.unique(np.argmax(y, axis=-1))
            self.seen_classes = sorted(set(
                [*self.seen_classes, *new_classes.tolist()]
            ))

        # Construct default stopping once; explicit callback objects keep their settings.
        if callbacks_list is None:
            # An empty monitor selects the available classifier or reconstruction metric.
            if callbacks_monitor == "":
                callbacks_monitor = "decoder_accuracy" if clf is not None else (
                    "val_loss" if validation_data is not None else "loss"
                )
            # Callback-added accuracy has no Keras metric object from which to infer direction.
            mode = "max" if callbacks_monitor.endswith(("accuracy", "acc")) else (
                "min" if callbacks_monitor.endswith("loss") else "auto"
            )
            callbacks_list = get_callbacks(
                monitor=callbacks_monitor, 
                mode=mode, 
                verbose=verbose
            )
        # A supplied classifier enables generated-label accuracy reporting.
        if clf is not None:
            callbacks_list = [DecoderAccuracy(classifier=clf, seed=seed), *callbacks_list]

        trainset = get_dataset(
            x, y, 
            shuffle_buffer=shuffle_buffer, 
            batch_size=batch_size, 
            drop_remainder=False, 
            seed=seed
        )
        # Repeat only under the explicit update-count protocol; the default
        # still consumes the prepared finite dataset once per epoch.
        if steps_per_epoch is not None:
            trainset = trainset.repeat()
        # Preserve prepared validation pipelines.
        if isinstance(validation_data, tf.data.Dataset):
            valset = validation_data
        # Convert paired validation arrays.
        elif isinstance(validation_data, tuple):
            # Accept paired validation arrays only for conditional models.
            if not self.conditioned:
                raise ValueError(
                    "Tuple validation_data is only valid in conditional mode."
                )
            valset = get_dataset(
                validation_data[0], 
                validation_data[1], 
                shuffle_buffer=0, 
                batch_size=batch_size, 
                drop_remainder=False
            )
        # Convert unconditional validation inputs.
        elif validation_data is not None:
            valset = get_dataset(
                validation_data, 
                shuffle_buffer=0, 
                batch_size=batch_size, 
                drop_remainder=False
            )
        # Train without validation when no input was supplied.
        else:
            valset = None

        keras_fit_kwargs = {}
        # Avoid adding a new Keras keyword in the default path so existing
        # mocked calls and third-party subclasses remain byte-for-byte stable.
        if steps_per_epoch is not None:
            keras_fit_kwargs["steps_per_epoch"] = steps_per_epoch
        history = self.fit(
            trainset, 
            epochs=epochs, 
            validation_data=valset, 
            callbacks=callbacks_list, 
            verbose=verbose, 
            **keras_fit_kwargs
        ).history

        return history


# TensorFlow 2.10 may emit the plain root name for subclassed-model JSON.
tf.keras.utils.get_custom_objects()[
    "VariationalAutoencoder"
] = VariationalAutoencoder


def run_self_tests() -> dict[str, str]:
    """Run CPU-small tests for every VAE mode and public behavior.

    The suite covers valid and invalid conditioning, compilation choices,
    every dense-block activation/normalization branch, empty/nonempty hidden
    stacks, latent sampling and KL mathematics, conditional/unconditional
    calls, real eager train/test steps, metric state, generation boundaries,
    weight persistence, and every callback/resampling branch of :meth:`train`.
    ``fit`` orchestration is mocked so this module never downloads data or
    starts a long training job.

    Args:
        None.

    Returns:
        dict[str, str]: ``{"VariationalAutoencoder": "passed"}`` after all
        assertions succeed.

    Raises:
        AssertionError: A forward pass, sampled batch, metric, weight
            restoration, or expected validation failure violates a checked contract.
    """

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest import mock
    import sys


    tf.keras.backend.clear_session()
    tf.random.set_seed(2026)
    np.random.seed(2026)

    sampler = _GaussianSampling(seed=2026, dtype="float64")
    latent_inputs = (tf.zeros((2, 3), tf.float64), tf.zeros((2, 3), tf.float64))
    sample_clone = _GaussianSampling.from_config(sampler.get_config())
    np.testing.assert_array_equal(sampler(latent_inputs), sample_clone(latent_inputs))
    assert sampler(latent_inputs).dtype == tf.float64

    for conditioned, class_num in ((True, None), (False, 2)):
        try:
            VariationalAutoencoder(
                data_dim=4, 
                latent_dim=2, 
                hiddens_dims=(), 
                conditioned=conditioned, 
                class_num=class_num, 
                compile=False 
            )
        except ValueError:
            pass
        # This invalid case should already have raised: Conditioning and class_num must
        # agree.
        else:
            raise AssertionError("Conditioning and class_num must agree.")

    for invalid_options in (
        {"latent_dim": 0}, 
        {"hiddens_dims": tuple([0])}
    ):
        options = {
            "data_dim": 4, 
            "latent_dim": 2, 
            "hiddens_dims": (), 
            "compile": False, 
            **invalid_options
        }
        try:
            VariationalAutoencoder(**options)
        except ValueError:
            pass
        # Reject dimensions that would construct empty latent or hidden representations.
        else:
            raise AssertionError("Degenerate VAE dimensions must fail.")

    try:
        VariationalAutoencoder(
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=(), 
            hiddens_kwargs={"unknown_option": True}, 
            compile=False 
        )
    except TypeError:
        pass
    # This invalid case should already have raised: Unknown dense-block options must be
    # rejected.
    else:
        raise AssertionError("Unknown dense-block options must be rejected.")
    uncompiled = VariationalAutoencoder(
        data_dim=4, 
        latent_dim=2, 
        hiddens_dims=(), 
        last_activation=None, 
        beta=0.0, 
        compile=False, 
        trainable=False, 
        name="uncompiled_vae" 
    )
    assert uncompiled.name == "uncompiled_vae"
    assert uncompiled.trainable is False
    assert getattr(uncompiled, "compiled", getattr(uncompiled, "_is_compiled", False)) is False
    assert uncompiled.latent_dim == 2 and uncompiled.beta == 0.0
    assert uncompiled.conditioned is False and uncompiled.class_num is None
    assert len(uncompiled.encoder.layers) > 0 and len(uncompiled.decoder.layers) > 0

    unconditioned = VariationalAutoencoder(
        data_dim=4, 
        latent_dim=2, 
        hiddens_dims=tuple([5]), 
        hiddens_kwargs={
            "actv": "relu", 
            "use_batch_norm": False, 
            "kernel_init": "glorot_uniform" 
        }, 
        last_activation=None, 
        beta=0.5, 
        compile_args={
            "optimizer": tf.keras.optimizers.SGD(learning_rate=0.01), 
            "loss": "mean_squared_error", 
            "metrics": [
                tf.keras.metrics.MeanAbsoluteError(name="recon_mae")
            ], 
            "run_eagerly": True 
        }, 
        name="unconditional_vae"
    )
    assert getattr(unconditioned, "compiled", getattr(unconditioned, "_is_compiled", False)) is True
    assert isinstance(unconditioned.optimizer, tf.keras.optimizers.SGD)
    assert unconditioned.run_eagerly is True
    architecture_config = unconditioned.get_config()
    assert architecture_config["data_dim"] == 4
    assert architecture_config["latent_dim"] == 2
    assert architecture_config["hiddens_dims"] == [5]
    assert architecture_config["hiddens_kwargs"]["actv"] == "relu"
    assert architecture_config["last_activation"] is None
    assert architecture_config["beta"] == 0.5
    assert architecture_config["compile"] is False
    architecture_clone = VariationalAutoencoder.from_config(
        architecture_config
    )
    assert architecture_clone.data_dim == unconditioned.data_dim
    assert architecture_clone.latent_dim == unconditioned.latent_dim
    assert architecture_clone.hiddens_dims == unconditioned.hiddens_dims
    assert architecture_clone.hiddens_kwargs["actv"] == "relu"
    assert architecture_clone.last_activation is None
    assert architecture_clone.beta == unconditioned.beta
    assert architecture_clone.conditioned is False
    assert getattr(architecture_clone, "compiled", getattr(architecture_clone, "_is_compiled", False)) is False

    relu_no_bn = unconditioned._dense_layer(
        3, 
        actv="relu", 
        use_batch_norm=False, 
        kernel_init="ones"
    )
    assert len(relu_no_bn.layers) == 1
    assert isinstance(relu_no_bn.layers[0], layers.Dense)
    assert relu_no_bn.layers[0].use_bias is True
    assert relu_no_bn.layers[0].activation is tf.keras.activations.relu
    tf.debugging.assert_equal(
        tf.shape(relu_no_bn(tf.ones((2, 4)))), 
        tf.constant([2, 3])
    )

    shared_initializer = tf.keras.initializers.GlorotUniform()
    initialized_block_a = unconditioned._dense_layer(
        3, 
        use_batch_norm=False, 
        kernel_init=shared_initializer
    )
    initialized_block_b = unconditioned._dense_layer(
        3, 
        use_batch_norm=False, 
        kernel_init=shared_initializer
    )
    assert initialized_block_a.layers[0].kernel_initializer \
        is not shared_initializer
    assert initialized_block_a.layers[0].kernel_initializer \
        is not initialized_block_b.layers[0].kernel_initializer

    relu_with_bn = unconditioned._dense_layer(
        3, 
        actv="relu", 
        use_batch_norm=True, 
        kernel_init="ones"
    )
    assert [type(layer) for layer in relu_with_bn.layers] == [
        layers.Dense, 
        layers.Activation, 
        layers.BatchNormalization
    ]
    assert relu_with_bn.layers[0].use_bias is False
    tf.debugging.assert_equal(
        tf.shape(relu_with_bn(tf.ones((2, 4)), training=True)), 
        tf.constant([2, 3]) 
    )

    prelu_no_bn = unconditioned._dense_layer(
        3, 
        actv="prelu", 
        use_batch_norm=False
    )
    assert [type(layer) for layer in prelu_no_bn.layers] == [
        layers.Dense, 
        layers.PReLU 
    ]
    assert prelu_no_bn.layers[0].activation is tf.keras.activations.linear
    assert prelu_no_bn.layers[0].use_bias is True
    tf.debugging.assert_equal(
        tf.shape(prelu_no_bn(tf.ones((2, 4)))), 
        tf.constant([2, 3])
    )

    prelu_with_bn = unconditioned._dense_layer(
        3, 
        actv="prelu", 
        use_batch_norm=True
    )
    assert [type(layer) for layer in prelu_with_bn.layers] == [
        layers.Dense, 
        layers.PReLU, 
        layers.BatchNormalization 
    ]
    assert prelu_with_bn.layers[0].use_bias is False
    tf.debugging.assert_equal(
        tf.shape(prelu_with_bn(tf.ones((2, 4)))), 
        tf.constant([2, 3])
    )

    x = tf.constant([
        [0.0, 0.25, 0.5, 0.75], 
        [1.0, 0.75, 0.5, 0.25]
    ], dtype=tf.float32)
    (z_mean, z_log_var, z), reconstruction = unconditioned(x, training=False)
    for latent in (z_mean, z_log_var, z):
        assert latent.shape == (2, 2) and latent.dtype == tf.float32
        assert bool(tf.reduce_all(tf.math.is_finite(latent)))
    assert reconstruction.shape == (2, 4)
    assert reconstruction.dtype == tf.float32

    zero_latents = tf.zeros((3, 2), tf.float32)
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(zero_latents, zero_latents), 
        tf.constant(0.0) 
    )
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(tf.ones((3, 2)), zero_latents), 
        tf.constant(1.0) 
    )
    weighted_means = tf.constant([
        [0., 0.], 
        [1., 1.]
    ])
    weighted_log_vars = tf.zeros_like(weighted_means)
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(
            weighted_means, weighted_log_vars
        ), 
        tf.constant(0.5)
    )
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(
            weighted_means, weighted_log_vars, 
            sample_weight=tf.constant([1., 0.])
        ), 
        tf.constant(0.)
    )
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(
            weighted_means, weighted_log_vars, 
            sample_weight=tf.constant([0., 1.])
        ), 
        tf.constant(1.)
    )
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(
            weighted_means, weighted_log_vars, 
            sample_weight=tf.zeros(tuple([2]))
        ), 
        tf.constant(0.)
    )
    latent_sites = [
        (weighted_means[:, :1], weighted_log_vars[:, :1]), 
        (weighted_means[:, 1:], weighted_log_vars[:, 1:])
    ]
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(latent_sites), 
        VariationalAutoencoder.compute_kl(
            weighted_means, weighted_log_vars
        )
    )
    tf.debugging.assert_near(
        VariationalAutoencoder.compute_kl(
            latent_sites, 
            sample_weight=tf.constant([0., 1.])
        ), 
        tf.constant(1.)
    )
    assert VariationalAutoencoder.compute_kl(
        [], dtype=tf.float64
    ).dtype == tf.float64
    gradient_means = [
        tf.Variable([[0.5], [1.0]]), 
        tf.Variable([[1.5], [2.0]])
    ]
    with tf.GradientTape() as tape:
        gradient_kl = VariationalAutoencoder.compute_kl([
            (mean, tf.zeros_like(mean)) for mean in gradient_means
        ])
    gradients = tape.gradient(gradient_kl, gradient_means)
    assert all(
        gradient is not None
        and bool(tf.reduce_all(tf.math.is_finite(gradient)))
        for gradient in gradients
    )
    tf.random.set_seed(77)
    sampled_a = VariationalAutoencoder.compute_z(zero_latents, zero_latents)
    tf.random.set_seed(77)
    sampled_b = VariationalAutoencoder.compute_z(zero_latents, zero_latents)
    tf.debugging.assert_near(sampled_a, sampled_b)
    assert sampled_a.shape == zero_latents.shape
    assert bool(tf.reduce_any(tf.not_equal(sampled_a, zero_latents)))
    float64_sample = VariationalAutoencoder.compute_z(
        tf.zeros((1, 2), tf.float64), 
        tf.zeros((1, 2), tf.float64)
    )
    assert float64_sample.dtype == tf.float64
    assert float64_sample.shape == (1, 2)

    metric_names = [metric.name for metric in unconditioned.metrics]
    assert metric_names == ["total_loss", "kl_loss", "recon_loss"]
    unconditioned.reset_metrics()
    assert all(float(metric.result()) == 0.0 for metric in unconditioned.metrics)
    weights_before_train = [
        weight.numpy().copy() 
        for weight in unconditioned.trainable_weights
    ]
    train_result = unconditioned.train_step(x)
    assert set(train_result) == {
        "loss", "kl_loss", "recon_loss", "recon_mae"
    }
    assert [metric.name for metric in unconditioned.metrics][-1] == "recon_mae"
    assert all(bool(tf.math.is_finite(value)) for value in train_result.values())
    assert any(
        not np.array_equal(before, after.numpy())
        for before, after in zip(weights_before_train, 
                                unconditioned.trainable_weights)
    )
    unconditioned.reset_metrics()
    assert all(float(metric.result()) == 0.0 for metric in unconditioned.metrics)
    weights_before_test = [
        weight.numpy().copy() 
        for weight in unconditioned.trainable_weights
    ]
    test_result = unconditioned.test_step(x)
    assert set(test_result) == set(train_result)
    assert all(bool(tf.math.is_finite(value)) for value in test_result.values())
    for before, after in zip(weights_before_test, 
                            unconditioned.trainable_weights):
        np.testing.assert_array_equal(before, after.numpy())

    paired_labels = tf.constant([0, 1], tf.int32)
    paired_train_result = unconditioned.train_step((x, paired_labels))
    paired_test_result = unconditioned.test_step((x, paired_labels))
    assert set(paired_train_result) == set(train_result)
    assert set(paired_test_result) == set(test_result)

    generated = unconditioned.sample(labels=[999], samples_per_label=3)
    assert isinstance(generated, np.ndarray)
    assert generated.shape == (3, 4) and generated.dtype == np.float32
    generated_zero = unconditioned.sample(samples_per_label=0)
    assert generated_zero.shape == (0, 4)
    for invalid_count in (-1, 1.5, True):
        with np.testing.assert_raises(ValueError):
            unconditioned.sample(samples_per_label=invalid_count)
    sigmoid_vae = VariationalAutoencoder(
        data_dim=3, 
        latent_dim=1, 
        hiddens_dims=(), 
        last_activation="sigmoid", 
        compile=False 
    )
    sigmoid_samples = sigmoid_vae.sample(samples_per_label=2)
    assert sigmoid_samples.shape == (2, 3)
    assert np.all(sigmoid_samples >= 0.0) and np.all(sigmoid_samples <= 1.0)

    conditioned = VariationalAutoencoder(
        data_dim=4, 
        latent_dim=2, 
        hiddens_dims=tuple([4]), 
        hiddens_kwargs={"actv": "prelu", "use_batch_norm": True}, 
        last_activation="tanh", 
        beta=0.25, 
        conditioned=True, 
        class_num=3, 
        compile_args={
            "optimizer": tf.keras.optimizers.SGD(learning_rate=0.01), 
            "loss": "mean_squared_error", 
            "run_eagerly": True 
        }
    )
    y = tf.one_hot([0, 2], depth=3)
    (cond_mean, cond_log_var, cond_z), cond_reconstruction = conditioned(
        (x, y), 
        training=True
    )
    assert cond_mean.shape == cond_log_var.shape == cond_z.shape == (2, 2)
    assert cond_reconstruction.shape == (2, 4)
    assert bool(tf.reduce_all(cond_reconstruction <= 1.0))
    assert bool(tf.reduce_all(cond_reconstruction >= -1.0))
    conditioned.reset_metrics()
    cond_train_result = conditioned.train_step((x, y))
    assert set(cond_train_result) == {"loss", "kl_loss", "recon_loss"}
    cond_test_result = conditioned.test_step((x, y))
    assert set(cond_test_result) == {"loss", "kl_loss", "recon_loss"}

    assert conditioned.sample(labels=[], samples_per_label=2) == ([], [])
    conditioned.seen_classes = [1]
    seen_x, seen_y = conditioned.sample(labels=None, samples_per_label=2)
    assert seen_x.shape == (2, 4)
    np.testing.assert_array_equal(seen_y, np.array([1, 1]))
    explicit_x, explicit_y = conditioned.sample(
        labels=[2, 0], 
        samples_per_label=2, 
        onehot_y_output=False
    )
    assert explicit_x.shape == (4, 4)
    np.testing.assert_array_equal(explicit_y, np.array([2, 2, 0, 0]))
    onehot_x, onehot_y = conditioned.sample(
        labels=[0, 2], 
        samples_per_label=1, 
        onehot_y_output=True
    )
    assert onehot_x.shape == (2, 4)
    assert onehot_y.shape == (2, 3) and onehot_y.dtype == np.float32
    np.testing.assert_array_equal(onehot_y, np.eye(3, dtype=np.float32)[[0, 2]])
    zero_cond_x, zero_cond_y = conditioned.sample(
        labels=[1], 
        samples_per_label=0, 
        onehot_y_output=True
    )
    assert zero_cond_x.shape == (0, 4) and zero_cond_y.shape == (0, 3)
    try:
        conditioned.sample(
            labels=[3], 
            samples_per_label=1, 
            onehot_y_output=True
        )
    except ValueError:
        pass
    # This invalid case should already have raised: Out-of-range conditional class IDs must
    # fail.
    else:
        raise AssertionError("Out-of-range conditional class IDs must fail.")
    for invalid_label in (1.5, True):
        with np.testing.assert_raises(ValueError):
            conditioned.sample(labels=[invalid_label], samples_per_label=1)
    with TemporaryDirectory() as temp_dir:
        weights_path = Path(temp_dir) / "vae.weights.h5"
        unconditioned.save_weights(weights_path)
        weight_clone = VariationalAutoencoder(
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=tuple([5]), 
            hiddens_kwargs={
                "actv": "relu", 
                "use_batch_norm": False, 
                "kernel_init": "glorot_uniform" 
            }, 
            last_activation=None, 
            beta=0.5, 
            compile=False 
        )
        weight_clone(x, training=False)
        weight_clone.load_weights(weights_path)
        source_mean, source_log_var, _ = unconditioned.encoder(x, training=False)
        clone_mean, clone_log_var, _ = weight_clone.encoder(x, training=False)
        tf.debugging.assert_near(source_mean, clone_mean)
        tf.debugging.assert_near(source_log_var, clone_log_var)
        fixed_z = tf.zeros((2, 2), tf.float32)
        tf.debugging.assert_near(
            unconditioned.decoder(fixed_z, training=False), 
            weight_clone.decoder(fixed_z, training=False) 
        )

    fit_history = SimpleNamespace(history={"loss": [1.0]})
    sentinel_callback = tf.keras.callbacks.Callback()
    classifier = tf.keras.Sequential([
        layers.Input(shape=tuple([4])), 
        layers.Dense(3, activation="softmax", kernel_initializer="zeros") 
    ])
    module = sys.modules[__name__]
    x_numpy = x.numpy()
    y_numpy = y.numpy()

    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock, mock.patch.object(
        module, "get_callbacks", return_value=[sentinel_callback]
    ) as callbacks_mock:
        history = unconditioned.train(
            x_numpy, 
            train_num=-1, 
            epochs=2, 
            batch_size=1, 
            validation_data=x_numpy, 
            callbacks_monitor="custom_metric", 
            verbose=0 
        )
        assert history == {"loss": [1.0]}
        callbacks_mock.assert_called_once_with(
            monitor="custom_metric", mode="auto", verbose=0
        )
        fit_args, fit_kwargs = fit_mock.call_args
        assert fit_args[0] is unconditioned
        assert isinstance(fit_args[1], tf.data.Dataset)
        train_values = np.concatenate(
            list(fit_args[1].as_numpy_iterator()), 
            axis=0
        )
        train_values = train_values[np.argsort(train_values[:, 0])]
        expected_values = x_numpy[np.argsort(x_numpy[:, 0])]
        np.testing.assert_array_equal(train_values, expected_values)
        assert fit_kwargs["epochs"] == 2 and "batch_size" not in fit_kwargs
        assert isinstance(fit_kwargs["validation_data"], tf.data.Dataset)
        validation_values = np.concatenate(
            list(fit_kwargs["validation_data"].as_numpy_iterator()), 
            axis=0
        )
        np.testing.assert_array_equal(validation_values, x_numpy)
        assert fit_kwargs["callbacks"] == [sentinel_callback]

    explicit_callback = tf.keras.callbacks.Callback()
    explicit_valset = get_dataset(
        x_numpy, 
        shuffle_buffer=0, 
        batch_size=2, 
        drop_remainder=False
    )
    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock, mock.patch.object(module, "get_callbacks") as callbacks_mock:
        history = unconditioned.train(
            x_numpy, 
            train_num=-1, 
            epochs=1, 
            validation_data=explicit_valset, 
            callbacks_list=[explicit_callback], 
            verbose=0 
        )
        assert history == {"loss": [1.0]}
        callbacks_mock.assert_not_called()
        assert fit_mock.call_args.kwargs["callbacks"] == [explicit_callback]
        assert fit_mock.call_args.kwargs["validation_data"] is explicit_valset

    deterministic_seed = 19
    deterministic_indices = np.random.default_rng(deterministic_seed).integers(
        0, 2, size=5
    )
    conditioned.seen_classes = []
    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock, mock.patch.object(
        module, "get_callbacks", return_value=[sentinel_callback]
    ) as callbacks_mock:
        history = conditioned.train(
            x_numpy, 
            y_numpy, 
            train_num=5, 
            epochs=1, 
            batch_size=2, 
            clf=classifier, 
            verbose=0, 
            seed=deterministic_seed 
        )
        assert history == {"loss": [1.0]}
        callbacks_mock.assert_called_once_with(
            monitor="decoder_accuracy", mode="max", verbose=0
        )
        fit_args, fit_kwargs = fit_mock.call_args
        assert isinstance(fit_args[1], tf.data.Dataset)
        train_batches = list(fit_args[1].as_numpy_iterator())
        actual_x = np.concatenate([batch[0] for batch in train_batches], axis=0)
        actual_y = np.concatenate([batch[1] for batch in train_batches], axis=0)
        actual_rows = np.concatenate([actual_x, actual_y], axis=-1)
        expected_rows = np.concatenate([
            x_numpy[deterministic_indices], 
            y_numpy[deterministic_indices]
        ], axis=-1)
        actual_rows = actual_rows[np.lexsort(actual_rows.T[::-1])]
        expected_rows = expected_rows[np.lexsort(expected_rows.T[::-1])]
        np.testing.assert_array_equal(actual_rows, expected_rows)
        assert isinstance(fit_kwargs["callbacks"][0], DecoderAccuracy)
        assert fit_kwargs["callbacks"][0].classifier is classifier
        assert fit_kwargs["callbacks"][1] is sentinel_callback
        assert set(int(item) for item in conditioned.seen_classes) == {0, 2}

    lower_count_seed = 23
    lower_count_indices = np.random.default_rng(lower_count_seed).integers(
        0, 2, size=1
    )
    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock, mock.patch.object(module, "get_callbacks") as callbacks_mock:
        conditioned.train(
            x_numpy, 
            y_numpy, 
            train_num=1, 
            callbacks_list=[explicit_callback], 
            clf=classifier, 
            verbose=0, 
            seed=lower_count_seed 
        )
        callbacks_mock.assert_not_called()
        assert isinstance(fit_mock.call_args.args[1], tf.data.Dataset)
        fit_callbacks = fit_mock.call_args.kwargs["callbacks"]
        assert isinstance(fit_callbacks[0], DecoderAccuracy)
        assert fit_callbacks[1] is explicit_callback

    try:
        unconditioned.train(x_numpy, y_numpy, train_num=-1, verbose=0)
    except ValueError:
        pass
    # This invalid case should already have raised: Unconditional training must reject
    # labels.
    else:
        raise AssertionError("Unconditional training must reject labels.")
    try:
        conditioned.train(x_numpy, None, train_num=-1, verbose=0)
    except ValueError:
        pass
    # This invalid case should already have raised: Conditional training must require
    # labels.
    else:
        raise AssertionError("Conditional training must require labels.")
    try:
        unconditioned.train(np.empty((0, 4), np.float32), train_num=0, verbose=0)
    except ValueError:
        pass
    # This invalid case should already have raised: Resampling an empty input must fail.
    else:
        raise AssertionError("Resampling an empty input must fail.")

    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock:
        unconditioned.train(
            x_numpy, 
            train_num=-1, 
            batch_size=1, 
            steps_per_epoch=3, 
            callbacks_list=[], 
            verbose=0
        )
        repeated_dataset = fit_mock.call_args.args[1]
        assert len(list(repeated_dataset.take(3).as_numpy_iterator())) == 3
        assert fit_mock.call_args.kwargs["steps_per_epoch"] == 3

    with mock.patch.object(
        VariationalAutoencoder, "fit", autospec=True, return_value=fit_history
    ) as fit_mock:
        unconditioned.train(
            x_numpy, 
            train_num=3, 
            callbacks_list=[], 
            verbose=0, 
            seed=31
        )
        unconditional_dataset = fit_mock.call_args.args[1]
        unconditional_rows = np.concatenate(
            list(unconditional_dataset.as_numpy_iterator()), axis=0
        )
        assert unconditional_rows.shape == (3, 4)

    tf.keras.backend.clear_session()
    return {"_GaussianSampling": "passed", "VariationalAutoencoder": "passed"}


# Run this module's executable self-test entry point when invoked directly.
if __name__ == "__main__":
    print(run_self_tests())
