"""Joint encoder-decoder denoiser with the standard DiT classifier API.

The model uses its inherited :class:`DiTClassifier` state as the encoder and
classifier branch, then feeds the encoder condition and depth-indexed features
to an attached :class:`DiTDecoder`.  Standard three-tensor calls remain
compatible with diffusion wrappers; a fourth image enables teacher forcing.
"""

import tensorflow as tf
from tensorflow.keras import layers

from copy import deepcopy

from common.runtime import derive_seed
from common.keras_compat import variable_path

from diffusion.models.transformer.di_t_classifier import DiTClassifier
from diffusion.models.transformer.di_t_decoder import DiTDecoder
from diffusion.models.transformer.di_t_encoder_decoder import DiTEncoderDecoder


class DiTEncoderDecoderClassifier(DiTEncoderDecoder, DiTClassifier):
    """Combine a classifier encoder with a context-aware diffusion decoder.

    The object itself is initialized as a complete :class:`DiTClassifier`.
    Therefore every inherited transformer and classifier API, including
    :meth:`encode`, :meth:`compute_class`, classifier-only prediction,
    progressive :meth:`add_depths`, and variable inspection, operates normally
    on the encoder/classifier state.  :attr:`encoder` is a read-only alias for
    the object itself.  :attr:`decoder` is a separately configured
    :class:`DiTDecoder`.

    :meth:`call` and :meth:`predict_noise` accept either ``(images, times,
    labels)`` or ``(images, times, labels, decoder_images)``.  Three inputs use
    ``images`` as the decoder input, preserving compatibility with
    ``DiffusionClassifier`` and ``DiffusionClassifierV2``.  Four inputs select
    explicit teacher forcing.  Internally the decoder receives its unique
    arguments separately: ``(decoder_images, times, labels)``, the encoder
    condition, and the encoder feature list.  With
    ``decoder_separate_cond=True``, the decoder instead embeds its own times
    and labels.  A conditionless encoder supplies a zero-valued decoder context
    because the functional decoder head still requires a tensor input.  At
    decoder depths 1..N, each decoder block cross-attends to the final encoder
    feature by default; decoder depth 0 has no context-attention block.

    Progressive depth specifications retain :class:`DiTClassifier` semantics:
    an ordinary specification grows the encoder transformer, while a targeted
    mapping may contain ``"network"``, ``"classifier"``, and ``"decoder"``.
    ``model.decoder`` also retains its explicit
    ``(decoder_inputs, encoder_cond, encoder_features_list)`` interface.

    Attributes:
        encoder (DiTClassifier): Read-only alias returning ``self``.
        decoder (DiTDecoder): Decoder receiving encoder condition/features.
        supports_teacher_forcing (bool): Always ``True``.

    Attributes:
        encoder (DiTClassifier): This inherited encoder/classifier object, exposed
            without storing a self-reference in Keras tracking.
        decoder (DiTDecoder): Attached denoising image-output branch. Decoder KL
            and auxiliary losses are excluded from the generic wrapper contract.
        layers_dicts (list[dict[str, tf.keras.layers.Layer]]): Main encoder stages.
        clf_layers_dicts (list[dict[str, tf.keras.layers.Layer]]): Classifier stages
            plus their terminal extraction connector, inherited from DiTClassifier.
        classifier (tf.keras.Sequential): Primary probability head; the optional
            distil_classifier remains an independent parallel probability head.
        encoder_kwargs (dict[str, object]): Copied nested encoder/classifier
            settings; flat constructor values override matching keys.
        decoder_kwargs (dict[str, object]): Copied nested decoder settings before
            derived feature metadata and synchronization defaults are applied.
    """

    def __init__(
        self, 
        encoder_kwargs: dict[str, object] | None = None, 
        decoder_kwargs: dict[str, object] | None = None, 
        build: bool = True, 
        **kwargs: object
    ) -> None:
        """Initialize the encoder/classifier state and attached decoder.

        Args:
            encoder_kwargs (dict[str, object] | None): Optional nested :class:`DiTClassifier` arguments.
                Every ``DiffusionTransformer`` and ``DiTClassifier`` constructor key is valid, including
                all routing dictionaries, component option dictionaries, ``clf_*`` settings, dimensions,
                conditions, tokens, and Keras model options. Flat values in ``**kwargs`` override equal
                nested keys. ``None`` means use flat arguments and classifier defaults.
                ``use_unpatchify`` is forced to false because the decoder owns the composite output
                head. For noise-based classification the parent validation is satisfied during
                initialization without retaining or building its otherwise unused output layer. Defaults
                to ``None``.
            decoder_kwargs (dict[str, object] | None): :class:`DiTDecoder` arguments. Defaults to
                ``None``, which supplies no decoder overrides. Encoder feature
                dimensions and grids are derived from the actual classifier encoder; explicitly supplied
                metadata must match. Shared image, class, timestep, patch, token-width, and
                condition-width settings default to the encoder values. Decoder symbolic building is
                managed by this composite, so a supplied ``build`` value is ignored. ``shift_inputs``
                defaults to ``False`` for wrapper-compatible denoising; pass ``True`` to right-shift
                teacher-forcing tokens. The outer dtype policy is inherited unless ``dtype`` is set
                explicitly here. Image size/channels must match the encoder and ``use_unpatchify`` must
                be true. Configure KL bottlenecks and token regularizers on the encoder, where unchanged
                classifier wrappers read their loss metadata. ``cond_dim`` must match when an active
                encoder condition is shared with the decoder; any decoder timestep/label tables must cover the encoder
                ID ranges. Feature-width merges and encoder features used as cross-attention queries
                require matching encoder/decoder class and distillation token settings; attention values
                may differ in length.
            build (bool): Build a four-input symbolic graph immediately. ``False`` defers it until Keras
                first calls the model or until :meth:`build` is invoked explicitly. Defaults to
                ``True``.
            **kwargs (object): Flat ``DiffusionTransformer``/``DiTClassifier``
                arguments plus standard Keras ``Model`` keys such as ``name``,
                ``dtype``, ``trainable``, and ``dynamic``.  Flat keys take
                precedence over ``encoder_kwargs``.

        Returns:
            None: Encoder/classifier layers, the decoder, serialization state,
            and optionally the four-input symbolic graph are initialized.

        Raises:
            ValueError: If decoder encoder-feature metadata contradicts the
                constructed encoder, its output violates the wrapper image
                contract, or decoder-only auxiliary losses are requested.

        Notes:
            Delegated constructor/growth validation can also raise AssertionError
            for invalid route, conditioning or token-width/grid combinations.
            Creating candidate layers may allocate random initial weights; it does
            not perform training or migrate optimizer state.
        """

        # Copy nested encoder/classifier settings or start from independent defaults.
        saved_encoder_kwargs = (
            {} if encoder_kwargs is None else deepcopy(encoder_kwargs)
        )
        # Copy nested decoder settings or start from independent defaults.
        saved_decoder_kwargs = (
            {} if decoder_kwargs is None else deepcopy(decoder_kwargs)
        )

        classifier_kwargs = deepcopy(saved_encoder_kwargs)
        classifier_kwargs.update(deepcopy(kwargs))
        classifier_kwargs["build"] = False
        aggregate_from_noises = bool(
            classifier_kwargs.get("aggregate_from_noises", False)
        )
        classifier_kwargs["use_unpatchify"] = aggregate_from_noises
        classifier_kwargs.setdefault("name_prefix", "encoder_model__")
        classifier_kwargs.setdefault(
            "feature_aggregation_ids_dict", {1: tuple([-1])}
        )
        classifier_kwargs.setdefault(
            "clf_connection_ids_dict", {-1: tuple([-1])}
        )
        DiTClassifier.__init__(self, **classifier_kwargs)
        self.unpatchifier = None
        self.use_unpatchify = False
        self._init_config["use_unpatchify"] = False

        decoder_config = deepcopy(saved_decoder_kwargs)
        decoder_config["build"] = False
        decoder_config.setdefault("name_prefix", "decoder_model__")
        # Keep the nested decoder on the same dynamic vocabulary contract.
        if self.dynamic_num_classes:
            decoder_config["num_classes"] = None
            decoder_config["use_cfg"] = self.use_cfg
        # Preserve explicit nested-decoder settings in fixed-width mode.
        else:
            decoder_config.setdefault("num_classes", self.num_classes)
            decoder_config.setdefault("use_cfg", self.use_cfg)
        decoder_config.setdefault("timesteps", self.timesteps)
        decoder_config.setdefault("image_size", self.image_size)
        decoder_config.setdefault("channels", self.channels)
        decoder_config.setdefault("patch_size", self.patch_size)
        decoder_config.setdefault("dim", self.dim)
        decoder_config.setdefault("cond_dim", self.cond_dim)
        decoder_config.setdefault("dtype", self.dtype_policy.name)
        decoder_config.setdefault("seed", derive_seed(self.seed, "decoder"))
        decoder_config.setdefault("shift_inputs", False)
        encoder_feature_dims, encoder_feature_grids, encoder_feature_is_flat = \
            DiTEncoderDecoder._get_encoder_feature_metadata(self)
        # Require a spatial final encoder feature for decoder initialization.
        if encoder_feature_grids[-1] is None:
            raise ValueError(
                "the encoder's final feature must be spatial for DiTDecoder."
            )
        inferred_metadata = {
            "encoder_feature_dims": encoder_feature_dims, 
            "encoder_feature_grid_sizes": encoder_feature_grids, 
            "encoder_feature_is_flat": encoder_feature_is_flat, 
            "encoder_output_grid_size": encoder_feature_grids[-1], 
            "encoder_output_dim": encoder_feature_dims[-1] 
        }
        for key, value in inferred_metadata.items():
            supplied = decoder_config.get(key)
            # Normalize list metadata before validating it against the constructed encoder.
            matches = (
                isinstance(supplied, (list, tuple))
                and list(supplied) == value
            ) if isinstance(value, list) else supplied == value
            # Reject decoder metadata that contradicts the encoder-derived value.
            if supplied is not None and not matches:
                raise ValueError(
                    f"decoder {key} must match the encoder metadata."
                )
            decoder_config[key] = deepcopy(value)
        self.decoder = DiTDecoder(**decoder_config)
        self.supports_teacher_forcing = True

        DiTEncoderDecoder._validate_decoder_output(self)

        self._save_init_args({
            "encoder_kwargs": saved_encoder_kwargs, 
            "decoder_kwargs": saved_decoder_kwargs, 
            "build": build 
        })

        # Materialize encoder, decoder, and classifier variables when requested.
        if self.build_:
            self.build()

    def _create_unpatchifier(self) -> None:
        """Leave image reconstruction to the nested decoder.

        Noise-based classifier aggregation uses the decoder prediction, so the
        encoder must not allocate an unused image head during construction.

        Returns:
            result (None): Sets ``unpatchifier`` to ``None`` without creating weights.

        Raises:
            None: This composite always delegates reconstruction to its decoder.
        """

        self.unpatchifier = None

    @property
    def encoder(self) -> DiTClassifier:
        """Return the inherited encoder/classifier network.

        Returns:
            DiTClassifier: ``self``.  A property is used instead of assigning
            the model to itself, which would create a recursive Keras tracking
            graph.

        Raises:
            None: Returns self without adding a tracked layer or copying weights.
        """

        return self

    def get_config(self) -> dict[str, object]:
        """Serialize architecture settings and standard Keras model state.

        Returns:
            dict[str, object]: Constructor arguments plus ``name``,
            ``trainable``, ``dtype``, and ``dynamic``.  The nested encoder and
            decoder dictionaries are defensive copies supplied by
            :class:`ArgumentSaverModel`.

        Raises:
            None: Reads saved constructor settings and current Keras metadata into
                a fresh mapping; weights and optimizer state are not serialized here.
        """

        config = super().get_config()
        config.update({
            "name": self.name, 
            "trainable": self.trainable, 
            "dtype": self.dtype_policy.name, 
            "dynamic": self.dynamic
        })

        return config

    def build(
        self, 
        input_shape: tuple[tuple, tuple, tuple] | tuple[
            tuple, tuple, tuple, tuple
        ] | None = None 
    ) -> None:
        """Build the composite with its four configured symbolic inputs.

        Args:
            input_shape (tuple | None): Accepted for the Keras build protocol but ignored;
                :meth:`_build_model` derives shapes from the active resolution. Three- and four-input
                eager calls remain valid. Defaults to ``None``.

        Returns:
            None: Encoder, classifier, decoder, and output-head variables are
            created and the outer Keras model is marked built.

        Raises:
            ValueError: Encoder/decoder symbolic geometry, feature routing or selected
                child layers cannot form a valid composite graph.
            AssertionError: A delegated transformer structural invariant fails.

        Notes:
            Encoder and decoder images use their respective compute policies;
            timestep vectors are int32 and label vectors uint8. Symbolic inputs
            and optional outputs are stored, and building creates child variables
            without an optimizer update.
        """

        symbolic_shapes = self._build_model(call_model=True)
        tf.keras.Model.build(self, symbolic_shapes)

    def _build_model(self, call_model: bool = True) -> list[tf.TensorShape]:
        """Create the four-input encoder/teacher-forcing symbolic interface.

        Args:
            call_model (bool): Populate ``outputs`` through :meth:`call` when true; otherwise create
                only the symbolic inputs. Defaults to ``True``.

        Returns:
            list[tf.TensorShape]: Shapes for encoder images
            ``[None,H,H,C]``, timesteps ``[None]``, labels ``[None]``, and
            decoder images ``[None,H,H,C]``. Encoder and decoder patch/token
            settings may differ, but the wrapper-facing image contract is
            shared.

        Raises:
            ValueError: Encoder/decoder symbolic geometry, feature routing or selected
                child layers cannot form a valid composite graph.
            AssertionError: A delegated transformer structural invariant fails.

        Notes:
            Encoder and decoder images use their respective compute policies;
            timestep vectors are int32 and label vectors uint8. Symbolic inputs
            and optional outputs are stored, and building creates child variables
            without an optimizer update.
        """

        noisy_images = layers.Input(
            shape=(
                self.current_resolution, 
                self.current_resolution, 
                self.channels
            ), 
            dtype=self.compute_dtype, 
            name="noisy_images"
        )
        times = layers.Input(
            shape=(), 
            dtype=tf.int32, 
            name="timesteps"
        )
        labels = layers.Input(
            shape=(), 
            dtype=tf.uint8, 
            name="labels"
        )
        decoder_images = layers.Input(
            shape=(
                self.decoder.current_resolution, 
                self.decoder.current_resolution, 
                self.decoder.channels
            ), 
            dtype=self.decoder.compute_dtype, 
            name="decoder_images"
        )

        self.inputs = (noisy_images, times, labels, decoder_images)
        # Call the symbolic composite only when requested during construction.
        self.outputs = self._symbolic_outputs() if call_model else None
        return [input_layer.shape for input_layer in self.inputs]

    def call(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor] | tuple[
            tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor
        ], 
        full_return: bool = False, 
        min_depth: int = 0, 
        return_logits: bool = False, 
        training: bool | None = None
    ) -> tf.Tensor | dict[str, object]:
        """Predict decoder noise and encoder-derived class probabilities.

        Args:
            inputs (tuple[tf.Tensor, ...]): ``(encoder_images, times, labels)``
                or ``(encoder_images, times, labels, decoder_images)``.
                Encoder images are ``[B,H_e,W_e,C_e]`` and explicit decoder
                images are ``[B,H_d,W_d,C_d]``; times and labels are ``[B]``.
                In the three-input form, ``encoder_images`` also feeds the
                decoder and therefore must satisfy both image interfaces.
            full_return (bool): Include the established transformer, classifier, and decoder
                intermediate fields. Defaults to ``False``.
            min_depth (int): First encoder depth to execute. With three inputs, values above zero
                initialize the decoder from a zero image. Defaults to ``0``.
            return_logits (bool): Include same-pass classifier and auxiliary
                logits for stable distillation. Defaults to ``False``.
            training (bool | None): Keras execution mode: True enables training behavior such as dropout
                and normalization updates; False selects inference behavior; None inherits the enclosing
                Keras learning context. Variational sampling, when configured, remains active
                independently of this flag. Defaults to ``None``.

        Returns:
            tf.Tensor | dict[str, object]: At ``min_depth=0``, contains decoder
            ``"noises"`` and classifier ``"classes"``. With distillation it
            also contains the independent ``"distil_classes"`` distribution.
            A non-full resumed call returns only the decoder noise tensor for
            inherited VAE sampling. Full return additionally contains
            ``cond``, ``features_list``, ``regs_list``, ``z_vals_list``, all four
            ``clf_*`` fields, and the decoder's ``decoder_cond``,
            ``decoder_features_list``, ``encoder_cond``, and
            ``encoder_features_list`` fields.

        Raises:
            ValueError: If ``inputs`` does not contain three or four tensors,
                or decoder routing selects a skipped encoder feature.

        Notes:
            Images/latents already use model coordinates. Noise follows decoder
            compute dtype; encoder/classifier features follow their own child
            policies, and class probabilities/auxiliary logits use variable dtype.
            Delegated shape/lookup failures propagate as ValueError or
            tf.errors.InvalidArgumentError; invalid resume depth raises
            AssertionError. Training consumes enabled stochastic streams, and
            configured Gaussian bottlenecks also sample during inference.
        """

        noisy_images, times, labels, decoder_images = \
            DiTEncoderDecoder._split_encoder_decoder_inputs(
                self, inputs, min_depth
            )

        _, encoder_cond, encoder_features, encoder_regs, encoder_z_vals_list = self.encode(
            (noisy_images, times, labels), 
            min_depth=min_depth, 
            training=training 
        )
        DiTEncoderDecoder._validate_decoder_features(self, encoder_features)
        decoder_outputs = self.decoder(
            (decoder_images, times, labels), 
            encoder_cond, 
            encoder_features, 
            full_return=True, 
            training=training 
        )
        noises = decoder_outputs["noises"]
        # Skip classifier recomputation for a resumed noise-only call.
        if min_depth > 0 and not full_return:
            return noises
        class_outputs = self.compute_class(
            encoder_features, 
            noises, 
            times, 
            labels, 
            return_logits=return_logits, 
            training=training
        )
        classes, clf_cond, clf_features, clf_regs, clf_z_vals_list = class_outputs[:5]

        outputs = {
            "noises": noises, 
            "classes": classes 
        }
        # Expose the independent distillation head when configured.
        if self.distil_classifier is not None:
            outputs["distil_classes"] = class_outputs[5]
        # Include additive numerical metadata only when requested by the caller.
        if return_logits:
            outputs.update(class_outputs[-1])
        # Attach encoder, decoder, and classifier metadata only for full returns.
        if full_return:
            outputs.update({
                "cond": encoder_cond, 
                "features_list": encoder_features, 
                "regs_list": encoder_regs, 
                "z_vals_list": encoder_z_vals_list, 
                "clf_cond": clf_cond, 
                "clf_features_list": clf_features, 
                "clf_regs_list": clf_regs, 
                "clf_z_vals_list": clf_z_vals_list, 
                "decoder_cond": decoder_outputs["decoder_cond"], 
                "decoder_features_list": decoder_outputs[
                    "decoder_features_list"
                ], 
                "encoder_cond": encoder_cond, 
                "encoder_features_list": encoder_features 
            })
        return outputs

    def predict_noise(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor] | tuple[
            tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor
        ], 
        full_return: bool = False, 
        min_depth: int = 0, 
        training: bool | None = None
    ) -> tf.Tensor | tuple[
        tf.Tensor, 
        tf.Tensor | None, 
        list[tf.Tensor | None], 
        list[tf.Tensor | None], 
        list[tuple[tf.Tensor, tf.Tensor]]
    ]:
        """Run the encoder-context and decoder noise branches only.

        Args:
            inputs (tuple[tf.Tensor, ...]): Three- or four-tensor input with the
                same normalization as :meth:`call`.
            full_return (bool): Return the base-compatible five-item tuple ``(noises, cond,
                features_list, regs_list, z_vals_list)``. Defaults to ``False``.
            min_depth (int): First encoder stage. With three inputs, values above zero initialize the
                decoder from a zero image. Defaults to ``0``.
            training (bool | None): Keras execution mode: True enables training behavior such as dropout
                and normalization updates; False selects inference behavior; None inherits the enclosing
                Keras learning context. Variational sampling, when configured, remains active
                independently of this flag. Defaults to ``None``.

        Returns:
            tf.Tensor | tuple: Decoder image/noise ``[B,H,W,C]``, optionally
            followed by the encoder's condition, features, regularizers, and latent stats.
            Conditionless configurations and absent/skipped intermediates use
            ``None``.

        Raises:
            ValueError: If ``inputs`` does not contain three or four tensors,
                or decoder routing selects a skipped encoder feature.

        Notes:
            Images/latents already use model coordinates. Noise follows decoder
            compute dtype; encoder/classifier features follow their own child
            policies, and class probabilities/auxiliary logits use variable dtype.
            Delegated shape/lookup failures propagate as ValueError or
            tf.errors.InvalidArgumentError; invalid resume depth raises
            AssertionError. Training consumes enabled stochastic streams, and
            configured Gaussian bottlenecks also sample during inference.
        """

        noisy_images, times, labels, decoder_images = \
            DiTEncoderDecoder._split_encoder_decoder_inputs(
                self, inputs, min_depth
            )

        _, encoder_cond, encoder_features, encoder_regs, encoder_z_vals_list = self.encode(
            (noisy_images, times, labels), 
            min_depth=min_depth, 
            training=training 
        )
        DiTEncoderDecoder._validate_decoder_features(self, encoder_features)
        decoder_outputs = self.decoder(
            (decoder_images, times, labels), 
            encoder_cond, 
            encoder_features, 
            full_return=False, 
            training=training 
        )
        noises = decoder_outputs["noises"]

        # Preserve the extended classifier output tuple only for full returns.
        if full_return:
            return (
                noises, 
                encoder_cond, 
                encoder_features, 
                encoder_regs, 
                encoder_z_vals_list 
            )
        return noises

    def _apply_depths(
        self, 
        depth_spec: str | tuple | set | dict | list | None 
    ) -> dict[str, dict[str, int]]:
        """Apply a validated three-branch growth specification.

        Ordinary specifications grow the encoder. Targeted dictionaries accept
        ``network``, ``classifier``, and ``decoder``. The first two retain
        :class:`DiTClassifier` semantics; the decoder value uses
        :class:`DiTDecoder` progressive layer names.

        Args:
            depth_spec (str | tuple | set | dict | list | None): Unscoped or
                targeted progressive specification.

        Returns:
            dict[str, dict[str, int]]: Growth counts for all three branches.

        Raises:
            ValueError: If a targeted dictionary contains another key.

        Notes:
            Delegated constructor/growth validation can also raise AssertionError
            for invalid route, conditioning or token-width/grid combinations.
            Creating candidate layers may allocate random initial weights; it does
            not perform training or migrate optimizer state.
        """

        targeted = isinstance(depth_spec, dict) and any(
            key in depth_spec for key in ("network", "classifier", "decoder")
        )
        # Split targeted growth across encoder, classifier, and decoder branches.
        if targeted:
            # Reject targeted keys outside the three architecture branches.
            if not all(
                key in ("network", "classifier", "decoder")
                for key in depth_spec
            ):
                raise ValueError(
                    "targeted depth_spec keys must be 'network', "
                    "'classifier', or 'decoder'."
                )
            classifier_spec = {
                "network": depth_spec.get("network", []), 
                "classifier": depth_spec.get("classifier", [])
            }
            decoder_spec = depth_spec.get("decoder", [])
        # Treat an unscoped specification as classifier-only growth.
        else:
            classifier_spec = depth_spec
            decoder_spec = []

        growth = DiTClassifier.add_depths(self, classifier_spec)
        dims, grids, flat_states = \
            DiTEncoderDecoder._get_encoder_feature_metadata(self)
        self.decoder.set_encoder_feature_metadata(dims, grids, flat_states)
        decoder_growth = self.decoder.add_depths(decoder_spec)["network"]
        DiTEncoderDecoder._validate_decoder_output(self)
        self.decoder_kwargs = deepcopy(self.decoder.get_config())
        self._init_config["decoder_kwargs"] = deepcopy(self.decoder_kwargs)

        return {
            "network": growth["network"], 
            "classifier": growth.get("classifier", {
                "before": self.clf_depth, 
                "added": 0, 
                "after": self.clf_depth
            }), 
            "decoder": decoder_growth
        }

    def add_depths(
        self, 
        depth_spec: str | tuple | set | dict | list | None 
    ) -> dict[str, dict[str, int]]:
        """Grow encoder, classifier, and decoder branches transactionally.

        Built models retain existing layers and variables. Empty branch requests
        remain no-ops. Build or call after growth to create appended weights.

        Ordinary specifications grow the encoder. Targeted mappings accept
        ``network``, ``classifier``, and ``decoder``. The full operation is
        validated and built on a configuration clone before this model changes,
        preventing an invalid later branch from leaving earlier branches grown.

        Args:
            depth_spec (str | tuple | set | dict | list | None): Unscoped or
                targeted progressive specification.

        Returns:
            growth (dict[str, dict[str, int]]): Integer before/added/after counts for all three
            branches.

        Raises:
            ValueError: If a target or layer name is unknown, or a branch
                violates its output topology.

        Notes:
            Delegated constructor/growth validation can also raise AssertionError
            for invalid route, conditioning or token-width/grid combinations.
            Creating candidate layers may allocate random initial weights; it does
            not perform training or migrate optimizer state.
        """

        targeted = isinstance(depth_spec, dict) and any(
            key in depth_spec for key in ("network", "classifier", "decoder")
        )
        # Invalid branch names remain errors even when their requests are empty.
        if targeted and not set(depth_spec) <= {"network", "classifier", "decoder"}:
            raise ValueError("targeted depth_spec keys must name network, classifier or decoder.")
        requests = depth_spec.values() if targeted else [depth_spec]
        # Empty requests leave every branch and its metadata untouched.
        if not any(spec is not None for request in requests
                   for spec in (request if isinstance(request, list) else [request])):
            return {
                name: {"before": depth, "added": 0, "after": depth}
                for name, depth in (("network", self.depth), ("classifier", self.clf_depth), 
                                    ("decoder", self.decoder.depth))
            }
        probe_config = self.get_config()
        probe_config["build"] = False
        probe = DiTEncoderDecoderClassifier.from_config(probe_config)
        probe._apply_depths(deepcopy(depth_spec))
        probe.build()

        return self._apply_depths(depth_spec)

    def add_class(self, source_network: object | None = None) -> None:
        """Grow encoder, classifier, and decoder class outputs together.

        Built models reject raw mutation; wrapper fitting and the continual
        learner reconstruct all class vocabularies with fixed architecture depth.

        Args:
            source_network (object | None): Optional already-expanded raw joint network used to
                initialize new EMA rows and output. Defaults to ``None``.

        Returns:
            None: Both label vocabularies and the classifier head grow by one,
            and their saved initialization configs record the current width.

        Raises:
            ValueError: The raw model is built or has a fixed class vocabulary.
        """

        DiTClassifier.add_class(self, source_network=source_network)
        # Use the matching source decoder to initialize its appended class column when supplied.
        self.decoder.add_class(
            source_network=(
                source_network.decoder if source_network is not None else None
            )
        )
        self._init_config["decoder_kwargs"]["num_classes"] = (
            self.decoder.num_classes
        )

    def predict_class(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor] | tuple[
            tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor
        ], 
        max_encoder_num: int | None = -1, 
        full_return: bool = False, 
        return_logits: bool = False, 
        training: bool | None = None
    ) -> tf.Tensor | tuple[
        tf.Tensor, 
        tf.Tensor | None, 
        list[tf.Tensor | None], 
        list[tf.Tensor | None], 
        list[tuple[tf.Tensor, tf.Tensor]]
    ]:
        """Classify encoder features or the decoder's final noise prediction.

        Args:
            inputs (tuple[tf.Tensor, ...]): Three- or four-tensor composite
                input.  The decoder image is ignored for feature-based
                classification and used when ``aggregate_from_noises=True``.
            max_encoder_num (int | None): Encoder loop stop; ``None`` uses the configured maximum and
                ``-1`` executes all stages. Defaults to ``-1``.
            full_return (bool): Include classifier condition, features, regularizers, and latent
                statistics. Defaults to ``False``.
            return_logits (bool): Append the same-pass logits dictionary to a full
                return, preserving existing tuple positions. Defaults to ``False``.
            training (bool | None): Keras execution mode: True enables training behavior such as dropout
                and normalization updates; False selects inference behavior; None inherits the enclosing
                Keras learning context. Variational sampling, when configured, remains active
                independently of this flag. Defaults to ``None``.

        Returns:
            tf.Tensor | tuple: Class probabilities ``[B,num_classes]`` or the
            same five-item full result as :meth:`DiTClassifier.predict_class`.

        Raises:
            ValueError: If ``inputs`` does not contain three or four tensors.

        Notes:
            Images/latents already use model coordinates. Noise follows decoder
            compute dtype; encoder/classifier features follow their own child
            policies, and class probabilities/auxiliary logits use variable dtype.
            Delegated shape/lookup failures propagate as ValueError or
            tf.errors.InvalidArgumentError; invalid resume depth raises
            AssertionError. Training consumes enabled stochastic streams, and
            configured Gaussian bottlenecks also sample during inference.
        """

        # Require the documented three- or four-tensor input form.
        if len(inputs) not in (3, 4):
            raise ValueError(
                "inputs must contain images, times, labels, and optionally "
                "decoder_images."
            )
        base_inputs = inputs[:3]
        # Reuse the ordinary classifier path when noise aggregation is disabled.
        if not self.aggregate_from_noises:
            return DiTClassifier.predict_class(
                self, 
                base_inputs, 
                max_encoder_num=max_encoder_num, 
                full_return=full_return, 
                return_logits=return_logits, 
                training=training
            )

        # Use the inferred encoder limit only when classification receives no explicit limit.
        max_encoder_num = (
            self.max_encoder_num
            if max_encoder_num is None
            else max_encoder_num
        )
        # Use an explicit teacher-forcing decoder image when a four-input tuple provides it.
        decoder_images = inputs[3] if len(inputs) == 4 else base_inputs[0]
        _, encoder_cond, encoder_features, _, _ = self.encode(
            base_inputs, 
            max_depth=max_encoder_num, 
            training=training 
        )
        decoder_encoder_features = encoder_features + [None] * (
            len(self.decoder.encoder_feature_dims) - len(encoder_features)
        )
        DiTEncoderDecoder._validate_decoder_features(
            self, decoder_encoder_features
        )
        decoder_outputs = self.decoder(
            (decoder_images, base_inputs[1], base_inputs[2]), 
            encoder_cond, 
            decoder_encoder_features, 
            full_return=False, 
            training=training 
        )
        noises = decoder_outputs["noises"]
        outputs = self.compute_class(
            encoder_features, 
            noises, 
            times=base_inputs[1], 
            labels=base_inputs[2], 
            return_logits=return_logits, 
            training=training
        )
        # Return the metadata mapping only when the caller requested it.
        if full_return:
            return outputs
        return outputs[0]

    def set_current_resolution(self, resolution: int | None = None) -> None:
        """Synchronize the active encoder and decoder resolutions.

        Args:
            resolution (int | None): Positive size divisible by both patch sizes. ``None`` restores each
                branch's configured image size. Defaults to ``None``.

        Returns:
            None: Encoder/classifier and decoder active resolutions are
            updated in place.

        Raises:
            AssertionError: The resolved resolution is nonpositive or is not divisible
                by either branch's patch size.

        Notes:
            Both divisibility checks run before changing either branch. Stored
            resolution scalars are updated; variables are not rebuilt and this
            method does not clear compiled function caches.
        """

        DiTEncoderDecoder.set_current_resolution(self, resolution)


# Demonstrate the default architecture on one native-size image.
if __name__ == "__main__":
    network = DiTEncoderDecoderClassifier()
    images = tf.zeros([1, network.image_size, network.image_size, network.channels])
    timesteps = tf.zeros([1], dtype=tf.int32)
    labels = tf.ones([1], dtype=tf.int32)
    outputs = network((images, timesteps, labels), training=False)
    print(tf.nest.map_structure(lambda value: value.shape if tf.is_tensor(value) else value, outputs))
