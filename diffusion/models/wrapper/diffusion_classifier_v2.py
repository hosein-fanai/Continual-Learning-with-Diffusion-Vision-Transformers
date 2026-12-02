"""Separate generator and discriminator optimization for diffusion classifiers.

DiffusionClassifierV2 shares one raw/EMA network pair while assigning disjoint
trainable groups to independent optimizers. Generator steps consume diffusion
objectives; discriminator steps consume primary, token, KL, and teacher-target
classifier objectives on null-conditioned clean or bounded-noise images.
The split fit runs these phases sequentially. The combined ``fit_joint``
entry point uses the joint classifier loss and steps both groups on each batch.

Importing defines the wrapper; direct execution demonstrates its default
compilation and a forward pass. Fitting mutates weights, optimizer slots, metric state, random streams,
and optionally persistent progressive topology. Runtime teachers retain the
independent frozen protocol inherited from DiffusionClassifier. A current noise
specialist supplies generator targets; a separate current classifier specialist
supplies discriminator targets alongside the previous student snapshot.
"""

import tensorflow as tf
from tensorflow.keras import callbacks, optimizers

from collections.abc import Mapping, Sequence
from contextlib import nullcontext

from common.gradients import apply_policy_gradients
from common.validation import require

from diffusion.models.wrapper import NetworkName
from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier
from diffusion.models.wrapper.diffusion_model import DiffusionModel


class DiffusionClassifierV2(DiffusionClassifier):
    """Split a classifier-capable diffusion network across two optimizers.

    The generator phase optimizes diffusion losses over all raw-network
    variables not assigned to the classifier group.  The discriminator phase
    optimizes classifier losses over the selected shared embeddings/main depths
    plus all classifier-branch/head variables.  :meth:`compile` clones the
    configured Keras optimizer so both groups have independent slot state.

    Initial split state is deliberately lazy: ``clf_trainable_variables`` and
    ``gen_trainable_variables`` are None, and ``_train_part``/``_test_part`` are
    None until a phase-specific fit/evaluate method is used.  ``compile`` builds
    the groups and optimizers.

    Attributes:
        clf_trainable_variables (list[tf.Variable] | None): Selected shared variables
            plus all classifier/head variables; None until compile/registration.
        gen_trainable_variables (list[tf.Variable] | None): Remaining raw trainables,
            disjoint by identity from the classifier group.
        gen_optimizer (tf.keras.optimizers.Optimizer): Compiled optimizer after compile.
        clf_optimizer (tf.keras.optimizers.Optimizer): Independent configuration clone
            with its own iteration counter and slots after compile.
        _train_part (str | None): Active training phase; initially None, reset to the
            neutral empty string after phase-specific fitting.
        _test_part (str | None): Active evaluation phase; phase evaluators retain
            their selection while phase-specific fitting resets it afterward.
        _active_trainable_variables (list[tf.Variable] | None): Temporary active fit
            group, cleared at every phase-fit exit.
        clf_train_noisified_max_timesteps (int): Exclusive classifier training cap;
            normalized zero means clean-only and constructor -1 means full horizon.
        clf_test_noisified_max_timesteps (int): Equivalent cap for discriminator
            evaluation, independent of progressive generator timestep bounds.
    """

    def __init__(
        self, 
        clf_loss_coef: float = 1., 
        clf_vars_embedding_ids: list[int] = [], 
        clf_vars_noise_part_ids: list[int] = [], 
        **kwargs: object
    ) -> None:
        """Configure separate generator and classifier optimization.

        This classifier variant assigns selected embedding and main-network
        depths to the classifier optimizer while the remaining variables use
        the generator optimizer. After progressive network growth, the original
        transformer ID specification is resolved again so negative IDs still
        select depths relative to the expanded network.

        V2 forces mask_by_nulls=False even if supplied through kwargs because its
        classifier explicitly uses null labels for every input. Its conditioning
        selector is therefore ``null_class_only`` and row selection remains disabled.
        Explicit ``all_classes`` is unsupported because this classifier phase
        always uses null conditioning. Both classifier noising caps accept
        zero or None for clean-only input and -1 for the full horizon; positive caps
        sample uniformly from [0, cap). CFG must be enabled on the raw network.

        Initializes phase selectors and generator/classifier variable-group metadata
        without fitting either phase. The inherited wrapper owns preprocessing and
        metric variable dtypes; each native layer retains its compute/variable policy.
        Independent phase optimizers are created later by compile.

        Args:
            clf_loss_coef (float): Multiplier applied to the classifier objective.
                Defaults to ``1.0``.
            clf_vars_embedding_ids (list[int | None]): Shared groups assigned to the
                classifier: 0 patch, 1 time, 2 label
                embedding, 3 main depth-zero label regularizer, 4 shared class token.
                A None item (for example [None]) expands IDs 0..4; the whole argument
                must remain an iterable. Empty [] selects no shared embedding.
                Available classifier-only tokens/heads are always included.
                Defaults to ``[]``.
            clf_vars_noise_part_ids (list[int]): Shared main depths assigned to the
                classifier. Positive IDs are 1..N;
                negatives normalize by id+N+1, so -1 selects depth N. Zero is invalid.
                Empty [] selects no shared depth; original negative IDs are re-resolved
                after progressive growth.
                Defaults to ``[]``.
            **kwargs (object): Constructor arguments forwarded to
                ``DiffusionClassifier`` and ``DiffusionModel``.  These include
                ``network=DiTClassifier(...)``,
                ``DiTEncoderDecoderClassifier(...)``, or
                ``UNetClassifier(...)``, classifier mask/train settings,
                EMA/schedule/CFG/loss/timestep/resize options, and Keras model
                keys ``name``, ``trainable`` and ``dtype``; unsupported names are rejected by Keras.
                clf_train_noisified_max_timesteps (int | None): Optional exclusive timestep cap
                    used while fitting the classifier part. ``None`` trains on
                    clean images at timestep 0; ``-1`` uses ``self.timesteps``.
                    Defaults to ``None``.
                clf_test_noisified_max_timesteps (int | None): Optional exclusive timestep cap
                    used while evaluating the classifier part. ``None`` evaluates
                    clean images at timestep 0; ``-1`` uses ``self.timesteps``.
                    Defaults to ``None``.

        Returns:
            None: The wrapper, variable selectors, and split-training state
            are initialized in place.

        Raises:
            ValueError: A V1-only clean, class-conditioned, or split-batch policy is supplied.
            AssertionError: Shared-variable selectors, classifier caps, or CFG requirements
                are invalid; inherited constructor checks may also fail.
            TypeError: A selector collection is not iterable, including a whole-argument
                None.
        """

        # V2 owns separate generator/classifier steps rather than V1's single-pass allocation.
        if kwargs.get("clf_train_batch_fraction", 0.) != 0.:
            raise ValueError("Positive clf_train_batch_fraction is supported only by DiffusionClassifier.")
        # V2's phase-specific corruption caps own its classifier input policy.
        if kwargs.get("clf_train_noisy_input_type", "noisy") != "noisy":
            raise ValueError(
                "clf_train_noisy_input_type='clean' is supported only by DiffusionClassifier; "
                "V2 uses its separate classifier noising caps."
            )
        # V2 always null-conditions classification and cannot honor CFG-label inputs.
        if kwargs.get("clf_train_class_input_type") not in (None, "null_class_only"):
            raise ValueError("V2 requires clf_train_class_input_type='null_class_only'.")
        kwargs["clf_train_class_input_type"] = "null_class_only"
        # V2 supplies unconditional labels explicitly, so CFG-null selection
        # would be an inert classifier mask.
        kwargs["mask_by_nulls"] = False
        super().__init__(
            clf_loss_coef=clf_loss_coef, 
            **kwargs
        )
        self._check_clfv2_assertions(locals())
        self._save_init_args(locals())

        self.clf_vars_embedding_ids = self.network._handle_ids(
            self.clf_vars_embedding_ids, 
            depth=None, 
            min_id=0, 
            max_id=4
        )
        self.clf_vars_noise_part_ids = self.network._handle_ids(
            self.clf_vars_noise_part_ids, 
            depth=self.network.depth, 
            min_id=1, 
            max_id=self.network.depth
        )
        self.network.set_max_encoder_num(max([
            self.network.max_encoder_num, 
            *self.clf_vars_noise_part_ids
        ]))

        object.__setattr__(self, "clf_trainable_variables", None)
        object.__setattr__(self, "gen_trainable_variables", None)
        object.__setattr__(self, "_active_trainable_variables", None)
        self._train_part = None
        self._test_part = None

    def _check_classifier_input_policy(self, local_vars: dict[str, object]) -> None:
        """Validate V2's fixed conditioning while preserving its ensemble option.

        V2 owns a separate classifier training step and corruption caps, so the
        joint V1 restriction on ensemble replacement does not apply. Common
        selector-value validation still runs in the base constructor.

        Args:
            local_vars (dict[str, object]): Normalized inherited constructor settings.

        Returns:
            None: The classifier phase retains its existing null-input behavior.

        Raises:
            AssertionError: A V1-only input policy bypasses the V2 constructor guard.
        """

        require(
            local_vars["clf_train_noisy_input_type"] == "noisy"
            and local_vars["clf_train_class_input_type"] == "null_class_only", 
            "V2 classifier inputs are controlled by its noising caps and null conditioning."
        )

    def _check_clfv2_assertions(self, local_vars: dict[str, object]) -> None:
        """Validate variable selectors and CFG after inherited cap validation.

        Embedding IDs must be None or within 0..4; a None item later expands to all
        groups. Main-depth IDs must be nonzero and within [-depth, depth], allowing
        later negative-index resolution. Shared classifier timestep caps have
        already been validated and normalized by DiffusionClassifier.

        Args:
            local_vars (dict[str, object]): Constructor namespace containing both
                clf_vars_*_ids iterables. The already initialized wrapper supplies
                network.depth and use_cfg.

        Returns:
            None: Valid configurations leave the namespace and wrapper unchanged.

        Raises:
            AssertionError: An embedding/depth ID is outside
                its accepted domain, or the raw network does not enable CFG.
            TypeError: A selector collection is not iterable, including a whole-argument
                None, or an ID cannot be compared numerically.
        """

        for id_ in local_vars["clf_vars_embedding_ids"]:
            require(
                id_ is None or 0 <= id_ <= 4 , 
                "clf_vars_embedding_ids can only include (None, 0, 1, 2, 3, 4)."
            )

        for id_ in local_vars["clf_vars_noise_part_ids"]:
            require(
                -self.network.depth <= id_ <= self.network.depth and id_ != 0, 
                "clf_vars_noise_part_ids items can only be in [-depth, 0) or [1, depth]."
            )

        require(
            self.use_cfg, 
            "DiffusionClassifierV2 requires CFG "
            "for its null-label classifier phase."
        )

    def _set_clf_variables(self) -> None:
        """Assemble variables owned by the classifier optimizer.

        Selected shared embeddings and main-network stages are added first,
        followed by every existing classifier depth, classifier-specific
        regularizer/token, and classifier-head variable.  Variables are kept in
        discovery order and deduplicated by object identity so overlapping
        selectors cannot apply a gradient twice.

        Stored entries are existing Keras/TensorFlow variable objects with their own
        shapes and policy variable dtypes. No values are cast, copied or optimized here.

        Args:
            None.

        Returns:
            None: ``clf_trainable_variables`` becomes ``list[tf.Variable]``.

        Raises:
            AttributeError: A raw network omits required classifier/embedding interface
                attributes.
                Supported optional attributes whose value is None are skipped.
        """

        object.__setattr__(self, "clf_trainable_variables", [])

        for embedding_id in self.clf_vars_embedding_ids:
            # Assign patch-embedding variables to the classifier optimizer for ID 0.
            if embedding_id == 0:
                self.clf_trainable_variables.extend(
                    self.network.patch_embedder.trainable_variables
                )
            # Assign an available time embedder for selector ID 1.
            if embedding_id == 1 and self.network.time_embedder is not None:
                self.clf_trainable_variables.extend(
                    self.network.time_embedder.trainable_variables
                )
            # Assign an available label embedder for selector ID 2.
            if embedding_id == 2 and self.network.label_embedder is not None:
                self.clf_trainable_variables.extend(
                    self.network.label_embedder.trainable_variables
                )
            # Assign the main label-regularizer head for selector ID 3.
            if embedding_id == 3 and self.network.labels_embed_reg is not None:
                self.clf_trainable_variables.extend(
                    self.network.labels_embed_reg.trainable_variables
                )
            # Assign the shared main class token for selector ID 4 when usable.
            if embedding_id == 4 and not self.network.classifier_only_cls_token and \
                    self.network.cls_token is not None:
                self.clf_trainable_variables.extend(
                    self.network.cls_token.trainable_variables
                )

        for layers_dict_id in self.clf_vars_noise_part_ids:
            for layer in self.network.layers_dicts[layers_dict_id-1].values():
                self.clf_trainable_variables.extend(
                    layer.trainable_variables
                )

        # Always train an available classifier-side label regularizer here.
        if self.network.clf_labels_embed_reg is not None:
            self.clf_trainable_variables.extend(
                self.network.clf_labels_embed_reg.trainable_variables
            )

        # Assign a classifier-only class token to the classifier optimizer.
        if self.network.classifier_only_cls_token and \
        self.network.cls_token is not None:
            self.clf_trainable_variables.extend(
                self.network.cls_token.trainable_variables
            )

        # Train either classifier-only or shared distillation token here.
        if self.network.distil_token is not None:
            self.clf_trainable_variables.extend(
                self.network.distil_token.trainable_variables
            )

        for clf_layers_dict in self.network.clf_layers_dicts:
            for layer in clf_layers_dict.values():
                self.clf_trainable_variables.extend(
                    layer.trainable_variables
                )

        self.clf_trainable_variables.extend(
            self.network.classifier.trainable_variables
        )

        # Keep the distillation softmax head in the classifier variable group.
        if self.network.distil_classifier is not None:
            self.clf_trainable_variables.extend(
                self.network.distil_classifier.trainable_variables
            )

        seen_variable_ids = set()
        unique_variables = []
        for variable in self.clf_trainable_variables:
            # Deduplicate shared Keras variables by object identity.
            if id(variable) not in seen_variable_ids:
                seen_variable_ids.add(id(variable))
                unique_variables.append(variable)

        object.__setattr__(self, "clf_trainable_variables", unique_variables)

    def _set_gen_variables(self) -> None:
        """Assign all remaining raw-network variables to the generator group.

        Stored variables retain their existing Keras variable dtypes and shapes. The
        list is rebuilt by object identity; no variable values are updated.

        Args:
            None.

        Returns:
            None: ``gen_trainable_variables`` contains every network trainable
            variable whose object identity is absent from the classifier group.

        Raises:
            AssertionError: If classifier variables have not been initialized.
        """

        require(self.clf_trainable_variables is not None, None)

        clf_variable_ids = {id(v) for v in self.clf_trainable_variables}

        object.__setattr__(self, "gen_trainable_variables", [])
        for v in self.network.trainable_variables:
            # Assign every variable not owned by the classifier to the generator.
            if id(v) not in clf_variable_ids:
                self.gen_trainable_variables.append(v)

    def _switch_train_part(self, part_name: str) -> None:
        """Select a training phase and invalidate the cached train function.

        Args:
            part_name (str): Conventionally ``"generator"`` or
                ``"discriminator"``; validation occurs in :meth:`train_step`.

        Returns:
            None: Re-selecting the active name leaves the cache intact.

        Raises:
            This state/cache setter raises no explicit exceptions and does not validate the phase
                name.
        """

        # Retrace training only when switching optimizer phases.
        if self._train_part != part_name:
            self._train_part = part_name
            self.train_function = None

    def _switch_test_part(self, part_name: str) -> None:
        """Select an evaluation phase and invalidate the cached test function.

        Args:
            part_name (str): Conventionally ``"generator"`` or
                ``"discriminator"``.

        Returns:
            None: The active test phase is updated in place.

        Raises:
            This state/cache setter raises no explicit exceptions and does not validate the phase
                name.
        """

        # Retrace evaluation only when switching metric phases.
        if self._test_part != part_name:
            self._test_part = part_name
            self.test_function = None

    def _register_optimizer_variables(self) -> None:
        """Refresh split variable groups after progressive depth growth.

        The original ``clf_vars_noise_part_ids`` constructor values are passed
        through the network's legacy ID handler again at the new transformer
        depth. Consequently negative IDs keep their relative meaning after
        layers are appended. Generator variables are registered with the
        generator optimizer and classifier variables with the classifier
        optimizer without replacing either optimizer.

        Prunes replaced variable identities from historical groups, rebuilds current
        classifier/generator groups and extends each independent optimizer registry.
        An optimizer object may be replaced while retaining compatible state. Also
        refreshes the active group when a phase is running; no gradient step is taken.

        Args:
            None.

        Returns:
            None: Variable groups and optimizer variable registries are
            updated in place.

        Raises:
            ValueError: Delegated optimizer registration cannot reconstruct a compatible optimizer
                registry/state. Native variable-group selection and serialization errors propagate;
                this operation can already have changed groups before a later optimizer fails.
        """

        previous_group_ids = {
            id(variable) for variable in (
                *(self.clf_trainable_variables or ()), 
                *(self.gen_trainable_variables or ())
            )
        }

        self.clf_vars_noise_part_ids = self.network._handle_ids(
            self._init_config["clf_vars_noise_part_ids"], 
            depth=self.network.depth, 
            min_id=1, 
            max_id=self.network.depth
        )
        self.network.set_max_encoder_num(max([
            self.network.max_encoder_num, 
            *self.clf_vars_noise_part_ids
        ]))
        self._set_clf_variables()
        self._set_gen_variables()

        current_network_ids = {id(variable) for variable in self.network.weights}
        obsolete_group_ids = previous_group_ids - current_network_ids
        # Keras 2.10 registers variables assigned through selection lists as direct
        # wrapper weights, but replacing a list does not remove its old variables.
        # Drop only replaced raw-network variables; retain ordinary weight ordering
        # and every unrelated wrapper/teacher/optimizer variable.
        if obsolete_group_ids:
            for attribute in ("_trainable_weights", "_non_trainable_weights"):
                # Remove obsolete references only from legacy weight lists that exist.
                if hasattr(self, attribute):
                    object.__setattr__(self, attribute, [
                        value for value in getattr(self, attribute)
                        if id(value) not in obsolete_group_ids
                    ])

        gen_optimizer = super()._register_optimizer_variables(
            getattr(self, "gen_optimizer", getattr(self, "optimizer", None)), 
            self.gen_trainable_variables
        )
        clf_optimizer = super()._register_optimizer_variables(
            getattr(self, "clf_optimizer", None), 
            self.clf_trainable_variables
        )
        # Retain the generator optimizer returned by registry reconstruction.
        if gen_optimizer is not None:
            self.gen_optimizer = gen_optimizer
        # Retain the classifier optimizer returned by registry reconstruction.
        if clf_optimizer is not None:
            self.clf_optimizer = clf_optimizer

        # Refresh the active phase reference after rebuilding variable groups.
        if self._train_part == "generator":
            object.__setattr__(self, "_active_trainable_variables", self.gen_trainable_variables)
        # Keep discriminator growth aligned with its refreshed variable group.
        elif self._train_part == "discriminator":
            object.__setattr__(self, "_active_trainable_variables", self.clf_trainable_variables)

    def _is_prepared_dataset_spec(self, element_spec: object) -> bool:
        """Recognize phase-specific mapped dataset structures.

        Args:
            element_spec (object): ``tf.data.Dataset.element_spec`` value.

        Returns:
            bool: True for seven-tensor generator data or five-or-more-tensor
            discriminator data. A raw provenance triple remains unprepared.

        Raises:
            This tuple/list arity predicate raises no explicit exceptions; tensor contents are not
                inspected.
        """

        # Non-sequence specifications still need phase-specific preparation.
        if not isinstance(element_spec, (tuple, list)):
            return False

        # Discriminator preparation has five base tensors; generator preparation has seven.
        minimum_length = 5 if self._test_part == "discriminator" else 7

        return len(element_spec) >= minimum_length

    def _prepare_discriminator_batch(
        self, 
        inputs: tuple[tf.Tensor, ...], 
        noisified_max_timesteps: int | None, 
        training: bool = True
    ) -> tuple[
            tuple[tf.Tensor, ...], 
            tf.Tensor | tuple[tf.Tensor, ...] | None, 
            tf.Tensor | None
        ]:
        """Separate V2 discriminator tensors, teacher target, and provenance.

        The prepared tuple is (t, x_t, null_labels, classes, clean_images): int32 [B]
        times, floating [B,H,W,C] images, uint8 [B] null IDs, original integer-dtype [B]
        classes, and floating [B,H,W,C] clean model-coordinate images. Image dtype follows
        preprocess and optional resize. Teacher scores are floating [B,Ct] per role;
        replay provenance retains its input bool/numeric [B] dtype. A None/zero noising
        cap means exact clean classifier input. Raw preparation may advance streams.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw image/class data with optional
                replay mask, or its mapped discriminator representation.
            noisified_max_timesteps (int | None): Phase-specific noising cap.
                This required argument has no default; None or zero selects exact clean inputs,
                otherwise it is the exclusive [0, cap) noising upper bound.
            training (bool): Select the classifier-teacher training cap when True,
                evaluation cap otherwise. Teachers remain frozen. Defaults to True.

        Returns:
            tuple: Five student tensors, optional probabilities from one teacher
            or a previous/current role tuple, and optional replay mask.

        Raises:
            ValueError: If a mapped or raw structure has an invalid arity.
        """

        replay_mask = None
        # Decode the exact tensor contract emitted by mapped preprocessing.
        if self.map_preprocess and len(inputs) not in (2, 3):
            expected_length = 5 + int(self.use_classifier_distil)
            # Treat one final mapped tensor as replay provenance.
            if len(inputs) == expected_length + 1:
                inputs, replay_mask = inputs[:-1], inputs[-1]
            # Reject mapped arities that cannot be decoded unambiguously.
            elif len(inputs) != expected_length:
                raise ValueError(
                    "Mapped V2 discriminator batches must contain five "
                    "student tensors, an optional teacher target, and an "
                    "optional final replay mask."
                )

            prepared_inputs = inputs
            # Extract the teacher target from mapped teacher-enabled batches.
            if self.use_classifier_distil:
                prepared_inputs, teacher_labels = (
                    prepared_inputs[:-1], prepared_inputs[-1]
                )
            # Keep ordinary mapped batches teacher-free.
            else:
                teacher_labels = None
        # Prepare raw supervised batches inside the discriminator step.
        else:
            raw_inputs = inputs
            # Separate optional replay provenance from the raw input pair.
            if len(inputs) == 3:
                raw_inputs, replay_mask = inputs[:2], inputs[-1]
            # Reject every raw structure outside the pair-or-triple contract.
            elif len(inputs) != 2:
                raise ValueError(
                    "Raw V2 discriminator batches must contain images, "
                    "classes, and optional replay provenance."
                )

            prepared_inputs = self.prep_clfv2_inputs(
                raw_inputs, 
                noisified_max_timesteps, 
                return_x0=True
            )
            # Score a frozen teacher only when classifier distillation is active.
            teacher_labels = self._predict_teacher_labels(
                prepared_inputs[1], 
                prepared_inputs[0], 
                prepared_inputs[2], 
                clean_images=prepared_inputs[4], 
                training=training
            ) if self.use_classifier_distil else None

        return prepared_inputs, teacher_labels, replay_mask

    def _fit_selected_part(
        self, 
        part_name: str, 
        progressive: bool, 
        fit_kwargs: dict[str, object]
    ) -> callbacks.History:
        """Fit one optimizer phase and always restore neutral wrapper state.

        Temporarily assigns the selected optimizer and active variable list for both
        training/evaluation dispatch. After success or failure it clears both phase
        selectors to the empty string, restores gen_optimizer as self.optimizer, and
        clears the active variable override. This is cleanup to idle state, not a
        restoration of a formerly active phase. Completed training updates remain.

        Args:
            part_name (str): ``"generator"`` or ``"discriminator"``.
            progressive (bool): Use the progressive curriculum trainer when
                true, otherwise use ordinary Keras fitting.
            fit_kwargs (dict[str, object]): Arguments for the selected fit API.

        Returns:
            tf.keras.callbacks.History: History returned by the selected fit.

        Raises:
            ValueError: If ``part_name`` is not a supported optimizer phase.
        """

        # Select the optimizer and live variable group for the requested phase.
        if part_name == "generator":
            optimizer = self.gen_optimizer
            variables = self.gen_trainable_variables
        # Select the independently cloned classifier optimizer.
        elif part_name == "discriminator":
            optimizer = self.clf_optimizer
            variables = self.clf_trainable_variables
        # Reject internal phase names that would silently skip optimization.
        else:
            raise ValueError(
                "part_name must be 'generator' or 'discriminator'."
            )

        self._switch_train_part(part_name)
        self._switch_test_part(part_name)
        self.optimizer = optimizer
        object.__setattr__(self, "_active_trainable_variables", variables)

        try:
            # Route curriculum arguments to the actual progressive trainer.
            if progressive:
                return super().fit_progressively(**fit_kwargs)
            return super().fit(**fit_kwargs)
        finally:
            self._switch_train_part("")
            self._switch_test_part("")
            self.optimizer = self.gen_optimizer
            object.__setattr__(self, "_active_trainable_variables", None)

    @property
    def clf_vars_names(self) -> list[str]:
        """Return TensorFlow names assigned to classifier optimization.

        Args:
            None.

        Returns:
            list[str]: Empty before variable groups are built; otherwise names
            in ``clf_trainable_variables`` order.

        Raises:
            This accessor raises no explicit exceptions; an uninitialized group returns an empty
                list. Errors from the native variable-name resolver propagate for an initialized
                group.
        """

        # Report an empty classifier group before variable partitioning.
        if self.clf_trainable_variables is None:
            return []

        return self.network.get_variables_names(self.clf_trainable_variables)

    @property
    def gen_vars_names(self) -> list[str]:
        """Return TensorFlow names assigned to generator optimization.

        Args:
            None.

        Returns:
            list[str]: Empty before variable groups are built; otherwise names
            in ``gen_trainable_variables`` order.

        Raises:
            This accessor raises no explicit exceptions; an uninitialized group returns an empty
                list. Errors from the native variable-name resolver propagate for an initialized
                group.
        """

        # Report an empty generator group before variable partitioning.
        if self.gen_trainable_variables is None:
            return []

        return self.network.get_variables_names(self.gen_trainable_variables)

    def compile(self, **kwargs: object) -> None:
        """Compile both phases and clone an independent classifier optimizer.

        Rebuilds the disjoint variable groups after inherited compilation creates
        all metric trackers. The classifier optimizer receives configuration only, not
        the generator optimizer's learned slots or iteration count. Recompilation
        therefore resets classifier optimizer state and all wrapper metric accumulators.

        Args:
            **kwargs (object): Forwarded through DiffusionClassifier and DiffusionModel to
                Keras,
                empty by default. loss defaults to "mse" and an omitted optimizer uses
                Keras optimizer="rmsprop". Explicit optimizer instances or serializable
                names/configs must support Keras serialization for classifier cloning.
                run_eagerly, steps_per_execution, jit_compile where supported, metrics,
                weighted_metrics, and loss_weights retain Keras defaults when omitted.

        Returns:
            None: ``gen_optimizer`` references the compiled optimizer and
            ``clf_optimizer`` is a newly deserialized optimizer of the same
            configuration with independent iterations/slots.

        Raises:
            ValueError: A selected optimizer is the same object as another training owner's
                optimizer, or shares its iteration variable.
            Errors from inherited compilation, variable selection or Keras optimizer
                serialization/deserialization propagate. Generator compilation can succeed before
                classifier-optimizer construction fails.
        """

        super().compile(**kwargs)

        self._set_clf_variables()
        self._set_gen_variables()

        self.gen_optimizer = self.optimizer
        self.clf_optimizer = optimizers.deserialize(
            optimizers.serialize(self.optimizer)
        )

    def call_network(
        self, 
        x_t: tf.Tensor, 
        t_batch: tf.Tensor, 
        cond_labels: tf.Tensor, 
        uncond_labels: tf.Tensor | None = None, 
        scale: float | None = None, 
        network_name: NetworkName = "raw", 
        training: bool = False, 
        **kwargs: object
    ) -> tuple[tuple[object, object | None], ...]:
        """Run the V2 denoiser, or the full classifier forward during a joint fit.

        Uses predict_noise when available and otherwise the network call interface.
        Classifier objectives run separately through predict_class in discriminator
        steps. Mapping and positional full-return formats are both supported.

        Native input images are real-floating model coordinates [B,H,W,C]; time and
        condition tensors are integer [B]. Noise [B,H,W,C], auxiliary probabilities
        [B,K] and matching latent mean/log-variance pairs [B,...] retain their native
        producer dtypes. training=True can advance stochastic/normalization state;
        this method performs no optimizer or EMA update.

        Args:
            x_t (tf.Tensor): Noisy images [B, H, W, C] at the active resolution.
            t_batch (tf.Tensor): Integer diffusion timestep IDs [B].
            cond_labels (tf.Tensor): Conditional or dropped/null network label IDs [B].
            uncond_labels (tf.Tensor | None): Null condition IDs [B], needed when CFG
                and a non-None scale request the second pass.
                Defaults to ``None``.
            scale (float | None): Non-None requests a null pass when CFG is enabled;
                guidance combination occurs later in inherited denoise.
                Defaults to ``None``.
            network_name (NetworkName | Literal["teacher"]): raw, ema, or runtime
                teacher selected through get_network; disabled EMA falls back to raw.
                Defaults to ``'raw'``.
            training (bool): Mode forwarded to the selected denoiser.
                Defaults to ``False``.
            **kwargs (object): During joint training or validation,
                ``return_logits`` is forwarded to the inherited classifier
                forward. The denoiser-only path accepts no additional options.

        Returns:
            tuple: Three conditional/null pairs: (noises_c, noises_u),
            (regularizers_c, regularizers_u), and (latent_pairs_c, latent_pairs_u).
            Noise tensors are [B, H, W, C]. Without the second pass, noises_u and
            regularizers_u are None and latent_pairs_u is an empty list.
            In joint mode the inherited classifier returns its complete tuple,
            including the class predictions and optional logits.

        Raises:
            TypeError: Extra keyword arguments were supplied on the denoiser-only
                path, or joint mode received a keyword the classifier does not accept.
            ValueError: get_network rejects an unknown or unattached selector. Native denoiser
                execution and full-return mapping/tuple-unpacking errors propagate.
        """

        # The joint step requests the complete native denoiser and classifier outputs.
        if self._train_part == "joint" or self._test_part == "joint":
            return super().call_network(
                x_t, 
                t_batch, 
                cond_labels, 
                uncond_labels, 
                scale, 
                network_name=network_name, 
                training=training, 
                **kwargs
            )
        
        # Outside the combined mode the V2 denoiser accepts only its original options.
        if kwargs:
            raise TypeError(f"Unknown V2 denoiser options: {sorted(kwargs)}")
        
        network = self.get_network(network_name)


        def run_network(labels: tf.Tensor) -> tuple[object, object, object]:
            """Run one label-conditioned denoiser pass and normalize its auxiliary outputs.

            The returned noise tensor is real-floating in native output dtype; auxiliary
            probabilities are [B,K] and latent pairs contain matching [B,...] mean/log-variance
            tensors in their producer dtypes. The captured training flag controls native
            layer side effects; no gradient or metric update occurs in this adapter.

            Args:
                labels (tf.Tensor): Integer condition IDs [B] corresponding to the captured
                    image/timestep batch and selected raw/EMA/teacher network.

            Returns:
                tuple: Noise/image prediction [B, H, W, C], regularizer prediction list,
                and latent mean/log-variance pairs. Mapping outputs missing optional
                lists supply empty lists; positional full-return outputs are unpacked.

            Raises:
                No independent validation is added. Native predict_noise/call execution errors
                    propagate, as do missing noises keys or malformed positional full-return outputs.
            """

            predict_noise = getattr(network, "predict_noise", network)
            outputs = predict_noise(
                (x_t, t_batch, labels), 
                full_return=True, 
                training=training
            )
            # Composite noise predictors expose named outputs; positional predictor tuples follow
            # below.
            if isinstance(outputs, Mapping):
                return (
                    outputs["noises"], 
                    outputs.get("regs_list", []), 
                    outputs.get("z_vals_list", [])
                )

            noises, *_, regs_list, z_vals_list = outputs

            return noises, regs_list, z_vals_list


        # Direct V2 teacher inference can also be traced from a CPU input worker.
        with self._teacher_inference_scope(network) if network_name == "teacher" else nullcontext():
            noises_c, regs_c, z_vals_c = run_network(
                cond_labels
            )
            noises_u, regs_u, z_vals_u = run_network(
                uncond_labels
            ) if self.use_cfg and scale is not None else (None, None, [])

        return (
            (noises_c, noises_u), 
            (regs_c, regs_u), 
            (z_vals_c, z_vals_u)
        )

    def apply_grads(
        self, 
        tape: tf.GradientTape, 
        loss: tf.Tensor, 
        variables: list[tf.Variable] | None = None
    ) -> None:
        """Apply one phase's gradients to its selected variable group.

        loss is a rank-zero floating tensor computed under the policy's stable loss
        dtype. Variable objects retain their individual dtypes/shapes; no tensor copy
        is made. The classifier optimizer is selected when the discriminator phase is
        active or variables is exactly clf_trainable_variables; otherwise the generator
        optimizer is selected. Gradient application changes only those variables and
        the selected optimizer's iteration/slot state.

        Args:
            tape (tf.GradientTape): Tape that recorded ``loss``.
            loss (tf.Tensor): Scalar phase objective.
                Rank-zero floating tensor; wrapper losses use self.dtype_policy.variable_dtype.
            variables (list[tf.Variable] | None): Raw variables to update. None uses a
                nonempty active group or falls
                back to generator variables. The classifier optimizer is selected by
                discriminator phase or identity with self.clf_trainable_variables;
                another explicit sequence outside that phase uses the generator optimizer.
                Defaults to ``None``.
                Each entry is a live Keras/TensorFlow variable with its own shape and variable dtype; no
                image-array shape applies.

        Returns:
            None: Gradients are applied through the active phase optimizer.

        Raises:
            ValueError: The selected nonempty phase-variable group is wholly disconnected from loss.
                Empty groups are no-ops. GradientTape and selected-optimizer errors propagate;
                dynamic loss scaling may skip nonfinite updates.
        """

        # Both optimizers consume the same joint forward on their disjoint native variables.
        if self._train_part == "joint" and variables is None:
            apply_policy_gradients(tape, self.gen_optimizer, loss, self.gen_trainable_variables)
            apply_policy_gradients(tape, self.clf_optimizer, loss, self.clf_trainable_variables)

            return
        
        # Fall back to generator variables for direct generator-step calls.
        if variables is None:
            variables = self._active_trainable_variables or self.gen_trainable_variables

        # Use the classifier optimizer for its active phase or exact variable-group object.
        optimizer = self.clf_optimizer if (
            self._train_part == "discriminator" or 
            variables is self.clf_trainable_variables
        ) else self.gen_optimizer
        apply_policy_gradients(
            tape, 
            optimizer, 
            loss, 
            variables
        )

    def update_ema(
        self, 
        variables: list[tf.Variable] | None = None
    ) -> bool:
        """Decay the selected optimizer group's EMA weights and mutable network state.

        All raw nontrainable variables are appended to an explicit/default group so
        batch-normalization state changed during either phase can follow the student.
        EMA uses the inherited exponential update, not a direct state copy.

        All raw non-trainable variables are appended to the selected phase variables
        so BatchNormalization and other non-trainable state also participate in the
        base EMA synchronization policy. variables=None selects the active discriminator
        group, or the generator group in all other phases.

        Selected entries remain Keras/TensorFlow variables with their individual shapes
        and variable dtypes. The base helper decays floating state and copies selected
        nonfloating state exactly; optimizer iterations and random streams do not advance.

        Args:
            variables (list[tf.Variable] | None): Raw variables to include. None selects
                the classifier group in discriminator mode and the generator group
                otherwise. An explicit empty list still updates nontrainable state.
                Defaults to ``None``.

        Returns:
            bool: False when EMA is disabled, otherwise True after the inherited update.
            With uninitialized None groups the base helper selects all weights.

        Raises:
            AssertionError: Raw and EMA weight lists differ in length.
        """

        # With no explicit EMA selection, choose the currently active optimizer phase.
        if variables is None:
            # Discriminator steps decay classifier weights; all other steps default to generator
            # weights.
            variables = self.clf_trainable_variables \
                        if self._train_part == "discriminator" \
                        else self.gen_trainable_variables

        # A shared fit has updated both sets of raw weights before this single EMA step.
        if self._train_part == "joint":
            return super().update_ema()
        
        # Batch-normalization state can change during either phase despite not
        # belonging to either optimizer's trainable-variable group.
        if variables is not None:
            variables = [
                *variables, 
                *self.network.non_trainable_variables
            ]

        return super().update_ema(variables)

    def prep_clfv2_inputs(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor], 
        noisified_max_timesteps: int | None, 
        return_x0: bool = False
    ) -> tuple[tf.Tensor, ...]:
        """Prepare clean or bounded-noise inputs for a classifier-only phase.

        Numeric external images are [B,H,W,C] or [B,H,W] before channel insertion;
        sparse labels are integer [B]. preprocess casts images to policy variable dtype;
        optional resize follows tf.image.resize's dtype, which noise then preserves.
        Output times are int32 [B], null conditions are uint8 [B], mapped classes retain
        the label integer dtype, and optional x0 is the floating clean model-coordinate
        batch. None/zero cap bypasses corruption and random draws. Nonzero corruption
        advances the noising streams; CFG label dropout is not performed.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor]): Clean external pixels [B,H,W,C] and sparse
                dataset labels [B]; dynamic
                labels are remapped through seen_classes before returning class targets.
            noisified_max_timesteps (int | None): Exclusive classifier noising cap,
                independent of active generator bounds.
                None and zero keep images clean with zero timesteps; a positive bound
                draws [0, bound). Constructor -1 is normalized before reaching this helper;
                passing -1 directly is invalid.
                This required argument has no default; None and zero disable noising and return clean
                images with zero int32 times.
            return_x0 (bool): Append the resized clean images for an ensemble
                loss that performs its own noising.
                Defaults to ``False``.

        Returns:
            tuple[tf.Tensor, ...]: Integer timesteps ``[B]``, clean/noisy images
            at active resolution, uint8 null labels ``[B]``, and mapped
            zero-based classes ``[B]``. Resized clean images are appended when
            ``return_x0=True``.

        Raises:
            ValueError: Preprocessing, dynamic class mapping or requested noising bounds are
                invalid.
            tf.errors.InvalidArgumentError: Dataset labels are unseen or resizing/noising operations
                reject the runtime tensor shapes. Input must unpack to an image/label pair.
        """

        x0, labels = inputs
        x0 = self.preprocess(x0)
        # Raw grayscale batches may omit their singleton channel axis.
        if x0.shape.rank == 3:
            x0 = x0[..., None]

        # Resize classifier inputs only when the curriculum selects a non-native resolution.
        x0 = tf.image.resize(x0, 
            size=(
                self._current_resolution, 
                self._current_resolution
            ), 
            method=self.resize_method, 
            antialias=self.resize_antialias
        ) if self._current_resolution != self.image_size else x0

        classes = self._map_classes(labels)
        labels = classes + int(self.use_cfg)
        uncond_labels = tf.zeros_like(labels, dtype=tf.uint8)

        # Noisify classifier inputs within the configured timestep cap.
        if noisified_max_timesteps is not None and \
        noisified_max_timesteps != 0:
            x_t, _, t = self.noisify(
                x0, 
                # Classifier caps define [0, cap) independently
                # of any active progressive generator interval.
                min_timesteps=0, 
                max_timesteps=noisified_max_timesteps
            )
        # Use clean inputs at timestep zero when None selects clean-only mode.
        else:
            x_t = x0
            t = tf.zeros_like(
                labels, 
                dtype=tf.int32
            )

        outputs = (t, x_t, uncond_labels, classes)

        # Append clean inputs only when an ensemble objective needs its own noising source.
        return (*outputs, x0) if return_x0 else outputs

    def prep_inputs_map(
        self, 
        x0: tf.Tensor, 
        labels: tf.Tensor, 
        replay_mask: tf.Tensor | None = None
    ) -> tuple[tf.Tensor, ...]:
        """Prepare one generator or discriminator input-pipeline batch.

        The discriminator route is selected only when _test_part='discriminator'.
        Other states use the base diffusion adapter and discard replay provenance.
        Discriminator preprocessing uses the test cap only when _preprocess_training
        is explicitly False; other values use the training cap.

        Generator output dtypes/shapes follow DiffusionModel.prep_inputs_map. The
        discriminator starts with (int32 times [B], floating x_t [B,H,W,C], uint8 null
        labels [B], integer classes [B], floating clean x0 [B,H,W,C]), followed by
        optional floating teacher scores [B,Ct] or a role tuple and unchanged bool/numeric
        replay provenance [B]. Raw preprocessing may consume saved random streams.

        Args:
            x0 (tf.Tensor): Clean image batch.
                Numeric raw external images [B,H,W,C] or [B,H,W]; preprocessing converts them to model
                coordinates and policy variable dtype before optional resizing.
            labels (tf.Tensor): Dataset class labels.
                Sparse integer dataset IDs [B]; integer dtype is preserved by dynamic mapping before
                network-specific casting.
            replay_mask (tf.Tensor | None): Optional per-row replay
                provenance supplied by the continual learner.
                Defaults to ``None``.

        Returns:
            tuple[tf.Tensor, ...]: Seven diffusion tensors plus an optional noise-teacher
            prediction/mask
            pair for the generator,
            or five classifier tensors (including clean images) with optional
            teacher probabilities and final replay provenance for the
            discriminator.

        Raises:
            ValueError: Delegated generator/classifier preprocessing or teacher inference rejects
                its input contract. TensorFlow class-map, noising and teacher-output assertion
                failures propagate during dataset iteration.
        """

        # Combined batches retain both diffusion tensors and classifier targets.
        if self._test_part == "joint":
            return super().prep_inputs_map(x0, labels, replay_mask)
        
        # Generator loss does not consume KD provenance; accept and discard it.
        if self._test_part != "discriminator":
            return DiffusionModel.prep_inputs_map(self, x0, labels)

        # Validation uses the classifier test cap; 
        # training/default preprocessing uses the training cap.
        max_timesteps = self.clf_test_noisified_max_timesteps if self._preprocess_training is False \
                        else self.clf_train_noisified_max_timesteps
        prepared_inputs = self.prep_clfv2_inputs(
            (x0, labels), 
            max_timesteps, 
            return_x0=True
        )

        # Append the frozen target before final replay provenance, matching the
        # joint classifier wrapper's unambiguous mapped-batch ordering.
        if self.use_classifier_distil:
            teacher_labels = self._predict_teacher_labels(
                prepared_inputs[1], 
                prepared_inputs[0], 
                prepared_inputs[2], 
                clean_images=prepared_inputs[4], 
                training=self._preprocess_training is not False
            )
            prepared_inputs = (*prepared_inputs, teacher_labels)

        # Append replay provenance only when the input batch provides it.
        return prepared_inputs if replay_mask is None else (
            *prepared_inputs, 
            replay_mask
        )

    def merge_result_dicts(
        self: "DiffusionClassifierV2", 
        dicts: Sequence[Mapping[str, object] | None], 
        names: Sequence[str] = ("generator", "discriminator")
    ) -> dict[str, object]:
        """Merge phase result dictionaries, prefixing colliding metric names.

        Names align one-to-one with input mappings, including absent phases.
        Any number of phases is supported with explicit names. Input mappings
        are left unchanged; metric values (including history lists) are shared
        with the returned dictionary.

        Args:
            dicts (Sequence[Mapping[str, object] | None]): Result mappings with
                string metric keys. None entries represent absent phases.
            names (Sequence[str]): Prefix for each mapping. Defaults to
                ``("generator", "discriminator")`` for two-phase results.
                Defaults to ``('generator', 'discriminator')``.

        Returns:
            results (dict[str, object]): Merged values. A key appearing in more than one
            mapping becomes ``"<phase>_<key>"`` for each phase; unique keys are
            unchanged.  All-None input returns an empty dictionary.

        Raises:
            TypeError: A retained result is not a mapping, or its metric keys
                or phase name are not strings.
            ValueError: Input and name counts differ, or prefixing produces
                a duplicate output key that would overwrite another metric.
        """

        # Require one phase name for every supplied result mapping.
        if len(dicts) != len(names):
            raise ValueError(
                "Each phase result must have exactly one aligned name."
            )
        # Metric prefixes must be strings before keys are constructed.
        if any(not isinstance(name, str) for name in names):
            raise TypeError("Phase names must be strings.")

        phases = []
        key_counts: dict[str, int] = {}
        for result, name in zip(dicts, names):
            # Absent results keep their name slot but contribute no metrics.
            if result is None:
                continue

            # Retained phase results must map string metric names to values.
            if not isinstance(result, Mapping) or any(
                not isinstance(key, str) for key in result
            ):
                raise TypeError(
                    "Phase results must be mappings with string metric keys."
                )

            phases.append((result, name))

            for key in result:
                key_counts[key] = key_counts.get(key, 0) + 1

        merged_dict: dict[str, object] = {}
        for result, name in phases:
            for key, value in result.items():
                output_key = f"{name}_{key}" if key_counts[key] > 1 else key

                # Reject generated metric-name collisions before overwriting a result.
                if output_key in merged_dict:
                    raise ValueError(
                        f"Merged metric name {output_key!r} is ambiguous; "
                        "use distinct phase names or rename the conflicting metric."
                    )

                merged_dict[output_key] = value

        return merged_dict

    def fit_joint(self, **kwargs: object) -> callbacks.History:
        """Fit denoising and classification together on each training batch.

        Both independent optimizers receive gradients of the same loss on
        their respective variable groups. Validation supplied to this fit
        uses the joint test step. The prior train and test selectors are
        restored on return or on error.

        Args:
            **kwargs: Keyword arguments for the inherited classifier fit,
                including ``x``, ``epochs``, ``validation_data`` and
                ``denoiser_warmup_epochs``. Compile the wrapper before fitting.

        Returns:
            tf.keras.callbacks.History: Joint training and validation history.
        """

        old_train, old_test = self._train_part, self._test_part
        self._switch_train_part("joint")
        self._switch_test_part("joint")

        try:
            return super().fit(**kwargs)
        finally:
            self._switch_train_part(old_train)
            self._switch_test_part(old_test)

    def _classifier_inputs(self, prepared: tuple[tf.Tensor, ...], training: bool) -> tuple[tf.Tensor, tf.Tensor]:
        """Select images and timestep IDs from the ``prepared`` diffusion batch.

        During joint ``training`` with a zero classifier noise cap, return the
        clean images and all-zero timestep IDs. Otherwise use the parent
        classifier's clean/noisy input selection for the current phase.
        """

        # A missing V2 cap has always meant clean, timestep-zero classifier supervision.
        if self._train_part == "joint" and training and self.clf_train_noisified_max_timesteps == 0:
            return prepared[0], tf.zeros_like(prepared[2])
        
        return super()._classifier_inputs(prepared, training=training)

    def fit_generator(self, **kwargs: object) -> callbacks.History:
        """Fit only the generator variable group with diffusion objectives.

        Args:
            **kwargs (object): Forwarded to ``DiffusionModel.fit`` and ultimately Keras
                ``fit``.  Standard keys include ``x``, ``y``, ``batch_size``,
                ``epochs``, ``verbose``, ``callbacks``, ``validation_data``,
                ``shuffle``, ``steps_per_epoch``, and ``validation_steps``.

        Returns:
            tf.keras.callbacks.History: Generator-phase Keras history.

        Raises:
            No new validation is added. Inherited fit, class growth, dataset/callback and optimizer
                errors propagate; the finally block restores the idle phase and generator optimizer.
        """

        return self._fit_selected_part("generator", False, dict(kwargs))

    def fit_generator_progressively(self, **kwargs: object) -> callbacks.History:
        """Progressively train only the generative diffusion objective.

        This mirrors ``fit_generator`` but dispatches to DiffusionModel's
        progressive curriculum trainer. The classifier/discriminator phase can
        be trained normally afterwards with ``fit_discriminator``.

        Args:
            **kwargs (object): Exact arguments accepted by ``fit_progressively``:
                ``stage_tasks``, optional ``stages_num``, ``stages_verbose``,
                ``stage_epochs``, ``final_epochs``, ``timestep_boundaries``,
                ``timestep_clustering_type``, ``resolutions``, ``depths``, pacing
                and early-stopping options, plus standard Keras fit keys such as
                ``x``, ``validation_data``, ``callbacks``, and step counts.

        Returns:
            tf.keras.callbacks.History: Merged progressive generator history.

        Raises:
            No new validation is added. Inherited progressive-fit stage/growth validation and
                callback/training errors propagate; phase cleanup still runs.
        """

        return self._fit_selected_part("generator", True, dict(kwargs))
        
    def fit_discriminator(self, **kwargs: object) -> callbacks.History:
        """Fit only classifier-owned variables with classifier objectives.

        Args:
            **kwargs (object): Forwarded to Keras fit through ``DiffusionModel.fit``;
                accepted common keys are ``x``, ``y``, ``batch_size``, ``epochs``,
                ``verbose``, ``callbacks``, ``validation_data``, ``shuffle``, and
                train/validation step counts.

        Returns:
            tf.keras.callbacks.History: Discriminator-phase Keras history.

        Raises:
            No new validation is added. Inherited fit, classifier preparation, dataset/callback and
                optimizer errors propagate; phase cleanup still runs.
        """

        return self._fit_selected_part("discriminator", False, dict(kwargs))
        
    def fit_discriminator_progressively(self, **kwargs: object) -> callbacks.History:
        """Progressively train the discriminator classifier objectives.

        This mirrors ``fit_generator`` but dispatches to DiffusionModel's
        progressive curriculum trainer.

        Resolution and depth stages affect classifier computation. Its explicit
        classifier noising cap remains independent of progressive generator bounds;
        changing a timestep stage alone does not replace that cap.

        Args:
            **kwargs (object): Exact progressive and Keras fit keys described by
                :meth:`fit_generator_progressively`.

        Returns:
            tf.keras.callbacks.History: Merged progressive discriminator history.

        Raises:
            No new validation is added. Inherited progressive-fit stage/growth validation and
                classifier training/callback errors propagate; phase cleanup still runs.
        """

        return self._fit_selected_part("discriminator", True, dict(kwargs))
        
    def fit(
        self, 
        gen_kwargs: dict[str, object], 
        clf_kwargs: dict[str, object]
    ) -> dict[str, list]:
        """Fit generator then discriminator and merge their history mappings.

        Args:
            gen_kwargs (dict[str, object]): Keys accepted by
                :meth:`fit_generator`, such as ``x``, ``epochs``, callbacks, and
                validation/step options.
            clf_kwargs (dict[str, object]): Independent keys accepted by
                :meth:`fit_discriminator`.

        Returns:
            dict[str, list]: Merged ``History.history`` values.  Colliding names
            receive ``generator_`` and ``discriminator_`` prefixes; unlike
            standard Keras ``fit``, this method returns the mapping, not History.

        Raises:
            No new validation is added. Either delegated phase may raise its documented fitting
                errors; completed generator training is retained if discriminator fitting fails.
                Result-key collisions propagate from merge_result_dicts.
        """

        gen_history = self.fit_generator(**gen_kwargs).history
        clf_history = self.fit_discriminator(**clf_kwargs).history
        merged_history = self.merge_result_dicts(
            (gen_history, clf_history)
        )

        return merged_history

    def evaluate_generator(
        self, 
        **kwargs: object
    ) -> float | list[float] | dict[str, float]:
        """Evaluate only generator/diffusion metrics.

        The selected _test_part remains active after this call, including when
        delegated evaluation fails. The base evaluator still restores its temporary
        network selector and diffusion timestep bounds.

        Args:
            **kwargs (object): Forwarded to ``DiffusionModel.evaluate``; accepted keys
                include ``x``, ``y``, ``network_name`` (``"raw"``/``"ema"``),
                ``batch_size``, ``verbose``, ``steps``, ``callbacks``, and
                ``return_dict``.

        Returns:
            float | list[float] | dict[str, float]: Standard Keras result.

        Raises:
            No new validation is added. Inherited evaluation and generator loss/metric errors
                propagate. The generator test-phase selector remains active, including on failure.
        """

        active_part_name = "generator"
        self._switch_test_part(active_part_name)

        return super().evaluate(**kwargs)

    def evaluate_discriminator(
        self, 
        **kwargs: object
    ) -> float | list[float] | dict[str, float]:
        """Evaluate only classifier/discriminator metrics.

        The selected _test_part remains active after this call, including when
        delegated evaluation fails. The base evaluator still restores its temporary
        network selector and diffusion timestep bounds.

        Args:
            **kwargs (object): Same evaluation keys accepted by
                :meth:`evaluate_generator`.

        Returns:
            float | list[float] | dict[str, float]: Standard Keras result.

        Raises:
            No new validation is added. Inherited evaluation and classifier loss/metric errors
                propagate. The discriminator test-phase selector remains active, including on
                failure.
        """

        active_part_name = "discriminator"
        self._switch_test_part(active_part_name)

        return super().evaluate(**kwargs)

    def evaluate(
        self, 
        eval_both: bool = False, 
        test_part: str | None = None, 
        **kwargs: object
    ) -> dict[str, float]:
        """Evaluate one selected phase or both and merge result dictionaries.

        For split evaluation, an explicit phase selects its metrics and
        ``eval_both=True`` runs generator then discriminator. Evaluating both
        leaves the discriminator selected. During ``fit_joint``, validation
        with the default arguments delegates to the inherited joint evaluator.

        Args:
            eval_both (bool): Evaluate generator then discriminator regardless of
                ``test_part``.
                Defaults to ``False``.
            test_part (str | None): ``"generator"`` or ``"discriminator"``;
                None reuses the most recently selected valid test phase.
                Defaults to ``None``.
            **kwargs (object): Split-phase evaluation forces ``return_dict=True``.
                Joint validation preserves the inherited setting. Accepted keys include ``x``, ``y``,
                ``network_name``, ``batch_size``, ``verbose``, ``steps``, and
                ``callbacks``.

        Returns:
            Split-phase evaluation returns a metric dictionary. When both phases
            are evaluated, colliding names are prefixed. Inside a joint fit,
            Keras receives the inherited evaluator's result.

        Raises:
            ValueError: If ``test_part`` is invalid or no phase is selected
                while ``eval_both=False``.
        """

        # Keras validation inside a combined fit uses the same primary joint metrics.
        if self._test_part == "joint" and test_part is None and not eval_both:
            return super().evaluate(**kwargs)
        
        # Reuse the active evaluation phase only when the caller omits an explicit selector.
        test_part = self._test_part if test_part is None else test_part

        # Restrict explicit phase selection to the two implemented evaluators.
        if test_part not in (None, "", "generator", "discriminator"):
            raise ValueError(
                "test_part must be 'generator', 'discriminator', or None."
            )

        # Require one concrete phase when combined evaluation is disabled.
        if not eval_both and test_part not in (
            "generator", 
            "discriminator"
        ):
            raise ValueError(
                "Select test_part='generator' or 'discriminator', "
                "or set eval_both=True."
            )

        kwargs["return_dict"] = True

        # Evaluate the generator when selected alone or as part of combined reporting.
        gen_eval = self.evaluate_generator(
            **kwargs
        ) if test_part == "generator" or eval_both else None
        # Evaluate the classifier when selected alone or as part of combined reporting.
        clf_eval = self.evaluate_discriminator(
            **kwargs
        ) if test_part == "discriminator" or eval_both else None
        merged_history = self.merge_result_dicts(
            (gen_eval, clf_eval)
        )

        return merged_history

    def generator_train_step(
        self, 
        inputs: tuple[tf.Tensor, ...]
    ) -> dict[str, tf.Tensor]:
        """Run the inherited diffusion update for the generator phase.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw (images, labels) or (images, labels,
                replay_mask), with images
                [B,H,W,C] and sparse labels [B]; provenance is discarded. Mapped mode
                alternatively accepts seven diffusion tensors plus a noise-teacher
                prediction/mask pair only when noise distillation is active.

        Returns:
            dict[str, tf.Tensor]: Running generator loss metrics.

        Raises:
            ValueError: A raw/mapped batch has an arity inconsistent with the active losses.
        """

        # Forward mapped generator data only after enforcing its exact arity.
        if self.map_preprocess and len(inputs) not in (2, 3):
            expected_length = 7 + 2 * int(self.use_noise_distil_loss)
            # Reject mapped generator batches missing or adding tensors relative to active teacher
            # losses.
            if len(inputs) != expected_length:
                raise ValueError(
                    f"Mapped V2 generator batches must contain "
                    f"{expected_length} tensors."
                )
        # Discard raw replay provenance because generation does not consume it.
        elif len(inputs) == 3:
            inputs = inputs[:2]
        # Reject every other raw generator batch structure.
        elif len(inputs) != 2:
            raise ValueError(
                "Raw V2 generator batches must contain images, "
                "classes, and optional replay provenance."
            )

        return DiffusionModel.train_step(self, inputs)

    def generator_test_step(
        self, 
        inputs: tuple[tf.Tensor, ...]
    ) -> dict[str, tf.Tensor]:
        """Run the inherited diffusion evaluation for the generator phase.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw (images, labels) or (images, labels,
                replay_mask), with images
                [B,H,W,C] and sparse labels [B]; provenance is discarded. Mapped mode
                alternatively accepts seven diffusion tensors plus a noise-teacher
                prediction/mask pair only when noise distillation is active.

        Returns:
            dict[str, tf.Tensor]: Running generator evaluation metrics.

        Raises:
            ValueError: A raw/mapped batch has an arity inconsistent with the active losses.
        """

        # Forward mapped generator data only after enforcing its exact arity.
        if self.map_preprocess and len(inputs) not in (2, 3):
            expected_length = 7 + 2 * int(self.use_noise_distil_loss)
            # Reject mapped generator evaluation batches with a mismatched teacher-dependent arity.
            if len(inputs) != expected_length:
                raise ValueError(
                    f"Mapped V2 generator batches must contain "
                    f"{expected_length} tensors."
                )
        # Discard validation provenance because generation does not consume it.
        elif len(inputs) == 3:
            inputs = inputs[:2]
        # Reject every other raw generator batch structure.
        elif len(inputs) != 2:
            raise ValueError(
                "Raw V2 generator batches must contain images, "
                "classes, and optional replay provenance."
            )

        return DiffusionModel.test_step(self, inputs)

    def discriminator_train_step(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Perform one classifier-only update on classifier-owned variables.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw clean images [B,H,W,C] and sparse labels
                [B], optionally with replay
                provenance, or the active phase prepared tuple. Discriminator tuples
                contain five student tensors, optional teacher probabilities, and
                optional final provenance; generator tuples follow the base diffusion
                contract.

        Returns:
            dict[str, tf.Tensor]: Running classifier loss/accuracy and enabled
            classifier auxiliary metrics.  Prediction uses null labels and
            clean or bounded-noise input from ``prep_clfv2_inputs``.

        Raises:
            ValueError: Mapped/raw classifier batch structure or required teacher/scope metadata is
                invalid. TensorFlow/Keras prediction, loss, gradient, EMA and metric errors
                propagate; an optimizer update already applied is not rolled back.
        """

        prepared_inputs, teacher_labels, replay_mask = (
            self._prepare_discriminator_batch(
                inputs, 
                self.clf_train_noisified_max_timesteps, 
                training=True
            )
        )
        t, x_t, uncond_labels, classes, x0 = prepared_inputs

        # Apply the leading-timestep classifier filter only when threshold masking is enabled.
        clf_loss_mask = tf.cast(
            t <= self.filter_t_threshold, 
            self.dtype_policy.variable_dtype
        ) if self.mask_by_t_threshold else None
        # Convert an active loss selector to an accuracy mask; absent filtering includes all rows.
        clf_acc_mask = tf.cast(
            clf_loss_mask, 
            tf.bool
        ) if clf_loss_mask is not None else None

        with tf.GradientTape() as tape:
            class_outputs = self.network.predict_class(
                (x_t, t, uncond_labels), 
                max_encoder_num=None, 
                full_return=True, 
                training=True, 
                **self.use_logits_instead
            )
            classes_pred = class_outputs[0]
            clf_regs_list = class_outputs[3]
            clf_z_vals_list = class_outputs[4]
            distil_classes = class_outputs[
                5 if getattr(self.network, "distil_token", None) is not None else 0
            ] if self.use_clf_distil_loss else None
            logits = class_outputs[-1] if self.use_logits_instead else None

            outputs = self.compute_clf_kl_ctr_distil_loss(
                classes, None, None, None, None, 
                classes_pred, clf_z_vals_list, 
                clf_regs_list, distil_classes, 
                clf_loss_mask=clf_loss_mask, 
                clf_train_type="uncond", 
                kl_train_type="uncond", 
                ctr_train_type="uncond", 
                teacher_labels=teacher_labels, 
                replay_mask=replay_mask, 
                x0=x0, 
                logits_u=logits, 
                training=True
            )
            (loss, clf_loss, kl_loss, 
            ctr_loss, clf_distil_loss, 
            classes_pred, ctr_preds, 
            distil_classes) = outputs

            # Feature regularization belongs to the classifier phase and its existing variable group.
            if self.barlow_loss_coef != 0.:
                barlow_loss = self.compute_barlow_loss(
                    x0, 
                    seed=self._random_streams["barlow"].next_seed(), 
                    training=True
                )
                loss += tf.cast(self.barlow_loss_coef, loss.dtype) * tf.cast(barlow_loss, loss.dtype)

        self.apply_grads(tape, loss, self.clf_trainable_variables)
        self.update_ema(self.clf_trainable_variables)
        # Derive token-metric exposure only for an active classifier regularizer objective. Derive
        # distillation-metric exposure only for an active independent teacher objective.
        results = self.get_clf_results_dict(
            clf_loss, 
            classes, 
            classes_pred, 
            clf_acc_mask=clf_acc_mask, 
            total_loss=loss, 
            clf_kl_loss=kl_loss, 
            clf_ctr_loss=ctr_loss, 
            clf_distil_loss=clf_distil_loss, 
            clf_ctr_preds=ctr_preds, 
            distil_classes=distil_classes, 
            clf_ctr_mask=self._classifier_ctr_metric_mask(
                classes, 
                teacher_labels, 
                replay_mask, 
                clf_acc_mask
            ) if self.use_clf_ctr_loss else None, 
            clf_distil_acc_mask=self._distillation_metric_mask(
                classes, 
                teacher_labels, 
                replay_mask, 
                clf_acc_mask
            ) if self.use_clf_distil_loss else None
        )

        # Report only the discriminator's explicitly enabled feature objective.
        if self.barlow_loss_coef != 0.:
            self.barlow_loss_tracker.update_state(
                barlow_loss, 
                sample_weight=tf.cast(tf.shape(x0)[0], self.dtype_policy.variable_dtype)
            )
            results[self.barlow_loss_tracker.name] = self.barlow_loss_tracker.result()

        return results

    def discriminator_test_step(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Evaluate classifier-only objectives with the selected test network.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw clean images [B,H,W,C] and sparse labels
                [B], optionally with replay
                provenance, or the active phase prepared tuple. Discriminator tuples
                contain five student tensors, optional teacher probabilities, and
                optional final provenance; generator tuples follow the base diffusion
                contract.

        Returns:
            dict[str, tf.Tensor]: Running classifier evaluation metrics.

        Raises:
            ValueError: Mapped/raw classifier batch structure or required teacher/scope metadata is
                invalid. TensorFlow/Keras prediction, loss and metric errors propagate. No optimizer
                or EMA update is attempted.
        """

        prepared_inputs, teacher_labels, replay_mask = (
            self._prepare_discriminator_batch(
                inputs, 
                self.clf_test_noisified_max_timesteps, 
                training=False
            )
        )
        t, x_t, uncond_labels, classes, x0 = prepared_inputs

        # Apply the configured timestep filter to classifier evaluation when enabled.
        clf_loss_mask = tf.cast(
            t <= self.filter_t_threshold, 
            self.dtype_policy.variable_dtype
        ) if self.mask_by_t_threshold else None
        # Use a Boolean accuracy selector only when evaluation loss filtering exists.
        clf_acc_mask = tf.cast(
            clf_loss_mask, 
            tf.bool
        ) if clf_loss_mask is not None else None

        predict_class = self.get_network(
            self.test_network_name
        ).predict_class
        class_outputs = predict_class(
            (x_t, t, uncond_labels), 
            max_encoder_num=None, 
            full_return=True, 
            training=False, 
            **self.use_logits_instead
        )
        classes_pred = class_outputs[0]
        clf_regs_list = class_outputs[3]
        clf_z_vals_list = class_outputs[4]
        distil_classes = class_outputs[
            5 if getattr(self.network, "distil_token", None) is not None else 0
        ] if self.use_clf_distil_loss else None
        logits = class_outputs[-1] if self.use_logits_instead else None

        outputs = self.compute_clf_kl_ctr_distil_loss(
            classes, None, None, None, None, 
            classes_pred, clf_z_vals_list, 
            clf_regs_list, distil_classes, 
            clf_loss_mask=clf_loss_mask, 
            clf_train_type="uncond", 
            kl_train_type="uncond", 
            ctr_train_type="uncond", 
            teacher_labels=teacher_labels, 
            replay_mask=replay_mask, 
            x0=x0, 
            logits_u=logits, 
            training=False
        )
        (loss, clf_loss, kl_loss, 
        ctr_loss, clf_distil_loss, 
        classes_pred, ctr_preds, 
        distil_classes) = outputs

        # Derive token evaluation scope only while classifier regularization is active. Derive KD
        # evaluation scope only while independent-head distillation is active.
        results = self.get_clf_results_dict(
            clf_loss, 
            classes, 
            classes_pred, 
            clf_acc_mask=clf_acc_mask, 
            total_loss=loss, 
            clf_kl_loss=kl_loss, 
            clf_ctr_loss=ctr_loss, 
            clf_distil_loss=clf_distil_loss, 
            clf_ctr_preds=ctr_preds, 
            distil_classes=distil_classes, 
            clf_ctr_mask=self._classifier_ctr_metric_mask(
                classes, 
                teacher_labels, 
                replay_mask, 
                clf_acc_mask
            ) if self.use_clf_ctr_loss else None, 
            clf_distil_acc_mask=self._distillation_metric_mask(
                classes, 
                teacher_labels, 
                replay_mask, 
                clf_acc_mask
            ) if self.use_clf_distil_loss else None
        )

        return results

    def train_step(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Dispatch a Keras training batch to the active optimization phase.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw clean images [B,H,W,C] and sparse labels
                [B], optionally with replay
                provenance, or the active phase prepared tuple. Discriminator tuples
                contain five student tensors, optional teacher probabilities, and
                optional final provenance; generator tuples follow the base diffusion
                contract.

        Returns:
            dict[str, tf.Tensor]: Metrics for the active generator, discriminator
            or joint classifier step.

        Raises:
            ValueError: If neither phase was selected by a phase-specific fit
                method.  The active phase also selects its own optimizer.
        """

        # Dispatch the single combined fit through the native joint classifier step.
        if self._train_part == "joint":
            return super().train_step(inputs)
        
        # Dispatch generator-phase training with its optimizer.
        if self._train_part == "generator":
            return self.generator_train_step(inputs)

        # Dispatch classifier-phase training with its optimizer.
        if self._train_part == "discriminator":
            return self.discriminator_train_step(inputs)

        raise ValueError(f"Unknown training part: {self._train_part}")

    def test_step(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        """Dispatch a Keras evaluation batch to the active phase.

        Raw batches contain numeric external images [B,H,W,C] (or [B,H,W] before
        channel insertion) and sparse integer labels [B]. Prepared batch layout/dtypes
        follow the relevant prep_inputs/prep_clfv2_inputs adapter; classifier variants
        can carry bool/numeric replay provenance [B] and floating per-role teacher
        targets. Returned metric values are scalar tensors in their trackers' policy
        variable dtype. Raw preparation advances the appropriate saved random streams;
        prepared tensors reuse their already sampled corruption.

        Args:
            inputs (tuple[tf.Tensor, ...]): Raw clean images [B,H,W,C] and sparse labels
                [B], optionally with replay
                provenance, or the active phase prepared tuple. Discriminator tuples
                contain five student tensors, optional teacher probabilities, and
                optional final provenance; generator tuples follow the base diffusion
                contract.

        Returns:
            dict[str, tf.Tensor]: Metrics for the active generator, discriminator
            or joint classifier step.

        Raises:
            ValueError: If no known test phase is active.
        """

        # Validate the combined fit with the native joint classifier evaluator.
        if self._test_part == "joint":
            return super().test_step(inputs)
        
        # Dispatch evaluation to generator metrics for that active phase.
        if self._test_part == "generator":
            return self.generator_test_step(inputs)

        # Dispatch evaluation to classifier metrics for that active phase.
        if self._test_part == "discriminator":
            return self.discriminator_test_step(inputs)

        raise ValueError(f"Unknown training part: {self._test_part}")


# Demonstrate default wrapper compilation and a single denoiser forward pass.
if __name__ == "__main__":
    from diffusion.models.transformer.di_t_classifier import DiTClassifier


    network = DiTClassifier()
    model = DiffusionClassifierV2(network=network)
    model.compile()
    
    images = tf.zeros([1, network.image_size, network.image_size, network.channels])
    timesteps = tf.zeros([1], dtype=tf.int32)
    labels = tf.ones([1], dtype=tf.int32)
    outputs = model.call_network(images, timesteps, labels)
    
    print(tf.nest.map_structure(
        lambda value: value.shape if tf.is_tensor(value) else value, 
        outputs
    ))
