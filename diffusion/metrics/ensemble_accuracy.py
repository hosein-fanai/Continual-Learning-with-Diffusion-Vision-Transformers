"""Accumulate class accuracy after averaging diffusion-timestep predictions.

EnsembleAccuracy binds a trained classifier wrapper and combines primary,
optional token-regularizer, and independent distillation-head outputs over
integer timesteps [0, max_t). It supports uniform or normalized SNR weighting,
optional inverse-SNR timestep dropping, and vectorized or memory-bounded
timestep groups. Seeded selection and noise are stateless, making the two
compute modes comparable for the same input batch.

Methods return score/probability tensors and update a Keras categorical
accuracy tracker; evaluate does not reset existing metric state. Importing
starts no model work; the executable example evaluates one synthetic image.
"""

import tensorflow as tf
from tensorflow.keras import metrics

import numpy as np

from numbers import Integral

from typing import Any, TypeAlias, Literal, get_args

from common.runtime import derive_seed, effective_seed

from diffusion.models.wrapper import NetworkName


ComputeType: TypeAlias = Literal[
    "chunked", 
    "batched"
]
"""Create noisy timestep replicas in chunks or in one batched block."""


class EnsembleAccuracy(metrics.Metric):
    """Measure classifier accuracy after averaging predictions over timesteps.

    For every clean input, this metric creates noisy versions at selected
    integer timesteps from ``0`` through ``max_t - 1``, obtains unconditional class
    predictions, optionally combines their primary, classifier-regularizer,
    and distillation heads, averages them, and delegates accuracy tracking to
    ``SparseCategoricalAccuracy``. ``"batched"`` creates all timestep replicas
    together; ``"chunked"`` creates smaller timestep groups. Both limit
    classifier calls with ``prediction_batch_size``, including CFG conditions.

    Despite the historical ``DiTClassifier`` annotation, ``diffusion_clf`` must
    be the trained classifier *wrapper*: it must expose ``timesteps``,
    ``prepare_images``, ``noisify`` and ``get_network``. Weighted evaluation or timestep dropping
    also requires ``get_noise_and_signal_rates``. Each selected inner
    network must expose ``num_classes`` and the project's five-or-six-value
    ``predict_class(full_return=True)`` interface. Seeded mode additionally
    requires ``q_sample`` so stateless per-timestep noise can be applied without
    advancing TensorFlow's stateful RNG counters.

    Attributes:
        diffusion_clf (object): Bound diffusion-classifier wrapper; constructor
            defaults and interface requirements are detailed in __init__.
        network (tf.keras.Model): Current selected raw/EMA network, resolved from
            the wrapper so class/resolution reconstruction refreshes the reference.
        network_name (NetworkName): Requested raw/EMA selector.
        compute_type (ComputeType): chunked or batched prediction route.
        ensemble_predict (Callable): Bound implementation for the selected compute mode.
        weighted (bool): Whether to use schedule-derived SNR weights instead of a uniform
            mean.
        max_t (int): Exclusive integer ensemble horizon; must be positive.
        t_range_drop_rate (float): Fraction of individual timesteps to drop,
            preferentially removing low-SNR steps; at least one step is retained.
        t_chunk_size (int): Positive maximum timesteps per chunked call.
        prediction_batch_size (int | None): Maximum images per classifier call,
            including class-conditioned replicas. None uses the current input
            batch size before timestep and condition expansion.
        clf_acc_coef (float): Primary probability coefficient; weights are not divided
            by their sum when combining heads.
        clf_distil_acc_coef (float): Independent distillation-head coefficient.
        ctr_acc_coef (float): Coefficient of the mean available regularizer predictions.
        separate_probas (bool): Combine null predictions with each class-conditioned
            diagonal and apply softmax after timestep aggregation.
        seed (int | None): Effective master selection/noise seed, inherited from the
            wrapper when omitted. None after fallback uses advancing stateful RNG.
        tracker (tf.keras.metrics.SparseCategoricalAccuracy): Running weighted correct
            and example counts; reset_state clears them.

    Inputs:
        Raw images for ``test_step``/``evaluate``; preprocessed model-space
        images at the active resolution for the lower-level prediction methods. Images are shaped
        ``[batch, height, width, channels]`` and sparse integer labels
        ``y_true`` shaped ``[batch]`` (or ``[batch, 1]``).

    Outputs:
        Ensemble prediction tensors shaped ``[batch, num_classes]`` and a
        scalar floating accuracy from :meth:`result`.
    """

    def __init__(
        self, 
        diffusion_clf: Any, 
        network_name: NetworkName = "ema", 
        compute_type: ComputeType = "chunked", 
        weighted: bool = False, 
        max_t: int = 128, 
        t_range_drop_rate: float = 0., 
        t_chunk_size: int = 16, 
        clf_acc_coef: float = 1., 
        clf_distil_acc_coef: float = 0., 
        ctr_acc_coef: float = 0., 
        separate_probas: bool = False, 
        prediction_batch_size: int | None = None, 
        seed: int | None = None, 
        name: str | None = "ensemble_accuracy", 
        **kwargs: Any
    ) -> None:
        """Bind a classifier wrapper and initialize the accuracy tracker.

        Args:
            diffusion_clf (Any): Diffusion-classifier wrapper exposing
                ``timesteps``, callable ``noisify``/``q_sample``, raw/EMA
                members, public ``prepare_images``, and ``get_network``.
            network_name (NetworkName): ``"ema"`` or ``"raw"`` selector.
                Defaults to ``'ema'``.
            compute_type (ComputeType): ``"chunked"`` or ``"batched"``.
                Defaults to ``'chunked'``.
            weighted (bool): Whether timesteps use normalized SNR weights.
                Defaults to ``False``.
            max_t (int): Positive exclusive timestep horizon, no greater than
                wrapper.timesteps.
                Defaults to ``128``.
            t_range_drop_rate (float): Finite fraction in ``[0, 1]``. Remove
                ``min(floor(max_t * rate), max_t - 1)`` distinct timesteps,
                sampling without replacement with weights proportional to
                ``1 / softmax(log SNR)``. For example, ``0.25`` drops 25%,
                rounded down; ``1.0`` retains one step. Selection is shared
                across the batch in both compute modes. Defaults to ``0.0``.
            t_chunk_size (int): Positive timesteps per chunk; values above max_t produce one
                chunk.
                Batched mode does not use this limit.
                Defaults to ``16``.
            clf_acc_coef (float): Coefficient for primary class predictions.
                Defaults to ``1.0``.
            clf_distil_acc_coef (float): Coefficient for distillation-head
                predictions.
                Defaults to ``0.0``.
            ctr_acc_coef (float): Coefficient for averaged classifier
                regularizer predictions.
                Defaults to ``0.0``.
            separate_probas (bool): Whether to combine separate null and
                class-conditioned CFG predictions.
                Defaults to ``False``.
            prediction_batch_size (int | None): Positive maximum images passed to
                each classifier call, after timestep and CFG expansion. Replicas
                for separate conditions are gathered only as needed. Defaults to
                ``None``, which uses the current input batch size before expansion,
                including a smaller final batch. An integer overrides this limit.
                Smaller values reduce inference activation memory at the cost of
                more calls. Noising uses the original timestep blocks, preserving
                selection and noise streams. Deterministic inference scores are
                preserved up to rounding; internal variational sampling or
                batch-dependent training can change with the call grouping.
            seed (int | None): Independent ensemble selection/noise seed; None
                inherits diffusion_clf.seed. An effective seed fixes the subset
                across calls and compute modes while preserving noise per original
                timestep ID. If both are None, each call uses advancing randomness.
                Defaults to ``None``.
            name (str | None): Keras metric name. None delegates automatic naming to Keras.
                Defaults to ``'ensemble_accuracy'``.
            **kwargs (Any): Keras Metric options, empty by default. dtype defaults to the
                wrapper
                policy variable dtype, or the global policy variable dtype when absent;
                an explicit dtype overrides that choice.

        Returns:
            None: Captures the selected network, resolves the effective seed, binds the
            prediction implementation, and creates a zeroed accuracy tracker.

        Raises:
            ValueError: Network/compute selection is unsupported, timestep bounds are
                not positive integers, the prediction batch limit is invalid, max_t
                exceeds the wrapper horizon, the drop
                rate is nonfinite or outside [0, 1], head
                coefficients are negative/nonfinite or all zero, CFG is disabled,
                separate conditioning lacks its required label vocabulary, or the seed is
                invalid.
        """

        kwargs.setdefault(
            "dtype", 
            getattr(
                getattr(diffusion_clf, "dtype_policy", None), 
                "variable_dtype", 
                tf.keras.mixed_precision.global_policy().variable_dtype
            )
        )
        super().__init__(
            name=name, 
            **kwargs
        )

        # Reject selectors that cannot identify a supported raw or EMA prediction copy.
        if network_name not in get_args(NetworkName):
            raise ValueError(
                f"network_name must be {get_args(NetworkName)}."
            )
        for key, value in (("max_t", max_t), ("t_chunk_size", t_chunk_size)):
            # Reject nonpositive or nonintegral timestep grouping limits.
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{key} must be a positive integer.")
        # An explicit prediction cap must bound at least one expanded image.
        if prediction_batch_size is not None and (
            isinstance(prediction_batch_size, bool)
            or not isinstance(prediction_batch_size, Integral)
            or prediction_batch_size <= 0
        ):
            raise ValueError("prediction_batch_size must be a positive integer or None.")
        # Keep the ensemble horizon within the wrapper's trained horizon.
        if max_t > diffusion_clf.timesteps:
            raise ValueError("max_t cannot exceed diffusion_clf.timesteps.")
        # Dropping must be a finite fraction of the available horizon.
        if not np.isfinite(t_range_drop_rate) or not 0. <= t_range_drop_rate <= 1.:
            raise ValueError("t_range_drop_rate must be finite and in [0, 1].")
        for key, value in (
            ("clf_acc_coef", clf_acc_coef), 
            ("clf_distil_acc_coef", clf_distil_acc_coef), 
            ("ctr_acc_coef", ctr_acc_coef)
        ):
            # Every contributing head needs a finite nonnegative coefficient.
            if not np.isfinite(value) or value < 0.:
                raise ValueError(f"{key} must be finite and nonnegative.")
        # Require at least one prediction head to contribute to the ensemble.
        if clf_acc_coef + clf_distil_acc_coef + ctr_acc_coef <= 0.:
            raise ValueError("At least one accuracy coefficient must be positive.")

        self.diffusion_clf = diffusion_clf
        self.network_name = network_name
        # Label zero is unconditional only when the classifier reserves a CFG row.
        if not getattr(self.network, "use_cfg", False):
            raise ValueError(
                "EnsembleAccuracy requires use_cfg=True so label 0 is "
                "an unconditional condition."
            )

        self.compute_type = compute_type
        self.separate_probas = bool(separate_probas)
        self.weighted = weighted
        self.max_t = int(max_t)
        self.t_range_drop_rate = float(t_range_drop_rate)
        self.t_chunk_size = int(t_chunk_size)
        self.prediction_batch_size = (
            None if prediction_batch_size is None else int(prediction_batch_size)
        )
        self.clf_acc_coef = float(clf_acc_coef)
        self.clf_distil_acc_coef = float(clf_distil_acc_coef)
        self.ctr_acc_coef = float(ctr_acc_coef)
        self.seed = effective_seed(seed=(
            getattr(diffusion_clf, "seed", None) 
            if seed is None else seed
        ))
        # A Python seed table lets symbolic selected IDs retain their original
        # noise streams without passing tensors into derive_seed's hash function.
        self._timestep_seeds = (
            tuple(
                derive_seed(self.seed, "ensemble_accuracy", "timestep", timestep)
                for timestep in range(self.max_t)
            ) if self.seed is not None else None
        )
        self.tracker = metrics.SparseCategoricalAccuracy(
            dtype=self.dtype, 
            name="tracker"
        )

        # Use bounded-memory prediction when timesteps should be chunked.
        if self.compute_type == "chunked":
            self.ensemble_predict = self.ensemble_predict_chunked
        # Create one vectorized timestep block when all replicas fit in memory.
        elif self.compute_type == "batched":
            self.ensemble_predict = self.ensemble_predict_batched
        # Reject unknown ensemble-computation strategies.
        else:
            raise ValueError(
                "compute_type can either be chunked or batched."
            )

        # Separate conditioning requires exactly one 
        # null label plus one label per predicted class.
        if self.separate_probas and (
            not getattr(self.network, "use_cfg", False)
            or getattr(
                self.network, 
                "num_labels", 
                None
            ) != self.network.num_classes + 1
        ):
            raise ValueError(
                "separate_probas requires one CFG null label "
                "in addition to the classifier classes."
            )

    def _predict_classes(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor], 
        input_batch_size: tf.Tensor, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Gather bounded classifier inputs and retain only required scores.

        Virtual rows preserve image/timestep/condition order. Sequential loop
        iterations cap activation memory without storing all condition-expanded
        images. Null vectors and class-conditioned diagonals accumulate into [N, C].

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor, tf.Tensor]): Floating noisy images
                [N, H, W, channels] in model coordinates, integer timesteps [N],
                and integer unconditional labels [N], with aligned leading axes.
            input_batch_size (tf.Tensor): Scalar int32 size of the original input
                batch, before timestep and condition expansion. Used as the
                classifier limit when prediction_batch_size is None.
            training (bool | tf.Tensor | None): Classifier training flag, default
                None, forwarded unchanged for the surrounding Keras context.

        Returns:
            tf.Tensor: Scores [N, num_classes] in the metric dtype. Tracker
            accumulators are unchanged; active network training may update
            normalization statistics and advance stochastic streams.

        Raises:
            TypeError: A classifier call does not return its full-output tuple.
            ValueError: A positively weighted head is unavailable.
            tf.errors.InvalidArgumentError: Input leading dimensions, gather indices
                or classifier widths do not match the virtual-row layout.
        """

        prediction_batch_size = input_batch_size if self.prediction_batch_size is None \
                                else self.prediction_batch_size
        batch_size = tf.shape(inputs[0])[0]
        num_classes = self.network.num_classes
        num_conditions = num_classes + 1 if self.separate_probas else 1
        num_rows = batch_size * num_conditions
        total_pred = tf.zeros((batch_size, num_classes), dtype=self.dtype)


        def predict_block(
            start: tf.Tensor, 
            accumulated: tf.Tensor
        ) -> tuple[tf.Tensor, tf.Tensor]:
            """Accumulate one bounded virtual-row block without mutating its input tensor.

            Args:
                start (tf.Tensor): Scalar int32 first virtual expanded row.
                accumulated (tf.Tensor): Metric-dtype scores [N, C] already collected.

            Returns:
                tuple[tf.Tensor, tf.Tensor]: Scalar int32 exclusive next offset and
                updated metric-dtype [N, C] scores. Classifier calls inherit the
                enclosing training flag; the metric tracker itself is unchanged.

            Raises:
                TypeError: The delegated classifier output structure is unsupported.
                ValueError: A requested classifier head is unavailable.
                tf.errors.InvalidArgumentError: Gather/scatter indices or prediction
                    widths are incompatible with the enclosing virtual-row layout.
            """

            stop = tf.minimum(start + prediction_batch_size, num_rows)
            ids = tf.range(start, stop)
            rows = ids // num_conditions
            labels = tf.cast(
                ids % num_conditions, 
                inputs[2].dtype
            ) if self.separate_probas else tf.gather(inputs[2], rows)
            scores = self._predict_class_scores((
                tf.gather(inputs[0], rows), 
                tf.gather(inputs[1], rows), 
                labels
            ), training=training)

            # Each null vector and class-conditioned diagonal contributes once.
            if self.separate_probas:
                conditions = ids % num_conditions
                nulls = conditions == 0
                accumulated = tf.tensor_scatter_nd_add(
                    accumulated, 
                    tf.boolean_mask(rows, nulls)[:, None], 
                    tf.boolean_mask(scores, nulls)
                )
                class_ids = tf.boolean_mask(conditions, ~nulls) - 1
                diagonal = tf.gather(
                    tf.boolean_mask(scores, ~nulls), 
                    class_ids, 
                    axis=1, 
                    batch_dims=1
                )
                accumulated = tf.tensor_scatter_nd_add(
                    accumulated, 
                    tf.stack((tf.boolean_mask(rows, ~nulls), class_ids), axis=1), 
                    diagonal
                )
            # Ordinary prediction has exactly one score vector per input row.
            else:
                accumulated = tf.tensor_scatter_nd_update(
                    accumulated, 
                    rows[:, None], 
                    scores
                )

            return stop, accumulated


        _, total_pred = tf.while_loop(
            lambda start, _: start < num_rows, 
            predict_block, 
            (tf.constant(0, tf.int32), total_pred), 
            parallel_iterations=1
        )

        return total_pred

    def _predict_class_scores(
        self, 
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor], 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Combine primary and optional heads for one classifier call.

        Args:
            inputs (tuple[tf.Tensor, tf.Tensor, tf.Tensor]): Floating noisy images
                [B, H, W, channels] in model coordinates, integer timesteps [B],
                and integer conditioning labels [B].
            training (bool | tf.Tensor | None): Mode forwarded to the classifier;
                defaults to None, inheriting the surrounding Keras call context.

        Returns:
            tf.Tensor: Coefficient-weighted scores [batch, num_classes] in metric
            dtype. No metric counts are changed; active network training may
            change normalization state and consume stochastic streams.

        Raises:
            TypeError: The classifier full-return structure is unsupported.
            ValueError: A positively weighted optional head is unavailable.
        """

        outputs = self.network.predict_class(
            inputs, 
            max_encoder_num=None, 
            full_return=True, 
            training=training
        )

        # Require the common classifier full-return structure.
        if not isinstance(outputs, (tuple, list)) or len(outputs) < 5:
            raise TypeError(
                "network.predict_class(full_return=True) must "
                "return at least five classifier outputs."
            )

        classes_pred = tf.cast(outputs[0], self.dtype)
        total_pred = classes_pred * self.clf_acc_coef

        # Include classifier-token regularizers when their coefficient is positive.
        if self.ctr_acc_coef > 0.:
            regs_list = outputs[3]

            # Require the documented regularizer-head collection.
            if not isinstance(regs_list, (tuple, list)):
                raise TypeError(
                    "Classifier regularizer predictions must be a list or tuple."
                )

            # Average only existing regularizer heads; absent depth outputs contribute no
            # prediction.
            ctr_preds = [
                tf.cast(pred, self.dtype)
                for pred in regs_list
                if pred is not None
            ]

            # Require at least one usable regularizer prediction.
            if not ctr_preds:
                raise ValueError(
                    "ctr_acc_coef > 0 requires at least "
                    "one classifier regularizer prediction."
                )

            total_pred += tf.add_n(ctr_preds) / len(ctr_preds) * self.ctr_acc_coef

        # Include the distillation head when its coefficient is positive.
        if self.clf_distil_acc_coef > 0.:
            # Require a usable distillation prediction for a positive weight.
            if len(outputs) < 6 or outputs[5] is None:
                raise ValueError(
                    "clf_distil_acc_coef > 0 requires a distillation prediction."
                )

            total_pred += tf.cast(
                outputs[5], 
                self.dtype
            ) * self.clf_distil_acc_coef

        return total_pred

    def _get_softmax_log_snr(self) -> tf.Tensor:
        """Return normalized SNR weights for all ``[0, max_t)`` timesteps.

        Signal and noise powers are epsilon-clamped before taking logarithms.
        Arithmetic uses at least float32 so reciprocal sampling weights and
        retained-weight normalization do not underflow in float16 metrics.

        Returns:
            tf.Tensor: Positive vector [max_t], in float64 for float64 metrics
            and float32 otherwise, summing to one up to floating-point error.

        Raises:
            tf.errors.InvalidArgumentError: The wrapper schedule cannot gather a
                requested timestep or does not return broadcast-compatible rate vectors.
        """

        timesteps = tf.range(self.max_t, dtype=tf.int32)
        signal_rates, noise_rates = self.diffusion_clf.get_noise_and_signal_rates(
            timesteps
        )

        stable_dtype = tf.float64 if tf.as_dtype(self.dtype) == tf.float64 else tf.float32
        signal_power = tf.square(tf.cast(signal_rates, stable_dtype))
        noise_power = tf.square(tf.cast(noise_rates, stable_dtype))
        epsilon = tf.cast(
            tf.keras.backend.epsilon(), 
            stable_dtype
        )
        log_snr = (
            tf.math.log(tf.maximum(signal_power, epsilon)) - 
            tf.math.log(tf.maximum(noise_power, epsilon))
        )

        return tf.nn.softmax(log_snr)

    def _select_timesteps(self) -> tf.Tensor:
        """Sample individual timestep removals with inverse-SNR weights.

        Gumbel ranking samples without replacement: the largest scores are
        removed, with selection weights proportional to reciprocal normalized
        SNR. This targets a fixed compute budget, rather than independently
        dropping steps with a variable total count. A zero removal count avoids
        both schedule evaluation and random draws. Seeded selection is fixed
        across calls; unseeded selection is redrawn on each prediction.

        Returns:
            tf.Tensor: Sorted int32 retained IDs with a static, positive length.

        Raises:
            tf.errors.InvalidArgumentError: The delegated schedule lookup is invalid
                for this metric's previously validated timestep horizon.
        """

        drop_count = min(int(self.max_t * self.t_range_drop_rate), self.max_t - 1)
        # Preserve all timesteps without querying the schedule or consuming RNG.
        if drop_count == 0:
            return tf.range(self.max_t, dtype=tf.int32)

        nsr = tf.math.reciprocal(self._get_softmax_log_snr())
        selection_seed = derive_seed(self.seed, "ensemble_accuracy", "timestep_dropout")
        uniform_kwargs = {
            "shape": tuple([self.max_t]), 
            "minval": np.finfo(nsr.dtype.as_numpy_dtype).tiny, 
            "maxval": 1., 
            "dtype": nsr.dtype
        }
        # Unseeded selection advances the ordinary random stream.
        if selection_seed is None:
            uniform = tf.random.uniform(**uniform_kwargs)
        # An explicit seed fixes the selected subset across computation modes.
        else:
            uniform = tf.random.stateless_uniform(
                seed=tf.constant((selection_seed, 0), dtype=tf.int32), 
                **uniform_kwargs
            )

        gumbel = -tf.math.log(-tf.math.log(uniform))
        removal_order = tf.argsort(tf.math.log(nsr) + gumbel, direction="DESCENDING")

        # Keep Python chunking and unstack 
        # usable while tracing a tf.function.
        return tf.ensure_shape(
            tf.sort(removal_order[drop_count:]), 
            tuple([self.max_t - drop_count])
        )

    def _get_timestep_weights(self, timesteps: tf.Tensor) -> tf.Tensor:
        """Return uniform or normalized SNR weights for retained ensemble steps.

        Args:
            timesteps (tf.Tensor): Nonempty int32 vector of retained timestep IDs.

        Returns:
            tf.Tensor: Metric-dtype vector matching timesteps. Unweighted mode
            returns ones; weighted mode normalizes the selected SNR weights in
            stable precision before casting. Predictors divide by sum(weights).

        Raises:
            tf.errors.InvalidArgumentError: A retained ID is outside the SNR-weight
                vector in weighted mode; unweighted mode only creates matching ones.
        """

        # Preserve a uniform mean when schedule-aware weighting is disabled.
        if not self.weighted:
            return tf.ones_like(timesteps, dtype=self.dtype)

        weights = tf.gather(self._get_softmax_log_snr(), timesteps)

        return tf.cast(weights / tf.reduce_sum(weights), self.dtype)

    def _noisify_timestep_block(
        self, 
        x: tf.Tensor, 
        timesteps: tf.Tensor
    ) -> tf.Tensor:
        """Create a noisy timestep block, preserving seeded streams across chunking.

        Each logical timestep owns a child seed derived only from the master
        seed and timestep ID. Batched and chunked prediction therefore request
        identical noising streams regardless of their network-call grouping.

        Mode-invariance applies when an effective seed exists and the input batch
        shape/order is unchanged. Without one, wrapper.noisify supplies advancing
        stateful random noise. The seed does not include an example identifier, so
        changing evaluation batch partitioning need not preserve each example's noise.

        Args:
            x (tf.Tensor): Clean images shaped ``[batch,height,width,channels]``.
            timesteps (tf.Tensor): Nonempty int32 vector of original timestep IDs
                with a statically known length; IDs need not be consecutive.

        Returns:
            tf.Tensor: Noisy replicas shaped
            ``[batch,len(timesteps),height,width,channels]``.

        Raises:
            ValueError: The timestep count is unknown at trace time or empty, so
                unstack/stack cannot construct the block.
            tf.errors.InvalidArgumentError: A timestep is outside the stored schedule
                or an image shape is incompatible with forward noising.

        Notes:
            x is already in diffusion-model coordinates; this helper does not
            preprocess external pixels. In unseeded mode it advances noise RNG
            state. Prediction training flags may additionally update normalization
            state or consume network stochastic streams.
        """

        batch_shape = tf.reshape(tf.shape(x)[0], tuple([1]))
        timestep_seeds = (
            tf.constant(self._timestep_seeds, dtype=tf.int32)
            if self._timestep_seeds is not None else None
        )
        noised_by_timestep = []
        for timestep in tf.unstack(timesteps):
            timestep_batch = tf.fill(batch_shape, timestep)

            # Seeded metrics use counter-free noise so compute mode and prior
            # random calls cannot change a logical timestep's realization.
            if timestep_seeds is not None:
                noises = tf.random.stateless_normal(
                    tf.shape(x), 
                    seed=tf.stack((tf.gather(timestep_seeds, timestep), 0)), 
                    dtype=x.dtype
                )
                x_t = self.diffusion_clf.q_sample(
                    x, 
                    timestep_batch, 
                    noises
                )
            # Preserve ordinary advancing randomness for explicitly unseeded use.
            else:
                x_t, *_ = self.diffusion_clf.noisify(
                    x, 
                    timestep_batch, 
                    seed=None
                )

            noised_by_timestep.append(x_t)

        return tf.stack(noised_by_timestep, axis=1)

    @property
    def network(self) -> tf.keras.Model:
        """Resolve the selected network after any wrapper reconstruction.

        Returns:
            network (tf.keras.Model): Current raw or EMA prediction copy. Callers
                tracing a graph must retrace after changing the model topology.

        Raises:
            ValueError: The wrapper can no longer resolve the configured raw/EMA
                selector after its state has changed.
        """

        return self.diffusion_clf.get_network(self.network_name)

    def reset_state(self) -> None:
        """Reset correct-example and example-count accumulators to zero.

        Args:
            None.

        Returns:
            None: Clears the delegated tracker's accumulated correct and example weights;
            network selection and ensemble configuration remain intact.

        Raises:
            None: The initialized Keras tracker's two accumulators are assigned zero.
        """

        self.tracker.reset_state()

    def update_state(
        self, 
        y_true: tf.Tensor, 
        y_pred: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> None:
        """Accumulate sparse categorical accuracy statistics.

        Args:
            y_true (tf.Tensor): Already mapped zero-based sparse targets [B] or [B,1]. This
                low-level
                method does not map original dataset labels; test_step performs that
                mapping for dynamic wrappers.
            y_pred (tf.Tensor): Floating scores shaped ``[batch, num_classes]``. Scores may
                be logits or probabilities because accuracy uses ``argmax``.
            sample_weight (tf.Tensor | None): Optional per-example weights.
                Defaults to ``None``.

        Returns:
            None: Internal correct and total counts are updated in place.

        Raises:
            ValueError or tf.errors.InvalidArgumentError: Target, prediction or
                sample-weight dimensions cannot be aligned by SparseCategoricalAccuracy.
        """

        # TensorFlow 2.10 misreads a one-column prediction as binary output.
        if getattr(self.network, "dynamic_num_classes", False) \
        and y_pred.shape[-1] == 1:
            y_pred = tf.concat([
                y_pred, 
                tf.zeros_like(y_pred)
            ], axis=-1)

        self.tracker.update_state(
            y_true, y_pred, 
            sample_weight=sample_weight
        )

    def result(self) -> tf.Tensor:
        """Return cumulative accuracy.

        Args:
            None.

        Returns:
            tf.Tensor: Scalar floating value from the internal sparse categorical
            accuracy tracker.

        Raises:
            None: Reading the initialized tracker returns its metric-dtype scalar;
                zero accumulated weight yields zero through safe division.
        """

        return self.tracker.result()

    def ensemble_predict_batched(
        self, 
        x: tf.Tensor, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Average predictions after creating all retained timestep replicas.

        The noisy image tensor spans every retained timestep in this mode.
        Each classifier call is limited to ``prediction_batch_size`` rows, or
        the original batch size when that option is None.

        The returned mean is in metric dtype and need not sum to one when head
        coefficients do not sum to one. With separate_probas=True a final softmax
        normalizes the null-plus-class-conditioned scores. This method does not update
        accuracy counts; use test_step or update_state to accumulate a metric.

        Args:
            x (tf.Tensor): Clean floating image tensor
                ``[batch, height, width, channels]``.
            training (bool | tf.Tensor | None): Optional flag forwarded to
                ``network.predict_class``.
                Normally false for metric evaluation.
                Defaults to ``None``.

        Returns:
            tf.Tensor: Floating scores shaped ``[batch, num_classes]`` containing
            the uniform or SNR-weighted mean over retained timesteps.

        Raises:
            TypeError: The selected classifier does not return its full-output tuple.
            ValueError: A requested head is missing or known image/head dimensions disagree.
            tf.errors.InvalidArgumentError: Dynamic noising, reshape or prediction
                dimensions are inconsistent.

        Notes:
            x is already in diffusion-model coordinates; this helper does not
            preprocess external pixels. In unseeded mode it advances noise RNG
            state. Prediction training flags may additionally update normalization
            state or consume network stochastic streams.
        """

        batch_size = tf.shape(x)[0]
        ts = self._select_timesteps()
        num_timesteps = ts.shape[0]

        x_rep = self._noisify_timestep_block(
            x, 
            timesteps=ts
        )
        x_rep = tf.reshape(
            x_rep, 
            tf.concat(([-1], tf.shape(x)[1:]), axis=0)
        )
        t_rep = tf.tile(ts, multiples=[batch_size])
        uncond_labels = tf.zeros(
            tuple([batch_size * num_timesteps]), 
            dtype=tf.int32
        )

        cls_pred = self._predict_classes(
            (x_rep, t_rep, uncond_labels), 
            input_batch_size=batch_size, 
            training=training
        )
        cls_pred = tf.reshape(
            cls_pred, 
            (batch_size, num_timesteps, -1)
        )

        weights = self._get_timestep_weights(ts)
        denominator = tf.reduce_sum(weights)
        cls_pred = cls_pred * tf.reshape(weights, (1, num_timesteps, 1))

        total_pred = tf.reduce_sum(cls_pred, axis=1) / denominator

        # Separate conditioning uses a final softmax; ordinary 
        # head mixtures retain their weighted scores.
        return tf.nn.softmax(
            total_pred, 
            axis=-1
        ) if self.separate_probas else total_pred

    def ensemble_predict_chunked(
        self, 
        x: tf.Tensor, 
        training: bool | tf.Tensor | None = None
    ) -> tf.Tensor:
        """Average retained timestep predictions using bounded-size network calls.

        Timesteps are selected once for the input batch, then grouped in
        increasing order. Dropped steps are neither noised nor classified.

        Args:
            x (tf.Tensor): Clean floating image tensor
                ``[batch, height, width, channels]``.
            training (bool | tf.Tensor | None): Optional flag forwarded to
                ``network.predict_class``.
                Defaults to ``None``.

        Returns:
            tf.Tensor: Metric-dtype scores [B, num_classes]. Only B*t_chunk_size
            noisy replicas are built at a time (the final chunk may be shorter).
            Classifier calls are further limited by prediction_batch_size. With
            separate_probas=True a final softmax normalizes the combined conditional
            scores; otherwise the coefficient-weighted timestep mean is returned.

        Raises:
            TypeError: The selected classifier does not return its full-output tuple.
            ValueError: A requested head is missing or known image/head dimensions disagree.
            tf.errors.InvalidArgumentError: Dynamic noising, reshape or prediction
                dimensions are inconsistent.

        Notes:
            x is already in diffusion-model coordinates; this helper does not
            preprocess external pixels. In unseeded mode it advances noise RNG
            state. Prediction training flags may additionally update normalization
            state or consume network stochastic streams.
        """

        batch_size = tf.shape(x)[0]
        num_classes = self.network.num_classes
        timestep_list = self._select_timesteps()
        num_timesteps = timestep_list.shape[0]
        weights = self._get_timestep_weights(timestep_list)

        pred_sum = tf.zeros(
            (batch_size, num_classes), 
            dtype=self.dtype
        )
        for start in range(0, num_timesteps, self.t_chunk_size):
            # Graph execution must finish the previous prediction before building
            # the next block's replicas and classifier activations.
            with tf.control_dependencies([pred_sum]):
                chunk_t = min(self.t_chunk_size, num_timesteps - start)
                ts_chunk = timestep_list[start: start + chunk_t]
                t_rep = tf.tile(ts_chunk, multiples=[batch_size])
                uncond_labels = tf.zeros(
                    tuple([batch_size * chunk_t]), 
                    dtype=tf.int32
                )

                x_rep = self._noisify_timestep_block(
                    x, 
                    timesteps=ts_chunk
                )
                x_rep = tf.reshape(
                    x_rep, 
                    tf.concat(([-1], tf.shape(x)[1:]), axis=0)
                )

                cls_pred = self._predict_classes(
                    (x_rep, t_rep, uncond_labels), 
                    input_batch_size=batch_size, 
                    training=training
                )
                cls_pred = tf.reshape(
                    cls_pred, 
                    (batch_size, chunk_t, num_classes)
                )

                chunk_weights = tf.reshape(
                    weights[start: start + chunk_t], 
                    (1, chunk_t, 1)
                )
                cls_pred = cls_pred * chunk_weights

                pred_sum += tf.reduce_sum(cls_pred, axis=1)

        total_pred = pred_sum / tf.reduce_sum(weights)

        # Apply final softmax only for separately 
        # conditioned class scores.
        return tf.nn.softmax(
            total_pred, 
            axis=-1
        ) if self.separate_probas else total_pred

    def test_step(
        self, 
        y_true: tf.Tensor, 
        x: tf.Tensor, 
        sample_weight: tf.Tensor | None = None
    ) -> tf.Tensor:
        """Update accuracy from one labeled image batch.

        Dynamic original labels are mapped through the wrapper's seen_classes before
        accuracy accumulation. Prediction explicitly uses inference behavior even
        when a caller invokes the metric inside an enclosing training context.
        The wrapper prepares image values and resolution before ensemble noising.

        Args:
            y_true (tf.Tensor): Sparse integer labels shaped ``[batch]`` or
                ``[batch, 1]``.
            x (tf.Tensor): Clean external pixel images shaped
                ``[batch, height, width, channels]`` or grayscale ``[batch, height, width]``.
            sample_weight (tf.Tensor | None): Optional per-example weights.
                Defaults to ``None``.

        Returns:
            tf.Tensor: Scalar floating cumulative accuracy.

        Raises:
            ValueError: Public preprocessing or a requested classifier head is invalid.
            tf.errors.InvalidArgumentError: A dynamic target is absent from seen_classes,
                or image/target/weight dimensions disagree during prediction or tracking.
        """

        x = self.diffusion_clf.prepare_images(x)
        y_pred = self.ensemble_predict(x, training=False)
        # Map original dataset labels to dense classifier 
        # targets only for a dynamic vocabulary.
        if getattr(self.network, "dynamic_num_classes", False):
            y_true = self.diffusion_clf._map_classes(y_true)

        self.update_state(
            y_true, y_pred, 
            sample_weight=sample_weight
        )

        return self.result()

    def evaluate(
        self, 
        dataset: Any, 
        verbose: bool = True
    ) -> np.generic:
        """Evaluate a finite iterable of ``(images, labels)`` batches.

        This convenience loop prints progress and does not reset existing
        metric state. Call :meth:`reset_state` first when an independent result
        is required.

        Args:
            dataset (Any): Sized iterable yielding ``(images, labels)`` or
                ``(images, labels, sample_weight)`` batches. ``len(dataset)``
                must work.
            verbose (bool): Print batch progress when true.
                Defaults to ``True``.

        Returns:
            np.generic: NumPy scalar containing cumulative sparse categorical
            accuracy.

        Raises:
            ValueError: A dataset batch contains neither two nor three items.
            TypeError: The iterable has no usable finite length or its batches are
                malformed.
        """

        dataset_len = len(dataset)

        for i, batch in enumerate(dataset):
            # Treat two-item batches as unweighted examples and labels.
            if len(batch) == 2:
                x, y = batch
                sample_weight = None
            # Forward the third batch item as per-example sample weights.
            elif len(batch) == 3:
                x, y, sample_weight = batch
            # Reject dataset batches outside the supported Keras tuple forms.
            else:
                raise ValueError(
                    "dataset batches must contain two or three values."
                )

            acc = self.test_step(
                y, x, 
                sample_weight=sample_weight
            )
            # Display the completed batch's value, including the final result.
            if verbose:
                print(
                    f"\rStep ({i+1}/{dataset_len}) --- "
                    f"Ensemble Accuracy: {float(acc):.4f}", 
                    end='', 
                    flush=True
                )

        # Finish the in-place progress line when one was printed.
        if verbose:
            print(flush=True)

        return self.result().numpy()


# Evaluate one synthetic image with all default ensemble settings.
if __name__ == "__main__":
    from diffusion.models.transformer.di_t_classifier import DiTClassifier
    from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier


    network = DiTClassifier()
    model = DiffusionClassifier(network=network)
    metric = EnsembleAccuracy(model)
    images = tf.zeros((1, network.image_size, network.image_size, network.channels))
    labels = tf.zeros(tuple([1]), dtype=tf.int32)
    accuracy = metric.test_step(labels, images)
    print({"ensemble_timesteps": metric.max_t, "accuracy": float(accuracy)})
