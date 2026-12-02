"""First-task TMCL view invariance during the ordinary DiT classifier fit."""

from contextlib import contextmanager
from collections.abc import Iterator

import tensorflow as tf

from semantic_consolidation.augmentation import consolidation_views
from semantic_consolidation.objectives import multiview_barlow_loss
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_adapter import TMCLDiTAdapter
from semantic_consolidation.tmcl_phases import build_tmcl_heads


class _ProjectorEarlyStopping(tf.keras.callbacks.Callback):
    """Keep the VI projector and its Adam state paired with a native best-weight restore."""

    def __init__(self, trainer: TMCLTrainer, stopping: tf.keras.callbacks.EarlyStopping) -> None:
        """Observe the native callback immediately after it selects or restores a checkpoint.

        trainer holds the semantic variables. stopping is the ordinary restoring Keras
        callback that owns best-epoch selection.
        """

        super().__init__()
        self.trainer = trainer
        self.stopping = stopping
        self.snapshot = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Capture exactly the trained epoch selected by this ordinary early-stopping callback.

        epoch is the zero-based Keras epoch. The paired callback's best_epoch and
        best_weights select the snapshot. Its decision is used even when logs is None.
        """

        # Keras may skip unmonitored epochs or wait until its configured start_from_epoch.
        if self.stopping.best_weights is not None and self.stopping.best_epoch == epoch and self.trainer.heads is not None:
            variables = [*self.trainer.heads["vi"].variables, *self.trainer.representation_optimizer.variables]
            self.snapshot = [(variable, variable.numpy()) for variable in variables]

    def on_train_end(self, logs: dict | None = None) -> None:
        """Restore the semantic variables immediately after Keras restores the network.

        The saved VI weights and representation optimizer state are restored in place.
        Optional Keras logs are unused. An empty snapshot leaves the variables as trained.
        """

        for variable, value in self.snapshot:
            variable.assign(value)


class JointPretraining:
    """Own the VI forward on the raw student and reuse the trainer's VI projector."""

    def __init__(self, wrapper: tf.keras.Model, trainer: TMCLTrainer, weight: float) -> None:
        """Bind VI to the raw student while retaining the configured trainable block selection.

        wrapper supplies the ordinary raw student, trainer supplies semantic settings and
        projector state, and weight scales VI within the joint objective.
        """

        self.trainer = trainer
        self.settings = trainer.settings
        self.weight = weight
        self.adapter = TMCLDiTAdapter(
            wrapper, backbone_scope=self.settings.backbone_scope, modulation_blocks=self.settings.modulation_blocks, 
            trainable_blocks=self.settings.trainable_blocks, network_name="raw", seed=self.settings.seed
        )
        selected = {id(v) for v in self.adapter.backbone_variables}
        # A denoiser head reserved for joint supervision receives only its ordinary loss gradient here.
        if self.settings.consolidation_train_denoiser_head:
            selected.difference_update(id(v) for v in self.adapter.denoiser_head_variables)
        self.excluded = [v for v in wrapper.network.trainable_variables if id(v) not in selected]
        self.metric = tf.keras.metrics.Mean(name="tmcl_pretrain_loss")

    def fit_callbacks(self, callbacks: list | tf.keras.callbacks.CallbackList | None) -> list:
        """Pair each restoring EarlyStopping with the matching semantic state snapshot.

        Pass callbacks as a list, a Keras CallbackList or None. None returns an empty
        list. The returned list preserves callback order and inserts semantic-state
        tracking immediately after each early stopper that restores its best weights.
        """

        callbacks = callbacks.callbacks if isinstance(callbacks, tf.keras.callbacks.CallbackList) else callbacks
        result = []
        for callback in callbacks or []:
            result.append(callback)
            # The native callback still owns monitor selection, patience and ordinary weights.
            if isinstance(callback, tf.keras.callbacks.EarlyStopping) and callback.restore_best_weights:
                result.append(_ProjectorEarlyStopping(self.trainer, callback))
        return result

    def loss(self, images: tf.Tensor) -> tf.Tensor:
        """Return the unweighted scalar VI loss for one model-coordinate NHWC batch.

        images supplies float32 [B,H,W,C] in wrapper coordinates. Views share the raw
        student and VI projector. The training wrapper applies the configured weight
        to the returned float32 scalar when forming its total loss. A singleton returns
        zero and skips projector creation because one row cannot estimate a correlation.
        """

        # A singleton still trains the denoiser and classifier but cannot estimate a correlation.
        if int(tf.shape(images)[0]) < 2:
            return tf.constant(0., tf.float32)
        settings = self.settings
        wrapper = self.adapter.wrapper
        seed = tf.stack([tf.cast(settings.seed, tf.int32), tf.cast(wrapper.optimizer.iterations, tf.int32)])
        views = consolidation_views(
            images, wrapper, num_views=settings.augmentation_views, image_size=None, 
            mnist_augmentation=settings.mnist_augmentation, seed=seed
        )
        # Stop only VI gradients at excluded weights; joint training uses their native values elsewhere.
        mapping = [(v, tf.stop_gradient(v.value)) for v in self.excluded]
        with tf.keras.StatelessScope(state_mapping=mapping) as scope:
            features = self.adapter.features(tf.concat(views, axis=0), training=True)
        for variable in wrapper.network.non_trainable_variables:
            updated = scope.get_current_value(variable)
            # Retain native changes such as random stream advances from selected stochastic blocks.
            if updated is not None:
                variable.assign(updated)
        # Build once using the actual raw feature width; subsequent semantic phases reuse these heads.
        if self.trainer.heads is None:
            self.trainer.feature_dim = int(features.shape[-1])
            self.trainer.heads = build_tmcl_heads(self.trainer.feature_dim, settings, seed=settings.seed)
            self.trainer._build_representation_optimizer()
        projections = self.trainer.heads["vi"](features, training=True)
        loss = multiview_barlow_loss(
            tf.split(projections, len(views)), off_diagonal_weight=settings.redundancy_weight, scale=settings.barlow_scale
        )
        self.metric.update_state(loss, sample_weight=tf.shape(images)[0])
        return loss

    def update_projector(self, tape: tf.GradientTape, total_loss: tf.Tensor) -> None:
        """Apply this same minibatch objective to the projector's persistent TMCL optimizer.

        Use tape to differentiate total_loss with respect to the VI projector.
        Disconnected gradients leave their parameter state untouched.
        """

        # A first singleton minibatch has no VI projector or correlation objective.
        if self.trainer.heads is not None:
            variables = self.trainer.heads["vi"].trainable_variables
            pairs = [(g, v) for g, v in zip(tape.gradient(total_loss, variables), variables) if g is not None]
            # Later singleton minibatches leave existing projector moments untouched.
            if pairs:
                self.trainer.representation_optimizer.apply_gradients(pairs)


@contextmanager
def joint_pretraining(wrapper: tf.keras.Model, trainer: TMCLTrainer, weight: float) -> Iterator[None]:
    """Enable the hybrid v2 VI term during one ordinary raw-student fit.

    A zero weight leaves the wrapper on its normal execution path. A nonzero
    weight enables eager steps for the scoped adapter and binds the trainer's
    persistent projector. Exiting the context restores the prior eager setting
    and clears the cached train/test functions.
    """

    # Explicitly disabling VI avoids augmentation, projector allocation and eager execution.
    if weight == 0:
        yield
        return
    phase = JointPretraining(wrapper, trainer, weight)
    eager = wrapper.run_eagerly
    object.__setattr__(wrapper, "_tmcl_joint_pretraining", phase)
    try:
        # The scoped native block-mode adapter requires eager student steps.
        wrapper.run_eagerly = True
        wrapper.train_function = wrapper.test_function = None
        yield
    finally:
        wrapper.run_eagerly = eager
        wrapper.train_function = wrapper.test_function = None
        object.__delattr__(wrapper, "_tmcl_joint_pretraining")
