"""Native TensorFlow optimizers with the reference TMCL update equations.

The official TMCL implementation uses PyTorch AdamW. Keras 3.11.2 AdamW instead
inherits Adam's epsilon-hat formulation. Changing only its epsilon value does
not make the two updates equivalent: the reference adds epsilon after bias
correction of the second moment. This subclass changes that update while
retaining native Keras slots, decay/exclusions, serialization and callbacks.

Primary implementations consulted:
https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adamw.py
https://github.com/keras-team/keras/blob/v3.11.2/keras/src/optimizers/adam.py
https://github.com/keras-team/keras/blob/v3.11.2/keras/src/optimizers/adamw.py
https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/sgd.py
https://github.com/keras-team/keras/blob/v3.11.2/keras/src/optimizers/sgd.py

The supported TMCL route uses float32 parameters. Registered per-parameter
counters advance only when a gradient is supplied, including zero gradients;
the native group iteration counter remains responsible for learning-rate
schedules and update budgets. Counters are checkpointed with the moments and
cannot be inferred from legacy state when parameters were intermittently
omitted. IndexedSlices are interpreted as their summed dense gradient,
including repeated indices, rather than claiming sparse PyTorch AdamW support.
No PyTorch dependency or global optimizer replacement is added.
"""

from __future__ import annotations

import tensorflow as tf


def tmcl_weight_decay_exclusions(variables: list[tf.Variable], 
                                 modules: list[tf.keras.layers.Layer]) -> list[tf.Variable]:
    """Select normalization parameters and biases by their native Keras owners.

    The official TMCL optimizer uses Lightly's ``get_weight_decay_parameters``
    with ``decay_norm=False`` and ``decay_bias=False``. Its rule concerns layer
    and parameter roles, not tensor rank: Keras attention biases and multi-axis
    normalization scales can be matrices, while ordinary trainable vectors must
    still receive decay. AdaLN conditioning projections remain ordinary Dense
    parameters; only their biases, not their kernels, are excluded.

    Args:
        variables (list[tf.Variable]): The optimizer group's native variables.
            The returned list preserves their order and removes shared identities.
        modules (list[tf.keras.layers.Layer]): Built root layers containing every
            group variable, including the backbone and relevant projector heads.
            Descendants and normalization subclasses are inspected recursively.

    Returns:
        list[tf.Variable]: Exact identities to pass to the native optimizer's
            ``exclude_from_weight_decay(var_list=...)`` before building it.

    Raises:
        ValueError: A group variable has no owner in the supplied roots.

    Keras 3.11.2's layer traversal and direct-variable collections are used so
    a normalization subclass does not accidentally exempt a child Dense kernel.
    Reference: https://github.com/lightly-ai/lightly/blob/v1.5.13/lightly/models/utils.py
    """

    normalization_types = (
        tf.keras.layers.BatchNormalization, tf.keras.layers.LayerNormalization, 
        tf.keras.layers.GroupNormalization, tf.keras.layers.RMSNormalization
    )
    owned_ids = set()
    excluded_ids = set()
    visited = set()
    for module in modules:
        for layer in module._flatten_layers(include_self=True, recursive=True):
            # Shared sublayers can occur under several backbone/head roots.
            if id(layer) in visited:
                continue
            visited.add(id(layer))
            normalization = isinstance(layer, normalization_types)
            for variable in layer._trainable_variables:
                owned_ids.add(id(variable))
                parameter_name = getattr(variable, "path", variable.name).rsplit("/", 1)[-1].split(":", 1)[0]
                # The reference recognizes names ending in bias, regardless of shape.
                if normalization or parameter_name.endswith("bias"):
                    excluded_ids.add(id(variable))
    # Missing ownership could silently apply decay to an unrecognized normalizer.
    if any(id(variable) not in owned_ids for variable in variables):
        raise ValueError("Every TMCL optimizer variable must belong to the supplied Keras modules.")
    result = []
    for variable in variables:
        # Preserve optimizer order while returning each shared exclusion only once.
        if id(variable) in excluded_ids:
            result.append(variable)
            excluded_ids.remove(id(variable))
    return result


@tf.keras.utils.register_keras_serializable(package="SemanticConsolidation")
class TMCLAdamW(tf.keras.optimizers.AdamW):
    """Apply AdamW with epsilon outside the bias-corrected second-moment root.

    For moment estimates ``m`` and ``v`` after that parameter's update ``t``,
    the adaptive update is
    ``lr * m / (1 - beta_1**t) / (sqrt(v / (1 - beta_2**t)) + epsilon)``.
    AMSGrad substitutes the running maximum of uncorrected second moments before
    this correction. Native Keras applies decoupled weight decay separately.

    This preserves the reference equation, not bitwise equality across kernels or
    frameworks. In particular, native Keras decay uses subtraction, and sparse
    gradients are explicitly densified for this small native DiT adaptation.
    """

    def __init__(self, learning_rate: float | tf.keras.optimizers.schedules.LearningRateSchedule = 0.001, 
                 weight_decay: float = 0.004, beta_1: float = 0.9, beta_2: float = 0.999, 
                 epsilon: float = 1e-8, amsgrad: bool = False, name: str = "tmcl_adamw", 
                 **kwargs: object) -> None:
        """Configure the reference AdamW update for float32 variables.

        Args:
            learning_rate: Nonnegative step size or Keras schedule, default 0.001.
                A schedule reads the optimizer's shared iteration count.
            weight_decay: Nonnegative decoupled decay coefficient, default 0.004.
                Zero disables decay. TMCL callers supply their phase's value.
            beta_1: First-moment retention in [0, 1), default 0.9.
            beta_2: Second-moment retention in [0, 1), default 0.999.
            epsilon: Positive denominator stabilizer, default 1e-8, added after
                taking the square root of the bias-corrected second moment.
            amsgrad: If True, keep a maximum second-moment slot per variable.
                The default False uses the current second moment.
            name: Keras optimizer name, default ``"tmcl_adamw"``.
            **kwargs: Additional native Keras optimizer options, such as clipping.
        """

        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, beta_1=beta_1, 
            beta_2=beta_2, epsilon=epsilon, amsgrad=amsgrad, name=name, **kwargs
        )

    def build(self, var_list: list[tf.Variable]) -> None:
        """Create native moments and one checkpointed integer clock per parameter.

        Supply every parameter this optimizer may update in ``var_list``, including
        those that first receive gradients in a later phase. Each receives
        float32 moments of its own shape and a scalar int64 update count.
        Repeated builds preserve the slots. An initial build with a parameter
        of another dtype raises ValueError.
        """

        # Repeated builds must preserve both native slots and parameter update counts.
        if self.built:
            return
        # Mixed parameter precision changes the supported reference calculation.
        if any(tf.as_dtype(variable.dtype) != tf.float32 for variable in var_list):
            raise ValueError("TMCLAdamW supports float32 parameters only.")
        super().build(var_list)
        self._parameter_steps = [self.add_variable(
            shape=(), initializer="zeros", dtype="int64", name=f"parameter_step_{index}"
        ) for index in range(len(var_list))]

    def rebind_after_growth(self, variables: list[tf.Variable], sources: dict[int, tf.Variable], 
                            modules: list[tf.keras.layers.Layer]) -> TMCLAdamW:
        """Restore Adam state to rebuilt native parameters and unchanged projection heads.

        ``variables`` gives the new float32 parameter list. In ``sources``,
        map each replaced variable's Python identity to its pre-growth variable.
        Unchanged variables map to themselves by default. The Keras root layers
        in ``modules`` identify biases and normalization parameters for decay exclusions.
        The returned optimizer preserves the shared iteration count, per-variable
        counts and old moments. Added coordinates start with zero moments.
        Missing or duplicate successors, rank changes and shrinking shapes raise
        ValueError. An unregistered source variable can fail optimizer lookup.
        """

        replacement = type(self).from_config(self.get_config())
        replacement.exclude_from_weight_decay(var_list=tmcl_weight_decay_exclusions(variables, modules))
        replacement.build(variables)
        replacement.iterations.assign(self.iterations)
        old_indices = [self._get_variable_index(sources.get(id(variable), variable)) for variable in variables]
        # Every previously trained parameter has exactly one successor, including unchanged heads.
        if sorted(old_indices) != list(range(len(self._parameter_steps))):
            raise ValueError("Class growth must preserve each TMCL optimizer parameter exactly once.")
        slots = ["_momentums", "_velocities"]
        # AMSGrad stores one additional maximum per parameter.
        if self.amsgrad:
            slots.append("_velocity_hats")
        for index, old_index in enumerate(old_indices):
            replacement._parameter_steps[index].assign(self._parameter_steps[old_index])
            for name in slots:
                old = getattr(self, name)[old_index]
                new = getattr(replacement, name)[index]
                padding = [[0, after - before] for before, after in zip(old.shape, new.shape, strict=True)]
                # Only leading-slice expansion is part of native class growth.
                if any(size < 0 for _, size in padding):
                    raise ValueError("Class growth cannot shrink TMCL optimizer parameters.")
                new.assign(old if old.shape == new.shape else tf.pad(old, padding))
        return replacement

    def update_step(self, gradient: tf.Tensor | tf.IndexedSlices, variable: tf.Variable, 
                    learning_rate: tf.Tensor) -> None:
        """Update native moments and apply the reference bias-corrected denominator.

        Bias corrections use float64 scalar arithmetic before conversion to
        the parameter dtype, matching the reference's Python-scalar powers.
        Parameter and moment arithmetic remains float32. Sparse indices are
        summed before squaring, so duplicated embedding indices have their
        mathematically correct dense-gradient second moment. Native Keras filters
        missing gradients before decay and this method; supplied zero gradients
        still advance their parameter clock and update moments. Group iterations
        remain untouched here so learning-rate schedules retain their own clock.

        ``gradient`` is a dense tensor matching the shape of the registered
        float32 ``variable``, or IndexedSlices with that dense shape.
        ``learning_rate`` is the current scalar step size. The method updates
        the variable and its slots in place and returns None.
        """

        gradient = tf.cast(tf.convert_to_tensor(gradient), variable.dtype)
        rate = tf.cast(learning_rate, variable.dtype)
        index = self._get_variable_index(variable)
        counter = self._parameter_steps[index]
        self.assign_add(counter, 1)
        step = tf.cast(counter, tf.float64)
        momentum = self._momentums[index]
        velocity = self._velocities[index]
        self.assign_add(momentum, (gradient - momentum) * tf.cast(1. - self.beta_1, variable.dtype))
        self.assign(
            velocity, tf.cast(self.beta_2, variable.dtype) * velocity
            + tf.cast(1. - self.beta_2, variable.dtype) * tf.square(gradient)
        )
        # AMSGrad preserves the native maximum slot and checkpoint representation.
        if self.amsgrad:
            maximum = self._velocity_hats[index]
            self.assign(maximum, tf.maximum(maximum, velocity))
            velocity = maximum
        beta_1 = tf.convert_to_tensor(self.beta_1, dtype=tf.float64)
        beta_2 = tf.convert_to_tensor(self.beta_2, dtype=tf.float64)
        correction_1 = tf.cast(1. - tf.pow(beta_1, step), variable.dtype)
        correction_2_root = tf.cast(tf.sqrt(1. - tf.pow(beta_2, step)), variable.dtype)
        denominator = tf.sqrt(velocity) / correction_2_root + tf.cast(self.epsilon, variable.dtype)
        self.assign_sub(variable, (rate / correction_1) * momentum / denominator)


@tf.keras.utils.register_keras_serializable(package="SemanticConsolidation")
class TMCLSGD(tf.keras.optimizers.SGD):
    """Use an unscaled momentum buffer for the reference cosine-LR linear probe.

    With zero dampening, ``buffer = momentum * buffer + gradient`` followed by
    ``parameter -= current_lr * buffer``. Native Keras instead stores a buffer
    containing historical learning rates; these differ when the rate changes.
    The optional Nesterov direction is ``gradient + momentum * buffer``.

    The reference readout has zero weight decay. Nonzero decay is unsupported
    here because native Keras decouples it while reference SGD couples it into
    the gradient. Native slots and configuration serialization are retained.
    """

    def __init__(self, learning_rate: float | tf.keras.optimizers.schedules.LearningRateSchedule = 0.01, 
                 momentum: float = 0.9, nesterov: bool = False, weight_decay: float | None = None, 
                 name: str = "tmcl_sgd", **kwargs: object) -> None:
        """Configure zero-dampening SGD for the float32 linear readout.

        Args:
            learning_rate: Nonnegative step size or Keras schedule, default 0.01.
                The current value scales the entire update direction.
            momentum: Fraction in [0, 1] of the previous gradient buffer
                retained at each update, default 0.9. Zero gives ordinary SGD.
            nesterov: If True, add momentum times the updated buffer to the
                current gradient. The default False uses the updated buffer itself
                when momentum is enabled.
            weight_decay: None (default) or zero. Nonzero decay raises ValueError.
            name: Keras optimizer name, default ``"tmcl_sgd"``.
            **kwargs: Additional native Keras optimizer options.
        """

        # Nonzero native SGD decay is a different optimization equation.
        if weight_decay is not None and weight_decay != 0.:
            raise ValueError("TMCLSGD supports the reference probe's zero weight decay only.")
        super().__init__(
            learning_rate=learning_rate, momentum=momentum, nesterov=nesterov, 
            weight_decay=weight_decay, name=name, **kwargs
        )

    def build(self, var_list: list[tf.Variable]) -> None:
        """Create native momentum slots only for the supported float32 readout.

        var_list gives the parameters of the linear readout. A non-float32 parameter
        raises ValueError.
        """

        # The readout reference and its state tests use float32 parameter buffers.
        if any(tf.as_dtype(variable.dtype) != tf.float32 for variable in var_list):
            raise ValueError("TMCLSGD supports float32 parameters only.")
        super().build(var_list)

    def update_step(self, gradient: tf.Tensor | tf.IndexedSlices, variable: tf.Variable, 
                    learning_rate: tf.Tensor) -> None:
        """Apply the current rate to a native slot containing unscaled gradients.

        ``gradient`` is dense with the shape of the registered float32
        ``variable``, or IndexedSlices with that dense shape. Repeated sparse
        indices are summed during densification. The scalar ``learning_rate``
        scales the step. The method updates the variable and any momentum
        slot in place and returns None.
        """

        gradient = tf.cast(tf.convert_to_tensor(gradient), variable.dtype)
        rate = tf.cast(learning_rate, variable.dtype)
        direction = gradient
        # A zero-momentum ablation has no native momentum slot.
        if self.momentum != 0.:
            buffer = self.momentums[self._get_variable_index(variable)]
            coefficient = tf.cast(self.momentum, variable.dtype)
            self.assign(buffer, coefficient * buffer + gradient)
            direction = buffer
            # Reference Nesterov uses the freshly updated, unscaled buffer.
            if self.nesterov:
                direction = gradient + coefficient * buffer
        self.assign_sub(variable, rate * direction)
