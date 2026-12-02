"""Epoch-end validation against raw rather than EMA diffusion weights.

RawNetworkValidation performs an additional evaluation with raw network
weights and appends val_raw_* metrics to epoch logs. It relies on diffusion
wrappers accepting keyword evaluation inputs and the network_name selector.
"""

from tensorflow.keras import callbacks

from inspect import signature
from typing import Any


class RawNetworkValidation(callbacks.Callback):
    """Add raw-network validation metrics to Keras epoch logs.

    Diffusion wrappers normally evaluate their EMA network. This callback makes
    an additional call with ``network_name="raw"`` and prefixes every returned
    metric with ``"val_raw_"``. The bound model must therefore implement the
    project's extended ``evaluate`` signature; a plain Keras model is not
    sufficient.

    Args:
        val_x (Any): Validation input accepted by the bound model's ``evaluate``
            method, such as an image tensor/NumPy array or a ``tf.data.Dataset``.
            When it is a dataset yielding ``(x, y)``, leave ``val_y`` as
            ``None``.
        val_y (Any | None): Optional validation targets accepted by ``model.evaluate``.
            Defaults to ``None``.

    Inputs:
        Stored validation inputs/targets plus Keras epoch indices and log
        mappings. Tensor and dataset dtypes follow the bound wrapper's normal
        evaluation contract.

    Outputs:
        Callback hooks return ``None`` and add scalar ``val_raw_*`` entries to
        the supplied epoch ``logs`` mapping. Both populated and empty mappings
        are mutated in place; when Keras supplies ``None``, results are computed
        but no external mapping exists to observe them.

    Attributes:
        val_x (Any): Validation inputs retained by reference for each epoch evaluation.
        val_y (Any | None): Optional separate targets; None when inputs already include
            targets.
    """

    def __init__(
        self, 
        val_x: Any, 
        val_y: Any | None = None
    ) -> None:
        """Store validation data for reuse at every epoch boundary.

        Args:
            val_x (Any): Validation inputs or a dataset accepted by the bound
                model's ``evaluate`` method.
            val_y (Any | None): Optional validation targets. Leave this as
                ``None`` when ``val_x`` already yields input-target pairs.
                Defaults to ``None``.

        Returns:
            None: No value is returned.

        Raises:
            None: Initialization only retains the two input objects by reference;
                their shapes, dtypes and compatibility are checked during evaluation.
        """

        super().__init__()

        self.val_x = val_x
        self.val_y = val_y

    def on_epoch_end(
        self, 
        epoch: int, 
        logs: dict[str, Any] | None = None
    ) -> None:
        """Evaluate raw weights and append the results to epoch logs.

        Args:
            epoch (int): Zero-based epoch index supplied by Keras; unused by
                this callback.
            logs (dict[str, Any] | None): Optional mutable epoch-metric mapping.
                Each raw result named ``key`` is stored under
                ``"val_raw_" + key``. A passed mapping, including an empty one,
                is mutated in place.
                Defaults to ``None``. No caller-owned log mapping is available in that case.

        Returns:
            result (None): Adds scalar raw metrics from evaluation with
                ``verbose=0`` and ``return_dict=True``. Split V2 wrappers
                evaluate both generator and discriminator phases. Use the
                ordinary fit validation path during a V2 joint fit, whose
                active test selector cannot serve this split-phase request.

        Raises:
            ValueError: The bound wrapper rejects its validation data or selected
                raw-network evaluation options.
            TypeError: The bound evaluate method does not accept the project's
                network_name/return_dict keyword contract.
            AttributeError: No compatible model is bound, or evaluate does not
                return the requested metric mapping.
        """

        # Create a local empty mapping only when Keras supplies no log mapping.
        logs = {} if logs is None else logs

        phase_options = {"eval_both": True} if "eval_both" in signature(
            self.model.evaluate
        ).parameters else {}
        raw_results = self.model.evaluate(
            x=self.val_x, 
            y=self.val_y, 
            network_name="raw", 
            return_dict=True, 
            verbose=0, 
            **phase_options
        )

        for name, value in raw_results.items():
            logs[f"val_raw_{name}"] = value


# Evaluate one synthetic batch with the callback's default raw-network policy.
if __name__ == "__main__":
    import tensorflow as tf

    from diffusion.models.transformer.diffusion_transformer import DiffusionTransformer
    from diffusion.models.wrapper.diffusion_model import DiffusionModel


    network = DiffusionTransformer()
    model = DiffusionModel(network)
    model.compile()
    images = tf.zeros((1, network.image_size, network.image_size, network.channels))
    labels = tf.zeros(tuple([1]), dtype=tf.int32)
    dataset = tf.data.Dataset.from_tensors((images, labels))
    callback = RawNetworkValidation(dataset)
    callback.set_model(model)
    logs = {}
    callback.on_epoch_end(0, logs)
    print(logs)
