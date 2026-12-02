"""Use the configured native branch for primary semantic losses and noise diagnostics."""

from collections.abc import Callable
from functools import partial


def joint_loss_for_network(wrapper: object, network_name: str) -> Callable:
    """Return the wrapper's differentiable primary-loss callable for raw or EMA weights.

    network_name selects raw or ema. EMA requires a separate enabled branch.
    Any unsupported selection raises ValueError. Calling the bound wrapper
    objective with model-coordinate images [B,H,W,C], integer output columns [B]
    and a corruption seed returns scalar loss, noise_loss, classifier_loss and
    barlow_loss tensors. Its training flag defaults to True. Validation passes
    False to measure these losses in inference mode.
    """

    # Raw retains the public wrapper hook used by ordinary trainers and test doubles.
    if network_name == "raw":
        return wrapper.compute_joint_primary_losses
    # A missing EMA cannot supply gradients for an EMA-selected phase.
    if network_name != "ema" or not wrapper.use_ema:
        raise ValueError("Semantic EMA losses require an EMA-enabled wrapper.")
    return partial(wrapper.compute_joint_primary_losses, network_name="ema")
