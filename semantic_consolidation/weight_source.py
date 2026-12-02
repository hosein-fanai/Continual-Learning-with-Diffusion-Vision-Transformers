"""Use the configured native branch for primary semantic losses and noise diagnostics."""

from collections.abc import Callable
from functools import partial


def joint_loss_for_network(wrapper: object, network_name: str) -> Callable:
    """Bind the primary objective to the same live weights as the TMCL representation."""

    # Raw retains the public wrapper hook used by ordinary trainers and test doubles.
    if network_name == "raw":
        return wrapper.compute_joint_primary_losses
    # A missing EMA cannot supply gradients for an EMA-selected phase.
    if network_name != "ema" or not wrapper.use_ema:
        raise ValueError("Semantic EMA losses require an EMA-enabled wrapper.")
    return partial(wrapper.compute_joint_primary_losses, network_name="ema")
