"""Task-modulated contrastive learning with the native DiT backbone."""

from semantic_consolidation.tmcl_config import TMCLSettings


__all__ = ["TMCLTrainer", "TMCLSettings"]


def __getattr__(name: str) -> object:
    """Load the TensorFlow trainer only when the public training API is requested."""

    # Settings remain usable without initializing the numerical runtime.
    if name == "TMCLTrainer":
        from semantic_consolidation.tmcl import TMCLTrainer


        return TMCLTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
