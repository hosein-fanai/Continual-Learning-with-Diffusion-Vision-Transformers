"""Public settings and trainer for TMCL on the native DiT classifier.

Importing TMCLSettings is sufficient to construct and validate a representation
recipe. Requesting TMCLTrainer loads TensorFlow and the training implementation.
For a complete continual experiment, the shared Config owns task scheduling,
raw-data preprocessing, evaluation and checkpoint paths.
"""

from semantic_consolidation.tmcl_config import TMCLSettings


__all__ = ["TMCLTrainer", "TMCLSettings"]


def __getattr__(name: str) -> object:
    """Load the TensorFlow trainer only when the public training API is requested.

    The attribute name TMCLTrainer resolves to the trainer class. Any other unresolved
    name raises AttributeError.
    """

    # Settings remain usable without initializing the numerical runtime.
    if name == "TMCLTrainer":
        from semantic_consolidation.tmcl import TMCLTrainer


        return TMCLTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
