"""Serializable TMCL experiment choices for the shared single-YAML entry point."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from math import isfinite

from semantic_consolidation.tmcl_config import TMCLSettings


@dataclass
class TMCLReadoutConfig:
    """Frozen full-vocabulary evaluation for standalone representation experiments.

    Hybrid experiments retain the ordinary classifier/generator reporting path.
    Linear probes use every supplied training label after representation fitting.
    """

    method: str = "linear"
    epochs: int = 100
    batch_size: int = 1024
    last_layers: int = 4
    feature_batch_size: int = 256
    base_learning_rate: float = 0.1
    neighbors: int = 20
    temperature: float = 0.07

    def __post_init__(self) -> None:
        """Reject unknown readouts and ambiguous discrete evaluation budgets."""

        # Each name selects a different implemented downstream estimator.
        if self.method not in ("linear", "knn"):
            raise ValueError("TMCL readout.method must be linear or knn.")
        for name in ("epochs", "batch_size", "last_layers", "feature_batch_size", "neighbors"):
            value = getattr(self, name)
            # Counts and layer selection cannot be silently rounded.
            if type(value) is not int or value < 1:
                raise ValueError(f"TMCL readout.{name} must be a positive integer.")


@dataclass
class TMCLExperimentConfig:
    """Enable either post-task hybrid learning or standalone TMCL.

    ``enabled=False`` retains ordinary training. When enabled, ``hybrid`` is
    the default method: ordinary replay/distillation fitting is followed by a
    current-image TMCL session before evaluation and checkpointing. The
    ``standalone`` method runs only TMCL representation phases and separate
    frozen readouts. This distinction is part of checkpoint identity.

    ``settings`` contains overrides of TMCLSettings. An omitted settings.seed
    inherits the experiment seed. ``labelled_fraction`` is the per-current-class
    acquisition fraction in (0, 1], with at least two distinct rows per class.
    ``dataset_seed`` independently fixes those sampled rows when supplied.
    """

    enabled: bool = False
    method: str = "hybrid"
    settings: dict[str, object] = field(default_factory=dict)
    labelled_fraction: float = 0.01
    dataset_seed: int | None = None
    readout: TMCLReadoutConfig = field(default_factory=TMCLReadoutConfig)

    def __post_init__(self) -> None:
        """Normalize serializable sections without importing TensorFlow."""

        # Strings such as "false" cannot silently enable an experiment method.
        if type(self.enabled) is not bool:
            raise TypeError("semantic_consolidation.enabled must be boolean.")
        # The two modes have intentionally different objectives and evaluation.
        if self.method not in ("hybrid", "standalone"):
            raise ValueError("semantic_consolidation.method must be hybrid or standalone.")
        # Programmatic callers may supply the existing immutable settings object.
        if isinstance(self.settings, TMCLSettings):
            self.settings = asdict(self.settings)
        # Unknown nested settings are rejected by the owning settings constructor.
        if not isinstance(self.settings, Mapping):
            raise TypeError("semantic_consolidation.settings must be a mapping.")
        self.settings = dict(self.settings)
        TMCLSettings(**self.settings)
        # This fraction specifies a distinct labelled subset, not an optimizer scalar.
        if isinstance(self.labelled_fraction, bool) or not isinstance(self.labelled_fraction, (int, float)) \
        or not isfinite(self.labelled_fraction) or not 0 < self.labelled_fraction <= 1:
            raise ValueError("labelled_fraction must define a nonempty distinct subset in (0, 1].")
        # A seed identifies the fixed labelled subset, rather than a scalar tuning range.
        if self.dataset_seed is not None and type(self.dataset_seed) is not int:
            raise TypeError("semantic_consolidation.dataset_seed must be an integer or null.")
        # Typed readout objects and YAML mappings share one validation boundary.
        if not isinstance(self.readout, TMCLReadoutConfig):
            self.readout = TMCLReadoutConfig(**self.readout)

    def resolved_settings(self, seed: int) -> TMCLSettings:
        """Apply the experiment seed only when no phase seed was explicitly supplied."""

        return TMCLSettings(**{"seed": seed, **self.settings})
