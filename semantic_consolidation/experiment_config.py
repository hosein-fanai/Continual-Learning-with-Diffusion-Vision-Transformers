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
    """Choose the continual learning schedule for semantic consolidation.

    ``enabled=False`` retains ordinary training. The default ``hybrid`` method
    follows each ordinary task fit with a TMCL session. In ``hybrid_v2``, task
    one combines the ordinary joint objective and the VI pretraining objective
    across the ordinary fit epochs. Acquisition and consolidation follow on
    task one and are the only training phases on later tasks. The
    ``standalone`` method runs only TMCL representation phases and separate
    frozen readouts. This distinction is part of checkpoint identity.

    ``settings`` contains overrides of TMCLSettings. In ``hybrid_v2``,
    ``settings.pretrain_vi_weight`` overrides the VI coefficient for the first
    joint fit. It defaults to ``settings.vi_weight``. In this method the semantic
    network defaults to the wrapper's evaluation branch. An omitted settings.seed
    inherits the experiment seed. ``labelled_fraction`` is the per-current-class
    acquisition fraction in (0, 1], with at least two distinct rows per class.
    ``dataset_seed`` independently fixes those sampled rows when supplied.
    ``pretrained_generator_config`` names a complete generator YAML required
    for optional standalone generated replay. ``replay_generation_timing``
    selects actual hybrid sampling after joint fitting or after consolidation;
    the latter pool is checkpointed for the following task's consolidation.
    """

    enabled: bool = False
    method: str = "hybrid"
    pretrained_generator_config: str | None = None
    replay_generation_timing: str = "after_joint_training"
    settings: dict[str, object] = field(default_factory=dict)
    labelled_fraction: float = 0.01
    dataset_seed: int | None = None
    readout: TMCLReadoutConfig = field(default_factory=TMCLReadoutConfig)

    def __post_init__(self) -> None:
        """Normalize serializable sections without importing TensorFlow."""

        # Strings such as "false" cannot silently enable an experiment method.
        if type(self.enabled) is not bool:
            raise TypeError("semantic_consolidation.enabled must be boolean.")
        # Each schedule owns its objectives, phase order and checkpoint identity.
        if self.method not in ("hybrid", "hybrid_v2", "standalone"):
            raise ValueError("semantic_consolidation.method must be hybrid, hybrid_v2 or standalone.")
        # Timing names identify real phase boundaries, not alternate model snapshots.
        if self.replay_generation_timing not in ("after_joint_training", "after_consolidation"):
            raise ValueError("replay_generation_timing must be after_joint_training or after_consolidation.")
        # The pretrained artifact reuses the existing Config loader rather than an inline schema.
        if self.pretrained_generator_config is not None and not isinstance(self.pretrained_generator_config, str):
            raise TypeError("pretrained_generator_config must be a Config YAML path or null.")
        # Programmatic callers may supply the existing immutable settings object.
        if isinstance(self.settings, TMCLSettings):
            self.settings = asdict(self.settings)
        # Unknown nested settings are rejected by the owning settings constructor.
        if not isinstance(self.settings, Mapping):
            raise TypeError("semantic_consolidation.settings must be a mapping.")
        self.settings = dict(self.settings)
        self.resolved_settings(seed=TMCLSettings.seed)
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

    @property
    def pretrain_vi_weight(self) -> float:
        """Return the first-task VI coefficient for the combined hybrid_v2 fit."""

        weight = self.settings.get("pretrain_vi_weight")
        # A missing override inherits the VI coefficient used by consolidation.
        if weight is None:
            weight = self.settings.get("vi_weight", TMCLSettings.vi_weight)
        return float(weight)

    def resolved_settings(self, seed: int, test_network_name: str = "ema", use_ema: bool = True) -> TMCLSettings:
        """Resolve the seed, semantic branch and budget for a separate pretraining fit."""

        values = {"seed": seed, **self.settings}
        # VI uses the ordinary joint-fit budget in hybrid_v2.
        if self.method == "hybrid_v2":
            values.setdefault("network_name", test_network_name if use_ema else "raw")
            weight = values.pop("pretrain_vi_weight", None)
            # Only the combined fit consumes this experiment-specific loss coefficient.
            if weight is not None and (isinstance(weight, bool) or not isinstance(weight, (int, float))):
                raise TypeError("pretrain_vi_weight must be numeric or null.")
            values["pretrain_epochs"] = 0
        return TMCLSettings(**values)
