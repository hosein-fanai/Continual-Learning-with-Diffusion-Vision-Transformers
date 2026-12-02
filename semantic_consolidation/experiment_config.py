"""Serializable TMCL experiment choices for the shared single-YAML entry point."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from math import isfinite

from semantic_consolidation.tmcl_config import TMCLSettings


@dataclass
class TMCLReadoutConfig:
    """Frozen full-vocabulary evaluation for standalone representation experiments.

    Both readouts use all supplied training labels after representation fitting,
    including labels for classes scheduled later. Hybrid runs use the native
    classifier instead.

    Args:
        method (str): "linear" (default) fits a probe. "knn" uses cosine-weighted
            nearest-neighbor voting on the last eligible feature layer.
        epochs (int): Linear probe training epochs, default 100. Unused by kNN.
        batch_size (int): Linear probe training batch size, default 1024.
            Incomplete batches are dropped, so at least one full batch is required.
        last_layers (int): Number of final eligible blocks contributing features
            to the linear probe, default 4. kNN always uses one.
        feature_batch_size (int): Batch size for extracting frozen features
            and for kNN queries, default 256.
        base_learning_rate (float): Linear probe's peak rate at batch size
            256, default 0.1. Its actual peak scales by batch_size / 256.
        neighbors (int): kNN neighbor count, default 20. Must fit in the
            feature bank when kNN runs.
        temperature (float): Positive kNN vote temperature, default 0.07.
            Smaller values concentrate weight on the closest neighbors.

    Raises:
        ValueError: The method is unsupported or an integer count is not positive.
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
        """Reject unknown readouts and ambiguous discrete evaluation budgets.

        ValueError identifies an unsupported method or a count that cannot define the
        requested readout.
        """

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

    Args:
        enabled (bool): Enable semantic stages in configured continual training,
            default False.
        method (str): "hybrid" (default), "hybrid_v2" or "standalone", with
            the phase order described above.
        pretrained_generator_config (str | None): Path to the saved generator's
            complete YAML for standalone generated replay. Defaults to None.
        replay_generation_timing (str): "after_joint_training" (default)
            samples old classes immediately before the current hybrid semantic
            session. "after_consolidation" prepares the next consolidation pool
            after the current session. Ordinary joint-fit replay has its own schedule.
        settings (dict | TMCLSettings): Per-phase overrides, empty by default.
            An omitted seed inherits the experiment seed. In hybrid_v2 the
            optional pretrain_vi_weight overrides vi_weight for the first joint
            fit, and the semantic weight branch defaults to the evaluation branch.
        labelled_fraction (float): Fraction in (0, 1] used to select distinct
            acquisition examples from each current class, default 0.01.
            Acquisition needs at least two distinct examples per class.
        dataset_seed (int | None): Optional independent seed for the labelled
            subset. None (default) inherits the surrounding dataset/run seed.
        readout (TMCLReadoutConfig | dict): Standalone frozen-readout options.
            Defaults to a fresh linear-probe configuration.

    Raises:
        TypeError: A field has the wrong type or a nested settings key is unknown.
        ValueError: A labelled fraction, method, replay timing or nested setting
            is unsupported.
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
        """Normalize serializable sections without importing TensorFlow.

        TypeError identifies incorrect field types or unknown nested setting names.
        ValueError identifies an unsupported method or timing, invalid labelled fraction
        or incompatible nested configuration.
        """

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
        """Return the first-task VI coefficient for the combined hybrid_v2 fit.

        A missing or null override inherits settings.vi_weight, which defaults
        to 1.0. An explicit zero removes the VI contribution from the joint loss.
        """

        weight = self.settings.get("pretrain_vi_weight")
        # A missing override inherits the VI coefficient used by consolidation.
        if weight is None:
            weight = self.settings.get("vi_weight", TMCLSettings.vi_weight)
        return float(weight)

    def resolved_settings(self, seed: int, test_network_name: str = "ema", use_ema: bool = True) -> TMCLSettings:
        """Build immutable trainer settings from this experiment's overrides.

        An explicit settings seed wins over the experiment seed. Hybrid v2
        folds pretraining into the first ordinary fit, sets the separate
        pretraining budget to zero, and defaults to the evaluation branch
        when EMA is available. The other methods inherit the raw branch.

        Args:
            seed (int): Experiment seed inherited when settings omits its own seed.
            test_network_name (str): Wrapper evaluation branch, "raw" or "ema",
                default "ema". Used as the implicit semantic branch in hybrid_v2.
            use_ema (bool): Whether the wrapper has EMA enabled, default True.
                False makes "raw" the implicit hybrid_v2 branch.

        Returns:
            TMCLSettings: Fresh immutable settings. An explicit network_name
            takes precedence over the inherited branch.

        Raises:
            TypeError: A nested key is unknown or pretrain_vi_weight is nonnumeric.
            ValueError: Options fail the TMCLSettings count, mode, or objective checks.
        """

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
