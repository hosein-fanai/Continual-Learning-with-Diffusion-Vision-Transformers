"""Explicit paper-derived TMCL budgets for native DiT representations.

Defaults follow Appendix A of https://arxiv.org/html/2505.14125v3. The native
DiT backbone, TensorFlow augmentations and 2048-wide projectors are declared
adaptations. The released launcher instead uses 50 acquisition epochs, a .024
Barlow scale and no projector reset; those are not silently mixed into defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil


@dataclass(frozen=True)
class TMCLSettings:
    """Configure semantic objectives, update budgets and the native DiT parameters they train.

    A semantic epoch uses ceil(current examples / batch size) updates. Images enter the
    representation objective in clean model coordinates. VI learns invariance across
    views, MI learns invariance to class modulation, and SI aligns the current
    representation with a frozen state from the preceding session.

    Args:
        pretrain_epochs (int): First-session VI-only epochs, default 250. Zero skips
            this separate phase. The hybrid_v2 joint fit has its own epoch budget.
        acquisition_epochs (int): Epochs for fitting class modulation vectors on
            the labelled subset, default 100. Zero skips acquisition.
        consolidation_epochs (int): Representation-update epochs per session,
            default 200. Zero skips consolidation.
        batch_size (int): Rows per semantic batch, default 256. At least two are
            needed for correlations, and active acquisition requires at least three.
        learning_rate (float): Peak representation rate at batch size 256, default
            0.001. The scheduled peak scales by batch_size / 256.
        acquisition_learning_rate (float): Corresponding peak for modulation
            updates, default 0.01, with the same batch-size scaling.
        weight_decay (float): AdamW decay for eligible representation parameters,
            default 0.0001. Modulation uses its separate depth-dependent decay.
        gradient_clip_norm (float | None): Global gradient norm limit per update,
            default 3.0. None disables clipping.
        modulation_decay_start (float): Gate decay coefficient at the first
            selected block in a multi-block bank, default 0.4.
        modulation_decay_end (float): Coefficient at the last block of the depth
            cosine, default 0.04. A single selected block uses this value.
        min_learning_rate (float): Representation cosine floor, default 0.000001.
        acquisition_min_learning_rate (float): Acquisition cosine floor,
            default 0.00001.
        warmup_epochs (int): Linear warmup from zero before cosine decay,
            default 10. Zero disables warmup. An active trajectory must be
            longer than its warmup.
        augmentation_views (int): Independently augmented views per example,
            default 4, minimum 2. Ghosh PNR requires exactly four.
        mnist_augmentation (str): "translate" moves digits up to two pixels per
            axis. "translate_rotate" also rotates up to ten degrees. The default
            is "translate". Both preserve 28-by-28 geometry without flipping digits.
        projector_hidden (int): Internal VI and MI projector width, default 2048.
        projector_dim (int): Projected feature width used in correlations, default
            2048. It can exceed the native feature width.
        predictor_hidden (int): Hidden width of the MI and optional SI predictors,
            default 2048. Their output width is projector_dim.
        vi_weight (float): VI coefficient, default 1.0. Zero requires zero
            pretraining epochs and disables VI-based SI.
        mi_weight (float): MI consolidation coefficient, default 1.0. Zero also
            skips acquisition. At least one of VI and MI must be enabled.
        si_weight (float): Prior-session alignment coefficient, default 0.0
            (disabled). Active SI requires VI and consolidation epochs.
        si_method (str): "cassle" aligns with the past representation. "pnr"
            adds crossed-view repulsion. The default is "cassle".
        si_objective (str): SI correlation objective, "barlow" (default) or "ghosh".
        si_redundancy_weight (float): Off-diagonal penalty in the SI correlation
            objective, default 0.0051.
        si_barlow_scale (float): Multiplier for the SI correlation loss, default 0.1.
        si_negative_weight (float): Multiplier on PNR's crossed-view cosine
            penalty, default 1.0.
        barlow_scale (float): Overall scale of the main VI/MI correlation loss,
            default 0.1.
        redundancy_weight (float): Relative weight of its off-diagonal penalty,
            default 0.005.
        modulation_init_std (float): Standard deviation used when initializing
            a class's modulation parameters, default 0.02.
        reset_projectors (bool): Reinitialize projectors and enabled predictors
            after each session when True (default). False carries their weights forward.
        consolidation_use_generated_replay (bool): Include supplied images from
            earlier classes in consolidation, default False. Replay adds no epoch steps.
        consolidation_joint_loss_weight (float): Multiplier on the wrapper's
            native classifier and denoising objectives during consolidation,
            default 0.0. Their relative weights come from the wrapper.
        consolidation_train_denoiser_head (bool): Also update the native noise
            prediction head during joint consolidation, default False. Requires
            all-backbone scope and an active denoising objective.
        backbone_scope (str): "all" (default) uses eligible native representation
            blocks. "classifier" restricts semantic updates to classifier blocks.
        modulation_blocks (dict[str, list[int]] | None): Optional 1-based stage
            IDs by "encoder" or "classifier". Select only sites reaching the clean
            feature output. None (default) uses the scope's modulation sites.
        trainable_blocks (dict[str, list[int]] | None): Independently select
            blocks whose weights receive semantic gradients, using the same keys
            and indexing. Denoising-only blocks can receive a joint gradient.
            None (default) uses the scope's eligible training variables.
        seed (int): Master seed for reproducible initialization and sampling
            streams, default 101 for direct construction.
        network_name (str): Native weight branch receiving semantic gradients,
            "raw" (direct default) or "ema". Selecting EMA requires an EMA network.
        early_stopping_patience (int): Consecutive checks without a significant
            validation accuracy gain before stopping a representation phase.
            Zero (default) disables best-trained-state restoration.
        early_stopping_interval (int): Semantic epochs between checks, default 1.
        early_stopping_min_delta (float): Accuracy gain required to reset
            patience, default 0.001 in fraction units (0.1 percentage points).
            Denoising loss is reported independently of this criterion.

    Raises:
        TypeError: A boolean policy flag or integer seed has the wrong type.
        ValueError: A count, mode, selection, or combination of objectives is
            unsupported. The adapter checks actual block availability at runtime.
    """

    pretrain_epochs: int = 250
    acquisition_epochs: int = 100
    consolidation_epochs: int = 200
    batch_size: int = 256
    learning_rate: float = 0.001
    acquisition_learning_rate: float = 0.01
    weight_decay: float = 0.0001
    gradient_clip_norm: float | None = 3.0
    modulation_decay_start: float = 0.4
    modulation_decay_end: float = 0.04
    min_learning_rate: float = 0.000001
    acquisition_min_learning_rate: float = 0.00001
    warmup_epochs: int = 10
    augmentation_views: int = 4
    mnist_augmentation: str = "translate"
    projector_hidden: int = 2048
    projector_dim: int = 2048
    predictor_hidden: int = 2048
    vi_weight: float = 1.0
    mi_weight: float = 1.0
    si_weight: float = 0.0
    si_method: str = "cassle"
    si_objective: str = "barlow"
    si_redundancy_weight: float = 0.0051
    si_barlow_scale: float = 0.1
    si_negative_weight: float = 1.0
    barlow_scale: float = 0.1
    redundancy_weight: float = 0.005
    modulation_init_std: float = 0.02
    reset_projectors: bool = True
    consolidation_use_generated_replay: bool = False
    consolidation_joint_loss_weight: float = 0.0
    consolidation_train_denoiser_head: bool = False
    backbone_scope: str = "all"
    modulation_blocks: dict[str, list[int]] | None = None
    trainable_blocks: dict[str, list[int]] | None = None
    seed: int = 101
    network_name: str = field(default="raw", kw_only=True)
    early_stopping_patience: int = field(default=0, kw_only=True)
    early_stopping_interval: int = field(default=1, kw_only=True)
    early_stopping_min_delta: float = field(default=.001, kw_only=True)

    def __post_init__(self) -> None:
        """Reject ambiguous counts and unsupported branch combinations.

        Invalid counts, modes, block layouts or incompatible objective combinations raise
        ValueError. Nonboolean policy flags and a noninteger seed raise TypeError.
        """

        # Only native student branches can own semantic gradients.
        if self.network_name not in ("raw", "ema"):
            raise ValueError("TMCL network_name must be raw or ema.")
        for name in ("pretrain_epochs", "acquisition_epochs", "consolidation_epochs", "warmup_epochs", "early_stopping_patience"):
            value = getattr(self, name)
            # Update budgets must count complete epochs exactly.
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        for name in ("batch_size", "augmentation_views", "projector_hidden", "projector_dim", "predictor_hidden", "early_stopping_interval"):
            value = getattr(self, name)
            # Correlation and view pairing need nontrivial batch/view dimensions.
            minimum = 2 if name in ("batch_size", "augmentation_views") else 1
            # Reject dimensions that cannot define the selected objective.
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        # State-invariance choices name distinct, explicitly implemented objectives.
        if self.si_method not in ("cassle", "pnr") or self.si_objective not in ("barlow", "ghosh"):
            raise ValueError("SI requires cassle/pnr and barlow/ghosh objective names.")
        # Digit policies name distinct label-preserving transforms, independently of view count.
        if self.mnist_augmentation not in ("translate", "translate_rotate"):
            raise ValueError("mnist_augmentation must be translate or translate_rotate.")
        # A phase without either representation objective cannot update its encoder.
        if self.vi_weight == 0 and self.mi_weight == 0:
            raise ValueError("At least one of VI and MI must be enabled.")
        # Initial representation pretraining contains VI alone.
        if self.vi_weight == 0 and self.pretrain_epochs != 0:
            raise ValueError("VI-free ablations must explicitly disable VI pretraining.")
        # The sparse OPL update must contain two positive rows and at least one negative.
        if self.mi_weight != 0 and self.acquisition_epochs and self.batch_size < 3:
            raise ValueError("Acquisition requires batch_size >= 3.")
        # SI compares learned VI projections and is defined only during consolidation.
        if self.si_weight != 0 and (self.vi_weight == 0 or self.consolidation_epochs == 0):
            raise ValueError("SI requires active VI and a nonzero consolidation budget.")
        # The released Ghosh PNR cross-pair construction uses exactly four views.
        if (self.si_weight != 0 and self.si_method == "pnr"
                and self.si_objective == "ghosh" and self.augmentation_views != 4):
            raise ValueError("Ghosh PNR requires exactly four augmentation views.")
        # Session reset policy is a scientific choice, never a truthy string.
        if type(self.reset_projectors) is not bool:
            raise TypeError("reset_projectors must be boolean.")
        # Replay changes the consolidation population and must be an explicit boolean.
        if type(self.consolidation_use_generated_replay) is not bool:
            raise TypeError("consolidation_use_generated_replay must be boolean.")
        # Scope names identify exactly which native blocks may change during TMCL.
        if self.backbone_scope not in ("all", "classifier"):
            raise ValueError("backbone_scope must be all or classifier.")
        # Opening the output head is an explicit denoising extension, never classifier-only training.
        if type(self.consolidation_train_denoiser_head) is not bool:
            raise TypeError("consolidation_train_denoiser_head must be boolean.")
        # A trainable denoising head requires an actual joint consolidation update.
        if self.consolidation_train_denoiser_head and (
                self.consolidation_joint_loss_weight == 0 or self.consolidation_epochs == 0
                or self.backbone_scope == "classifier"):
            raise ValueError("consolidation_train_denoiser_head requires joint consolidation and backbone_scope=all.")
        for name in ("modulation_blocks", "trainable_blocks"):
            selection = getattr(self, name)
            # None deliberately inherits the configured backbone scope.
            if selection is None:
                continue
            # Stage IDs identify actual native blocks, rather than arbitrary scalar tuning values.
            if (not isinstance(selection, dict)
                    or any(branch not in ("encoder", "classifier") for branch in selection)
                    or any(not isinstance(stages, list)
                           or any(type(stage) is not int or stage < 1 for stage in stages)
                           for stages in selection.values())):
                raise ValueError(f"{name} must map encoder/classifier to lists of 1-based integer stage IDs.")
            # Enabled objectives cannot silently degenerate into absent modulations or head-only training.
            if not any(selection.values()) and (name == "trainable_blocks" or self.mi_weight != 0):
                raise ValueError(f"{name} must select at least one block for the enabled objectives.")
            object.__setattr__(self, name, {branch: list(stages) for branch, stages in selection.items()})
        # Named reproducible streams require an exact integer master seed.
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer.")

    def steps_per_epoch(self, current_examples: int) -> int:
        """Size virtual epochs by all current images, including unlabelled rows.

        Args:
            current_examples (int): Number of current-cohort rows before adding replay.

        Returns:
            int: The row count divided by batch_size and rounded up.

        Raises:
            ValueError: The supplied count is not a Python integer of at least two.
        """

        # Empty or fractional cohorts cannot define the paper's virtual epoch.
        if type(current_examples) is not int or current_examples < 2:
            raise ValueError("current_examples must be an integer >= 2.")
        return ceil(current_examples / self.batch_size)

    def budgets(self, current_examples: int, first_session: bool) -> dict[str, int]:
        """Return planned pretrain, acquisition and consolidation optimizer updates.

        Each enabled budget multiplies its epoch count by ceil(current_examples
        / batch_size). Only the first session can pretrain. A zero MI weight
        disables acquisition. Early stopping can shorten a representation fit.

        Args:
            current_examples (int): Number of current-cohort rows, including unlabelled rows.
            first_session (bool): True includes the first-session pretraining budget.

        Returns:
            dict[str, int]: Maximum updates under "pretrain", "acquisition" and
            "consolidation". Skipped phases have a count of zero.

        Raises:
            ValueError: The current cohort does not satisfy steps_per_epoch.
        """

        steps = self.steps_per_epoch(current_examples)
        return {
            "pretrain": self.pretrain_epochs * steps if first_session else 0, 
            "acquisition": self.acquisition_epochs * steps if self.mi_weight != 0 else 0, 
            "consolidation": self.consolidation_epochs * steps
        }
