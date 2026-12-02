"""Exceptions carrying partial evidence when a model fit is stopped."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path


class TrainingDiverged(FloatingPointError):
    """A non-finite logged loss, with JSON-safe partial training evidence.

    ``evidence`` contains zero-based epoch/batch indices where available. The
    offending value is a string so JSON never contains NaN or Infinity numbers.
    ``evidence_path`` is None when no file was requested or writing failed;
    evidence remains available to the caller even after a file-system error.
    """

    def __init__(self, evidence: Mapping[str, object], evidence_path: Path | None = None) -> None:
        """Copy a divergence record and expose its fit location to callers.

        Args:
            evidence (Mapping[str, object]): JSON-safe record containing phase,
                epoch, batch, metric, value, and hook. Nonfinite values are strings.
            evidence_path (Path | None): Successfully written evidence file, or
                None when persistence was disabled or failed.
                Defaults to ``None``.

        Returns:
            None: Retains a deep copy and initializes the FloatingPointError text.

        Raises:
            KeyError: If evidence omits phase, epoch, batch, metric, value, or hook.
        """

        self.evidence = deepcopy(dict(evidence))
        self.evidence_path = evidence_path
        self.phase = self.evidence["phase"]
        self.epoch = self.evidence["epoch"]
        self.batch = self.evidence["batch"]
        self.metric = self.evidence["metric"]
        super().__init__(
            f"Non-finite {self.metric}={self.evidence['value']} during "
            f"{self.phase} ({self.evidence['hook']}, "
            f"epoch={self.epoch}, batch={self.batch}; indices are zero-based)."
        )


class TrialPerformancePruned(RuntimeError):
    """A coordinator decision to stop a finite, poorly performing trial."""

    def __init__(self, evidence: Mapping[str, object], evidence_path: Path | None = None) -> None:
        """Retain an independent copy of the pruning decision.

        Args:
            evidence (Mapping[str, object]): Decision record containing
                ``epoch``, ``metric`` and ``value`` for the exception message.
            evidence_path (Path | None): Location of an existing record, if supplied.

        Raises:
            KeyError: One of the three message fields is missing.
        """

        self.evidence = deepcopy(dict(evidence))
        self.evidence_path = evidence_path
        super().__init__(
            f"Performance pruning at epoch {self.evidence['epoch']}: "
            f"{self.evidence['metric']}={self.evidence['value']}"
        )
