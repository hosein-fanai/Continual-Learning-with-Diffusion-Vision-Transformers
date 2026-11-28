"""Logging and paths for legacy hyperparameter-search notebooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os

from common.utils import models_path


hyperas_path = os.path.join(models_path, "hyperas")
best_score = -float("inf")
i = 1


def save_logs(
    model_name: str, 
    i: int, 
    search_space: Sequence[object] | None = None, 
    names: Sequence[str] | None = None, 
    metrics: Mapping[str, object] | None = None, 
    where_to: str = "file"
) -> None:
    """Format one hyperparameter-search record and write and/or print it.

    Args:
        model_name (str): Filename stem under ``./files/models/hyperas/logs``.
        i (int): Optimization iteration number included when both search-space
            values and names are nonempty.
        search_space (Sequence[object] | None): Selected hyperparameter values.
            Defaults to ``None``, treated as an empty sequence and omitting
            the parameter/iteration block.
        names (Sequence[str] | None): Corresponding names. ``zip`` silently
            truncates to the shorter sequence. Defaults to ``None``, treated
            as an empty sequence and omitting the parameter/iteration block.
        metrics (Mapping[str, object] | None): Metric names and printable values.
            Defaults to ``None``, treated as an empty mapping; ``None`` or an
            empty mapping omits the metric line.
        where_to (str): ``"file"`` appends to disk, ``"print"`` writes to
            stdout, and ``"both"`` does both.  Other values perform neither.
            Defaults to ``'file'``.

    Returns:
        None.

    Raises:
        OSError: If file output is selected and the fixed log directory does
            not exist or is not writable.
    """

    # Normalize an omitted search space to an empty sequence.
    search_space = () if search_space is None else search_space
    # Normalize omitted parameter names to an empty sequence.
    names = () if names is None else names
    # Normalize omitted metrics to an empty mapping.
    metrics = {} if metrics is None else metrics
    txt = ""

    # Format named search-space values for the log message.
    if search_space and names:
        txt += f"----Optimization Iteration {i}:\n"
        for ss, name in zip(search_space, names):
            txt += f"{name}: {ss}\n"

    # Append reported metrics when present.
    if metrics:
        txt += "----("
        for metric_name, metric_value in metrics.items():
            txt += f"{metric_name}={metric_value}, "

        txt = txt[:-2] + ")\n\n"

    # Append the message to the configured log file when requested.
    if where_to == "file" or where_to == "both":
        with open(f"./files/models/hyperas/logs/{model_name}.txt", "at") as f:
            f.write(txt)

    # Print the message to standard output when requested.
    if where_to == "print" or where_to == "both":
        print(txt)
