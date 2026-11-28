"""Validate the prepared TMCL notebook and every anchor on a remote container.

This checks syntax and real configuration contracts without training a model.
It does not establish native model execution, training throughput, or GPU worker
capacity. Those require separate checks on the selected remote runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = Path(__file__).with_name("Semantic_Consolidation_HPO_Runner.ipynb")


def validate() -> dict:
    """Check notebook configuration, isolated planning, and every TMCL anchor."""

    # Preparation computation belongs on an authorized online Linux container.
    if platform.system() != "Linux" or not (
        Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()
    ):
        raise RuntimeError("Run preparation validation only in the supplied online container.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import optuna

    from common.hpo.semantic_hpo import PHASE_BUDGET_FIELDS, build_semantic_config, validate_semantic_search
    from common.hpo.semantic_hpo_candidates import semantic_initial_trials
    from common.hpo.semantic_hpo_runner import CONTROL_CONDITIONS, budget_summary, make_plan


    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    identifiers = [cell["id"] for cell in notebook["cells"]]
    # Stable cell names must identify exactly one configuration source.
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate notebook cell IDs.")
    compiled = {}
    for cell in notebook["cells"]:
        # Only code cells have executable syntax or execution artifacts.
        if cell["cell_type"] == "code":
            compiled[cell["id"]] = compile("".join(cell["source"]), f"{NOTEBOOK.name}:{cell['id']}", "exec")
            # The delivered notebook must not contain stale experimental claims.
            if cell["execution_count"] is not None or cell["outputs"]:
                raise ValueError("Prepared notebook contains execution artifacts.")
    options = {"CONTROL_CONDITIONS": CONTROL_CONDITIONS, "display": lambda value: None}
    exec(compiled["settings"], options)
    exec(compiled["model-inputs"], options)
    profile = options["SEMANTIC_PROFILE"]
    overrides = options["SEARCH_SPACE_OVERRIDES"]
    validate_semantic_search(profile, overrides)
    notebook_digest = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    identity = {
        "source_sha256": {NOTEBOOK.relative_to(ROOT).as_posix(): notebook_digest}, 
        "versions": {key: importlib.metadata.version(key) for key in ("tensorflow", "keras", "optuna")}, 
        "python": platform.python_version(), 
        "gpus": [{"gpu_id": index, "gpu_uuid": f"GPU-preparation-{index}"} for index in options["GPU_IDS"]], 
        "worker_policy": {"tf_memory_mib": options["WORKER_GPU_MEMORY_LIMIT_MB"]}
    }
    options.update({"CHECKOUT_ROOT": ROOT, "make_plan": make_plan, "budget_summary": budget_summary})
    with TemporaryDirectory(prefix="tmcl-notebook-plan-") as temporary:
        options["RESULTS_PATH"] = str(Path(temporary) / "results")
        with patch("common.hpo.dit_hpo_remote.inspect_remote", return_value=identity) as inspection, \
                patch("common.hpo.semantic_hpo_storage.prepare_storage", return_value={"mocked": True}) as storage:
            exec(compiled["plan"], options)
            plan = options["plan"]
            inspection.assert_called_once_with(
                ROOT, concurrent_trials=options["CONCURRENT_TRIALS"], gpu_ids=options["GPU_IDS"], 
                worker_gpu_memory_limit_mb=options["WORKER_GPU_MEMORY_LIMIT_MB"]
            )
            storage.assert_called_once_with(plan)
            clock = budget_summary(plan)
            # Untimed notebook defaults must remain untimed through the public planner.
            if options["EXPERIMENT_HOURS"] is None and (clock["configured"] or "time_budget" in plan):
                raise ValueError("The notebook's untimed plan unexpectedly configured a deadline.")
            plan_report = {
                "protocol": plan["hpo"]["semantic_profile"]["protocol"], 
                "objective_metrics": plan["hpo"]["objective_metrics"], 
                "queued_anchors": len(plan["hpo"]["initial_trials"]), 
                "time_budget": plan.get("time_budget"), "clock_started": clock["started"], 
                "remote_inspection": "mocked", "storage_preparation": "mocked", 
                "result_paths": "temporary"
            }
    anchors = semantic_initial_trials(profile)
    pairs = []
    for number, params in enumerate(anchors):
        trial = optuna.trial.FixedTrial(params, number=number)
        config = build_semantic_config(
            trial, "cifar10", options["CONSOLIDATION_EPOCHS"], "/tmp/semantic-preparation-unused", profile, 
            search_space_overrides=overrides, 
            objective_metrics=[profile["selection_metric"]], objective_directions=["maximize"], 
            seed=options["SEARCH_SEED"]
        )
        pairs.append({
            "recipe": params["base_recipe"], "budget": params["semantic_budget"], 
            "phase_settings": {key: config.hpo["tmcl_settings"][key] for key in PHASE_BUDGET_FIELDS}, 
            "semantic_trial_sha256": config.hpo["semantic_trial_sha256"]
        })
    return {
        "status": "passed", "scope": "syntax, real profile/planner/anchors; mocked admission/storage; no model execution", 
        "notebook_sha256": notebook_digest, "plan": plan_report, 
        "compiled_code_cells": len(compiled), "validated_anchors": pairs, 
        "fixed_recipe_sha256": profile["fixed_recipe_sha256"], 
        "protocol": profile["protocol"], "profile_version": profile["profile_version"], 
        "readout": profile["readout"], "labelled_fraction": profile["labelled_fraction"], 
        "validation_source": profile["student_config"]["dataset"]["validation_source"], 
        "selection_metric": profile["selection_metric"], 
        "confirmation_runs": options["CONFIRMATION_RUNS"], "control_runs": options["CONTROL_RUNS"], 
        "control_conditions": list(CONTROL_CONDITIONS)
    }


def main() -> None:
    """Write a receipt only after all preparation checks succeed remotely."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/semantic-preparation-validation.json"))
    options = parser.parse_args()
    report = validate()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


# This entry point checks preparation and cannot start a campaign.
if __name__ == "__main__":
    main()
