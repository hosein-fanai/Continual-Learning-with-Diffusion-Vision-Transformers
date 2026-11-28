"""Train one saved HPO configuration in a fresh TensorFlow process.

The coordinator owns Optuna. This executable knows only YAML input, a JSON
result, and a parent-liveness pipe; it never reads or writes study storage.
TensorFlow imports occur after memory/thread settings and the liveness watcher.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import sys
import threading
import traceback

from common.hpo.hpo_pruning import TrialPerformancePruned, validate_exchange


def _watch_parent(ready: threading.Event) -> None:
    """Acknowledge startup, then exit when the coordinator's pipe closes.

    Args:
        ready (threading.Event): Set after reading the launcher's one-byte startup
            authorization from stdin; the main thread waits for this signal.

    Returns:
        None: Never returns normally. EOF or a read failure exits the entire worker
        with status 1, preventing orphaned training after coordinator death.

    Raises:
        None.
    """

    try:
        # Only the launcher can authorize TensorFlow startup after Popen returns.
        if os.read(sys.stdin.fileno(), 1) != b"\x01":
            return
        ready.set()
        while os.read(sys.stdin.fileno(), 1):
            pass
    finally:
        os._exit(1)


def _json_value(value: object) -> object:
    """Convert metric trees to JSON without transporting runtime/model objects.

    Python JSON preserves nonfinite float values so the coordinator's existing
    final-objective guard can recognize and prune them. NumPy/TensorFlow values
    are reduced through their public conversion methods, without importing
    either package merely to serialize ordinary Python metrics.

    Args:
        value (object): Primitive, Path, mapping, sequence, or eager NumPy/TensorFlow
            value. Mapping keys become strings and nested containers are copied.

    Returns:
        object: JSON-encodable metric tree. NaN/Inf remain floats so the coordinator
        can reject nonfinite final objectives; live models are not transported.

    Raises:
        TypeError: The value exposes no supported scalar/container conversion.
    """

    # Ordinary scalar results need no conversion.
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    # Artifact paths cross the process boundary as plain strings.
    if isinstance(value, Path):
        return str(value)
    # Recursive metric dictionaries may contain NumPy or TensorFlow leaves.
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    # Histories and vector evaluations retain their original ordering.
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    # Eager TensorFlow tensors expose NumPy conversion without serialization.
    if callable(getattr(value, "numpy", None)):
        return _json_value(value.numpy())
    # NumPy arrays and scalars expose JSON-compatible Python containers.
    if callable(getattr(value, "tolist", None)):
        return _json_value(value.tolist())
    raise TypeError(f"Unsupported worker metric type: {type(value).__name__}")


def _write_result(output_path: Path, payload: dict[str, object]) -> None:
    """Atomically publish one complete JSON envelope beside its temporary file.

    Args:
        output_path (Path): Final result file; parents are created and an adjacent
            .tmp file is replaced into this path after complete serialization.
        payload (dict[str, object]): Worker status, paths, histories and evaluations.

    Returns:
        None: Writes a UTF-8 JSON envelope atomically at the final path.

    Raises:
        TypeError: A metric tree contains an unsupported object.
        OSError: Output creation, writing, or replacement fails.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(_json_value(payload), indent=2), encoding="utf-8")
    temporary.replace(output_path)


def run_worker(
    config_path: Path, 
    output_path: Path, 
    gpu_memory_limit_mb: float | None = None, 
    threads: int = 1
) -> int:
    """Load, train, and publish one trial; return zero only for a completed run.

    All GPU configuration happens before importing the training pipeline or
    creating any TensorFlow tensors. TrainingDiverged and an authenticated
    TrialPerformancePruned decision become distinct ``pruned`` outcomes;
    ResourceExhaustedError and Python MemoryError become ``oom``; other
    exceptions become ``error``.
    Tracebacks remain in stdout/stderr, captured in the trial's worker log.

    Args:
        config_path (Path): Trial YAML loaded after thread/device configuration.
        output_path (Path): JSON status destination, written even for training failure.
        gpu_memory_limit_mb (float | None): Positive per-device logical GPU cap;
            None enables memory growth. Use a fresh process before TF initialization.
            Defaults to ``None``.
        threads (int): Positive CPU intra/inter-op and OpenMP thread count.
            Defaults to ``1``.

    Returns:
        int: Zero after complete training/reporting and saved resolved configuration;
        one for pruned, out-of-memory, or other failed training. The output envelope
        distinguishes those cases and retains divergence evidence when available.

    Raises:
        OSError: Final result publication itself fails outside the training guard.
    """

    config_path = Path(config_path).resolve()
    output_path = Path(output_path).resolve()
    payload: dict[str, object] = {
        "status": "error", 
        "config_path": str(config_path), 
        "results_path": None, 
        "history": {}, 
        "evaluations": {}, 
        "error": None, 
        "divergence": None, 
        "divergence_path": None, 
        "pruning": None, 
        "pruning_path": None
    }
    tensorflow = None
    training_diverged = None
    config = None
    pruning_exchange = None
    try:
        exchange_text = os.environ.get("HPO_PRUNING_EXCHANGE")
        # The exchange is authenticated before any framework import or training.
        if exchange_text is not None:
            pruning_exchange = validate_exchange(json.loads(exchange_text))
        # Direct callers receive the same argument validation as the launcher.
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer.")
        # Invalid memory caps must fail before TensorFlow initializes a device.
        if gpu_memory_limit_mb is not None and (
            isinstance(gpu_memory_limit_mb, bool)
            or not isinstance(gpu_memory_limit_mb, (int, float))
            or not math.isfinite(gpu_memory_limit_mb)
            or gpu_memory_limit_mb <= 0
        ):
            raise ValueError("gpu_memory_limit_mb must be a positive finite number or None.")
        os.environ.update({
            "TF_NUM_INTRAOP_THREADS": str(threads), 
            "TF_NUM_INTEROP_THREADS": str(threads), 
            "OMP_NUM_THREADS": str(threads), 
            "MPLBACKEND": "Agg", 
            "TF_FORCE_GPU_ALLOW_GROWTH": "true" if gpu_memory_limit_mb is None else "false"
        })
        admitted = "DIT_HPO_PARALLEL_IDENTITY" in os.environ
        selected_gpu = os.environ.get("HPO_WORKER_GPU_ID")
        # Admitted notebook workers authenticate their lease before importing TensorFlow.
        if admitted:
            from common.hpo.dit_hpo_remote import prepare_hpo_worker


            prepare_hpo_worker(gpu_memory_limit_mb)
        # Explicit routing cannot be changed by admission or inherited environment.
        if selected_gpu is not None and os.environ.get("CUDA_VISIBLE_DEVICES") != selected_gpu:
            raise RuntimeError("The HPO worker GPU visibility differs from its selected device.")
        import tensorflow as tensorflow


        # Admitted remote trials must use the same framework validated at admission.
        if admitted and tensorflow.__version__ != "2.20.0":
            raise RuntimeError("The imported TensorFlow runtime differs from the admitted version.")
        tensorflow.config.threading.set_intra_op_parallelism_threads(threads)
        tensorflow.config.threading.set_inter_op_parallelism_threads(threads)
        physical_devices = tensorflow.config.list_physical_devices("GPU")
        # A reserved GPU trial must never fall back to CPU or expose multiple GPUs.
        if (admitted or selected_gpu is not None) and len(physical_devices) != 1:
            raise RuntimeError("The selected HPO worker must expose exactly one physical GPU.")
        for device in physical_devices:
            # Growth keeps each worker from reserving all free device memory.
            if gpu_memory_limit_mb is None:
                tensorflow.config.experimental.set_memory_growth(device, True)
            # Logical-device caps give each worker an explicit upper bound.
            else:
                tensorflow.config.set_logical_device_configuration(
                    device, 
                    [tensorflow.config.LogicalDeviceConfiguration(memory_limit=gpu_memory_limit_mb)]
                )
        # Check initialization only after the worker installs its logical memory cap.
        if (admitted or selected_gpu is not None) and len(tensorflow.config.list_logical_devices("GPU")) != 1:
            raise RuntimeError("The selected HPO GPU did not initialize successfully.")
        from common.hpo.callbacks.hpo_guard import TrainingDiverged
        from common.config import load_config, save_config
        from common.train import main as train


        training_diverged = TrainingDiverged
        config = load_config(config_path)
        # Runtime IPC is never loaded from persisted YAML or replayed on resume.
        if isinstance(getattr(config, "hpo", None), dict):
            config.hpo.pop("pruning_exchange", None)
        # Only this launch's private exchange enables intermediate reporting.
        if pruning_exchange is not None:
            # A worker report belongs to the same trial stored in its configuration.
            if not isinstance(getattr(config, "hpo", None), dict) \
                    or config.hpo.get("trial_number") != pruning_exchange["trial_number"]:
                raise ValueError("The HPO pruning exchange does not match the saved trial number.")
            config.hpo["pruning_exchange"] = pruning_exchange
        # Semantic metadata must activate the actual adapter, not ordinary continual training.
        if config.hpo.get("search_profile") == "semantic_consolidation_runner":
            from common.hpo.semantic_hpo import run_semantic_trial


            result = run_semantic_trial(config)
        # All pre-existing worker profiles retain their normal entry point.
        else:
            result = train(config)
        # Temporary exchange paths and tokens never enter the resolved recipe.
        if pruning_exchange is not None:
            config.hpo.pop("pruning_exchange", None)
        results_path = Path(result["results_path"]).resolve()
        resolved_config_path = results_path / "config.yaml"
        save_config(config, resolved_config_path)
        payload.update({
            "status": "complete", 
            "config_path": str(resolved_config_path), 
            "results_path": str(results_path), 
            "history": result["history"], 
            "evaluations": result["evaluations"]
        })
        # Force conversion inside the guarded block so unsupported data is an error.
        payload = _json_value(payload)
    except Exception as error:
        traceback.print_exc()
        payload.update({
            "status": "error", "error": f"{type(error).__name__}: {error}", 
            "history": {}, "evaluations": {}
        })
        # The pipeline may have created an artifact directory before failing.
        if config is not None:
            payload["results_path"] = str(config.training.results_path)
        # Numeric divergence is a scientific pruning decision, not a crash.
        if training_diverged is not None and isinstance(error, training_diverged):
            payload.update({
                "status": "pruned", 
                "divergence": error.evidence, 
                "divergence_path": str(error.evidence_path) if error.evidence_path is not None else None
            })
        # Finite, poorly performing epochs carry the exact coordinator decision.
        elif isinstance(error, TrialPerformancePruned):
            payload.update({
                "status": "pruned", 
                "pruning": error.evidence, 
                "pruning_path": str(error.evidence_path) if error.evidence_path is not None else None, 
                "history": error.evidence.get("partial_history", [])
            })
        # Python allocation failures can occur before TensorFlow is imported.
        elif isinstance(error, MemoryError) or (
            tensorflow is not None and isinstance(error, tensorflow.errors.ResourceExhaustedError)
        ):
            payload["status"] = "oom"
    # Remove the transient channel from failed training configurations as well.
    if config is not None and pruning_exchange is not None and isinstance(getattr(config, "hpo", None), dict):
        config.hpo.pop("pruning_exchange", None)
    _write_result(output_path, payload)
    return 0 if payload["status"] == "complete" else 1


def main() -> int:
    """Parse a single-worker command line and run its configured trial.

    Reads sys.argv for required --config and --output paths, optional
    --gpu-memory-limit-mb (default None), --threads (default 1), and
    --watch-parent (default false). Parent watching starts a daemon thread and
    waits up to ten seconds for pipe authorization before any training starts.
    The worker routine owns runtime setup, training, and result-file writes.

    Returns:
        int: Worker exit status from run_worker, or 1 if parent authorization
        times out. The caller normally supplies this integer to SystemExit.

    Raises:
        SystemExit: argparse exits with 0 for help or 2 for invalid/missing CLI
            arguments. The parent watcher can terminate the process directly
            with os._exit(1), which is not a Python exception.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-memory-limit-mb", type=float, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--watch-parent", action="store_true")
    arguments = parser.parse_args()
    # Only launcher-managed workers treat stdin EOF as coordinator death.
    if arguments.watch_parent:
        ready = threading.Event()
        threading.Thread(target=_watch_parent, args=tuple([ready]), daemon=True, name="hpo-parent-watch").start()
        # An interrupted Popen constructor may retain an otherwise orphaned pipe.
        if not ready.wait(timeout=10.0):
            print("HPO coordinator did not acknowledge worker startup.", file=sys.stderr)
            return 1
    return run_worker(
        arguments.config, 
        arguments.output, 
        gpu_memory_limit_mb=arguments.gpu_memory_limit_mb, 
        threads=arguments.threads
    )


# Importing the transport module must never start training or a watcher thread.
if __name__ == "__main__":
    raise SystemExit(main())
