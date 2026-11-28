# Hyperparameter optimization

Search, runners, storage, workers, admission helpers, callbacks and their tests live in this package. The package initializer does not import TensorFlow; the core search API is `common.hpo.hpo`.

Run the dedicated checks from the project root with `python -m unittest discover -s common/hpo/tests -t .`.

## Search API

`run_hpo` supports `generation`, `joint`, `classification`, and `continual`
studies through the task/model pairs listed in `SEARCH_SPACES`:

```python
from common.hpo.hpo import run_hpo


study = run_hpo(
    task="generation", 
    model_name="unet", 
    dataset_name="CIFAR10", 
    n_trials=30, 
    epochs=50, 
    results_path="files/results/hpo"
)
```

Each trial creates a normal `Config` and runs the same `main` pipeline. Study
state is stored in SQLite, trial summaries in CSV, and resolved run artifacts
under the selected results directory. Joint studies default to generation loss
and classification accuracy as separate objectives. `objective_metrics` and
`objective_directions` can instead define any supported scalar objective tuple;
continual objectives are validation-only and default to maximizing
`final_average_accuracy`. Continual TensorBoard output includes per-epoch
generator and classifier/distillation metrics under task/class/phase paths plus
final validation/test continual summaries.

Optimizer search samples per-variable `clipnorm` from `[None, 0.5, 1.0, 5.0]`.
Only trials with `clipnorm=None` also sample `global_clipnorm` from those choices;
the global threshold limits the combined gradient norm for each optimizer
update. Otherwise `global_clipnorm` stays `None`, keeping the two clipping modes
mutually exclusive.

Progressive, ensemble, and teacher-distillation studies use separate resumable
study paths. Pass an existing study directory as `resume_from` to restore the
validated study specification, SQLite/TPE state, and committed task checkpoints
inside interrupted continual trials. For continual diffusion classifiers,
`run_hpo(..., use_distillation=True)` enables the token and loss search without
requiring a live teacher; each trial creates later teachers from its selected
raw/EMA completed-task snapshots.

To optimize several continual metrics from EnsembleAccuracy with a distilled
V2 classifier:

```python
study = run_hpo(
    task="continual", 
    model_name="dit_classifier", 
    dataset_name="MNIST", 
    n_trials=10, 
    epochs=10, 
    class_num=4, 
    task_size=2, 
    use_distillation=True, 
    use_ensemble_accuracy=True, 
    ensemble_accuracy_kwargs={"max_t": 8, "t_chunk_size": 4}, 
    objective_metrics=[
        "final_average_accuracy", 
        "average_incremental_accuracy", 
        "average_forgetting"
    ], 
    search_space_overrides={"wrapper_name": ["diffusion_classifier_v2"]}, 
    results_path="files/results/distilled_v2_hpo"
)
```

Directions are inferred as maximize, maximize, and minimize. Every objective
comes from `validation_ensemble_accuracy_matrix`; test data is excluded from
HPO evaluation. Trial `input_config.yaml` files use the ordinary Config APIs
and can be loaded with `load_config` and executed with `main`. A nonfinite final objective (NaN or either infinity) prunes its Optuna trial,
saves divergence evidence, and allows subsequent trials to continue. This applies
to scalar and multi-objective studies in every task mode.

Checkpoint descriptor schema 6, HPO search version 14 and training-semantics
version 4 distinguish the current recovery, search, and evaluation contracts
from earlier runs. Search version 14 names transformer stochastic depth and
classifier-head dropout separately; version 13 introduced conditional global-gradient
clipping. Training-semantics version 3 added isolated, paired seeded final diffusion
evaluation; version 4 excludes nonfinite final objectives from completed trials
in every study mode. Sampling overrides require `2 <= test_steps <= timesteps`,
matching the diffusion wrapper. Start a new study for older artifacts; their scores must not be mixed
into the current protocol.

`python -m unittest common.hpo.tests.test_distilled_hpo_integration` runs a bounded
regression with synthetic MNIST-shaped pixels, real V2 training, generated
replay, noise and classifier distillation, four ensemble-based objectives,
YAML round trips, CSV reports, and seeded chunked/batched ensemble equivalence.
Run both `python -m unittest discover -s common/tests -t .` and
`python -m unittest discover -s common/hpo/tests -t .` for the general and HPO suites
with TensorFlow 2.20 and Keras 3. For a focused boundary check, run
`python -m unittest common.tests.test_audit_boundaries -v`.

The separately named joint-classifier profile now uses **profile version 14**.
Its recorded search specification and actual Optuna numeric suggestions share
one definition: learning rate `[1e-5, 1e-3]` and AdamW weight decay `[1e-6, 1e-2]`,
both logarithmic. Version 13 sampled these ranges but recorded different bounds.
Create a new profile study; retain existing source/specification records unchanged.
This profile version is independent of generic HPO search version 14.

Epoch controls support mixed-float16 loss-scale wrappers by operating on their
inner optimizer's actual learning rate. V2 early stopping uses independent
generator/classifier monitors even when plateau reduction is disabled. Generator
controls minimize `noise_loss` (or `val_noise_loss`); classifier controls default
to `classifier_accuracy` (or its validation form).

Replay `pixel_diversity` computes Euclidean pair distances from direct coordinate
differences. This preserves small pair differences when feature vectors share a
large common offset; its mean remains a descriptive sample-distance statistic,
not an image-quality or downstream-retention claim.

## HPO GPU routing

`common.hpo.hpo.run_hpo` accepts `worker_gpu_ids` for explicit single-GPU or multi-GPU
trial placement in its supported process-based workflows. `concurrent_trials` is
the total worker count. For example, `worker_gpu_ids=[0, 1]` with
`concurrent_trials=10` assigns five worker slots to each GPU. Each trial sees
exactly one assigned device; completed slots are reused on that device. A single
Optuna coordinator retains the existing persistence and TensorBoard behavior.

Omitting both `worker_gpu_ids` and `pruning` preserves existing execution behavior. An explicit
single device with `concurrent_trials=1` uses one isolated subprocess. Device
selection and concurrency are runtime settings, not scientific study identity.
The existing zero-argument `worker_context` remains supported; GPU-aware admission
uses `gpu_worker_context(gpu_id)` with explicit routing. These factories are
mutually exclusive and their device assignment must match the scheduler.

The DiT notebook uses `GPU_IDS` and delegates placement and admission to these
shared APIs. Its per-device memory and ownership checks are additional to the
core scheduler; direct API callers must provide suitable capacity and admission.

## DiT search pruning

`run_hpo(pruning=...)` enables performance pruning for ordinary single-objective
DiT generation using validation EMA noise MSE. The mapping selects
`type="percentile"`, `monitor="val_noise_loss"`, and Optuna's `percentile`,
`n_startup_trials`, `n_warmup_steps`, `interval_steps`, and `n_min_trials` settings.
The default `None` preserves existing behavior. Passing an empty mapping uses
percentile 75, 40 startup trials, 9 warmup steps, interval 5, and 10 minimum
reference trials. Performance pruning requires validation every epoch and no
`fit_kwargs` override of the callback list. Enabled pruning uses isolated
workers even with one concurrent trial, and is compatible with explicit GPU routing.

Only the coordinator calls `trial.report` and `trial.should_prune`; workers exchange
epoch observations and decisions without accessing study storage. PRUNED outcomes
retain intermediate metrics and evidence rather than a final objective. TensorBoard
epoch logging and numerical-divergence handling remain active. The policy is sealed
in study identity, and unsupported objectives or validation modes are rejected.
The DiT runner removes performance-pruning controls from fresh-seed confirmations.
