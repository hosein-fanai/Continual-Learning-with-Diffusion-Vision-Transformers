# Task-modulated contrastive learning with DiT

`TMCLTrainer` adapts task-modulated contrastive learning (TMCL) to the project's native DiT classifier in TensorFlow. The first session can pretrain the backbone for view invariance (VI). Each session acquires class-specific modulations and consolidates them into the backbone through view and modulation invariance (MI). Optional state invariance (SI) uses a frozen copy of the preceding session. The standalone linear and kNN readouts evaluate the resulting representations.

The paper uses ConViT and a different continual-learning benchmark. The CIFAR-10 and MNIST examples here use native DiT feature endpoints. Generated replay and joint classifier/denoiser supervision are optional extensions to the representation-learning protocol. [TMCL manuscript](https://arxiv.org/html/2505.14125v3) · [Authors' implementation](https://github.com/Dendritic-Learning-Group/tmcl/tree/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b)

- [Quick start](#quick-start) and [continual DiT CLF schedules](#continual-dit-clf-schedules)
- [Model construction and input arrays](#entry-point-and-inputs)
- [Phases and trainable state](#phases-and-trainable-state), [objectives](#objective-definitions-and-provenance), and [paper/code choices](#papercode-choices-in-the-native-implementation)
- [Semantic validation and early stopping](#semantic-validation-and-early-stopping)
- [Readout and checkpoint recovery](#readout-recovery-and-supported-scope)
- [Replay, block selection, and joint-loss settings](#optional-consolidation-and-joint-training-extensions)
- [Verification](#verification)

## Quick start

With a built float32 DiT classifier wrapper, classifier-free guidance (CFG) enabled, and a declared class schedule, run one session as follows. Supply current images in the wrapper's model coordinates and a labelled subset for acquisition.

```python
from semantic_consolidation import TMCLSettings, TMCLTrainer


verbose = True
trainer = TMCLTrainer(wrapper, task_classes, TMCLSettings(seed=101), tensorboard_path="logs/tmcl")
record = trainer.run_session(current_images, labelled_images, labelled_labels, verbose=verbose)
checkpoint = trainer.save(checkpoint_directory, verbose=verbose)
```

For YAML experiments, `training.verbose: true` shows Keras training progress
under a heading for each active phase (Pre-training, Modulation acquisition or
Consolidation), with its task and planned epoch and update counts. Generated replay
reports its batches and reverse-diffusion steps. Standalone runs also report
frozen readout progress. Use `false` for quiet execution.
Each semantic epoch shows its own Keras progress and mean losses over
`ceil(current_examples / batch_size)` updates. On epochs checked by semantic
early stopping, the summary also shows validation accuracy and the available
validation noise loss. Enable `training.tensorboard` to record these metrics
independently of console output. Use `help(TMCLSettings)` for the default and effect of
each constructor argument, including loss weights, learning-rate floors,
block selections, and early stopping.

## Continual DiT CLF schedules

Use `standalone` for representation training and frozen readouts. For continual DiT CLF training, the default `hybrid` method runs ordinary joint training on each task before
its semantic phases. Choose `hybrid_v2` to combine joint training and TMCL
view invariance on task one and start each later task with acquisition.

| Method | First task | Later tasks | Evaluation |
| --- | --- | --- | --- |
| `standalone` | VI pretraining, acquisition, consolidation | Acquisition, consolidation | Separate frozen linear or kNN readout at each completed boundary |
| `hybrid` (default when enabled) | Ordinary joint fit, VI pretraining, acquisition, consolidation | Ordinary joint fit, acquisition, consolidation | Native classifier |
| `hybrid_v2` | Ordinary joint fit with weighted VI, acquisition, consolidation | Acquisition, consolidation | Native classifier |

Semantic consolidation is disabled until `semantic_consolidation.enabled: true`.
A zero epoch budget skips its separate phase. Setting `mi_weight: 0` also
skips acquisition. With growing heads, a later `hybrid_v2` task adds class
columns before acquisition. Only consolidation can supply its native supervised
classifier loss, through `consolidation_joint_loss_weight`.

Set the following section in a continual DiT CLF configuration.

```yaml
semantic_consolidation:
  enabled: true
  method: hybrid_v2
  settings:
    pretrain_vi_weight: 0.25
    vi_weight: 1.0
    consolidation_joint_loss_weight: 0.1
```

Run the YAML through the public continual-learning entry point.

```python
from common.config import load_config
from common.learner import continually_learn


result = continually_learn(load_config("config.yaml"))
```

The first fit adds `pretrain_vi_weight × TMCL view-invariance loss` to the ordinary
objective. The wrapper supplies its initialized classifier and denoiser loss
coefficients from the first update, so this method skips the denoiser-only
warmup. The ordinary fit controls the epoch budget. The method ignores
`pretrain_epochs` because the VI term runs inside that fit. An omitted
`pretrain_vi_weight` inherits `vi_weight`. In the example the first-task VI
coefficient is 0.25 and the consolidation VI coefficient is 1.0. Consolidation
also adds 0.1 times the configured primary joint loss on each task. Set
`consolidation_joint_loss_weight: 0.0` for semantic-only consolidation.

On the combined update, the wrapper's optimizer trains its native parameters.
The VI gradient reaches the feature blocks selected by the semantic settings,
and the semantic optimizer trains the VI projector. The training history logs
the unweighted projected loss as `tmcl_pretrain_loss` when its coefficient is
nonzero.

The wrapper's optional `barlow_loss_coef` still weights its own feature loss.
Enabling it alongside `pretrain_vi_weight` applies both terms on task one.
During consolidation the existing primary joint objective includes denoising,
classification and that optional feature loss. It does not run the ordinary
teacher-distillation schedule.

The combined fit updates the raw student and uses its ordinary EMA policy.
For acquisition and consolidation, an omitted `settings.network_name`
selects the wrapper's `test_network_name`, resolving to `raw` when EMA is
disabled. This lets ordinary task-end evaluation and generated replay see
the semantic updates on later tasks. You can explicitly set `network_name`
to train a different branch. When using ensemble evaluation, align its own
`network_name` with the branch you want to measure.

With a growing native head, later tasks introduce new classifier columns.
Acquisition trains class modulations and leaves those columns untouched.
The consolidation classifier loss can train the upstream representation
through the fixed output layer. With zero joint weight, later tasks have no
supervised native classification loss. Track new-class and old-class accuracy
separately when comparing the two schedules.

To measure retention during acquisition on a later `hybrid_v2` task,
restrict both validation images and competing classifier columns to the
previously learned classes. After consolidation, evaluate all classes seen
through the current task.

If generated semantic replay is enabled, `after_joint_training` generates
old-class images from the incoming model before a later task's semantic
session. `after_consolidation` generates them at the preceding task boundary
for use on the next task.

## Entry point and inputs

Use `TMCLTrainer(wrapper, task_classes, settings)` from
[`tmcl.py`](tmcl.py), with [`TMCLSettings`](tmcl_config.py). The wrapper must
already contain a built, float32 native `DiTClassifier` with CFG enabled.
The adapter uses clean inputs, timestep zero and the CFG null condition.
Class IDs select modulations; they are not supplied as class-conditioning
inputs to the native feature network.

Native MNIST uses 28-by-28 grayscale images. The experiment entry points add the
singleton channel to loader-native `[N,28,28]` arrays; direct trainer inputs use
`[N,28,28,1]` in wrapper coordinates. `mnist_augmentation="translate"` applies
stateless integer translations of up to two pixels per axis with black padding.
`"translate_rotate"` additionally applies rotations of up to ten degrees with
bilinear interpolation. MNIST uses no flips, color jitter or aggressive crops;
its standalone linear probe also disables horizontal flipping. Existing CIFAR
augmentation behavior is unchanged. The standalone **pretrained-generator**
helper still requires RGB; native hybrid MNIST replay is supported.

Set `continually_learn.reinstantiate_optimizer` to reset the ordinary optimizer
at each task. TMCL manages its own optimizer state across tasks. Task-checkpoint
recovery requires the ordinary per-task reset to be disabled.

The following construction example creates a native six-block RGB DiT: five
main blocks followed by one classifier block. All six are ancestors of its
feature endpoint, so the default last-four-block linear readout is supported.
The patch size, width and head count are explicit; they do not turn these DiT
blocks into the paper's ConViT positional-attention blocks. This is a declared
CIFAR-10 adaptation, not a reproduced or tuned CIFAR-10 benchmark recipe.

Run model construction, training and readout fitting in the chosen execution
environment. This example does not download data or launch training merely by
constructing the wrapper. `training.task = "joint"` selects the existing
factory's fixed wrapper return type; it does not start a joint fit. Only
`TMCLTrainer.run_session` below controls representation training, with its own
optimizers. The unused wrapper optimizer has a constant schedule so construction
does not need an invented dataset length.

```python
from common.config import Config
from common.model_builder import get_model
from common.runtime import configure_runtime
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings


configure_runtime(dtype_policy="float32", deterministic_ops=True, seed=101)
config = Config()
config.training.task = "joint"
config.training.seed = 101
config.training.dtype_policy = "float32"
config.training.deterministic_ops = True
config.dataset.name = "cifar10"
config.dataset.preprocess = None
config.dataset.onehot_labels = False
config.optimizer.schedule = "constant"
config.model.name = "dit_classifier"
config.model.wrapper_name = "diffusion_classifier"
verbose = True
config.model.show_network_summary = verbose
config.model.kwargs = {
    "num_classes": None, "image_size": 32, "channels": 3, 
    "patch_size": 4, "dim": 384, "cond_dim": 384, 
    "depth": 5, "mha_num_heads": 12, "vit_block_mlp_ratio": 4., 
    "ln_no_adaptation": True, "droppath_rate": 0., 
    "vit_block_dropout_rate": 0., "vit_block_attention_dropout_rate": 0., 
    "clf_depth": 1, "clf_mha_num_heads": 12, "clf_vit_block_mlp_ratio": 4., 
    "clf_ln_no_adaptation": True, "clf_droppath_rate": 0., 
    "clf_vit_block_dropout_rate": 0., "clf_vit_block_attention_dropout_rate": 0., 
    "classifier_only_cls_token": True, "clf_cls_token_type": "new_weight", 
    "classifier_only_distil_token": True, "clf_distil_token_type": None, 
    "feature_aggregation_ids_dict": {1: [5]}, 
    "force_global_avg_pooling": False, "classifier_mlp_ratio": 1, 
    "classifier_dropout_rate": 0., "use_cfg": True, "timesteps": 1000, 
    "build": True
}
config.model.wrapper_kwargs = {
    "preprocess_type": "standardize", "use_ema": False, 
    "test_network_name": "raw", "test_noisified_min_timesteps": 0, 
    "test_noisified_max_timesteps": 0
}
wrapper = get_model(config)
task_classes = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
settings = TMCLSettings(seed=101)
trainer = TMCLTrainer(wrapper, task_classes, settings, tensorboard_path="artifacts/tmcl/events")
readout_identity = trainer.adapter.readout_spec(4)
```

Supply `prepared_sessions` as five ordered triples of NumPy arrays
`(current_raw_images, current_labelled_raw_images, current_labelled_class_ids)`
matching `task_classes`. Each image array is `[N, 32, 32, 3]` in raw `[0,255]`
coordinates; each label array is a one-dimensional integer vector. Choose and
record the actual class order, label fraction, labelled indices, training split
and seed before the run. The example's consecutive class order is illustrative.

```python
for current_raw_images, current_labelled_raw_images, current_labelled_class_ids in prepared_sessions:
    record = trainer.run_session(
        wrapper.preprocess(current_raw_images), 
        wrapper.preprocess(current_labelled_raw_images), 
        current_labelled_class_ids, verbose=verbose
    )
    boundary = trainer.save("artifacts/tmcl/seed-101", verbose=verbose)
```

Call `run_session` once for each scheduled task in order. The full
`current_raw_images` array contains that session's permitted training images;
the labelled subset supplies acquisition only. Labels must be aligned integer
IDs consistent with the declared disjoint schedule. Acquisition needs at least
two new classes and at least two labelled examples per class. The caller owns
the split, label fraction, subset selection and image provenance: tensor
geometry checks cannot establish that a supplied image came from the current
task. Keep historical images out of this current-task input; explicitly enabled
generated replay is passed separately as `generated_images`.

The YAML runner chooses `max(2, ceil(labelled_fraction * current_class_rows))`
distinct rows per current class when acquisition runs. The default fraction
is 0.01. `dataset_seed` can fix the subset independently of the training seed.
Only the acquisition sampler uses this sparse subset. Enabling the native
joint loss during consolidation gives that loss the labels of the full
current cohort and any labelled replay supplied to it.

Arrays passed directly to `run_session` are in the wrapper's model coordinates.
Use `wrapper.preprocess` once on raw pixels; do not preprocess an already
normalized array again. No official-test images belong in these training
arrays. Data loading and evaluation are external to this trainer.

The construction sets `ln_no_adaptation=True` and `clf_ln_no_adaptation=True`.
This avoids initially closed native condition-adaptive residual branches while
class modulation remains owned by the separate TMCL bank. The existing native
DiT supports these flags; no change to shared diffusion layers is needed.
Keeping condition-adaptive normalization, changing pooling or enabling
dropout/stochastic depth changes the declared backbone recipe. Acquisition and
frozen evaluation run in inference mode; VI and MI run in training mode, so
any enabled stochastic layers are active in both live and stopped MI forwards.
With `num_classes=None`, each task adds its new class columns before fitting.
Existing output columns, modulation gates and representation optimizer state
survive expansion. The classifier predicts among all classes introduced so far.
Standalone frozen kNN and linear probes still use their declared evaluation vocabulary.

`TMCLSettings.network_name` defaults to `raw` for direct use, standalone runs
and the `hybrid` schedule. With `hybrid_v2`, omitting the setting selects
the wrapper's evaluation branch, as described under [continual DiT CLF schedules](#continual-dit-clf-schedules). Selecting `ema`
requires an EMA-enabled wrapper. Semantic gradients update the selected branch
directly. The next ordinary joint fit trains the raw branch and resumes the
wrapper's usual EMA updates. Set the evaluation and teacher branches to `ema`
when they should read the semantically updated EMA.

## Phases and trainable state

1. **Initial pretraining:** only the first session receives VI pretraining.
   Augmented current images pass through the unmodulated encoder and the VI
   projector. Gradients update the connected native feedforward parameters and
   VI projector.
2. **Acquisition:** a uniformly sampled new class selects one class-specific
   bank of internal affine modulations. One-versus-rest batches use current
   labelled images. The encoder runs in inference mode; its weights and
   normalization state stay fixed. Only the selected new-class bank changes.
   Old banks stay fixed, including through optimizer momentum and decay.
3. **Consolidation:** by default VI and MI use current images without labels. VI uses all
   unmodulated augmented views. MI passes the first unmodulated view through its
   own projector and predictor. Other views receive independently sampled
   retained class modulations; their current encoder/projector outputs are
   gradient-stopped targets. All retained banks stay fixed. The connected
   feedforward parameters and active representation heads learn.

MI targets come from the **current** encoder, rather than a frozen copy of the
previous session. Stopping gradients does not switch off train-mode BatchNorm
updates in the MI projector; this follows the released `no_grad` call pattern.
Optional past-model state invariance (SI) is a different branch. With
`si_weight != 0`, consolidation from session two onward compares current VI
projections, through a separate predictor, with the previous session's frozen
unmodulated encoder and VI projector. The previous snapshot is taken **before**
session-end head resets, then kept in inference mode. SI neither reads old
images nor changes that snapshot. The default `si_weight=0` excludes its
predictor, previous-model memory and forward-pass cost.

For the VI-only baseline, construct an independent, identically initialized
wrapper with `TMCLSettings(mi_weight=0.0, seed=101)` and otherwise identical
settings/data. This disables acquisition and unused modulation memory while
retaining the VI pretraining and consolidation budgets. MI has additional
acquisition and target-forward cost; equal VI epochs do not imply equal total
compute. Do not reuse an already trained wrapper as the baseline's initial
state.

## Semantic validation and early stopping

The hybrid learner can monitor the native classifier during **separate
pretraining and consolidation**. Enable this by setting
`settings.early_stopping_patience` to a positive number of checks. Its default
is 0. `early_stopping_interval` defaults to one semantic epoch and
`early_stopping_min_delta` to 0.001 accuracy fraction (0.1 percentage point).
The monitor evaluates the incoming model at epoch zero, every scheduled
trained epoch and the final budgeted epoch. It snapshots every strict trained
accuracy improvement, including gains smaller than `min_delta`. Patience
resets on a cumulative gain of at least `min_delta` from the last reset,
provided accuracy also rises. At phase exit it restores the highest-scoring
**trained** epoch. The entry score is a reference. A phase whose best trained
epoch is worse than entry therefore still passes a degraded model onward.

The validation score is the unweighted mean of the per-task accuracies on
the seen validation groups. A task accuracy is the fraction of correct
predictions on that group's images, competing across the native output columns.
For a growing head those columns cover the seen classes. The later-task
`hybrid_v2` acquisition retention readout restricts both rows and columns
to the previously learned classes.
Each image receives one clean or noisy prediction according to the native
classifier settings. The monitor records the branch, per-task and per-class
fractions, and denoising loss on a fixed sample of up to 32 validation images
per class at reproducible corruptions. The hybrid integration also measures a
balanced subset of real training images. The denoising loss is diagnostic.
Only validation accuracy selects the restored state.

The session record's `early_stopping.checks` distinguishes `entry`, `epoch`
and `restored`. The restored event reports `applied_updates` and
`retained_updates`, useful when the best epoch precedes the final observed
one. Acquisition updates modulation vectors while the native classifier is
frozen, so it has no epoch-by-epoch best-state selection. The separate
first-task joint fit of `hybrid` and combined fit of `hybrid_v2` use the
ordinary learner's callbacks.

For direct `TMCLTrainer` use with positive patience, attach a zero-argument
`trainer.phase_validation` callable returning a dictionary with a finite
`accuracy` before an active representation phase. The standalone YAML runner
supplies frozen *post-session* readouts only. Its supported setting for active
representation phases is `early_stopping_patience: 0`.

## Objective definitions and provenance

The primary references are [TMCL paper v3](https://arxiv.org/html/2505.14125v3)
and official commit
[`2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b`](https://github.com/Dendritic-Learning-Group/tmcl/commit/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b).
The TensorFlow implementation in [`objectives.py`](objectives.py) follows the
pinned [OPL source](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/nn/losses/contrastive_opl.py)
and [multiview Barlow source](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/nn/losses/mv_barlow.py).
No official PyTorch training backend is introduced.

For row-normalized positive features `P` and negative features `N`, default OPL
is `1 - mean(offdiag(P @ P.T)) + mean(abs(P @ N.T))`. Positive self-pairs are
excluded; there is no negative-negative attraction. The absolute value occurs
before averaging, so opposite signed cross-class cosines do not cancel.
Zero-norm cosine rows are rejected. The separately available squared variant
is not selected by the default TMCL phase.

This guard does not replace a safe-zero convention in the inspected reference:
TMCL calls TorchMetrics pairwise cosine, and its minimum declared version
[1.6.3 divides directly by each row norm without an epsilon](https://github.com/Lightning-AI/torchmetrics/blob/v1.6.3/src/torchmetrics/functional/pairwise/cosine.py).
The native guard reports undefined zero-row inputs before NaNs propagate.
The official dependency requirement is a lower bound, not an exact environment
lock; this source check is not a claim about every possible newer dependency.

For `K` aligned projected views of shape `[B, D]`, Barlow normalization computes
one population mean and variance over all `K*B` rows. If `Z_v` is a normalized
view and `M` is the per-example mean over views, each correlation is
`C_v = M.T @ Z_v / B`. The objective sums over views:

```text
scale * [sum((diag(C_v) - 1)^2) + lambda * sum(offdiag(C_v)^2)]
```

This is not pairwise BT or a mean over view losses. Its default normalization
epsilon is `1e-5`, matching the effective nonsynchronized official path. All
supplied views are differentiable unless the caller explicitly stops them;
the MI phase owns its target stops. Constant features retain a diagonal
penalty, but a low training loss still does not establish useful features.

Optional SI makes its loss choice explicit: `si_method="cassle"` or `"pnr"`,
and `si_objective="barlow"` or `"ghosh"`. The Barlow choice uses per-branch
normalization and averages the first two same-view current/past losses. The
Ghosh choice separately normalizes each branch, correlates each view with their
mean, averages the diagonal penalties and applies one redundancy penalty to
the mean's covariance; SI averages this two-branch loss over all supplied views.
These are different objectives from the jointly normalized main VI/MI loss.
Defaults for SI are redundancy `0.0051` and scale `0.1`.

PNR additionally penalizes the mean cosine similarity between crossed current
predictions and stopped past features. It pairs views `0/1`; the Ghosh variant
also pairs `2/3` and requires exactly four views. A positive cosine penalty is
minimized, so these crossed pairs are repelled. Unlike OPL's inspected pairwise
cosine implementation, PNR's reference cosine uses a safe norm floor; the
native objective preserves its `1e-8` floor. This follows the intended
[PNR regularizer](https://proceedings.mlr.press/v235/cha24a.html) and explicitly
corrects an upstream discrepancy: the pinned Barlow-PNR branch computes the
repulsion but omits adding it to the SI loss, whereas its Ghosh branch adds it.
See the pinned [SI call site](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_tmcl.py#L919)
and [PNR cosine helper](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/nn/losses/pnr.py).
This correction is not claimed to reproduce the buggy branch's outputs.

## Paper/code choices in the native implementation

The released launcher predates paper v3. The following choices are explicit;
do not label their mixture exact released-code parity. See
[Appendix A](https://arxiv.org/html/2505.14125v3#A1), the
[pinned launcher](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/slurm/submit_cifar100_s5.py)
and [training implementation](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_tmcl.py).

| Choice | Paper v3 / pinned source distinction | Native setting or policy |
|---|---|---|
| Epoch budgets | Paper acquisition 100; launcher 50 | First-session pretraining 250; acquisition 100 and consolidation 200 per session |
| Barlow scale | Paper ConViT 0.1; source/launcher 0.024 | `TMCLSettings.barlow_scale=0.1`; standalone objective default remains 0.024 |
| Redundancy and views | Both specify lambda 0.005 and four views | `redundancy_weight=0.005`, `augmentation_views=4` |
| Projector width | Paper prints first width 2028; source uses 2048 | Three 2048-wide layers, with hidden BatchNorm/ReLU; separate VI and MI projectors |
| Session-end resets | Paper resets projectors and predictors; launcher disables reset, and source reset branch omits the predictor | Default resets both projectors and enabled predictors in place; optimizer state is retained; an SI snapshot precedes reset |
| Representation optimizer | Source preserves optimizer state across sessions and exempts biases/normalization parameters from decay | Persistent `TMCLAdamW` state for backbone/VI, MI/predictor and optional SI predictor; decay exclusions follow native layer/parameter ownership, not tensor rank |
| Gradient clipping | Released launcher uses a norm threshold of 3.0 | `gradient_clip_norm=3.0` clips one global gradient norm per update; representation groups share a single clipping coefficient; `None` explicitly disables clipping |
| Representation LR | Source supplies session-one schedule concatenation and batch scaling | Session-one pretraining/consolidation share a cosine curve; later sessions restart the curve, preserving moments; peak base LR scaled by `batch_size/256`, minimum `1e-6` |
| Acquisition optimizer | Source has persistent modulation optimizer and depth-dependent decay | A separate optimizer for each new class; only its selected updates advance its moments; old gates remain exact; cosine depth decay `0.4` to `0.04`, minimum LR `1e-5` |
| Modulation decay | Paper names affine gain; released code stores its residual around identity | Decay stored gain residual toward zero (effective gain toward one) and affine bias toward zero; no decay toward zero effective gain |
| Acquisition sampling | Paper uses an independent half-probability class mixture; released balanced iterator has different finite sampling details | Uniform new-class focus and Bernoulli `0.5` positive draws, with replacement; redraw/count batches without two positives or a negative, with bounded failure |
| Head details | Lightly projector's final linear has a bias; PyTorch BN stores unbiased running variance | Native Dense layers match bias placement and uniform initialization distributions; `TMCLBatchNormalization` uses population training variance and unbiased evaluation running variance |
| Optional SI | Source offers CaSSLe/PNR with Barlow/Ghosh; Barlow-PNR omits its computed repulsion | Explicit named options, frozen pre-reset past state and separate predictor; PNR repulsion is actually added |
| Image transforms | Paper and released acquisition/view ordering differ | Existing TensorFlow paper-derived transforms; interpolation/sampling are backend adaptations |

The paper does not specify whether resetting a projector also resets optimizer
moments. Resetting head values in place while retaining their optimizer state
is recorded here explicitly. Separate acquisition optimizers make the selected
class's Adam update count independent of other classes' updates; this matters
because Keras optimizer iterations are global, while the source's optimizer
maintains per-parameter step state. New classes start with new moments, and no
old class is trained again by acquisition.

[`TMCLAdamW`](tmcl_optimizers.py) is a registered native Keras AdamW subclass,
not another training framework. The reference update adds epsilon `1e-8` after
second-moment bias correction:

```text
lr * [m / (1 - beta1**t)] / [sqrt(v / (1 - beta2**t)) + epsilon]
```

Keras 3.11.2's ordinary AdamW uses the epsilon-hat form; setting its epsilon to
`1e-8` alone does not fix that difference. Native decoupled weight decay,
exclusions and optimizer-state serialization are retained. AMSGrad is
supported; repeated sparse embedding indices are summed into a dense gradient
before the second moment is formed. Float32 is the supported parameter mode.
Each parameter has its own update counter for Adam bias correction. A parameter
that first receives a gradient during consolidation starts at step one, even
if other parameters in its optimizer group trained during pretraining.
Numerical kernel order and random streams remain backend differences.

`gradient_clip_norm=3.0` applies to acquisition and representation updates.
For VI/MI/SI, gradients of the complete weighted loss are collected before any
optimizer changes a parameter. One norm is computed across every connected
gradient in the backbone/VI, MI/predictor and enabled SI-predictor groups. If
that norm exceeds the threshold, all groups receive the same scale factor.
The resulting groups then use their separate Adam clocks. Clipping each group
independently would change the relative update scales and is not the
implemented policy. `TMCLSettings(gradient_clip_norm=None)` is the explicit
unclipped ablation. These settings are independent of the unused wrapper
optimizer.

Feedforward decay exclusions are selected by each variable's owning layer and
parameter role. Biases and normalization parameters are exempt even when they
have multiple axes, such as attention projection biases. Ordinary trainable
vectors are not exempt merely because they have rank one. Native adaptive
normalization's conditioning Dense kernels, when present, remain ordinary
decayed parameters; their biases are exempt. This reproduces the reference
bias/normalization grouping without changing the separate, explicit
depth-dependent modulation decay.

The native head initializers reproduce uniform `[-1/sqrt(fan_in),
1/sqrt(fan_in)]` distributions, including enabled biases, using TensorFlow
random streams. BN training uses population variance, while its running
variance update uses `B/(B-1)` times that variance, matching the reference's
evaluation-state convention. These are mathematical and distributional
matches, not identical random weights across frameworks.

Default batch size is 256. A virtual epoch has
`ceil(current_images / batch_size)` updates, even when acquisition labels cover
only a small fraction of those images. Batches have fixed size and use sampling
with replacement; virtual epochs are not guaranteed one-pass dataset sweeps.
Zero phase epochs are explicit ablations. A shortened qualification must also
shorten or disable the ten-epoch warmup so each executed acquisition or combined
representation trajectory is longer than its warmup. These are substantial
reference budgets, not measured optimal
CIFAR-10 hyperparameters.

## Readout, recovery and supported scope

Representation phases do not train the native classifier output head. Its
ordinary accuracy is therefore not a valid learned-readout endpoint for this
path. [`tmcl_evaluation.py`](tmcl_evaluation.py) provides separate
`linear_evaluate` and `knn_evaluate` functions. Both take the adapter, training
images/labels, evaluation images/labels and the declared benchmark vocabulary.
They freeze and verify every native/modulation variable. The caller owns split
provenance and must record offline access to old training labels separately
from the no-replay representation-training protocol. Paper-style offline
readouts use the **full benchmark's** training labels at every representation
boundary, including classes not yet encountered in representation training.
For the CIFAR-10 adaptation this means all ten classes. A seen-only vocabulary
is a separately labelled adaptation and cannot populate the paper's future-task
transfer matrix.

Set `continually_learn.max_tasks` to train a prefix of the declared task
schedule. For example, with five digit pairs and `max_tasks: 2`, the backbone
trains on the first two pairs. Each of the two frozen readouts still predicts
among all ten digits. The final continual accuracy is the unweighted mean of
the first two pairs' accuracies from the second readout. The full row retains
all five pair scores.

For standalone TMCL, choose `experiment_phase` in `continually_learn`. Use a
positive validation ratio, `validation_source: split` and `use_valset: true`.

| Phase | Scores after each task | Primary `accuracies` and `accuracy_matrix` |
|---|---|---|
| `development` | Held-out validation only | Validation |
| `legacy` (default) | Held-out validation and official test | Official test |
| `final` | Official test only | Official test |

In `legacy`, both splits use the same fitted linear head or kNN training bank.
Only validation is limited by `max_val_samples`. With `return_details=True`,
`validation_accuracies` and `validation_accuracy_matrix` contain the validation
trajectory and matrix. Each entry in `readouts` has `validation_metrics` and
official test `metrics`. These fields are also saved in `tmcl_results.json`.
The direct API's `on_task_accuracy` callback reports the primary seen-task
mean. Setting `min_task_average_accuracy` in `legacy` uses validation for
both the callback and the cutoff. Use `development` when selecting settings
to keep official test results out of that decision.

For a frozen boundary, the actual evaluation APIs can be called as follows.
`probe_train_raw_images` and `probe_train_class_ids` contain the declared
full-vocabulary training bank; `evaluation_raw_images` and
`evaluation_class_ids` contain the separately declared evaluation split.
Labels retain the original IDs used by `task_classes`, not a private remapping.
Use validation for development and reserve official-test results for the fixed
evaluation protocol. The default linear probe requires at least 1024 training
rows; the kNN bank requires at least 20 rows. Supplying these arrays grants no
permission to reuse evaluation images for representation training.

```python
from semantic_consolidation.tmcl_evaluation import knn_evaluate, linear_evaluate


benchmark_classes = list(range(10))
probe_images = wrapper.preprocess(probe_train_raw_images)
evaluation_images = wrapper.preprocess(evaluation_raw_images)
linear_result = linear_evaluate(
    trainer.adapter, probe_images, probe_train_class_ids, 
    evaluation_images, evaluation_class_ids, benchmark_classes, 
    task_classes=task_classes, verbose=verbose, seed=101
)
knn_result = knn_evaluate(
    trainer.adapter, probe_images, probe_train_class_ids, 
    evaluation_images, evaluation_class_ids, benchmark_classes, 
    task_classes=task_classes, verbose=verbose
)
```

Evaluate each completed session boundary if a full task-by-session trajectory
is needed; evaluating only the last boundary cannot recover earlier rows.
These calls return dictionaries, including metrics and feature identity. Save
them with the matching checkpoint/session identity and split manifest. The
linear result also contains the fitted head's numeric weights and history.

The linear readout concatenates pooled outputs of the last four actual blocks
on the classifier's sequential ancestor path, including the classifier suffix.
It requires four available blocks and reports native CLS/GAP pooling through
`adapter.readout_spec(4)`. This is an explicit DiT endpoint adaptation, not a
claim that native blocks are ConViT blocks. The main VI/MI feature endpoint is
unchanged by these readout taps.

The default linear probe uses all supplied training labels, a fresh linear
head, 100 epochs, batch 1024, shuffled full batches and no feature L2
normalization. Its base learning rate `0.1` is scaled by `batch_size/256`, giving
`0.4` at the default batch, then decayed on an **epoch** cosine clock. The native
`TMCLSGD` subclass stores an unscaled gradient-momentum buffer with momentum
`0.9` and zero decay. Ordinary Keras SGD stores learning-rate-scaled velocity
and therefore differs when this schedule changes; the subclass applies the
current rate to the full buffer. For RGB inputs, clean and flipped frozen
features are cached, and each shuffled training row independently selects a
horizontal flip with probability `0.5` per epoch. MNIST uses clean features
for both probe fitting and evaluation. RGB evaluation also uses clean features.

Weighted kNN uses the last block, L2-normalized clean features, all supplied
training-label bank rows, `k=20` and temperature `0.07`. Exponential cosine
weights are summed by class. Both readouts predict over **all** declared classes;
task metrics select evaluation rows, never restrict prediction columns. Their
defaults follow the pinned outer training script's readout calls and
[linear](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_linear.py)/[kNN](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_knn.py)
implementations.

`paper_transfer_metrics` implements the paper's Appendix B equations 9 and 10
from a complete sessions-by-tasks accuracy matrix and independent task-only
VI/Barlow baseline accuracies, all using that same full-vocabulary kNN protocol.
Each baseline is trained from scratch on its one task; it is neither the
sequential run's diagonal accuracy nor an untrained encoder. The helper cannot
verify those scientific identities from arrays alone. Do not substitute a
conventional final-minus-diagonal forgetting score for these paper metrics.

`save` and `restore` use `common.recovery` and authenticate the source,
configuration, architecture and fixed class schedule. Restore into a fresh,
matching `TMCLTrainer`. Only completed sessions are recovery boundaries; a
failed partial session must restore the preceding boundary. This is not
optimizer-step recovery or a promise to resume midway through acquisition.
Completed boundaries retain the native network, gates, representation heads,
persistent representation optimizers, optional frozen SI state and RNG state. Session records identify
input-array digests, phase budgets, actual update counts and gradient-variable
names; the outer runner must still bind those arrays to its dataset manifest.
The source identity includes exact production Python file bytes. A docstring
edit in those files also changes the identity. Use the original source revision
and any local source changes from that run when resuming an existing boundary.

Supported execution is single-device eager TensorFlow 2.20.0 / Keras 3.11.2,
float32, current native CIFAR RGB or MNIST grayscale images and the DiT adapter. Scoped modulation
hooks reject overlapping calls on one network and tracing. UNet semantic
modulation, ConViT positional-prior modulation, variational reshapers,
distributed/synchronized Barlow statistics and stored real-image replay are not
implemented in this path. A UNet replay generator is a separate experimental
axis; its availability does not make a UNet semantic adapter available.

## Optional consolidation and joint-training extensions

These switches are experimental extensions, disabled by default where they
change the loss or input population. The single-YAML API accepts:

```yaml
semantic_consolidation:
  enabled: true
  method: hybrid
  replay_generation_timing: after_joint_training
  pretrained_generator_config: null
  settings:
    consolidation_use_generated_replay: false
    consolidation_joint_loss_weight: 0.0
    consolidation_train_denoiser_head: false
    backbone_scope: all
    modulation_blocks: null
    trainable_blocks: null
```

| Setting | Meaning |
| --- | --- |
| `consolidation_use_generated_replay` | Append generated old-class images to consolidation's current real images. Pretraining and acquisition stay current-only. Uniform sampling uses the combined pool, but the number of updates still depends only on the current real cohort. Task one has no old images. |
| `replay_generation_timing` | Applies to `hybrid` and `hybrid_v2`. `after_joint_training` generates old-class images from the current wrapper immediately before the task's TMCL session. `after_consolidation` uses the preceding saved pool for this consolidation, then generates the learned classes after TMCL for the next task's consolidation. The final task needs no outgoing pool. Ordinary replay used by joint training retains its task-start schedule. |
| `pretrained_generator_config` | Standalone generated replay requires a path to a complete existing generation/joint Config YAML with `model.weights_path`. Hybrid uses its own trained generator. |
| `consolidation_joint_loss_weight` | Zero disables the extension. A positive value adds this multiple of the configured primary denoising plus classification loss to consolidation, within its existing gradient tape and optimizer update. Enabled ordinary Barlow regularization also participates. Teacher KD and token/KL auxiliary objectives are not included. |
| `consolidation_train_denoiser_head` | Default `false`. Set `true` to train the native unpatchifier during joint consolidation, including its output projection and any normalization/refiner parameters. Requires nonzero joint-loss and native noise-loss coefficients, a nonzero consolidation budget, and `backbone_scope: all`. It adds the head to the selected blocks without adding other encoder parameters. Pretraining and acquisition leave this head unchanged. |
| `backbone_scope` | `all` preserves the default eligible representation parameters. `classifier` restricts every TMCL phase to classifier transformer blocks: only their gates are acquired and only their representation weights are updated. Ordinary joint fitting keeps its own variable policy. |
| `modulation_blocks` | Independently choose blocks on the clean classifier feature path to receive affine gates, using `encoder` and `classifier` lists of **1-based native stage IDs**. `null` inherits the scope; an explicit mapping selects only its listed stages. Denoising-only stages cannot supply meaningful feature modulations. |
| `trainable_blocks` | The same mapping syntax chooses block-owned parameters from all native encoder/classifier transformer stages, including denoising-only stages after the classifier's extraction boundary. Only connected losses update them. It does not choose gates. An omitted branch in an explicit mapping selects no blocks in that branch. |

For example, `modulation_blocks: {encoder: [1, 3], classifier: [1]}` with
`trainable_blocks: {classifier: [1]}` learns from modulated encoder and
classifier features while updating only the first classifier block. Keep
`backbone_scope: all` for that example; classifier scope rejects encoder
selections. IDs must name actual transformer stages; pooling/reshaping-only
stages are ineligible for either map. Only modulation selections must remain on
the native classifier feature path. Each selected attention
query/key/value/output projection and MLP Dense output gets its own affine
gain and bias vector. Readout geometry does not change with these selections.

For a two-stage encoder whose classifier reads only stage 1, this selection
acquires gates on stage 1 while permitting stage 2 to learn from denoising:

```yaml
semantic_consolidation:
  enabled: true
  settings:
    backbone_scope: all
    modulation_blocks: {encoder: [1]}
    trainable_blocks: {encoder: [2]}
    consolidation_joint_loss_weight: 1.0
    consolidation_train_denoiser_head: true
```

The model must actually have these stages and the stated feature extraction
boundary. Stage 2 remains outside the modulation bank and frozen feature
readout. It receives no VI/MI/SI feature gradients on this topology, so its
weights, optimizer moments and training-time state remain unchanged during
pretraining and acquisition. Joint consolidation can update it through the
noise objective; keep the wrapper's noise-loss coefficient nonzero. The head
option permits training a fresh zero-initialized denoising output head as
described below. Other blocks stay frozen under this explicit training map.
The maps use existing configuration fields; their defaults do not change
which native weights are eligible for training.

The classifier-only scope and explicit training maps freeze both excluded
weights and their training-time state. The classifier prediction head stays
frozen. The denoising head also stays outside representation updates by default
when the classifier consumes encoder features. The existing
`aggregate_from_noises` topology instead includes it in the feature path.
With `consolidation_train_denoiser_head: true`, either topology trains that
head only during joint consolidation. If classifier features consume predicted
noise, the head also receives connected VI/MI/SI gradients in that phase.
Explicit `trainable_blocks` still owns
which transformer blocks can change; this flag independently adds the head.
The ordinary wrapper optimizers do not take extra steps during consolidation.

For a trained student denoiser on the usual encoder-feature route, leave the
flag false to keep its output head fixed. This does not freeze selected encoder
blocks or guarantee unchanged
generated images. A standalone student can load its own trained weights through
`model.weights_path`; `pretrained_generator_config` loads a separate replay
generator and does not initialize the student.

For learning a fresh student denoiser during consolidation, use:

```yaml
semantic_consolidation:
  enabled: true
  method: standalone
  settings:
    consolidation_joint_loss_weight: 1.0
    consolidation_train_denoiser_head: true
    backbone_scope: all
```

Keep the wrapper's `noise_loss_coef` nonzero. The native output projection
starts at zero: a frozen zero projection blocks noise-loss gradients into the
encoder. Its first trainable update opens that path; subsequent noise updates
can train eligible encoder parameters. This option permits that learning but
does not establish generator quality or replace training-budget selection.
Adam uses a checkpointed update counter per parameter, so the head's first
update has step-one bias correction even after representation pretraining.
The learning-rate schedule keeps its existing phase clock. Checkpoints retain
these counters; the existing strict source/configuration identity rejects older
incompatible checkpoints rather than inventing their missing update histories.

Writing `w = consolidation_joint_loss_weight`, the consolidation objective is
`vi_weight * VI + mi_weight * MI + si_weight * SI + w * J`, where
`J = noise_loss_coef * noise_loss + clf_loss_coef * clean_CE + barlow_loss_coef * feature_Barlow`.
The wrapper's compiled reconstruction loss defines `noise_loss`; its configured
training timestep range, CFG dropout and guidance define the corruption/forward
path. The auxiliary joint batch is sampled independently of the VI/MI batch,
so enabling it does not change the representation batch's random draws or add
optimizer steps.

Direct callers pass normalized generated images as `generated_images` to
`TMCLTrainer.run_session`. For nonzero joint-loss weight, additionally provide
`joint_images` and `joint_labels`: the complete current cohort first, followed
by any labelled replay rows. Labels are aligned dense class IDs, not the sparse
acquisition subset. The default joint objective uses the wrapper's primary
noise/classification coefficients. Classification uses clean timestep-zero,
null-conditioned inputs; ordinary row masks, noisy classifier inputs, old-class
CE weights and ensemble replacements do not enter this auxiliary objective.
All inputs and selected settings are bound to task checkpoint identity.

Standalone sampling supports a fixed-vocabulary native DiT or U-Net generator
(plain or classifier wrapper), with CFG and RGB geometry matching the student.
The generator YAML's `dataset.name` must match the student's dataset: equal
image dimensions and numeric IDs do not establish equal class meanings.
Fixed native generators use original dataset IDs as their zero-based columns.
`continually_learn.class_order` must therefore be omitted or equal the natural
column order; it cannot declare a permutation of trained columns. The student's
own task order remains independent. A source `dataset.indices` limits available
replay classes without renumbering them; every declared class must fit the
generator's vocabulary, and the source must cover the student's scheduled IDs.
Relative `.weights.h5` paths resolve beside the generator YAML. Remapped and
dynamic class-growth artifacts are unsupported by this fixed-artifact loader.
Use the original training YAML: the weights alone do not encode dataset class
names, so these checks validate the supplied artifact's declared meaning rather
than infer training history or sample quality from weights.
The generator stays frozen and
is sampled before each later consolidation; the hybrid timing switch does not
apply to standalone. Its dataset name, class-to-column mapping, exact YAML and
weight hashes enter the resume manifest.

Both sources reuse `continually_learn.replay_budget_mode`,
`replay_old_examples`, `generative_model_kwargs.samples_per_class` and
`replay_generation_batch_size`. They do not add a second replay-budget schema.
Replay inputs, source seeds and phase sample counts are recorded so an enabled
flag cannot be mistaken for evidence that generated rows were actually drawn.

The independent ordinary-training option is `barlow_loss_coef` in the chosen
wrapper section (`model.diffusion_classifier`, `model.diffusion_classifier_v2`,
or `model.wrapper_kwargs`). Its default is `0.0`; positive values add multiview
Barlow Twins on native RGB DiT clean, null-conditioned classifier features, with four
views, scale `0.1` and redundancy weight `0.005`, without a new projector. V1
adds it to the joint gradient update. V2 adds it to the classifier update,
preserving its separate generator/classifier optimizers. It is a training
regularizer and does not change validation classifier metrics. It can be used
without enabling semantic consolidation.

## Verification

Run the package tests in a separate process using TensorFlow 2.20.0 and Keras
3.11.2:

```bash
python -m unittest discover -s semantic_consolidation/tests
```

The tests cover objective equations, internal modulation placement, frozen
state, gradient clipping, parameter decay, augmentation, optimizer clocks,
frozen-feature evaluation and completed-session recovery. Small synthetic
fixtures verify implementation behavior; benchmark comparisons additionally
require fixed data splits, class order, labelled subsets, seeds, architecture,
readout vocabulary and phase budgets.

The denoiser-head extension was checked on 2026-11-29 in the user-authorized
`tf_env_220` container: Python 3.11.13, TensorFlow 2.20.0, Keras 3.11.2 and
NumPy 2.3.2. These focused commands passed with the GPU disabled and TensorFlow
intra/inter-op and OpenMP threads limited to two:

```bash
python -m unittest semantic_consolidation.tests.test_tmcl_optimizers -v
python -m unittest semantic_consolidation.tests.test_tmcl_trainer semantic_consolidation.tests.test_tmcl_phases semantic_consolidation.tests.test_experiment_config -q
python -m unittest semantic_consolidation.tests.test_denoiser_head -v
python common/test.py --_phase static
```

Results: 21 optimizer tests, 55 existing trainer/phase/configuration tests and
7 denoiser-head tests passed, with no failures or skips. Source contracts passed
for 363 Python files. The new zero-head gradient-flow and selected-block phase
tests also passed on the container's RTX 2060 with a 1536 MiB TensorFlow memory
limit. Existing Keras build and TensorFlow retracing warnings were emitted.
This was focused validation, not the complete repository suite or a benchmark
of continual classification or generation quality.

The subsequent independent block-selection fix was validated on 2026-11-29
in the same container/runtime, using CPU execution with the same thread limits:

```bash
python -m unittest semantic_consolidation.tests.test_tmcl_adapter semantic_consolidation.tests.test_denoiser_head -q
python -m unittest semantic_consolidation.tests.test_training_blocks -v
python common/test.py --_phase static
```

All 22 existing adapter/head tests and 4 new block-selection tests passed, with
no failures or skips; source contracts passed for 364 Python files. The new
tests verify denoising-only selection, unchanged modulation/readout eligibility,
native stage IDs, classifier scope, actual noise gradients with zero weight
decay, phase isolation including dropout state, and exact checkpoint continuation.

The pretrained replay identity fix was validated on 2026-11-29 in the same
`tf_env_220` runtime with CPU execution and two-thread limits:

```bash
python -m unittest semantic_consolidation.tests.test_pretrained_replay semantic_consolidation.tests.test_experiment_config -v
python -m unittest common.tests.test_semantic_standalone_replay -q
python common/test.py --_phase static
```

All 17 loader/configuration tests and 2 standalone integration tests passed,
with no failures or skips; source contracts passed for 364 Python files.
Coverage includes the CIFAR100/CIFAR10 namespace mismatch, rejection of source
column permutations, original IDs for sparse dataset subsets, vocabulary
coverage, native artifact restoration and repeatable sampling, both classifier
wrappers, and completed-session recovery. These are declared-identity and
implementation checks, not measurements of generated class fidelity.
