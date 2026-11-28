# TMCL representation learning with the native DiT

`TMCLTrainer` is the opt-in representation-learning path in this package. It
reuses the project's DiT model, TensorFlow training loop, image augmentations,
gradient application and task-boundary recovery. Its phases implement view
invariance (VI), class-modulation acquisition, modulation invariance (MI) and
optional previous-model state invariance (SI).
They do not run joint classifier cross-entropy, classifier distillation or
diffusion training.

This is a **TMCL-derived DiT adaptation**. CIFAR-10 experiments, the native DiT
and its declared block-feature endpoints differ from the paper's continual-learning
benchmark and ConViT architecture. An implemented loss or passing correctness
test does not establish benchmark reproduction or improved retention. This guide
defines the entry point, data boundaries, optimizer choices and evaluation
protocol without relying on a separate experiment directory.

## Entry point and inputs

Use `TMCLTrainer(wrapper, task_classes, settings)` from
[`tmcl.py`](tmcl.py), with [`TMCLSettings`](tmcl_config.py). The wrapper must
already contain a built, float32 native `DiTClassifier` with CFG enabled.
The adapter uses clean inputs, timestep zero and the CFG null condition.
Class IDs select modulations; they are not supplied as class-conditioning
inputs to the native feature network.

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
from common.model import get_model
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
config.model.show_network_summary = False
config.model.kwargs = {
    "num_classes": 10, "image_size": 32, "channels": 3, 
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
trainer = TMCLTrainer(wrapper, task_classes, settings)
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
        current_labelled_class_ids, verbose=0
    )
    boundary = trainer.save("artifacts/tmcl/seed-101")
```

Call `run_session` once for each scheduled task in order. The full
`current_raw_images` array contains that session's permitted training images;
the labelled subset supplies acquisition only. Labels must be aligned integer
IDs consistent with the declared disjoint schedule. Acquisition needs at least
two new classes and at least two labelled examples per class. The caller owns
the split, label fraction, subset selection and image provenance: tensor
geometry checks cannot establish that a supplied image came from the current
task. Do not concatenate historical images into this no-replay input.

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
Keep the native architecture and class-head size fixed throughout the run;
The representation architecture stays fixed across sessions.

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
3. **Consolidation:** VI and MI use current images without labels. VI uses all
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
The reference per-parameter clock is represented by separate optimizers for
parameters with the same update frequency; this does not claim equivalence
for arbitrary intermittently omitted parameters within one group. Numerical
kernel order and random streams remain backend differences.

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
    task_classes=task_classes, verbose=0, seed=101
)
knn_result = knn_evaluate(
    trainer.adapter, probe_images, probe_train_class_ids, 
    evaluation_images, evaluation_class_ids, benchmark_classes, 
    task_classes=task_classes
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
current rate to the full buffer. Clean/flipped frozen features are cached, and
each shuffled training row independently selects a horizontal flip with
probability `0.5` per epoch. Evaluation uses clean features only.

Weighted kNN uses the last block, L2-normalized clean features, all supplied
training-label bank rows, `k=20` and temperature `0.07`. Exponential cosine
weights are summed by class. Both readouts predict over **all** declared classes;
task metrics select evaluation rows, never restrict prediction columns. Their
defaults follow the pinned outer training script's readout calls and
[linear](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_linear.py)/[kNN](https://github.com/Dendritic-Learning-Group/tmcl/blob/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b/tmcl/main_knn.py)
implementations. Readout fitting remains a remote compute task.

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

Supported execution is single-device eager TensorFlow 2.20.0 / Keras 3.11.2,
float32, current RGB images and the native DiT adapter. Scoped modulation
hooks reject overlapping calls on one network and tracing. UNet semantic
modulation, ConViT positional-prior modulation, variational reshapers,
distributed/synchronized Barlow statistics and old-image replay are not
implemented in this path. A UNet replay generator is a separate experimental
axis; its availability does not make a UNet semantic adapter available.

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