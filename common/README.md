# Common experiment APIs

`common` is the orchestration layer. It prepares data, constructs and compiles
models, runs training, produces reports, and coordinates continual learning.
Neural-network implementations remain in `autoencoder` and
`diffusion`.

## Local initialization

For an existing checkout with dependencies prepared, call:

```python
from common import utils


utils.init()
```

It changes the working directory to the checkout root, adds the root and
`files/notebooks` to `sys.path` without duplicate entries, and then imports
TensorFlow. It returns `None`. By default it leaves GPU memory configuration
to TensorFlow. Call `utils.init(gpu_mem_limit=4096)` before device initialization
to request a 4096 MB logical-device limit on the first physical GPU. Hosted
notebooks run their shared setup cell before calling it.

## Recommended workflow

Use a `Config` for new experiments and `main` when all stages are needed:

The [configuration guide](../files/configs/README.md) describes the model,
training and continual-learning settings. Run your YAML file with
`python __main__.py config.yaml --train` from the project root.

```python
from common.config import load_config
from common.trainer import main


config = load_config("files/configs/default.yaml")
run = main(config)

model = run["model"]
history = run["history"]
evaluations = run["evaluations"]
```

The same pipeline can be called one stage at a time:

```python
from common.dataloader import get_datasets
from common.model_builder import get_model
from common.trainer import train_model, report


trainset, valset = get_datasets(config)
model = get_model(config)
history = train_model(config, model, trainset, valset)
evaluations = report(config, history, model, trainset, valset)
```

| Goal | API | Main result |
| --- | --- | --- |
| Complete experiment | `common.trainer.main` | Model, history, evaluations, result path |
| Prepare inputs | `common.dataloader.get_datasets` | Train and validation datasets |
| Construct a model | `common.model_builder.get_model` | Compiled model or continual bundle |
| Fit a model | `common.trainer.train_model` | Plain metric-history mapping |
| Evaluate/save reports | `common.trainer.report` | Evaluation mapping |
| Continual learning | `common.learner.continually_learn` | Task accuracies or details |

Config mode and direct-keyword mode remain supported. Config mode is preferred
because dimensions, optimizer schedules, paths, progressive training, and
continual settings are resolved consistently. Exact fields and edge cases are
documented by each function and configuration dataclass.

The continual learner supports opt-in FID, KID, generative precision and recall,
conditional label consistency, and train-on-synthetic/test-on-real (TSTR). See
[generative replay metrics](metrics/README.md) for feature extraction, metric
state, classifier evaluation, and integration with the custom diffusion steps.

Model construction prints architecture summaries by default in both modes.
The continual API prints the updated network again after it adds classes at a
task boundary. Set `show_network_summary: false` under `model` in YAML to suppress
both. In direct-keyword mode, pass `show_network_summary=False` to `get_model`
for construction and to `continually_learn` or `train_model` for continual runs.
This display preference is independent of training verbosity and is not stored
on `DiffusionModel`. Direct wrapper class/depth growth calls do not print a
network summary; explicit `model.summary()` remains available.

## Datasets

`load_mnist`, `load_fmnist`, `load_cifar10`, and `load_cifar100` return:

```text
(x_train, y_train, x_val, y_val, x_test, y_test)
```

They support class filtering, a stratified validation split, sparse or one-hot
labels, saved features, and these preprocessing modes:

- `"min-max"`: training-set scalar min/max scaling;
- `"normalize"`: elementwise training mean/std scaling;
- `"standardize"`: training extrema mapped to `[-1, 1]`;
- `"fixed-min-max"`: raw uint8 pixel units divided by 255;
- `"fixed-standardize"`: raw uint8 pixel units mapped by `2 * x / 255 - 1`;
- `None` or `""`: no scaling in the direct loader functions.

The fitted modes use all selected training classes before a continual task
stream is split, which exposes future-task distribution statistics. Use an
explicit fixed mode for public pixel scaling without that access. Fixed modes
do not fit statistics, preserve the matching padding/replay coordinates, and
are rejected for saved feature vectors whose units are not raw pixels.

`get_dataset` converts arrays into a batched `tf.data.Dataset` and can shuffle,
cache, pad, augment, extract features, and prefetch. `get_datasets` selects the
loader and input representation from the requested model:

- image tensors for diffusion, CNN, and pretrained models;
- flattened tensors for DNN and VAE models;
- saved feature tensors when `return_features=True`.

Diffusion datasets retain raw `[0,255]` pixels; set the wrapper's
`preprocess_type` to choose model-space coordinates: `"standardize"` (the default)
maps raw pixels to `[-1,1]`, `"min-max"` maps them to `[0,1]`, and `None`
preserves their values. VAE models use `"standardize"`
with a `tanh` reconstruction, `"min-max"` with `sigmoid`, and `"normalize"`
with a linear reconstruction when no loader preprocessing mode is supplied.

For `training.task="continual"`, `get_datasets` returns `(loader, None)`.
The learner calls the loader to create the class-specific datasets for each task.

`save_samples(..., ".npy")` writes homogeneous numeric arrays as ordinary NPY
and heterogeneous numeric feature splits as an ordered, non-pickled NPZ
container behind the same `.npy` filename. `load_samples` never enables pickle
by default. A trusted legacy object-NPY can be loaded once with
`allow_pickle=True` (which emits a security warning) and immediately migrated by
passing the returned object array back to `save_samples`; never opt in for an
untrusted archive.

## Model construction

`get_model(config)` supports these families:

| Family | Names |
| --- | --- |
| Classifiers | `cnn`, `dnn`, `pretrained`, `hp-tuned` |
| Autoencoders | `vae`, `variational_autoencoder`, `vae_classifier` |
| Diffusion transformers | `diffusion_transformer`, `dit_classifier`, `dit_decoder`, `dit_encoder_decoder`, `dit_encoder_decoder_classifier` |
| Convolutional diffusion | `unet`, `unet_classifier` |

Diffusion raw networks are automatically paired with `DiffusionModel`,
`DiffusionClassifier`, or `DiffusionClassifierV2`. Dataset-derived class counts
and image dimensions are applied automatically. A continual config returns:

```python
{
    "classifier": classifier, 
    "classifier_name": "cnn", 
    "generative_model": replay_model_or_none
}
```

The legacy classifier form remains available:

```python
from common.model_builder import get_model


classifier = get_model(10, model_type="CNN")
```

Pretrained classifiers accept raw RGB pixels in `[0, 255]`. Select an ImageNet
backbone with `conv_base_name` (case-insensitive): `Xception` (default),
`EfficientNetV2B0`, `EfficientNetV2B1`, `EfficientNetV2B2`, `EfficientNetV2B3`,
`EfficientNetV2S`, `EfficientNetV2M`, or `EfficientNetV2L`. Other names raise
`ValueError` before a model or weights download is started.

```python
from common.config import Config
from common.model_builder import get_model


# Legacy keyword API: train the new head with a frozen base first.
classifier = get_model(
    10, model_type="pretrained", conv_base_name="EfficientNetV2L", 
    num_last_not_frozen=0, resize=(299, 299)
)

# Config API; get_model(config) uses the same selector.
config = Config(
    dataset={"name": "cifar10", "preprocess": None}, 
    model={
        "name": "pretrained", "conv_base_name": "EfficientNetV2L", 
        "kwargs": {"num_last_not_frozen": 0, "resize": [299, 299]}
    }, 
    training={"task": "classification"}
)
```

The equivalent YAML field is `model.conv_base_name`. A `conv_base_name` inside
`model.kwargs` overrides that default for the main classifier;
`model.classifier_kwargs` overrides it for an external pretrained classifier.
Direct calls also accept `model_kwargs={"conv_base_name": "EfficientNetV2L"}`;
a direct top-level `conv_base_name` takes precedence for the main classifier.
Input resizing stays at `(299, 299)` unless specified. Each dimension must be
at least 71 for Xception or 32 for EfficientNetV2. ImageNet weights are downloaded
by Keras when they are absent from its cache.

Xception's `[-1, 1]` rescaling is in the classifier; EfficientNetV2 keeps its
[built-in preprocessing](https://keras.io/api/applications/efficientnet_v2/efficientnet_v2_models/).
For standalone pretrained models, keep loader preprocessing disabled (`None`)
to avoid scaling pixels twice. An external classifier shares its replay pipeline's
pixel coordinates. Diffusion pipelines now supply raw pixels. In a VAE
pipeline, `None` can select automatic normalization, so explicitly supply raw
pixels (`preprocess=""`) when pairing it with a pretrained classifier.
Changing the backbone does not convert replay coordinates.
`num_last_not_frozen=0` freezes the base; a positive integer enables the final
N layers except BatchNormalization, and `None` enables all non-BatchNormalization
layers. BatchNormalization remains frozen to preserve pretrained statistics.
After fitting the fresh head, unfreeze the desired tail, keep BatchNormalization
frozen, and recompile with a fresh low-rate optimizer such as `Adam(1e-5)`.
The CIFAR-10/100 legacy fine-tuning sections demonstrate this
[two-stage workflow](https://keras.io/guides/transfer_learning/). Use smaller
batches for larger backbones. The separate `extract_features` utility retains
its 2,048-wide Xception feature contract.

An `hp-tuned` classifier preserves all learned non-output-layer weights and
creates a fresh output head of the requested width. With `use_loaded_opt=True`,
it reconstructs a fresh optimizer from the saved optimizer configuration; slot
variables and iteration state are deliberately not reused across the changed
head, and uncompiled saved models are rejected.

## Training a teacher

An attached teacher stays frozen by default. For a native diffusion teacher,
set `trainable_teacher=True` on `DiffusionModel` or `DiffusionClassifier`
to enable separate teacher training:

```python
student = DiffusionClassifier(
    network=student_network, 
    teacher_network=teacher_network, 
    trainable_teacher=True
    # Other diffusion/classifier constructor settings apply to teacher training.
)
student.compile(optimizer="adam", loss="mse")
history = student.fit_teacher(trainset, epochs=10, validation_data=valset)
```

By default, `compile` creates an independent teacher optimizer with the same
configuration. Use `student.compile_teacher(**kwargs)` to choose separate
teacher compile settings. It requires `trainable_teacher=True` and an attached
teacher, and accepts the teacher wrapper's normal compile arguments. For example:

```python
student.compile_teacher(optimizer="adam", loss="mae", jit_compile=False)
```

Explicit native teacher settings survive later student `compile` calls;
replacing the teacher clears that override. Without an explicit override,
native teachers continue to inherit the student's compile settings.
`compile_teacher` may run before student `compile`, but `fit_teacher` still
requires the student to be compiled. Teacher compilation leaves student
weights, optimizer, and compile settings unchanged. Recompiling follows the
teacher's normal compile behavior; use a fresh optimizer to reset its state.

`fit_teacher` delegates to a cached matching wrapper's existing `fit`: noise
prediction for `DiffusionModel`, noise and classes for `DiffusionClassifier`.
It reuses the constructor's noising, CFG, classifier-input, masking, and positive
supervised loss coefficients. A zero supervised coefficient becomes one for
teacher training, so a distillation-only student can train its own teacher.
Teacher training disables EMA, distillation, and auxiliary image/KL/token losses.
Student weights and optimizer state are unchanged.

Fixed class counts and dynamic class discovery use the existing fit behavior.
Repeated calls retain the teacher's vocabulary and optimizer state; new classes
replace its raw network while updating `student.teacher_network`. Supplied teacher
wrappers and snapshots preserve their label mapping. Teacher and student must
use consistent class-ID meanings when subsequently distilling predictions.

For depth, timestep, or resolution curricula, pass `fit_method="fit_progressively"`
and its existing arguments, such as `stage_tasks="depths_only"`, `depths=[...]`,
`stage_epochs=1`, and `final_epochs=1`. No separate growth implementation is used.
V2's ordinary teacher fitting takes its existing `gen_kwargs` and `clf_kwargs`.

`trainable_teacher` and `teacher_training` are inherited through
`DiffusionModelConfig`, `DiffusionClassifierConfig`, and
`DiffusionClassifierV2Config`, and are accepted in `wrapper_kwargs` by the direct
model factory. Native condition-vocabulary growth remains available on
`DiffusionModel` through a raw network constructed with `num_classes=None`. The teacher object remains a runtime
argument excluded from the student's config and weights.

### Training an image classifier teacher

`DiffusionClassifier` and `DiffusionClassifierV2` also accept a built ordinary
Keras classifier for explicit `fit_teacher` calls. An uncompiled classifier
must receive `student.compile_teacher(...)` before fitting; an already compiled
classifier can retain its existing settings. For example, keep
the existing student network and compile settings, and construct the teacher
with the model factory:

```python
from common.model_builder import get_model
from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier


teacher = get_model(
    10, 
    model_type="pretrained", 
    conv_base_name="EfficientNetV2L", 
    num_last_not_frozen=20, 
    dropout_rate=0.50
)
student = DiffusionClassifier(
    network=student_network, 
    teacher_network=teacher, 
    trainable_teacher=True, 
    clf_distil_type="soft", 
    clf_distil_loss_coef=8.6e-3
)
student.compile(optimizer="adam", loss="mse")
student.compile_teacher(
    optimizer="adam", 
    loss="sparse_categorical_crossentropy", 
    metrics=["accuracy"]
)
teacher_history = student.fit_teacher(
    x_train, y_train, 
    batch_size=BATCH_SIZE, 
    epochs=EPOCHS, 
    validation_data=(x_val, y_val), 
    callbacks=callbacks_list
).history
```

Here `x_train` and `x_val` contain raw `[0, 255]` pixels. The factory includes
resizing and EfficientNetV2 preprocessing. During subsequent student fitting,
the wrapper uses its public `postprocess` method to return clean model-space
images to raw pixel units before teacher inference. Its saved `preprocess_type`
controls the inverse conversion; no teacher-specific input-range option is needed.
`fit_teacher` forwards training and validation data directly. Datasets are also
accepted and must already use the teacher's input range and target encoding.

Compile the student before calling `fit_teacher`. Its compile call preserves
the classifier's own optimizer, loss, and metrics. `compile_teacher(**kwargs)`
forwards all options to the classifier's Keras `compile`, including optimizer,
loss, metrics, and execution settings. Omitted options use standard Keras
defaults, so supply the intended classification loss and metrics explicitly.
Teacher and student optimizers must be independent. `fit_teacher` forwards
Keras fit arguments, including validation data and callbacks, unchanged and
returns its `History`. Only `fit_method="fit"` is supported for an ordinary
classifier, including in V2.

Teacher compilation and fitting restore the classifier's original nested
fine-tuning settings, so the selected last layers train while BatchNormalization
stays frozen. The teacher is frozen again after success or failure. Repeated
fits retain its optimizer state; student weights and optimizer state are
unchanged. No custom subclass or manual input adapter is required. Fixed-head
teacher and student output columns must use the same class meanings.
The classifier-only `teacher_dynamic_classes` option is configured on
`DiffusionClassifierConfig` / `DiffusionClassifierV2Config` or directly on those
wrappers. With `teacher_dynamic_classes=True`, `fit_teacher` maps sparse integer
dataset IDs into a persistent teacher vocabulary, grows the final Dense head
as classes arrive, and aligns teacher columns to student classes for distillation.
Validation targets and `class_weight` keys also use dataset IDs.
For a previously trained head, the first call may declare its existing output
order using `teacher_class_ids=[...]`, with one unique dataset ID per column.
The expanded teacher is available as `student.teacher_network`; the original
standalone `teacher` variable continues to refer to the old graph after growth.
See the [dynamic teacher contract](../diffusion/models/wrapper/README.md)
for supported head architectures and label handling.

### Automatic continual teacher training

Automatic `common.learner` orchestration supports native diffusion teachers
and ordinary Keras classifiers. For an EfficientNetV2L teacher from the factory
above, add `teacher_dynamic_classes=True` to `DiffusionClassifier` or V2 alongside
`trainable_teacher=True`. Its serializable Functional/Sequential graph must end
directly in a standard biased Dense classifier head. Continual learning calls
`fit_teacher` before the student phase, preserving the learned backbone, old
head columns, fine-tuning mask and optimizer state as the vocabulary grows.
The scheduled dataset class IDs are declared before task subsampling.
Choose the schedule when constructing the wrapper:

- `teacher_training="each_task"` (default): train the same teacher on each task's
  current/replay training pool, retaining its optimizer and vocabulary across tasks.
- `teacher_training="first_task"`: train the initial teacher only on task one;
  subsequent distilled tasks use frozen snapshots of the completed student.

The teacher phase reuses the configured epochs, callbacks, validation data, and
fit arguments. Ordinary Keras teachers always use Keras `fit`; native diffusion
teachers also support progressive fitting. Without an explicit teacher, continual learning
starts from an independent copy of the initial raw student. Teacher weights are
frozen outside `fit_teacher`; ordinary student fitting never optimizes them.
Task details include `teacher_histories` and teacher timing/update counts.
Task checkpoints preserve a continuing teacher's topology, vocabulary, optimizer,
and fine-tuning mask. Recovery also checks the identity of the initial attached
teacher, including its weights and compile configuration.
An explicit `student.fit_teacher(...)` always trains the attached teacher; the
schedule controls automatic continual training only.

The shared trainer also accepts `fit_method="fit_teacher"` with
`save_weights=False`; continual task checkpoints own teacher persistence. Its `fit_kwargs` can
select `fit_method="fit_progressively"` with the existing curriculum arguments.
Phase dispatch follows the selected teacher's wrapper, including when the student
is V2 and its classifier teacher is an ordinary Keras model.

For two current-task specialists on `DiffusionClassifier` or V2, attach
`classifier_teacher_network` (for example, a
`get_model(..., conv_base_name="EfficientNetV2L")` classifier) and
`noise_teacher_network` (a native UNet, DiT, or diffusion wrapper). A plain
`DiffusionModel` supports the noise specialist and has no classifier teacher slot. Select them with
`model.fit_teacher(..., teacher_name="classifier")` and
`model.fit_teacher(..., teacher_name="noise")`; `compile_teacher` takes the same
selector. `get_teacher_network(name)` returns the current raw graph, including a
grown classifier head, and `get_teacher_model(name)` returns its training owner.
The default selector remains `"previous"` for existing single-teacher calls.
`get_teacher_names()` returns `("previous", "current", "noise")` on the base
wrapper and additionally includes `"classifier"` on classifier wrappers.
`common.model_builder.get_model`, `common.trainer.main`, and `continually_learn` accept both
specialist objects as runtime arguments, outside configuration YAML.

Continual learning detects supplied specialists directly; leave
`dual_teacher_distillation=False`. With `trainable_teacher=True`, each selected
specialist trains on **new real-class rows only**, before replay is mixed into
the student phase. `teacher_training="each_task"` retains each specialist's
optimizer and growing vocabulary across tasks; `"first_task"` fits them only at
the first task. For a growing continual vocabulary, construct both the native
student and native noise teacher networks with `num_classes=None`; ordinary
classifier specialists require `teacher_dynamic_classes=True` on the student
wrapper. With `trainable_teacher=False`, supplied specialists remain frozen. With `use_distillation=True`, every completed student
still produces the separate frozen `teacher_network` snapshot for the next task,
so the previous student can teach both heads while each current specialist
teaches its own head. No extra lifecycle flag is needed.

To restart a specialist before a new task, call `rebuild_teacher_network`
explicitly in your task loop. The role is required:

```python
student.rebuild_teacher_network("noise", seed=task_seed)
student.rebuild_teacher_network("classifier", seed=task_seed)

student.fit_teacher(new_task_trainset, teacher_name="noise", epochs=10)
student.fit_teacher(new_task_trainset, teacher_name="classifier", epochs=10)
```

Rebuilding creates a new graph with the teacher's current architecture and class
vocabulary. Layers enabled by the teacher's original fine-tuning mask use fresh
initialization, and frozen layers retain their current weights and state. For an
EfficientNet classifier, this preserves the frozen pretrained backbone and frozen
BatchNormalization state while restarting the trainable head and any unfrozen
tail. A compiled teacher receives a fresh optimizer with the same compile recipe.
The replacement is frozen between its own training calls. The method returns the
new raw teacher; retrieve its training owner with `get_teacher_model(role)`.

The selected role retains its class-column and task-support mappings. Update the
task-support IDs for the upcoming task through its normal specialist setter in a
manual task loop. Rebuilding the `"noise"` or `"classifier"` role preserves the
previous student snapshot and the other specialist. `continually_learn` continues
to retain specialist training state by default; rebuilding is an explicit action.

Specialist task histories are stored by `"classifier"`/`"noise"` inside each
`teacher_histories` entry. Task-boundary checkpoints preserve both specialists'
weights, class maps, fine-tuning masks, independent optimizers, and the previous
student snapshot. Frozen-only specialists need no optimizer state. Recovery
checks every supplied role's initial identity. Optimizer-step checkpoints are
not supported for this multi-phase lifecycle. The existing
`dual_teacher_distillation=True` mode remains the separate task-local shared
teacher workflow and cannot be combined with supplied specialists.

## Training and reporting

`train_model` keeps one return format for every family: a dictionary of metric
names to epoch values. It supports:

- ordinary Keras `fit`;
- VAE `train`;
- diffusion progressive fitting;
- the two generator/classifier phases of `DiffusionClassifierV2`;
- continual model bundles;
- callbacks, TensorBoard, weight saving, and paired configuration saving.

`training.task` is case-insensitive but restricted to `legacy`, `generation`,
`joint`, `classification`, or `continual`. `training.results_path=None` is valid
only when the active call is display/evaluation-only and every file-producing
option is disabled; missing or non-text paths are rejected before plotting,
callbacks, or file joins. Final diffusion reporting validates
`final_images_steps` against that concrete wrapper's `[2, timesteps]` range;
the field remains inert for classifier-only and VAE-only output paths.
Direct callers can use `common.config.normalize_training_task(value)` to apply
the same validation and lowercase normalization before dispatch.

Set `training.fit_method="fit_progressively"` and provide
`training.stage_tasks` for a diffusion curriculum. Stage and final epoch fields
own the progressive budget; `training.epochs` continues to control ordinary
phases.

`report` plots/saves history, evaluates enabled raw and EMA networks, computes
optional ensemble accuracy, and generates final images or GIFs. Saving dynamic
diffusion weights also saves the class mapping and resolved topology required
to reconstruct them.

For `DiffusionClassifierV2`, ordinary configured fitting runs generator then
classifier with independent optimizers; progressive fitting changes only the
generator phase and keeps the classifier on ordinary `fit`. Classifier noising
caps mean clean timestep 0 for `None`, the full horizon for `-1`, or `[0, cap)`
for a positive cap, independently of progressive generator bounds. Reporting
evaluates both phases. Active previous-teacher classifier KD with
`clf_distil_scope="replay_only"` uses explicit row provenance through raw or
mapped V2 batches and requires positive old generated-replay exposure. Merely
enabling replay with a zero old-row budget is insufficient. Current-only teacher
objectives use their own task/all support policy; an inactive previous-classifier
term does not impose its replay requirement on current-only or noise-only KD.

`continually_learn.seed` (falling back to `training.seed`) is the master seed
for a continual run. It is derived for data, schedules, models and stochastic
layers, task shuffles, replay, training, sampling, and ensemble noising.
`training.dtype_policy` is installed before construction and propagated through
models, wrappers, schedules, constants, optimizers, and mixed-precision loss
scaling. Directly supplied prebuilt repository models must already match the
requested seed and dtype policy because their initialization cannot be changed
retroactively.

Replay-cache compatibility includes the generator's learned weights at the
task boundary. Runs with different learned generators cannot silently reuse
the same candidate pool. Seeded balanced selection randomizes which classes
receive remainder slots when the replay budget is not divisible by class count.

Fit histories returned by the shared trainer remain ordinary dict-compatible
metric mappings and retain a `metric_epochs` attribute with actual one-based
coordinates. This includes validation-only diagnostics, independent V2 phases,
progressive fits and resumed observations. `report` uses these coordinates
automatically. Scheduled semantic blocks return their own dense block axis,
with NaN cells where validation did not run; those explicit coordinates take
precedence over the local Keras epoch that restarts inside each block.

A plain `dict(history)` conversion or JSON encoding does not preserve the
attribute. Save its coordinate mapping separately when exporting raw histories,
and pass it as `metric_epochs` when plotting/reporting a restored sparse history.
Explicit coordinates and attached metadata take precedence over plotting options.

For a plain history, `plot_history` handles each validation metric independently.
Equal-length training/validation pairs share the dense training axis, even when
`validation_freq` is supplied. For sparse series without a supplied frequency,
the plot estimates a regular interval using the integer floor of the training
observation count divided by the validation observation count. It uses the
matching training metric; validation-only diagnostics use the longest training
axis. This length-based estimate is a plotting convenience, not evidence of the
actual validation dates. Pass the known `validation_freq`, or preferably recorded
`metric_epochs`, when exact alignment matters. Irregular, resumed, or merged
histories cannot always be reconstructed from lengths alone.

The plot's `range_` selects training observation positions. Sparse validation
retains all observations within that epoch window, including validation-only
diagnostics. For an ordinary fit starting at zero, `range_=(9, None)` means
epoch 10 onward; it does not discard the first nine validation observations.

For ordinary single-fit histories, the reporting layer first recovers coordinates
from declared fit options when the training axis is unambiguous. If it cannot
supply coordinates, its plot and CSV calls use the same estimates described
above. Preserve recorded metadata for exact standalone, staged, or irregular
timelines. The internal epoch observer declares its recovery state, so interrupted
fits retain earlier observations without repeating them.

## Continual learning

`continually_learn` begins with the first scheduled task. The default
`task_size=1` starts with one class and adds one class at a time; larger values
create multi-class tasks. Classes and tasks can be kept fixed, shuffled
independently with the master seed, or specified exactly with `class_order` and
`task_groups`. It supports:

- no replay;
- a bounded `ReplayBuffer`;
- conditional VAE replay;
- diffusion replay;
- an expanding external classifier for VAE replay or the attached diffusion classifier;
- previous-task student distillation and optional timestep-ensemble evaluation.

The learner registers each task's complete class vocabulary before sampling
its training pool, so small generator samples cannot reorder class logits.
V2 automatically runs its generator and classifier phases;
`train_classifier_separately` remains accepted for compatibility. Ordinary
accuracy and its task matrix use the same predictions. Ensemble accuracy is
task-balanced, and singleton-first classification scores remain unavailable
until at least two classes have been introduced.

For TMCL with an attached DiT classifier, set `semantic_consolidation.enabled`
to `true`. With the default `method: hybrid`, each task runs ordinary fitting
then semantic training. With `hybrid_v2`, the first fit can include the
view-invariance loss and later tasks start with acquisition. With
`standalone`, `main(config)` returns session records, checkpoint paths and
frozen-readout evaluations. See the [TMCL schedules](../semantic_consolidation/README.md#continual-dit-clf-schedules)
for phase ordering and objective weights.

Set `continually_learn.replay_generation_batch_size` to choose how many images
diffusion generates per sampling call. The default `None` uses `dataset.batch_size`.
For example, set `dataset.batch_size` to 128 and `replay_generation_batch_size`
to 256 to train on batches of 128 and generate replay in batches of up to 256.
The direct API accepts the same keyword and falls back to its `batch_size` argument.
Generation uses a seed per batch, so changing the batch size can change the sampled images.

`training.verbose` also controls replay-generation progress. Zero keeps it quiet;
nonzero values show candidate generation or cache loading and elapsed time.
Diffusion replay additionally shows batch counts and reverse-diffusion steps.
After generating or loading a nonempty replay pool, the learner measures enabled
metrics before candidate selection. Pass these options to `continually_learn(...)`
or set them in the `continually_learn` configuration section. Explicitly enabled
metrics also run in quiet mode.

| Hyperparameter | Default | Measurement |
|---|---|---|
| `replay_mean_image_std` | `None` | Average within-image contrast. By default, ordinary verbose runs and semantic runs with `mechanistic_metrics=True` report it. |
| `replay_mean_pixel_std` | `False` | Average pixelwise standard deviation across the full candidate pool. |
| `replay_within_class_pixel_std` | `False` | Pixelwise standard deviation within each conditioning class, averaged equally over classes with at least two images. |
| `replay_fid`, `replay_kid` | Both `False` | Fréchet distance and unbiased cubic-kernel MMD between held-out real and generated features. |
| `replay_precision`, `replay_recall` | Both `False` | Coverage of generated features by the real feature manifold, and coverage of real features by the generated manifold. Each direction runs independently. |
| `replay_conditional_label_consistency` | `False` | Agreement of a supplied independent classifier with the requested original dataset class. |
| `replay_tstr` | `False` | Real old-class accuracy of a fresh classifier trained only on generated images and their requested labels. |

The three pixel statistics use the full candidate pool in chunks. Diffusion
statistics are in normalized pixel units and VAE statistics use loader units.
The six opt-in feature and classifier scores share a random sample without
replacement of up to `replay_metric_max_samples` rows per population (512 by
default). Their real reference contains only previously learned classes. The
development phase uses validation images. Other phases use test images.
Conditional label consistency requires only generated images. Insufficient
samples produce an unavailable score. TSTR requires two old classes.

Feature metrics share one fixed pooled ImageNet InceptionV3 extractor, loaded
on first use. Keras may download its weights if absent. For a domain-specific
feature distance, set `replay_metric_feature_extractor_path` to a saved Keras
model that accepts loader-space images and returns a feature matrix.
Conditional label consistency requires `replay_metric_classifier_path` pointing
to a saved independent Keras classifier. It must accept loader-space inputs and
return scores indexed by original dataset class ID.

TSTR fits a fresh classifier for each replay pool. The default is a 128-unit
MLP trained for `replay_metric_tstr_epochs` epochs (10 by default).
`replay_tstr_model_kwargs` selects a builder `model_type` of `CNN` or `DNN`
and accepts `architecture_kwargs`, `dropout_rate`, and `compile_args`. Its
`training` mapping accepts `epochs`, `batch_size`, `input_scale`,
`input_offset`, `shuffle_buffer`, `validation_split`, `early_stopping`,
`verbose`, and `seed`. An explicit `training.epochs` overrides the epoch
default. `validation_split` reserves a stratified fraction of the sampled
generated images. `early_stopping` takes Keras EarlyStopping arguments.
The trained classifier then scores the held-out real images from the replayed
classes. The [MNIST notebook](<../files/notebooks/MNIST Semantic Continual DiT CLF HPOed.ipynb>)
shares one CNN architecture and training configuration between its real-data
evaluator and its synthetic-only TSTR classifiers.

Use `return_details=True` to read `result["task_replay_metrics"]`, one dictionary
per task. A task without measured generated replay has an empty dictionary.
`reporting.save_csv: true` writes `replay_metrics.csv` in the run's results
directory. A direct call can set `replay_metrics_csv_path="results/replay.csv"` to
choose its destination. The same setting overrides the configured destination.
The CSV uses zero-based task indices and leaves unavailable measurements blank.

### Stage and task accuracy

`evaluate_after_joint_training`, `evaluate_after_pretraining`,
`evaluate_after_modulation`, and `evaluate_after_consolidation` each default to
`True`. A stage produces a report when it actually runs. A restored best epoch
is evaluated before the next stage begins. Stage reports use seen-class
validation examples in development and seen-class test examples in legacy,
confirmation, and benchmark runs.

The four task-end controls select the same readouts for every enabled stage.

| Network | Single pass | Timestep ensemble |
|---|---|---|
| Raw | `evaluate_task_raw_single_pass` | `evaluate_task_raw_ensemble` |
| EMA | `evaluate_task_ema_single_pass` | `evaluate_task_ema_ensemble` |

Each control defaults to `None` and inherits the existing branch and inference
settings. `True` selects that readout and `False` skips it. Select all four
explicitly to compare both networks on identical examples. EMA readouts
require an EMA network, and timestep ensembles require a diffusion classifier.
Each reported accuracy pools examples across learned classes. The accompanying
per-task scores show how earlier groups fare as new groups arrive.

With `return_details=True`, inspect
`stage_evaluations[i]["consolidation"]["readouts"]` for the retained
consolidation state and `task_accuracy_evaluations[i]["test"]` for the
test-enabled task endpoint. Development uses the `"validation"` key.
Each mapping provides `accuracy` and `task_accuracies` for its enabled
modes, such as `"raw_single_pass"` and `"ema_ensemble"`. The original
accuracy matrices still follow the configured primary branch and
`use_ensemble_accuracy`. Explicitly disabling that readout leaves its score
unavailable. The direct API and the `continually_learn` YAML section use the
same controls.

Generated-image previews are enabled by default and display one randomly
selected image for each class represented in the generated replay pool. Set
`continually_learn.show_generated_images: false` in YAML, or pass
`show_generated_images=False` to the direct continual API, to disable them. For
diffusion models with classifier-free guidance, the display also includes a
separately generated null/unconditional image. Display labels use the original
dataset class IDs. These previews are independent of `training.verbose`; the
extra null image is not added to replay training.

For a diffusion wrapper with a positive teacher-dependent objective, set
`continually_learn.use_distillation=True`. Classifier KD can use the primary head
or an independent distillation head; token KD additionally needs actual
constructed regularizer targets, not just unused positive configuration values.
With the default
`trainable_teacher=False`, task one may start teacher-free; each following task
snapshots the completed
`snapshot_network_name` student (`"raw"` or `"ema"`) before its class head
expands and uses that frozen snapshot as the teacher. EMA selection requires an
EMA-enabled wrapper. An explicit `teacher_network` is optional and, when
supplied, applies to task one only. V1 uses this lifecycle in `fit` and
`fit_progressively`; V2 uses it in the classifier phase after either its
ordinary or progressive generator phase.

Named `joint_none`, `joint_replay` and `diffusion_replay` baselines reject an
active attached or trainable teacher objective, which would otherwise contaminate
a declared no-KD control. Unused positive coefficients without an available
teacher remain inert. Unnamed custom treatments preserve explicit teacher setups.

Configured usage is intentionally small:

```python
from common.config import Config
from common.learner import continually_learn


config = Config(
    dataset={"name": "cifar10", "preprocess": "fixed-min-max"}, 
    model={"name": "cnn"}, 
    continually_learn={
        "class_num": 10, 
        "use_buffer": True, 
        "plot_results": False
    }, 
    training={"task": "continual", "epochs": 20}
)
accuracies = continually_learn(config)
```

Direct mode remains available for existing model objects and custom loaders;
use `help(continually_learn)` for that compatibility API. Fixed-buffer and
generative replay are mutually exclusive. Set `return_details=True` to receive
histories, reports, final models, and optional ensemble accuracies.

For matched-compute experiments, the optional positive
`optimizer_steps_per_epoch` value repeats the selected task pool and fixes the
number of updates in every active phase of each epoch. Its default `None`
retains ordinary finite-dataset fitting. Actual per-optimizer update deltas are
recorded in `task_resource_metrics`. The named `reservoir_er` baseline offers
all exposed current rows to Algorithm R; manually selecting
`buffer_kwargs.strategy="reservoir"` retains `insert_num` as a sampled-stream
ablation.

Schedule class IDs, class counts, and task sizes must be integers; NumPy integer
scalars are supported. Fractional and boolean values are rejected so an invalid
configuration cannot silently select a different class stream.

VAE replay retains canonical images in the learner and supplies separate flat
views to the dense generator and image views to an explicitly selected CNN.
Generated replay and decoder-accuracy probes use the same classifier geometry;
the default DNN and saved-feature comparator paths remain supported. Direct
`main(task="continual", model_name="vae", ...)` and typed configurations share
activation-dependent automatic preprocessing, inferred one-hot conditioning,
selected vocabulary, and seed precedence. Omitted preprocessing and explicit
`None` both mean automatic resolution at this factory boundary; an explicit
string, including `""` for unscaled inputs, remains an override.

Task checkpointing is opt-in with `save_task_checkpoints=True`. Each atomic committed checkpoint
contains raw/EMA, classifier/replay and teacher state, optimizer slots, replay
contents and RNG, global/local RNG state, the task cursor, resolved schedule,
and metric histories. `resume_from` accepts either the checkpoint root or one
committed task directory. Ordinary task-only checkpoints rerun an interrupted
task from the preceding boundary. Hybrid TMCL also resumes at completed task
boundaries. To resume, reload the original `input_config.yaml`.
With CSV reporting enabled, the run writes long-form epoch/task
metrics, accuracy matrices, the resolved schedule, and summaries beside its
other artifacts. TensorBoard uses task/class/phase namespaces. Setting
`use_ensemble_accuracy=True` makes the ensemble accuracy matrix, rather than
the ordinary matrix, authoritative for final continual metrics.

Configured runs with an external classifier also retain
`classifier-template.h5` beside the task checkpoints. Keep that original file:
its hash authenticates both initial weights and the factory's model, optimizer,
and runtime declaration. Resume reuses its graph and bytes, even when input
configs and result directories move. A fresh checkpoint destination receives
the same template; conflicting files are never overwritten. Changed settings
or artifact bytes reject before fitting. Older factory outputs without this
retained declaration require their original artifact through the lower-level
learner API; the Config factory does not regenerate a substitute. Direct
artifact callers continue to own and preserve their supplied artifact.

The learner's experiment descriptor uses schema **7**, which authenticates
wrapper-owned diffusion image coordinates. Resuming requires a matching
descriptor. Conditional VAE task
seed, reparameterization seed and observed classes are authenticated and
restored before topology validation, independently of the initial model seed.

Checkpoint discovery may fall back past an incomplete or corrupt `task-NNNN`
directory. Before fitting, the learner rejects any occupied destination for a
remaining task. Preserve that evidence and supply a **fresh `checkpoint_dir`**
while keeping `resume_from` pointed at the original valid boundary/root. The
next completed task then commits in the fresh root. Valid boundaries are never
overwritten; ordinary `.task-*.tmp-*` staging directories do not occupy task
slots. Models with persistent task-side state must provide all three checkpoint
hooks: configuration identity, state export, and state restore. The learner
authenticates that configuration, saves the side state in its existing committed
checkpoint, and restores it before random generators and the next task. An
optional `validate_task_checkpoint_state(state, completed_tasks, class_count)`
hook validates owner state before live TensorFlow reconstruction or runtime
reseeding. The low-level TensorFlow loader takes a temporary
native checkpoint of existing destination dependencies and rolls them back if
strict restoration fails. The public runner constructs a fresh destination.

Hybrid TMCL stores its modulation bank, projectors, semantic optimizer state
and any pending generated replay with the ordinary task checkpoint. Standalone
TMCL saves its own session checkpoints. See the [TMCL readout and recovery
guide](../semantic_consolidation/README.md#readout-recovery-and-supported-scope).

Strict checkpoint runs also authenticate behavior-defining callbacks.
`LearningRateScheduler` supports pure Python schedules with immutable captured
values, or callable schedule objects exposing a JSON-compatible `get_config()`.
A changed closure value changes the recovery identity. Opaque or mutable
dependencies require a declarative configured schedule. Built-in per-fit
EarlyStopping and ReduceLROnPlateau behavior is preserved; model/optimizer state
is restored and those callbacks reset at the next fit as in uninterrupted
execution. Opaque callbacks remain usable in runs without checkpointing.

Custom callbacks for strict recovery must implement JSON-compatible
`get_recovery_config()` and either declare
`recovery_state_scope = "stateless"` / `"per_fit"`, or provide both
`get_recovery_state()` and `set_recovery_state(state)` for persistent task-level
state. Behavior declarations are checked again before each task. This protocol
is an explicit correctness contract: the callback author must include every
behavior-defining parameter and every required persistent state variable.

Progressive entry points validate persistent depth additions on an independent
configuration clone before fitting or reserving results. Compatible additions
retain existing layers, optimizer state and EMA values; new EMA weights start
from their raw-network counterparts. Empty depth requests remain no-ops, and
curricula can combine growth with timestep and compatible resolution changes.
Dynamic class growth uses reconstruction at task boundaries and preserves
existing class weights and matching optimizer state; slots whose shapes change
start from their initial values. Raw post-build `add_class()` remains unsupported.

## Supporting modules

`python common/test.py` runs source contracts, registered-class/embedded checks,
and every maintained `tests` directory in separate processes. Run
`python common/test.py --list` to inspect discovery without TensorFlow imports.
For focused checks, use `python common/test.py --tests-only --directory common/tests`.
Directory selections may be repeated. See the
[repository validation guide](../README.md#validation) for execution semantics
and coverage checks.

| Module | Responsibility |
| --- | --- |
| `config.py` | Typed settings plus YAML load/save |
| `argument_saver.py` | Keras constructor-config persistence |
| `replay_buffer.py` | Bounded seeded sample replay |
| `masked_loss.py` | Prefix-masked MAE/MSE losses |
| `callbacks/lr_logger.py` | `LrLogger`: effective learning-rate logging |
| `callbacks/decoder_accuracy.py` | `DecoderAccuracy`: conditional sample classification accuracy |
| `utils.py` | Plots, GIFs, and CSV/NumPy persistence |

`plot_images(imgs, row=1, col=11, has_null_label=False, show_images=True,
save_path=None, titles=None, value_range=None)` accepts every argument by position
or keyword. Images are scaled to `[0, 1]` using the whole batch's minimum and
maximum, or explicit `value_range=(min_value, max_value)` bounds. Values outside
explicit bounds are clipped; equal bounds produce zeros. Use `(0, 255)` to
preserve raw pixel brightness.
Enable `has_null_label` when the first image is a null-condition preview: subplot titles
become `-1, 0, 1, ...` instead of `0, 1, 2, ...`. Titles identify grid positions
and do not infer dataset class IDs. Positional display/save calls must include
`has_null_label` after `col`.

Use the public functions above for orchestration. Private helpers beginning
with `_` implement individual stages and are not stable entry points.

VAE sampling uses `sample(samples_per_label=...)`; the shared callbacks are
`DecoderAccuracy` and `LrLogger`. Decoder accuracy requires nonempty generated
samples and one classifier-score row per sparse label. Sparse vectors and
single-column labels are supported; incompatible rows fail before logging.

