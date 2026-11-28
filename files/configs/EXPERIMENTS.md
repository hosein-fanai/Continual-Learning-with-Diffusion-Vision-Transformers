# Experiments from one YAML file

Copy one file from `experiments/`, edit it, then run from the project root:

```bash
python __main__.py config.yaml --train
```

`python -m common.train config.yaml --train` uses the same command-line contract.

Without `--train`, the command checks YAML loading and the typed schema; it does
not construct a model or qualify a training run. Every recipe is self-contained:
there are no required YAML includes, notebook cells, or live teacher objects.
Dataset downloads and result files follow the ordinary experiment API.

These are starting configurations, not measured benchmark recipes. Set the
epoch, replay, architecture and output settings for the intended experiment.
Run substantial training on an admitted remote GPU under the project policy.

| Experiment | Starting YAML |
| --- | --- |
| DiT generation | [dit.yaml](experiments/dit.yaml) |
| DiT CLF V1 | [dit_clf_v1.yaml](experiments/dit_clf_v1.yaml) |
| DiT CLF V2 | [dit_clf_v2.yaml](experiments/dit_clf_v2.yaml) |
| U-Net generation | [unet.yaml](experiments/unet.yaml) |
| U-Net CLF V1 | [unet_clf_v1.yaml](experiments/unet_clf_v1.yaml) |
| U-Net CLF V2 | [unet_clf_v2.yaml](experiments/unet_clf_v2.yaml) |
| Continual DiT replay + DNN | [continual_dit_dnn.yaml](experiments/continual_dit_dnn.yaml) |
| Continual DiT replay + CNN | [continual_dit_cnn.yaml](experiments/continual_dit_cnn.yaml) |
| Continual VAE replay + DNN | [continual_vae_dnn.yaml](experiments/continual_vae_dnn.yaml) |
| Continual VAE replay + CNN | [continual_vae_cnn.yaml](experiments/continual_vae_cnn.yaml) |
| Continual DiT CLF V1 | [continual_dit_clf_v1.yaml](experiments/continual_dit_clf_v1.yaml) |
| Continual DiT CLF V2 | [continual_dit_clf_v2.yaml](experiments/continual_dit_clf_v2.yaml) |
| Continual DiT CLF V1 + hybrid TMCL | [continual_dit_clf_v1_hybrid.yaml](experiments/continual_dit_clf_v1_hybrid.yaml) |
| Continual DiT CLF V2 + hybrid TMCL | [continual_dit_clf_v2_hybrid.yaml](experiments/continual_dit_clf_v2_hybrid.yaml) |
| Standalone TMCL on DiT CLF V1 | [tmcl_dit_clf_v1.yaml](experiments/tmcl_dit_clf_v1.yaml) |
| Standalone TMCL on DiT CLF V2 | [tmcl_dit_clf_v2.yaml](experiments/tmcl_dit_clf_v2.yaml) |

## Model and data selection

`model.name` selects the raw network. `model.wrapper_name` selects its training
behavior: `diffusion_model`, `diffusion_classifier`, or
`diffusion_classifier_v2`. V2 uses the same classifier-capable raw DiT/U-Net as
V1, with separate generator and discriminator optimizer phases. Its epoch budget
applies to each phase. The training task selects orchestration; it does not
automatically remove objectives from a selected wrapper.

Use `training.task: generation` for generator recipes, `joint` for ordinary
diffusion classifiers, and `continual` for a task stream. Diffusion uses raw
pixels (`dataset.preprocess: null`) and sparse labels
(`dataset.onehot_labels: false`); the wrapper owns pixel normalization.

Choose either typed architecture sections or generic `model.kwargs` and
`model.wrapper_kwargs`. A nonempty generic mapping replaces the matching typed
section; omitted keys then use constructor defaults. Typed geometry follows the
dataset, while explicit generic geometry must match it.

For generated replay, set `continually_learn.use_buffer: false` and
`use_generative_replay: true`. `use_buffer: true` selects stored real examples
and omits the generator. `model.classifier_name: dnn` or `cnn` selects the
external classifier; `use_generative_model_classifier: true` selects the
integrated DiT classifier instead.

## Independent distillation choices

Noise and classifier distillation each support four choices. Set these under
the selected wrapper's typed section, or in `model.wrapper_kwargs`:

| Choice for one objective | Its coefficient | Previous-teacher weight | Current-teacher weight |
| --- | --- | --- | --- |
| None | `0.0` | `0.0` | `0.0` |
| Previous | positive | `1.0` | `0.0` |
| Current | positive | `0.0` | `1.0` |
| Both | positive | `1.0` | `1.0` |

For noise, the fields are `noise_distil_loss_coef`,
`previous_teacher_noise_loss_weight`, and `current_teacher_noise_loss_weight`.
For classification, they are `clf_distil_loss_coef`,
`previous_teacher_clf_loss_weight`, and `current_teacher_clf_loss_weight`.
Choose the two rows independently: this gives all sixteen combinations for
either wrapper version. Coefficients control objective strength; weights select
and weight teacher roles.

Set `continually_learn.use_distillation` to true when any role is active.
Set `dual_teacher_distillation` to true when any current-teacher role is active.
Otherwise set the respective flag to false. Previous teachers are frozen
completed-task snapshots. The current teacher is built from this same YAML and
trained on new real classes before the student task; its architecture,
optimizer and epoch budget follow the student. `current_teacher_init` selects
`fresh` or an independent copy initialized from `student`.

The `dual_teacher_scope` and `clf_distil_scope` fields control supervised rows
and class columns, not which teacher exists. For example, previous-class KD
with `old_classes` needs old-class rows, supplied by the generated replay in
these recipes. There is no previous task teacher on the first task.

## Optional semantic consolidation

```yaml
semantic_consolidation:
  enabled: true
  method: hybrid
  labelled_fraction: 0.01
  settings:
    pretrain_epochs: 250
    acquisition_epochs: 100
    consolidation_epochs: 200
    batch_size: 256
    warmup_epochs: 10
```

`method` defaults to `hybrid`. `enabled` defaults to false, so omitting this
section keeps ordinary experiment behavior. The two enabled methods are:

- `hybrid`: ordinary continual training, with its configured replay and
  distillation, followed by TMCL on real current-task images. Evaluation and
  the next previous-teacher snapshot occur after TMCL. The completed-task
  checkpoint includes both ordinary and semantic optimizer state, heads and
  modulation banks.
- `standalone`: TMCL representation training and separate frozen linear/kNN
  readouts. It does not train the denoiser or classifier with replay/KD. V1/V2
  selects the native wrapper, but TMCL owns the same representation objectives
  in both cases. These offline probes use all scheduled-class training labels
  at every boundary, including future-task classes, rather than only the sparse
  acquisition subset. Hybrid evaluates the ordinary native classifier.

The hybrid is an explicit extension of TMCL. It uses a fixed full-vocabulary
head from the start so the same backbone variables and semantic Adam moments
survive across tasks; ordinary continual recipes keep their dynamic heads.
This full-vocabulary convention affects classification and is part of the
experiment definition. TMCL phases use current real images only, even when
ordinary phases use generated replay.

Enabled TMCL requires the native RGB DiT classifier, float32, CFG, raw weights
without EMA, and stable supported feature geometry. Task groups need at least
two classes when modulation acquisition is active. Post-task hybrid recovery
is supported at completed task boundaries, not inside ordinary or semantic
fitting. The provided semantic recipes set these structural requirements.

Continual examples use held-out training validation in `development` mode.
Their readouts and task matrices are experiment results only after execution;
loading a YAML or passing a synthetic test does not establish benchmark quality.
