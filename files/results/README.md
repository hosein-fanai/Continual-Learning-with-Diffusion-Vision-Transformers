# Experiment results

Configured training writes to a new child directory under `training.results_path`, normally `files/results`. Look for the resolved path returned by `common.trainer.main` in `result["results_path"]`. The directory name includes a timestamp and can include a project tag. Concurrent runs get separate directories.

| File or directory | When to use it |
| --- | --- |
| `input_config.yaml` | Original configuration saved before training in an ordinary configured run. Keep it when using task-boundary recovery. |
| `config.yaml` | Resolved configuration. After a successful weight save it records the final topology and artifact paths used to rebuild the model. |
| `model.weights.h5` | Final weights when saving is enabled. In a continual run this is the classifier artifact. |
| `replay-model.weights.h5` | Generative model saved alongside the continually trained classifier when that model exists and weight saving is enabled. |
| CSVs, plots, images, GIFs, TensorBoard events | Outputs depend on the enabled evaluations, callbacks, and reporting switches. Use the recorded evaluation split and raw/EMA branch when interpreting scores. |

The directory is ignored by Git for new results. Preserve the run directory and any separately configured task-checkpoint directory when copying or backing up an experiment. A weights file can rebuild predictions with its matching configuration. Continuing at a task boundary also needs the authenticated checkpoint payloads. Studies that bind source identity to exact Python file bytes require the matching source revision.

See the [training and reporting guide](../../common/README.md#training-and-reporting) and the [saved-model guide](../models/README.md).
