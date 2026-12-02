# Saved model artifacts

This directory holds experiment-specific configurations and saved weights. The Python architectures and Keras wrappers live in the [diffusion package](../../diffusion/README.md). A source checkout may include configuration fragments for runs whose binary weights are stored separately.

## Load a configured diffusion model

For an ordinary generation or joint-classifier run, use the resolved `config.yaml` written alongside `model.weights.h5`. Supply the path to your run directory as the first command-line argument if you save this example as a script.

```python
from pathlib import Path
import sys

from common.config import load_config
from common.model_builder import get_model


run = Path(sys.argv[1]).resolve()
config = load_config(str(run / "config.yaml"))
config.model.weights_path = str(run / "model.weights.h5")
wrapper = get_model(config)
```

The factory reconstructs the configured architecture, builds the wrapper, and restores the weights. Using the adjacent file explicitly also works when the run directory has moved. The final YAML records the expanded class width and label-to-column mapping for a growing diffusion classifier, and the final depth for a progressive model.

Continual runs can store the classifier and its generative buffer in separate files. Use the final configuration with both artifact paths available. A task-boundary resume also restores optimizer, replay, and learner state from the run's checkpoint. Historical fragments may omit fields that the current factory needs. Use their matching source revision when reproducing those runs. See the [experiment results guide](../results/README.md) and [continual training guide](../../common/README.md#continual-learning).
