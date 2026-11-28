# Task-modulated contrastive learning with DiT

`TMCLTrainer` implements representation pretraining, class-modulation
acquisition and view/modulation-invariant consolidation using the project's
native DiT classifier backbone.

```python
from semantic_consolidation import TMCLSettings, TMCLTrainer


trainer = TMCLTrainer(wrapper, task_classes, TMCLSettings(seed=101))
record = trainer.run_session(current_images, labelled_images, labelled_labels)
checkpoint = trainer.save(checkpoint_directory)
```

The wrapper must contain a built float32 DiT classifier with CFG enabled.
Images use its model coordinates; class labels select internal modulation
banks. Supply current-session training images and a sparse labelled subset.
The network receives clean images, timestep zero and the null condition.

- Initial pretraining learns view invariance with multiview Barlow loss.
- Acquisition learns class-specific affine modulations inside attention and
  MLP layers while the encoder stays fixed.
- Consolidation learns from unmodulated views and stopped, modulated outputs
  of the current encoder. Retained modulation banks stay fixed.
- Optional state invariance compares with the frozen preceding session.
- Separate frozen linear and kNN readouts measure representation quality.

[TMCL.md](TMCL.md) contains the complete native construction, mathematical
objectives, settings, training/evaluation examples and recovery contracts.
The implementation follows the
[TMCL manuscript](https://arxiv.org/html/2505.14125v3), with explicit native DiT
and TensorFlow adaptations to the
[authors' implementation](https://github.com/Dendritic-Learning-Group/tmcl/tree/2cb306cc5cbe6d13a3dd4991998ee3e7c2948c8b).

Supported runtime: TensorFlow **2.20.0**, Keras **3.11.2**, float32, eager
single-device execution. Run the focused tests in a separate Python process:

```bash
python -m unittest discover -s semantic_consolidation/tests
```
