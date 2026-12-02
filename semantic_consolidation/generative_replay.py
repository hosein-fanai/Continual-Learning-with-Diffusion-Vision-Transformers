"""Load a frozen native diffusion artifact for standalone consolidation replay."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np


def _file_sha256(path: Path) -> str:
    """Authenticate an entire configuration or weights artifact in bounded chunks.

    Read path in binary mode and return the hexadecimal SHA-256 digest.
    """

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PretrainedReplayGenerator:
    """Own an independent, frozen generator restored from a complete Config YAML.

    The YAML supplies ``model.weights_path``, dataset identity and native sampling
    options. Fixed generator columns use original zero-based dataset IDs; a
    continual task order cannot redefine them. ``dataset.indices`` limits the
    available classes without renumbering them. Relative weights resolve beside
    that YAML.
    Dynamic class-growth checkpoints require a different restoration protocol.
    Set ``verbose=True`` to print restoration, the model summary, each generated
    batch and its native reverse-diffusion steps.

    Construction uses the existing factory, which configures global runtime
    seeds. Construct this helper before the student, then configure the student
    runtime. Sampling resets only this generator's private streams, so a pool
    is reproducible from its labels, batch size and seed after task recovery.
    """

    def __init__(self, config_path: str | Path, verbose: bool = False) -> None:
        """Load exact wrapper weights and bind the artifact and class identities.

        config_path identifies a generation or joint-training YAML and its complete
        .weights.h5 wrapper artifact. Relative weights paths resolve beside the YAML.
        The default verbose=False suppresses restoration, model-summary and sampling
        messages. The generator samples from the YAML's evaluation branch, requires a
        fixed natural class-to-column map and returns RGB pixels. ValueError identifies
        an incompatible artifact, vocabulary or image transform. TypeError indicates
        that the factory returned a different model type.
        """

        from common.config import load_config, normalize_training_task
        from common.dataloader import get_dataset_spec
        from common.model_builder import get_model
        from diffusion import DiffusionModel


        path = Path(config_path).expanduser().resolve()
        self.verbose = verbose
        # Announce the artifact before hashing and restoring its weights.
        if verbose:
            print(f"Restoring pretrained replay generator from {path}", flush=True)
        config_digest = _file_sha256(path)
        config = load_config(path)
        dataset_name = str(config.dataset.name).lower()
        dataset_classes, _, _ = get_dataset_spec(dataset_name)
        selected = config.model.name or ("dit_classifier" if config.model.with_classifier else "diffusion_transformer")
        # A pretrained sampler must reconstruct one native diffusion wrapper, not a training bundle.
        if selected not in ("diffusion_transformer", "dit_classifier", "unet", "unet_classifier") \
        or normalize_training_task(config.training.task) not in ("generation", "joint"):
            raise ValueError("Pretrained TMCL replay requires a generation/joint DiT or U-Net Config.")
        # The artifact must be self-contained and cannot recursively launch another semantic experiment.
        if config.semantic_consolidation.enabled or config.continually_learn.specialist_teacher_descriptors:
            raise ValueError("A pretrained replay Config cannot enable semantic training or specialist teachers.")
        # An architecture-only recipe is not a pretrained generation artifact.
        if config.model.weights_path is None:
            raise ValueError("The pretrained generator Config must declare model.weights_path.")
        weights = Path(config.model.weights_path).expanduser()
        # Resolve a paired relative weight artifact against its declaring YAML.
        if not weights.is_absolute():
            weights = path.parent / weights
        weights = weights.resolve()
        # One complete native wrapper weights file defines the supported restoration boundary.
        if not weights.is_file() or not weights.name.endswith(".weights.h5"):
            raise ValueError("Pretrained TMCL replay requires an existing complete .weights.h5 wrapper artifact.")
        weights_digest = _file_sha256(weights)
        config.model.weights_path = str(weights)
        config.model.show_network_summary = verbose
        resolved = json.loads(json.dumps(asdict(config), allow_nan=False))
        # Preserve the original checkpoint identity regardless of console output.
        resolved["model"]["show_network_summary"] = False
        wrapper = get_model(config)
        # Sampling must use the existing native diffusion API rather than a classifier bundle.
        if not isinstance(wrapper, DiffusionModel):
            raise TypeError("The pretrained generator Config must load one native diffusion wrapper.")
        network = wrapper.get_network(wrapper.test_network_name)
        # Class labels must address stable trained columns, with no inferred growth or remapping.
        if network.dynamic_num_classes or wrapper.network.dynamic_num_classes or not network.use_cfg:
            raise ValueError("Pretrained TMCL replay requires a fixed class vocabulary with CFG conditioning.")
        # The semantic runner preprocesses generated RGB pixels through its student wrapper once.
        if network.channels != 3 or wrapper.preprocess_type not in ("standardize", "min-max") \
        or wrapper.swap_noise_image:
            raise ValueError("Pretrained TMCL replay requires native RGB diffusion with a pixel-scale output transform.")
        supplied = config.continually_learn.class_order
        columns = list(range(network.num_classes))
        # Ordinary fixed-vocabulary training preserves dataset IDs; task order is not a column mapping.
        if supplied is not None and (any(type(label) is not int for label in supplied) or list(supplied) != columns):
            raise ValueError("Pretrained generator class_order must be absent or the natural column order; remapped artifacts are unsupported.")
        classes = list(range(dataset_classes)) if config.dataset.indices is None else list(config.dataset.indices)
        # Dataset filtering retains original IDs, and untrained or absent columns cannot provide replay.
        if not set(classes).issubset(columns):
            raise ValueError("Pretrained generator columns must cover its declared dataset classes or dataset.indices without relabeling.")
        # Reject replacement while factory construction and restoration were in progress.
        if _file_sha256(path) != config_digest or _file_sha256(weights) != weights_digest:
            raise ValueError("Pretrained generator artifacts changed during restoration.")
        wrapper.trainable = False
        self.wrapper = wrapper
        self.dataset_name = dataset_name
        self.class_ids = classes
        self.image_shape = (int(network.image_size), int(network.image_size), int(network.channels))
        self._columns = {label: label for label in classes}
        self.identity = {
            "config_path": str(path), "config_sha256": config_digest, "config": resolved, 
            "weights_path": str(weights), "weights_sha256": weights_digest, 
            "class_ids": classes, "network_name": wrapper.test_network_name, 
            "dataset_name": dataset_name, "class_to_column": {str(label): column for label, column in self._columns.items()}, 
            "image_shape": list(self.image_shape)
        }

    def sample(self, labels: np.ndarray, batch_size: int, seed: int) -> np.ndarray:
        """Generate raw RGB rows for explicit external labels without training weights.

        Pass labels as a one-dimensional integer array of original dataset IDs.
        The caller selects and balances the previously seen classes. batch_size is
        the positive maximum number of rows sampled together. For a nonempty request,
        seed resets the generator's private draws before sampling. The result is
        float32 [N,H,W,3] in raw [0,255] coordinates in request order. Empty integer
        labels return an empty array of that geometry without consuming sampler state.
        Unknown IDs, invalid batch size or seed, and invalid pixels raise ValueError.
        """

        from common.learner import _sample_diffusion_replay


        labels = np.asarray(labels)
        # Exact aligned class IDs and chunk counts define the requested generated pool.
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) \
        or any(int(label) not in self._columns for label in labels):
            raise ValueError("Replay labels must be a vector of declared pretrained-generator class IDs.")
        # Fractional chunk sizes or implicit seed conversion change the declared generated pool.
        if type(batch_size) is not int or batch_size < 1 or type(seed) is not int:
            raise ValueError("Replay sampling requires a positive integer batch_size and an integer seed.")
        empty = np.empty((0, *self.image_shape), dtype="float32")
        # An empty old-class request consumes no sampler state or generator computation.
        if not len(labels):
            return empty
        columns = np.asarray([self._columns[int(label)] for label in labels], dtype="int64")
        # Seed overrides alone do not reset native sampling counters; explicit reset makes resumed pools exact.
        self.wrapper.reset_seed(seed)
        images = np.asarray(_sample_diffusion_replay(
            self.wrapper, columns, batch_size, empty, seed, verbose=self.verbose
        ), dtype="float32")
        # Generated rows enter the same raw-pixel preprocessing path as real training images.
        if images.shape != (len(labels), *self.image_shape) or not np.isfinite(images).all() \
        or np.any(images < 0.) or np.any(images > 255.):
            raise ValueError("Pretrained replay must return aligned finite raw RGB images in [0,255].")
        return images
