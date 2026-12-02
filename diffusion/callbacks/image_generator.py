"""Epoch-end diffusion sampling, image plotting, and denoising GIF output.

ImageGenerator samples the selected raw/EMA diffusion network at a configurable
epoch frequency, displays or saves image grids, and optionally saves denoising
trajectories as GIFs. Constructor output modes control immediate directory
creation; portable phase prefixes keep later task artifacts distinct.
"""

from tensorflow.keras import callbacks

import os

from datetime import datetime

from numbers import Integral
from typing import Any

from common.utils import plot_images, create_gif
from common.result_directory import reserve_result_directory


class ImageGenerator(callbacks.Callback):
    """Generate qualitative diffusion samples on selected training epochs.

    The callback expects a ``DiffusionModel``-compatible bound model exposing
    ``test_steps``, ``test_cfg_scale``, ``test_eta``, ``test_network_name``, and
    ``sample`` and ``preprocess``, plus ``use_cfg`` to identify null previews. Valid constructor
    combinations in the current implementation are:

    * display only: ``show_images=True``, ``save_gifs=False``, and
      ``results_path=None``;
    * save PNGs, with optional GIFs: a non-``None`` ``results_path``;
      ``show_images`` controls simultaneous display.

    A dated run directory is created immediately during construction when
    saving. GIF output additionally requires a result path. Sampling occurs
    after every ``frequency`` completed epochs, when ``epoch + 1`` is divisible
    by ``frequency``; skipped epochs do no sampling, plotting, or GIF work.
    The supplied Keras epoch index determines the schedule, including when
    resuming with ``initial_epoch``. There is no extra sample at training end.

    Args:
        add_null_label (bool): Whether a CFG model's null condition is included in
            the generated grid. Forwarded to ``sample`` with labels omitted, so
            the wrapper chooses observed dynamic or all fixed-width classes.
            Defaults to ``True``.
        show_images (bool): Whether ``plot_images`` displays the generated image grid.
            Defaults to ``True``.
        save_gifs (bool): Whether to request intermediate ``x_t`` and ``x_0`` frames
            and write a denoising GIF per selected epoch.
            Defaults to ``False``.
        results_path (str | os.PathLike[str] | None): Optional string or path-like base directory. A timestamped
            child containing ``images`` is created; ``gifs`` is added when GIF
            saving is enabled.
            Defaults to ``None``.
        project_tag (str | None): Optional text appended to the timestamped directory name.
            Defaults to ``None``.
        frequency (int): Positive integer interval between samples.
            Defaults to ``1`` (every epoch). For example, ``frequency=5`` samples
            after one-based epochs 5, 10, 15, and so on. Booleans and nonintegers
            are rejected.
        verbose (bool): Report the sampling epoch, reverse steps and saved GIF path.
            Defaults to ``True``.
        seed (int | None): Optional sampling seed reused at each epoch.
            Defaults to ``None``.
        **kwargs (Any): Arguments forwarded to ``tf.keras.callbacks.Callback``. The
            base callback normally requires no extra options.

    Inputs:
        Keras supplies a zero-based integer epoch and optional metric mapping;
        the bound diffusion wrapper supplies sampling configuration and images.

    Outputs:
        Callback hooks return ``None``. Observable outputs are displayed image
        grids and, when configured, PNG and GIF files.

    Attributes:
        results_path (str | os.PathLike | None): Resolved timestamped run directory, or
            None for display-only mode.
        seed (int | None): Current seed forwarded to each sampling call.
        base_seed (int | None): Original constructor seed retained for recovery fingerprints.
        artifact_prefix (str): Validated filename prefix, initially empty.
        frequency (int): Positive epoch interval, normalized to a Python integer.
    """

    def __init__(
        self, 
        add_null_label: bool = True, 
        show_images: bool = True, 
        save_gifs: bool = False, 
        results_path: str | os.PathLike[str] | None = None, 
        project_tag: str | None = None, 
        frequency: int = 1, 
        verbose: bool = True, 
        seed: int | None = None, 
        **kwargs: Any
    ) -> None:
        """Validate output mode and create the timestamped result directories.

        Args:
            add_null_label (bool): Include condition ID 0 for CFG models when
                generating the epoch grid.
                Defaults to ``True``.
            show_images (bool): Whether to display each generated image grid.
                Defaults to ``True``.
            save_gifs (bool): Whether to save intermediate denoising frames as
                a GIF for each selected epoch.
                Defaults to ``False``.
            results_path (str | os.PathLike[str] | None): Optional output base
                directory. A timestamped run directory is created beneath it.
                Defaults to ``None``, selecting display-only output and creating
                no directories; show_images must then be True and save_gifs False.
            project_tag (str | None): Optional stripped run-directory suffix.
                Defaults to ``None``, resolving to the empty string. No path
                separators, reserved filename characters, control characters or
                terminal period are accepted.
            frequency (int): Positive integer sampling interval. The first
                sample is generated after one-based epoch ``frequency``.
                Defaults to ``1`` (every epoch). Booleans and nonintegers are
                rejected before creating output directories.
            verbose (bool): Report the sampling epoch, reverse steps and saved GIF path.
                Defaults to ``True``.
            seed (int | None): Optional seed forwarded to model sampling.
                Defaults to ``None``.
                None is forwarded unchanged to model.sample, leaving seed resolution to the
                bound wrapper.
            **kwargs (Any): Options forwarded to the Keras callback base class.

        Returns:
            None: No value is returned.

        Raises:
            ValueError: If ``frequency`` is not a positive integer,
                ``project_tag`` is not a portable filename fragment, or the
                requested output mode cannot emit artifacts.
            OSError: Reserving the run directory or creating its image/GIF
                subdirectories fails, for example because the parent is unwritable.
            TypeError: Unsupported callback options are passed in kwargs.
        """

        super().__init__(**kwargs)

        # Reject invalid intervals before modulo arithmetic or filesystem writes.
        if isinstance(frequency, bool) or not isinstance(frequency, Integral) or frequency <= 0:
            raise ValueError("frequency must be a positive integer.")
        # Reject configurations that neither display nor save generated images.
        if not show_images and results_path is None:
            raise ValueError("The callback must show or save images.")
        # Require an output directory whenever GIF saving is enabled.
        if save_gifs and results_path is None:
            raise ValueError("save_gifs requires results_path.")

        # Treat an omitted project tag as empty; trim a supplied filename suffix.
        normalized_project_tag = "" if project_tag is None else project_tag.strip()
        invalid_filename_characters = frozenset('/\\<>:"|?*')

        # Keep the directory suffix portable and inside the requested root.
        if any(
            ord(character) < 32
            or character in invalid_filename_characters
            for character in normalized_project_tag
        ) or normalized_project_tag.endswith("."):
            raise ValueError(
                "project_tag must be a portable filename fragment."
            )

        self.add_null_label = add_null_label
        self.show_images = show_images
        self.save_gifs = save_gifs
        self.results_path = results_path
        self.frequency = int(frequency)
        self.verbose = verbose
        self.seed = seed
        self.base_seed = seed
        self.artifact_prefix = ""

        # Atomically reserve a distinct artifact directory for each new execution.
        if self.results_path is not None:
            self.results_path = str(reserve_result_directory(
                self.results_path, 
                normalized_project_tag, 
                timestamp=datetime.now()
            ))

            os.makedirs(
                os.path.join(self.results_path, "images"), 
                exist_ok=True
            )
            # Create the GIF subdirectory only for GIF-enabled runs.
            if save_gifs:
                os.makedirs(
                    os.path.join(self.results_path, "gifs"), 
                    exist_ok=True
                )

    def set_artifact_prefix(
        self, 
        prefix: str | None
    ) -> None:
        """Set a safe filename prefix for a later training phase or task.

        Args:
            prefix (str | None): Prefix without a trailing separator. ``None``
                or an empty string restores the ordinary epoch-only names.

        Returns:
            None: Subsequent PNG/GIF filenames are updated in place.

        Raises:
            ValueError: If ``prefix`` is not a portable filename fragment.
        """

        # Treat an omitted task prefix as empty; trim a supplied filename prefix.
        normalized = "" if prefix is None else prefix.strip()
        invalid_filename_characters = frozenset('/\\<>:"|?*')
        # Keep the artifact name portable and inside its callback-owned folder.
        if any(
            ord(character) < 32
            or character in invalid_filename_characters
            for character in normalized
        ) or normalized.endswith("."):
            raise ValueError("prefix must be a portable filename fragment.")

        # Append a separator only to a nonempty artifact prefix.
        self.artifact_prefix = normalized + "_" if normalized else ""

    def get_config(self) -> dict[str, object]:
        """Return behavior-defining callback options for recovery fingerprints.

        Returns:
            dict[str, object]: Sampling frequency, display/GIF options and the
            initial seed. Filesystem paths and mutable task prefixes are excluded.

        Raises:
            None: Reading the callback's stored scalar options does not sample,
                create files or modify the callback.
        """

        return {
            "add_null_label": self.add_null_label, 
            "show_images": self.show_images, 
            "save_gifs": self.save_gifs, 
            "frequency": self.frequency, 
            "verbose": self.verbose, 
            "seed": self.base_seed
        }

    def on_epoch_end(
        self, 
        epoch: int, 
        logs: dict[str, Any] | None = None
    ) -> None:
        """Sample and render artifacts when the epoch index is due.

        Args:
            epoch (int): Zero-based epoch index. Output filenames use
                ``epoch + 1``. Artifacts are generated only when this one-based
                epoch number is divisible by ``frequency``; all other calls
                return before accessing the model.
            logs (dict[str, Any] | None): Optional Keras epoch-log mapping. It
                is accepted for callback compatibility and is not read.
                Defaults to ``None``. No caller-owned log mapping is available in that case.

        Returns:
            None: ``model.sample`` returns images shaped
            ``[batch, height, width, channels]``. In GIF mode it must return
            ``(images, x_t_frames, x0_frames)`` in raw ``[0,255]`` coordinates.
            Images and frames use the bound wrapper's floating preprocessing
            dtype and are converted to ``[0,1]`` for plotting and GIFs.
            Sampling consumes that model's configured random stream when its
            seed contract is stochastic. Due epochs display figures and/or
            write files beneath the reserved run directory; logs are unchanged.

        Raises:
            AttributeError: The bound model does not provide the diffusion sampling,
                preprocessing and test-setting attributes used by this callback.
            ValueError: The model rejects sampling settings or GIF mode does not
                yield the expected three-item result.
            OSError: Writing the requested PNG or GIF artifact fails.
        """

        # Sample after each complete interval of one-based training epochs.
        if (epoch + 1) % self.frequency != 0:
            return

        # Associate the sampler's reverse-step output with its triggering epoch.
        if self.verbose:
            print(
                f"Generating epoch {epoch + 1} "
                f"images on {self.model.test_network_name}", 
                flush=True
            )
        
        sample_kwargs = {
            "network_name": self.model.test_network_name, 
            "add_null_label": self.add_null_label, 
            "steps": self.model.test_steps, 
            "scale": self.model.test_cfg_scale, 
            "eta": self.model.test_eta, 
            "return_x_ts": self.save_gifs, 
            "return_x0s": self.save_gifs, 
            "verbose": self.verbose, 
            "seed": self.seed
        }
        outputs = self.model.sample(**sample_kwargs)

        # Request intermediate denoising frames when a GIF will be written.
        if self.save_gifs:
            imgs, frames1, frames2 = outputs
            frames1 = [self.model.preprocess(frame, "min-max") for frame in frames1]
            frames2 = [self.model.preprocess(frame, "min-max") for frame in frames2]
            create_gif(
                os.path.join(
                    self.results_path, 
                    "gifs", 
                    f"{self.artifact_prefix}epoch-{epoch+1}_"
                        f"steps-{sample_kwargs['steps']}_"
                        f"scale-{sample_kwargs['scale']:.1f}_"
                        f"eta-{sample_kwargs['eta']:.4f}.gif"
                ), 
                frames1, 
                frames2, 
                verbose=self.verbose
            )
        # Sample only final images when no GIF frames are needed.
        else:
            imgs = outputs

        has_null_label = self.add_null_label and self.model.use_cfg

        # Save the image grid, optionally displaying it at the same time.
        if self.results_path is not None: 
            plot_images(
                imgs, 
                has_null_label=has_null_label, 
                show_images=self.show_images, 
                save_path=os.path.join(
                    self.results_path, 
                    "images", 
                    f"{self.artifact_prefix}epoch-{epoch+1}_"
                        f"steps-{sample_kwargs['steps']}_"
                        f"scale-{sample_kwargs['scale']:.1f}_"
                        f"eta-{sample_kwargs['eta']:.4f}.png"
                ), 
                value_range=(0, 255)
            )
        # Display the grid directly when no artifact directory is configured.
        else:
            plot_images(
                imgs, 
                has_null_label=has_null_label, 
                value_range=(0, 255)
            )


# Bind the default callback and prepare its artifact prefix without sampling.
if __name__ == "__main__":
    import tensorflow as tf

    from diffusion.models.transformer.diffusion_transformer import DiffusionTransformer
    from diffusion.models.wrapper.diffusion_model import DiffusionModel


    network = DiffusionTransformer()
    model = DiffusionModel(network)
    callback = ImageGenerator()

    callback.set_model(model)
    callback.on_train_begin()
    callback.set_artifact_prefix("example")
    images = tf.zeros((1, network.image_size, network.image_size, network.channels))
    timesteps = tf.zeros(tuple([1]), dtype=tf.int32)
    labels = tf.zeros(tuple([1]), dtype=tf.int32)
    output = network((images, timesteps, labels))
    callback.on_train_end()
    
    print({
        "output_shape": tuple(output.shape), 
        "artifact_prefix": callback.artifact_prefix, 
        "sampling_config": callback.get_config()
    })
    print("The default epoch-end hook samples after every completed epoch.")
