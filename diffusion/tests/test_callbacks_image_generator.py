"""Regression checks for image-generation callback output and cadence."""

import os

import diffusion.callbacks.image_generator as image_generator_module
from diffusion.callbacks.image_generator import ImageGenerator
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Test sampling cadence and output modes of :class:`ImageGenerator`.

    Args:
        None.

    Returns:
        dict[str, str]: A one-entry mapping after frequency validation, positional
        argument order, cadence, directory creation, sampling arguments,
        image/GIF paths, plotting flags, and hook returns pass.
    """

    import tempfile
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import numpy as np


    with tempfile.TemporaryDirectory() as validation_directory:
        absent_root = Path(validation_directory) / "must-not-exist"
        for invalid_frequency in (0, -1, True, False, 1.0, 1.5, "2", None, np.bool_(True)):
            try:
                ImageGenerator(frequency=invalid_frequency, results_path=absent_root)
            except ValueError as error:
                assert str(error) == "frequency must be a positive integer."
            # Invalid intervals must fail before they reserve a result directory.
            else:
                raise AssertionError("Invalid sampling frequencies must fail.")
            assert not absent_root.exists()

    positional_callback = ImageGenerator(False, True, False, None, None, 5, False, 13)
    assert positional_callback.add_null_label is False
    assert positional_callback.show_images is True
    assert positional_callback.save_gifs is False
    assert positional_callback.results_path is None
    assert positional_callback.verbose is False
    assert positional_callback.seed == 13
    assert positional_callback.frequency == 5

    interval_callback = ImageGenerator(frequency=np.int64(3))
    assert type(interval_callback.frequency) is int
    assert interval_callback.get_config()["frequency"] == 3
    # A skipped hook must not even require a bound model.
    assert interval_callback.on_epoch_end(0) is None
    assert interval_callback.on_epoch_end(1) is None

    for invalid_kwargs in (
        {"show_images": False, "save_gifs": False, "results_path": None}, 
        {"show_images": True, "save_gifs": True, "results_path": None}, 
        {"show_images": False, "save_gifs": True, "results_path": None} 
    ):
        try:
            ImageGenerator(**invalid_kwargs)
        except ValueError:
            pass
        # This invalid case should already have raised: Invalid output-mode combinations
        # must fail.
        else:
            raise AssertionError("Invalid output-mode combinations must fail.")
    for unsafe_tag in (
        "../escape", 
        "..\\escape", 
        "bad\0name", 
        "bad:name", 
        "bad*name", 
        "bad\nname", 
        "trailing."
    ):
        try:
            ImageGenerator(project_tag=unsafe_tag)
        except ValueError:
            pass
        # Project tags must not escape the callback's results root.
        else:
            raise AssertionError("Path-like project tags must fail.")
    display_callback = ImageGenerator(
        add_null_label=False, 
        show_images=True, 
        seed=13
    )
    display_pixels = np.full((1, 2, 2, 1), 127.5, dtype=np.float32)
    display_preprocess = Mock(side_effect=lambda pixels, mode: np.asarray(pixels) / 255.)
    display_sample = Mock(return_value=display_pixels)
    display_callback.set_model(SimpleNamespace(
        test_steps=4, 
        test_cfg_scale=1.5, 
        test_eta=0.25, 
        test_network_name="raw", 
        use_cfg=True, 
        sample=display_sample, 
        preprocess=display_preprocess
    ))
    with patch.object(image_generator_module, "plot_images") as plot_mock:
        assert display_callback.on_epoch_end(0, {"loss": 1.0}) is None
    display_sample.assert_called_once_with(
        network_name="raw", add_null_label=False, steps=4, scale=1.5, eta=0.25, 
        return_x_ts=False, return_x0s=False, verbose=True, seed=13
    )
    np.testing.assert_array_equal(plot_mock.call_args.args[0], display_pixels)
    assert plot_mock.call_args.kwargs == {"has_null_label": False, "value_range": (0, 255)}
    display_preprocess.assert_not_called()

    interval_sample = Mock(return_value=display_pixels)
    interval_callback.set_model(SimpleNamespace(
        test_steps=4, test_cfg_scale=1.5, test_eta=0.25, 
        test_network_name="raw", use_cfg=False, sample=interval_sample, 
        preprocess=display_preprocess
    ))
    with patch.object(image_generator_module, "plot_images") as interval_plot:
        # Starting partway through a fit retains the supplied absolute epoch schedule.
        for epoch, expected_count in ((3, 0), (4, 0), (5, 1), (6, 1), (7, 1), (8, 2)):
            interval_callback.on_epoch_end(epoch)
            assert interval_sample.call_count == interval_plot.call_count == expected_count

    with patch.object(image_generator_module, "plot_images") as default_plot:
        for epoch in (1, 2, 3):
            display_callback.on_epoch_end(epoch)
        assert display_sample.call_count == 4
        assert default_plot.call_count == 3

    with tempfile.TemporaryDirectory() as png_directory:
        png_callback = ImageGenerator(
            show_images=False, 
            save_gifs=False, 
            results_path=png_directory 
        )
        assert os.path.isdir(png_callback.results_path)

    with tempfile.TemporaryDirectory() as temporary_directory:
        saving_callback = ImageGenerator(
            show_images=False, 
            save_gifs=True, 
            results_path=temporary_directory, 
            project_tag="smoke" 
        )
        result_root = Path(saving_callback.results_path)
        assert result_root.parent == Path(temporary_directory)
        assert result_root.name.endswith(" smoke")
        assert (result_root / "images").is_dir()
        assert (result_root / "gifs").is_dir()
        saving_callback.set_artifact_prefix("task-2_classes-4-5")
        assert saving_callback.get_config() == {
            "frequency": 1, 
            "add_null_label": True, 
            "show_images": False, 
            "save_gifs": True, 
            "verbose": True, 
            "seed": None
        }
        for unsafe_prefix in (
            "../escape", 
            "..\\escape", 
            "bad\0name", 
            "bad:name", 
            "bad*name", 
            "bad\nname", 
            "trailing."
        ):
            try:
                saving_callback.set_artifact_prefix(unsafe_prefix)
            except ValueError:
                pass
            # Unsafe path fragments must never reach artifact path assembly.
            else:
                raise AssertionError("Path-like artifact prefixes must fail.")

        frames_one = [np.full_like(display_pixels, 63.75)]
        frames_two = [np.full_like(display_pixels, 255.)]
        save_sample = Mock(return_value=(display_pixels, frames_one, frames_two))
        saving_callback.set_model(SimpleNamespace(
            test_steps=3, 
            test_cfg_scale=2.0, 
            test_eta=0.125, 
            test_network_name="ema", 
            use_cfg=True, 
            sample=save_sample, 
            preprocess=display_preprocess
        ))
        with patch.object(
            image_generator_module, "create_gif"
        ) as gif_mock, patch.object(
            image_generator_module, "plot_images"
        ) as saved_plot_mock:
            assert saving_callback.on_epoch_end(1, None) is None
        save_sample.assert_called_once_with(
            network_name="ema", add_null_label=True, 
            steps=3, 
            scale=2.0, 
            eta=0.125, 
            return_x_ts=True, 
            return_x0s=True, 
            verbose=True, 
            seed=None
        )
        gif_args, gif_kwargs = gif_mock.call_args
        assert Path(gif_args[0]).name == (
            "task-2_classes-4-5_epoch-2_steps-3_scale-2.0_eta-0.1250.gif"
        )
        np.testing.assert_array_equal(gif_args[1][0], np.full_like(display_pixels, .25))
        np.testing.assert_array_equal(gif_args[2][0], np.ones_like(display_pixels))
        assert gif_kwargs == {"verbose": True}
        plot_args, plot_kwargs = saved_plot_mock.call_args
        np.testing.assert_array_equal(plot_args[0], display_pixels)
        assert plot_kwargs["value_range"] == (0, 255)
        assert plot_kwargs["show_images"] is False
        assert plot_kwargs["has_null_label"] is True
        assert Path(plot_kwargs["save_path"]).name == (
            "task-2_classes-4-5_epoch-2_steps-3_scale-2.0_eta-0.1250.png"
        )

        periodic_saving_callback = ImageGenerator(
            frequency=5, show_images=False, save_gifs=True, 
            results_path=temporary_directory
        )
        periodic_saving_callback.set_model(saving_callback.model)
        save_sample.reset_mock()
        with patch.object(image_generator_module, "create_gif") as periodic_gif, \
             patch.object(image_generator_module, "plot_images") as periodic_plot:
            expected_counts = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3]
            for epoch, expected_count in enumerate(expected_counts):
                logs = {"loss": 1.0}
                periodic_saving_callback.on_epoch_end(epoch, logs)
                assert logs == {"loss": 1.0}
                assert save_sample.call_count == expected_count
                assert periodic_plot.call_count == periodic_gif.call_count == expected_count
        assert [Path(call.args[0]).name for call in periodic_gif.call_args_list] == [
            f"epoch-{epoch}_steps-3_scale-2.0_eta-0.1250.gif" for epoch in (5, 10, 15)
        ]
        assert [Path(call.kwargs["save_path"]).name for call in periodic_plot.call_args_list] == [
            f"epoch-{epoch}_steps-3_scale-2.0_eta-0.1250.png" for epoch in (5, 10, 15)
        ]

        shown_saving_callback = ImageGenerator(
            show_images=True, 
            save_gifs=True, 
            results_path=temporary_directory, 
            verbose=False
        )
        shown_sample = Mock(return_value=(display_pixels, [], []))
        shown_saving_callback.set_model(SimpleNamespace(
            test_steps=1, 
            test_cfg_scale=1.0, 
            test_eta=0.0, 
            test_network_name="raw", 
            use_cfg=False, 
            sample=shown_sample, 
            preprocess=display_preprocess
        ))
        with patch.object(
            image_generator_module, "create_gif"
        ) as shown_gif_mock, patch.object(
            image_generator_module, "plot_images"
        ) as shown_plot_mock:
            shown_saving_callback.on_epoch_end(0)
        shown_sample.assert_called_once_with(
            network_name="raw", add_null_label=True, 
            steps=1, 
            scale=1.0, 
            eta=0.0, 
            return_x_ts=True, 
            return_x0s=True, 
            verbose=False, 
            seed=None
        )
        assert shown_gif_mock.call_count == 1
        assert shown_gif_mock.call_args.kwargs["verbose"] is False
        assert shown_plot_mock.call_args.kwargs["show_images"] is True
        assert shown_plot_mock.call_args.kwargs["has_null_label"] is False

    return {"ImageGenerator": "passed"}


class ImageGeneratorTests(DiffusionSelfTestCase):
    """Expose the preserved regression suite to unittest discovery."""

    def test_self_tests(self) -> None:
        """Require every original class result to report success."""

        self.assertEqual(run_self_tests(), {"ImageGenerator": "passed"})
