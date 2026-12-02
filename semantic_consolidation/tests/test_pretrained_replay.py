"""Authenticate standalone replay artifacts and preserve native sampling semantics."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import asdict
import gc
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import tensorflow as tf

from common.config import Config, save_config
from common.model_builder import get_model
from diffusion import DiffusionModel
from semantic_consolidation.generative_replay import PretrainedReplayGenerator


class PretrainedReplayTests(unittest.TestCase):
    """Cover dataset namespaces, fixed native columns and resettable frozen generation."""

    def tearDown(self) -> None:
        """Release independent models without resetting a live notebook kernel."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")
        gc.collect()

    def make_config(self, root: Path) -> Config:
        """Declare a small fixed-width RGB diffusion wrapper and relative artifact."""

        return Config(
            dataset={"name": "cifar10", "preprocess": None, "onehot_labels": False}, 
            model={
                "name": "diffusion_transformer", "wrapper_name": "diffusion_model", 
                "weights_path": "generator.weights.h5", "show_network_summary": False, 
                "kwargs": {
                    "image_size": 32, "channels": 3, "num_classes": 10, "use_cfg": True, 
                    "patch_size": 16, "dim": 4, "depth": 1, "mha_num_heads": 1, 
                    "vit_block_mlp_ratio": 1., "timesteps": 4, 
                    "compile_args": {"run_eagerly": True, "jit_compile": False}
                }, 
                "wrapper_kwargs": {
                    "use_ema": False, "test_network_name": "raw", "test_steps": 2, 
                    "test_eta": 0., "scheduler_name": "linear", "preprocess_type": "standardize"
                }
            }, 
            optimizer={"name": "sgd", "initial_learning_rate": .001, "schedule": "constant"}, 
            continually_learn={"class_order": None}, 
            training={"task": "generation", "seed": 61, "results_path": str(root), "verbose": 0}
        )

    def make_mock_wrapper(self, num_classes: int = 10) -> MagicMock:
        """Expose native wrapper contracts while keeping artifact-only tests inexpensive."""

        wrapper = MagicMock(spec=DiffusionModel)
        network = SimpleNamespace(dynamic_num_classes=False, use_cfg=True, channels=3, image_size=32, num_classes=num_classes)
        wrapper.network = network
        wrapper.get_network.return_value = network
        wrapper.test_network_name = "raw"
        wrapper.preprocess_type = "standardize"
        wrapper.swap_noise_image = False
        wrapper.use_cfg = True
        wrapper._map_classes.side_effect = lambda labels: labels

        def pixels(*args: object, **kwargs: object) -> tf.Tensor:
            """Encode each requested condition into its aligned raw image for inspection."""

            labels = np.asarray(kwargs["labels"])
            return tf.constant(np.broadcast_to(labels[:, None, None, None], (len(labels), 32, 32, 3)), dtype=tf.float32)

        wrapper.sample.side_effect = pixels
        return wrapper

    def test_exact_artifact_identity_relative_weights_and_class_mapping(self) -> None:
        """A paired YAML preserves dataset IDs as columns before the single native CFG offset."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            config.dataset.name = "CIFAR10"
            path = root / "generator.yaml"
            save_config(config, path)
            weights = root / "generator.weights.h5"
            weights.write_bytes(b"authenticated fixture; model loading is mocked")
            wrapper = self.make_mock_wrapper()
            with patch("common.model_builder.get_model", return_value=wrapper) as factory:
                generator = PretrainedReplayGenerator(path)
            passed = factory.call_args.args[0]
            self.assertEqual(passed.model.weights_path, str(weights.resolve()))
            self.assertEqual(generator.dataset_name, "cifar10")
            self.assertEqual(generator.identity["dataset_name"], "cifar10")
            self.assertEqual(generator.class_ids, list(range(10)))
            self.assertEqual(generator.identity["class_ids"], list(range(10)))
            self.assertEqual(generator.identity["class_to_column"], {str(label): label for label in range(10)})
            self.assertEqual(generator.image_shape, (32, 32, 3))
            self.assertFalse(wrapper.trainable)
            self.assertEqual(generator.identity["config"], json.loads(json.dumps(asdict(passed))))
            images = generator.sample(np.asarray([3, 2, 3]), batch_size=2, seed=71)
            np.testing.assert_array_equal(images[:, 0, 0, 0], [4., 3., 4.])
            self.assertEqual(wrapper.sample.call_count, 2)
            wrapper.reset_seed.assert_called_once_with(71)
            wrapper.sample.reset_mock()
            empty = generator.sample(np.asarray([], dtype="int64"), batch_size=2, seed=71)
            self.assertEqual(empty.shape, (0, 32, 32, 3))
            wrapper.sample.assert_not_called()
            weights.write_bytes(b"different authenticated fixture")
            with patch("common.model_builder.get_model", return_value=self.make_mock_wrapper()):
                changed = PretrainedReplayGenerator(path)
            self.assertNotEqual(generator.identity["weights_sha256"], changed.identity["weights_sha256"])

    def test_dynamic_or_ambiguous_vocabularies_and_undeclared_labels_fail(self) -> None:
        """An unavailable class cannot silently use another generator output column."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            path = root / "generator.yaml"
            (root / "generator.weights.h5").write_bytes(b"weights fixture")
            save_config(config, path)
            wrapper = self.make_mock_wrapper()
            wrapper.network.dynamic_num_classes = True
            with patch("common.model_builder.get_model", return_value=wrapper), self.assertRaisesRegex(ValueError, "fixed class"):
                PretrainedReplayGenerator(path)
            config.continually_learn.class_order = [2, 2, 3]
            save_config(config, path)
            with patch("common.model_builder.get_model", return_value=self.make_mock_wrapper()), \
                 self.assertRaisesRegex(ValueError, "class_order"):
                PretrainedReplayGenerator(path)
            config.continually_learn.class_order = None
            save_config(config, path)
            with patch("common.model_builder.get_model", return_value=self.make_mock_wrapper()):
                generator = PretrainedReplayGenerator(path)
            self.assertEqual(generator.class_ids, list(range(10)))
            with self.assertRaisesRegex(ValueError, "declared"):
                generator.sample(np.asarray([10]), batch_size=2, seed=71)
            generator.wrapper.sample.assert_not_called()
            generator.wrapper.reset_seed.assert_not_called()

    def test_source_schedule_cannot_reinterpret_fixed_generator_columns(self) -> None:
        """Permuted or partial class schedules cannot act as undeclared learned output mappings."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            path = root / "generator.yaml"
            (root / "generator.weights.h5").write_bytes(b"weights fixture")
            for order in ([2, 0, 3], [1, 0, *range(2, 10)], list(range(9))):
                config.continually_learn.class_order = order
                save_config(config, path)
                wrapper = self.make_mock_wrapper()
                with self.subTest(order=order), patch("common.model_builder.get_model", return_value=wrapper), \
                     self.assertRaisesRegex(ValueError, "class_order"):
                    PretrainedReplayGenerator(path)
                wrapper.sample.assert_not_called()
                wrapper.reset_seed.assert_not_called()
            config.continually_learn.class_order = list(range(10))
            save_config(config, path)
            with patch("common.model_builder.get_model", return_value=self.make_mock_wrapper()):
                generator = PretrainedReplayGenerator(path)
            self.assertEqual(generator.class_ids, list(range(10)))

    def test_sparse_dataset_availability_keeps_original_condition_columns(self) -> None:
        """Reordered dataset indices limit availability without renumbering the native vocabulary."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            config.dataset.indices = [2, 0, 3]
            path = root / "generator.yaml"
            (root / "generator.weights.h5").write_bytes(b"weights fixture")
            save_config(config, path)
            wrapper = self.make_mock_wrapper()
            with patch("common.model_builder.get_model", return_value=wrapper):
                generator = PretrainedReplayGenerator(path)
            self.assertEqual(generator.class_ids, [2, 0, 3])
            self.assertEqual(generator.identity["class_ids"], [2, 0, 3])
            self.assertEqual(generator.identity["class_to_column"], {"2": 2, "0": 0, "3": 3})
            images = generator.sample(np.asarray([3, 2, 3]), batch_size=2, seed=79)
            np.testing.assert_array_equal(images[:, 0, 0, 0], [4., 3., 4.])
            wrapper.sample.reset_mock()
            wrapper.reset_seed.reset_mock()
            with self.assertRaisesRegex(ValueError, "declared"):
                generator.sample(np.asarray([1]), batch_size=2, seed=79)
            wrapper.sample.assert_not_called()
            wrapper.reset_seed.assert_not_called()

    def test_fixed_width_must_cover_every_declared_available_dataset_label(self) -> None:
        """A narrow head is valid only when the declared dataset subset fits its original columns."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            config.model.kwargs["num_classes"] = 3
            path = root / "generator.yaml"
            (root / "generator.weights.h5").write_bytes(b"weights fixture")
            for indices in (None, [0, 3]):
                config.dataset.indices = indices
                save_config(config, path)
                wrapper = self.make_mock_wrapper(num_classes=3)
                with self.subTest(indices=indices), patch("common.model_builder.get_model", return_value=wrapper), \
                     self.assertRaises(ValueError):
                    PretrainedReplayGenerator(path)
                wrapper.sample.assert_not_called()
                wrapper.reset_seed.assert_not_called()
            config.dataset.indices = [2, 0]
            save_config(config, path)
            with patch("common.model_builder.get_model", return_value=self.make_mock_wrapper(num_classes=3)):
                generator = PretrainedReplayGenerator(path)
            self.assertEqual(generator.class_ids, [2, 0])
            images = generator.sample(np.asarray([2, 0]), batch_size=2, seed=83)
            np.testing.assert_array_equal(images[:, 0, 0, 0], [3., 1.])

    def test_real_fixed_dit_artifact_restores_weights_and_repeats_seeded_pools(self) -> None:
        """Two bounded native reverse steps are reproducible after independent restoration."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            path = root / "generator.yaml"
            weights = root / "generator.weights.h5"
            config.model.weights_path = None
            original = get_model(config)
            original.save_weights(str(weights))
            expected = [value.copy() for value in original.network.get_weights()]
            config.model.weights_path = weights.name
            save_config(config, path)
            first = PretrainedReplayGenerator(path)
            for actual, saved in zip(first.wrapper.network.get_weights(), expected):
                np.testing.assert_array_equal(actual, saved)
            labels = np.asarray([2, 3, 0], dtype="int64")
            quiet = io.StringIO()
            with redirect_stdout(quiet):
                first_pool = first.sample(labels, batch_size=2, seed=93)
            self.assertEqual(quiet.getvalue(), "")
            first.sample(labels, batch_size=2, seed=94)
            repeated = first.sample(labels, batch_size=2, seed=93)
            np.testing.assert_array_equal(repeated, first_pool)
            output = io.StringIO()
            with redirect_stdout(output):
                restored = PretrainedReplayGenerator(path, verbose=True)
                restored_pool = restored.sample(labels, batch_size=2, seed=93)
            progress = output.getvalue()
            self.assertIn("Restoring pretrained replay generator", progress)
            self.assertIn("Replay generation batch 1/2", progress)
            self.assertIn("Replay generation batch 2/2", progress)
            self.assertEqual(progress.count("Steps: 1/2"), 2)
            self.assertEqual(progress.count("Steps: 2/2"), 2)
            np.testing.assert_array_equal(restored_pool, first_pool)
            self.assertEqual(restored.identity, first.identity)
            self.assertEqual(first_pool.shape, (3, 32, 32, 3))
            self.assertTrue(np.isfinite(first_pool).all())
            for actual, saved in zip(first.wrapper.network.get_weights(), expected):
                np.testing.assert_array_equal(actual, saved)
