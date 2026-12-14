"""Verify standalone native classifier growth and the full-vocabulary frozen readout."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tensorflow as tf

from common.dataloader import load_cifar10
from common.learner import continually_learn
from common.tests.test_config_experiments_semantic import _pixels, _semantic_config
from diffusion.models.transformer.di_t_classifier import DiTClassifier
from diffusion.models.wrapper.diffusion_classifier import DiffusionClassifier
from semantic_consolidation import tmcl_evaluation
from semantic_consolidation.experiment import run_experiment


def _direct_options(root: Path) -> dict[str, object]:
    """Build the notebook's direct wrapper and a two-pair fixture with checkpoints under root."""

    config = _semantic_config("v1", root, "standalone")
    config.model.kwargs.pop("compile_args")
    config.model.wrapper_kwargs.update(noise_distil_loss_coef=0., clf_distil_loss_coef=0.)
    network = DiTClassifier(seed=953, **config.model.kwargs)
    wrapper = DiffusionClassifier(network=network, seed=953, **config.model.wrapper_kwargs)
    wrapper.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.), loss="mse")
    semantic = asdict(config.semantic_consolidation)
    semantic["labelled_fraction"] = 1.
    semantic["readout"].update(method="linear", epochs=1, batch_size=8)
    return {
        "class_num": 4, "class_order": [2, 0, 3, 1], "task_groups": [[2, 0], [3, 1]], "task_size": 2, 
        "load_dataset_fn": load_cifar10, "load_dataset_fn_kwargs": {"validation_ratio": .2, "seed": 953}, 
        "generative_model": wrapper, "use_generative_model_classifier": True, 
        "use_generative_replay": False, "use_distillation": False, "semantic_consolidation": semantic, 
        "checkpoint_dir": str(root / "checkpoints"), "experiment_phase": "development", 
        "batch_size": 4, "verbose": False, "seed": 953
    }


class StandaloneGrowthTests(unittest.TestCase):
    """Inspect the actual networks restored for successive frozen feature readouts."""

    def tearDown(self) -> None:
        """Release models created by the standalone run."""

        tf.keras.backend.clear_session()

    def test_direct_standalone_keeps_wrapper_and_reports_seen_validation_pairs(self) -> None:
        """Grow the supplied classifier while only the frozen linear probe sees all four labels."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = _direct_options(root)
            wrapper = options["generative_model"]
            observed = []

            def observe(task: int, accuracy: float) -> None:
                """Record the live classifier width alongside each task's validation mean."""

                observed.append((task, wrapper.network.num_classes, accuracy))

            with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels):
                result = continually_learn(return_details=True, on_task_accuracy=observe, **options)
            self.assertIs(result["generative_model"], wrapper)
            self.assertEqual(wrapper.seen_classes, {index: index for index in range(4)})
            self.assertEqual(int(wrapper.optimizer.iterations), 0)
            self.assertFalse(result["ordinary_joint_fitting_executed"])
            self.assertFalse(result["representation_image_replay"])
            self.assertFalse(result["official_test_evaluated"])
            self.assertEqual(result["task_classes"], options["task_groups"])
            self.assertEqual([s["new_classes"] for s in result["sessions"]], [[0, 1], [2, 3]])
            for session in result["sessions"]:
                self.assertEqual(session["labelled_examples"], session["current_examples"])
                self.assertGreater(session["acquisition"]["updates"], 0)
                self.assertGreater(session["consolidation"]["updates"], 0)
                self.assertFalse(session["joint_loss_enabled"])
            self.assertEqual(len(result["readouts"]), 2)
            for readout in result["readouts"]:
                self.assertEqual(readout["method"], "linear")
                self.assertEqual(readout["metrics"]["count"], 7)
            first, second = result["accuracy_matrix"]
            self.assertEqual([len(first), len(second)], [2, 2])
            expected = [first[0], sum(second) / 2]
            self.assertEqual(result["accuracies"], expected)
            self.assertEqual(observed, [(1, 2, expected[0]), (2, 4, expected[1])])
            self.assertEqual(len(result["checkpoint_paths"]), 2)
            for checkpoint in result["checkpoint_paths"]:
                self.assertEqual(Path(checkpoint).parent, root / "checkpoints")
                self.assertTrue((Path(checkpoint) / "COMMITTED").is_file())
            wrapper.save_weights(root / "model.weights.h5")
            self.assertGreater((root / "model.weights.h5").stat().st_size, 0)

    def test_direct_standalone_accuracy_only_and_unsupported_ordinary_objectives(self) -> None:
        """Reject ordinary replay or distillation and return just the requested prefix's scores."""

        with tempfile.TemporaryDirectory() as directory:
            options = _direct_options(Path(directory))
            options["semantic_consolidation"]["settings"].update(
                pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0
            )
            with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels):
                for flag in ("use_generative_replay", "use_distillation"):
                    with self.subTest(flag=flag), self.assertRaises(ValueError):
                        continually_learn(**{**options, flag: True})
                scores = continually_learn(max_tasks=1, return_details=False, **options)
            self.assertIsInstance(scores, list)
            self.assertEqual(len(scores), 1)
            self.assertTrue(0. <= scores[0] <= 1.)

    def test_legacy_scores_both_splits_with_one_readout_per_task(self) -> None:
        """Only validation is capped. Pruning observes validation while primary scores use test."""

        for method, cutoff in (("linear", 0.), ("knn", None)):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                options = _direct_options(Path(directory))
                options.update(experiment_phase="legacy", max_val_samples=5, min_task_average_accuracy=cutoff)
                semantic = options["semantic_consolidation"]
                semantic["settings"].update(pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0)
                semantic["readout"]["method"] = method
                observed = []
                with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
                patch.object(tmcl_evaluation, "train_model", wraps=tmcl_evaluation.train_model) as fit, \
                patch.object(tmcl_evaluation, "extract_frozen_features", wraps=tmcl_evaluation.extract_frozen_features) as features:
                    result = continually_learn(
                        on_task_accuracy=lambda task, score: observed.append((task, score)), return_details=True, 
                        **options
                    )

                self.assertTrue(result["official_test_evaluated"])
                self.assertEqual(len(result["readouts"]), 2)
                self.assertEqual(fit.call_count, 2 if method == "linear" else 0)
                # The CIFAR fixture has 25 training images, seven validation images and 16 test images.
                training_passes = [call for call in features.call_args_list if len(call.args[1]) == 25]
                # Linear training also caches the horizontally flipped variants.
                self.assertEqual(len(training_passes), 4 if method == "linear" else 2)
                saved = json.loads((Path(result["results_path"]) / "tmcl_results.json").read_text())
                for prefix, rows in (("", 16), ("validation_", 5)):
                    metrics = [probe[prefix + "metrics"] for probe in result["readouts"]]
                    self.assertEqual([entry["count"] for entry in metrics], [rows, rows])
                    matrix = [[group["accuracy"] for group in entry["tasks"]] for entry in metrics]
                    means = [matrix[0][0], sum(matrix[1]) / 2]
                    self.assertEqual(result[prefix + "accuracy_matrix"], matrix)
                    self.assertEqual(result[prefix + "accuracies"], means)
                    self.assertEqual(saved[prefix + "accuracy_matrix"], matrix)
                    self.assertEqual(saved[prefix + "accuracies"], means)
                key = "validation_accuracies" if cutoff is not None else "accuracies"
                self.assertEqual(observed, list(enumerate(result[key], 1)))

    def test_legacy_resume_requires_both_original_splits(self) -> None:
        """Recover the same pair of scores and reject changing or dropping the validation cohort."""

        with tempfile.TemporaryDirectory() as directory:
            config = _semantic_config("v1", Path(directory), "standalone")
            config.continually_learn.experiment_phase = "legacy"
            config.continually_learn.max_tasks = 1
            config.dataset.max_val_samples = 5
            config.semantic_consolidation.settings.update(pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0)
            with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels):
                result = continually_learn(config)
                config.continually_learn.resume_from = result["checkpoint_paths"][-1]
                resumed = continually_learn(config)
                for key in ("accuracy_matrix", "validation_accuracy_matrix", "accuracies", "validation_accuracies"):
                    self.assertEqual(resumed[key], result[key])
                for phase, limit in (("legacy", 6), ("final", 5)):
                    config.continually_learn.experiment_phase = phase
                    config.dataset.max_val_samples = limit
                    with self.assertRaisesRegex(ValueError, "resume changed"):
                        continually_learn(config)

    def test_standalone_single_split_modes_keep_their_evaluation_cohort(self) -> None:
        """Development keeps the validation cap and final evaluates the complete official test split."""

        for phase, rows in (("development", 5), ("final", 16)):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                config = _semantic_config("v1", Path(directory), "standalone")
                config.continually_learn.experiment_phase = phase
                config.continually_learn.max_tasks = 1
                config.dataset.max_val_samples = 5
                config.semantic_consolidation.settings.update(pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0)
                with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels):
                    result = run_experiment(config)["evaluations"]["tmcl"]
                self.assertEqual(result["official_test_evaluated"], phase == "final")
                self.assertEqual(result["readouts"][0]["metrics"]["count"], rows)
                self.assertNotIn("validation_metrics", result["readouts"][0])

    def test_capped_session_keeps_full_probe_vocabulary(self) -> None:
        """Stop after one task while evaluating a frozen classifier on both scheduled pairs."""

        with tempfile.TemporaryDirectory() as directory:
            config = _semantic_config("v1", Path(directory), "standalone")
            config.continually_learn.max_tasks = 1
            config.semantic_consolidation.settings.update(pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0)
            with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels):
                result = run_experiment(config)["evaluations"]["tmcl"]
            self.assertEqual(len(result["checkpoint_paths"]), 1)
            self.assertEqual([s["new_classes"] for s in result["sessions"]], [[0, 1]])
            self.assertEqual(result["task_classes"], [[2, 0], [3, 1]])
            self.assertEqual(len(result["accuracy_matrix"]), 1)
            self.assertEqual(len(result["accuracy_matrix"][0]), 2)
            self.assertEqual(result["accuracies"], [result["accuracy_matrix"][0][0]])
            metrics = result["readouts"][0]["metrics"]
            self.assertEqual(metrics["prediction_scope"], "all_declared_classes")
            self.assertEqual([task["classes"] for task in metrics["tasks"]], [[0, 1], [2, 3]])

    def test_checkpoints_restore_seen_class_heads_for_full_vocabulary_probes(self) -> None:
        """The saved two- and four-column native heads both feed a four-class frozen probe."""

        with tempfile.TemporaryDirectory() as directory:
            config = _semantic_config("v1", Path(directory), "standalone")
            config.model.wrapper_kwargs.update(use_ema=True, ema_decay=.99, test_network_name="ema")
            config.semantic_consolidation.settings.update(
                network_name="ema", pretrain_epochs=0, acquisition_epochs=0, consolidation_epochs=0
            )
            with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
            patch.object(tmcl_evaluation, "knn_evaluate", wraps=tmcl_evaluation.knn_evaluate) as probe:
                details = run_experiment(config)["evaluations"]["tmcl"]
            self.assertEqual(details["task_classes"], [[2, 0], [3, 1]])
            self.assertEqual(probe.call_count, 2)
            for call, width in zip(probe.call_args_list, (2, 4)):
                adapter = call.args[0]
                self.assertIs(adapter.network, adapter.wrapper.get_network("ema"))
                self.assertTrue(adapter.network.dynamic_num_classes)
                self.assertEqual(adapter.network.num_classes, width)
                self.assertEqual(adapter.wrapper.seen_classes, {index: index for index in range(width)})
                self.assertEqual(call.args[5], [0, 1, 2, 3])
                self.assertEqual(call.kwargs["task_classes"], [[0, 1], [2, 3]])
