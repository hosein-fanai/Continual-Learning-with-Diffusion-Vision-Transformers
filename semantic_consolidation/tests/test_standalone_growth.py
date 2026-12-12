"""Verify standalone native classifier growth and the full-vocabulary frozen readout."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tensorflow as tf

from common.tests.test_config_experiments_semantic import _pixels, _semantic_config
from semantic_consolidation import tmcl_evaluation
from semantic_consolidation.experiment import run_experiment


class StandaloneGrowthTests(unittest.TestCase):
    """Inspect the actual networks restored for successive frozen feature readouts."""

    def tearDown(self) -> None:
        """Release models created by the standalone run."""

        tf.keras.backend.clear_session()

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
