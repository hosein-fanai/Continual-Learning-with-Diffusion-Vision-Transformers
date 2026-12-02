"""Verify hybrid task-boundary growth and recovery on a small native DiT."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.recovery import load_task_checkpoint, save_task_checkpoint
from semantic_consolidation.experiment import HybridTMCL
from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper
from semantic_consolidation.tmcl_state import weight_digest
from semantic_consolidation.validation import make_phase_validation
from semantic_consolidation.weight_source import joint_loss_for_network


class HybridGrowthTests(unittest.TestCase):
    """Run the same handoff used when the ordinary learner expands the active head."""

    def test_ema_validation_can_differ_from_ordinary_raw_readout(self) -> None:
        """The semantic accuracy and noise probes use the selected EMA without changing public evaluation."""

        from common.learner import _predict_diffusion_classes


        self.addCleanup(tf.keras.backend.clear_session)
        wrapper = make_rgb_wrapper(num_classes=2, use_ema=True, test_network_name="raw")
        images = np.zeros((4, 4, 4, 3), dtype="uint8")
        labels = np.asarray([0, 0, 1, 1])
        with patch.object(wrapper.network, "predict_class", wraps=wrapper.network.predict_class) as raw, \
                patch.object(wrapper.ema_network, "predict_class", wraps=wrapper.ema_network.predict_class) as ema, \
                patch("semantic_consolidation.weight_source.joint_loss_for_network", wraps=joint_loss_for_network) as loss:
            measure = make_phase_validation(wrapper, images, labels, [[0, 1]], 4, network_name="ema", seed=41)
            self.assertEqual(measure()["network_name"], "ema")
            raw.assert_not_called()
            self.assertTrue(ema.called)
            loss.assert_called_once_with(wrapper, "ema")
            ema.reset_mock()
            _predict_diffusion_classes(wrapper, images, labels, 4, False)
            self.assertTrue(raw.called)
            ema.assert_not_called()

    def test_acquisition_retention_uses_only_old_images_and_their_output_columns(self) -> None:
        """A dominant new class loses its vote only for the old-digit acquisition endpoint."""

        self.addCleanup(tf.keras.backend.clear_session)
        wrapper = make_rgb_wrapper(num_classes=4)
        images = np.zeros((8, 4, 4, 3), dtype="uint8")
        labels = np.tile([0, 1, 2, 3], 2)

        def scores(model: tf.keras.Model, batch_images: np.ndarray, batch_labels: np.ndarray, batch_size: int, 
                   network_name: str, verbose: bool = False) -> np.ndarray:
            """Give every old digit the right old-class score and a larger new-class score."""

            self.assertEqual(set(batch_labels), {1, 3})
            values = np.zeros((len(batch_labels), 4))
            values[np.arange(len(batch_labels)), batch_labels] = .3
            values[:, 2] = .7
            return values

        with patch("common.learner._predict_diffusion_classes_on_network", side_effect=scores):
            measure = make_phase_validation(wrapper, images, labels, [[3, 1]], 4, training_data=(images, labels), 
                                            class_order=[2, 3, 8, 7], seed=41)
            self.assertEqual(measure()["task_accuracies"], [0.])
            retention = measure(restrict_to_group_classes=True)
        self.assertEqual(retention["task_classes"], [[7, 3]])
        self.assertEqual(retention["class_accuracies"], {"7": 1., "3": 1.})
        self.assertEqual(retention["task_accuracies"], [1.])
        self.assertEqual(retention["training_subset_task_accuracies"], [1.])
        self.assertEqual(retention["training_subset_size"], 4)

    def test_two_tasks_restore_gates_si_and_expanded_ema_classifier(self) -> None:
        """A restored two-column EMA can resume its four-column session without changing raw weights."""

        self.addCleanup(tf.keras.backend.clear_session)
        groups = [[0, 1], [2, 3]]
        options = {"enabled": True, "settings": {
            "network_name": "ema", 
            "pretrain_epochs": 0, "acquisition_epochs": 0, "consolidation_epochs": 1, 
            "warmup_epochs": 0, "batch_size": 4, "augmentation_views": 2, 
            "projector_hidden": 8, "projector_dim": 6, "predictor_hidden": 8, "si_weight": .2
        }}
        images = np.random.default_rng(39).uniform(-.8, .8, (4, 4, 4, 3)).astype("float32")
        wrapper = make_rgb_wrapper(num_classes=None, use_ema=True, test_network_name="raw")
        source = HybridTMCL(wrapper, groups, options, seed=41)
        wrapper._check_new_labels(y=np.asarray(groups[0]), verbose=False)
        raw_before = weight_digest(wrapper.network.variables)
        ema_before = weight_digest(wrapper.ema_network.variables)
        source.run_session(0, images, np.repeat(groups[0], 2), preprocessed=True)
        self.assertIs(source.network, wrapper.ema_network)
        self.assertEqual(raw_before, weight_digest(wrapper.network.variables))
        self.assertNotEqual(ema_before, weight_digest(wrapper.ema_network.variables))
        state = source.checkpoint_state()
        self.assertEqual(state["vocabulary"], [0, 1])
        self.assertEqual(state["bank"]["classes"], [0, 1])
        old_gates = weight_digest(source.trainer.adapter.bank.variables_for(groups[0]))
        old_target = weight_digest(source.trainer.previous["adapter"].network.variables)
        with tempfile.TemporaryDirectory() as directory:
            path = save_task_checkpoint(
                directory, 0, state, {"raw": wrapper.network, "ema": source.network, **source.checkpoint_trackables()}, 
                class_order=[0, 1, 2, 3], task_groups=groups
            )
            target_wrapper = make_rgb_wrapper(num_classes=None, use_ema=True, test_network_name="raw")
            resumed = HybridTMCL(target_wrapper, groups, options, seed=41)
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                resumed.prepare_restore({**state, "vocabulary": [1, 0]})
            with self.assertRaisesRegex(ValueError, "SI target"):
                resumed.prepare_restore({**state, "has_previous": False})
            self.assertFalse(target_wrapper.seen_classes)
            saved = load_task_checkpoint(path).experiment_state
            resumed.prepare_restore(saved)
            load_task_checkpoint(path, trackables={
                "raw": target_wrapper.network, "ema": resumed.network, **resumed.checkpoint_trackables()
            })
            resumed.finish_restore(saved)
        self.assertEqual(weight_digest(resumed.network.variables), weight_digest(source.network.variables))
        self.assertEqual(weight_digest(resumed.trainer.previous["adapter"].network.variables), old_target)
        target_wrapper._check_new_labels(y=np.asarray(groups[1]), verbose=False)
        record = resumed.run_session(1, images, np.repeat(groups[1], 2), preprocessed=True)
        self.assertEqual(resumed.checkpoint_state()["vocabulary"], [0, 1, 2, 3])
        self.assertEqual(record["retained_classes"], [0, 1, 2, 3])
        self.assertEqual(weight_digest(resumed.trainer.adapter.bank.variables_for(groups[0])), old_gates)
        self.assertEqual(resumed.trainer.previous["adapter"].network.num_classes, 4)
