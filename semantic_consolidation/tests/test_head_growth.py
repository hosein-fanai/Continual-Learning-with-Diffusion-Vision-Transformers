"""Verify semantic session state across native DiT class-vocabulary expansion."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_state import weight_digest


class TMCLHeadGrowthTests(unittest.TestCase):
    """Exercise growth, native class columns, optimizer state and recovery with a tiny DiT."""

    def setUp(self) -> None:
        """Create a two-task stream whose external digit IDs differ from native columns."""

        self.addCleanup(tf.keras.backend.clear_session)
        self.tasks = [[7, 3], [2, 8]]
        rng = np.random.default_rng(16)
        self.images = [rng.uniform(-1., 1., (4, 4, 4, 3)).astype("float32") for _ in self.tasks]
        self.settings = TMCLSettings(
            pretrain_epochs=0, acquisition_epochs=1, consolidation_epochs=1, warmup_epochs=0, 
            batch_size=4, augmentation_views=2, projector_hidden=8, projector_dim=6, predictor_hidden=8, 
            si_weight=.1, consolidation_joint_loss_weight=.1, reset_projectors=False, seed=71
        )

    def _trainer(self) -> TMCLTrainer:
        """Construct an empty native vocabulary with the same model and semantic seeds."""

        return TMCLTrainer(make_rgb_wrapper(num_classes=None), self.tasks, self.settings)

    def _run(self, trainer: TMCLTrainer, task: int) -> None:
        """Supply global digit IDs to both sparse acquisition and supervised consolidation."""

        images = self.images[task]
        labels = np.repeat(self.tasks[task], 2)
        trainer.run_session(images, images, labels, joint_images=images, joint_labels=labels)

    def test_existing_growth_rebinds_without_losing_state_and_resumes(self) -> None:
        """Old gates, output columns, SI targets and Adam state survive ordinary prior growth."""

        trainer = self._trainer()
        self._run(trainer, 0)
        self.assertEqual(trainer.vocabulary_state(), [3, 7])
        wrapper = trainer.adapter.wrapper
        heads = trainer.heads
        previous = trainer.previous
        bank = trainer.adapter.bank
        old_gate = bank.variables_for([7])[0]
        old_kernel = wrapper.network.classifier.layers[-1].kernel.numpy().copy()
        old_state = [variable.numpy().copy() for variable in trainer.representation_optimizer.variables]
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = trainer.save(Path(temporary) / "first")
            wrapper._check_new_labels(y=self.tasks[1], verbose=False)
            trainer.prepare_vocabulary(2)
            self.assertIs(trainer.adapter.network, wrapper.network)
            self.assertIs(trainer.previous, previous)
            self.assertEqual(previous["adapter"].network.num_classes, 2)
            self.assertIs(trainer.heads, heads)
            self.assertIs(trainer.adapter.bank.variables_for([7])[0], old_gate)
            np.testing.assert_array_equal(wrapper.network.classifier.layers[-1].kernel.numpy()[:, :2], old_kernel)
            for old, new in zip(old_state, trainer.representation_optimizer.variables, strict=True):
                slices = tuple(slice(0, length) for length in old.shape)
                np.testing.assert_array_equal(new.numpy()[slices], old)
                # Slots for newly introduced conditions have received no gradients.
                if new.shape != old.shape:
                    grown = new.numpy().copy()
                    grown[slices] = 0
                    self.assertFalse(np.any(grown))
            self._run(trainer, 1)
            # Start the independent resumed history after the uninterrupted run has finished consuming global RNG.
            restored = self._trainer()
            restored.restore(checkpoint)
            self.assertEqual(restored.vocabulary_state(), [3, 7])
            self.assertEqual(restored.previous["adapter"].network.num_classes, 2)
            self._run(restored, 1)
            self.assertEqual(trainer.vocabulary_state(), [3, 7, 2, 8])
            for key, owner in trainer._trackables().items():
                peer = restored._trackables()[key]
                for actual, expected in zip(owner.variables, peer.variables, strict=True):
                    np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    def test_selected_ema_is_updated_and_snapshotted_without_touching_raw(self) -> None:
        """A joint semantic phase differentiates the selected branch and persists both models."""

        wrapper = make_rgb_wrapper(num_classes=None, use_ema=True, test_network_name="ema")
        settings = replace(self.settings, network_name="ema")
        trainer = TMCLTrainer(wrapper, self.tasks, settings)
        trainer.prepare_vocabulary(1)
        raw_before = weight_digest(wrapper.network.variables)
        ema_before = weight_digest(wrapper.ema_network.variables)
        self._run(trainer, 0)
        self.assertIs(trainer.adapter.network, wrapper.ema_network)
        self.assertEqual(weight_digest(wrapper.network.variables), raw_before)
        self.assertNotEqual(weight_digest(wrapper.ema_network.variables), ema_before)
        self.assertIs(trainer._trackables()["other_network"], wrapper.network)
        np.testing.assert_array_equal(
            trainer.previous["adapter"].features(self.images[0]).numpy(), 
            trainer.adapter.features(self.images[0]).numpy()
        )

    def test_wrong_preexisting_column_mapping_fails_before_updates(self) -> None:
        """A shape-compatible head for different classes cannot silently enter the task."""

        trainer = self._trainer()
        trainer.adapter.wrapper._check_new_labels(y=[2, 3], verbose=False)
        with self.assertRaisesRegex(ValueError, "scheduled task columns"):
            self._run(trainer, 0)
        self.assertFalse(trainer.records)
        self.assertFalse(trainer.adapter.bank.classes)
