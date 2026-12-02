"""Verify that the first-task joint best epoch owns matching semantic projector state."""

import unittest

import numpy as np
import tensorflow as tf

from semantic_consolidation.joint_pretraining import joint_pretraining
from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_state import weight_digest


class JointPretrainingBestEpochTests(unittest.TestCase):
    """Run a native fit whose ordinary early-stopping choice is deliberately deterministic."""

    def test_restores_selected_network_projector_and_projector_moments(self) -> None:
        """A lower second-epoch monitor score restores every first-epoch VI state variable."""

        model = make_rgb_wrapper()
        model.compile(optimizer="adam", loss="mse")
        settings = TMCLSettings(batch_size=4, warmup_epochs=0, augmentation_views=2, projector_hidden=8, projector_dim=8)
        trainer = TMCLTrainer(model, [[0, 1]], settings)
        images = np.random.default_rng(814).integers(0, 255, (4, 4, 4, 3), dtype=np.uint8)
        data = tf.data.Dataset.from_tensor_slices((images, [0, 1, 0, 1])).batch(4)

        def state() -> tuple[str, str, str]:
            """Record native weights, VI projector weights and independently owned Adam moments."""

            return (weight_digest(model.network.trainable_variables), weight_digest(trainer.heads["vi"].variables), 
                    weight_digest(trainer.representation_optimizer.variables))

        epochs = []

        def measure(epoch: int, logs: dict) -> None:
            """Save epoch digests before the real native callback evaluates its monitor."""

            epochs.append(state())
            logs["forced_score"] = 1. - epoch

        monitor = tf.keras.callbacks.LambdaCallback(on_epoch_end=measure)
        stopping = tf.keras.callbacks.EarlyStopping(monitor="forced_score", mode="max", patience=1, restore_best_weights=True)
        with joint_pretraining(model, trainer, .5):
            model.fit(x=data, epochs=3, callbacks=[monitor, stopping], verbose=0)
        self.assertEqual(len(epochs), 2)
        self.assertTrue(all(a != b for a, b in zip(*epochs)))
        self.assertEqual(state(), epochs[0])
