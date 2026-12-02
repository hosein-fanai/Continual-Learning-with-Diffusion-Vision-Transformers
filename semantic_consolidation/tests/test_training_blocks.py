"""Native denoising-only transformer selection independent of TMCL modulation sites."""

from __future__ import annotations

from dataclasses import replace
import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from semantic_consolidation.tests.test_tmcl_adapter import make_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_adapter import TMCLDiTAdapter
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_phases import TMCLPhase


class TrainingBlockSelectionTests(unittest.TestCase):
    """Keep classifier ancestry fixed while independently choosing native training owners."""

    def setUp(self) -> None:
        """Prepare tiny deterministic image cohorts without loading an external dataset."""

        self.policy = tf.keras.mixed_precision.global_policy().name
        tf.keras.mixed_precision.set_global_policy("float32")
        self.tf32 = tf.config.experimental.tensor_float_32_execution_enabled()
        tf.config.experimental.enable_tensor_float_32_execution(False)
        rng = np.random.default_rng(401)
        self.images = [rng.uniform(-.8, .8, (8, 4, 4, 3)).astype("float32") for _ in range(2)]
        self.labels = [np.tile(np.repeat([2 * index, 2 * index + 1], 2), 2).astype("int32")
                       for index in range(2)]
        self.settings = TMCLSettings(
            pretrain_epochs=1, acquisition_epochs=1, consolidation_epochs=1, 
            batch_size=4, learning_rate=.01, weight_decay=0., warmup_epochs=0, 
            augmentation_views=2, projector_hidden=8, projector_dim=6, predictor_hidden=8, 
            consolidation_joint_loss_weight=1., consolidation_train_denoiser_head=True, 
            modulation_blocks={"encoder": [1]}, trainable_blocks={"encoder": [2]}, seed=409
        )
        self.folder = tempfile.TemporaryDirectory(prefix="tmcl_training_blocks_")

    def tearDown(self) -> None:
        """Release isolated checkpoints and restore framework settings for the next test."""

        self.folder.cleanup()
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy(self.policy)
        tf.config.experimental.enable_tensor_float_32_execution(self.tf32)
        gc.collect()

    def _wrapper(self, overrides: dict[str, object] | None = None) -> tf.keras.Model:
        """Truncate clean classification at encoder one while keeping a depth-two denoiser."""

        options = {"channels": 3, "num_classes": 4, "feature_aggregation_ids_dict": {1: [1]}}
        options.update(overrides or {})
        wrapper = make_wrapper(options)
        wrapper.noise_loss_coef = 1.
        wrapper.clf_loss_coef = 0.
        wrapper.barlow_loss_coef = 0.
        wrapper.train_noisified_min_timesteps = 0
        wrapper.train_noisified_max_timesteps = wrapper.timesteps
        return wrapper

    def _trainer(self, settings: TMCLSettings | None = None) -> TMCLTrainer:
        """Include genuine dropout state so unexecuted and frozen block state are checked."""

        wrapper = self._wrapper({"vit_block_dropout_rate": .1, "vit_block_attention_dropout_rate": .1})
        return TMCLTrainer(wrapper, [[0, 1], [2, 3]], settings or self.settings)

    def _run(self, trainer: TMCLTrainer, session: int) -> dict[str, object]:
        """Supply aligned sparse acquisition rows and a separate full-current noise cohort."""

        return trainer.run_session(
            self.images[session], self.images[session][:4], self.labels[session][:4], 
            joint_images=self.images[session], joint_labels=self.labels[session], verbose=0
        )

    def _assert_values(self, variables: list[tf.Variable], expected: list[np.ndarray]) -> None:
        """Require exact tensor preservation, including nontrainable native state."""

        self.assertEqual(len(variables), len(expected))
        for variable, value in zip(variables, expected):
            np.testing.assert_array_equal(variable.numpy(), value)

    def _steps(self, trainer: TMCLTrainer, variables: list[tf.Variable]) -> list[int]:
        """Read each parameter's own Adam clock rather than infer it from group updates."""

        optimizer = trainer.representation_optimizer
        return [int(optimizer._parameter_steps[optimizer._get_variable_index(variable)].numpy())
                for variable in variables]

    def test_denoising_suffix_selection_keeps_modulations_and_readout_on_classifier_path(self) -> None:
        """Selecting an untraversed encoder block cannot add a gate or change frozen readout features."""

        wrapper = self._wrapper()
        self.assertEqual(wrapper.network.max_encoder_num, 1)
        default = TMCLDiTAdapter(wrapper)
        selected = TMCLDiTAdapter(wrapper, trainable_blocks={"encoder": [2]})
        suffix = wrapper.network.layers_dicts[1][wrapper.network.VTB]
        self.assertEqual(default.trainable_blocks, {"encoder": [1, 2], "classifier": [1]})
        self.assertEqual(selected.trainable_blocks, {"encoder": [2], "classifier": []})
        self.assertEqual(selected.modulation_blocks, {"encoder": [1], "classifier": [1]})
        self.assertEqual({id(variable) for variable in selected.backbone_variables}, 
                         {id(variable) for variable in suffix.trainable_variables})
        self.assertEqual(selected.bank.sites, default.bank.sites)
        self.assertEqual(selected.readout_spec(2)["layers"], default.readout_spec(2)["layers"])
        self.assertEqual([(item["branch"], item["stage"]) for item in selected.readout_spec(2)["layers"]], 
                         [("encoder", 1), ("classifier", 1)])
        np.testing.assert_array_equal(selected.features(self.images[0]).numpy(), default.features(self.images[0]).numpy())
        np.testing.assert_array_equal(selected.readout_features(self.images[0], 2).numpy(), 
                                      default.readout_features(self.images[0], 2).numpy())
        with self.assertRaises(ValueError):
            selected.readout_spec(3)
        with self.assertRaisesRegex(ValueError, "modulation_blocks"):
            TMCLDiTAdapter(wrapper, modulation_blocks={"encoder": [2]})

    def test_training_selection_preserves_native_stage_ids_and_rejects_nontransformer_stages(self) -> None:
        """Training depth counts native stage positions without renumbering missing transformer blocks."""

        wrapper = self._wrapper({"depth": 3, "vit_block_ids": [1, 3]})
        selected = TMCLDiTAdapter(wrapper, trainable_blocks={"encoder": [3]})
        third = wrapper.network.layers_dicts[2][wrapper.network.VTB]
        self.assertEqual(selected.trainable_blocks, {"encoder": [3], "classifier": []})
        self.assertEqual({id(variable) for variable in selected.backbone_variables}, 
                         {id(variable) for variable in third.trainable_variables})
        for mapping in ({"encoder": [0]}, {"encoder": [2]}, {"encoder": [4]}, 
                        {"encoder": [True]}, {"encoder": [3, 3]}, {"classifier": [2]}, {"unknown": [1]}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                TMCLDiTAdapter(wrapper, trainable_blocks=mapping)
        with self.assertRaisesRegex(ValueError, "modulation_blocks"):
            TMCLDiTAdapter(wrapper, modulation_blocks={"encoder": [3]})

    def test_classifier_scope_and_noise_aggregation_keep_their_distinct_eligibility(self) -> None:
        """Classifier scope excludes shared encoders while a noise classifier really traverses the suffix."""

        wrapper = self._wrapper()
        classifier = TMCLDiTAdapter(wrapper, backbone_scope="classifier")
        self.assertEqual(classifier.trainable_blocks, {"encoder": [], "classifier": [1]})
        self.assertEqual(classifier.modulation_blocks, {"encoder": [], "classifier": [1]})
        with self.assertRaisesRegex(ValueError, "classifier"):
            TMCLDiTAdapter(wrapper, backbone_scope="classifier", trainable_blocks={"encoder": [2]})
        noisy_wrapper = self._wrapper({"aggregate_from_noises": True})
        self.assertEqual(noisy_wrapper.network.max_encoder_num, 2)
        noisy = TMCLDiTAdapter(
            noisy_wrapper, modulation_blocks={"encoder": [2]}, trainable_blocks={"encoder": [2]}
        )
        self.assertEqual(noisy.modulation_blocks, {"encoder": [2], "classifier": []})
        self.assertEqual(noisy.trainable_blocks, {"encoder": [2], "classifier": []})

    def test_only_joint_consolidation_updates_suffix_and_head_and_restores_exactly(self) -> None:
        """Real noise gradients train the selected suffix, leaving clean features exact across resume."""

        trainer = self._trainer()
        suffix = trainer.adapter.network.layers_dicts[1][trainer.adapter.network.VTB]
        selected = trainer.adapter.backbone_variables
        head = trainer.adapter.denoiser_head_variables
        head_ids = {id(variable) for variable in head}
        suffix_before = [variable.numpy().copy() for variable in suffix.variables]
        head_before = [variable.numpy().copy() for variable in head]
        frozen = [variable for variable in trainer.adapter.frozen_backbone_variables if id(variable) not in head_ids]
        frozen_before = [variable.numpy().copy() for variable in frozen]
        readout_before = trainer.adapter.readout_features(self.images[0], 2).numpy()
        original_flags = [(layer, layer.trainable) for layer in trainer.adapter.network._flatten_layers()]
        phases = []
        fit = trainer._fit

        def inspect_fit(phase: TMCLPhase, steps: int, epoch_steps: int, schedule_steps: int, 
                        schedule_offset: int, verbose: int | str) -> dict[str, object]:
            """Observe genuine fitting and require omitted gradients to leave Adam clocks untouched."""

            before = [variable.numpy().copy() for variable in selected]
            result = fit(phase, steps, epoch_steps, schedule_steps, schedule_offset, verbose=verbose)
            # The clean feature path never traverses the selected suffix in these two phases.
            if phase.phase != "consolidation":
                self._assert_values(suffix.variables, suffix_before)
                self._assert_values(head, head_before)
                self.assertEqual(self._steps(trainer, selected + head), [0] * (len(selected) + len(head)))
            # Weight decay is zero, so these changes require a connected optimization objective.
            else:
                self.assertTrue(any(not np.array_equal(value, variable.numpy()) for value, variable in zip(before, selected)))
                self.assertTrue(any(not np.array_equal(value, variable.numpy()) for value, variable in zip(head_before, head)))
                self.assertEqual(self._steps(trainer, head), [2] * len(head))
            self._assert_values(frozen, frozen_before)
            np.testing.assert_array_equal(trainer.adapter.readout_features(self.images[0], 2).numpy(), readout_before)
            phases.append(phase.phase)
            return result

        with patch.object(trainer, "_fit", side_effect=inspect_fit):
            first = self._run(trainer, 0)
        self.assertEqual(phases, ["pretrain", "acquisition", "consolidation"])
        self.assertEqual(first["consolidation"]["joint_example_draws"], 8)
        self.assertTrue(all(layer.trainable == flag for layer, flag in original_flags))
        with tf.GradientTape() as tape:
            noise_loss = trainer.adapter.wrapper.compute_joint_primary_losses(
                tf.convert_to_tensor(self.images[0]), tf.convert_to_tensor(self.labels[0]), 
                seed=419, training=False
            )["noise_loss"]
        gradients = [tf.convert_to_tensor(value) for value in tape.gradient(noise_loss, selected) if value is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(np.isfinite(value.numpy()).all() for value in gradients))
        self.assertGreater(float(tf.linalg.global_norm(gradients).numpy()), 0.)
        checkpoint = trainer.save(Path(self.folder.name) / "suffix_boundary")
        restored = self._trainer()
        restored.restore(checkpoint)
        self.assertEqual(restored.adapter.trainable_blocks, {"encoder": [2], "classifier": []})
        self._assert_values(restored.adapter.network.variables, 
                            [variable.numpy().copy() for variable in trainer.adapter.network.variables])
        wrong = self._trainer(replace(self.settings, trainable_blocks={"encoder": [1]}))
        with self.assertRaises(ValueError):
            wrong.restore(checkpoint)
        expected = self._run(trainer, 1)
        actual = self._run(restored, 1)
        self.assertEqual(expected["consolidation"]["trace"], actual["consolidation"]["trace"])
        groups = [
            (trainer.adapter.network.variables, restored.adapter.network.variables), 
            (trainer.adapter.bank.variables_for(), restored.adapter.bank.variables_for()), 
            (trainer.representation_optimizer.variables, restored.representation_optimizer.variables), 
            (trainer.mi_optimizer.variables, restored.mi_optimizer.variables)
        ]
        for key in trainer.heads:
            groups.append((trainer.heads[key].variables, restored.heads[key].variables))
        for expected_variables, actual_variables in groups:
            self._assert_values(actual_variables, [variable.numpy().copy() for variable in expected_variables])
        np.testing.assert_array_equal(restored.adapter.readout_features(self.images[0], 2).numpy(), readout_before)


# Direct execution runs the same bounded cases as unittest discovery.
if __name__ == "__main__":
    unittest.main()
