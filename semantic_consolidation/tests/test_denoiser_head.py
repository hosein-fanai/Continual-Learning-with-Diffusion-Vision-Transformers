"""Bounded native checks for consolidation-only denoiser-head optimization."""

from __future__ import annotations

from dataclasses import asdict, replace
import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from semantic_consolidation.tests.test_tmcl_adapter import make_wrapper
from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_phases import TMCLPhase


class DenoiserHeadTests(unittest.TestCase):
    """Exercise actual native gradients, phase ownership and completed-session recovery."""

    def setUp(self) -> None:
        """Create fixed tiny RGB cohorts and a two-update budget for each active phase."""

        self.policy = tf.keras.mixed_precision.global_policy().name
        tf.keras.mixed_precision.set_global_policy("float32")
        self.tf32 = tf.config.experimental.tensor_float_32_execution_enabled()
        tf.config.experimental.enable_tensor_float_32_execution(False)
        rng = np.random.default_rng(331)
        self.images = [rng.uniform(-.8, .8, (8, 4, 4, 3)).astype("float32") for _ in range(2)]
        self.labels = [np.tile(np.repeat([2 * index, 2 * index + 1], 2), 2).astype("int32")
                       for index in range(2)]
        self.settings = TMCLSettings(
            pretrain_epochs=1, acquisition_epochs=1, consolidation_epochs=1, 
            batch_size=4, learning_rate=.01, warmup_epochs=0, augmentation_views=2, 
            projector_hidden=8, projector_dim=6, predictor_hidden=8, 
            consolidation_joint_loss_weight=1., consolidation_train_denoiser_head=True, seed=337
        )
        self.folder = tempfile.TemporaryDirectory(prefix="tmcl_denoiser_head_")

    def tearDown(self) -> None:
        """Release only isolated test state and restore the caller's framework settings."""

        self.folder.cleanup()
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy(self.policy)
        tf.config.experimental.enable_tensor_float_32_execution(self.tf32)
        gc.collect()

    def _wrapper(self, scoped: bool = False) -> tf.keras.Model:
        """Use a real zero-initialized denoiser with primary noise supervision alone."""

        wrapper = make_wrapper({"channels": 3, "num_classes": 4}) if scoped else make_rgb_wrapper(num_classes=4)
        wrapper.noise_loss_coef = 1.
        wrapper.clf_loss_coef = 0.
        wrapper.barlow_loss_coef = 0.
        wrapper.train_noisified_min_timesteps = 0
        wrapper.train_noisified_max_timesteps = wrapper.timesteps
        return wrapper

    def _trainer(self, settings: TMCLSettings | None = None, scoped: bool = False) -> TMCLTrainer:
        """Keep model initialization and the complete class schedule identical across restores."""

        return TMCLTrainer(self._wrapper(scoped), [[0, 1], [2, 3]], settings or self.settings)

    def _run(self, trainer: TMCLTrainer, session: int) -> dict[str, object]:
        """Pass full current supervision separately from the four-row acquisition subset."""

        return trainer.run_session(
            self.images[session], self.images[session][:4], self.labels[session][:4], 
            joint_images=self.images[session], joint_labels=self.labels[session], verbose=0
        )

    def _noise_gradients(self, trainer: TMCLTrainer) -> tuple[list[object], list[object]]:
        """Differentiate only native noise error, independently of VI, MI and classification."""

        head = trainer.adapter.denoiser_head_variables
        head_ids = {id(variable) for variable in head}
        backbone = [variable for variable in trainer.adapter.backbone_variables if id(variable) not in head_ids]
        with tf.GradientTape() as tape:
            loss = trainer.adapter.wrapper.compute_joint_primary_losses(
                tf.convert_to_tensor(self.images[0]), tf.convert_to_tensor(self.labels[0]), 
                seed=347, training=False
            )["noise_loss"]
        gradients = tape.gradient(loss, backbone + head)
        return gradients[:len(backbone)], gradients[len(backbone):]

    def _gradient_norm(self, gradients: list[object]) -> float:
        """Measure actual connected gradient values while retaining the zero-gradient distinction."""

        dense = [tf.convert_to_tensor(gradient) for gradient in gradients if gradient is not None]
        self.assertTrue(dense)
        self.assertTrue(all(np.isfinite(gradient.numpy()).all() for gradient in dense))
        return float(tf.linalg.global_norm(dense).numpy())

    def _head_steps(self, trainer: TMCLTrainer) -> list[int]:
        """Inspect registered per-parameter clocks rather than the optimizer group's iteration."""

        optimizer = trainer.representation_optimizer
        return [int(optimizer._parameter_steps[optimizer._get_variable_index(variable)].numpy())
                for variable in trainer.adapter.denoiser_head_variables]

    def test_setting_is_boolean_and_requires_joint_all_backbone_consolidation(self) -> None:
        """Reject ambiguous flags and scientifically incompatible phase/scope combinations."""

        self.assertFalse(TMCLSettings().consolidation_train_denoiser_head)
        self.assertEqual(TMCLSettings(**asdict(self.settings)), self.settings)
        for value in ("true", "false", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                replace(self.settings, consolidation_train_denoiser_head=value)
        for options in (
            {"consolidation_joint_loss_weight": 0.}, {"consolidation_epochs": 0}, 
            {"backbone_scope": "classifier"}
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(self.settings, **options)

    def test_trainer_rejects_zero_noise_weight_or_frozen_native_head_before_fitting(self) -> None:
        """An enabled head must have both trainable native variables and a noise objective."""

        wrapper = self._wrapper()
        before = [variable.numpy().copy() for variable in wrapper.network.variables]
        wrapper.noise_loss_coef = 0.
        with self.assertRaisesRegex(ValueError, "noise_loss_coef"):
            TMCLTrainer(wrapper, [[0, 1], [2, 3]], self.settings)
        wrapper.noise_loss_coef = 1.
        wrapper.network.unpatchifier.trainable = False
        with self.assertRaisesRegex(ValueError, "unpatchifier"):
            TMCLTrainer(wrapper, [[0, 1], [2, 3]], self.settings)
        for expected, variable in zip(before, wrapper.network.variables):
            np.testing.assert_array_equal(variable.numpy(), expected)

    def test_learning_the_zero_head_opens_upstream_noise_gradients(self) -> None:
        """Zero output weights block upstream noise gradients until real consolidation learns the head."""

        settings = replace(self.settings, pretrain_epochs=0, acquisition_epochs=0, mi_weight=0.)
        trainer = self._trainer(settings)
        head = trainer.adapter.denoiser_head_variables
        self.assertTrue(head)
        dense = [layer for layer in trainer.adapter.network.unpatchifier.layers
                 if isinstance(layer, tf.keras.layers.Dense)]
        self.assertEqual(len(dense), 1)
        np.testing.assert_array_equal(dense[0].kernel.numpy(), np.zeros_like(dense[0].kernel.numpy()))
        backbone_gradient, head_gradient = self._noise_gradients(trainer)
        self.assertEqual(self._gradient_norm(backbone_gradient), 0.)
        self.assertGreater(self._gradient_norm(head_gradient), 0.)
        before = [variable.numpy().copy() for variable in head]
        record = self._run(trainer, 0)
        self.assertEqual(record["consolidation"]["updates"], 2)
        self.assertTrue(any(not np.array_equal(expected, variable.numpy()) for expected, variable in zip(before, head)))
        backbone_gradient, head_gradient = self._noise_gradients(trainer)
        self.assertGreater(self._gradient_norm(backbone_gradient), 0.)
        self.assertGreater(self._gradient_norm(head_gradient), 0.)
        self.assertEqual(self._head_steps(trainer), [2] * len(head))

    def test_default_policy_keeps_feature_route_denoiser_exact(self) -> None:
        """The default still leaves an unused prediction head frozen despite enabled joint noise loss."""

        settings = replace(
            self.settings, pretrain_epochs=0, acquisition_epochs=0, mi_weight=0., 
            consolidation_train_denoiser_head=False
        )
        trainer = self._trainer(settings)
        head = trainer.adapter.denoiser_head_variables
        before = [variable.numpy().copy() for variable in head]
        self._run(trainer, 0)
        for expected, variable in zip(before, head):
            np.testing.assert_array_equal(variable.numpy(), expected)
        self.assertTrue({id(variable) for variable in head}.isdisjoint(
            id(variable) for variable in trainer.adapter.backbone_variables
        ))

    def test_selected_encoder_and_head_change_only_in_their_declared_phases(self) -> None:
        """Pretraining/acquisition leave the head exact and consolidation preserves every other frozen tensor."""

        settings = replace(self.settings, trainable_blocks={"encoder": [1]}, modulation_blocks={"encoder": [1]})
        trainer = self._trainer(settings, scoped=True)
        head = trainer.adapter.denoiser_head_variables
        selected = trainer.adapter.backbone_variables
        head_ids = {id(variable) for variable in head}
        self.assertTrue(head_ids.isdisjoint(id(variable) for variable in selected))
        self.assertTrue(head_ids.issubset(id(variable) for variable in trainer.adapter.frozen_backbone_variables))
        frozen = [variable for variable in trainer.adapter.frozen_backbone_variables if id(variable) not in head_ids]
        before_frozen = [variable.numpy().copy() for variable in frozen]
        flags = [(layer, layer.trainable) for layer in trainer.adapter.network._flatten_layers()]
        ordinary = trainer.adapter.wrapper.optimizer
        ordinary_before = [variable.numpy().copy() for variable in ordinary.variables]
        phases = []
        fit = trainer._fit

        def inspect_fit(phase: TMCLPhase, steps: int, epoch_steps: int, schedule_steps: int, 
                        schedule_offset: int, verbose: int | str) -> dict[str, object]:
            """Inspect actual phase updates without replacing optimization or the sampled objectives."""

            before_head = [variable.numpy().copy() for variable in head]
            before_selected = [variable.numpy().copy() for variable in selected]
            result = fit(phase, steps, epoch_steps, schedule_steps, schedule_offset, verbose=verbose)
            changed_head = any(not np.array_equal(value, variable.numpy()) for value, variable in zip(before_head, head))
            changed_selected = any(not np.array_equal(value, variable.numpy())
                                   for value, variable in zip(before_selected, selected))
            self.assertEqual(changed_head, phase.phase == "consolidation")
            self.assertEqual(changed_selected, phase.phase != "acquisition")
            self.assertEqual(self._head_steps(trainer), [2 if phase.phase == "consolidation" else 0] * len(head))
            for expected, variable in zip(before_frozen, frozen):
                np.testing.assert_array_equal(variable.numpy(), expected)
            phases.append(phase.phase)
            return result

        with patch.object(trainer, "_fit", side_effect=inspect_fit):
            self._run(trainer, 0)
        self.assertEqual(phases, ["pretrain", "acquisition", "consolidation"])
        self.assertTrue(all(layer.trainable == flag for layer, flag in flags))
        self.assertIs(trainer.adapter.wrapper.optimizer, ordinary)
        for expected, variable in zip(ordinary_before, ordinary.variables):
            np.testing.assert_array_equal(variable.numpy(), expected)

    def test_noise_aggregation_preserves_default_ownership_and_opt_in_is_phase_specific(self) -> None:
        """A head already used by the classifier retains legacy ownership unless explicitly opted in."""

        wrapper = make_wrapper({"channels": 3, "num_classes": 4, "aggregate_from_noises": True})
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                settings = replace(self.settings, mi_weight=0., consolidation_train_denoiser_head=enabled)
                trainer = TMCLTrainer(wrapper, [[0, 1], [2, 3]], settings)
                head_ids = {id(variable) for variable in trainer.adapter.denoiser_head_variables}
                self.assertTrue(head_ids)
                self.assertTrue(head_ids.issubset(id(variable) for variable in trainer.adapter.backbone_variables))
                pretrain = TMCLPhase(trainer.adapter, self.images[0], None, [], settings, "pretrain", seed=353)
                consolidation = TMCLPhase(
                    trainer.adapter, self.images[0], None, [], settings, "consolidation", heads=pretrain.heads, 
                    joint_images=self.images[0], joint_labels=self.labels[0], 
                    joint_loss=wrapper.compute_joint_primary_losses, seed=359
                )
                pretrain_ids = {id(variable) for variable in pretrain._variables(None)}
                self.assertEqual(head_ids.isdisjoint(pretrain_ids), enabled)
                consolidation_ids = [id(variable) for variable in consolidation._variables(None)]
                self.assertTrue(head_ids.issubset(consolidation_ids))
                self.assertEqual(len(consolidation_ids), len(set(consolidation_ids)))

    def test_completed_session_restore_reproduces_head_backbone_and_parameter_clocks(self) -> None:
        """Restoration preserves delayed head moments and reproduces the next real session exactly."""

        settings = replace(self.settings, trainable_blocks={"encoder": [1]}, modulation_blocks={"encoder": [1]})
        uninterrupted = self._trainer(settings, scoped=True)
        self._run(uninterrupted, 0)
        checkpoint = uninterrupted.save(Path(self.folder.name) / "boundary")
        restored = self._trainer(settings, scoped=True)
        restored.restore(checkpoint)
        self.assertEqual(self._head_steps(restored), self._head_steps(uninterrupted))
        changed = self._trainer(replace(settings, consolidation_train_denoiser_head=False), scoped=True)
        with self.assertRaises(ValueError):
            changed.restore(checkpoint)
        expected = self._run(uninterrupted, 1)
        actual = self._run(restored, 1)
        self.assertEqual(expected["input_sha256"], actual["input_sha256"])
        self.assertEqual(expected["consolidation"]["trace"], actual["consolidation"]["trace"])
        self.assertEqual(self._head_steps(restored), [4] * len(restored.adapter.denoiser_head_variables))
        groups = [
            (uninterrupted.adapter.network.variables, restored.adapter.network.variables), 
            (uninterrupted.adapter.bank.variables_for(), restored.adapter.bank.variables_for()), 
            (uninterrupted.representation_optimizer.variables, restored.representation_optimizer.variables), 
            (uninterrupted.mi_optimizer.variables, restored.mi_optimizer.variables)
        ]
        for key in uninterrupted.heads:
            groups.append((uninterrupted.heads[key].variables, restored.heads[key].variables))
        for expected_variables, actual_variables in groups:
            self.assertEqual(len(actual_variables), len(expected_variables))
            for expected_variable, actual_variable in zip(expected_variables, actual_variables):
                np.testing.assert_array_equal(actual_variable.numpy(), expected_variable.numpy())


# Direct execution runs the same isolated cases as unittest discovery.
if __name__ == "__main__":
    unittest.main()
