"""Bounded native TMCL session and checkpoint integration contracts.

Tiny RGB DiTs and fixed synthetic current-only cohorts exercise existing
Keras phase fits and task recovery; no CIFAR download or benchmark scoring occurs.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.recovery import load_task_checkpoint
from semantic_consolidation.tests.test_tmcl_adapter import make_wrapper
from semantic_consolidation.tests.test_tmcl_phases import make_rgb_wrapper
from semantic_consolidation.tmcl import TMCLTrainer
from semantic_consolidation.tmcl_config import TMCLSettings
from semantic_consolidation.tmcl_state import weight_digest
from semantic_consolidation.validation import PhaseEarlyStopping, make_phase_validation


class TMCLTrainerTests(unittest.TestCase):
    """Prove current-only phase budgets and strict completed-session restoration."""

    def setUp(self) -> None:
        """Create two disjoint current cohorts with much smaller labelled subsets."""

        self.policy = tf.keras.mixed_precision.global_policy().name
        tf.keras.mixed_precision.set_global_policy("float32")
        rng = np.random.default_rng(67)
        self.images = [rng.uniform(-0.8, 0.8, (8, 4, 4, 3)).astype("float32") for _ in range(2)]
        self.labels = [np.repeat([0, 1], 2).astype("int32"), np.repeat([2, 3], 2).astype("int32")]
        self.settings = TMCLSettings(
            pretrain_epochs=1, acquisition_epochs=1, consolidation_epochs=1, 
            batch_size=4, warmup_epochs=0, augmentation_views=2, 
            projector_hidden=8, projector_dim=6, predictor_hidden=8, seed=71
        )
        self.folder = tempfile.TemporaryDirectory(prefix="tmcl_session_test_")

    def tearDown(self) -> None:
        """Remove only this test's temporary checkpoint and restore framework state."""

        self.folder.cleanup()
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy(self.policy)

    def _trainer(self, settings: TMCLSettings | None = None, tensorboard_path: Path | None = None) -> TMCLTrainer:
        """Build the same fixed four-class native architecture and two-task schedule."""

        return TMCLTrainer(make_rgb_wrapper(num_classes=4), [[0, 1], [2, 3]], settings or self.settings, 
                           tensorboard_path=tensorboard_path)

    def _run(self, trainer: TMCLTrainer, session: int, 
             generated_images: np.ndarray | None = None, joint_images: np.ndarray | None = None, 
             joint_labels: np.ndarray | None = None, verbose: int | str = 0) -> dict[str, object]:
        """Supply only the active task's unlabelled images and four labelled rows."""

        return trainer.run_session(
            self.images[session], self.images[session][:4], self.labels[session], 
            generated_images=generated_images, joint_images=joint_images, joint_labels=joint_labels, verbose=verbose
        )

    def _assert_replay_rejected(self, trainer: TMCLTrainer, session: int, 
                               generated_images: np.ndarray | None) -> None:
        """Reject malformed replay before inference, fitting, or session-state mutation."""

        records = list(trainer.records)
        classes = trainer.adapter.bank.classes
        heads = trainer.heads
        with patch.object(trainer, "_fit", side_effect=AssertionError("Invalid replay reached fitting.")) as fit:
            with patch.object(trainer.adapter, "features", side_effect=AssertionError("Invalid replay reached inference.")) as features:
                with self.assertRaises(ValueError):
                    self._run(trainer, session, generated_images=generated_images)
                features.assert_not_called()
            fit.assert_not_called()
        self.assertFalse(trainer._in_progress)
        self.assertEqual(trainer.records, records)
        self.assertEqual(trainer.adapter.bank.classes, classes)
        self.assertIs(trainer.heads, heads)

    def test_classifier_checks_follow_semantic_epochs_and_stop_before_the_next_update(self) -> None:
        """Only completed representation epochs and the end of gate acquisition trigger a check."""

        trainer = self._trainer(replace(self.settings, pretrain_epochs=2, acquisition_epochs=2, consolidation_epochs=3))
        observed = []

        def measure(phase: str, epoch: int) -> None:
            """Record the checkpoint and stop the trial at its second consolidation epoch."""

            observed.append((phase, epoch))
            # A failing validation check should interrupt the ongoing semantic fit.
            if (phase, epoch) == ("consolidation", 2):
                raise RuntimeError("validation cutoff")

        trainer.phase_accuracy_callback = measure
        with self.assertRaisesRegex(RuntimeError, "validation cutoff"):
            self._run(trainer, 0)
        self.assertEqual(observed, [
            ("pretrain", 1), ("pretrain", 2), ("acquisition", 2), ("consolidation", 1), ("consolidation", 2)
        ])
        self.assertFalse(trainer.records)

    def test_phase_restoration_preserves_native_state_and_adam_clock(self) -> None:
        """Only trained states compete, independently of noise loss and later discarded updates."""

        trainer = self._trainer(replace(
            self.settings, pretrain_epochs=3, acquisition_epochs=2, consolidation_epochs=4, 
            early_stopping_patience=2, reset_projectors=False
        ))
        scores = iter([(.999, 1.), (.97, .9), (.99, 1.06), (.981, .1), 
                       (.99, 1.06), (.99, 1.20), (.985, .30), (.98, .8)])
        digests = []

        def state() -> str:
            """Hash every persistent network and optimizer tensor, including head running state."""

            variables = list(trainer.adapter.network.variables)
            for owner in [*trainer.heads.values(), trainer.representation_optimizer, trainer.mi_optimizer]:
                variables.extend(owner.variables)
            return weight_digest(variables)

        def measure() -> dict:
            """Remember the exact state at each scripted held-out score."""

            digests.append(state())
            accuracy, noise = next(scores)
            return {"accuracy": accuracy, "noise_loss": noise}

        trainer.phase_validation = measure
        horizons = []
        trainer.phase_accuracy_callback = lambda phase, epoch: horizons.append((phase, epoch))
        output = io.StringIO()
        with redirect_stdout(output):
            record = self._run(trainer, 0, verbose=2)
        self.assertEqual(horizons, [("pretrain", 2), ("acquisition", 2), ("consolidation", 1)])
        steps = record["steps_per_epoch"]
        pretrain, acquisition, consolidation = [record[key] for key in ("pretrain", "acquisition", "consolidation")]
        self.assertIn("Epoch 2/4", output.getvalue())
        self.assertNotIn("Epoch 4/4", output.getvalue())
        self.assertIn(f"{steps}/{steps}", output.getvalue())
        self.assertIn("val_accuracy", output.getvalue())
        self.assertIn("val_noise_loss", output.getvalue())
        self.assertEqual([len(phase["history"]["loss"]) for phase in (pretrain, acquisition, consolidation)], [3, 2, 3])
        self.assertEqual(consolidation["history"]["val_accuracy"], [.99, .985, .98])
        self.assertNotIn("val_accuracy", acquisition["history"])
        self.assertEqual(pretrain["updates"], 3 * steps)
        self.assertEqual(pretrain["early_stopping"]["best_epoch"], 2)
        self.assertEqual(pretrain["optimizer_total_updates"], 2 * steps)
        self.assertNotEqual(digests[0], digests[1])
        self.assertEqual(digests[2], digests[4])
        self.assertEqual(acquisition["updates"], 2 * steps)
        self.assertNotIn("early_stopping", acquisition)
        self.assertEqual(consolidation["learning_rate_offset"], 2 * steps)
        self.assertEqual(consolidation["updates"], 3 * steps)
        self.assertTrue(consolidation["early_stopping"]["stopped_early"])
        self.assertEqual(consolidation["early_stopping"]["best_epoch"], 1)
        self.assertEqual(consolidation["optimizer_total_updates"], 3 * steps)
        self.assertEqual(consolidation["retained_updates"], steps)
        self.assertEqual(len(digests), 8)
        self.assertEqual(state(), digests[5])

    def test_phase_restoration_checks_final_epoch_after_interval(self) -> None:
        """A sub-delta accuracy gain is retained on the last scheduled epoch."""

        scores = iter([{"accuracy": .999, "noise_loss": .5}, {"accuracy": .98, "noise_loss": .49}, 
                       {"accuracy": .9801, "noise_loss": 2.}])
        value = tf.Variable(0.)
        guard = PhaseEarlyStopping(lambda: next(scores), [value], 2, 6, 3, 2, .05)
        guard.on_train_begin()
        for epoch in range(3):
            value.assign(2. * (epoch + 1))
            logs = {}
            guard.on_epoch_end(epoch, logs)
            self.assertEqual("val_accuracy" in logs, epoch >= 1)
        value.assign(-1.)
        result = guard.restore()
        self.assertEqual([row["epoch"] for row in result["checks"]], [0, 2, 3, 3])
        self.assertEqual(result["best_epoch"], 3)
        self.assertFalse(result["stopped_early"])
        self.assertEqual(float(value.numpy()), 6.)

    def test_matched_validation_uses_seen_classes_and_preserves_rng(self) -> None:
        """A real native denoising probe is repeatable and leaves wrapper draws untouched."""

        model = make_rgb_wrapper(num_classes=4)
        images = np.random.default_rng(42).integers(256, size=(8, 4, 4, 3), dtype="uint8")
        labels = np.asarray([0, 0, 0, 1, 1, 2, 2, 3], dtype="int32")
        measure = make_phase_validation(model, images, labels, [[0, 1]], 4, training_data=(images, labels), class_order=[7, 3], seed=29)
        before = weight_digest([stream.state for stream in model._random_streams.values()])
        with patch.object(model, "compute_joint_primary_losses", wraps=model.compute_joint_primary_losses) as native:
            first = measure()
            self.assertEqual(first, measure())
        self.assertGreater(first["noise_loss"], 0.)
        self.assertEqual(first["training_subset_size"], 4)
        self.assertEqual(first["task_classes"], [[7, 3]])
        self.assertEqual(set(first["class_accuracies"]), {"7", "3"})
        self.assertEqual(set(first["training_subset_class_accuracies"]), {"7", "3"})
        self.assertEqual(native.call_count, 2)
        for call in native.call_args_list:
            np.testing.assert_array_equal(call.args[1], [0, 0, 1, 1])
            self.assertFalse(call.kwargs["training"])
        self.assertEqual(before, weight_digest([stream.state for stream in model._random_streams.values()]))

    def test_generated_replay_requires_explicit_boolean_and_valid_scope(self) -> None:
        """Configuration cannot silently turn strings into replay or choose unknown block scopes."""

        self.assertFalse(self.settings.consolidation_use_generated_replay)
        self.assertEqual(self.settings.consolidation_joint_loss_weight, 0.)
        self.assertEqual(self.settings.backbone_scope, "all")
        for value in ("false", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                replace(self.settings, consolidation_use_generated_replay=value)
        with self.assertRaisesRegex(ValueError, "backbone_scope"):
            replace(self.settings, backbone_scope="encoder")

    def test_block_selections_validate_structure_and_do_not_alias_input_lists(self) -> None:
        """Independent block controls reject ambiguous IDs and empty enabled objectives."""

        for name in ("modulation_blocks", "trainable_blocks"):
            for value in ({}, {"classifier": []}, {"unknown": [1]}, {"encoder": [0]}, {"encoder": [True]}, {"encoder": (1, 2)}):
                with self.subTest(value=value, name=name), self.assertRaises(ValueError):
                    replace(self.settings, **{name: value})
        selected = {"classifier": [1]}
        settings = replace(self.settings, trainable_blocks=selected)
        selected["classifier"].append(2)
        self.assertEqual(settings.trainable_blocks, {"classifier": [1]})
        self.assertEqual(replace(self.settings, mi_weight=0., modulation_blocks={}).modulation_blocks, {})

    def test_generated_replay_is_rejected_when_disabled_or_before_any_past_session(self) -> None:
        """Supplying replay cannot bypass the opt-in or mislabel first-session inputs."""

        generated = np.full((3, 4, 4, 3), 0.6, dtype="float32")
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                trainer = self._trainer(replace(self.settings, consolidation_use_generated_replay=enabled))
                self._assert_replay_rejected(trainer, 0, generated)
        trainer = self._trainer()
        with patch.object(trainer, "_fit", return_value={"updates": 0}):
            self._run(trainer, 0)
        self._assert_replay_rejected(trainer, 1, generated)

    def test_later_generated_replay_is_required_finite_aligned_and_nonempty(self) -> None:
        """All replay input failures are atomic even after a completed task boundary."""

        trainer = self._trainer(replace(self.settings, consolidation_use_generated_replay=True))
        with patch.object(trainer, "_fit", return_value={"updates": 0}):
            self._run(trainer, 0)
        invalid = [
            None, np.empty((0, 4, 4, 3), dtype="float32"), 
            np.zeros((4, 4, 3), dtype="float32"), np.zeros((3, 5, 4, 3), dtype="float32"), 
            np.zeros((3, 4, 4, 1), dtype="float32"), 
            np.full((3, 4, 4, 3), np.nan, dtype="float32"), 
            np.full((3, 4, 4, 3), np.inf, dtype="float32")
        ]
        for index, generated in enumerate(invalid):
            with self.subTest(case=index):
                self._assert_replay_rejected(trainer, 1, generated)

    def test_skipped_consolidation_neither_requires_nor_accepts_generated_images(self) -> None:
        """An acquisition-only ablation cannot claim to have consumed replay images."""

        settings = replace(
            self.settings, consolidation_use_generated_replay=True, pretrain_epochs=0, consolidation_epochs=0
        )
        trainer = self._trainer(settings)
        with patch.object(trainer, "_fit", return_value={"updates": 0}):
            self._run(trainer, 0)
        self._assert_replay_rejected(trainer, 1, np.full((3, 4, 4, 3), 0.6, dtype="float32"))
        with patch.object(trainer, "_fit", return_value={"updates": 0}):
            record = self._run(trainer, 1)
        self.assertFalse(record["image_replay"])
        self.assertEqual(record["generated_examples"], 0)
        self.assertEqual(record["consolidation_examples"], 0)

    def test_generated_images_enter_only_consolidation_without_extra_updates(self) -> None:
        """Actual phase fits see distinct supervised/current pools and one uniformly sampled replay pool."""

        trainer = self._trainer(replace(self.settings, consolidation_use_generated_replay=True))
        generated = np.full((40, 4, 4, 3), 0.6, dtype="float32")
        phases = []
        observed_generated = []
        fit = trainer._fit

        def inspect_fit(phase: object, steps: int, epoch_steps: int, schedule_steps: int, 
                        schedule_offset: int, verbose: int | str) -> dict[str, object]:
            """Observe phase pools and sampled rows while retaining the actual optimization path."""

            phases.append((phase.phase, phase.images.copy(), steps, epoch_steps))
            draw = phase._draw

            def inspect_draw() -> tuple[tf.Tensor, int | None, int]:
                """Count generated sentinel rows before any augmentation changes their pixels."""

                images, focus, positive_count = draw()
                count = int(np.sum(np.all(images.numpy() == generated[0], axis=(1, 2, 3))))
                observed_generated.append((phase.phase, count))
                return images, focus, positive_count

            with patch.object(phase, "_draw", side_effect=inspect_draw):
                return fit(phase, steps, epoch_steps, schedule_steps, schedule_offset, verbose=verbose)

        with patch.object(trainer, "_fit", side_effect=inspect_fit):
            first = self._run(trainer, 0)
            second = self._run(trainer, 1, generated_images=generated)
        self.assertEqual([phase[0] for phase in phases], [
            "pretrain", "acquisition", "consolidation", "acquisition", "consolidation"
        ])
        for index, expected in enumerate((
            self.images[0], self.images[0][:4], self.images[0], self.images[1][:4], 
            np.concatenate((self.images[1], generated), axis=0)
        )):
            np.testing.assert_array_equal(phases[index][1], expected)
            self.assertEqual(phases[index][2:], (2, 2))
        self.assertFalse(first["image_replay"])
        self.assertNotIn("generated", first["input_sha256"])
        self.assertTrue(second["image_replay"])
        self.assertEqual(second["generated_examples"], 40)
        self.assertEqual(second["consolidation_examples"], 48)
        self.assertEqual(second["steps_per_epoch"], 2)
        self.assertEqual(second["consolidation"]["updates"], 2)
        self.assertEqual(second["consolidation"]["example_draws"], 8)
        replay_draws = sum(count for phase, count in observed_generated if phase == "consolidation")
        self.assertGreater(replay_draws, 0)
        self.assertEqual(second["consolidation"]["generated_example_draws"], replay_draws)
        self.assertEqual(sum(count for phase, count in observed_generated if phase != "consolidation"), 0)
        self.assertEqual(sum(row["generated_examples"] for row in second["consolidation"]["trace"]), replay_draws)
        self.assertIn("generated", second["input_sha256"])

    def test_classifier_only_replay_and_si_resume_preserve_frozen_blocks_exactly(self) -> None:
        """Scoped real phases and recovery preserve the denoiser while updating selected classifier blocks."""

        settings = replace(
            self.settings, consolidation_use_generated_replay=True, backbone_scope="classifier", 
            modulation_blocks={"classifier": [1]}, trainable_blocks={"classifier": [1]}, si_weight=1., 
            consolidation_joint_loss_weight=0.1
        )

        def make_scoped_trainer(options: TMCLSettings) -> TMCLTrainer:
            """Use the same tiny genuine classifier-branch topology for every recovery candidate."""

            wrapper = make_wrapper({"channels": 3, "num_classes": 4})
            return TMCLTrainer(wrapper, [[0, 1], [2, 3]], options)

        trainer = make_scoped_trainer(settings)
        frozen = trainer.adapter.frozen_backbone_variables
        self.assertTrue(frozen)
        self.assertTrue(trainer.adapter.backbone_variables)
        before_frozen = [variable.numpy().copy() for variable in frozen]
        trainability = [(layer, layer.trainable) for layer in trainer.adapter.network._flatten_layers()]
        phases = []
        fit = trainer._fit

        def inspect_fit(phase: object, steps: int, epoch_steps: int, schedule_steps: int, 
                        schedule_offset: int, verbose: int | str) -> dict[str, object]:
            """Check frozen tensors after each actual phase, including acquisition and pretraining."""

            selected = trainer.adapter.backbone_variables
            before = [variable.numpy().copy() for variable in selected]
            result = fit(phase, steps, epoch_steps, schedule_steps, schedule_offset, verbose=verbose)
            for expected, variable in zip(before_frozen, frozen):
                np.testing.assert_array_equal(variable.numpy(), expected)
            changed = any(not np.array_equal(value, variable.numpy()) for value, variable in zip(before, selected))
            self.assertEqual(changed, phase.phase != "acquisition")
            phases.append(phase.phase)
            return result

        with patch.object(trainer, "_fit", side_effect=inspect_fit):
            self._run(trainer, 0, joint_images=self.images[0], joint_labels=np.tile(self.labels[0], 2))
        self.assertEqual(phases, ["pretrain", "acquisition", "consolidation"])
        self.assertEqual(trainer.previous["adapter"].backbone_scope, "classifier")
        checkpoint = trainer.save(Path(self.folder.name) / "scoped_generated")
        changed = make_scoped_trainer(replace(settings, consolidation_use_generated_replay=False))
        with self.assertRaises(ValueError):
            changed.restore(checkpoint)
        changed = make_scoped_trainer(replace(settings, backbone_scope="all"))
        with self.assertRaises(ValueError):
            changed.restore(checkpoint)
        changed = make_scoped_trainer(replace(settings, trainable_blocks={"classifier": [1], "encoder": [1]}, backbone_scope="all"))
        with self.assertRaises(ValueError):
            changed.restore(checkpoint)
        restored = make_scoped_trainer(settings)
        restored.restore(checkpoint)
        generated = np.full((5, 4, 4, 3), 0.6, dtype="float32")
        with patch.object(trainer, "_fit", side_effect=inspect_fit):
            expected = self._run(
                trainer, 1, generated_images=generated, joint_images=self.images[1], joint_labels=np.tile(self.labels[1], 2)
            )
        actual = self._run(
            restored, 1, generated_images=generated, joint_images=self.images[1], joint_labels=np.tile(self.labels[1], 2)
        )
        self.assertEqual(expected["input_sha256"], actual["input_sha256"])
        self.assertEqual(expected["consolidation"]["trace"], actual["consolidation"]["trace"])
        self.assertEqual(expected["consolidation"]["generated_example_draws"], actual["consolidation"]["generated_example_draws"])
        for before, after in zip(trainer.adapter.network.variables, restored.adapter.network.variables):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        for before, after in zip(trainer.adapter.bank.variables_for(), restored.adapter.bank.variables_for()):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        for attribute in ("representation_optimizer", "mi_optimizer", "si_optimizer"):
            for before, after in zip(getattr(trainer, attribute).variables, getattr(restored, attribute).variables):
                np.testing.assert_array_equal(after.numpy(), before.numpy())
        for expected_value, variable in zip(before_frozen, restored.adapter.frozen_backbone_variables):
            np.testing.assert_array_equal(variable.numpy(), expected_value)
        self.assertTrue(all(layer.trainable == flag for layer, flag in trainability))

    def test_joint_supervision_rejects_sparse_misaligned_or_future_label_pools_before_fit(self) -> None:
        """Joint supervision must contain every current row with aligned seen-class labels."""

        trainer = self._trainer(replace(self.settings, consolidation_joint_loss_weight=0.25))
        labels = np.tile(self.labels[0], 2)
        invalid = [
            (None, None), (self.images[0], None), (None, labels), 
            (self.images[0][:4], self.labels[0]), (self.images[0][::-1], labels), 
            (self.images[0], labels[:-1]), (self.images[0], labels.astype("float32")), 
            (self.images[0], np.full(8, 2, dtype="int32")), 
            (np.full_like(self.images[0], np.nan), labels)
        ]
        with patch.object(trainer, "_fit", side_effect=AssertionError("Invalid joint data reached fitting.")) as fit:
            with patch.object(trainer.adapter, "features", side_effect=AssertionError("Invalid joint data reached inference.")) as features:
                for index, (images, classes) in enumerate(invalid):
                    with self.subTest(case=index), self.assertRaises(ValueError):
                        self._run(trainer, 0, joint_images=images, joint_labels=classes)
                features.assert_not_called()
            fit.assert_not_called()
        self.assertFalse(trainer._in_progress)
        self.assertEqual(trainer.records, [])
        self.assertEqual(trainer.adapter.bank.classes, [])
        self.assertIsNone(trainer.heads)
        disabled = self._trainer()
        with self.assertRaisesRegex(ValueError, "nonzero"):
            self._run(disabled, 0, joint_images=self.images[0], joint_labels=labels)

    def test_joint_primary_losses_share_tmcl_updates_without_changing_ordinary_optimizer_or_heads(self) -> None:
        """Native noise and classification objectives contribute inside the sole consolidation update."""

        settings = replace(
            self.settings, pretrain_epochs=0, acquisition_epochs=0, mi_weight=0., consolidation_joint_loss_weight=0.25
        )
        trainer = self._trainer(settings)
        wrapper = trainer.adapter.wrapper
        ordinary_optimizer = wrapper.optimizer
        ordinary_before = [variable.numpy().copy() for variable in ordinary_optimizer.variables]
        frozen_heads = list(wrapper.network.classifier.variables) + list(wrapper.network.unpatchifier.variables)
        heads_before = [variable.numpy().copy() for variable in frozen_heads]
        record = self._run(trainer, 0, joint_images=self.images[0], joint_labels=np.tile(self.labels[0], 2))
        self.assertEqual(record["pretrain"]["updates"], 0)
        self.assertEqual(record["acquisition"]["updates"], 0)
        self.assertEqual(record["consolidation"]["updates"], 2)
        self.assertEqual(record["consolidation"]["joint_example_draws"], 8)
        self.assertEqual(int(trainer.representation_optimizer.iterations.numpy()), 2)
        self.assertEqual(int(trainer.mi_optimizer.iterations.numpy()), 0)
        self.assertTrue(record["joint_loss_enabled"])
        self.assertEqual(record["joint_examples"], 8)
        self.assertIn("joint", record["input_sha256"])
        self.assertIn("joint_labels", record["input_sha256"])
        for row in record["consolidation"]["trace"]:
            self.assertGreater(row["joint_noise_loss"], 0.)
            self.assertGreater(row["joint_classifier_loss"], 0.)
            self.assertAlmostEqual(row["loss"], settings.vi_weight * row["vi"] + 0.25 * row["joint_loss"], places=5)
        self.assertIs(wrapper.optimizer, ordinary_optimizer)
        for before, variable in zip(ordinary_before, ordinary_optimizer.variables):
            np.testing.assert_array_equal(variable.numpy(), before)
        for before, variable in zip(heads_before, frozen_heads):
            np.testing.assert_array_equal(variable.numpy(), before)
        checkpoint = trainer.save(Path(self.folder.name) / "joint_recipe")
        changed_wrapper = make_rgb_wrapper(num_classes=4)
        changed_wrapper.clf_loss_coef = tf.constant(.5, dtype=tf.float32)
        changed = TMCLTrainer(changed_wrapper, [[0, 1], [2, 3]], settings)
        with self.assertRaises(ValueError):
            changed.restore(checkpoint)
        self.assertFalse(changed._in_progress)
        self.assertEqual(changed.adapter.bank.classes, [])

    def test_joint_recipe_identity_rejects_native_math_changes_before_any_phase(self) -> None:
        """Coefficients, compiled losses, guidance and actual schedules cannot drift behind a sealed trainer."""

        settings = replace(self.settings, consolidation_joint_loss_weight=.25)
        trainer = self._trainer(settings)
        wrapper = trainer.adapter.wrapper
        changed_schedules = dict(wrapper.schedules)
        changed_schedules["sqrt_alpha_bar"] = wrapper.schedules["sqrt_alpha_bar"] * .9
        changes = [
            ("noise_loss_coef", tf.constant(.75, dtype=tf.float32)), 
            ("clf_loss_coef", tf.constant(.75, dtype=tf.float32)), ("barlow_loss_coef", .25), 
            ("train_cfg_scale", 2.), ("p_uncond", .37), 
            ("train_noisified_min_timesteps", 1), ("train_noisified_max_timesteps", 3), 
            ("loss", tf.keras.losses.Huber(delta=.7)), 
            ("scce_loss_fn", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)), 
            ("schedules", changed_schedules)
        ]
        for name, value in changes:
            previous = getattr(wrapper, name)
            with self.subTest(parameter=name):
                setattr(wrapper, name, value)
                changed = TMCLTrainer(wrapper, [[0, 1], [2, 3]], settings)
                self.assertNotEqual(changed.identity, trainer.identity)
                with patch.object(trainer, "_fit", side_effect=AssertionError("Changed recipe reached fitting.")) as fit:
                    with self.assertRaisesRegex(ValueError, "joint objective changed"):
                        self._run(trainer, 0, joint_images=self.images[0], joint_labels=np.tile(self.labels[0], 2))
                    fit.assert_not_called()
                self.assertFalse(trainer._in_progress)
                self.assertEqual(trainer.records, [])
                self.assertIsNone(trainer.heads)
                setattr(wrapper, name, previous)
        self.assertEqual(trainer._joint_recipe(), trainer._joint_identity)

    def _assert_rejected_before_fit(self, changes: dict[str, object]) -> None:
        """Allow settings or trainer preflight rejection, but forbid any training or mutation."""

        trainer = None
        before = []
        with patch.object(TMCLTrainer, "_fit", side_effect=AssertionError("Invalid recipe reached fitting.")) as fit:
            with self.assertRaises(ValueError):
                settings = replace(self.settings, **changes)
                trainer = self._trainer(settings)
                before = [variable.numpy().copy() for variable in trainer.adapter.network.variables]
                self._run(trainer, 0)
            fit.assert_not_called()
        # A trainer-level guard must be just as atomic as an earlier settings-level guard.
        if trainer is not None:
            self.assertFalse(trainer._in_progress)
            self.assertEqual(trainer.records, [])
            self.assertEqual(trainer.adapter.bank.classes, [])
            self.assertIsNone(trainer.heads)
            for value, variable in zip(before, trainer.adapter.network.variables):
                np.testing.assert_array_equal(variable.numpy(), value)

    def test_invalid_acquisition_batch_is_rejected_before_pretraining(self) -> None:
        """An undefined OPL batch cannot be discovered after a costly VI prefix."""

        self._assert_rejected_before_fit({"batch_size": 2})

    def test_si_without_any_representation_budget_is_rejected_before_acquisition(self) -> None:
        """A missing VI head must fail before gates are trained or a snapshot is attempted."""

        self._assert_rejected_before_fit({"pretrain_epochs": 0, "consolidation_epochs": 0, "si_weight": 1.})

    def test_si_without_consolidation_is_rejected_even_with_initial_vi(self) -> None:
        """An unused future SI teacher cannot silently turn into a pretraining-only recipe."""

        self._assert_rejected_before_fit({"consolidation_epochs": 0, "si_weight": 1.})

    def test_si_without_vi_is_rejected_before_delayed_projector_gradients(self) -> None:
        """Unsupported delayed VI-head clocks cannot reuse an already advanced backbone Adam step."""

        self._assert_rejected_before_fit({"pretrain_epochs": 0, "vi_weight": 0., "si_weight": 1.})

    def test_two_row_vi_only_batches_do_not_inherit_acquisition_restrictions(self) -> None:
        """Correlation-valid VI baselines remain available when no OPL phase executes."""

        settings = replace(self.settings, batch_size=2, mi_weight=0.)
        self.assertEqual(settings.budgets(8, first_session=True)["acquisition"], 0)

    def test_invalid_pnr_view_pairing_is_rejected_before_first_session(self) -> None:
        """Unsupported four-view PNR pairing cannot surface only after a previous target exists."""

        self._assert_rejected_before_fit({"si_weight": 1., "si_method": "pnr", "si_objective": "ghosh", "augmentation_views": 2})

    def test_disjoint_tasks_use_full_current_epoch_budgets(self) -> None:
        """No historical images are required to retain and use the first task's gates."""

        tensorboard = Path(self.folder.name) / "tensorboard"
        trainer = self._trainer(replace(self.settings, acquisition_epochs=2), tensorboard_path=tensorboard)
        self.assertFalse(tensorboard.exists())
        output = io.StringIO()
        with redirect_stdout(output):
            first = self._run(trainer, 0, verbose=True)
        for stage, epochs in [("Stage 1/3: Pre-training", 1), ("Stage 2/3: Modulation acquisition", 2), ("Stage 3/3: Consolidation", 1)]:
            self.assertEqual(output.getvalue().count(f"TMCL task 1/2 | {stage} | epochs={epochs} updates={2 * epochs}"), 1)
        self.assertIn("TMCL initialized class modulations for [0, 1]", output.getvalue())
        old = [variable.numpy().copy() for variable in trainer.adapter.bank.variables_for([0, 1])]
        quiet = io.StringIO()
        with redirect_stdout(quiet):
            second = self._run(trainer, 1, verbose=False)
        self.assertEqual(quiet.getvalue(), "")
        for record in (first, second):
            for phase in ("pretrain", "acquisition", "consolidation"):
                directory = tensorboard / f"task-{record['session']:04d}" / phase / "train"
                # A later session omits initial pretraining and its event directory.
                if not record[phase]["updates"]:
                    self.assertFalse(directory.parent.exists())
                    continue
                losses = {}
                for path in directory.glob("events.out.tfevents.*"):
                    for event in tf.compat.v1.train.summary_iterator(str(path)):
                        for value in event.summary.value:
                            # The event stores the same per-epoch mean as Keras history.
                            if value.tag.startswith("epoch_"):
                                losses.setdefault(value.tag, []).append((event.step, float(tf.make_ndarray(value.tensor))))
                for key in ("loss", "vi", "mi", "si", "opl"):
                    np.testing.assert_allclose(losses["epoch_" + key], list(enumerate(record[phase]["history"][key])))
        self.assertEqual(first["current_examples"], 8)
        self.assertEqual(first["labelled_examples"], 4)
        self.assertEqual(first["steps_per_epoch"], 2)
        self.assertEqual(first["pretrain"]["updates"], 2)
        self.assertEqual(second["pretrain"]["updates"], 0)
        for record in (first, second):
            self.assertEqual(record["acquisition"]["updates"], 4)
            self.assertEqual(record["consolidation"]["updates"], 2)
            self.assertEqual(record["consolidation"]["example_draws"], 8)
            self.assertFalse(record["image_replay"])
            self.assertTrue(all(record["invariants"].values()))
        self.assertEqual(second["retained_classes"], [0, 1, 2, 3])
        self.assertEqual(int(trainer.representation_optimizer.iterations.numpy()), 6)
        self.assertEqual(int(trainer.mi_optimizer.iterations.numpy()), 4)
        for before, variable in zip(old, trainer.adapter.bank.variables_for([0, 1])):
            np.testing.assert_array_equal(variable.numpy(), before)
        with self.assertRaisesRegex(RuntimeError, "unfinished schedule"):
            self._run(trainer, 1)

    def test_checkpoint_restores_features_and_exact_next_session(self) -> None:
        """A completed boundary reproduces the next seeded session without refitting task one."""

        uninterrupted = self._trainer()
        self._run(uninterrupted, 0)
        checkpoint = uninterrupted.save(Path(self.folder.name) / "reset_heads")
        expected = uninterrupted.adapter.features(tf.convert_to_tensor(self.images[0]), training=False).numpy()
        restored = self._trainer()
        restored.restore(checkpoint)
        actual = restored.adapter.features(tf.convert_to_tensor(self.images[0]), training=False).numpy()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(restored.records), 1)
        self.assertEqual(set(restored.heads), {"vi", "mi", "predictor"})
        for key in uninterrupted.heads:
            for before, after in zip(uninterrupted.heads[key].weights, restored.heads[key].weights):
                np.testing.assert_array_equal(after.numpy(), before.numpy())
        for attribute in ("representation_optimizer", "mi_optimizer"):
            for before, after in zip(getattr(uninterrupted, attribute).variables, getattr(restored, attribute).variables):
                np.testing.assert_array_equal(after.numpy(), before.numpy())
        self._run(uninterrupted, 1)
        self._run(restored, 1)
        for before, after in zip(uninterrupted.adapter.network.variables, restored.adapter.network.variables):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        for before, after in zip(uninterrupted.adapter.bank.variables_for(), restored.adapter.bank.variables_for()):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        for attribute in ("representation_optimizer", "mi_optimizer"):
            for before, after in zip(getattr(uninterrupted, attribute).variables, getattr(restored, attribute).variables):
                np.testing.assert_array_equal(after.numpy(), before.numpy())

    def test_no_reset_heads_round_trip_preserves_bn_and_projection_state(self) -> None:
        """The explicit no-reset ablation restores all three trained head models."""

        settings = replace(self.settings, reset_projectors=False)
        trainer = self._trainer(settings)
        self._run(trainer, 0)
        checkpoint = trainer.save(Path(self.folder.name) / "retained_heads")
        restored = self._trainer(settings)
        restored.restore(checkpoint)
        self.assertEqual(set(restored.heads), {"vi", "mi", "predictor"})
        for key in trainer.heads:
            for before, after in zip(trainer.heads[key].weights, restored.heads[key].weights):
                np.testing.assert_array_equal(after.numpy(), before.numpy())
        self.assertEqual(restored.records, trainer.records)

    def test_acquisition_only_checkpoint_restores_without_representation_heads(self) -> None:
        """Explicit acquisition-only ablations restore the bank without fabricating optimizer state."""

        settings = replace(self.settings, pretrain_epochs=0, consolidation_epochs=0)
        trainer = self._trainer(settings)
        record = self._run(trainer, 0)
        self.assertEqual(record["pretrain"]["updates"], 0)
        self.assertEqual(record["consolidation"]["updates"], 0)
        self.assertEqual(record["acquisition"]["updates"], 2)
        self.assertIsNone(trainer.heads)
        self.assertIsNone(trainer.representation_optimizer)
        checkpoint = trainer.save(Path(self.folder.name) / "acquisition_only")
        restored = self._trainer(settings)
        restored.restore(checkpoint)
        self.assertEqual(restored.records, trainer.records)
        self.assertIsNone(restored.heads)
        self.assertIsNone(restored.representation_optimizer)
        self.assertIsNone(restored.mi_optimizer)
        self.assertIsNone(restored.si_optimizer)
        for before, after in zip(trainer.adapter.network.variables, restored.adapter.network.variables):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        for before, after in zip(trainer.adapter.bank.variables_for(), restored.adapter.bank.variables_for()):
            np.testing.assert_array_equal(after.numpy(), before.numpy())
        second = self._run(restored, 1)
        self.assertEqual(second["retained_classes"], [0, 1, 2, 3])
        self.assertIsNone(restored.heads)

    def test_checkpoint_rejects_changed_settings_or_source_identity(self) -> None:
        """A matching architecture cannot legitimize a different scientific/source recipe."""

        trainer = self._trainer()
        self._run(trainer, 0)
        checkpoint = trainer.save(Path(self.folder.name) / "identity")
        changed_settings = self._trainer(replace(self.settings, mi_weight=0.5))
        with self.assertRaises(ValueError):
            changed_settings.restore(checkpoint)
        self.assertFalse(changed_settings._in_progress)
        self.assertEqual(changed_settings.adapter.bank.classes, [])
        changed_source = self._trainer()
        changed_source.identity = "deliberately_different_source_fingerprint"
        with self.assertRaises(ValueError):
            changed_source.restore(checkpoint)
        self.assertFalse(changed_source._in_progress)
        self.assertEqual(changed_source.adapter.bank.classes, [])

    def test_failed_trackable_restore_cannot_continue_with_partial_state(self) -> None:
        """A restore failure after bank mutation leaves the trainer unusable until replaced."""

        settings = replace(self.settings, pretrain_epochs=0, consolidation_epochs=0)
        trainer = self._trainer(settings)
        self._run(trainer, 0)
        checkpoint = trainer.save(Path(self.folder.name) / "restore_failure")
        restored = self._trainer(settings)

        def fail_trackable_stage(checkpoint_path: object, **kwargs: object) -> object:
            """Permit immutable manifest validation, then simulate strict runtime restore failure."""

            # The second loader call owns variable restoration after bank reconstruction.
            if "trackables" in kwargs:
                raise RuntimeError("Injected trackable restoration failure.")
            return load_task_checkpoint(checkpoint_path, **kwargs)

        with patch("semantic_consolidation.tmcl.load_task_checkpoint", side_effect=fail_trackable_stage):
            with self.assertRaisesRegex(RuntimeError, "Injected"):
                restored.restore(checkpoint)
        self.assertTrue(restored._in_progress)
        self.assertEqual(restored.records, [])
        self.assertEqual(restored.adapter.bank.classes, [0, 1])
        with patch.object(TMCLTrainer, "_fit") as fit:
            with self.assertRaises(RuntimeError):
                self._run(restored, 0)
            fit.assert_not_called()

    def test_si_snapshot_precedes_head_reset_and_restores_its_frozen_state(self) -> None:
        """The next session sees the previous trained VI state, not reset student heads."""

        settings = replace(self.settings, si_weight=1.)
        trainer = self._trainer(settings)
        self._run(trainer, 0)
        self.assertEqual(int(trainer.si_optimizer.iterations.numpy()), 0)
        self.assertFalse(trainer.previous["adapter"].network.trainable)
        self.assertFalse(trainer.previous["projector"].trainable)
        self.assertIsNot(trainer.previous["projector"], trainer.heads["vi"])
        self.assertTrue(any(not np.array_equal(old.numpy(), current.numpy())
                            for old, current in zip(trainer.previous["projector"].weights, trainer.heads["vi"].weights)))
        checkpoint = trainer.save(Path(self.folder.name) / "with_previous_state")
        restored = self._trainer(settings)
        restored.restore(checkpoint)
        for component in ("adapter", "projector"):
            first = trainer.previous[component]
            second = restored.previous[component]
            first_variables = first.network.variables if component == "adapter" else first.variables
            second_variables = second.network.variables if component == "adapter" else second.variables
            for before, after in zip(first_variables, second_variables):
                np.testing.assert_array_equal(after.numpy(), before.numpy())
        previous = restored.previous
        frozen_variables = previous["adapter"].network.variables + previous["projector"].variables
        frozen_before = [variable.numpy().copy() for variable in frozen_variables]
        record = self._run(restored, 1)
        self.assertEqual(int(restored.si_optimizer.iterations.numpy()), 2)
        self.assertTrue(all(np.isfinite(row["si"]) for row in record["consolidation"]["trace"]))
        self.assertTrue(any(row["si"] != 0. for row in record["consolidation"]["trace"]))
        self.assertIsNot(restored.previous["adapter"], previous["adapter"])
        for before, variable in zip(frozen_before, frozen_variables):
            np.testing.assert_array_equal(variable.numpy(), before)


# Direct invocation retains the repository's separate-process unittest entry point.
if __name__ == "__main__":
    unittest.main()
