"""Keep continual V1 scoring aligned with its configured classifier test view.

Run in an authorized remote TensorFlow environment, separately from notebook kernels.
"""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf

from common.learner import _ordinary_accuracy_row, _predict_diffusion_classes, _reset_task_random_streams, _task_readout_modes, continually_learn
from common.tests.test_clean_classifier_training import CleanClassifierTrainingTests
from common.tests.test_continual_combination_matrix import image_cohorts


class ContinualClassifierEvaluationInputTests(TestCase):
    """Score only supplied evaluation rows through the intended clean/noisy route."""

    setUp = CleanClassifierTrainingTests.setUp
    tearDown = CleanClassifierTrainingTests.tearDown
    make_network = CleanClassifierTrainingTests.make_network
    make_wrapper = CleanClassifierTrainingTests.make_wrapper

    def test_independent_task_readouts_preserve_selected_branches(self) -> None:
        """Only explicit task switches supersede the ordinary and ensemble branch defaults."""

        model = self.make_wrapper(use_ema=True, test_network_name="ema")
        flags = dict.fromkeys(("raw_single_pass", "ema_single_pass", "raw_ensemble", "ema_ensemble"))
        options = {"network_name": "raw"}
        ordinary, ensemble, modes = _task_readout_modes(model, True, True, options, flags)
        self.assertEqual((ordinary, ensemble), ("ema_single_pass", "raw_ensemble"))
        self.assertEqual(modes, ["ema_single_pass", "raw_ensemble"])
        for selected in flags:
            overrides = {mode: mode == selected for mode in flags}
            with self.subTest(selected=selected):
                self.assertEqual(_task_readout_modes(model, True, True, options, overrides)[2], [selected])
        self.assertEqual(_task_readout_modes(model, True, True, options, dict.fromkeys(flags, False))[2], [])
        self.assertEqual(_task_readout_modes(model, True, False, options, dict.fromkeys(flags, True))[2], list(flags))

    def test_raw_only_and_standalone_readouts(self) -> None:
        """A missing EMA cannot masquerade as an independently requested weight copy."""

        model = self.make_wrapper(use_ema=False, test_network_name="raw")
        flags = dict.fromkeys(("raw_single_pass", "ema_single_pass", "raw_ensemble", "ema_ensemble"))
        self.assertEqual(_task_readout_modes(model, True, True, {"network_name": "ema"}, flags)[2], 
                         ["raw_single_pass", "raw_ensemble"])
        self.assertEqual(_task_readout_modes(None, False, False, {}, flags)[2], ["raw_single_pass"])
        with self.assertRaisesRegex(ValueError, "EMA network"):
            _task_readout_modes(model, True, False, {}, {**flags, "ema_single_pass": True})
        with self.assertRaisesRegex(ValueError, "DiffusionClassifier"):
            _task_readout_modes(None, False, False, {}, {**flags, "raw_ensemble": True})

    def test_external_stage_receives_requested_views_before_its_own_objective(self) -> None:
        """A stage owner can score independently and gets the live, per-split explicit diagnostics."""

        model = self.make_wrapper(network=self.make_network(num_classes=None, seed=811), test_network_name="raw")
        owner = Mock()
        owner.restore.return_value = 0
        owner.finish.return_value = {"objective": 0.125}
        with patch("common.trainer.train_model", return_value={"loss": [0.2]}), \
             patch("common.learner._ordinary_accuracy_row", wraps=_ordinary_accuracy_row) as ordinary, \
             patch("common.learner._ensemble_accuracy_row", side_effect=AssertionError("ensemble disabled")):
            result = continually_learn(
                class_num=4, class_order=[1, 0, 3, 2], task_size=2, max_tasks=1, load_dataset_fn=image_cohorts, generative_model=model, 
                use_generative_model_classifier=True, reinstantiate_optimizer=True, use_loaded_opt=True, 
                generative_model_kwargs={"train_num": 4}, use_generative_replay=False, accuracy_stage=owner, use_ensemble_accuracy=True, 
                evaluate_after_joint_training=True, evaluate_task_raw_single_pass=True, evaluate_task_raw_ensemble=False, 
                evaluate_task_ema_ensemble=False, batch_size=3, epochs=1, plot_results=False, 
                show_generated_images=False, show_network_summary=False, verbose=False, seed=811
            )
        self.assertEqual(result, {"objective": 0.125})
        self.assertEqual(ordinary.call_count, 2)
        student, images, labels, groups, _, resource = owner.finish.call_args.args
        self.assertIs(student, model)
        self.assertEqual(len(images), len(labels))
        self.assertEqual(groups, [[0, 1]])
        readouts = resource["accuracy_evaluations"]
        self.assertEqual(set(readouts), {"test", "validation"})
        self.assertEqual(set(readouts["validation"]), {"raw_single_pass"})
        self.assertEqual(readouts["test"], resource["stage_evaluations"]["joint"]["readouts"])

    def test_cap_zero_and_64_match_wrapper_classifier_inputs_without_label_leakage(self) -> None:
        """The HPO matrix receives the same selected classifier view as native tests."""

        for cap in (0, 64):
            with self.subTest(cap=cap):
                model = self.make_wrapper(
                    network=self.make_network(timesteps=1000), 
                    clf_train_noisy_input_type="noisy", clf_test_noisified_max_timesteps=cap
                )
                predictions = []

                def bounded_noising(images: tf.Tensor, **kwargs: object) -> tuple:
                    """Provide distinct, reproducible supported views for branch inspection."""

                    self.assertEqual(kwargs["min_timesteps"], 0)
                    self.assertEqual(kwargs["max_timesteps"], cap)
                    times = tf.fill([tf.shape(images)[0]], max(0, cap - 1))
                    return images + (0.25 if cap else 0.0), tf.zeros_like(images), times


                def record_prediction(inputs: tuple, **kwargs: object) -> tf.Tensor:
                    """Record classifier inputs and return normalized view-dependent scores."""

                    images, times, conditions = inputs
                    predictions.append((np.asarray(images), np.asarray(times), np.asarray(conditions)))
                    self.assertFalse(kwargs["training"])
                    means = tf.reduce_mean(images, axis=(1, 2, 3))
                    return tf.nn.softmax(tf.stack([means, -means], axis=-1))


                times = tf.zeros([len(self.images)], dtype=tf.int32)
                prepared = (
                    self.images, tf.zeros_like(self.images), times, self.images, 
                    times, times, self.labels
                )
                with patch.object(model, "noisify", side_effect=bounded_noising), \
                     patch.object(model.network, "predict_class", side_effect=record_prediction):
                    expected = model._classifier_inputs(
                        model._append_classifier_inputs(prepared, training=False), training=False
                    )
                    observed = _predict_diffusion_classes(
                        model, self.images.numpy(), self.labels.numpy(), 3
                    )
                self.assertEqual([len(batch[0]) for batch in predictions], [3, 1])
                np.testing.assert_array_equal(np.concatenate([batch[0] for batch in predictions]), expected[0])
                np.testing.assert_array_equal(np.concatenate([batch[1] for batch in predictions]), expected[1])
                np.testing.assert_array_equal(np.concatenate([batch[2] for batch in predictions]), np.zeros(4))
                self.assertEqual(observed.shape, (4, 2))
                np.testing.assert_allclose(observed.sum(axis=1), 1.0)

    def test_real_noising_repeats_at_same_seed_and_ignores_evaluation_labels(self) -> None:
        """Replaying the same task RNG preserves noisy views without conditioning on labels."""

        model = self.make_wrapper(
            network=self.make_network(timesteps=1000), 
            clf_train_noisy_input_type="noisy", clf_test_noisified_max_timesteps=64
        )
        calls = []

        def record_prediction(inputs: tuple, **kwargs: object) -> tf.Tensor:
            """Capture actual native corruption while avoiding unrelated classifier arithmetic."""

            images, times, conditions = inputs
            calls.append((np.asarray(images), np.asarray(times), np.asarray(conditions)))
            return tf.fill([len(images), 2], 0.5)


        with patch.object(model.network, "predict_class", side_effect=record_prediction):
            _reset_task_random_streams(model, 1441)
            _predict_diffusion_classes(model, self.images.numpy(), self.labels.numpy(), 3)
            first = list(calls)
            calls.clear()
            _reset_task_random_streams(model, 1441)
            _predict_diffusion_classes(model, self.images.numpy(), 1 - self.labels.numpy(), 3)
        for before, after in zip(first, calls):
            for expected, observed in zip(before, after):
                np.testing.assert_array_equal(expected, observed)
            self.assertTrue(np.all(before[1] >= 0))
            self.assertTrue(np.all(before[1] < 64))
            np.testing.assert_array_equal(before[2], np.zeros(len(before[2])))

    def test_clean_policy_ignores_nonzero_cap_and_default_stays_clean(self) -> None:
        """Existing clean policies never acquire a corruption draw from the fix."""

        for options in (
            {"clf_train_noisy_input_type": "clean", "clf_test_noisified_max_timesteps": 64}, 
            {"clf_train_noisy_input_type": "noisy", "clf_test_noisified_max_timesteps": None}
        ):
            with self.subTest(options=options):
                model = self.make_wrapper(network=self.make_network(timesteps=1000), **options)
                with patch.object(model, "noisify", side_effect=AssertionError("Clean scoring must not noisify.")), \
                     patch.object(model.network, "predict_class", return_value=tf.fill([4, 2], 0.5)) as prediction:
                    _predict_diffusion_classes(model, self.images.numpy(), self.labels.numpy(), 4)
                images, times, conditions = prediction.call_args.args[0]
                np.testing.assert_array_equal(images, self.images)
                np.testing.assert_array_equal(times, np.zeros(4))
                np.testing.assert_array_equal(conditions, np.zeros(4))
