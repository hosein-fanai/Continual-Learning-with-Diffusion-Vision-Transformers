"""Random and metric state isolation for stage and task-end classifier readouts."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from common.learner import _task_readout_random_streams, continually_learn
from common.random import SeedStream
from common.runtime import derive_seed
from common.tests.test_config_experiments_continual import _pixels, _set_roles
from common.tests.test_config_experiments_semantic import _semantic_config


class ReadoutNetwork(tf.keras.Model):
    """Include both project-managed and Keras-managed inference random streams."""

    def __init__(self, seed: int) -> None:
        """Create a seeded native stream, a Keras stream and a scalar metric."""

        super().__init__()
        self.native = SeedStream(seed=seed)
        self.dropout = tf.keras.layers.Dropout(.5, seed=seed)
        self.score = tf.keras.metrics.Mean()


class TaskReadoutStateTests(unittest.TestCase):
    """Test readout isolation for stochastic native and Keras layers."""

    def test_paired_native_draws_and_exception_restore(self) -> None:
        """Report draws match between branches and a failed report leaves their original states intact."""

        model = ReadoutNetwork(23)
        other = ReadoutNetwork(53)
        model._random_streams = {"noise": SeedStream(seed=67)}
        wrapper_stream = model._random_streams["noise"]
        wrapper_stream.next_seed()
        other.native.next_seed()
        other.dropout(tf.ones((2, 2)), training=True)
        other.score.update_state(3.)
        tracked = [wrapper_stream.state, other.native.state, other.dropout.seed_generator.state, *other.score.variables]
        original = [variable.numpy().copy() for variable in tracked]
        python_state = random.getstate()
        numpy_state = np.random.get_state()

        with _task_readout_random_streams(model, model, 99):
            reference = model.native.next_seed().numpy()
            mask = model.dropout(tf.ones((2, 2)), training=True).numpy()
        with self.assertRaisesRegex(RuntimeError, "fixture"), _task_readout_random_streams(model, other, 99):
            np.testing.assert_array_equal(other.native.next_seed().numpy(), reference)
            np.testing.assert_array_equal(other.dropout(tf.ones((2, 2)), training=True).numpy(), mask)
            other.score.update_state(7.)
            wrapper_stream.next_seed()
            random.random()
            np.random.random()
            raise RuntimeError("fixture")
        for variable, expected in zip(tracked, original):
            np.testing.assert_array_equal(variable.numpy(), expected)
        self.assertEqual(random.getstate(), python_state)
        for item, expected in zip(np.random.get_state(), numpy_state):
            np.testing.assert_array_equal(item, expected)

    def test_selected_stages_use_the_phase_split_and_only_reuse_current_weights(self) -> None:
        """A skipped report still invalidates the previous stage's scores after real updates."""

        with tempfile.TemporaryDirectory() as directory:
            for phase in ("development", "legacy"):
                with self.subTest(phase=phase):
                    development = phase == "development"
                    config = _semantic_config("v1", Path(directory) / phase)
                    _set_roles(config, "none", "none")
                    options = config.continually_learn
                    options.max_tasks = 1
                    options.experiment_phase = phase
                    options.evaluate_task_raw_single_pass = True
                    options.evaluate_after_joint_training = not development
                    options.evaluate_after_pretraining = not development
                    options.evaluate_after_modulation = development
                    options.evaluate_after_consolidation = development
                    with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), \
                         patch("common.learner._task_readout_random_streams", wraps=_task_readout_random_streams) as readout, \
                         redirect_stdout(StringIO()):
                        details = continually_learn(config)
                    record = details["semantic_histories"][0]
                    self.assertTrue(all(record[stage]["updates"] > 0 for stage in ("pretrain", "acquisition", "consolidation")))
                    stages = details["stage_evaluations"][0]
                    self.assertEqual(list(stages), ["acquisition", "consolidation"] if development else ["joint", "pretrain"])
                    split = "validation" if development else "test"
                    for score in stages.values():
                        self.assertEqual(score["split"], split)
                        self.assertEqual(score["num_examples"], 4 if development else 8)
                        self.assertEqual(list(score["readouts"]), ["raw_single_pass"])
                    # The retained consolidation scores can be reused in development.
                    # In legacy, the disabled consolidation still trained, so the final test must run again.
                    draw_seed = derive_seed(options.seed, "task_end", 0, split, "single_pass")
                    calls = [call.args[2] for call in readout.call_args_list]
                    self.assertEqual(calls.count(draw_seed), 2 if development else 3)
                    tf.keras.backend.clear_session()
