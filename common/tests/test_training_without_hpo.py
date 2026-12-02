"""Fit an ordinary Keras model with the campaign package unavailable."""

import builtins
import math
import tempfile
import unittest
from unittest.mock import patch

import tensorflow as tf


class TrainingWithoutHpoTests(unittest.TestCase):
    """Keep campaign imports out of public training and callback cleanup."""

    def test_guarded_single_batch_fit(self) -> None:
        """Complete a real optimizer update with finite-loss monitoring enabled."""

        original_import = builtins.__import__

        def guarded_import(name: str, *args: object, **kwargs: object) -> object:
            """Reject explicit search-package imports even if another test cached them."""

            # Training owns the finite-loss guard and requires neither search package.
            if name in ("common.hpo", "optuna") or name.startswith(("common.hpo.", "optuna.")):
                raise AssertionError(f"Ordinary training imported {name}.")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch("builtins.__import__", new=guarded_import):
            from common.trainer import train_model


            model = tf.keras.Sequential([tf.keras.Input(tuple([1])), tf.keras.layers.Dense(1)])
            model.compile(optimizer="sgd", loss="mse")
            batch = tf.data.Dataset.from_tensors((tf.ones([2, 1]), tf.ones([2, 1])))
            history = train_model(
                model=model, trainset=batch, epochs=1, results_path=directory, 
                show_images=False, save_gifs=False, save_weights=False, report_every_epoch=False, 
                hpo={"prune_nonfinite_losses": True}, verbose=0
            )
        self.assertEqual(int(model.optimizer.iterations.numpy()), 1)
        self.assertEqual(len(history["loss"]), 1)
        self.assertTrue(math.isfinite(history["loss"][0]))
