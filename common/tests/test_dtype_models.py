"""Numeric-policy regressions for shared data/model factories and custom training.

Small VAE and diffusion models exercise float64, float32, and mixed_float16 behavior,
including loss scaling, output precision, dynamic heads, and separate V2 optimizers.
Temporary model artifacts test weight and optimizer reconstruction. Tests restore a
conservative float32 policy and clear Keras state afterward.

Inputs are fixtures constructed by the test methods and their helpers. Tests return no
application result: unittest records assertion outcomes and errors. Run this module directly
or through ``python -m unittest`` discovery. Importing it defines fixtures and cases; it
does not itself start a test run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from autoencoder import VAEClassifier, VariationalAutoencoder
from common.config import Config
from common.dataloader import preprocess_dataset
from common.model_builder import _get_classifier_model, _make_optimizer, copy_model
from common.replay_buffer import ReplayBuffer
from common.runtime import configure_runtime
from diffusion import (
    DiTClassifier, 
    DiffusionClassifier, 
    DiffusionClassifierV2, 
    UNetClassifier
)


def _make_dit_network() -> DiTClassifier:
    """Build the tiny classifier network shared by policy tests.

    Returns:
        DiTClassifier: Built two-class transformer under the active policy.
    """

    return DiTClassifier(
        num_classes=2, 
        use_cfg=True, 
        timesteps=4, 
        image_size=4, 
        channels=1, 
        patch_size=2, 
        dim=4, 
        depth=0, 
        mha_num_heads=1, 
        vit_block_mlp_ratio=1.0, 
        clf_depth=0, 
        force_global_avg_pooling=True, 
        clf_vit_block_ids=[], 
        feature_aggregation_ids_dict={1: [0]}, 
        build=True
    )


class DtypeModelTests(unittest.TestCase):
    """Ensure policies reach submodels and custom training steps.

    The unittest runner executes the selected test method with its local fixtures;
    individual methods describe the configurations and failure cases they exercise. There is
    no application model or experiment result returned by constructing this test case.

    Args:
        methodName (str): Test method selected by unittest. Defaults to ``"runTest"``;
            discovery supplies each named ``test_*`` method.

    Attributes:
        _testMethodName (str): Selected method name maintained by unittest.
    """

    def tearDown(self) -> None:
        """Restore the conservative policy after each isolated smoke.

        Args:
            None.

        Returns:
            None: The Keras session is cleared and the global policy is float32.
        """

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")

    def test_vae_mixed_float16_training_is_finite(self) -> None:
        """Train a VAE through a loss-scaled custom step.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="mixed_float16", seed=7)
        model = VariationalAutoencoder(
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=tuple([4]), 
            conditioned=False, 
            compile=False
        )
        model.compile(optimizer="adam", loss="mse", run_eagerly=True)
        metrics = model.train_step(tf.zeros((2, 4), dtype=tf.float16))

        self.assertEqual(model.compute_dtype, "float16")
        self.assertTrue(all(
            bool(tf.reduce_all(tf.math.is_finite(tf.cast(value, tf.float32))))
            for value in metrics.values()
        ))

    def test_package_only_import_restores_canonical_vae_class(self) -> None:
        """Load native Keras models after only importing their package.

        Returns:
            None: A fresh process resolves the lazy Keras registration proxy to the real
            ``VariationalAutoencoder`` class.

        Args:
            None. The unittest instance owns the fixtures used by this case.
        """

        model = VariationalAutoencoder(
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=tuple([3]), 
            compile=False, 
            seed=13
        )
        inputs = tf.zeros((1, 4), dtype=tf.float32)
        model(inputs, training=False)
        classifier = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=tuple([4])), 
            tf.keras.layers.Dense(2, activation="softmax")
        ])
        joint_model = VAEClassifier(
            class_num=2, 
            classifier=classifier, 
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=tuple([3]), 
            compile=False, 
            seed=17
        )
        joint_model(
            (inputs, tf.one_hot([0], depth=2)), 
            training=False
        )
        script = (
            "import sys\n"
            "import autoencoder\n"
            "assert 'autoencoder.variational_autoencoder' not in sys.modules\n"
            "assert 'autoencoder.vae_classifier' not in sys.modules\n"
            "import tensorflow as tf\n"
            "vae = tf.keras.models.load_model(sys.argv[1] + '/vae.keras')\n"
            "joint = tf.keras.models.load_model(sys.argv[1] + '/joint.keras')\n"
            "assert type(vae) is autoencoder.VariationalAutoencoder\n"
            "assert type(joint) is autoencoder.VAEClassifier\n"
            "assert type(joint.classifier) is tf.keras.Sequential\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            model.save(Path(directory) / "vae.keras", include_optimizer=False)
            joint_model.save(
                Path(directory) / "joint.keras", 
                include_optimizer=False
            )
            child_environment = dict(os.environ)
            child_environment["CUDA_VISIBLE_DEVICES"] = "-1"
            completed = subprocess.run(
                [sys.executable, "-c", script, directory], 
                cwd=Path(__file__).parents[2], 
                env=child_environment, 
                check=False, 
                capture_output=True, 
                text=True
            )
        self.assertEqual(
            completed.returncode, 
            0, 
            msg=completed.stdout + completed.stderr
        )

    def test_dit_classifier_mixed_float16_training_is_finite(self) -> None:
        """Train a tiny DiT classifier through its custom wrapper step.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="mixed_float16", seed=11)
        network = _make_dit_network()
        model = DiffusionClassifier(
            network=network, 
            use_ema=False, 
            test_network_name="raw", 
            test_steps=2, 
            seed=11
        )
        model.compile(optimizer="adam", loss="mse", run_eagerly=True)
        metrics = model.train_step((
            tf.zeros((2, 4, 4, 1), dtype=tf.float16), 
            tf.constant([0, 1], dtype=tf.int32)
        ))

        self.assertEqual(network.compute_dtype, "float16")
        self.assertTrue(all(
            bool(tf.reduce_all(tf.math.is_finite(tf.cast(value, tf.float32))))
            for value in metrics.values()
        ))

    def test_float64_reaches_vae_dit_math_and_metrics(self) -> None:
        """Keep nested variables, stable math, schedules, and metrics float64.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="float64", seed=13)
        vae = VariationalAutoencoder(
            data_dim=4, 
            latent_dim=2, 
            hiddens_dims=tuple([4]), 
            conditioned=False, 
            compile=False
        )
        vae.compile(optimizer="adam", loss="mse", run_eagerly=True)
        vae_metrics = vae.train_step(tf.zeros((2, 4), dtype=tf.float64))

        self.assertTrue(all(
            tf.as_dtype(variable.dtype) == tf.float64
            for variable in vae.weights if tf.as_dtype(variable.dtype).is_floating
        ))
        for variable in vae.weights:
            # Integer sampling state remains int64 even for a float64 model policy.
            if not tf.as_dtype(variable.dtype).is_floating:
                self.assertEqual((variable.name, tf.as_dtype(variable.dtype)), ("seed_state", tf.int64))
        self.assertTrue(all(value.dtype == tf.float64 for value in vae_metrics.values()))

        network = _make_dit_network()
        wrapper = DiffusionClassifier(
            network=network, 
            use_ema=False, 
            test_network_name="raw", 
            test_steps=2, 
            seed=13
        )
        wrapper.compile(optimizer="adam", loss="mse", run_eagerly=True)
        wrapper_metrics = wrapper.train_step((
            tf.zeros((2, 4, 4, 1), dtype=tf.float64), 
            tf.constant([0, 1], dtype=tf.int32)
        ))
        predictions = network((
            tf.zeros((2, 4, 4, 1), dtype=tf.float64), 
            tf.zeros(tuple([2]), dtype=tf.int32), 
            tf.constant([1, 2], dtype=tf.int32)
        ), full_return=True, training=False)
        sampled, sampled_states = wrapper.sample(
            network_name="raw", 
            labels=[1], 
            steps=2, 
            eta=0.0, 
            return_x_ts=True, 
            seed=13
        )

        self.assertTrue(all(value.dtype == tf.float64 for value in wrapper.schedules.values()))
        self.assertEqual(predictions["classes"].dtype, tf.float64)
        self.assertEqual(sampled.dtype, tf.float64)
        self.assertEqual(sampled_states[0].dtype, np.float64)
        self.assertTrue(all(value.dtype == tf.float64 for value in wrapper_metrics.values()))

    def test_unet_classifier_uses_compute_trunk_and_stable_softmax(self) -> None:
        """Separate UNet compute dtype from its stable probability output.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        expected = {
            "float32": (tf.float32, tf.float32), 
            "float64": (tf.float64, tf.float64), 
            "mixed_float16": (tf.float16, tf.float32)
        }
        for policy_name, (noise_dtype, class_dtype) in expected.items():
            with self.subTest(policy=policy_name):
                tf.keras.backend.clear_session()
                configure_runtime(dtype_policy=policy_name, seed=17)
                model = UNetClassifier(
                    num_classes=2, 
                    use_cfg=True, 
                    timesteps=4, 
                    image_size=4, 
                    channels=1, 
                    widths=tuple([2]), 
                    block_depth=1, 
                    bottleneck_width=3, 
                    bottleneck_depth=1, 
                    image_embedding_dim=2, 
                    time_embedding_dim=3, 
                    label_embedding_dim=2, 
                    feature_aggregation_ids_dict={1: tuple([-1])}, 
                    build=True
                )
                outputs = model((
                    tf.ones((2, 4, 4, 1), dtype=noise_dtype), 
                    tf.constant([0, 1], dtype=tf.int32), 
                    tf.constant([0, 2], dtype=tf.int32)
                ), full_return=True, training=False)

                self.assertEqual(outputs["noises"].dtype, noise_dtype)
                self.assertEqual(outputs["classes"].dtype, class_dtype)
                self.assertEqual(
                    model.classifier.layers[-1].dtype_policy.variable_dtype, 
                    class_dtype.name
                )

    def test_v2_mixed_optimizers_are_independently_loss_scaled(self) -> None:
        """Wrap both V2 phase optimizers for mixed custom-gradient steps.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="mixed_float16", seed=19)
        model = DiffusionClassifierV2(
            network=_make_dit_network(), 
            use_ema=False, 
            test_network_name="raw", 
            test_steps=2, 
            seed=19
        )
        model.compile(
            optimizer=_make_optimizer(global_clipnorm=2.5), 
            loss="mse", 
            run_eagerly=True
        )

        loss_scale_type = tf.keras.mixed_precision.LossScaleOptimizer
        self.assertIsNot(model.gen_optimizer, model.clf_optimizer)
        self.assertIsInstance(model.gen_optimizer, loss_scale_type)
        self.assertIsInstance(model.clf_optimizer, loss_scale_type)
        for optimizer in (model.gen_optimizer, model.clf_optimizer):
            self.assertEqual(float(optimizer.inner_optimizer.global_clipnorm), 2.5)

    def test_dense_classifier_keeps_mixed_trunk_and_stable_softmax(self) -> None:
        """Use compute policy in a DNN trunk and stable dtype at its output.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        expected = {
            "mixed_float16": ("mixed_float16", tf.float32), 
            "float64": ("float64", tf.float64)
        }
        for policy_name, (hidden_policy, output_dtype) in expected.items():
            with self.subTest(policy=policy_name):
                tf.keras.backend.clear_session()
                configure_runtime(dtype_policy=policy_name, seed=21)
                model = _get_classifier_model(
                    class_num=2, 
                    model_type="dnn", 
                    architecture_kwargs={
                        "input_shape": tuple([4]), 
                        "hidden_dims": tuple([3])
                    }, 
                    verbose=0
                )
                output = model(tf.ones((2, 4)), training=False)

                # Select a hidden Dense layer, excluding the output head.
                hidden = next(
                    layer for layer in model.layers
                    if isinstance(layer, tf.keras.layers.Dense)
                    and layer is not model.layers[-1]
                )
                self.assertEqual(hidden.dtype_policy.name, hidden_policy)
                self.assertEqual(model.layers[-1].dtype_policy.name, output_dtype.name)
                self.assertEqual(output.dtype, output_dtype)

    def test_hp_tuned_preserves_trunk_and_rebuilds_optimizer_config(self) -> None:
        """Restore learned trunk weights without reusing stale optimizer slots.

        Returns:
            None: Trunk weights, new head, optimizer reset, and one update are asserted.

        Args:
            None. The unittest instance owns the fixtures used by this case.
        """

        configure_runtime(dtype_policy="float32", seed=22)
        source = tf.keras.Sequential([
            tf.keras.layers.Dense(
                3, 
                input_shape=tuple([4]), 
                activation="relu", 
                name="learned_trunk"
            ), 
            tf.keras.layers.Dense(2, activation="softmax", name="old_head")
        ])
        source.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=1.25e-3, global_clipnorm=2.5
            ), 
            loss="sparse_categorical_crossentropy"
        )
        inputs = np.asarray([
            [1., 0., 0., 0.], 
            [0., 1., 0., 0.]
        ], dtype=np.float32)
        labels = np.asarray([0, 1], dtype=np.int32)
        source.train_on_batch(inputs, labels)
        expected_trunk = [weight.copy() for weight in source.layers[0].get_weights()]

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "compiled_classifier.keras"
            source.save(str(model_path), include_optimizer=True)
            restored = _get_classifier_model(
                class_num=4, 
                model_type="hp-tuned", 
                model_path=str(model_path), 
                use_loaded_opt=True, 
                verbose=0
            )

        # The saved representation is retained while only its old head is replaced.
        for actual, expected in zip(restored.layers[0].get_weights(), expected_trunk):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(restored.output_shape[-1], 4)
        self.assertIsInstance(restored.optimizer, tf.keras.optimizers.Adam)
        self.assertIsNot(restored.optimizer, source.optimizer)
        self.assertEqual(float(restored.optimizer.global_clipnorm), 2.5)
        self.assertEqual(int(restored.optimizer.iterations.numpy()), 0)
        restored.train_on_batch(inputs, labels)
        self.assertEqual(int(restored.optimizer.iterations.numpy()), 1)

    def test_hp_tuned_preserves_functional_branching(self) -> None:
        """Replace a Functional head without linearizing its graph.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        configure_runtime(dtype_policy="float32", seed=25)
        inputs = tf.keras.layers.Input(shape=tuple([4]))
        left = tf.keras.layers.Dense(2, name="left_branch")(inputs)
        right = tf.keras.layers.Dense(2, name="right_branch")(inputs)
        features = tf.keras.layers.Concatenate(name="merge")([left, right])
        outputs = tf.keras.layers.Dense(
            2, activation="softmax", name="old_head"
        )(features)
        source = tf.keras.Model(inputs, outputs)
        source.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        values = tf.reshape(tf.range(8, dtype=tf.float32), (2, 4))
        expected_features = tf.keras.Model(
            source.inputs, source.layers[-1].input
        )(values, training=False)

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "functional_classifier.keras"
            source.save(str(model_path), include_optimizer=True)
            restored = _get_classifier_model(
                class_num=3, 
                model_type="hp-tuned", 
                model_path=str(model_path), 
                verbose=0
            )

        restored_features = tf.keras.Model(
            restored.inputs, restored.layers[-1].input
        )(values, training=False)
        np.testing.assert_allclose(restored_features, expected_features)
        self.assertEqual(restored.output_shape[-1], 3)

    def test_vae_mixed_precision_reconstruction_avoids_overflow(self) -> None:
        """Keep large squared reconstruction errors finite in both VAE families.

        Returns:
            None: Training and evaluation match the float32 MSE of 90,000.
        """

        configure_runtime(dtype_policy="mixed_float16", seed=27)
        x = tf.fill((2, 2), 300.)
        y = tf.one_hot([0, 1], depth=2)
        classifier = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=tuple([2])), 
            tf.keras.layers.Dense(2, activation="softmax", dtype="float32")
        ])
        for model_type in (VariationalAutoencoder, VAEClassifier):
            with self.subTest(model_type=model_type.__name__):
                # The joint model additionally needs its independent classifier.
                classifier_kwargs = {"classifier": classifier} \
                    if model_type is VAEClassifier else {"conditioned": True}
                model = model_type(
                    data_dim=2, 
                    latent_dim=1, 
                    hiddens_dims=(), 
                    class_num=2, 
                    last_activation="linear", 
                    compile_args={
                        "optimizer": tf.keras.mixed_precision.LossScaleOptimizer(
                            tf.keras.optimizers.SGD(learning_rate=0.), 
                            initial_scale=1., 
                            dynamic_growth_steps=2000
                        ), 
                        "loss": "mse"
                    }, 
                    **classifier_kwargs
                )
                for weight in model.weights:
                    weight.assign(tf.zeros_like(weight))
                for step in (model.test_step, model.train_step):
                    model.reset_metrics()
                    result = step((x, y))
                    self.assertEqual(float(result["recon_loss"]), 90_000.)
                    self.assertTrue(np.isfinite(float(result["loss"])))

    def test_diffusion_mixed_precision_losses_avoid_overflow(self) -> None:
        """Preserve large finite denoising errors and masked teacher gradients.

        Returns:
            None: MSE is 90,000, excluded rows have zero gradient, and teacher
            targets remain detached even when the inputs use float16.
        """

        configure_runtime(dtype_policy="mixed_float16", seed=29)
        model = DiffusionClassifier(
            network=_make_dit_network(), use_ema=False, 
            test_network_name="raw", test_steps=2, seed=29
        )
        model.compile(optimizer="adam", loss="mse", run_eagerly=True)
        zeros = tf.zeros((2, 4, 4, 1), dtype=tf.float16)
        prediction = tf.Variable(tf.fill((2, 4, 4, 1), tf.constant(300., tf.float16)))
        teacher = tf.Variable(zeros)
        with tf.GradientTape(persistent=True) as tape:
            kd = model.compute_distil_noise_loss(
                teacher, prediction, tf.constant([1., 0.], dtype=tf.float16)
            )
        self.assertEqual(float(kd), 90_000.)
        gradient = tape.gradient(kd, prediction).numpy()
        np.testing.assert_allclose(gradient[0], 600. / 16.)
        np.testing.assert_array_equal(gradient[1], 0.)
        self.assertIsNone(tape.gradient(kd, teacher))
        self.assertEqual(float(model.compute_distil_noise_loss(
            teacher, prediction, tf.zeros(tuple([2]), dtype=tf.float16)
        )), 0.)

        model.use_noise_distil_loss = False
        model.use_kl_loss = False
        model.use_ctr_loss = False
        result = model.compute_noise_distil_image_kl_ctr_loss(
            zeros, zeros, tf.constant([0, 1]), prediction, prediction, [], [], 
            use_image_loss=True
        )
        self.assertEqual(float(result[1]), 90_000.)
        self.assertEqual(float(result[5]), 90_000.)
        conditional, unconditional = model.compute_separate_noise_losses(
            zeros, prediction, tf.constant([1, 0])
        )
        self.assertEqual(float(conditional), 90_000.)
        self.assertEqual(float(unconditional), 90_000.)

    def test_vae_automatic_stopping_follows_monitor_direction(self) -> None:
        """Restore lower loss values and higher accuracy values by default.

        Returns:
            None: Automatically created callbacks recognize each improvement.
        """

        configure_runtime(dtype_policy="float32", seed=28)
        model = VariationalAutoencoder(
            data_dim=2, latent_dim=1, hiddens_dims=(), compile=False
        )
        x = np.zeros((2, 2), dtype=np.float32)
        for monitor, first, improved in (
            ("loss", 3., 1.), 
            ("val_loss", 3., 1.), 
            ("decoder_accuracy", 0.2, 0.8)
        ):
            with self.subTest(monitor=monitor), patch.object(
                model, "fit", return_value=SimpleNamespace(history={})
            ) as fit:
                model.train(
                    x, train_num=-1, callbacks_monitor=monitor, verbose=0
                )
                stopper = fit.call_args.kwargs["callbacks"][0]
                stopper.set_model(model)
                stopper.on_train_begin()
                stopper.on_epoch_end(0, {monitor: first})
                stopper.on_epoch_end(1, {monitor: improved})
                self.assertEqual(float(stopper.best), improved)
                self.assertEqual(stopper.wait, 0)

    def test_vae_custom_steps_accept_sample_weights(self) -> None:
        """Apply per-row weights in conditional VAE train and test steps.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        configure_runtime(dtype_policy="float32", seed=26)
        x = tf.constant([[0., 0.], [1., 1.]], dtype=tf.float32)
        y = tf.one_hot([0, 1], depth=2)
        sample_weight = tf.constant([1., 0.], dtype=tf.float32)
        compile_args = {
            "optimizer": tf.keras.optimizers.SGD(learning_rate=1e-3), 
            "loss": "mse", 
            "metrics": [tf.keras.metrics.MeanAbsoluteError(name="recon_mae")], 
            "run_eagerly": True
        }
        vae = VariationalAutoencoder(
            data_dim=2, 
            latent_dim=1, 
            hiddens_dims=(), 
            conditioned=True, 
            class_num=2, 
            compile=False
        )
        vae.compile(**compile_args)

        train_result = vae.train_step((x, y, sample_weight))
        vae.reset_metrics()
        test_result = vae.test_step((x, y, sample_weight))
        self.assertIn("recon_mae", train_result)
        self.assertIn("recon_mae", test_result)

        classifier = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=tuple([2])), 
            tf.keras.layers.Dense(
                2, 
                activation="softmax", 
                kernel_initializer="zeros", 
                bias_initializer="zeros"
            )
        ])
        joint = VAEClassifier(
            class_num=2, 
            classifier=classifier, 
            data_dim=2, 
            latent_dim=1, 
            hiddens_dims=(), 
            compile_args={
                **compile_args, 
                "optimizer": tf.keras.optimizers.SGD(learning_rate=1e-3)
            }
        )
        joint_test = joint.test_step((x, y, sample_weight))
        np.testing.assert_allclose(joint_test["clf_accuracy"], 1.)
        joint.reset_metrics()
        joint_train = joint.train_step((x, y, sample_weight))
        self.assertIn("clf_loss", joint_train)

    def test_hp_tuned_loaded_optimizer_requires_compiled_saved_model(self) -> None:
        """Reject an optimizer-restoration request when no optimizer was saved.

        Returns:
            None: The missing optimizer is reported before model compilation.

        Args:
            None. The unittest instance owns the fixtures used by this case.
        """

        configure_runtime(dtype_policy="float32", seed=23)
        source = tf.keras.Sequential([
            tf.keras.layers.Dense(3, input_shape=tuple([4]), activation="relu"), 
            tf.keras.layers.Dense(2, activation="softmax")
        ])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "uncompiled_classifier.keras"
            source.save(str(model_path), include_optimizer=False)
            with self.assertRaisesRegex(ValueError, "compiled optimizer"):
                _get_classifier_model(
                    class_num=3, 
                    model_type="hp-tuned", 
                    model_path=str(model_path), 
                    use_loaded_opt=True, 
                    verbose=0
                )

    def test_optimizer_clipnorm_is_forwarded(self) -> None:
        """Forward Keras clipnorm without duplicating its validation.

        Returns:
            None: The optimizer's clipping mode is asserted.

        Args:
            None. The unittest instance owns the fixtures used by this case.
        """

        optimizer = _make_optimizer(
            schedule="constant", 
            clipnorm=2.5, 
            name="sgd"
        )
        self.assertEqual(float(optimizer.clipnorm), 2.5)
        self.assertIsNone(optimizer.global_clipnorm)

    def test_optimizer_global_clipnorm_is_forwarded_and_serialized(self) -> None:
        """Every optimizer supports global clipping through both factory inputs.

        Returns:
            result (None): The stated assertions or fixture reset complete; no experiment result is returned.

        Raises:
            AssertionError: If the measured behavior violates a stated invariant.
        """

        for name in ("adam", "adamw", "nadam", "rmsprop", "sgd"):
            for typed in (False, True):
                with self.subTest(typed=typed, name=name):
                    options = {
                        "name": name, 
                        "schedule": "constant", 
                        "global_clipnorm": 2.5
                    }
                    optimizer = (
                        _make_optimizer(Config(optimizer=options))
                        if typed else _make_optimizer(**options)
                    )
                    self.assertEqual(float(optimizer.global_clipnorm), 2.5)
                    self.assertIsNone(optimizer.clipnorm)
                    restored = tf.keras.optimizers.deserialize(
                        tf.keras.optimizers.serialize(optimizer)
                    )
                    self.assertEqual(float(restored.global_clipnorm), 2.5)
                    self.assertIsNone(restored.clipnorm)

    def test_optimizer_rejects_both_norm_clipping_modes(self) -> None:
        """Both input paths let Keras reject incompatible norm clipping modes.

        Returns:
            result (None): The stated assertions or fixture reset complete; no experiment result is returned.

        Raises:
            AssertionError: If the measured behavior violates a stated invariant.
        """

        for name in ("adam", "adamw", "nadam", "rmsprop", "sgd"):
            for typed in (False, True):
                with self.subTest(typed=typed, name=name):
                    options = {
                        "name": name, 
                        "schedule": "constant", 
                        "clipnorm": 1., 
                        "global_clipnorm": 2.5
                    }
                    with self.assertRaisesRegex(ValueError, "clipnorm"):
                        # Exercise the typed configuration path for conflicting norm clipping.
                        if typed:
                            _make_optimizer(Config(optimizer=options))
                        # Exercise direct keyword options with the same invalid clipping pair.
                        else:
                            _make_optimizer(**options)

    def test_optimizer_global_clipnorm_clips_combined_gradient_norm(self) -> None:
        """An SGD step distinguishes combined clipping from per-variable clipping.

        Returns:
            result (None): The stated assertions or fixture reset complete; no experiment result is returned.

        Raises:
            AssertionError: If the measured behavior violates a stated invariant.
        """

        configure_runtime(dtype_policy="float32", seed=23)
        for clipping, expected in (
            ({}, [-3., -4.]), 
            ({"clipnorm": 2.5}, [-2.5, -2.5]), 
            ({"global_clipnorm": 2.5}, [-1.5, -2.])
        ):
            for typed in (False, True):
                with self.subTest(clipping=clipping, typed=typed):
                    options = {
                        "name": "sgd", 
                        "schedule": "constant", 
                        "initial_learning_rate": 1., 
                        **clipping
                    }
                    optimizer = (
                        _make_optimizer(Config(optimizer=options))
                        if typed else _make_optimizer(**options)
                    )
                    variables = [tf.Variable(0.), tf.Variable(0.)]
                    gradients = [tf.constant(3.), tf.constant(4.)]
                    optimizer.apply_gradients(zip(gradients, variables))
                    np.testing.assert_allclose(
                        [variable.numpy() for variable in variables], expected
                    )

    def test_copy_model_leaves_destination_optimizer_state_untouched(self) -> None:
        """Copy classifier parameters without pretending optimizer slots match.

        Returns:
            None: Weight prefixes and destination iteration state are asserted.

        Args:
            None. The unittest instance owns the fixtures used by this case.
        """

        configure_runtime(dtype_policy="float32", seed=24)
        previous = tf.keras.Sequential([
            tf.keras.layers.Dense(3, input_shape=tuple([2]), activation="relu"), 
            tf.keras.layers.Dense(2, activation="softmax")
        ])
        expanded = tf.keras.Sequential([
            tf.keras.layers.Dense(3, input_shape=tuple([2]), activation="relu"), 
            tf.keras.layers.Dense(4, activation="softmax")
        ])
        previous.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        expanded.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        inputs = np.asarray([[1., 0.], [0., 1.]], dtype=np.float32)
        previous.train_on_batch(inputs, np.asarray([0, 1], dtype=np.int32))
        expanded.train_on_batch(inputs, np.asarray([2, 3], dtype=np.int32))
        destination_iteration = int(expanded.optimizer.iterations.numpy())
        new_head_before = [weight.copy() for weight in expanded.layers[-1].get_weights()]

        copy_model(previous, expanded)

        self.assertEqual(int(expanded.optimizer.iterations.numpy()), destination_iteration)
        # Existing class columns are copied and new class columns keep initialization.
        np.testing.assert_array_equal(
            expanded.layers[-1].get_weights()[0][:, :2], 
            previous.layers[-1].get_weights()[0]
        )
        np.testing.assert_array_equal(
            expanded.layers[-1].get_weights()[0][:, 2:], 
            new_head_before[0][:, 2:]
        )
        with self.assertRaisesRegex(ValueError, "cover every destination"):
            copy_model(previous, expanded, allow_truncate=True)

    def test_stale_loaded_and_teacher_policies_are_left_to_tensorflow(self) -> None:
        """Let TensorFlow cast restored models across runtime policies.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="float32", seed=22)
        stale_classifier = tf.keras.Sequential([
            tf.keras.layers.Dense(3, input_shape=tuple([4]), activation="relu"), 
            tf.keras.layers.Dense(2, activation="softmax")
        ])
        stale_classifier(tf.ones((1, 4), dtype=tf.float32))
        stale_teacher = _make_dit_network()

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "stale_classifier.keras"
            stale_classifier.save(str(model_path), include_optimizer=False)
            configure_runtime(dtype_policy="mixed_float16", seed=22)
            loaded_classifier = _get_classifier_model(
                class_num=2, 
                model_type="hp-tuned", 
                model_path=str(model_path), 
                verbose=0
            )
            self.assertEqual(loaded_classifier.output_shape[-1], 2)

        student = DiffusionClassifier(
            network=_make_dit_network(), 
            use_ema=False, 
            test_network_name="raw", 
            test_steps=2, 
            seed=22
        )
        student.set_teacher_network(stale_teacher)
        self.assertIs(student.teacher_network, stale_teacher)

    def test_data_and_replay_use_policy_variable_dtype(self) -> None:
        """Prepare normalized/one-hot/replay arrays in float64 policy dtype.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        configure_runtime(dtype_policy="float64", seed=23)
        x_train = np.arange(16, dtype=np.uint8).reshape((4, 2, 2, 1))
        y_train = np.asarray([0, 1, 0, 1], dtype=np.uint8)
        prepared = preprocess_dataset(
            x_train=x_train, 
            y_train=y_train, 
            x_test=x_train.copy(), 
            y_test=y_train.copy(), 
            class_num=2, 
            indices=(0, 1), 
            validation_ratio=0.0, 
            preprocess="min-max", 
            return_features=False, 
            features_path=None, 
            onehot_labels=True, 
            verbose=0, 
            seed=23
        )
        self.assertEqual(prepared[0].dtype, np.float64)
        self.assertEqual(prepared[1].dtype, np.float64)

        replay = ReplayBuffer(maxlen=4, seed=23)
        replay.extend(zip(prepared[0][:2], np.asarray([0, 1], dtype=np.uint8)))
        replay_x, replay_y = replay.sample_buffer_and_prepare_dataset(2)
        self.assertEqual(replay_x.dtype, np.float64)
        self.assertEqual(replay_y.dtype, np.uint8)


# Run this module's tests when executed directly.
if __name__ == "__main__":
    unittest.main()
