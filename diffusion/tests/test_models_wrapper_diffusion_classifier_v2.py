"""Regression checks for DiffusionClassifierV2 through its production model API."""

import unittest
from diffusion.models.wrapper.diffusion_classifier_v2 import (
    DiffusionClassifierV2, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run deterministic tests for split classifier/generator optimization.

    Creates real tiny networks and runs eager training/evaluation on synthetic
    float32 image batches; no dataset download is needed. Clears the global Keras
    session before starting, sets TensorFlow's global seed to 107, and clears
    the session again on successful completion. It does not restore the previous
    random state. Assertion or TensorFlow failures stop the remaining checks.

    Args:
        None.

    Returns:
        dict[str, str]: ``{"DiffusionClassifierV2": "passed"}`` after variable
        selection, optimizer separation, dispatch, fit/evaluate, progressive,
        merge, clean/noisy preparation, and invalid-input checks pass.

    Raises:
        AssertionError: A numerical/state assertion fails or an invalid-input probe
                unexpectedly succeeds. TensorFlow execution errors propagate unchanged.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(107)


    from diffusion.models.transformer.di_t_classifier import DiTClassifier


    def make_network(**overrides: object) -> DiTClassifier:
        """Build a fresh tiny DiTClassifier for V2 tests.

        Creates new configuration containers on every call. Overrides replace their
        corresponding defaults as a whole, so nested mappings are not deep-merged.
        The default build uses two classes, CFG, four diffusion steps, 4x4 one-channel
        images, 2x2 patches, embedding width four, one attention head, and MLP ratio one.

        The default encoder has one block; the classifier uses one attention head
        and MLP ratio one. Fresh feature_aggregation_ids_dict={1: (-1,)} and
        clf_connection_ids_dict={-1: (-1,)} isolate mutable routing configuration
        between fixtures. Remaining DiTClassifier options keep their own defaults.

        Args:
            **overrides (object): Classifier-network option overrides.

        Returns:
            DiTClassifier: A built test network.
        """

        config = {
            "num_classes": 2, 
            "use_cfg": True, 
            "timesteps": 4, 
            "image_size": 4, 
            "channels": 1, 
            "patch_size": 2, 
            "dim": 4, 
            "depth": 1, 
            "mha_num_heads": 1, 
            "vit_block_mlp_ratio": 1.0, 
            "clf_mha_num_heads": 1, 
            "clf_vit_block_mlp_ratio": 1.0, 
            "feature_aggregation_ids_dict": {1: tuple([-1])}, 
            "clf_connection_ids_dict": {-1: tuple([-1])}, 
            **overrides
        }

        return DiTClassifier(**config)


    def make_wrapper(**overrides: object) -> DiffusionClassifierV2:
        """Build and compile a fresh two-optimizer wrapper.

        Uses a supplied network override when present, otherwise the tiny factory
        network. A factory network is eagerly constructed while resolving that
        override even when a supplied network wins. The wrapper defaults to EMA
        evaluation, a linear schedule, two sampling steps, and eager Adam(1e-3)
        optimization with mean squared error. Overrides replace wrapper options
        before construction; compilation options are fixed by this fixture.

        Sets wrapper seed 43, p_uncond=0.0, and mask_by_nulls=False. Before compile,
        asserts that variable groups and active phases are uninitialized; compilation
        then establishes disjoint generator/classifier groups and separate optimizers.

        Args:
            **overrides (object): V2/base-wrapper option overrides.

        Returns:
            DiffusionClassifierV2: An eagerly compiled test wrapper.
        """

        network = overrides.pop("network", make_network())
        config = {
            "network": network, 
            "preprocess_type": None, 
            "use_ema": True, 
            "test_network_name": "ema", 
            "scheduler_name": "linear", 
            "test_steps": 2, 
            "mask_by_nulls": False, 
            "p_uncond": 0.0, 
            "seed": 43, 
            **overrides
        }
        wrapper = DiffusionClassifierV2(**config)
        assert wrapper.clf_trainable_variables is None
        assert wrapper.gen_trainable_variables is None
        assert wrapper._train_part is None and wrapper._test_part is None
        assert wrapper.clf_vars_names == wrapper.gen_vars_names == []
        wrapper.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3), 
            loss="mse", 
            run_eagerly=True 
        )

        return wrapper

    wrapper = make_wrapper(clf_vars_noise_part_ids=[-1])
    assert abs(float(wrapper.clf_loss_coef) - 1.0) < 1e-7
    assert wrapper.clf_vars_noise_part_ids == [1]
    assert wrapper.clf_trainable_variables
    assert wrapper.gen_trainable_variables
    assert wrapper.gen_optimizer is wrapper.optimizer
    assert wrapper.clf_optimizer is not wrapper.gen_optimizer
    assert type(wrapper.clf_optimizer) is type(wrapper.gen_optimizer)
    assert wrapper.clf_vars_names and wrapper.gen_vars_names
    clf_ids = {id(value) for value in wrapper.clf_trainable_variables}
    gen_ids = {id(value) for value in wrapper.gen_trainable_variables}
    assert clf_ids.isdisjoint(gen_ids)
    assert clf_ids | gen_ids == {id(value) for value in wrapper.network.trainable_variables}

    duplicate_selection = make_wrapper(clf_vars_noise_part_ids=[-1, 1])
    duplicate_ids = [
        id(value) for value in duplicate_selection.clf_trainable_variables
    ]
    assert len(duplicate_ids) == len(set(duplicate_ids))

    positive_depth = make_wrapper(
        network=make_network(depth=2), 
        clf_vars_noise_part_ids=[1], 
        clf_loss_coef=0.25 
    )
    assert positive_depth.clf_vars_noise_part_ids == [1]
    assert abs(float(positive_depth.clf_loss_coef) - 0.25) < 1e-7
    first_depth_ids = {
        id(value)
        for layer in positive_depth.network.layers_dicts[0].values()
        for value in layer.trainable_variables
    }
    assert first_depth_ids <= {
        id(value) for value in positive_depth.clf_trainable_variables
    }

    shared_network = make_network(
        classifier_only_cls_token=False, 
        cls_token_type="new_weight", 
        clf_cls_token_type=None, 
        cls_token_regularizer_ids=[0] 
    )
    shared = make_wrapper(
        network=shared_network, 
        clf_vars_embedding_ids=[0, 1, 2, 3, 4] 
    )
    assert shared.clf_vars_embedding_ids == [0, 1, 2, 3, 4]
    assert shared.clf_trainable_variables
    expanded = DiffusionClassifierV2(
        network=make_network(), 
        clf_vars_embedding_ids=[None], 
        mask_by_nulls=False, 
        use_ema=False, 
        test_network_name="raw", 
        test_steps=2 
    )
    assert expanded.clf_vars_embedding_ids == [0, 1, 2, 3, 4]
    try:
        expanded._set_gen_variables()
    except AssertionError:
        pass
    # The generator complement must not be selected before the classifier group.
    else:
        raise AssertionError("Generator variables require classifier variables first")
    expanded.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3), 
        loss="mse", 
        run_eagerly=True
    )
    assert expanded.clf_trainable_variables

    regularized_network = make_network(clf_cls_token_regularizer_ids=[0])
    regularized_split = make_wrapper(network=regularized_network)
    regularizer_ids = {
        id(value) for value in 
        regularized_network.clf_labels_embed_reg.trainable_variables
    }
    assert regularizer_ids <= {
        id(value) for value in 
        regularized_split.clf_trainable_variables
    }

    unique = wrapper.merge_result_dicts(
        ({"a": 1}, {"b": 2}), 
        ("generator", "discriminator")
    )
    assert unique == {"a": 1, "b": 2}
    collided = wrapper.merge_result_dicts(
        ({"loss": 1, "a": 2}, {"loss": 3, "b": 4}), 
        ("generator", "discriminator")
    )
    assert collided == {
        "generator_loss": 1, "a": 2, 
        "discriminator_loss": 3, "b": 4
    }
    assert wrapper.merge_result_dicts((None, {"x": 1}), ("a", "b")) == {"x": 1}
    assert wrapper.merge_result_dicts((None, None), ("a", "b")) == {}

    wrapper.train_function = object()
    wrapper._switch_train_part("generator")
    assert wrapper._train_part == "generator" and wrapper.train_function is None
    retained_train_function = object()
    wrapper.train_function = retained_train_function
    wrapper._switch_train_part("generator")
    assert wrapper.train_function is retained_train_function
    wrapper.test_function = object()
    wrapper._switch_test_part("discriminator")
    assert wrapper._test_part == "discriminator" and wrapper.test_function is None
    retained_test_function = object()
    wrapper.test_function = retained_test_function
    wrapper._switch_test_part("discriminator")
    assert wrapper.test_function is retained_test_function

    images = tf.reshape(tf.linspace(-1.0, 1.0, 32), (2, 4, 4, 1))
    classes = tf.constant([0, 1], dtype=tf.uint8)
    generator_outputs = wrapper.call_network(
        images, 
        tf.zeros(tuple([2]), dtype=tf.int32), 
        tf.constant([1, 2], dtype=tf.int32), 
        training=False
    )
    assert len(generator_outputs) == 3
    clean_t, clean_x, clean_nulls, clean_classes = wrapper.prep_clfv2_inputs(
        (images, classes), None
    )
    tf.debugging.assert_equal(clean_t, tf.zeros(tuple([2]), dtype=tf.int32))
    tf.debugging.assert_near(clean_x, images)
    tf.debugging.assert_equal(clean_nulls, tf.zeros(tuple([2]), dtype=tf.uint8))
    tf.debugging.assert_equal(clean_classes, classes)
    noisy_t, noisy_x, _, _ = wrapper.prep_clfv2_inputs((images, classes), 2)
    assert noisy_x.shape == images.shape
    assert bool(tf.reduce_all((0 <= noisy_t) & (noisy_t < 2)))
    wrapper.set_timestep_bounds(3, 4)
    capped_t, _, _, _ = wrapper.prep_clfv2_inputs((images, classes), 2)
    assert bool(tf.reduce_all((0 <= capped_t) & (capped_t < 2)))
    wrapper.set_timestep_bounds()
    prepared_with_clean = wrapper.prep_clfv2_inputs(
        (images, classes), 2, return_x0=True
    )
    assert len(prepared_with_clean) == 5
    tf.debugging.assert_near(prepared_with_clean[-1], images)
    mapped_wrapper = make_wrapper(map_preprocess=True)
    mapped_wrapper._switch_test_part("discriminator")
    mapped_without_metadata = mapped_wrapper.prep_inputs_map(images, classes)
    mapped_with_metadata = mapped_wrapper.prep_inputs_map(
        images, classes, tf.constant([False, True])
    )
    assert len(mapped_without_metadata) == 5
    assert len(mapped_with_metadata) == 6
    _, no_teacher_target, parsed_replay = (
        mapped_wrapper._prepare_discriminator_batch(
            mapped_with_metadata, 
            mapped_wrapper.clf_train_noisified_max_timesteps
        )
    )
    assert no_teacher_target is None
    tf.debugging.assert_equal(parsed_replay, [False, True])
    mapped_wrapper._switch_test_part("generator")
    assert len(mapped_wrapper.prep_inputs_map(
        images, classes, tf.constant([False, True])
    )) == 7
    noise_teacher = wrapper.snapshot_teacher_network("raw")
    noise_distilled = make_wrapper(
        teacher_network=noise_teacher, 
        noise_distil_loss_coef=1.
    )
    noise_distilled._switch_train_part("generator")
    noise_distilled._switch_test_part("generator")
    noise_distilled._preprocess_training = True
    mapped_noise_generator = noise_distilled.prep_inputs_map(images, classes)
    assert len(mapped_noise_generator) == 9
    assert "noise_distil_loss" in noise_distilled.generator_train_step(
        mapped_noise_generator
    )
    noise_distilled._preprocess_training = None
    assert "noise_distil_loss" in noise_distilled.generator_test_step(
        (images, classes)
    )

    capped = make_wrapper(
        clf_train_noisified_max_timesteps=2, 
        clf_test_noisified_max_timesteps=3 
    )
    assert capped.clf_train_noisified_max_timesteps == 2
    assert capped.clf_test_noisified_max_timesteps == 3
    normalized_caps = make_wrapper(
        clf_train_noisified_max_timesteps=2.9, 
        clf_test_noisified_max_timesteps=True
    )
    assert normalized_caps.clf_train_noisified_max_timesteps == 2
    assert normalized_caps.clf_test_noisified_max_timesteps == 1
    capped._switch_train_part("discriminator")
    capped._switch_test_part("discriminator")
    assert "classifier_loss" in capped.train_step((images, classes))
    assert "classifier_accuracy" in capped.test_step((images, classes))

    ensemble = make_wrapper(use_ensemble_loss_instead=True)
    ensemble._switch_train_part("discriminator")
    ensemble._switch_test_part("discriminator")
    assert "classifier_loss" in ensemble.train_step((images, classes))
    assert "classifier_loss" in ensemble.test_step((images, classes))

    wrapper._switch_train_part("generator")
    wrapper._switch_test_part("generator")
    generator_train = wrapper.train_step((images, classes))
    generator_test = wrapper.test_step((images, classes))
    assert "noise_loss" in generator_train
    assert {"noise_loss", "image_loss"} <= set(generator_test)
    separate_noise_wrapper = make_wrapper(
        clf_vars_noise_part_ids=[-1], 
        show_separate_noise_losses=True
    )
    separate_noise_wrapper._switch_train_part("generator")
    separate_generator_train = separate_noise_wrapper.train_step(
        (images, classes)
    )
    assert {
        "total_noise_loss", "cond_noise_loss", "uncond_noise_loss"
    } <= set(separate_generator_train)
    assert "noise_loss" not in separate_generator_train
    wrapper._switch_train_part("discriminator")
    wrapper._switch_test_part("discriminator")
    untouched_raw = wrapper.gen_trainable_variables[0]
    # Locate the exact untouched raw variable for the phase-local EMA regression.
    untouched_index = next(
        index for index, variable in enumerate(wrapper.network.weights)
        if variable is untouched_raw
    )
    untouched_ema = wrapper.ema_network.weights[untouched_index]
    untouched_raw.assign_add(tf.ones_like(untouched_raw) * .25)
    untouched_ema_before = tf.identity(untouched_ema)
    discriminator_train = wrapper.train_step((images, classes))
    discriminator_test = wrapper.test_step((images, classes))
    tf.debugging.assert_near(untouched_ema, untouched_ema_before)
    assert "classifier_loss" in discriminator_train
    assert "classifier_accuracy" in discriminator_test
    wrapper._train_part = None
    try:
        wrapper.train_step((images, classes))
    except ValueError:
        pass
    # Training must reject an uninitialized generator/discriminator phase.
    else:
        raise AssertionError("An unset training phase must fail")
    wrapper._test_part = None
    try:
        wrapper.test_step((images, classes))
    except ValueError:
        pass
    # Testing must reject an uninitialized generator/discriminator phase.
    else:
        raise AssertionError("An unset test phase must fail")

    dataset = tf.data.Dataset.from_tensor_slices((images, classes)).batch(2)
    continual_v2 = make_wrapper(
        network=make_network(
            num_classes=None, 
            clf_distil_token_type="new_weight"
        ), 
        defer_teacher=True, 
        noise_distil_loss_coef=1.0, 
        clf_distil_loss_coef=1.0, 
        clf_distil_scope="replay_only"
    )
    assert continual_v2.teacher_network is None
    assert continual_v2.use_clf_distil_loss is False
    continual_v2._check_new_labels(y=classes, verbose=False)
    v2_teacher = continual_v2.snapshot_teacher_network("raw")
    continual_v2._check_new_labels(
        y=tf.constant([2], dtype=tf.uint8), 
        verbose=False
    )
    continual_v2.set_teacher_network(v2_teacher)
    assert continual_v2.use_clf_distil_loss
    assert continual_v2.map_preprocess
    assert v2_teacher.num_classes == 2
    assert continual_v2.network.num_classes == 3
    new_v2_dataset = tf.data.Dataset.from_tensor_slices((
        images[:1], 
        tf.constant([2], dtype=tf.uint8), 
        tf.constant([True])
    )).batch(1)
    continual_v2._switch_test_part("generator")
    continual_v2._preprocess_training = True
    mapped_generator = continual_v2.prep_inputs_map(
        images[:1], 
        tf.constant([2], dtype=tf.uint8), 
        tf.constant([True])
    )
    assert len(mapped_generator) == 9
    continual_v2._switch_test_part("discriminator")
    mapped_discriminator = continual_v2.prep_inputs_map(
        images[:1], 
        tf.constant([2], dtype=tf.uint8), 
        tf.constant([True])
    )
    assert len(mapped_discriminator) == 7
    _, mapped_teacher, mapped_replay = (
        continual_v2._prepare_discriminator_batch(
            mapped_discriminator, 
            continual_v2.clf_train_noisified_max_timesteps
        )
    )
    assert mapped_teacher is not None
    tf.debugging.assert_equal(mapped_replay, [True])
    continual_v2._preprocess_training = None
    continual_v2_history = continual_v2.fit_discriminator(
        x=new_v2_dataset, 
        epochs=1, 
        verbose=0
    )
    assert "clf_distil_loss" in continual_v2_history.history
    continual_v2_eval = continual_v2.evaluate_discriminator(
        x=new_v2_dataset, 
        network_name="raw", 
        return_dict=True, 
        verbose=0
    )
    assert "clf_distil_loss" in continual_v2_eval
    continual_v2_generator_history = continual_v2.fit_generator(
        x=new_v2_dataset, 
        epochs=1, 
        verbose=0
    )
    assert "noise_loss" in continual_v2_generator_history.history

    gen_history = wrapper.fit_generator(x=dataset, epochs=1, verbose=0)
    clf_history = wrapper.fit_discriminator(x=dataset, epochs=1, verbose=0)
    assert "noise_loss" in gen_history.history
    assert "classifier_loss" in clf_history.history
    gen_eval = wrapper.evaluate_generator(
        x=dataset, network_name="raw", return_dict=True, verbose=0
    )
    clf_eval = wrapper.evaluate_discriminator(
        x=dataset, network_name="raw", return_dict=True, verbose=0
    )
    assert "noise_loss" in gen_eval and "classifier_loss" in clf_eval
    both_eval = wrapper.evaluate(
        eval_both=True, x=dataset, network_name="raw", verbose=0
    )
    assert "noise_loss" in both_eval and "classifier_loss" in both_eval
    selected_eval = wrapper.evaluate(
        test_part="generator", x=dataset, network_name="raw", verbose=0
    )
    assert "noise_loss" in selected_eval
    try:
        wrapper.evaluate(
            test_part="unknown", x=dataset, network_name="raw", verbose=0
        )
    except ValueError:
        pass
    # Evaluation must reject an unsupported explicit V2 phase.
    else:
        raise AssertionError("Unknown V2 evaluation phases must fail")
    wrapper._switch_test_part("")
    try:
        wrapper.evaluate(x=dataset, network_name="raw", verbose=0)
    except ValueError:
        pass
    # Evaluation must reject an empty active phase when no override is supplied.
    else:
        raise AssertionError("V2 evaluation requires an explicit active phase")

    combined = wrapper.fit(
        {"x": dataset, "epochs": 1, "verbose": 0}, 
        {"x": dataset, "epochs": 1, "verbose": 0} 
    )
    assert "noise_loss" in combined and "classifier_loss" in combined
    progressive_gen = wrapper.fit_generator_progressively(
        stage_tasks=[{"timesteps": (1, 4)}], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        verbose=0 
    )
    assert len(progressive_gen.progressive_stages) == 1
    progressive_clf = wrapper.fit_discriminator_progressively(
        stage_tasks=[{"resolution": 4}], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        verbose=0 
    )
    assert len(progressive_clf.progressive_stages) == 1

    growing = make_wrapper(clf_vars_noise_part_ids=[-1])
    growth = growing._add_depths("vision_transformer_block")
    assert growth["network"] == {"before": 1, "added": 1, "after": 2}
    assert growing.clf_vars_noise_part_ids == [2]
    assert growing.clf_trainable_variables and growing.gen_trainable_variables
    growing._register_optimizer_variables()

    policy = DiffusionClassifierV2(
        network=make_network(), 
        mask_by_nulls=False, 
        p_uncond=0.0, 
        use_ema=False, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2, 
        trainable=False, 
        dtype="float64", 
        name="policy_classifier_v2" 
    )
    assert policy.name == "policy_classifier_v2"
    assert policy.trainable is False
    assert policy.dtype_policy.name == "float64"
    policy_config = policy.get_config()
    assert policy_config["clf_loss_coef"] == 1.0
    assert policy_config["clf_train_noisified_max_timesteps"] is None
    assert policy_config["clf_test_noisified_max_timesteps"] is None
    assert policy_config["name"] == "policy_classifier_v2"
    assert policy_config["trainable"] is False
    assert tf.keras.dtype_policies.get(policy_config["dtype"]).name == "float64"
    policy_clone = DiffusionClassifierV2.from_config(policy_config)
    assert policy_clone.network is not policy.network
    assert policy_clone.name == policy.name
    assert policy_clone.dtype_policy.name == "float64"

    for invalid_embeddings in ([-1], [5]):
        try:
            DiffusionClassifierV2(
                network=make_network(), 
                clf_vars_embedding_ids=invalid_embeddings, 
                mask_by_nulls=False, 
                test_steps=2 
            )
        except AssertionError:
            pass
        # Embedding selectors outside IDs 0 through 4 must be rejected.
        else:
            raise AssertionError("Invalid embedding variable IDs must fail")
    valid_final_depth = DiffusionClassifierV2(
        network=make_network(), 
        clf_vars_noise_part_ids=[1], 
        mask_by_nulls=False, 
        test_steps=2
    )
    assert valid_final_depth.clf_vars_noise_part_ids == [1]
    full_timestep_caps = DiffusionClassifierV2(
        network=make_network(), 
        clf_train_noisified_max_timesteps=-1, 
        clf_test_noisified_max_timesteps=-1, 
        mask_by_nulls=False, 
        test_steps=2
    )
    assert full_timestep_caps.clf_train_noisified_max_timesteps == 4
    assert full_timestep_caps.clf_test_noisified_max_timesteps == 4
    for invalid_depth_ids in ([0], [2], [-2]):
        try:
            DiffusionClassifierV2(
                network=make_network(), 
                clf_vars_noise_part_ids=invalid_depth_ids, 
                mask_by_nulls=False, 
                test_steps=2 
            )
        except AssertionError:
            pass
        # Noise-branch selectors must resolve to an existing one-based depth.
        else:
            raise AssertionError("Invalid main-depth variable IDs must fail")
    wrapper._train_part = "unknown"
    try:
        wrapper.train_step((images, classes))
    except ValueError:
        pass
    # Training dispatch must reject unsupported nonempty phase names.
    else:
        raise AssertionError("An unknown training phase must fail")
    wrapper._test_part = "unknown"
    try:
        wrapper.test_step((images, classes))
    except ValueError:
        pass
    # Test dispatch must reject unsupported nonempty phase names.
    else:
        raise AssertionError("An unknown test phase must fail")

    tf.keras.backend.clear_session()
    return {"DiffusionClassifierV2": "passed"}


class DiffusionClassifierV2SelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiffusionClassifierV2": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
