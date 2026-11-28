"""Regression checks for DiffusionClassifier through its production model API."""

import unittest
from diffusion.models.wrapper.diffusion_classifier import (
    DiffusionClassifier, 
    tf
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Run CPU-small joint diffusion/classification wrapper tests.

    Creates real tiny networks and runs eager training/evaluation on synthetic
    float32 image batches; no dataset download is needed. Clears the global Keras
    session before starting, sets TensorFlow's global seed to 106, and clears
    the session again on successful completion. It does not restore the previous
    random state. Assertion or TensorFlow failures stop the remaining checks.

    Args:
        None.

    Returns:
        dict[str, str]: ``{"DiffusionClassifier": "passed"}`` after masking,
        conditional/unconditional, ensemble, auxiliary-loss, metric,
        optimization, evaluation, progressive-growth, and rejection checks.

    Raises:
        AssertionError: A numerical/state assertion fails or an invalid-input probe
                unexpectedly succeeds. TensorFlow execution errors propagate unchanged.
    """

    tf.keras.backend.clear_session()
    tf.random.set_seed(106)


    from diffusion.models.transformer.di_t_classifier import DiTClassifier


    def make_network(**overrides: object) -> DiTClassifier:
        """Construct a fresh tiny classifier network with safe mutable IDs.

        Creates new configuration containers on every call. Overrides replace their
        corresponding defaults as a whole, so nested mappings are not deep-merged.
        The default build uses two classes, CFG, four diffusion steps, 4x4 one-channel
        images, 2x2 patches, embedding width four, one attention head, and MLP ratio one.

        The default encoder has one block; the classifier uses one attention head
        and MLP ratio one. Fresh feature_aggregation_ids_dict={1: (-1,)} and
        clf_connection_ids_dict={-1: (-1,)} isolate mutable routing configuration
        between fixtures. Remaining DiTClassifier options keep their own defaults.

        Args:
            **overrides (object): Values replacing classifier-network defaults.

        Returns:
            DiTClassifier: A built raw classifier network.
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


    def make_wrapper(**overrides: object) -> DiffusionClassifier:
        """Construct and compile a fresh tiny classifier wrapper.

        Uses a supplied network override when present, otherwise the tiny factory
        network. A factory network is eagerly constructed while resolving that
        override even when a supplied network wins. The wrapper defaults to EMA
        evaluation, a linear schedule, two sampling steps, and eager Adam(1e-3)
        optimization with mean squared error. Overrides replace wrapper options
        before construction; compilation options are fixed by this fixture.

        Sets wrapper seed 37 and p_uncond=1.0 so every training conditioning label
        is dropped unless the caller supplies a different dropout probability.

        Args:
            **overrides (object): Wrapper arguments replacing test defaults.

        Returns:
            DiffusionClassifier: An eagerly compiled wrapper.
        """

        network = overrides.pop("network", make_network())
        config = {
            "network": network, 
            "preprocess_type": None, 
            "use_ema": True, 
            "test_network_name": "ema", 
            "scheduler_name": "linear", 
            "test_steps": 2, 
            "p_uncond": 1.0, 
            "seed": 37, 
            **overrides
        }
        wrapper = DiffusionClassifier(**config)
        wrapper.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3), 
            loss="mse", 
            run_eagerly=True 
        )

        return wrapper


    wrapper = make_wrapper(mask_by_nulls=True, mask_by_t_threshold=True)
    assert wrapper.mask_by_nulls and wrapper.mask_by_t_threshold
    assert int(wrapper.filter_t_threshold) == 2
    assert abs(float(wrapper.clf_loss_coef) - 8.6e-3) < 1e-7
    assert wrapper.use_clf_kl_loss is False
    assert wrapper.use_clf_ctr_loss is False
    assert wrapper.ensemble_loss_fn is None
    assert [metric.name for metric in wrapper.metrics][-8:] == [
        "classifier_loss", "clf_kl_loss", "clf_ctr_loss", "clf_distil_loss", 
        "total_accuracy", "classifier_accuracy", "clf_ctr_accuracy", 
        "clf_distil_acc"
    ]

    threshold_only = make_wrapper(
        mask_by_nulls=False, 
        mask_by_t_threshold=True, 
        mask_t_percentage=25, 
        p_uncond=0.0 
    )
    assert threshold_only.mask_by_nulls is False
    assert threshold_only.mask_by_t_threshold is True
    assert int(threshold_only.filter_t_threshold) == 0
    empty_threshold = make_wrapper(
        mask_by_nulls=False, 
        mask_t_percentage=0, 
        p_uncond=0.0 
    )
    full_threshold = make_wrapper(
        mask_by_nulls=False, 
        mask_t_percentage=100, 
        p_uncond=0.0 
    )
    assert int(empty_threshold.filter_t_threshold) == -1
    assert int(full_threshold.filter_t_threshold) == 3

    images = tf.reshape(tf.linspace(-1.0, 1.0, 32), (2, 4, 4, 1))
    classes = tf.constant([0, 1], dtype=tf.uint8)
    t = tf.constant([0, 3], dtype=tf.int32)
    x_t, _, _ = wrapper.noisify(images, t=t, seed=41)
    cond_labels = tf.constant([1, 2], dtype=tf.uint8)
    null_labels = tf.zeros_like(cond_labels)
    conditional_only = wrapper.call_network(
        x_t, t, cond_labels, null_labels, scale=None, 
        network_name="raw", training=False
    )
    assert len(conditional_only) == 6
    assert conditional_only[0][0].shape == images.shape
    assert conditional_only[0][1] is None
    assert conditional_only[3][0].shape == (2, 2)
    both = wrapper.call_network(
        x_t, t, cond_labels, null_labels, scale=2.0, 
        network_name="raw", training=False
    )
    assert all(pair[1] is not None for pair in both)

    mask = tf.constant([1.0, 0.0])
    clf_values = wrapper.compute_clf_kl_ctr_distil_loss(
        classes, 
        both[3][0], both[5][0], both[4][0], 
        classes_pred_u=both[3][1], 
        clf_z_vals_list_u=both[5][1], 
        clf_regs_list_u=both[4][1], 
        clf_loss_mask=mask, 
        clf_train_type="cond" 
    )
    assert len(clf_values) == 8 and float(clf_values[1]) >= 0.0
    empty_values = wrapper.compute_clf_kl_ctr_distil_loss(
        classes, 
        both[3][0], both[5][0], both[4][0], 
        classes_pred_u=both[3][1], 
        clf_z_vals_list_u=both[5][1], 
        clf_regs_list_u=both[4][1], 
        clf_loss_mask=tf.zeros(tuple([2])), 
        clf_train_type="uncond"
    )
    assert float(empty_values[1]) == 0.0

    # KL/token epoch means and token accuracy must follow their row masks.
    wrapper.get_clf_results_dict(
        tf.constant(0.), 
        classes, 
        tf.constant([[1., 0.], [0., 1.]]), 
        clf_acc_mask=tf.constant([True, False]), 
        clf_kl_loss=tf.constant(0.), 
        clf_ctr_loss=tf.constant(0.), 
        clf_ctr_preds=tf.constant([[1., 0.], [1., 0.]]), 
        clf_ctr_mask=tf.constant([True, False]), 
        use_total_loss=False, 
        use_kl_loss=True, 
        use_ctr_loss=True, 
        use_clf_distil_loss=False
    )
    masked_token_metrics = wrapper.get_clf_results_dict(
        tf.constant(0.), 
        classes, 
        tf.constant([[1., 0.], [0., 1.]]), 
        clf_acc_mask=tf.constant([True, True]), 
        clf_kl_loss=tf.constant(1.), 
        clf_ctr_loss=tf.constant(1.), 
        clf_ctr_preds=tf.constant([[1., 0.], [0., 1.]]), 
        clf_ctr_mask=tf.constant([True, True]), 
        use_total_loss=False, 
        use_kl_loss=True, 
        use_ctr_loss=True, 
        use_clf_distil_loss=False
    )
    tf.debugging.assert_near(
        masked_token_metrics[wrapper.clf_ctr_accuracy_tracker.name], 
        1.
    )
    tf.debugging.assert_near(
        masked_token_metrics[wrapper.clf_kl_loss_tracker.name], 
        2. / 3.
    )
    tf.debugging.assert_near(
        masked_token_metrics[wrapper.clf_ctr_loss_tracker.name], 
        2. / 3.
    )
    for metric in wrapper.metrics:
        metric.reset_state()

    scoped_ctr = make_wrapper(clf_acc_coef=0., ctr_acc_coef=1.)
    scoped_ctr_results = scoped_ctr.get_clf_results_dict(
        tf.constant(0.), 
        classes, 
        tf.constant([[1., 0.], [1., 0.]]), 
        clf_ctr_loss=tf.constant(0.), 
        clf_ctr_preds=tf.constant([[1., 0.], [0., 1.]]), 
        clf_ctr_mask=tf.constant([True, False]), 
        use_total_loss=False, 
        use_kl_loss=False, 
        use_ctr_loss=True, 
        use_clf_distil_loss=False
    )
    tf.debugging.assert_near(
        scoped_ctr_results[scoped_ctr.total_accuracy_tracker.name], 
        # Scope selects the head diagnostic; both label-free auxiliary predictions are correct.
        1.
    )

    train_results = wrapper.train_step((images, classes))
    assert {
        "loss", "noise_loss", "classifier_loss", "classifier_accuracy"
    } <= set(train_results)
    test_results = wrapper.test_step((images, classes))
    assert {
        "loss", "noise_loss", "image_loss", "classifier_loss", 
        "classifier_accuracy"
    } <= set(test_results)
    separate_noise_wrapper = make_wrapper(
        mask_by_nulls=True, 
        show_separate_noise_losses=True
    )
    separate_noise_results = separate_noise_wrapper.train_step(
        (images, classes)
    )
    assert {
        "total_noise_loss", "cond_noise_loss", "uncond_noise_loss", 
        "classifier_loss"
    } <= set(separate_noise_results)
    assert "noise_loss" not in separate_noise_results
    dataset = tf.data.Dataset.from_tensor_slices((images, classes)).batch(2)
    history = wrapper.fit(dataset, epochs=1, verbose=0)
    assert len(history.history["classifier_loss"]) == 1
    evaluation = wrapper.evaluate(
        dataset, network_name="raw", return_dict=True, verbose=0
    )
    assert "classifier_accuracy" in evaluation

    try:
        DiffusionClassifier(
            network=make_network(clf_distil_token_type="new_weight"), 
            clf_distil_loss_coef=1.0, 
            mask_by_nulls=False, 
            p_uncond=0.0, 
            use_ema=False, 
            test_network_name="raw", 
            test_steps=2
        )
    except AssertionError:
        pass
    # An enabled token-distillation objective must reject a missing required teacher.
    else:
        raise AssertionError(
            "A configured token objective requires a teacher by default."
        )

    positional_teacher = make_network()
    positional_compatibility = DiffusionClassifier(
        teacher_network=positional_teacher, 
        clf_distil_type="soft", 
        mask_by_nulls=False, 
        network=make_network(), 
        use_ema=False, 
        test_network_name="raw", 
        test_steps=2
    )
    assert positional_compatibility.teacher_network is positional_teacher
    assert positional_compatibility.clf_distil_type == "soft"
    assert positional_compatibility.mask_by_nulls is False
    assert positional_compatibility.defer_teacher is True

    mismatched_teacher_wrapper = make_wrapper(
        scheduler_name="quadratic", 
        mask_by_nulls=False, 
        p_uncond=0.0
    )
    try:
        DiffusionClassifier(
            teacher_network=mismatched_teacher_wrapper, 
            network=make_network(clf_distil_token_type="new_weight"), 
            preprocess_type=None, 
            clf_distil_loss_coef=1., 
            mask_by_nulls=False, 
            p_uncond=0.0, 
            use_ema=False, 
            test_network_name="raw", 
            scheduler_name="linear", 
            test_steps=2
        )
    except ValueError as error:
        assert "scheduler_name must match" in str(error)
    # Classifier teachers must not discard incompatible wrapper schedule metadata.
    else:
        raise AssertionError(
            "A classifier-only wrapper teacher must keep schedule metadata."
        )

    continual_student = make_wrapper(
        network=make_network(
            num_classes=None, 
            clf_distil_token_type="new_weight"
        ), 
        defer_teacher=True, 
        noise_distil_loss_coef=1.0, 
        clf_distil_loss_coef=1.0, 
        mask_by_nulls=False, 
        p_uncond=0.0
    )
    assert continual_student.teacher_network is None
    assert continual_student.use_clf_distil_loss is False
    assert continual_student.map_preprocess is False
    assert continual_student.accuracy_tracker.name == "cls_token_accuracy"
    assert continual_student.get_config()["defer_teacher"] is True
    assert "teacher_network" not in continual_student.get_config()

    try:
        continual_student.set_teacher_network(tf.keras.Sequential())
    except ValueError:
        pass
    # A single-output image teacher cannot supervise both class and noise objectives.
    else:
        raise AssertionError(
            "Combined noise and class distillation requires a compatible multi-output teacher."
        )
    external_teacher = make_network()
    continual_student.set_teacher_network(external_teacher)
    tf.debugging.assert_equal(
        continual_student._mask_unknown_teacher_labels(classes), 
        classes
    )
    continual_student.set_teacher_network(None)

    continual_student._check_new_labels(y=classes, verbose=False)
    continual_student._add_depths({
        "classifier": "vision_transformer_block"
    })
    continual_student.set_current_resolution(8)
    teacher = continual_student.snapshot_teacher_network("ema")
    assert teacher is not continual_student.ema_network
    assert teacher.num_classes == 2
    assert teacher.clf_depth == continual_student.network.clf_depth == 2
    assert teacher._current_resolution == 8
    assert teacher.trainable is False and not teacher.trainable_weights
    assert {
        id(weight) for weight in teacher.weights
    }.isdisjoint({
        id(weight) for weight in continual_student.ema_network.weights
    })

    snapshot_images = tf.image.resize(images, (8, 8))
    snapshot_times = tf.zeros(tuple([2]), dtype=tf.int32)
    snapshot_labels = tf.constant([1, 2], dtype=tf.uint8)
    source_outputs = continual_student.ema_network(
        (snapshot_images, snapshot_times, snapshot_labels), 
        training=False
    )
    teacher_outputs = teacher(
        (snapshot_images, snapshot_times, snapshot_labels), 
        training=False
    )
    for output_name in ("noises", "classes", "distil_classes"):
        tf.debugging.assert_near(
            source_outputs[output_name], 
            teacher_outputs[output_name]
        )

    continual_student._check_new_labels(
        y=tf.constant([2], dtype=tf.uint8), 
        verbose=False
    )
    student_weight_ids = {
        id(weight) for weight in continual_student.weights
    }
    continual_student.train_function = object()
    continual_student.test_function = object()
    continual_student.set_teacher_network(teacher)
    assert {
        id(weight) for weight in continual_student.weights
    } == student_weight_ids
    assert student_weight_ids.isdisjoint({
        id(weight) for weight in teacher.weights
    })
    tf.debugging.assert_equal(
        continual_student._mask_unknown_teacher_labels(
            tf.constant([1, 3], dtype=tf.uint8)
        ), 
        tf.constant([1, 0], dtype=tf.uint8)
    )
    assert continual_student.use_clf_distil_loss
    assert continual_student.use_classifier_distil
    assert continual_student.accuracy_tracker.name == "cls_token_accuracy"
    assert continual_student.map_preprocess
    assert continual_student.train_function is None
    assert continual_student.test_function is None

    new_task_images = images[:1]
    new_task_classes = tf.constant([2], dtype=tf.uint8)
    prepared_distillation = continual_student.prep_inputs_map(
        new_task_images, 
        new_task_classes
    )
    assert len(prepared_distillation) == 10
    assert prepared_distillation[-1].shape == (1, 2)
    distil_step = continual_student.train_step(prepared_distillation)
    assert {
        "noise_distil_loss", "clf_distil_loss", "clf_distil_acc"
    } <= set(distil_step)

    new_task_dataset = tf.data.Dataset.from_tensor_slices((
        new_task_images, 
        new_task_classes
    )).batch(1)
    distil_progressive = continual_student.fit_progressively(
        stage_tasks=[{"resolution": 8}], 
        x=new_task_dataset, 
        validation_data=new_task_dataset, 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        verbose=0
    )
    assert len(distil_progressive.progressive_stages) == 1
    continual_student.set_teacher_network(None)
    assert continual_student.teacher_network is None
    assert continual_student.use_clf_distil_loss is False
    assert continual_student.map_preprocess is False

    from diffusion.models.transformer.di_t_encoder_decoder_classifier import (
        DiTEncoderDecoderClassifier
    )


    composite_network = DiTEncoderDecoderClassifier(
        encoder_kwargs={
            "num_classes": None, 
            "use_cfg": True, 
            "timesteps": 4, 
            "image_size": 4, 
            "channels": 1, 
            "patch_size": 2, 
            "dim": 4, 
            "depth": 0, 
            "mha_num_heads": 1, 
            "vit_block_mlp_ratio": 1.0, 
            "feature_aggregation_ids_dict": {1: tuple([-1])}, 
            "clf_connection_ids_dict": {-1: tuple([-1])}, 
            "clf_distil_token_type": "new_weight"
        }, 
        decoder_kwargs={
            "depth": 0, 
            "shift_inputs": False, 
            "use_unpatchify": True
        }
    )
    composite_student = make_wrapper(
        network=composite_network, 
        defer_teacher=True, 
        clf_distil_loss_coef=1.0, 
        mask_by_nulls=False, 
        p_uncond=0.0, 
        use_ema=False, 
        test_network_name="raw"
    )
    composite_student._check_new_labels(y=classes, verbose=False)
    # Reproduce a valid clone whose nested decoder has a different runtime name.
    composite_student.network.decoder._name = "past_runtime_decoder"
    composite_teacher = composite_student.snapshot_teacher_network("raw")
    assert len(composite_teacher.weights) == len(
        composite_student.network.weights
    )
    composite_inputs = (
        images, 
        tf.zeros(tuple([2]), dtype=tf.int32), 
        tf.constant([1, 2], dtype=tf.uint8)
    )
    composite_source_outputs = composite_student.network(
        composite_inputs, 
        training=False
    )
    composite_teacher_outputs = composite_teacher(
        composite_inputs, 
        training=False
    )
    for output_name in ("noises", "classes", "distil_classes"):
        tf.debugging.assert_near(
            composite_source_outputs[output_name], 
            composite_teacher_outputs[output_name]
        )

    unmasked = make_wrapper(
        mask_by_nulls=False, 
        mask_by_t_threshold=False, 
        p_uncond=0.0 
    )
    assert "classifier_loss" in unmasked.train_step((images, classes))
    unconditional = make_wrapper(
        clf_train_type="uncond", 
        train_cfg_scale=1.0, 
        mask_by_nulls=False 
    )
    unconditional_results = unconditional.train_step((images, classes))
    assert "classifier_loss" in unconditional_results

    ensemble = make_wrapper(
        use_ensemble_loss_instead=True, 
        mask_by_nulls=False 
    )
    assert ensemble.ensemble_loss_fn is not None
    assert ensemble.ensemble_loss_fn.network is ensemble.network
    ensemble_predictions = ensemble.compute_clf_kl_ctr_distil_loss(
        classes, 
        both[3][0], both[5][0], both[4][0], 
        x0=images, 
        training=False 
    )[5]
    assert ensemble_predictions.shape == (2, 2)
    tf.debugging.assert_near(
        tf.reduce_sum(ensemble_predictions, axis=-1), 
        tf.ones(tuple([2])), atol=1e-5
    )
    assert "classifier_loss" in ensemble.test_step((images, classes))

    auxiliary_network = make_network(
        clf_depth=2, 
        clf_vit_block_ids=[], 
        clf_reshaper_ids_dict={1: "flatten", 2: "unflatten"}, 
        clf_reshaper_kwargs={"add_kl": True, "latent_dim_ratio": [1.0]}, 
        clf_cls_token_regularizer_ids=[None], 
        force_global_avg_pooling=True 
    )
    auxiliary = make_wrapper(
        network=auxiliary_network, 
        kl_loss_coef=0.01, 
        ctr_loss_coef=0.01, 
        mask_by_nulls=False 
    )
    assert auxiliary.use_clf_kl_loss and auxiliary.use_clf_ctr_loss
    auxiliary_outputs = auxiliary.network(
        (x_t, t, cond_labels), 
        full_return=True, 
        training=False
    )
    auxiliary_losses = auxiliary.compute_clf_kl_ctr_distil_loss(
        classes, 
        auxiliary_outputs["classes"], 
        auxiliary_outputs["clf_z_vals_list"], 
        auxiliary_outputs["clf_regs_list"] 
    )
    assert float(auxiliary_losses[2]) >= 0.0
    assert float(auxiliary_losses[3]) >= 0.0
    auxiliary_metrics = auxiliary.get_clf_results_dict(
        auxiliary_losses[1], classes, 
        auxiliary_losses[5], 
        total_loss=auxiliary_losses[0], 
        clf_kl_loss=auxiliary_losses[2], 
        clf_ctr_loss=auxiliary_losses[3], 
        clf_ctr_preds=auxiliary_losses[6]
    )
    assert {"clf_kl_loss", "clf_ctr_loss", "clf_ctr_accuracy"} <= set(
        auxiliary_metrics
    )
    auxiliary_test = auxiliary.test_step((images, classes))
    assert {"clf_kl_loss", "clf_ctr_loss", "clf_ctr_accuracy"} <= set(
        auxiliary_test
    )

    from diffusion.models.transformer.diffusion_transformer import DiffusionTransformer


    raw_network = DiffusionTransformer(
        num_classes=2, 
        use_cfg=True, 
        timesteps=4, 
        image_size=4, 
        channels=1, 
        patch_size=2, 
        dim=4, 
        depth=0, 
        mha_num_heads=1, 
        vit_block_mlp_ratio=1.0 
    )
    metadata_free = DiffusionClassifier(
        network=raw_network, 
        mask_by_nulls=False, 
        use_ema=False, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2 
    )
    assert metadata_free.use_clf_kl_loss is None
    assert metadata_free.use_clf_ctr_loss is None

    progressive = make_wrapper(mask_by_nulls=False)
    progressive_history = progressive.fit_progressively(
        stage_tasks=[
            {"depth": {"classifier": "vision_transformer_block"}}, 
            {"depth": {"classifier": "vision_transformer_block"}}
        ], 
        x=dataset, 
        stages_verbose=False, 
        stage_epochs=1, 
        final_epochs=0, 
        verbose=0 
    )
    first_record, second_record = progressive_history.progressive_stages
    assert first_record["classifier_depth"] == 1
    assert first_record["post_classifier_depth"] == 2
    assert first_record["depth_growth"]["classifier"]["added"] == 1
    assert second_record["classifier_depth"] == 2
    assert second_record["post_classifier_depth"] == 3
    assert second_record["depth_growth"]["classifier"]["added"] == 1

    branch_growth = make_wrapper(mask_by_nulls=False)
    network_growth = branch_growth._add_depths({
        "network": "vision_transformer_block", 
        "classifier": [] 
    })
    assert network_growth["network"]["added"] == 1
    assert network_growth["classifier"]["added"] == 0
    both_growth = branch_growth._add_depths({
        "network": "vision_transformer_block", 
        "classifier": "vision_transformer_block" 
    })
    assert both_growth["network"]["added"] == 1
    assert both_growth["classifier"]["added"] == 1

    policy = DiffusionClassifier(
        network=make_network(), 
        mask_by_nulls=False, 
        use_ema=False, 
        test_network_name="raw", 
        scheduler_name="linear", 
        test_steps=2, 
        trainable=False, 
        dtype="float64", 
        name="policy_classifier_wrapper" 
    )
    assert policy.name == "policy_classifier_wrapper"
    assert policy.trainable is False
    assert policy.dtype_policy.name == "float64"
    policy_config = policy.get_config()
    assert policy_config["mask_t_percentage"] == 70
    assert policy_config["name"] == "policy_classifier_wrapper"
    assert policy_config["trainable"] is False
    assert tf.keras.dtype_policies.get(policy_config["dtype"]).name == "float64"
    policy_clone = DiffusionClassifier.from_config(policy_config)
    assert policy_clone.network is not policy.network
    assert policy_clone.name == policy.name
    assert policy_clone.dtype_policy.name == "float64"

    for kwargs in (
        {"mask_by_nulls": True, "p_uncond": 0.0}, 
        {"mask_t_percentage": -1, "mask_by_nulls": False}, 
        {"mask_t_percentage": 101, "mask_by_nulls": False}, 
        {"clf_loss_coef": -1., "mask_by_nulls": False}, 
        {"clf_distil_loss_coef": float("nan"), "mask_by_nulls": False}, 
        {"clf_acc_coef": float("inf"), "mask_by_nulls": False}, 
        {"clf_train_type": "unknown", "mask_by_nulls": False}, 
        {
            "clf_train_type": "uncond", "train_cfg_scale": None, 
            "mask_by_nulls": False
        }
    ):
        try:
            DiffusionClassifier(
                network=make_network(), test_steps=2, **kwargs
            )
        except AssertionError:
            pass
        # Invalid classifier masks, coefficients, or branch selectors must be rejected.
        else:
            raise AssertionError(f"Expected invalid classifier wrapper: {kwargs}")
    try:
        wrapper.get_clf_results_dict(
            tf.constant(1.0), classes, both[3][0], 
            use_total_loss=True
        )
    except AssertionError:
        pass
    # Enabled total-loss tracking must reject a missing classifier total.
    else:
        raise AssertionError("Missing requested total loss must fail")
    try:
        wrapper.get_clf_results_dict(
            tf.constant(1.0), classes, both[3][0], 
            use_kl_loss=True
        )
    except AssertionError:
        pass
    # Enabled classifier KL tracking must reject a missing KL scalar.
    else:
        raise AssertionError("Missing requested classifier KL loss must fail")
    try:
        wrapper.get_clf_results_dict(
            tf.constant(1.0), classes, both[3][0], 
            use_ctr_loss=True
        )
    except AssertionError:
        pass
    # Enabled classifier-token tracking must reject missing token-loss inputs.
    else:
        raise AssertionError("Missing requested classifier token loss must fail")

    tf.keras.backend.clear_session()

    return {"DiffusionClassifier": "passed"}


class DiffusionClassifierSelfTestCase(DiffusionSelfTestCase):
    """Expose the preserved model regression suite to unittest discovery."""

    def test_model_self_tests(self) -> None:
        """Require the complete production-class pass mapping."""

        self.assertEqual(run_self_tests(), {"DiffusionClassifier": "passed"})


# Run this test module through unittest when invoked directly.
if __name__ == "__main__":
    unittest.main()
