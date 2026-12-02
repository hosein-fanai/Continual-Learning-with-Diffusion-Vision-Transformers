"""Single-Config continual learning and its bounded training contracts.

The categorical matrix checks all sixteen independent noise/classifier teacher
choices for both wrapper versions. Small two-task executions additionally cover
all six model combinations and the current-only/opposite-role lifecycle edges; they use
synthetic CIFAR-shaped rows and never download data or establish benchmark scores.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import gc
import io
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from autoencoder import VariationalAutoencoder
from common.config import Config, load_config, save_config
from common.current_task_teacher import make_current_task_teacher
from common.model_builder import get_model
from common.runtime import configure_runtime
from common.trainer import main
from diffusion import DiffusionClassifier, DiffusionClassifierV2, DiffusionModel, DiffusionTransformer


_RECIPES = (
    "continual_dit_dnn", "continual_dit_cnn", "continual_vae_dnn", 
    "continual_vae_cnn", "continual_dit_clf_v1", "continual_dit_clf_v2"
)
_ROLES = {"none": (0., 0.), "previous": (1., 0.), "current": (0., 1.), "all": (1., 1.)}


def _set_roles(config: Config, noise: str, classifier: str) -> None:
    """Apply independently selected teacher weights through existing YAML fields."""

    wrapper = config.model.wrapper_kwargs
    for objective, role in (("noise", noise), ("clf", classifier)):
        previous, current = _ROLES[role]
        wrapper[objective + "_distil_loss_coef"] = 0. if role == "none" else .1
        wrapper["previous_teacher_" + objective + "_loss_weight"] = previous
        wrapper["current_teacher_" + objective + "_loss_weight"] = current
    config.continually_learn.use_distillation = noise != "none" or classifier != "none"
    config.continually_learn.dual_teacher_distillation = any(
        _ROLES[role][1] > 0. for role in (noise, classifier)
    )


def _tiny_config(recipe: str, root: Path) -> Config:
    """Configure a replay generator and classifier directly on a two-task CIFAR stream."""

    generator, classifier = recipe.removeprefix("continual_").split("_", 1)
    attached = classifier.startswith("clf_")
    config = Config(
        dataset={"name": "cifar10"}, 
        model={"name": "dit_classifier" if attached else {"dit": "diffusion_transformer", "vae": "vae"}[generator], 
               "classifier_name": "dnn" if attached else classifier}, 
        continually_learn={"use_generative_model_classifier": attached, "return_details": True, 
                           "experiment_phase": "development", "replay_budget_mode": "fixed_total", 
                           "generative_model_kwargs": {"train_num": -1, "samples_per_class": 2}, 
                           "plot_results": False, "show_generated_images": False}, 
        optimizer={"schedule": "constant"}, 
        reporting={"save_final_images": False, "save_final_gifs": False, "save_history_plot": False, 
                   "run_valset_eval": True, "run_trainset_eval": False}, 
        training={"task": "continual", "save_gifs": False, "report_every_epoch": False}
    )
    config.dataset.batch_size = 8
    config.dataset.validation_ratio = .25
    config.dataset.shuffle_buffer = 32
    config.model.show_network_summary = False
    config.model.classifier_kwargs = {
        "architecture_kwargs": {"hidden_dims": [4]} if config.model.classifier_name == "dnn" else {
            "conv_filters": [2], "conv_depths": [1], "kernel_size": 3, "first_kernel_size": 3
        }, 
        "compile_args": {"run_eagerly": True, "jit_compile": False}
    }
    # VAE owns flattened RGB vectors; the external classifier retains its own geometry.
    if config.model.name == "vae":
        config.model.kwargs.update(conditioned=True, latent_dim=2, hiddens_dims=[4], 
                                   hiddens_kwargs={"actv": "relu", "use_batch_norm": False}, last_activation="sigmoid")
    # Native diffusion models keep the recipe's wrapper and grow a dynamic vocabulary.
    else:
        config.model.kwargs.update(
            image_size=32, channels=3, patch_size=16, dim=4, depth=1, mha_num_heads=1, 
            vit_block_mlp_ratio=1., timesteps=4, num_classes=None, use_cfg=True
        )
        # The classifier branch is absent from generator-only DiT recipes.
        if attached:
            config.model.wrapper_name = "diffusion_classifier_v2" if classifier == "clf_v2" else "diffusion_classifier"
            config.model.kwargs.update(clf_depth=1, clf_mha_num_heads=1, clf_vit_block_mlp_ratio=1., classifier_mlp_ratio=1)
            config.model.wrapper_kwargs.update(clf_distil_type="soft", clf_distil_temperature=2., 
                                               clf_distil_scope="old_classes", dual_teacher_scope="task", 
                                               clf_train_class_input_type="null_class_only", mask_by_nulls=False)
            _set_roles(config, "previous", "previous")
        config.model.wrapper_kwargs.update(
            use_ema=False, test_network_name="raw", test_steps=2, scheduler_name="linear", p_uncond=0.
        )
    config.model.kwargs["compile_args"] = {"run_eagerly": True, "jit_compile": False}
    config.optimizer.name = "sgd"
    config.optimizer.initial_learning_rate = .001
    config.training.epochs = 1
    config.training.results_path = str(root / recipe)
    config.training.save_weights = False
    config.training.verbose = 0
    config.training.seed = 953
    config.training.deterministic_ops = True
    config.continually_learn.seed = 953
    config.continually_learn.class_num = 4
    config.continually_learn.class_order = [2, 0, 3, 1]
    config.continually_learn.task_groups = [[2, 0], [3, 1]]
    config.continually_learn.replay_old_examples = 4
    config.continually_learn.replay_generation_batch_size = 4
    config.continually_learn.optimizer_steps_per_epoch = 1
    config.continually_learn.save_task_checkpoints = False
    config.reporting.save_csv = False
    return config


def _pixels() -> tuple:
    """Provide disjoint raw train/test RGB images through the genuine CIFAR loader."""

    labels = np.repeat(np.arange(4, dtype="uint8"), 8)
    images = np.broadcast_to((labels * 48 + np.arange(len(labels)) % 8)[:, None, None, None], 
                             (len(labels), 32, 32, 3)).astype("uint8").copy()
    test_labels = np.repeat(np.arange(4, dtype="uint8"), 4)
    test_images = np.broadcast_to((test_labels * 48 + 12)[:, None, None, None], 
                                  (len(test_labels), 32, 32, 3)).copy()
    return (images, labels[:, None]), (test_images, test_labels[:, None])


class ContinualExperimentConfigTests(unittest.TestCase):
    """Exercise standalone serialized recipes without remote artifacts or downloads."""

    def tearDown(self) -> None:
        """Release each bounded model and leave the default precision policy intact."""

        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("float32")
        gc.collect()

    def assert_factory(self, config: Config, bundle: dict) -> None:
        """Verify actual factory classes, geometry and independent optimizer ownership."""

        generator = bundle["generative_model"]
        classifier = bundle["classifier"]
        self.assertEqual(bundle["classifier_name"], config.model.classifier_name)
        expected_shape = (None, 3072) if config.model.classifier_name == "dnn" else (None, 32, 32, 3)
        self.assertEqual(classifier.input_shape, expected_shape)
        self.assertIsNot(classifier.optimizer, generator.optimizer)
        # Conditional VAE replay must not expose the unsupported attached VAE classifier.
        if config.model.name == "vae":
            self.assertIsInstance(generator, VariationalAutoencoder)
            self.assertTrue(generator.conditioned)
            self.assertEqual(generator.class_num, 4)
        # Plain DiT replay owns no attached class objective.
        elif config.model.name == "diffusion_transformer":
            self.assertIs(type(generator), DiffusionModel)
            self.assertIsInstance(generator.network, DiffusionTransformer)
            self.assertTrue(generator.network.dynamic_num_classes)
        # Classifier wrapper selection must survive transport independently of the raw family.
        else:
            expected = DiffusionClassifierV2 if config.model.wrapper_name.endswith("_v2") else DiffusionClassifier
            self.assertIs(type(generator), expected)
            self.assertTrue(generator.network.dynamic_num_classes)
            # V2 maintains separate optimizer iterations for its disjoint phase groups.
            if isinstance(generator, DiffusionClassifierV2):
                self.assertIsNot(generator.gen_optimizer, generator.clf_optimizer)

    def test_all_six_recipes_reach_the_correct_factory_paths(self) -> None:
        """Build the actual configured families with small compatible architecture widths."""

        with tempfile.TemporaryDirectory() as directory:
            for recipe in _RECIPES:
                with self.subTest(recipe=recipe):
                    configure_runtime(dtype_policy="float32", deterministic_ops=True, seed=953)
                    config = _tiny_config(recipe, Path(directory))
                    bundle = get_model(config)
                    self.assert_factory(config, bundle)
                    del bundle
                    self.tearDown()

    def test_all_sixteen_role_pairs_round_trip_and_build_both_versions(self) -> None:
        """Exhaust independent none/previous/current/all selectors using real factories."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for version, noise, classifier in itertools.product(("v1", "v2"), _ROLES, _ROLES):
                with self.subTest(version=version, noise=noise, classifier=classifier):
                    configure_runtime(dtype_policy="float32", deterministic_ops=True, seed=953)
                    config = _tiny_config("continual_dit_clf_" + version, root)
                    _set_roles(config, noise, classifier)
                    saved = root / "roles.yaml"
                    save_config(config, saved)
                    config = load_config(saved)
                    self.assertEqual(config.continually_learn.use_distillation, noise != "none" or classifier != "none")
                    self.assertEqual(config.continually_learn.dual_teacher_distillation, 
                                     any(_ROLES[role][1] for role in (noise, classifier)))
                    bundle = get_model(config)
                    self.assert_factory(config, bundle)
                    student = bundle["generative_model"]
                    for objective, role in (("noise", noise), ("clf", classifier)):
                        self.assertAlmostEqual(getattr(student, objective + "_distil_loss_coef"), 
                                               0. if role == "none" else .1)
                        for position, teacher in enumerate(("previous", "current")):
                            self.assertEqual(getattr(student, teacher + "_teacher_" + objective + "_loss_weight"), 
                                             _ROLES[role][position])
                    # A current role must create its independent teacher from this single recipe.
                    if config.continually_learn.dual_teacher_distillation:
                        student._check_new_labels(y=np.asarray([0, 1]), verbose=0)
                        teacher, columns = make_current_task_teacher(student, [0, 1], seed=954)
                        self.assertEqual(columns, [0, 1])
                        self.assertIsNot(student.optimizer, teacher.optimizer)
                        self.assertEqual(float(teacher.noise_loss_coef) > 0., _ROLES[noise][1] > 0.)
                        self.assertEqual(float(teacher.clf_loss_coef) > 0., _ROLES[classifier][1] > 0.)
                        del teacher
                    del student, bundle
                    self.tearDown()

    def run_two_tasks(self, config: Config) -> dict:
        """Run the public configured pipeline against synthetic CIFAR training rows."""

        with patch("tensorflow.keras.datasets.cifar10.load_data", side_effect=_pixels), redirect_stdout(io.StringIO()):
            result = main(config)
        details = result["model"]["continual_details"]
        self.assertEqual(details["next_task_index"], 2)
        self.assertEqual(details["task_classes"], [[2, 0], [3, 1]])
        self.assertFalse(details["test_evaluated"])
        matrix = np.asarray(details["validation_accuracy_matrix"])
        self.assertEqual(matrix.shape, (2, 2))
        self.assertTrue(np.isfinite(matrix[np.tril_indices(2)]).all())
        self.assertTrue(np.isnan(matrix[0, 1]))
        self.assertEqual(details["task_resource_metrics"][1]["replay"]["source"], "generated")
        self.assertEqual(details["task_resource_metrics"][1]["replay"]["selected_count"], 4)
        for row in details["task_resource_metrics"]:
            self.assertTrue(all(value > 0 for value in row["optimizer_updates"].values()))
        return details

    def test_six_recipes_complete_real_two_task_replay(self) -> None:
        """Exercise both legacy classifier geometries and both integrated DiT phases."""

        with tempfile.TemporaryDirectory() as directory:
            for recipe in _RECIPES:
                with self.subTest(recipe=recipe):
                    config = _tiny_config(recipe, Path(directory))
                    details = self.run_two_tasks(config)
                    # Diffusion expands its raw head; VAE retains a fixed label width.
                    if isinstance(details["generative_model"], DiffusionModel):
                        self.assertEqual(details["generative_model"].network.num_classes, 4)
                    # Both VAE recipes preserve the selected full conditioning vocabulary.
                    else:
                        self.assertEqual(details["generative_model"].class_num, 4)
                    del details
                    self.tearDown()

    def test_real_current_only_and_opposite_teacher_roles_for_both_versions(self) -> None:
        """Current teacher preparation handles one-head objectives and mixed role ownership."""

        cases = (("none", "none"), ("current", "none"), ("none", "current"), 
                 ("current", "previous"), ("previous", "current"), ("all", "all"))
        with tempfile.TemporaryDirectory() as directory:
            for version, roles in itertools.product(("v1", "v2"), cases):
                with self.subTest(version=version, roles=roles):
                    root = Path(directory) / (version + "_" + "_".join(roles))
                    config = _tiny_config("continual_dit_clf_" + version, root)
                    _set_roles(config, *roles)
                    expected = deepcopy(config.model.wrapper_kwargs)
                    details = self.run_two_tasks(config)
                    student = details["generative_model"]
                    self.assertIsNone(student.current_teacher_network)
                    self.assertEqual(student.teacher_network is not None, roles != ("none", "none"))
                    for objective in ("noise", "clf"):
                        self.assertAlmostEqual(getattr(student, objective + "_distil_loss_coef"), 
                                               expected[objective + "_distil_loss_coef"])
                    # Current teachers see only the real new-task cohort, independently of replay.
                    if config.continually_learn.dual_teacher_distillation:
                        for index, ledger in enumerate(details["task_resource_metrics"]):
                            current = ledger["current_teacher"]
                            self.assertEqual(current["dataset_class_ids"], [2 * index, 2 * index + 1])
                            self.assertEqual(current["training_examples"], 12)
                    del student, details
                    self.tearDown()
