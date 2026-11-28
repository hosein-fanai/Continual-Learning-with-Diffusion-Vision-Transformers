"""Bounded TMCL HPO data-flow and native checkpoint/readout integration checks."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from common.hpo.semantic_hpo import PROTOCOL, VERSION, build_semantic_config, run_semantic_trial
from common.hpo.tests.test_semantic_hpo import _Trial, _profile


def _fixture_seed(base: int, *parts: object) -> int:
    """Provide deterministic independent fixture streams without importing TensorFlow."""

    payload = repr((base, parts)).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _pixels(labels: np.ndarray, offset: int) -> np.ndarray:
    """Encode row identity directly in tiny bounded synthetic RGB32 images."""

    values = np.arange(offset, offset + len(labels), dtype="uint8")
    return np.broadcast_to(values[:, None, None, None], (len(labels), 32, 32, 3)).copy()


class SemanticPipelineTests(TestCase):
    """Exercise the actual HPO runtime with controlled external learning boundaries."""

    def setUp(self) -> None:
        """Give each attempted stream its own data and exclusive output directory."""

        temporary = TemporaryDirectory(prefix="tmcl-pipeline-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile = _profile()
        self.train_labels = np.repeat([0, 1, 2, 3, 9], [10, 10, 10, 10, 3])
        self.validation_labels = np.repeat([0, 1, 2, 3, 9], [2, 2, 2, 2, 1])
        self.train_images = _pixels(self.train_labels, 0)
        self.validation_images = _pixels(self.validation_labels, 100)

    def build(self, profile: dict | None = None, seed: int = 17) -> object:
        """Create an authenticated real Config using bounded phase and readout settings."""

        return build_semantic_config(
            _Trial(), "cifar10", 2, self.root, self.profile if profile is None else profile, seed=seed
        )

    def execute(self, config: object, condition: str | None = None) -> tuple:
        """Replace only numerical/model boundaries while preserving runtime orchestration."""

        events = []
        captures = {"sessions": [], "readouts": [], "settings": [], "events": events}
        snapshots = {}
        case = self

        class Wrapper:
            """Expose only preprocessing, so accidental ordinary fitting fails."""

            def preprocess(self, images: np.ndarray) -> np.ndarray:
                """Produce explicit model coordinates from raw fixture row identifiers."""

                return np.asarray(images, dtype="float32") / 255.

        class Trainer:
            """Record current-data sessions and require matching saved state on restore."""

            def __init__(self, wrapper: object, tasks: list[list[int]], settings: object) -> None:
                """Retain native runtime arguments without training a model."""

                self.tasks = deepcopy(tasks)
                self.records = []
                self.adapter = SimpleNamespace(session=0, readout_spec=Mock(return_value={"last_layers": 4}))
                captures["settings"].append(settings)

            def run_session(self, images: np.ndarray, labelled: np.ndarray, labels: np.ndarray, verbose: int = 0) -> None:
                """Require sparse labels to name exactly this current task's classes."""

                session = len(self.records)
                case.assertEqual(set(labels.tolist()), set(self.tasks[session]))
                row_ids = np.rint(images[:, 0, 0, 0] * 255).astype("int64").tolist()
                labelled_ids = np.rint(labelled[:, 0, 0, 0] * 255).astype("int64").tolist()
                record = {"session": session + 1, "current_rows": row_ids, "labelled_rows": labelled_ids}
                captures["sessions"].append(record)
                events.append(("train", session + 1))
                self.records.append(record)

            def save(self, directory: Path) -> Path:
                """Create independent logical checkpoint identities for complete sessions."""

                path = directory / f"session-{len(self.records)}"
                snapshots[str(path)] = deepcopy(self.records)
                events.append(("save", len(self.records)))
                return path

            def restore(self, checkpoint: str) -> None:
                """Load the exact earlier representation before its delayed evaluation."""

                self.records = deepcopy(snapshots[checkpoint])
                self.adapter.session = len(self.records)
                events.append(("restore", self.adapter.session))

        def readout(adapter: object, train_images: np.ndarray, train_labels: np.ndarray, 
                    validation_images: np.ndarray, validation_labels: np.ndarray, classes: list[int], 
                    **kwargs: object) -> dict:
            """Observe full training labels only after every representation session."""

            case.assertEqual(sum(event[0] == "train" for event in events), 2)
            case.assertEqual(set(train_labels.tolist()), {0, 1, 2, 3})
            case.assertEqual(set(validation_labels.tolist()), {0, 1, 2, 3})
            captures["readouts"].append({
                "train_rows": np.rint(train_images[:, 0, 0, 0] * 255).astype("int64").tolist(), 
                "validation_rows": np.rint(validation_images[:, 0, 0, 0] * 255).astype("int64").tolist(), 
                "classes": classes, "options": kwargs
            })
            events.append(("readout", adapter.session))
            values = [0.8, 0.2] if adapter.session == 1 else [0.6, 0.9]
            return {"method": "fixture", "metrics": {"tasks": [{"accuracy": value} for value in values]}}

        def limit(images: np.ndarray, labels: np.ndarray, maximum: int | None, generator: object) -> tuple:
            """Leave the uncapped fixture rows unchanged at the real sample-limit boundary."""

            case.assertIsNone(maximum)
            return images, labels

        loader = Mock(return_value=(
            self.train_images, self.train_labels, self.validation_images, self.validation_labels, object(), object()
        ))
        factory = Mock(side_effect=lambda config: Wrapper())
        clear = Mock()
        configure = Mock()
        modules = {
            "tensorflow": SimpleNamespace(keras=SimpleNamespace(backend=SimpleNamespace(clear_session=clear))), 
            "common.dataloader": SimpleNamespace(_limit_samples=limit, load_cifar10=loader, load_cifar100=Mock()), 
            "common.model": SimpleNamespace(get_model=factory), 
            "common.runtime": SimpleNamespace(configure_runtime=configure, derive_seed=_fixture_seed), 
            "semantic_consolidation.tmcl": SimpleNamespace(TMCLTrainer=Trainer), 
            "semantic_consolidation.tmcl_state": SimpleNamespace(json_value=lambda value: value), 
            "semantic_consolidation.tmcl_evaluation": SimpleNamespace(linear_evaluate=readout, knn_evaluate=readout)
        }
        captures.update({"factory": factory, "loader": loader, "configure": configure, "clear": clear})
        self.last_captures = captures
        with patch.dict(sys.modules, modules):
            result = run_semantic_trial(config, control_condition=condition)
        return result, captures

    def test_current_only_sessions_precede_all_training_label_validation_readouts(self) -> None:
        """Current-task rows never contain old images, while readouts use all training labels."""

        config = self.build()
        original_optimizer = deepcopy(config.optimizer)
        result, captured = self.execute(config)
        sessions = captured["sessions"]
        self.assertEqual(set(sessions[0]["current_rows"]), set(range(0, 10)) | set(range(20, 30)))
        self.assertEqual(set(sessions[1]["current_rows"]), set(range(10, 20)) | set(range(30, 40)))
        self.assertTrue(set(sessions[0]["current_rows"]).isdisjoint(sessions[1]["current_rows"]))
        self.assertEqual([len(record["labelled_rows"]) for record in sessions], [4, 4])
        self.assertTrue(all(set(item["train_rows"]) == set(range(40)) for item in captured["readouts"]))
        self.assertTrue(all(set(item["validation_rows"]) == set(range(100, 108)) for item in captured["readouts"]))
        self.assertEqual(captured["factory"].call_count, 3)
        self.assertEqual(config.optimizer, original_optimizer)
        for call in captured["factory"].call_args_list:
            construction = call.args[0]
            self.assertIsNot(construction, config)
            self.assertEqual(construction.optimizer.name, "sgd")
            self.assertEqual(construction.optimizer.schedule, "constant")
            self.assertEqual(construction.optimizer.initial_learning_rate, 0.)
        self.assertEqual(captured["clear"].call_count, 3)
        self.assertEqual(captured["loader"].call_args.kwargs["seed"], 97)
        self.assertEqual(result["history"]["tmcl_sessions"], sessions)
        self.assertEqual((result["protocol"], result["profile_version"]), (PROTOCOL, VERSION))
        self.assertFalse(result["tmcl"]["representation_image_replay"])
        self.assertFalse(result["tmcl"]["representation_joint_training"])
        self.assertFalse(result["tmcl"]["official_test_evaluated"])
        metrics = result["evaluations"]["validation_continual_metrics"]
        self.assertAlmostEqual(metrics["final_average_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["retention_balanced_accuracy"], 0.72)
        saved = json.loads((Path(result["results_path"]) / "tmcl_hpo_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["validation_accuracy_matrix"], [[0.8, 0.2], [0.6, 0.9]])

    def test_confirmation_model_seed_does_not_change_sparse_labelled_rows(self) -> None:
        """Fixed dataset-seeded label evidence is shared across independent model seeds."""

        first, _ = self.execute(self.build(seed=17))
        repeat = self.build(seed=101)
        repeat.training.results_path = str(self.root / "confirmation")
        second, _ = self.execute(repeat)
        self.assertEqual(first["tmcl"]["labelled_rows_by_class"], second["tmcl"]["labelled_rows_by_class"])
        self.assertNotEqual(first["tmcl"]["settings"]["seed"], second["tmcl"]["settings"]["seed"])
        self.assertEqual(first["tmcl"]["dataset_seed"], second["tmcl"]["dataset_seed"])

    def test_vi_only_is_derived_without_rewriting_selected_tmcl_settings(self) -> None:
        """VI control disables MI/acquisition/SI only in the executed settings copy."""

        config = self.build()
        selected = deepcopy(config.hpo["tmcl_settings"])
        result, captured = self.execute(config, condition="vi_only")
        self.assertEqual(config.hpo["tmcl_settings"], selected)
        self.assertTrue(all(item.mi_weight == 0 and item.acquisition_epochs == 0 and item.si_weight == 0
                            for item in captured["settings"]))
        self.assertEqual(result["tmcl"]["control_condition"], "vi_only")
        self.assertEqual(result["tmcl"]["readout"], config.hpo["semantic_profile"]["readout"])

    def test_existing_attempt_is_preserved_and_cannot_be_rerun(self) -> None:
        """An exclusive attempt marker prevents checkpoint/result replacement."""

        config = self.build()
        result, _ = self.execute(config)
        marker = Path(result["results_path"]) / "tmcl_trial.json"
        before = marker.read_bytes()
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            self.execute(config)
        self.assertEqual(marker.read_bytes(), before)

    def test_readout_and_sparse_label_preflight_fail_before_any_model(self) -> None:
        """Missing classes, undersized probes and sparse singleton classes spend no training."""

        for label, change in (
            ("readout", {"readout": {"method": "linear", "batch_size": 100}}), 
            ("knn", {"readout": {"method": "knn", "neighbors": 100}})
        ):
            profile = {**deepcopy(self.profile), **change}
            config = self.build(profile)
            config.training.results_path = str(self.root / label)
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "full-batch readout"):
                self.execute(config)
            self.last_captures["factory"].assert_not_called()
        self.validation_labels[:] = 0
        config = self.build()
        config.training.results_path = str(self.root / "missing-class")
        with self.assertRaisesRegex(ValueError, "cover every scheduled class"):
            self.execute(config)
        self.last_captures["factory"].assert_not_called()
        self.validation_labels = np.repeat([0, 1, 2, 3, 9], [2, 2, 2, 2, 1])
        self.train_labels = np.asarray([0, 1, 1, 2, 2, 3, 3])
        self.train_images = _pixels(self.train_labels, 0)
        config = self.build()
        config.training.results_path = str(self.root / "singleton")
        with self.assertRaisesRegex(ValueError, "at least two training rows"):
            self.execute(config)
        self.last_captures["factory"].assert_not_called()

    def test_real_tiny_tmcl_trainer_checkpoint_restore_and_knn_readout(self) -> None:
        """A small native DiT executes both sessions and evaluates actual frozen features."""

        profile = deepcopy(self.profile)
        profile["student_config"]["model"]["kwargs"] = {
            "num_classes": 4, "image_size": 32, "channels": 3, "patch_size": 8, "timesteps": 4, 
            "dim": 8, "cond_dim": 8, "depth": 3, "mha_num_heads": 2, "vit_block_mlp_ratio": 2., 
            "ln_no_adaptation": True, "droppath_rate": 0., "vit_block_dropout_rate": 0., 
            "vit_block_attention_dropout_rate": 0., "clf_depth": 1, "clf_mha_num_heads": 2, 
            "clf_vit_block_mlp_ratio": 2., "clf_ln_no_adaptation": True, "clf_droppath_rate": 0., 
            "clf_vit_block_dropout_rate": 0., "clf_vit_block_attention_dropout_rate": 0., 
            "classifier_only_cls_token": True, "clf_cls_token_type": "new_weight", 
            "classifier_only_distil_token": True, "clf_distil_token_type": None, 
            "feature_aggregation_ids_dict": {1: [3]}, "classifier_mlp_ratio": 1, 
            "classifier_dropout_rate": 0., "use_cfg": True, "build": True
        }
        profile["tmcl_settings"].update({
            "pretrain_epochs": 1, "acquisition_epochs": 1, "consolidation_epochs": 1, 
            "batch_size": 4, "warmup_epochs": 0, "projector_hidden": 8, "projector_dim": 8, "predictor_hidden": 8
        })
        profile["readout"] = {"method": "knn", "neighbors": 2, "feature_batch_size": 8}
        config = self.build(json.loads(json.dumps(profile)))
        rng = np.random.default_rng(2026)
        labels = np.repeat(np.arange(4), 6)
        validation_labels = np.repeat(np.arange(4), 3)
        images = rng.integers(0, 256, (24, 32, 32, 3), dtype="uint8")
        validation = rng.integers(0, 256, (12, 32, 32, 3), dtype="uint8")
        with patch("common.dataloader.load_cifar10", return_value=(images, labels, validation, validation_labels, object(), object())):
            result = run_semantic_trial(config)
        records = result["tmcl"]["sessions"]
        self.assertEqual([record["pretrain"]["updates"] for record in records], [3, 0])
        self.assertEqual([record["acquisition"]["updates"] for record in records], [3, 3])
        self.assertEqual([record["consolidation"]["updates"] for record in records], [3, 3])
        self.assertTrue(all(all(record["invariants"].values()) for record in records))
        self.assertEqual(len(result["tmcl"]["readouts"]), 2)
        self.assertTrue(all(record["method"] == "weighted_knn" for record in result["tmcl"]["readouts"]))
        self.assertEqual(np.asarray(result["tmcl"]["validation_accuracy_matrix"]).shape, (2, 2))
        self.assertTrue(all(Path(path).exists() for path in result["tmcl"]["checkpoints"]))
        self.assertFalse(result["tmcl"]["official_test_evaluated"])
