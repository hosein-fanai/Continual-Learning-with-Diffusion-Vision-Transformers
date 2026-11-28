"""Regression checks for HPO configuration, objective routing, and study recovery.

Deterministic trial/study doubles expose forwarded arguments and metadata without training,
while selected real Optuna studies test persistence, dynamic search-space compatibility,
retry queues, and NaN trial handling. Tiny network construction checks validate sampled
architectures. Validation and deliberately different history/test values detect objective
leakage.

Inputs are fixtures constructed by the test methods and their helpers. Tests return no
application result: unittest records assertion outcomes and errors. Run this module directly
or through ``python -m unittest`` discovery. Importing it defines fixtures and cases; it
does not itself start a test run.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import numpy as np
import optuna

from common.config import Config
from common.hpo.hpo import (
    SEARCH_SPACE_VERSION, 
    _TrialView, 
    _build_trial_config, 
    _capture_sampler_rng_state, 
    _enqueue_recovery_trials, 
    _feature_archive_signature, 
    _has_committed_task_checkpoint, 
    _make_study_spec, 
    _normalize_objective_spec, 
    _objective_values, 
    _restore_sampler_rng_state, 
    _suggest_joint, 
    _tensorboard_name, 
    _validate_swap_noise_hpo, 
    _write_study_spec, 
    run_hpo
)
from common.learner import _continual_metrics
from common.recovery import fingerprint_state
from common.recovery import save_task_checkpoint
from common.utils import save_feature_split_metadata, save_samples


class _SuggestionTrial:
    """Deterministic first-choice trial sufficient for config construction.

    This fixture implements only the interface required by its surrounding regression tests.
    Construction and mutable state are described by ``__init__``; it does not provide a
    general production replacement.

    Args:
        None.

    Returns:
        _SuggestionTrial: A new local test fixture with independent instance state.
    """

    number = 3

    def __init__(self) -> None:
        """Create an empty parameter log for deterministic suggestions.

        The class-level trial number stays fixed at three. Suggestion methods record the
        first category or numeric lower endpoint.

        Args:
            None.

        Returns:
            None: The fixture state is initialized in place.
        """

        self.params: dict[str, object] = {}

    def suggest_categorical(self, name: str, choices: list[object]) -> object:
        """Select and record the first permitted categorical choice.

        Repeated names overwrite the recorded value; this double does not sample or validate
        Optuna distribution compatibility.

        Args:
            name (str): Parameter key used in the params mapping.
            choices (list[object]): Nonempty ordered category list; its first entry is
                always chosen.

        Returns:
            object: choices[0], also stored under params[name].
        """

        value = choices[0]
        self.params[name] = value
        return value

    def suggest_float(
        self, 
        name: str, 
        low: float, 
        high: float, 
        **kwargs: object
    ) -> float:
        """Return and record the numeric lower endpoint deterministically.

        This fixture intentionally has no stochastic sampling and does not validate
        distribution ranges.

        Args:
            name (str): Parameter key used in the params mapping.
            low (float): Lower endpoint to return and record.
            high (float): Accepted upper endpoint; ignored by this deterministic double.
            **kwargs (object): Optional Optuna-style controls such as log or step; ignored,
                with no entries by default.

        Returns:
            float: The supplied low endpoint, also recorded in params[name].
        """

        del high, kwargs
        self.params[name] = low
        return low

    def suggest_int(
        self, 
        name: str, 
        low: int, 
        high: int, 
        **kwargs: object
    ) -> int:
        """Return and record the numeric lower endpoint deterministically.

        This fixture intentionally has no stochastic sampling and does not validate
        distribution ranges.

        Args:
            name (str): Parameter key used in the params mapping.
            low (int): Lower endpoint to return and record.
            high (int): Accepted upper endpoint; ignored by this deterministic double.
            **kwargs (object): Optional Optuna-style controls such as log or step; ignored,
                with no entries by default.

        Returns:
            int: The supplied low endpoint, also recorded in params[name].
        """

        del high, kwargs
        self.params[name] = low
        return low


class _RuntimeTrial:
    """Small Optuna trial double that records persistent user attributes.

    This fixture implements only the interface required by its surrounding regression tests.
    Construction and mutable state are described by ``__init__``; it does not provide a
    general production replacement.

    Args:
        number (int): Trial identifier exposed to HPO naming and artifact code. Defaults to
            ``2``.

    Returns:
        _RuntimeTrial: A new local test fixture with independent instance state.
    """

    def __init__(self, number: int = 2) -> None:
        """Create a numbered trial double with independent parameter and attribute logs.

        Each instance starts with empty params and user_attrs dictionaries.

        Args:
            number (int): Trial identifier exposed to HPO naming and artifact code. Defaults
                to ``2``.

        Returns:
            None: The fixture state is initialized in place.
        """

        self.number = number
        self.params: dict[str, object] = {}
        self.user_attrs: dict[str, object] = {}

    def set_user_attr(self, name: str, value: object) -> None:
        """Record a user attribute on the trial double.

        No storage serialization occurs; the dictionary lets tests inspect metadata before
        and after orchestration calls.

        Args:
            name (str): Attribute key to create or overwrite.
            value (object): Metadata value retained by reference under the key.

        Returns:
            None: user_attrs is updated in place.
        """

        self.user_attrs[name] = value


class _TrialState:
    """Named state double compatible with Optuna's enum interface.

    This fixture implements only the interface required by its surrounding regression tests.
    Construction and mutable state are described by ``__init__``; it does not provide a
    general production replacement.

    Args:
        name (str): State spelling such as RUNNING, WAITING, FAIL, or COMPLETE; retained
            unchanged.

    Returns:
        _TrialState: A new local test fixture with independent instance state.
    """

    def __init__(self, name: str) -> None:
        """Create the named state interface expected by recovery code.

        This is a name carrier rather than an Optuna enum and performs no state transition
        or validation.

        Args:
            name (str): State spelling such as RUNNING, WAITING, FAIL, or COMPLETE; retained
                unchanged.

        Returns:
            None: The fixture state is initialized in place.
        """

        self.name = name


class _FrozenTrial:
    """Persistent trial double used by automatic recovery discovery.

    This fixture implements only the interface required by its surrounding regression tests.
    Construction and mutable state are described by ``__init__``; it does not provide a
    general production replacement.

    Args:
        number (int): Persistent trial identifier.
        params (dict[str, object]): Suggested hyperparameter mapping, retained by reference.
        state (str): State name wrapped by _TrialState. Defaults to ``'RUNNING'``.
        user_attrs (dict[str, object] | None): Trial metadata copied to an independent
            dictionary; None starts empty. Defaults to ``None``.

    Returns:
        _FrozenTrial: A new local test fixture with independent instance state.
    """

    def __init__(
        self, 
        number: int, 
        params: dict[str, object], 
        state: str = "RUNNING", 
        user_attrs: dict[str, object] | None = None
    ) -> None:
        """Create a stored-trial record for recovery queue tests.

        Only the fields consumed by recovery discovery are modeled; no storage backend or
        training objective is attached.

        Args:
            number (int): Persistent trial identifier.
            params (dict[str, object]): Suggested hyperparameter mapping, retained by
                reference.
            state (str): State name wrapped by _TrialState. Defaults to ``'RUNNING'``.
            user_attrs (dict[str, object] | None): Trial metadata copied to an independent
                dictionary; None starts empty. Defaults to ``None``.

        Returns:
            None: The fixture state is initialized in place.
        """

        self.number = number
        self.params = params
        self.state = _TrialState(state)
        self.user_attrs = dict(user_attrs or {})


class _Study:
    """Study double that executes exactly one objective synchronously.

    This fixture implements only the interface required by its surrounding regression tests.
    Construction and mutable state are described by ``__init__``; it does not provide a
    general production replacement.

    Args:
        trial (_RuntimeTrial): Live trial passed to objective callbacks.
        frozen_trials (list[_FrozenTrial] | None): Previously stored trial records copied
            into a list; None supplies no historical trials. Defaults to ``None``.

    Returns:
        _Study: A new local test fixture with independent instance state.
    """

    def __init__(
        self, 
        trial: _RuntimeTrial, 
        frozen_trials: list[_FrozenTrial] | None = None
    ) -> None:
        """Create a synchronous study double with observable trial and queue state.

        The instance starts with empty study attributes and enqueue records, plus value=None
        until optimize runs.

        Args:
            trial (_RuntimeTrial): Live trial passed to objective callbacks.
            frozen_trials (list[_FrozenTrial] | None): Previously stored trial records
                copied into a list; None supplies no historical trials. Defaults to
                ``None``.

        Returns:
            None: The fixture state is initialized in place.
        """

        self.trial = trial
        self.frozen_trials = list(frozen_trials or [])
        self.user_attrs: dict[str, object] = {}
        self.enqueued: list[tuple[dict[str, object], dict[str, object]]] = []
        self.value: float | tuple[float, ...] | None = None

    def get_trials(self, deepcopy: bool = False) -> list[_FrozenTrial]:
        """Expose the stored historical trial list to recovery code.

        Args:
            deepcopy (bool): Optuna-compatible keyword accepted but ignored; records are
                never deep-copied by this double. Defaults to ``False``.

        Returns:
            list[_FrozenTrial]: The original frozen_trials list, returned by identity.
        """

        del deepcopy
        return self.frozen_trials

    def enqueue_trial(
        self, 
        params: dict[str, object], 
        user_attrs: dict[str, object] | None = None
    ) -> None:
        """Record a retry request and install its parameters on the live trial.

        Enqueuing is synchronous and does not create another historical trial; this makes
        the next optimize call observable without real storage.

        Args:
            params (dict[str, object]): Fixed parameter values copied into both queue record
                and live trial.
            user_attrs (dict[str, object] | None): Optional retry metadata copied and merged
                into live trial attributes; None contributes an empty mapping. Defaults to
                ``None``.

        Returns:
            None: enqueued, trial.params, and trial.user_attrs are updated.
        """

        attrs = dict(user_attrs or {})
        self.enqueued.append((dict(params), attrs))
        self.trial.params = dict(params)
        self.trial.user_attrs.update(attrs)

    def set_user_attr(self, name: str, value: object) -> None:
        """Record a user attribute on the study double.

        No storage serialization occurs; the dictionary lets tests inspect metadata before
        and after orchestration calls.

        Args:
            name (str): Attribute key to create or overwrite.
            value (object): Metadata value retained by reference under the key.

        Returns:
            None: user_attrs is updated in place.
        """

        self.user_attrs[name] = value

    def optimize(self, objective: object, **kwargs: object) -> None:
        """Run one objective immediately and notify supplied completion callbacks.

        Every supplied callback receives (study, trial) in list order. Objective and
        callback exceptions propagate to the test.

        Args:
            objective (object): Callable accepting the live trial and returning one scalar
                or objective tuple.
            **kwargs (object): Optuna-compatible keywords; callbacks defaults to an empty
                list. Other optimization controls are ignored by this single-trial double.

        Returns:
            None: value stores the objective result before callbacks execute.
        """

        self.value = objective(self.trial)
        for callback in kwargs.get("callbacks", []):
            callback(self, self.trial)

    def trials_dataframe(self) -> pd.DataFrame:
        """Expose a minimal single-row trial table for CSV-publication tests.

        Args:
            None.

        Returns:
            pd.DataFrame: One number column containing the live trial identifier; no metric
            or parameter columns are fabricated.
        """

        return pd.DataFrame([{"number": self.trial.number}])


class HpoObjectiveTests(unittest.TestCase):
    """Verify objective selection and its no-leakage continual contract.

    The unittest runner executes the selected test method with its local fixtures;
    individual methods describe the configurations and failure cases they exercise. There is
    no application model or experiment result returned by constructing this test case.

    Args:
        methodName (str): Test method selected by unittest. Defaults to ``"runTest"``;
            discovery supplies each named ``test_*`` method.

    Attributes:
        _testMethodName (str): Selected method name maintained by unittest.
    """

    def test_objective_spec_defaults_and_multiple_metric_inference(self) -> None:
        """Verify default objective names and inferred multi-objective directions.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        self.assertEqual(
            _normalize_objective_spec("continual"), 
            (tuple(["final_average_accuracy"]), tuple(["maximize"]))
        )
        self.assertEqual(
            _normalize_objective_spec(
                "continual", 
                ["final_average_accuracy", "average_forgetting"]
            ), 
            (
                ("final_average_accuracy", "average_forgetting"), 
                ("maximize", "minimize")
            )
        )
        with self.assertRaises(ValueError):
            _normalize_objective_spec(
                "continual", 
                ["final_average_accuracy", "average_forgetting"], 
                ["maximize"]
            )
        self.assertEqual(
            _normalize_objective_spec("generation", "rmse")[1], 
            tuple(["minimize"])
        )
        with self.assertRaisesRegex(ValueError, "provide objective_directions"):
            _normalize_objective_spec("generation", "custom_score")

    def test_continual_multiple_objectives_are_validation_only(self) -> None:
        """Read every continual objective from validation metrics despite conflicting test values.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        values = _objective_values(
            "continual", 
            "dit_classifier", 
            {
                "task_val_accuracy": [0.99], 
                "continual_accuracy": [0.98]
            }, 
            evaluations={
                "validation_continual_metrics": {
                    "final_average_accuracy": 0.63, 
                    "average_forgetting": 0.08
                }, 
                "final_average_accuracy": 0.97
            }, 
            objective_metrics=[
                "final_average_accuracy", 
                "average_forgetting"
            ]
        )
        self.assertEqual(values, (0.63, 0.08))
    def test_undefined_objective_fails_trial_without_stopping_study(self) -> None:
        """Let Optuna record NaN metrics as failures and continue the search.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        study = optuna.create_study(direction="maximize")

        def objective(trial: optuna.trial.Trial) -> float:
            """Return an undefined first objective followed by a valid validation score.

            This isolates failed-trial continuation without training a model or substituting
            test/history metrics.

            Args:
                trial (optuna.trial.Trial): Real Optuna trial; its zero-based number
                    determines the synthetic score.

            Returns:
                float: NaN for trial zero and 0.6 for subsequent trials, routed through
                _objective_values.
            """

            return _objective_values(
                "continual", 
                "dit_classifier", 
                {}, 
                evaluations={
                    "validation_continual_metrics": {
                        "final_average_accuracy": (
                            # Make only the first trial undefined; the next can complete.
                            float("nan") if trial.number == 0 else 0.6
                        )
                    }
                }
            )

        study.optimize(objective, n_trials=2)
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.FAIL)
        self.assertEqual(study.trials[1].state, optuna.trial.TrialState.COMPLETE)
        self.assertEqual(study.best_value, 0.6)

    def test_continual_objective_never_falls_back_to_test_or_history(self) -> None:
        """Reject a missing validation objective instead of using test or history scores.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with self.assertRaises(KeyError):
            _objective_values(
                "continual", 
                "dit_classifier", 
                {"task_val_accuracy": [0.91], "continual_accuracy": [0.95]}, 
                evaluations={
                    "continual_metrics": {"final_average_accuracy": 0.96}, 
                    "final_average_accuracy": 0.97
                }
            )

    def test_continual_ensemble_uses_selected_validation_mapping(self) -> None:
        """Use the selected ensemble-derived validation metrics for continual objectives.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        value = _objective_values(
            "continual", 
            "dit_classifier", 
            {}, 
            evaluations={
                "validation_continual_metrics": {
                    "final_average_accuracy": 0.71
                }
            }, 
            use_ensemble_accuracy=True
        )
        self.assertEqual(value, 0.71)

    def test_noncontinual_defaults_use_validation_metrics(self) -> None:
        """Tie scalar and joint objectives to the final saved model state.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        self.assertEqual(
            _objective_values(
                "generation", 
                "diffusion_transformer", 
                {"val_noise_loss": [0.8, 0.4, 0.6]}, 
                evaluations={
                    "valset_ema_eval": {"noise_loss": 0.55}, 
                    "valset_network_eval": {"noise_loss": 0.65}
                }
            ), 
            0.55
        )
        self.assertEqual(
            _objective_values(
                "classification", 
                "cnn", 
                {"val_accuracy": [0.4, 0.8, 0.7]}, 
                evaluations={"valset_eval": {"accuracy": 0.75}}
            ), 
            0.75
        )
        self.assertEqual(
            _objective_values(
                "joint", 
                "dit_classifier", 
                {
                    "val_noise_loss": [0.2, 0.3], 
                    "val_classifier_accuracy": [0.8, 0.7]
                }, 
                evaluations={
                    "valset_ema_eval": {
                        "noise_loss": 0.25, 
                        "classifier_accuracy": 0.72
                    }
                }
            ), 
            (0.25, 0.72)
        )
        self.assertEqual(
            _objective_values(
                "generation", 
                "diffusion_transformer", 
                {}, 
                evaluations={
                    "valset_ema_eval": {"noise_loss": 0.55}, 
                    "valset_network_eval": {"noise_loss": 0.65}
                }, 
                diffusion_network_name="raw"
            ), 
            0.65
        )

    def test_explicit_multiobjective_values_share_one_epoch(self) -> None:
        """Keep a Pareto vector tied to one attainable checkpoint state.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        values = _objective_values(
            "joint", 
            "dit_classifier", 
            {
                "val_noise_loss": [0.2, 0.3], 
                "val_classifier_accuracy": [0.8, 0.7]
            }, 
            evaluations={
                "valset_ema_eval": {
                    "noise_loss": 0.27, 
                    "classifier_accuracy": 0.73
                }
            }, 
            objective_metrics=(
                "val_noise_loss", 
                "val_classifier_accuracy"
            ), 
            objective_directions=("minimize", "maximize")
        )
        self.assertEqual(values, (0.27, 0.73))

    def test_vae_classifier_objective_excludes_classifier_loss(self) -> None:
        """Use fixed reconstruction MSE independently from joint training losses.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        evaluations = {
            "valset_eval": {
                "loss": 4.2, 
                "generative_loss": 0.35, 
                "recon_loss": 0.3, 
                "mean_squared_error": 0.2, 
                "clf_accuracy": 0.8
            }
        }
        self.assertEqual(
            _objective_values(
                "generation", 
                "vae_classifier", 
                {}, 
                evaluations=evaluations
            ), 
            0.2
        )
        self.assertEqual(
            _objective_values(
                "joint", 
                "vae_classifier", 
                {}, 
                evaluations=evaluations
            ), 
            (0.2, 0.8)
        )
        without_fixed_mse = {
            "valset_eval": {
                "loss": 4.2, 
                "recon_loss": 0.3, 
                "clf_accuracy": 0.8
            }
        }
        with self.assertRaisesRegex(KeyError, "mean_squared_error"):
            _objective_values(
                "joint", 
                "vae_classifier", 
                {}, 
                evaluations=without_fixed_mse
            )
        self.assertEqual(
            _objective_values(
                "joint", 
                "vae_classifier", 
                {}, 
                evaluations=evaluations, 
                objective_metrics=(
                    "generation_loss", 
                    "classification_accuracy"
                ), 
                objective_directions=("minimize", "maximize")
            ), 
            (0.2, 0.8)
        )
        self.assertEqual(
            _objective_values(
                "generation", "vae_classifier", {}, 
                evaluations=evaluations, objective_metrics="generative_loss"
            ), 
            0.35
        )

    def test_x0_objective_excludes_sampled_main_kl_weight(self) -> None:
        """Score fixed reconstruction error independently from the sampled KL weight.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        evaluations = {
            "valset_ema_eval": {
                "loss": 7.0, 
                "noise_loss": 0.3, 
                "kl_loss": 0.4, 
                "classifier_accuracy": 0.8
            }
        }
        kwargs = {
            "evaluations": evaluations, 
            "swap_noise_image": True, 
            "kl_loss_coef": 0.25
        }
        self.assertAlmostEqual(
            _objective_values(
                "generation", 
                "diffusion_transformer", 
                {}, 
                **kwargs
            ), 
            0.3
        )
        self.assertEqual(
            _objective_values(
                "joint", 
                "dit_encoder_decoder_classifier", 
                {}, 
                **kwargs
            ), 
            (0.3, 0.8)
        )
        self.assertAlmostEqual(
            _objective_values(
                "generation", 
                "diffusion_transformer", 
                {}, 
                objective_metrics="generation_loss", 
                objective_directions="minimize", 
                **kwargs
            ), 
            0.3
        )
        kwargs["kl_loss_coef"] = 10.
        self.assertEqual(
            _objective_values("generation", "diffusion_transformer", {}, **kwargs), 
            0.3
        )

    def test_vae_objective_keeps_units_across_loss_and_beta_choices(self) -> None:
        """Give identical predictions the same score across training objectives.

        Returns:
            None: Real VAE reports retain fixed MSE despite distinct training losses.
        """

        import tensorflow as tf
        from common.model import get_model


        x = tf.fill((2, 784), 0.25)
        y = tf.one_hot([0, 1], depth=10)
        for model_name in ("vae", "vae_classifier"):
            losses = []
            for loss_name, beta in (("mse", 0.01), ("mae", 2.)):
                with self.subTest(model=model_name, loss=loss_name, beta=beta):
                    config = _build_trial_config(
                        _SuggestionTrial(), "generation", model_name, "MNIST", 
                        epochs=1, results_path="unused", search_space_overrides={
                            "loss_function": [loss_name], 
                            "beta": {"low": beta, "high": beta}
                        }, 
                        seed=7
                    )
                    config.dataset.trainset_len = 1
                    model = get_model(config)
                    for weight in model.weights:
                        weight.assign(tf.zeros_like(weight))
                    model.encoder.get_layer("z_mean").bias.assign(
                        tf.ones(tuple([model.latent_dim]))
                    )
                    report = model.test_step((x, y))
                    losses.append(float(report["loss"]))
                    score = _objective_values(
                        "generation", model_name, {}, 
                        evaluations={"valset_eval": report}
                    )
                    self.assertEqual(score, 0.0625)
            self.assertNotEqual(*losses)
        tf.keras.backend.clear_session()

    def test_noncontinual_objectives_do_not_fall_back_to_training(self) -> None:
        """Reject training metrics when validation metrics are unavailable.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        for task, model_name, history in (
            ("generation", "diffusion_transformer", {"noise_loss": [0.1]}), 
            ("classification", "cnn", {"accuracy": [0.9]}), 
            (
                "joint", 
                "dit_classifier", 
                {"noise_loss": [0.1], "classifier_accuracy": [0.9]}
            )
        ):
            with self.subTest(task=task), self.assertRaises(KeyError):
                _objective_values(task, model_name, history)


class HpoConfigTests(unittest.TestCase):
    """Verify HPO configuration, search spaces, and objective contracts.

    The unittest runner executes the selected test method with its local fixtures;
    individual methods describe the configurations and failure cases they exercise. There is
    no application model or experiment result returned by constructing this test case.

    Args:
        methodName (str): Test method selected by unittest. Defaults to ``"runTest"``;
            discovery supplies each named ``test_*`` method.

    Attributes:
        _testMethodName (str): Selected method name maintained by unittest.
    """

    def test_zero_epoch_budget_cannot_score_untrained_weights(self) -> None:
        """Reject an HPO objective that would skip every training epoch.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with self.assertRaisesRegex(ValueError, "epochs"):
            run_hpo(
                "generation", 
                "vae", 
                dataset_name="mnist", 
                n_trials=1, 
                epochs=0
            )

    def test_invalid_study_budgets_fail_before_creating_storage(self) -> None:
        """Reject fractional, boolean, nonfinite, and empty public study budgets.

        Returns:
            None: Invalid requests never reach Optuna study creation.
        """

        for name, value in (
            ("epochs", 1.5), ("n_trials", 0), ("n_trials", True), 
            ("n_startup_trials", -1), ("n_startup_trials", 1.5), 
            ("seed", 1.5), ("seed", 2**32), ("timeout", 0), 
            ("timeout", float("nan")), ("timeout", float("inf"))
        ):
            with self.subTest(value=value, name=name), patch("optuna.create_study") as create, self.assertRaisesRegex(ValueError, name):
                run_hpo("generation", "vae", **{name: value})
            create.assert_not_called()

    def test_global_clipnorm_choices_reach_optimizer_config(self) -> None:
        """Search global clipping, including disabled clipping, without clipnorm.

        Returns:
            None: Sampled thresholds reach Config and the trial parameter log.
        """

        for global_clipnorm in (None, 0.5, 1., 5.):
            with self.subTest(global_clipnorm=global_clipnorm):
                trial = _SuggestionTrial()
                config = _build_trial_config(
                    trial, "classification", "dnn", "mnist", 
                    epochs=1, results_path="files/results/hpo", search_space_overrides={
                        "clipnorm": [None], 
                        "global_clipnorm": [global_clipnorm]
                    }, 
                    seed=19
                )
                self.assertIsNone(config.optimizer.clipnorm)
                self.assertEqual(config.optimizer.global_clipnorm, global_clipnorm)
                self.assertIn("global_clipnorm", trial.params)
                self.assertEqual(trial.params["global_clipnorm"], global_clipnorm)

    def test_clipnorm_excludes_global_clipnorm_suggestions(self) -> None:
        """Keep global clipping inactive whenever per-variable clipping is sampled.

        Returns:
            None: Per-variable thresholds suppress the conditional global search.
        """

        for clipnorm in (0.5, 1., 5.):
            with self.subTest(clipnorm=clipnorm):
                trial = _SuggestionTrial()
                config = _build_trial_config(
                    trial, "classification", "dnn", "mnist", 
                    epochs=1, results_path="files/results/hpo", search_space_overrides={
                        "clipnorm": [clipnorm], 
                        "global_clipnorm": [5.]
                    }, 
                    seed=19
                )
                self.assertEqual(config.optimizer.clipnorm, clipnorm)
                self.assertIsNone(config.optimizer.global_clipnorm)
                self.assertNotIn("global_clipnorm", trial.params)

    def test_tensorboard_name_hashes_wide_conditional_spaces(self) -> None:
        """Keep Windows event paths short without losing run identity.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        trial = _SuggestionTrial()
        trial.params = {
            f"family.parameter_{index}": "conditional_value_" * 3
            for index in range(20)
        }
        first = _tensorboard_name(trial)
        self.assertRegex(first, r"^t0003-h[0-9a-f]{16}$")
        self.assertEqual(first, _tensorboard_name(trial))

        trial.params["family.parameter_0"] = "changed"
        self.assertNotEqual(first, _tensorboard_name(trial))

    def test_umbrella_overrides_cannot_escape_valid_domains(self) -> None:
        """Reject non-classifier families and impossible sampling horizons.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        common = {
            "trial": _SuggestionTrial(), 
            "task": "continual", 
            "model_name": "diffusion_classifier", 
            "dataset_name": "mnist", 
            "epochs": 1, 
            "seed": 19, 
            "results_path": "files/results/hpo", 
            "class_num": 4, 
            "task_groups": [[0, 1], [2, 3]], 
            "task_size": 2
        }
        with self.assertRaisesRegex(ValueError, "model_family"):
            _build_trial_config(
                search_space_overrides={
                    "model_family": ["diffusion_transformer"]
                }, 
                **common
            )
        with self.assertRaisesRegex(ValueError, "test_steps"):
            _build_trial_config(
                search_space_overrides={
                    "model_family": ["dit_classifier"], 
                    "timesteps": [500], 
                    "test_steps": [1000]
                }, 
                **common
            )

    def test_umbrella_requires_family_safe_fixed_overrides(self) -> None:
        """Reserve raw/wrapper overrides for an exact architecture family.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with self.assertRaisesRegex(ValueError, "exact diffusion classifier"):
            _build_trial_config(
                _SuggestionTrial(), 
                "continual", 
                "diffusion_classifier", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                class_num=4, 
                task_size=2, 
                model_overrides={"droppath_rate": 0.1}, 
                seed=19
            )

    def test_feature_archive_signature_binds_dataset_shape_and_metadata(
        self
    ) -> None:
        """Reject cross-dataset bundles and fingerprint label alignment.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "cifar10_xception_features_safe"
            bundle = np.empty(3, dtype=object)
            bundle[:] = [
                np.zeros((2, 2048), np.float32), 
                np.zeros((1, 2048), np.float32), 
                np.zeros((2, 2048), np.float32)
            ]
            save_samples(bundle, base, ".npy")
            save_feature_split_metadata(base, 7, 0.2)
            first = _feature_archive_signature(base, "cifar10")
            save_feature_split_metadata(base, 11, 0.2)
            second = _feature_archive_signature(base, "cifar10")

            self.assertEqual(first["sha256"], second["sha256"])
            self.assertNotEqual(first["metadata"], second["metadata"])
            self.assertEqual(first["split_shapes"][0], [2, 2048])
            with self.assertRaisesRegex(ValueError, "dataset marker"):
                _feature_archive_signature(base, "cifar100")

            bad_base = Path(temp_dir) / "cifar10_bad_features_safe"
            bad_bundle = np.empty(3, dtype=object)
            bad_bundle[:] = [
                np.zeros((2, 32), np.float32), 
                np.zeros((1, 32), np.float32), 
                np.zeros((2, 32), np.float32)
            ]
            save_samples(bad_bundle, bad_base, ".npy")
            with self.assertRaisesRegex(ValueError, "2048"):
                _feature_archive_signature(bad_base, "cifar10")

            no_metadata = Path(temp_dir) / "cifar10_no_metadata_safe"
            save_samples(bundle, no_metadata, ".npy")
            with self.assertRaisesRegex(FileNotFoundError, "split metadata"):
                _feature_archive_signature(no_metadata, "cifar10")

    def test_singleton_classifier_schedule_excludes_sequential_protocol(
        self
    ) -> None:
        """Keep the first one-way head from becoming a permanent baseline.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        singleton_trial = _SuggestionTrial()
        singleton = _build_trial_config(
            singleton_trial, 
            "continual", 
            "cnn", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=4, 
            task_size=1, 
            seed=3
        )
        self.assertEqual(singleton.continually_learn.baseline, "cumulative")
        self.assertNotIn("continual_protocol", singleton_trial.params)
        self.assertEqual(
            singleton_trial.params["continual_protocol_singleton"], 
            "cumulative"
        )

        multiclass_trial = _SuggestionTrial()
        multiclass = _build_trial_config(
            multiclass_trial, 
            "continual", 
            "cnn", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=4, 
            task_size=2, 
            seed=3
        )
        self.assertEqual(multiclass.continually_learn.baseline, "sequential")
        self.assertEqual(
            multiclass_trial.params["continual_protocol_multiclass"], 
            "sequential"
        )

        partial_trial = _SuggestionTrial()
        partial = _build_trial_config(
            partial_trial, 
            "continual", 
            "cnn", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=5, 
            task_size=2, 
            task_order_mode="random", 
            seed=4
        )
        self.assertEqual(partial.continually_learn.baseline, "sequential")
        self.assertIn("continual_protocol_multiclass", partial_trial.params)
        for metric in ("average_forgetting", "backward_transfer"):
            singleton_metric = _build_trial_config(
                _SuggestionTrial(), 
                "continual", 
                "cnn", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                class_num=3, 
                task_size=1, 
                objective_metrics=metric, 
                seed=3
            )
            self.assertEqual(singleton_metric.hpo["objective_metrics"], [metric])

    def test_notebook_evidenced_classifier_templates_are_expressible(
        self
    ) -> None:
        """Keep the saved CIFAR CNN shape and Xception tail in the space.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        cnn = _build_trial_config(
            _SuggestionTrial(), 
            "classification", 
            "cnn", 
            "cifar10", 
            epochs=1, 
            results_path="files/results/hpo", 
            search_space_overrides={
                "cnn_template": ["cifar"], 
                "dropout": [0.15], 
                "first_kernel": [7], 
                "batch_norm": [True]
            }, 
            seed=3
        )
        architecture = cnn.model.kwargs["architecture_kwargs"]
        self.assertEqual(
            architecture["conv_filters"], (64, 128, 128, 256)
        )
        self.assertEqual(architecture["conv_depths"], (1, 2, 2, 1))
        self.assertEqual(architecture["pooling"], "max")
        self.assertEqual(architecture["global_pooling"], "avg")
        self.assertEqual(cnn.model.kwargs["dropout_rate"], 0.15)

        pretrained = _build_trial_config(
            _SuggestionTrial(), 
            "classification", 
            "pretrained", 
            "cifar100", 
            epochs=1, 
            results_path="files/results/hpo", 
            search_space_overrides={"unfrozen": [12]}, 
            seed=3
        )
        self.assertEqual(pretrained.model.kwargs["num_last_not_frozen"], 12)

    def test_continual_classifier_preprocessing_matches_selected_family(
        self
    ) -> None:
        """Do not replace classifier-only input scaling with replay-CNN scaling.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        common = {
            "task": "continual", 
            "dataset_name": "cifar10", 
            "epochs": 1, 
            "seed": 3, 
            "results_path": "files/results/hpo", 
            "class_num": 4, 
            "task_size": 2
        }
        pretrained = _build_trial_config(
            _SuggestionTrial(), 
            model_name="pretrained", 
            **common
        )
        dnn = _build_trial_config(
            _SuggestionTrial(), 
            model_name="dnn", 
            **common
        )

        self.assertIsNone(pretrained.dataset.preprocess)
        self.assertEqual(dnn.dataset.preprocess, "normalize")

    def test_reservoir_buffer_dimensions_are_independent(self) -> None:
        """Keep replay capacity separate from retrieval while inserting the full stream.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        trial = _SuggestionTrial()
        config = _build_trial_config(
            trial, 
            "continual", 
            "cnn", 
            "cifar10", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=4, 
            task_size=2, 
            search_space_overrides={
                "continual_protocol_multiclass": ["reservoir_er"], 
                "replay_buffer_capacity": [10_000], 
                "replay_buffer_sample_count": [2_500]
            }, 
            seed=3
        )
        self.assertEqual(config.continually_learn.buffer_kwargs, {
            "maxlen": 10_000, 
            "sample_num": 2_500, 
            "strategy": "reservoir"
        })
        self.assertNotIn("replay_buffer_insert_count", trial.params)
        with self.assertRaisesRegex(ValueError, "inactive for reservoir_er"):
            _build_trial_config(
                _SuggestionTrial(), "continual", "cnn", "mnist", 1, results_path="files/results/hpo", search_space_overrides={
                    "continual_protocol": ["reservoir_er"], 
                    "replay_buffer_insert_count": [500]
                }, 
                seed=3
            )

    def test_replay_selectors_require_a_classifier_teacher(self) -> None:
        """Reject scored replay for families the learner cannot score.

        Returns:
            None: Both accepted uniform replay and rejected scored replay are checked.
        """

        for family in ("vae", "diffusion_transformer", "dit_decoder", "dit_encoder_decoder", "unet"):
            with self.subTest(family=family):
                uniform = _build_trial_config(
                    _SuggestionTrial(), "continual", family, "mnist", 1, results_path="files/results/hpo", search_space_overrides={"replay_selection": ["uniform"]}, 
                    seed=3
                )
                self.assertEqual(uniform.continually_learn.replay_selection, "uniform")
                with self.assertRaisesRegex(ValueError, "replay_selection"):
                    _build_trial_config(
                        _SuggestionTrial(), "continual", family, "mnist", 1, results_path="files/results/hpo", search_space_overrides={"replay_selection": ["confidence"]}, 
                        seed=3
                    )
        for family in ("dit_classifier", "dit_encoder_decoder_classifier", "unet_classifier"):
            with self.subTest(family=family):
                scored = _build_trial_config(
                    _SuggestionTrial(), "continual", family, "mnist", 1, results_path="files/results/hpo", search_space_overrides={"replay_selection": ["confidence"]}, 
                    seed=3
                )
                self.assertEqual(scored.continually_learn.replay_selection, "confidence")

    def test_search_overrides_reject_silent_coercion_and_ignored_settings(self) -> None:
        """Reject malformed controls before they can become misleading trial metadata.

        Returns:
            None: Applied override schemas and exact integer counts are checked.
        """

        for value in (2.5, True, "2", float("nan")):
            for name in ("batch_size", "test_steps_t500"):
                with self.subTest(value=value, name=name), self.assertRaises(ValueError):
                    _TrialView(_SuggestionTrial(), overrides={name: [value]}).suggest_categorical(
                        name, [1, 2]
                    )
        for override in (0.1, [0.1], {"choices": [0.1]}, {"loww": 0.1}, {"log": "false"}, {"low": float("nan")}, {"high": float("inf")}, {"low": 2., "high": 1.}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                _TrialView(_SuggestionTrial(), overrides={"rate": override}).suggest_float(
                    "rate", 0.1, 1.
                )
        with self.assertRaisesRegex(ValueError, "requires only 'choices'"):
            _TrialView(_SuggestionTrial(), overrides={"batch_size": {"low": 2}}).suggest_categorical(
                "batch_size", [2, 4]
            )
        for override in ({"low": 1.5}, {"step": True}, {"step": 0}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                _TrialView(_SuggestionTrial(), overrides={"depth": override}).suggest_int("depth", 1, 4)

    def test_reverse_sampling_is_tuned_only_when_it_affects_replay(self) -> None:
        """Exclude unused reverse-process dimensions from loss objectives.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        generation_trial = _SuggestionTrial()
        generation = _build_trial_config(
            generation_trial, 
            "generation", 
            "diffusion_transformer", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            seed=3
        )
        self.assertEqual(generation.model.wrapper_kwargs["test_steps"], 50)
        self.assertEqual(generation.model.wrapper_kwargs["test_cfg_scale"], 4.)
        self.assertEqual(generation.model.wrapper_kwargs["test_eta"], 0.)
        self.assertEqual(generation.training.monitor, "val_noise_loss")
        self.assertNotIn("test_cfg_scale", generation_trial.params)
        self.assertNotIn("test_eta", generation_trial.params)
        self.assertFalse(any(
            name.startswith("test_steps_t") for name in generation_trial.params
        ))

        continual_trial = _SuggestionTrial()
        continual = _build_trial_config(
            continual_trial, 
            "continual", 
            "diffusion_transformer", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=4, 
            task_size=2, 
            seed=3
        )
        self.assertEqual(continual.model.wrapper_kwargs["test_steps"], 20)
        self.assertIn("test_steps_t500", continual_trial.params)
        self.assertIn("test_cfg_scale", continual_trial.params)
        self.assertIn("test_eta", continual_trial.params)

        for strategy in ("new_only", "cumulative"):
            with self.subTest(strategy=strategy):
                trial = _SuggestionTrial()
                config = _build_trial_config(
                    trial, "continual", "dit_classifier", "mnist", 1, results_path="files/results/hpo", class_num=4, 
                    task_size=2, search_space_overrides={"continual_strategy": [strategy]}, 
                    seed=3
                )
                self.assertFalse(config.continually_learn.use_generative_replay)
                self.assertNotIn("test_cfg_scale", trial.params)
                self.assertNotIn("test_eta", trial.params)
                self.assertFalse(any(name.startswith("test_steps_t") for name in trial.params))

        vae = _build_trial_config(
            _SuggestionTrial(), 
            "generation", 
            "vae", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            seed=3
        )
        self.assertEqual(vae.training.monitor, "val_mean_squared_error")

    def test_swap_noise_override_removes_incompatible_hpo_dimensions(
        self
    ) -> None:
        """Keep x0 HPO variational, sampleable, and trajectory-free.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        dit_vae_overrides = {
            "vit_block_ids": [1, 4], 
            "use_decoder_ids": [4], 
            "reshaper_ids_dict": {2: "flatten", 3: "unflatten"}, 
            "reshaper_kwargs": {
                "add_kl": True, 
                "latent_dim_ratio": [1.0]
            }
        }
        with self.assertRaisesRegex(ValueError, "before and after"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                {
                    "vit_block_ids": [1], 
                    "reshaper_ids_dict": {
                        1: "flatten", 2: "unflatten"
                    }, 
                    "reshaper_kwargs": {"add_kl": True}
                }, 
                {"swap_noise_image": True}
            )
        for incomplete_topology in (
            {
                "vit_block_ids": [4], 
                "use_decoder_ids": [4]
            }, 
            {
                "vit_block_ids": [1], 
                "cls_token_regularizer_ids": [4]
            }
        ):
            with self.subTest(incomplete_topology=incomplete_topology):
                with self.assertRaisesRegex(
                    ValueError, "actual encoder and decoder"
                ):
                    _validate_swap_noise_hpo(
                        "diffusion_transformer", 
                        {
                            **incomplete_topology, 
                            "reshaper_ids_dict": {
                                2: "flatten", 3: "unflatten"
                            }, 
                            "reshaper_kwargs": {"add_kl": True}
                        }, 
                        {"swap_noise_image": True}
                    )

        with self.assertRaisesRegex(ValueError, "reshaper_kwargs"):
            _build_trial_config(
                _SuggestionTrial(), 
                "continual", 
                "diffusion_transformer", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                class_num=4, 
                task_size=2, 
                wrapper_overrides={"swap_noise_image": True}, 
                seed=3
            )

        trial = _SuggestionTrial()
        config = _build_trial_config(
            trial, 
            "continual", 
            "diffusion_transformer", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            class_num=4, 
            task_size=2, 
            model_overrides=dit_vae_overrides, 
            wrapper_overrides={"swap_noise_image": True}, 
            seed=3
        )
        self.assertTrue(config.model.wrapper_kwargs["swap_noise_image"])
        self.assertEqual(config.model.wrapper_kwargs["image_loss_coef"], 0.)
        self.assertGreater(config.model.wrapper_kwargs["kl_loss_coef"], 0.)
        self.assertEqual(config.model.kwargs["depth"], 4)
        self.assertNotIn("image_loss_coef", trial.params)
        self.assertIn("kl_loss_coef", trial.params)
        self.assertNotIn("depth", trial.params)
        self.assertNotIn("test_cfg_scale", trial.params)
        self.assertNotIn("test_eta", trial.params)
        self.assertFalse(any(
            name.startswith("test_steps_t") for name in trial.params
        ))

        generation_trial = _SuggestionTrial()
        generation = _build_trial_config(
            generation_trial, 
            "generation", 
            "diffusion_transformer", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            model_overrides=dit_vae_overrides, 
            wrapper_overrides={
                "swap_noise_image": True, 
                "kl_loss_coef": 0.02
            }, 
            seed=3
        )
        self.assertEqual(generation.model.wrapper_kwargs["kl_loss_coef"], 0.02)
        self.assertNotIn("kl_loss_coef", generation_trial.params)
        self.assertEqual(generation.training.monitor, "val_noise_loss")
        self.assertFalse(generation.reporting.save_final_gifs)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                dit_vae_overrides, 
                {"swap_noise_image": True, "kl_loss_coef": float("nan")}
            )

        unet = _build_trial_config(
            _SuggestionTrial(), 
            "generation", 
            "unet", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            model_overrides={
                "reshaper_kwargs": {"add_kl": True}, 
                "use_skip_connections": True
            }, 
            wrapper_overrides={"swap_noise_image": True}, 
            seed=3
        )
        self.assertTrue(unet.model.wrapper_kwargs["swap_noise_image"])

        classifier = _build_trial_config(
            _SuggestionTrial(), 
            "joint", 
            "dit_classifier", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            model_overrides=dit_vae_overrides, 
            wrapper_overrides={"swap_noise_image": True}, 
            seed=3
        )
        self.assertTrue(classifier.model.wrapper_kwargs["swap_noise_image"])

        with self.assertRaisesRegex(ValueError, "noise_loss_coef"):
            _build_trial_config(
                _SuggestionTrial(), 
                "generation", 
                "diffusion_transformer", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                model_overrides=dit_vae_overrides, 
                wrapper_overrides={
                    "swap_noise_image": True, 
                    "noise_loss_coef": 0.5
                }, 
                seed=3
            )

        with self.assertRaisesRegex(ValueError, "swap_noise_image"):
            _build_trial_config(
                _SuggestionTrial(), 
                "continual", 
                "diffusion_transformer", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                use_distillation=True, 
                class_num=4, 
                task_size=2, 
                wrapper_overrides={"swap_noise_image": True}, 
                seed=3
            )

        with tempfile.TemporaryDirectory() as temporary:
            results_path = Path(temporary) / "hpo"
            with self.assertRaisesRegex(ValueError, "swap_noise_image"):
                run_hpo(
                    "continual", 
                    "diffusion_transformer", 
                    dataset_name="mnist", 
                    n_trials=1, 
                    epochs=1, 
                    results_path=str(results_path), 
                    use_distillation=True, 
                    class_num=4, 
                    task_size=2, 
                    wrapper_overrides={"swap_noise_image": True}
                )
            self.assertFalse(results_path.exists())

        with tempfile.TemporaryDirectory() as temporary:
            results_path = Path(temporary) / "hpo"
            with self.assertRaisesRegex(ValueError, "reshaper_kwargs"):
                run_hpo(
                    "generation", 
                    "diffusion_transformer", 
                    dataset_name="mnist", 
                    n_trials=1, 
                    epochs=1, 
                    results_path=str(results_path), 
                    wrapper_overrides={"swap_noise_image": True}
                )
            self.assertFalse(results_path.exists())

    def test_swap_noise_multilevel_topology_fixes_sufficient_depth(self) -> None:
        """Derive Copy35 depth and reject topology that crosses its bridge.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        topology = {
            "vit_block_ids": [1, 3, 5, 13, 15], 
            "use_decoder_ids": [13, 15], 
            "connection_ids_dict": {8: [3], 10: [1], 12: [7]}, 
            "cross_attention_ids_dict": {13: [9], 15: [11]}, 
            "downsample_ids": [2, 4], 
            "reshaper_ids_dict": {
                6: "flatten", 7: "unflatten", 
                8: "flatten", 9: "unflatten", 
                10: "flatten", 11: "unflatten"
            }, 
            "reshaper_kwargs": {
                "add_kl": True, 
                "latent_dim_ratio": [1 / 32, 1 / 128, 1 / 256]
            }, 
            "upsample_ids": [12, 14]
        }
        derived_trial = _SuggestionTrial()
        derived = _build_trial_config(
            derived_trial, 
            "generation", 
            "diffusion_transformer", 
            "cifar10", 
            epochs=1, 
            results_path="files/results/hpo", 
            model_overrides=topology, 
            wrapper_overrides={"swap_noise_image": True}, 
            seed=3
        )
        self.assertEqual(derived.model.kwargs["depth"], 15)
        self.assertNotIn("depth", derived_trial.params)

        fixed_trial = _SuggestionTrial()
        fixed = _build_trial_config(
            fixed_trial, 
            "generation", 
            "diffusion_transformer", 
            "cifar10", 
            epochs=1, 
            results_path="files/results/hpo", 
            model_overrides={**topology, "depth": 16}, 
            wrapper_overrides={"swap_noise_image": True}, 
            seed=3
        )
        self.assertEqual(fixed.model.kwargs["depth"], 16)
        self.assertNotIn("depth", fixed_trial.params)

        with self.assertRaisesRegex(ValueError, "cover every fixed topology"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                {**topology, "depth": 14}, 
                {"swap_noise_image": True}
            )
        with self.assertRaisesRegex(ValueError, "inside the central bridge"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                {**topology, "vit_block_ids": [1, 6, 13, 15]}, 
                {"swap_noise_image": True}
            )
        with self.assertRaisesRegex(ValueError, "explicit vit_block_ids"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                {
                    name: value for name, value in topology.items()
                    # Remove explicit depth IDs to exercise missing-route validation.
                    if name != "vit_block_ids"
                }, 
                {"swap_noise_image": True}
            )

    def test_swap_noise_preflight_validates_multilevel_latent_ratios(
        self
    ) -> None:
        """Match ordered ratio lists to pairs without rejecting latent builders.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        model_overrides = {
            "depth": 6, 
            "vit_block_ids": [1, 6], 
            "use_decoder_ids": [6], 
            "reshaper_ids_dict": {
                2: "flatten", 3: "unflatten", 
                4: "flatten", 5: "unflatten"
            }, 
            "reshaper_kwargs": {
                "add_kl": True, 
                "latent_dim_ratio": [0.5, np.float32(0.25)]
            }, 
            # This route builds the second posterior during training. Sampling
            # replaces the complete flatten stage with its supplied latent.
            "connection_ids_dict": {4: [0]}
        }
        self.assertEqual(
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                model_overrides, 
                {"swap_noise_image": True}
            ), 
            (True, None)
        )

        for invalid_ratios in (
            0.5, 
            (0.5, 0.25), 
            [0.5]
        ):
            invalid_overrides = {
                **model_overrides, 
                "reshaper_kwargs": {
                    "add_kl": True, 
                    "latent_dim_ratio": invalid_ratios
                }
            }
            with self.subTest(invalid_ratios=invalid_ratios):
                with self.assertRaisesRegex(ValueError, "latent_dim_ratio"):
                    _validate_swap_noise_hpo(
                        "diffusion_transformer", 
                        invalid_overrides, 
                        {"swap_noise_image": True}
                    )

        for unchecked_ratios in (
            [0.5, 0.0], 
            [0.5, float("nan")], 
            [0.5, float("inf")], 
            [0.5, True], 
            [0.5, "0.25"]
        ):
            unchecked_overrides = {
                **model_overrides, 
                "reshaper_kwargs": {
                    "add_kl": True, 
                    "latent_dim_ratio": unchecked_ratios
                }
            }
            with self.subTest(unchecked_ratios=unchecked_ratios):
                self.assertEqual(
                    _validate_swap_noise_hpo(
                        "diffusion_transformer", 
                        unchecked_overrides, 
                        {"swap_noise_image": True}
                    ), 
                    (True, None)
                )

        for invalid_reshapers in (
            {2: "flatten", 4: "unflatten"}, 
            {
                2: "flatten", 3: "unflatten", 
                5: "unflatten"
            }
        ):
            invalid_overrides = {
                **model_overrides, 
                "reshaper_ids_dict": invalid_reshapers
            }
            with self.subTest(invalid_reshapers=invalid_reshapers):
                with self.assertRaisesRegex(ValueError, "consecutive"):
                    _validate_swap_noise_hpo(
                        "diffusion_transformer", 
                        invalid_overrides, 
                        {"swap_noise_image": True}
                    )

        separated_pairs = {
            **model_overrides, 
            "reshaper_ids_dict": {
                2: "flatten", 3: "unflatten", 
                5: "flatten", 6: "unflatten"
            }
        }
        with self.assertRaisesRegex(ValueError, "central bridge"):
            _validate_swap_noise_hpo(
                "diffusion_transformer", 
                separated_pairs, 
                {"swap_noise_image": True}
            )

    def test_swap_noise_preflight_retains_true_decoder_bypass_guard(
        self
    ) -> None:
        """Only a route whose target is a flatten stage may cross the boundary.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        base_overrides = {
            "depth": 6, 
            "vit_block_ids": [1, 6], 
            "use_decoder_ids": [6], 
            "reshaper_ids_dict": {
                2: "flatten", 3: "unflatten", 
                4: "flatten", 5: "unflatten"
            }, 
            "reshaper_kwargs": {
                "add_kl": True, 
                "latent_dim_ratio": [0.5, 0.25]
            }
        }
        for route_name in (
            "connection_ids_dict", 
            "cross_attention_ids_dict"
        ):
            with self.subTest(route_name=route_name, target="flatten"):
                _validate_swap_noise_hpo(
                    "diffusion_transformer", 
                    {**base_overrides, route_name: {4: [0]}}, 
                    {"swap_noise_image": True}
                )
            with self.subTest(route_name=route_name, target="decoder"):
                with self.assertRaisesRegex(ValueError, "cannot bypass"):
                    _validate_swap_noise_hpo(
                        "diffusion_transformer", 
                        {**base_overrides, route_name: {6: [0]}}, 
                        {"swap_noise_image": True}
                    )

    def test_stochastic_u_vae_hpo_templates_construct(self) -> None:
        """Keep U-VAE reshaper pairs in the central stochastic bridge.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        import tensorflow as tf
        from diffusion.models.transformer.di_t_classifier import DiTClassifier


        class ArchitectureTrial(_SuggestionTrial):
            """Force one classifier architecture while accepting other choices.

            This fixture implements only the interface required by its surrounding
            regression tests. Construction and mutable state are described by ``__init__``;
            it does not provide a general production replacement.

            Args:
                architecture (str): Classifier architecture name to return for the
                    architecture suggestion.

            Returns:
                ArchitectureTrial: A new local test fixture with independent instance state.
            """

            def __init__(self, architecture: str) -> None:
                """Create a deterministic trial with one forced classifier architecture.

                The superclass initializes the parameter log; architecture is retained for
                later suggest_categorical calls.

                Args:
                    architecture (str): Classifier architecture name to return for the
                        architecture suggestion.

                Returns:
                    None: The fixture state is initialized in place.
                """

                super().__init__()
                self.architecture = architecture

            def suggest_categorical(
                self, name: str, choices: list[object]
            ) -> object:
                """Select controlled classifier settings and record the chosen category.

                Classifier architecture follows self.architecture, aggregation is last,
                classifier_only_cls_token is True, and each latent pair has width 16. Other
                suggestions use choices[0].

                Args:
                    name (str): Suggestion name used to select a fixture override.
                    choices (list[object]): Permitted categories; the first is used when no
                        fixture override applies.

                Returns:
                    object: Forced architecture, aggregation route, token switch, latent
                    width, or first category, stored in params.
                """

                # Force the classifier architecture selected by this test.
                if name.startswith("classifier_architecture"):
                    value = self.architecture
                # Test aggregation from the final feature depth only.
                elif name == "feature_aggregation":
                    value = "last"
                # Keep the classification token in the classifier branch.
                elif name == "classifier_only_cls_token":
                    value = True
                # Give each stochastic reshaper pair the same latent width.
                elif name.startswith("clf_latent_dim_pair"):
                    value = 16
                # Use the first valid choice for controls outside this fixture.
                else:
                    value = choices[0]
                self.params[name] = value
                return value

        inputs = (
            tf.zeros((2, 8, 8, 1)), 
            tf.zeros(tuple([2]), tf.int32), 
            tf.constant([1, 2], tf.uint8)
        )
        for architecture, latent_count in (
            ("u_vae", 1), 
            ("u_multilevel_vae", 3)
        ):
            network_kwargs = {
                "num_classes": 2, 
                "use_cfg": True, 
                "timesteps": 4, 
                "image_size": 8, 
                "channels": 1, 
                "patch_size": 2, 
                "dim": 8, 
                "depth": 1, 
                "mha_num_heads": 1, 
                "vit_block_mlp_ratio": 1.
            }
            architecture_trial = ArchitectureTrial(architecture)
            _suggest_joint(
                architecture_trial, 
                "dit_classifier", 
                network_kwargs, 
                {}, 
                image_size=8
            )
            flattened_dims = [32, 80, 136][:latent_count]
            latent_ratios = network_kwargs[
                "clf_reshaper_kwargs"
            ]["latent_dim_ratio"]
            self.assertEqual(len(latent_ratios), latent_count)
            for index, (ratio, flattened_dim) in enumerate(
                zip(latent_ratios, flattened_dims), start=1
            ):
                self.assertEqual(ratio * flattened_dim, 16)
                self.assertIn(
                    f"clf_latent_dim_pair{index}", 
                    architecture_trial.params
                )
            network = DiTClassifier(**network_kwargs)
            outputs = network(inputs, full_return=True, training=False)
            self.assertEqual(len(outputs["clf_z_vals_list"]), latent_count)
            # Count only the decoding side of each flatten/unflatten pair.
            unflatten_ids = {
                depth for depth, reshape_type in
                network.clf_reshaper_ids_dict.items()
                if reshape_type == "unflatten"
            }
            self.assertEqual(len(unflatten_ids), latent_count)
            self.assertEqual(
                sum(
                    reshape_type == "flatten"
                    for reshape_type in network.clf_reshaper_ids_dict.values()
                ), 
                latent_count
            )
            # The multilevel VAE has additional skip connections to verify.
            if architecture == "u_multilevel_vae":
                self.assertEqual(
                    network_kwargs["clf_connection_ids_dict"][-1], [-1]
                )
                self.assertEqual(
                    network.clf_connection_ids_dict, 
                    {8: [3], 10: [1], 12: [7], 16: [15]}
                )
            self.assertTrue(all(
                depth > max(network.clf_downsample_ids)
                and depth < min(network.clf_upsample_ids)
                for depth in network.clf_reshaper_ids_dict
            ))

    def test_all_feature_aggregation_forces_every_classifier_width(self) -> None:
        """Project concatenated main features before every classifier template.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        class AllAggregationTrial(_SuggestionTrial):
            """Select one architecture and all-depth feature aggregation.

            This fixture implements only the interface required by its surrounding
            regression tests. Construction and mutable state are described by ``__init__``;
            it does not provide a general production replacement.

            Args:
                architecture (str): Classifier architecture name to return for the
                    architecture suggestion.

            Returns:
                AllAggregationTrial: A new local test fixture with independent instance
                state.
            """

            def __init__(self, architecture: str) -> None:
                """Create a deterministic trial with one forced classifier architecture.

                The superclass initializes the parameter log; architecture is retained for
                later suggest_categorical calls.

                Args:
                    architecture (str): Classifier architecture name to return for the
                        architecture suggestion.

                Returns:
                    None: The fixture state is initialized in place.
                """

                super().__init__()
                self.architecture = architecture

            def suggest_categorical(
                self, name: str, choices: list[object]
            ) -> object:
                """Select controlled classifier settings and record the chosen category.

                Classifier architecture follows self.architecture, aggregation is all,
                classifier_only_cls_token is True, and each latent pair has width 16. Other
                suggestions use choices[0].

                Args:
                    name (str): Suggestion name used to select a fixture override.
                    choices (list[object]): Permitted categories; the first is used when no
                        fixture override applies.

                Returns:
                    object: Forced architecture, aggregation route, token switch, latent
                    width, or first category, stored in params.
                """

                # Force the classifier architecture selected by this test.
                if name.startswith("classifier_architecture"):
                    value = self.architecture
                # Test aggregation across every feature depth.
                elif name == "feature_aggregation":
                    value = "all"
                # Keep the classification token in the classifier branch.
                elif name == "classifier_only_cls_token":
                    value = True
                # Give each stochastic reshaper pair the same latent width.
                elif name.startswith("clf_latent_dim_pair"):
                    value = 16
                # Use the first valid choice for controls outside this fixture.
                else:
                    value = choices[0]
                self.params[name] = value
                return value

        for architecture in (
            "linear", "connection", "u_shape", "u_vae", 
            "u_multilevel_vae"
        ):
            network_kwargs = {
                "patch_size": 2, 
                "dim": 8
            }
            with self.subTest(architecture=architecture):
                _suggest_joint(
                    AllAggregationTrial(architecture), 
                    "dit_classifier", 
                    network_kwargs, 
                    {}, 
                    image_size=8
                )
                self.assertEqual(network_kwargs["clf_dim"], 8)
                self.assertIs(network_kwargs["clf_dim_forced"], True)

    def test_run_hpo_accepts_singleton_transfer_objectives(self) -> None:
        """Later task cells make singleton-first CL objectives computable.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        accuracy_matrix = [
            [np.nan, np.nan, np.nan], 
            [0.80, 0.75, np.nan], 
            [0.65, 0.70, 0.85]
        ]
        metrics = _continual_metrics(accuracy_matrix)
        self.assertAlmostEqual(metrics["average_forgetting"], 0.10)
        self.assertAlmostEqual(metrics["backward_transfer"], -0.05)

        with tempfile.TemporaryDirectory() as temporary:
            results_path = Path(temporary) / "hpo"
            trial_results = Path(temporary) / "trial-results"
            study = _Study(_RuntimeTrial(number=0))
            builder_kwargs: dict[str, object] = {}

            def fake_builder(*args: object, **kwargs: object) -> Config:
                """Capture builder controls and return a minimal continual CNN Config.

                Args:
                    *args (object): Builder positional inputs; ignored and empty by default.
                    **kwargs (object): Builder options copied into the enclosing
                        builder_kwargs mapping; empty by default.

                Returns:
                    Config: Continual CNN configuration with ensemble selection disabled. No
                    datasets or networks are constructed by this test double.
                """

                del args
                builder_kwargs.update(kwargs)
                return Config(
                    model={"name": "cnn"}, 
                    hpo={"use_ensemble_accuracy": False}, 
                    training={"task": "continual"}
                )

            def fake_main(*args: object, **kwargs: object) -> dict[str, object]:
                """Expose staged validation continual metrics without fitting a model.

                The closure supplies metrics computed from a matrix with an undefined first
                singleton task. It creates the temporary trial output directory so the real
                HPO artifact path handling can proceed.

                Args:
                    *args (object): Main positional inputs; ignored and empty by default.
                    **kwargs (object): Main keyword inputs; ignored and empty by default.

                Returns:
                    dict[str, object]: Empty history, the precomputed validation continual
                    metric mapping, and the temporary result path.
                """

                del args, kwargs
                trial_results.mkdir(parents=True, exist_ok=True)
                return {
                    "history": {}, 
                    "evaluations": {
                        "validation_continual_metrics": metrics
                    }, 
                    "results_path": str(trial_results)
                }

            with patch("optuna.create_study", return_value=study), \
                    patch("common.hpo.hpo._build_trial_config", side_effect=fake_builder), \
                    patch("common.hpo.hpo.main", side_effect=fake_main), \
                    patch("common.hpo.hpo.tf.keras.backend.clear_session"), \
                    patch("common.hpo.hpo.gc.collect"):
                returned = run_hpo(
                    "continual", 
                    "cnn", 
                    dataset_name="mnist", 
                    n_trials=1, 
                    epochs=1, 
                    results_path=str(results_path), 
                    class_num=3, 
                    task_size=1, 
                    objective_metrics=(
                        "average_forgetting", 
                        "backward_transfer"
                    )
                )

            self.assertIs(returned, study)
            self.assertEqual(builder_kwargs["class_num"], 3)
            self.assertEqual(builder_kwargs["task_size"], 1)
            np.testing.assert_allclose(study.value, [0.10, -0.05])

    def test_builder_sets_runtime_continual_and_objective_metadata(self) -> None:
        """Preserve runtime controls, continual schedules, and objective metadata in trial Configs.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        config = _build_trial_config(
            _SuggestionTrial(), 
            "continual", 
            "dit_classifier", 
            "mnist", 
            epochs=1, 
            results_path="files/results/hpo", 
            use_ensemble_accuracy=True, 
            objective_metrics=[
                "final_average_accuracy", 
                "average_forgetting"
            ], 
            dtype_policy="mixed_float16", 
            deterministic_ops=True, 
            snapshot_network_name="ema", 
            class_num=4, 
            class_order=[0, 1, 2, 3], 
            task_groups=[[0, 1], [2, 3]], 
            task_size=2, 
            class_order_mode="fixed", 
            task_order_mode="random", 
            seed=17
        )
        self.assertEqual(config.training.dtype_policy, "mixed_float16")
        self.assertTrue(config.training.deterministic_ops)
        self.assertFalse(Config().continually_learn.save_task_checkpoints)
        self.assertTrue(config.continually_learn.save_task_checkpoints)
        self.assertEqual(config.continually_learn.seed, 17)
        self.assertTrue(config.continually_learn.use_ensemble_accuracy)
        self.assertTrue(config.continually_learn.evaluate_ensemble_accuracy)
        self.assertEqual(config.continually_learn.snapshot_network_name, "ema")
        self.assertEqual(config.continually_learn.class_num, 4)
        self.assertEqual(config.continually_learn.class_order, [0, 1, 2, 3])
        self.assertEqual(
            config.continually_learn.task_groups, 
            [[0, 1], [2, 3]]
        )
        self.assertEqual(config.continually_learn.task_size, 2)
        self.assertEqual(config.continually_learn.task_order_mode, "random")
        self.assertEqual(
            config.hpo["objective_metrics"], 
            ["final_average_accuracy", "average_forgetting"]
        )
        self.assertEqual(
            config.hpo["objective_directions"], 
            ["maximize", "minimize"]
        )

    def test_real_optuna_recovery_queue_is_persistent_and_idempotent(self) -> None:
        """Persist an Optuna recovery retry exactly once across repeated queue discovery.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with tempfile.TemporaryDirectory() as temporary:
            study_root = Path(temporary)
            study = optuna.create_study(
                study_name="recovery-test", 
                storage=optuna.storages.InMemoryStorage(), 
                direction="maximize"
            )
            source = study.ask()
            source_depth = source.suggest_int("depth", 1, 4)
            committed = (
                study_root
                / "checkpoints"
                / f"trial-{source.number:04d}"
            )
            save_task_checkpoint(
                committed, 
                completed_task_index=0, 
                state={
                    "class_order": [0], 
                    "task_groups": [[0]]
                }
            )

            self.assertEqual(
                _enqueue_recovery_trials(study, study_root), 
                tuple([source.number])
            )
            self.assertEqual(_enqueue_recovery_trials(study, study_root), ())
            # Select pending retries, excluding completed or failed trials.
            queued = [
                trial
                for trial in study.get_trials(deepcopy=False)
                if trial.state.name == "WAITING"
            ]
            self.assertEqual(len(queued), 1)
            self.assertEqual(
                queued[0].system_attrs["fixed_params"], 
                {"depth": source_depth}
            )
            self.assertEqual(
                queued[0].user_attrs["resume_original_trial_number"], 
                source.number
            )
            self.assertTrue(
                queued[0].user_attrs["resume_has_task_checkpoint"]
            )
            self.assertEqual(
                study.user_attrs["recovery_enqueued_trial_numbers"], 
                [source.number]
            )

    def test_abandoned_trial_without_boundary_is_retried_from_task_zero(self) -> None:
        """An empty root retries parameters but is not a model resume path.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        with tempfile.TemporaryDirectory() as temporary:
            study_root = Path(temporary)
            checkpoint_dir = study_root / "checkpoints" / "trial-0002"
            checkpoint_dir.mkdir(parents=True)
            # A fake marker cannot upgrade an incomplete directory.
            fake = checkpoint_dir / "task-0000"
            fake.mkdir()
            (fake / "COMMITTED").touch()
            self.assertFalse(_has_committed_task_checkpoint(checkpoint_dir))

            trial = _RuntimeTrial(number=3)
            source = _FrozenTrial(2, {"depth": 4})
            study = _Study(trial, [source])
            self.assertEqual(
                _enqueue_recovery_trials(study, study_root), 
                tuple([2])
            )
            params, attrs = study.enqueued[0]
            self.assertEqual(params, {"depth": 4})
            self.assertFalse(attrs["resume_has_task_checkpoint"])
            self.assertEqual(
                Path(attrs["resume_checkpoint_dir"]), 
                checkpoint_dir.resolve()
            )

    def test_failed_trial_is_requeued_only_with_a_committed_boundary(self) -> None:
        """Retry failed trials only when task-level recovery state is valid.

        Args:
            None.

        Returns:
            None: Only the recoverable failed trial is enqueued.
        """

        with tempfile.TemporaryDirectory() as temporary:
            study_root = Path(temporary)
            committed_root = (
                study_root / "checkpoints" / "trial-0003"
            )
            save_task_checkpoint(
                committed_root, 
                completed_task_index=0, 
                state={
                    "class_order": [0, 1], 
                    "task_groups": [[0], [1]]
                }
            )

            runtime_trial = _RuntimeTrial(number=5)
            recoverable = _FrozenTrial(
                3, 
                {"depth": 2}, 
                state="FAIL"
            )
            unrecoverable = _FrozenTrial(
                4, 
                {"depth": 3}, 
                state="FAIL"
            )
            study = _Study(
                runtime_trial, 
                [recoverable, unrecoverable]
            )

            self.assertEqual(
                _enqueue_recovery_trials(study, study_root), 
                tuple([3])
            )
            self.assertEqual(len(study.enqueued), 1)
            params, attrs = study.enqueued[0]
            self.assertEqual(params, {"depth": 2})
            self.assertTrue(attrs["resume_has_task_checkpoint"])
            self.assertEqual(attrs["resume_source_trial_number"], 3)
            self.assertEqual(
                study.user_attrs["recovery_enqueued_trial_numbers"], 
                [3]
            )

    def test_sampler_rng_round_trip_preserves_both_tpe_streams(self) -> None:
        """Reopened TPE sampling continues after the persisted draw cursor.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        source = optuna.samplers.TPESampler(seed=29)
        source_tpe = source._rng.rng
        source_random = source._random_sampler._rng.rng
        source_tpe.randint(0, 1000, size=7)
        source_random.randint(0, 1000, size=5)
        state = _capture_sampler_rng_state(source)
        expected_tpe = source_tpe.randint(0, 2**31 - 1, size=16)
        expected_random = source_random.randint(0, 2**31 - 1, size=16)

        reopened = optuna.samplers.TPESampler(seed=999)
        _restore_sampler_rng_state(reopened, state)
        np.testing.assert_array_equal(
            expected_tpe, 
            reopened._rng.rng.randint(0, 2**31 - 1, size=16)
        )
        np.testing.assert_array_equal(
            expected_random, 
            reopened._random_sampler._rng.rng.randint(
                0, 2**31 - 1, size=16
            )
        )

    def test_resume_spec_mismatch_fails_before_optuna_load(self) -> None:
        """A changed seed/identity cannot create or load another DB study.

        Args:
            None.

        Returns:
            None: Assertions verify the stated regression; failures are reported
                to the unittest runner.
        """

        with tempfile.TemporaryDirectory() as temporary:
            study_root = Path(temporary)
            (study_root / "study.db").touch()
            original = _make_study_spec(
                study_name="continual-dit_classifier-cifar10", 
                task="continual", 
                model_name="dit_classifier", 
                dataset_name="CIFAR10", 
                epochs=1, 
                use_ensemble_accuracy=False, 
                ensemble_accuracy_kwargs=None, 
                fit_method="fit", 
                fit_kwargs={}, 
                teacher_network=None, 
                effective_distillation=False, 
                objective_metrics=tuple(["final_average_accuracy"]), 
                objective_directions=tuple(["maximize"]), 
                dtype_policy="float32", 
                deterministic_ops=False, 
                snapshot_network_name="raw", 
                class_num=None, 
                class_order=None, 
                task_groups=None, 
                task_size=1, 
                class_order_mode="fixed", 
                task_order_mode="fixed", 
                seed=11
            )
            self.assertEqual(SEARCH_SPACE_VERSION, 14)
            self.assertEqual(original["search_space_version"], 14)
            self.assertEqual(original["training_semantics_version"], 5)
            # Old studies used sampled label discovery and report-selected
            # public scores; resuming them would mix scientific protocols.
            cases = (
                ("seed", original, 12), 
                ("protocol", {**original, "search_space_version": 9}, 11), 
                ("legacy_clipping", {**original, "search_space_version": 12}, 11), 
                ("legacy_training_semantics", {key: value for key, value in original.items()
                                               if key != "training_semantics_version"}, 11), 
                ("changed_training_semantics", {**original, "training_semantics_version": 1}, 11), 
                ("legacy_nonfinite_admission", {**original, "training_semantics_version": 3}, 11), 
                ("legacy_oom_failure", {**original, "training_semantics_version": 4}, 11)
            )
            for reason, stored_spec, requested_seed in cases:
                with self.subTest(reason=reason):
                    _write_study_spec(study_root, stored_spec)
                    with patch("optuna.load_study") as load_study:
                        with self.assertRaisesRegex(
                            ValueError, 
                            "specification differs"
                        ):
                            run_hpo(
                                "continual", 
                                "dit_classifier", 
                                n_trials=1, 
                                epochs=1, 
                                resume_from=study_root, 
                                seed=requested_seed
                            )
                    load_study.assert_not_called()

    def test_run_hpo_loads_root_and_publishes_trial_recovery_before_main(
        self
    ) -> None:
        """Load an existing study and publish its trial recovery metadata before training.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with tempfile.TemporaryDirectory() as temporary:
            study_root = Path(temporary) / "existing-study"
            study_root.mkdir()
            (study_root / "study.db").touch()
            checkpoint_dir = study_root / "checkpoints" / "trial-0004"
            save_task_checkpoint(
                checkpoint_dir, 
                completed_task_index=0, 
                state={
                    "class_order": [0], 
                    "task_groups": [[0]]
                }
            )
            result_dir = study_root / "completed-run"
            trial = _RuntimeTrial(number=5)
            source = _FrozenTrial(4, {"depth": 3})
            study = _Study(trial, [source])
            sampler = optuna.samplers.TPESampler(seed=100)
            study_spec = _make_study_spec(
                study_name=(
                    "continual-dit_classifier-cifar10-ensemble-accuracy"
                ), 
                task="continual", 
                model_name="dit_classifier", 
                dataset_name="CIFAR10", 
                epochs=1, 
                use_ensemble_accuracy=True, 
                ensemble_accuracy_kwargs=None, 
                fit_method="fit", 
                fit_kwargs={}, 
                teacher_network=None, 
                effective_distillation=False, 
                objective_metrics=(
                    "final_average_accuracy", 
                    "average_forgetting"
                ), 
                objective_directions=("maximize", "minimize"), 
                dtype_policy="mixed_float16", 
                deterministic_ops=True, 
                snapshot_network_name="raw", 
                class_num=4, 
                class_order=None, 
                task_groups=None, 
                task_size=2, 
                class_order_mode="fixed", 
                task_order_mode="fixed", 
                seed=100
            )
            _write_study_spec(study_root, study_spec)
            study.user_attrs.update({
                "study_spec": study_spec, 
                "study_spec_fingerprint": fingerprint_state(study_spec), 
                "sampler_rng_state": _capture_sampler_rng_state(sampler)
            })
            load_kwargs: dict[str, object] = {}
            main_observation: dict[str, object] = {}

            def fake_load_study(**kwargs: object) -> _Study:
                """Capture study-load arguments and return the prepared study double.

                Args:
                    **kwargs (object): All optuna.load_study keyword arguments, copied into
                        the enclosing load_kwargs log; empty by default.

                Returns:
                    _Study: The enclosing prepared study object, without opening a database.
                """

                load_kwargs.update(kwargs)
                return study

            def fake_builder(*args: object, **kwargs: object) -> Config:
                """Record builder options and return a continual ensemble trial Config.

                No network is constructed. The returned metadata permits the real HPO
                wrapper to attach recovery paths before invoking fake_main.

                Args:
                    *args (object): Accepted builder positional arguments; unused by this
                        fixture and empty by default.
                    **kwargs (object): Builder controls retained in main_observation for
                        assertions; empty by default.

                Returns:
                    Config: A continual DiT configuration with accuracy/forgetting
                    objectives and ensemble selection enabled.
                """

                main_observation["builder_kwargs"] = kwargs
                return Config(
                    model={"name": "dit_classifier"}, 
                    hpo={
                        "use_ensemble_accuracy": True, 
                        "objective_metrics": [
                            "final_average_accuracy", 
                            "average_forgetting"
                        ], 
                        "objective_directions": ["maximize", "minimize"]
                    }, 
                    training={"task": "continual"}
                )

            def fake_main(config: Config, **kwargs: object) -> dict[str, object]:
                """Observe published recovery metadata and emit fixed validation objectives.

                The fixture captures trial attributes and Config before creating its result
                directory. Its deliberately different history accuracy detects accidental
                objective routing through training history.

                Args:
                    config (Config): Trial Config after HPO attaches its runtime and
                        recovery metadata.
                    **kwargs (object): Optional main keywords accepted but ignored; empty by
                        default.

                Returns:
                    dict[str, object]: Fake history, validation metrics (accuracy 0.67,
                    forgetting 0.11), and the temporary result path.
                """

                del kwargs
                main_observation["attrs_before_main"] = dict(trial.user_attrs)
                main_observation["config"] = config
                result_dir.mkdir(exist_ok=True)
                return {
                    "history": {"task_val_accuracy": [0.99]}, 
                    "evaluations": {
                        "validation_continual_metrics": {
                            "final_average_accuracy": 0.67, 
                            "average_forgetting": 0.11
                        }
                    }, 
                    "results_path": str(result_dir)
                }

            with patch("optuna.load_study", side_effect=fake_load_study), \
                    patch("optuna.samplers.TPESampler", return_value=sampler), \
                    patch("common.hpo.hpo._build_trial_config", side_effect=fake_builder), \
                    patch("common.hpo.hpo.main", side_effect=fake_main), \
                    patch("common.hpo.hpo.tf.keras.backend.clear_session"), \
                    patch("common.hpo.hpo.gc.collect"):
                returned = run_hpo(
                    "continual", 
                    "dit_classifier", 
                    n_trials=1, 
                    epochs=1, 
                    use_ensemble_accuracy=True, 
                    objective_metrics=[
                        "final_average_accuracy", 
                        "average_forgetting"
                    ], 
                    dtype_policy="mixed_float16", 
                    deterministic_ops=True, 
                    resume_from=study_root, 
                    snapshot_network_name="raw", 
                    class_num=4, 
                    task_size=2, 
                    seed=100
                )

            self.assertIs(returned, study)
            self.assertEqual(study.value, (0.67, 0.11))
            self.assertIn(str((study_root / "study.db").resolve().as_posix()), 
                          load_kwargs["storage"])
            self.assertEqual(
                load_kwargs["study_name"], 
                "continual-dit_classifier-cifar10-ensemble-accuracy"
            )
            attrs = main_observation["attrs_before_main"]
            self.assertEqual(attrs["seed"], 100)
            self.assertEqual(attrs["checkpoint_dir"], str(checkpoint_dir))
            self.assertTrue(str(attrs["config_path"]).endswith("trial-0005.yaml"))
            self.assertEqual(attrs["resume_original_trial_number"], 4)
            self.assertEqual(attrs["resume_source_trial_number"], 4)
            self.assertEqual(study.enqueued, [
                (
                    {"depth": 3}, 
                    {
                        "resume_checkpoint_dir": str(checkpoint_dir.resolve()), 
                        "resume_has_task_checkpoint": True, 
                        "resume_original_trial_number": 4, 
                        "resume_source_trial_number": 4
                    }
                )
            ])
            self.assertEqual(
                study.user_attrs["recovery_enqueued_trial_numbers"], [4]
            )
            self.assertEqual(_enqueue_recovery_trials(study, study_root), ())
            self.assertEqual(len(study.enqueued), 1)
            config = main_observation["config"]
            self.assertEqual(config.continually_learn.checkpoint_dir, 
                             str(checkpoint_dir))
            self.assertEqual(config.continually_learn.resume_from, 
                             str(checkpoint_dir))
            builder_kwargs = main_observation["builder_kwargs"]
            self.assertEqual(builder_kwargs["dtype_policy"], "mixed_float16")
            self.assertTrue(builder_kwargs["deterministic_ops"])
            self.assertEqual(builder_kwargs["snapshot_network_name"], "raw")

    def test_umbrella_classifier_uses_prefixed_bounded_space(self) -> None:
        """Resolve one umbrella family with sealed bounds and KD controls.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        study = optuna.create_study(
            direction="maximize", 
            sampler=optuna.samplers.RandomSampler(seed=19)
        )
        configs: list[Config] = []
        space = {
            "model_family": ["unet_classifier"], 
            "learning_rate": {
                "low": 2e-4, 
                "high": 3e-4, 
                "log": True
            }, 
            "batch_size": [32], 
            "optimizer": ["adam"], 
            "clipnorm": [1.], 
            "timesteps": [500], 
            "test_steps": [20], 
            "snapshot_network_name": ["ema"], 
            "continual_strategy_multiclass": ["generative_replay"], 
            "clf_distil_scope_generative_replay": ["replay_only"], 
            "use_noise_distillation": [True], 
            "noise_distil_loss_coef": {
                "low": 0.1, 
                "high": 0.2, 
                "log": True
            }, 
            "wrapper_name": ["diffusion_classifier"], 
            "clf_distil_type": ["soft"], 
            "clf_distil_temperature": {
                "low": 2., 
                "high": 2.1, 
                "log": True
            }, 
            "replay_budget_mode": ["fixed_total"], 
            "replay_old_examples": [100], 
            "replay_current_examples": [100], 
            "replay_selection": ["all"]
        }

        def objective(trial: optuna.trial.Trial) -> float:
            """Build and retain one bounded umbrella-search Config without training.

            The enclosing search-space overrides select a raw classifier family and limit
            its architecture, distillation, and replay choices. This objective checks that
            actual Optuna suggestions fit the shared study specification.

            Args:
                trial (optuna.trial.Trial): Live trial receiving family-prefixed
                    hyperparameter suggestions.

            Returns:
                float: Constant 0.0, used only to complete the trial. The constructed Config
                is also appended to the enclosing configs list.
            """

            configs.append(_build_trial_config(
                trial, 
                "continual", 
                "diffusion_classifier", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                use_distillation=True, 
                class_num=4, 
                task_size=2, 
                max_train_samples=64, 
                max_val_samples=32, 
                search_space_overrides=space, 
                seed=19
            ))
            return 0.

        study.optimize(objective, n_trials=1)
        config = configs[0]
        trial = study.trials[0]

        self.assertEqual(config.hpo["study_model"], "diffusion_classifier")
        self.assertEqual(config.hpo["model_family"], "unet_classifier")
        self.assertEqual(config.model.name, "unet_classifier")
        self.assertEqual(config.dataset.max_train_samples, 64)
        self.assertEqual(config.dataset.max_val_samples, 32)
        self.assertGreaterEqual(config.optimizer.initial_learning_rate, 2e-4)
        self.assertLessEqual(config.optimizer.initial_learning_rate, 3e-4)
        self.assertEqual(config.optimizer.clipnorm, 1.)
        self.assertIsNone(config.optimizer.global_clipnorm)
        self.assertNotIn("unet_classifier.global_clipnorm", trial.params)
        self.assertTrue(config.continually_learn.use_generative_replay)
        self.assertEqual(config.continually_learn.replay_budget_mode, 
                         "fixed_total")
        self.assertEqual(config.continually_learn.snapshot_network_name, "ema")
        self.assertEqual(config.model.wrapper_kwargs["clf_distil_type"], "soft")
        self.assertGreaterEqual(
            config.model.wrapper_kwargs["clf_distil_temperature"], 2.
        )
        self.assertLessEqual(
            config.model.wrapper_kwargs["clf_distil_temperature"], 2.1
        )
        self.assertEqual(
            config.model.wrapper_kwargs["clf_distil_scope"], "replay_only"
        )
        self.assertGreater(
            config.model.wrapper_kwargs["noise_distil_loss_coef"], 0.
        )
        self.assertEqual(trial.params["model_family"], "unet_classifier")
        self.assertIn(
            "unet_classifier.snapshot_network_name", 
            trial.params
        )
        self.assertIn(
            "unet_classifier.clf_distil_temperature", 
            trial.params
        )
        self.assertIn(
            "unet_classifier.clf_distil_scope_generative_replay", 
            trial.params
        )
        self.assertTrue(all(
            name == "model_family" or name.startswith("unet_classifier.")
            for name in trial.params
        ))
        self.assertEqual(config.hpo["params"], trial.params)

    def test_run_hpo_forwards_tpe_startup_and_selects_best_trial(self) -> None:
        """Use real Optuna storage around a mocked, ordered objective.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        with tempfile.TemporaryDirectory() as temporary:
            current: dict[str, Config] = {}
            scores = [0.2, 0.8, 0.4]

            def fake_builder(
                trial: optuna.trial.Trial, 
                *args: object, 
                **kwargs: object
            ) -> Config:
                """Create the minimal Config carrying the live trial number.

                The fixture chooses a continual DiT model, raw-network evaluation, and
                ordinary accuracy. The Config is retained in current so mocked YAML loading
                returns the same trial settings without file I/O.

                Args:
                    trial (optuna.trial.Trial): Live Optuna trial whose number selects its
                        synthetic validation score.
                    *args (object): Remaining builder arguments, ignored and empty by
                        default.
                    **kwargs (object): Remaining builder options, ignored and empty by
                        default.

                Returns:
                    Config: New trial configuration also stored as current['config'].
                """

                del args, kwargs
                config = Config(
                    model={
                        "name": "dit_classifier", 
                        "wrapper_kwargs": {"test_network_name": "raw"}
                    }, 
                    hpo={
                        "trial_number": trial.number, 
                        "use_ensemble_accuracy": False
                    }, 
                    training={"task": "continual"}
                )
                current["config"] = config
                return config

            def fake_main(
                config: Config, 
                **kwargs: object
            ) -> dict[str, object]:
                """Return a trial-specific validation score and temporary output directory.

                The surrounding scores list supplies 0.2, 0.8, and 0.4 in trial-number
                order. No weights are trained; distinct values expose incorrect best-trial
                selection.

                Args:
                    config (Config): Trial settings containing hpo['trial_number'].
                    **kwargs (object): Additional main options, ignored and empty by
                        default.

                Returns:
                    dict[str, object]: Empty history, final_average_accuracy in the
                    validation continual mapping, and a newly created per-trial output path.
                """

                del kwargs
                trial_number = config.hpo["trial_number"]
                result_path = Path(temporary) / f"run-{trial_number}"
                result_path.mkdir()
                return {
                    "history": {}, 
                    "evaluations": {
                        "validation_continual_metrics": {
                            "final_average_accuracy": scores[trial_number]
                        }
                    }, 
                    "results_path": str(result_path)
                }

            original_sampler = optuna.samplers.TPESampler
            original_create_study = optuna.create_study

            def create_in_memory_study(**kwargs: object) -> object:
                """Create a real Optuna study while excluding persistent database storage.

                The storage option is removed from this local keyword mapping before calling
                the captured original create_study function. Other options, including
                sampler and directions, retain normal Optuna behavior. This isolates the
                regression from Windows database-file locks.

                Args:
                    **kwargs (object): Optuna study constructor options; empty by default.
                        storage, when supplied, is deliberately ignored by this fixture.

                Returns:
                    optuna.study.Study: Real study backed by Optuna's in-memory storage.
                """

                kwargs.pop("storage", None)
                return original_create_study(**kwargs)

            with patch(
                "optuna.samplers.TPESampler", 
                wraps=original_sampler
            ) as sampler_factory, patch(
                "optuna.create_study", 
                side_effect=create_in_memory_study
            ), patch(
                "common.hpo.hpo._build_trial_config", 
                side_effect=fake_builder
            ), patch(
                "common.hpo.hpo.main", 
                side_effect=fake_main
            ), patch(
                "common.hpo.hpo.save_config"
            ), patch(
                "common.hpo.hpo.load_config", 
                side_effect=lambda path: current["config"]
            ), patch(
                "common.hpo.hpo.tf.keras.backend.clear_session"
            ), patch("common.hpo.hpo.gc.collect"):
                study = run_hpo(
                    "continual", 
                    "dit_classifier", 
                    dataset_name="mnist", 
                    n_trials=3, 
                    epochs=1, 
                    results_path=str(Path(temporary) / "hpo"), 
                    class_num=4, 
                    task_size=2, 
                    n_startup_trials=1, 
                    seed=23
                )

            self.assertEqual(sampler_factory.call_args.kwargs["seed"], 23)
            self.assertEqual(
                sampler_factory.call_args.kwargs["n_startup_trials"], 1
            )
            self.assertEqual(len(study.trials), 3)
            self.assertTrue(all(
                trial.state == optuna.trial.TrialState.COMPLETE
                for trial in study.trials
            ))
            self.assertEqual(study.best_trial.number, 1)
            self.assertAlmostEqual(study.best_value, 0.8)
            self.assertEqual(
                study.user_attrs["study_spec"]["n_startup_trials"], 1
            )


    def test_grid_specific_architecture_spaces_are_optuna_static(self) -> None:
        """Run odd and even patch grids in one persistent search contract.

        Args:
            None.

        Returns:
            None: Both conditional trials complete without dynamic-space errors.
        """

        study = optuna.create_study(direction="minimize")
        study.enqueue_trial({"patch_size": 2})
        study.enqueue_trial({"patch_size": 4})

        def objective(trial: optuna.trial.Trial) -> float:
            """Suggest a classifier route for one queued patch-grid size.

            Patch sizes two and four produce different grid parity for a 28-pixel image. The
            classifier suggestions must use compatible conditional parameter names so both
            trials can coexist in the same real Optuna study.

            Args:
                trial (optuna.trial.Trial): Trial receiving patch-size and dependent
                    classifier architecture suggestions.

            Returns:
                float: Constant 0.0 after suggestion succeeds; no model is trained.
            """

            patch_size = trial.suggest_categorical("patch_size", [2, 4])
            _suggest_joint(
                trial, 
                "dit_classifier", 
                {"patch_size": patch_size, "dim": 32}, 
                {}, 
                image_size=28
            )
            return 0.

        study.optimize(objective, n_trials=2)
        self.assertTrue(all(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.trials
        ))
        self.assertIn("classifier_architecture_grid2", study.trials[0].params)
        self.assertIn("classifier_architecture_flat", study.trials[1].params)

    def test_v2_timestep_spaces_are_optuna_static(self) -> None:
        """Run two diffusion horizons in one persistent V2 study.

        Args:
            None. The unittest instance owns the fixtures used by this case.

        Returns:
            None: Assertions verify the stated regression; failures are reported to the
            unittest runner.
        """

        study = optuna.create_study(
            direction="minimize", 
            sampler=optuna.samplers.RandomSampler(seed=7)
        )
        study.enqueue_trial({
            "timesteps": 500, 
            "wrapper_name": "diffusion_classifier_v2"
        })
        study.enqueue_trial({
            "timesteps": 1000, 
            "wrapper_name": "diffusion_classifier_v2"
        })
        configs: list[Config] = []

        def objective(trial: optuna.trial.Trial) -> float:
            """Build and retain a V2 trial Config for the queued diffusion horizon.

            The surrounding study queues 500 and 1000 timesteps. Building each joint
            classifier Config checks that horizon-dependent categorical choices use
            compatible parameter names within one Optuna study. No training occurs.

            Args:
                trial (optuna.trial.Trial): Live trial receiving wrapper and model
                    configuration suggestions under the fixed seed and MNIST geometry.

            Returns:
                float: Constant 0.0 to complete the trial. The Config is appended to the
                enclosing configs list for inspection.
            """

            configs.append(_build_trial_config(
                trial, 
                "joint", 
                "dit_classifier", 
                "mnist", 
                epochs=1, 
                results_path="files/results/hpo", 
                seed=7
            ))
            return 0.

        study.optimize(objective, n_trials=2)
        self.assertTrue(all(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.trials
        ))
        self.assertIn(
            "clf_train_noisified_max_timesteps_t500", 
            study.trials[0].params
        )
        self.assertIn(
            "clf_train_noisified_max_timesteps_t1000", 
            study.trials[1].params
        )
        self.assertIn(
            "clf_train_noisified_max_timesteps", 
            study.trials[0].user_attrs
        )
        self.assertTrue(all(
            config.model.wrapper_kwargs["mask_by_nulls"] is False
            for config in configs
        ))


# Run this module's tests when executed directly.
if __name__ == "__main__":
    unittest.main()
