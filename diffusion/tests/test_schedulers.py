"""Regression checks for diffusion schedules and their conversions."""

import numpy as np

from diffusion.schedulers import (
    SCHEDULE_REGISTRY, ScheduleConfig, ScheduleKind, _apply_snr_shift, 
    _cosine_alpha_bar, _sigmoid01, alpha_bar_to_betas, alpha_bar_to_sigmas, 
    betas_to_alpha_bar, generate_betas, generate_sigmas, make_schedule, 
    schedule_timesteps, sigmas_to_betas
)
from diffusion.tests._support import DiffusionSelfTestCase


def run_self_tests() -> dict[str, str]:
    """Exercise every schedule enum member and configuration behavior.

    The checks cover enum/string round trips, registry completeness, frozen
    dataclass defaults and overrides, every schedule family at its minimum and
    a representative multi-step size, native sigma endpoints, conversion
    identities, clipping, log-SNR shifts, invalid bounds, and public helper
    error contracts.  Small NumPy arrays keep this suitable for the aggregate
    project self-test runner.

    Args:
        None.

    Returns:
        dict[str, str]: Exactly one ``"passed"`` result for each class defined
        by this module: :class:`ScheduleKind` and :class:`ScheduleConfig`.

    Raises:
        AssertionError: If any class invariant, numerical contract, or expected
            exception differs from the implementation.
    """

    from dataclasses import FrozenInstanceError, asdict, replace


    expected_names = {
        "linear", 
        "scaled_linear", 
        "squaredcos_cap_v2", 
        "clipped_cosine", 
        "sigmoid", 
        "quadratic", 
        "ve", 
        "karras", 
        "sub_vp", 
        "logistic" 
    }
    assert {kind.value for kind in ScheduleKind} == expected_names
    assert set(SCHEDULE_REGISTRY) == expected_names
    for kind in ScheduleKind:
        assert isinstance(kind, str)
        assert kind == kind.value
        assert ScheduleKind(kind.value) is kind
        assert SCHEDULE_REGISTRY[kind.value] is kind
    with np.testing.assert_raises(ValueError):
        ScheduleKind("unknown")

    default = ScheduleConfig()
    assert default == ScheduleConfig(kind=ScheduleKind.LINEAR)
    assert hash(default) == hash(ScheduleConfig())
    assert asdict(default) == {
        "kind": ScheduleKind.LINEAR, 
        "num_steps": 1000, 
        "beta_start": 1e-4, 
        "beta_end": 2e-2, 
        "cosine_s": 0.008, 
        "min_sqrt_alpha_bar": 0.02, 
        "max_sqrt_alpha_bar": 0.95, 
        "sigma_min": 0.002, 
        "sigma_max": 80.0, 
        "rho": 7.0, 
        "snr_shift": 0.0, 
        "logistic_k": 10.0, 
        "clip_min": 1e-8, 
        "clip_max": 0.999 
    }
    custom = ScheduleConfig(
        kind=ScheduleKind.KARRAS, 
        num_steps=5, 
        beta_start=0.001, 
        beta_end=0.01, 
        cosine_s=0.01, 
        min_sqrt_alpha_bar=0.1, 
        max_sqrt_alpha_bar=0.9, 
        sigma_min=0.01, 
        sigma_max=10.0, 
        rho=3.0, 
        snr_shift=0.5, 
        logistic_k=4.0, 
        clip_min=1e-6, 
        clip_max=0.95 
    )
    assert replace(custom, num_steps=6).num_steps == 6
    assert custom.kind is ScheduleKind.KARRAS
    assert custom.sigma_max == 10.0
    with np.testing.assert_raises(FrozenInstanceError):
        custom.num_steps = 7
    with np.testing.assert_raises(TypeError):
        ScheduleConfig(unknown_field=True)

    output_keys = {
        "betas", 
        "alpha_bar", 
        "sqrt_alpha_bar", 
        "sqrt_one_minus_alpha_bar", 
        "sigmas", 
        "timesteps" 
    }
    for kind in ScheduleKind:
        for num_steps in (2, 7):
            config = ScheduleConfig(kind=kind, num_steps=num_steps)
            betas = generate_betas(config)
            sigmas = generate_sigmas(config)
            times = schedule_timesteps(config)
            assert betas.shape == sigmas.shape == times.shape == tuple([num_steps])
            assert betas.dtype == sigmas.dtype == times.dtype == np.float64
            assert np.all(np.isfinite(betas)) and np.all(np.isfinite(sigmas))
            assert np.all((betas >= config.clip_min) & (betas <= config.clip_max))
            assert np.all(sigmas >= 0.0)
            np.testing.assert_allclose(times[[0, -1]], [0.0, 1.0])

            schedule = make_schedule(kind, num_steps=num_steps)
            assert set(schedule) == output_keys
            for value in schedule.values():
                assert value.shape == tuple([num_steps])
                assert value.dtype == np.float64
                assert np.all(np.isfinite(value))
            np.testing.assert_allclose(schedule["betas"], betas)
            np.testing.assert_allclose(
                schedule["sqrt_alpha_bar"] ** 2, 
                schedule["alpha_bar"], 
                atol=1e-12 
            )
            np.testing.assert_allclose(
                schedule["sqrt_one_minus_alpha_bar"] ** 2, 
                1.0 - schedule["alpha_bar"], 
                atol=1e-12 
            )
            np.testing.assert_allclose(
                schedule["sigmas"], 
                schedule["sqrt_one_minus_alpha_bar"] 
            )

    linear = ScheduleConfig(
        num_steps=5, 
        beta_start=0.001, 
        beta_end=0.02, 
        clip_min=1e-9, 
        clip_max=0.9 
    )
    np.testing.assert_allclose(generate_betas(linear)[[0, -1]], [0.001, 0.02])
    scaled = replace(linear, kind=ScheduleKind.SCALED_LINEAR)
    np.testing.assert_allclose(generate_betas(scaled)[[0, -1]], [0.001, 0.02])
    quadratic = replace(linear, kind=ScheduleKind.QUADRATIC)
    quadratic_betas = generate_betas(quadratic)
    assert quadratic_betas[1] < generate_betas(linear)[1]
    for direct_beta_config in (linear, scaled, quadratic):
        shifted_direct = replace(direct_beta_config, snr_shift=0.75)
        assert np.all(
            betas_to_alpha_bar(generate_betas(shifted_direct))
            > betas_to_alpha_bar(generate_betas(direct_beta_config))
        )

    sigmoid = replace(
        linear, 
        kind=ScheduleKind.SIGMOID, 
        logistic_k=12.0
    )
    sigmoid_times = np.linspace(0.0, 1.0, sigmoid.num_steps)
    reference_sigmoid_betas = sigmoid.beta_start + (
        sigmoid.beta_end - sigmoid.beta_start
    ) * _sigmoid01(sigmoid_times, sigmoid.logistic_k)
    np.testing.assert_allclose(
        generate_betas(sigmoid), 
        reference_sigmoid_betas, 
        rtol=1e-13, 
        atol=1e-13
    )
    assert np.all(np.diff(generate_betas(sigmoid)) > 0.0)
    logistic = replace(sigmoid, kind=ScheduleKind.LOGISTIC)
    assert not np.allclose(generate_betas(sigmoid), generate_betas(logistic))
    shifted_sigmoid = replace(sigmoid, snr_shift=0.75)
    assert np.all(
        betas_to_alpha_bar(generate_betas(shifted_sigmoid))
        > betas_to_alpha_bar(generate_betas(sigmoid))
    )

    cosine_config = ScheduleConfig(
        kind=ScheduleKind.COSINE, 
        num_steps=4, 
        cosine_s=0.008
    )
    cosine_edges = _cosine_alpha_bar(
        np.arange(cosine_config.num_steps + 1, dtype=np.float64)
        / cosine_config.num_steps, 
        cosine_config.cosine_s
    )
    reference_cosine_betas = np.clip(
        1.0 - cosine_edges[1:] / cosine_edges[:-1], 
        cosine_config.clip_min, 
        cosine_config.clip_max
    )
    np.testing.assert_allclose(
        generate_betas(cosine_config), 
        reference_cosine_betas, 
        rtol=1e-13, 
        atol=1e-13
    )
    np.testing.assert_allclose(
        generate_betas(replace(cosine_config, kind=ScheduleKind.SUB_VP)), 
        reference_cosine_betas, 
        rtol=1e-13, 
        atol=1e-13
    )

    clipped = ScheduleConfig(
        kind=ScheduleKind.CLIPPED_COSINE, 
        num_steps=9, 
        min_sqrt_alpha_bar=0.1, 
        max_sqrt_alpha_bar=0.9 
    )
    clipped_alpha = betas_to_alpha_bar(generate_betas(clipped))
    assert np.all(np.diff(clipped_alpha) <= 0.0)
    for invalid_bounds in ((0.0, 0.9), (0.5, 0.5), (0.8, 0.2), (0.1, 1.0)):
        with np.testing.assert_raises(ValueError):
            generate_betas(replace(
                clipped, 
                min_sqrt_alpha_bar=invalid_bounds[0], 
                max_sqrt_alpha_bar=invalid_bounds[1] 
            ))

    ve = ScheduleConfig(
        kind=ScheduleKind.VE, 
        num_steps=6, 
        sigma_min=0.01, 
        sigma_max=12.0 
    )
    np.testing.assert_allclose(generate_sigmas(ve)[[0, -1]], [0.01, 12.0])
    karras = replace(ve, kind=ScheduleKind.KARRAS, rho=3.0)
    np.testing.assert_allclose(generate_sigmas(karras)[[0, -1]], [0.01, 12.0])
    assert np.all(np.diff(generate_sigmas(ve)) > 0.0)
    assert np.all(np.diff(generate_sigmas(karras)) > 0.0)
    raw_ve_sigmas = generate_sigmas(ve)
    ve_alpha = betas_to_alpha_bar(generate_betas(ve))
    np.testing.assert_allclose(
        ve_alpha, 
        1.0 / (1.0 + raw_ve_sigmas**2), 
        rtol=1e-10, 
        atol=1e-10
    )

    sub_vp = ScheduleConfig(kind=ScheduleKind.SUB_VP, num_steps=9)
    sub_times = schedule_timesteps(sub_vp)
    sub_alpha = _cosine_alpha_bar(sub_times, sub_vp.cosine_s)
    np.testing.assert_allclose(generate_sigmas(sub_vp), 1.0 - sub_alpha)
    shifted_sub_vp = replace(sub_vp, snr_shift=0.75)
    np.testing.assert_allclose(
        generate_sigmas(shifted_sub_vp), 
        1.0 - _apply_snr_shift(sub_alpha, 0.75)
    )

    alpha_bar = np.array([0.9, 0.72, 0.504], dtype=np.float64)
    betas = alpha_bar_to_betas(alpha_bar)
    np.testing.assert_allclose(betas, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(betas_to_alpha_bar(betas), alpha_bar)
    raw_sigmas = np.sqrt((1.0 - alpha_bar) / alpha_bar)
    np.testing.assert_allclose(sigmas_to_betas(raw_sigmas), betas)
    vp_sigmas = alpha_bar_to_sigmas(alpha_bar)
    np.testing.assert_allclose(
        raw_sigmas / np.sqrt(1.0 + raw_sigmas**2), 
        vp_sigmas
    )
    assert alpha_bar_to_sigmas(np.array([-1.0, 2.0])).tolist() == [1.0, 0.0]
    with np.testing.assert_raises(ValueError):
        betas_to_alpha_bar(np.array([0.0, 0.1]))
    with np.testing.assert_raises(ValueError):
        betas_to_alpha_bar(np.array([0.1, 1.0]))
    with np.testing.assert_raises(ValueError):
        alpha_bar_to_betas(np.array([0.5, 0.6]))
    with np.testing.assert_raises(ValueError):
        sigmas_to_betas(np.array([0.8, 0.2]))
    with np.testing.assert_raises(ValueError):
        sigmas_to_betas(np.array([-0.1, 0.2]))
    for converter, values in (
        (betas_to_alpha_bar, np.array([0.1, np.nan])), 
        (alpha_bar_to_betas, np.array([0.9, np.nan])), 
        (sigmas_to_betas, np.array([0.1, np.inf]))
    ):
        with np.testing.assert_raises(ValueError):
            converter(values)

    base_alpha = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    assert _apply_snr_shift(base_alpha, 0.0) is base_alpha
    assert np.all(_apply_snr_shift(base_alpha, 1.0) > base_alpha)
    assert np.all(_apply_snr_shift(base_alpha, -1.0) < base_alpha)
    assert np.all(np.isfinite(_apply_snr_shift(base_alpha, 1_000.0)))
    assert np.all(np.isfinite(_apply_snr_shift(base_alpha, -1_000.0)))
    assert np.all(np.isfinite(_sigmoid01(
        np.asarray([0.0, 1.0]), k=1_000.0
    )))
    np.testing.assert_allclose(_sigmoid01(np.array([-1.0, 0.5, 2.0]), 0.0), 0.5)
    cosine = _cosine_alpha_bar(np.linspace(0.0, 1.0, 5))
    assert cosine[0] == 1.0 and cosine[-1] < 1e-20

    for generator in (generate_betas, generate_sigmas):
        with np.testing.assert_raises(ValueError):
            generator(ScheduleConfig(num_steps=1))
        with np.testing.assert_raises(ValueError):
            generator(ScheduleConfig(kind="unsupported", num_steps=3))
    with np.testing.assert_raises(ValueError):
        make_schedule("unsupported", num_steps=3)
    with np.testing.assert_raises(TypeError):
        make_schedule("linear", num_steps=3, unsupported=True)
    for invalid_config in (
        ScheduleConfig(num_steps=0), 
        ScheduleConfig(num_steps=1), 
        ScheduleConfig(cosine_s=-0.1), 
        ScheduleConfig(snr_shift=float("nan")), 
        ScheduleConfig(beta_start=0.1, beta_end=0.01), 
        ScheduleConfig(sigma_min=0.0), 
        ScheduleConfig(rho=0.0), 
        ScheduleConfig(logistic_k=0.0), 
        ScheduleConfig(clip_min=0.9, clip_max=0.1)
    ):
        with np.testing.assert_raises(ValueError):
            schedule_timesteps(invalid_config)

    return {"ScheduleKind": "passed", "ScheduleConfig": "passed"}


class SchedulersTests(DiffusionSelfTestCase):
    """Expose the preserved regression suite to unittest discovery."""

    def test_self_tests(self) -> None:
        """Require every original class result to report success."""

        self.assertEqual(run_self_tests(), {"ScheduleKind": "passed", "ScheduleConfig": "passed"})
