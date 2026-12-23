"""Tests for the S21 notch resonator fit."""

from types import SimpleNamespace

import numpy as np
import pytest

from qibocal.protocols.resonator_spectroscopies.resonator_utils import (
    S21_SLOPE_PRIOR,
    s21,
    s21_environment,
    s21_fit,
    s21_refine,
)

TRUE = {
    "resonance": 7.5148e9,
    "q_loaded": 15700.0,
    "q_coupling": 17100.0,
    "phi": 0.15,
    "amplitude": 8.6e-3,
    "alpha": 2.0,
    "tau": 584e-9,
}
"""Close to the qw5q_platinum resonators: κ/2π ≈ 480 kHz."""


def synthetic(slope=0.0, noise=0.01, span=5e6, points=51, seed=0, **kwargs):
    """Noisy S21 data, in the format of the resonator spectroscopy."""
    params = {**TRUE, **kwargs}
    rng = np.random.default_rng(seed)
    f = np.linspace(
        params["resonance"] - span / 2, params["resonance"] + span / 2, points
    )
    z = s21(f, **params, slope=slope)
    z += (
        noise
        * params["amplitude"]
        * (rng.normal(size=points) + 1j * rng.normal(size=points))
    )
    return SimpleNamespace(freq=f, signal=np.abs(z), phase=np.unwrap(np.angle(z))), z


def test_s21_slope_default_is_constant_environment():
    f = np.linspace(7.51e9, 7.52e9, 11)
    params = list(TRUE.values())
    assert np.allclose(s21(f, *params), s21(f, *params, 0.0))
    env = s21_environment(f, TRUE["resonance"], 2.0, slope=1e-7)
    assert np.allclose(np.abs(env), 2.0 * (1 + 1e-7 * (f - TRUE["resonance"])))


def test_s21_fit_parameters_and_errors():
    data, _ = synthetic()
    frequency, params, perr = s21_fit(data)
    assert len(params) == len(perr) == 8
    assert -np.pi <= params[5] < np.pi
    assert frequency == params[0]
    assert all(e > 0 for e in perr)
    for i, key in enumerate(["resonance", "q_loaded", "q_coupling", "phi"]):
        assert abs(params[i] - TRUE[key]) < 5 * perr[i], key
    # no slope in the data: compatible with zero
    assert abs(params[7]) < 5 * perr[7]


def test_s21_fit_linear_baseline():
    span = 5e6
    slope = 0.15 / span  # 15% magnitude change across the window
    data, _ = synthetic(slope=slope, span=span)
    _, params, perr = s21_fit(data)
    assert params[7] == pytest.approx(slope, abs=5 * perr[7])
    kappa = params[0] / params[1]
    true_kappa = TRUE["resonance"] / TRUE["q_loaded"]
    kappa_err = kappa * perr[1] / params[1]
    assert abs(kappa - true_kappa) < 5 * kappa_err
    # a constant environment can not absorb the slope: worse residuals
    _, const, _ = s21_fit(data, slope_prior=None)
    z = data.signal * np.exp(1j * data.phase)
    rms = [np.std(np.abs(s21(data.freq, *p) - z)) for p in (params, const)]
    assert rms[0] < 0.8 * rms[1]


def test_s21_fit_constant_environment():
    data, _ = synthetic(slope=0.1 / 5e6)
    _, params, perr = s21_fit(data, slope_prior=None)
    assert params[7] == 0.0 and perr[7] == 0.0


def test_slope_prior_shrinks_unconstrained_slope():
    # very noisy data: the slope is poorly determined, and the prior pulls it to 0
    data, z = synthetic(slope=0.0, noise=0.2, seed=3)
    _, p_alg, _ = s21_fit(data, slope_prior=None)
    weak, weak_err = s21_refine(data.freq, z, p_alg, slope_prior=1e3)
    strong, strong_err = s21_refine(data.freq, z, p_alg, slope_prior=1e-3)
    assert abs(strong[7]) < abs(weak[7]) or abs(weak[7]) < 1e-12
    assert strong_err[7] < weak_err[7]
    assert S21_SLOPE_PRIOR > 0


@pytest.mark.parametrize("span", [3e6, 10e6])
def test_s21_fit_no_residual_cable_delay(span):
    """The refined model has no residual phase tilt, unlike the edge estimate of τ."""
    data, z = synthetic(span=span, noise=0.002)
    _, params, _ = s21_fit(data)
    residual = np.unwrap(np.angle(z / s21(data.freq, *params)))
    tilt = np.polyfit(data.freq, residual, 1)[0] / (2 * np.pi)  # [s]
    assert abs(tilt) < 0.1e-9
    assert params[6] == pytest.approx(TRUE["tau"], abs=0.2e-9)


def test_s21_fit_error_calibration():
    """The reported uncertainties match the scatter over noise realizations."""
    pulls = []
    for seed in range(20):
        data, _ = synthetic(seed=seed, noise=0.02)
        _, params, perr = s21_fit(data)
        pulls.append((params[1] - TRUE["q_loaded"]) / perr[1])
    assert 0.5 < np.std(pulls) < 1.6
    assert abs(np.mean(pulls)) < 1.0
