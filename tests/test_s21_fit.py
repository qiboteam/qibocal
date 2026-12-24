"""Tests for the S21 notch resonator fit."""

from types import SimpleNamespace

import numpy as np
import pytest

from qibocal.protocols.resonator_spectroscopies import resonator_utils
from qibocal.protocols.resonator_spectroscopies.resonator_scattering import (
    ResonatorScatteringResults,
)
from qibocal.protocols.resonator_spectroscopies.resonator_utils import (
    S21_SLOPE_PRIOR,
    AcquisitionWindow,
    s21,
    s21_environment,
    s21_fit,
    s21_refine,
    window_average,
)
from qibocal.protocols.utils import PowerLevel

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


def synthetic(
    slope=0.0, noise=0.01, span=5e6, points=51, seed=0, window=None, **kwargs
):
    """Noisy S21 data, in the format of the resonator spectroscopy."""
    params = {**TRUE, **kwargs}
    rng = np.random.default_rng(seed)
    f = np.linspace(
        params["resonance"] - span / 2, params["resonance"] + span / 2, points
    )
    z = s21(f, **params, slope=slope, window=window)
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
    frequency, params, perr, _ = s21_fit(data)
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
    _, params, perr, _ = s21_fit(data)
    assert params[7] == pytest.approx(slope, abs=5 * perr[7])
    kappa = params[0] / params[1]
    true_kappa = TRUE["resonance"] / TRUE["q_loaded"]
    kappa_err = kappa * perr[1] / params[1]
    assert abs(kappa - true_kappa) < 5 * kappa_err
    # a constant environment can not absorb the slope: worse residuals
    _, const, _, _ = s21_fit(data, slope_prior=None)
    z = data.signal * np.exp(1j * data.phase)
    rms = [np.std(np.abs(s21(data.freq, *p) - z)) for p in (params, const)]
    assert rms[0] < 0.8 * rms[1]


def test_s21_fit_constant_environment():
    data, _ = synthetic(slope=0.1 / 5e6)
    _, params, perr, _ = s21_fit(data, slope_prior=None)
    assert params[7] == 0.0 and perr[7] == 0.0


def test_slope_prior_shrinks_unconstrained_slope():
    # very noisy data: the slope is poorly determined, and the prior pulls it to 0
    data, z = synthetic(slope=0.0, noise=0.2, seed=3)
    _, p_alg, _, _ = s21_fit(data, slope_prior=None)
    weak, weak_err = s21_refine(data.freq, z, p_alg, slope_prior=1e3)
    strong, strong_err = s21_refine(data.freq, z, p_alg, slope_prior=1e-3)
    assert abs(strong[7]) < abs(weak[7]) or abs(weak[7]) < 1e-12
    assert strong_err[7] < weak_err[7]
    assert S21_SLOPE_PRIOR > 0


@pytest.mark.parametrize("span", [3e6, 10e6])
def test_s21_fit_no_residual_cable_delay(span):
    """The refined model has no residual phase tilt, unlike the edge estimate of τ."""
    data, z = synthetic(span=span, noise=0.002)
    _, params, _, _ = s21_fit(data)
    residual = np.unwrap(np.angle(z / s21(data.freq, *params)))
    tilt = np.polyfit(data.freq, residual, 1)[0] / (2 * np.pi)  # [s]
    assert abs(tilt) < 0.1e-9
    assert params[6] == pytest.approx(TRUE["tau"], abs=0.2e-9)


def test_s21_fit_error_calibration():
    """The reported uncertainties match the scatter over noise realizations."""
    pulls = []
    for seed in range(20):
        data, _ = synthetic(seed=seed, noise=0.02)
        _, params, perr, _ = s21_fit(data)
        pulls.append((params[1] - TRUE["q_loaded"]) / perr[1])
    assert 0.5 < np.std(pulls) < 1.6
    assert abs(np.mean(pulls)) < 1.0


KAPPA = TRUE["resonance"] / TRUE["q_loaded"]
"""Linewidth κ/2π [Hz] of the synthetic resonator."""


def _numerical_average(f, window, samples=40001):
    """Direct time average of the transmitted field, cf. :func:`window_average`."""
    fr, ql, qc, phi = (TRUE[k] for k in ("resonance", "q_loaded", "q_coupling", "phi"))
    resonant = (ql / qc) * np.exp(1j * phi) / (1 + 2j * ql * (f / fr - 1))
    rate = np.pi * fr / ql + 2j * np.pi * (f - fr)
    t = np.linspace(window.start, window.start + window.duration, samples)[:, None]
    tp = window.probe
    field = np.where(
        t < 0,
        0,
        np.where(
            t <= tp,
            1 - resonant * (1 - np.exp(-rate * np.clip(t, 0, None))),
            -resonant * (1 - np.exp(-rate * tp)) * np.exp(-rate * (t - tp)),
        ),
    )
    return np.trapezoid(field, t[:, 0], axis=0) / window.duration


@pytest.mark.parametrize(
    "window",
    [
        AcquisitionWindow(start=0, duration=2e-6, probe=2e-6),
        AcquisitionWindow(start=150e-9, duration=2e-6, probe=2e-6),
        AcquisitionWindow(start=-50e-9, duration=1e-6, probe=1e-6),
        AcquisitionWindow(start=0, duration=4e-6, probe=2e-6),
        AcquisitionWindow(start=2.5e-6, duration=1e-6, probe=2e-6),
    ],
)
def test_window_average_closed_form(window):
    f = np.linspace(TRUE["resonance"] - 2e6, TRUE["resonance"] + 2e6, 41)
    params = [TRUE[k] for k in ("resonance", "q_loaded", "q_coupling", "phi")]
    closed = window_average(f, *params, window)
    assert np.max(np.abs(closed - _numerical_average(f, window))) < 1e-4


def test_window_average_long_probe_is_steady_state():
    f = np.linspace(TRUE["resonance"] - 2e6, TRUE["resonance"] + 2e6, 41)
    params = [TRUE[k] for k in ("resonance", "q_loaded", "q_coupling", "phi")]
    window = AcquisitionWindow(start=0, duration=1e-3, probe=1e-3)
    steady = s21(f, *params)
    assert np.max(np.abs(window_average(f, *params, window) - steady)) < 1e-3


@pytest.mark.parametrize(
    "window",
    [
        AcquisitionWindow(start=0, duration=1e-6, probe=1e-6),
        AcquisitionWindow(start=0, duration=2e-6, probe=2e-6),
        AcquisitionWindow(start=150e-9, duration=2e-6, probe=2e-6),
        # a late window, covering part of the ring-down
        AcquisitionWindow(start=400e-9, duration=2e-6, probe=2e-6),
    ],
)
def test_s21_fit_window(window):
    """The windowed fit recovers κ, while the steady-state model is broadened."""
    data, _ = synthetic(window=window, noise=0.01, span=6e6, points=61)
    _, params, perr, _ = s21_fit(data, window=window)
    kappa = params[0] / params[1]
    kappa_err = kappa * perr[1] / params[1]
    assert abs(kappa - KAPPA) < 5 * kappa_err
    assert kappa_err < 0.1 * KAPPA
    _, steady, _, _ = s21_fit(data)
    assert steady[0] / steady[1] > 1.1 * KAPPA


def test_s21_fit_window_failure(monkeypatch):
    """A failed windowed fit gives no result, instead of the biased steady state."""

    def fail(*args, **kwargs):
        raise ValueError

    data, _ = synthetic(window=AcquisitionWindow(0, 2e-6, 2e-6))
    monkeypatch.setattr(resonator_utils, "_s21_least_squares", fail)
    assert s21_fit(data, window=AcquisitionWindow(0, 2e-6, 2e-6)) is None


def test_acquisition_window():
    data = SimpleNamespace(
        duration=2000.0,
        acquisition_delay={0: 400.0, 1: 400.0},
        time_of_flight={0: 250.0, 1: None},
    )
    window = resonator_utils.acquisition_window(data, 0)
    assert window == pytest.approx(AcquisitionWindow(150e-9, 2e-6, 2e-6))
    # time of flight not calibrated: assumed compensated by the delay
    assert resonator_utils.acquisition_window(data, 1).start == 0.0
    assert not resonator_utils.time_of_flight_calibrated(data, 1)
    assert resonator_utils.acquisition_window(data, 2) is None
    # data acquired before the window was recorded
    assert resonator_utils.acquisition_window(SimpleNamespace(), 0) is None


def test_window_decomposition():
    """The windowed response is N = a - R B, with a the probe fraction of the window."""
    f = np.linspace(TRUE["resonance"] - 2e6, TRUE["resonance"] + 2e6, 41)
    params = [TRUE[k] for k in ("resonance", "q_loaded", "q_coupling", "phi")]
    window = AcquisitionWindow(start=150e-9, duration=2e-6, probe=2e-6)
    probe, factor = resonator_utils.window_decomposition(f, params, window)
    assert probe == pytest.approx(1 - 150e-9 / 2e-6)
    resonant = 1 - s21(f, *params)
    assert np.allclose(probe - resonant * factor, window_average(f, *params, window))


def test_algebraic_estimate_follows_the_model(monkeypatch):
    """Without refinement, the estimate is |Qc|, and the phase at the resonance."""

    def fail(*args, **kwargs):
        raise ValueError

    monkeypatch.setattr(resonator_utils, "_s21_least_squares", fail)
    data, _ = synthetic(noise=0.0, points=401, phi=0.5)
    _, params, _, _ = s21_fit(data)
    assert params[2] == pytest.approx(TRUE["q_coupling"], rel=0.03)
    assert params[5] == pytest.approx(TRUE["alpha"], abs=0.05)


def test_s21_derived():
    """Probst's internal quality factor, and errors from the full covariance."""
    data, _ = synthetic()
    _, params, perr, cov = s21_fit(data)
    derived = resonator_utils.s21_derived(params, cov)
    q_l, q_c, phi = params[1:4]
    assert derived["q_internal"][0] == pytest.approx(1 / (1 / q_l - np.cos(phi) / q_c))
    assert derived["q_internal"][1] > 0
    kappa, kappa_err = derived["kappa"]
    assert kappa == pytest.approx(params[0] / q_l)
    assert kappa_err == pytest.approx(kappa * perr[1] / q_l, rel=0.05)
    losses, losses_err = derived["internal_losses"]
    assert losses == pytest.approx(1 / derived["q_internal"][0])
    assert losses_err == pytest.approx(derived["q_internal"][1] * losses**2, rel=1e-6)
    assert resonator_utils.s21_physical(params)
    overcoupled = [params[0], q_l, 0.99 * q_l, 0.0]
    losses = resonator_utils.internal_losses(overcoupled)
    assert not resonator_utils.s21_physical(overcoupled)
    # negative within the uncertainty: compatible with no internal losses
    assert resonator_utils.s21_physical(overcoupled, error=-losses)
    assert not resonator_utils.s21_physical(overcoupled, error=-0.4 * losses)


class _SpectroscopyData(SimpleNamespace):
    """Minimal spectroscopy data, for the plots."""

    def __getitem__(self, qubit):
        return self.qubit_data


@pytest.mark.parametrize(
    "duration, title",
    [(2000.0, "steady-state equivalent"), (40.0, "probe too short to correct")],
)
def test_s21_spectroscopy_plot(duration, title):
    window = AcquisitionWindow(0, duration * 1e-9, duration * 1e-9)
    qubit_data, _ = synthetic(window=window, span=6e6, points=61)
    data = _SpectroscopyData(
        qubit_data=qubit_data,
        phase_sign=False,
        power_level=PowerLevel.low,
        amplitudes={0: 0.1},
        duration=duration,
        acquisition_delay={0: 0.0},
        time_of_flight={0: None},
    )
    params = [TRUE[k] for k in ("resonance", "q_loaded", "q_coupling", "phi")]
    params += [TRUE["amplitude"], TRUE["alpha"], TRUE["tau"], 0.0]
    fit = ResonatorScatteringResults(
        frequency={0: params[0]}, fitted_parameters={0: params}
    )
    figures, report = resonator_utils.s21_spectroscopy_plot(data, 0, fit)
    assert len(figures) == 2
    assert title in figures[0].layout.title.text
    assert "Time of flight not calibrated" in report


def test_aligned_phase():
    """The data phase follows the fit branch, even across a 2π jump of the data."""
    f = np.linspace(0, 1, 11)
    curve = np.exp(1j * 4 * np.pi * f)
    z = curve * np.exp(0.1j)
    phase = resonator_utils._aligned_phase(f, z, f, curve)
    assert np.allclose(phase, 4 * np.pi * f + 0.1)
