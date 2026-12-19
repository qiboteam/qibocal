"""Tests for the resonator depletion protocol."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from qibocal.protocols import PROTOCOLS
from qibocal.protocols.readout.depletion import ringdown as ringdown_module
from qibocal.protocols.readout.depletion.acquisition import (
    ResidualPhotonsData,
    ResidualPhotonsType,
)
from qibocal.protocols.readout.depletion.ramsey import TraceFit
from qibocal.protocols.readout.depletion.ringdown import (
    ResonatorDepletionParameters,
    ResonatorDepletionResults,
    _acquisition,
    _detuning_sign,
    _fit,
    _plot,
    _update,
    fit_ringdown,
    ringdown,
)
from qibocal.protocols.readout.depletion.utils import (
    STATES,
    DispersiveConstants,
    RamseyGuess,
    residual_photons_model,
)

CONSTANTS = DispersiveConstants(kappa=4.3e6, chi=-1.3e6)
GUESS = RamseyGuess(detuning=10e6, t2=5_000)
WAITS = np.arange(0, 600, 4.0)
RELAXES = np.arange(0, 200, 20.0)
PHOTONS = [3.0, 1.5]
"""Photons left by the first measurement, for each state."""


def synthetic_data(
    kappa=CONSTANTS.kappa, native=True, detuning=GUESS.detuning
) -> ResidualPhotonsData:
    """Data generated from the model, with the true ``kappa``.

    The calibrated one, used by the Ramsey fits, is the one of :data:`CONSTANTS`.
    """
    data = ResidualPhotonsData(
        native=native, constants={0: asdict(CONSTANTS)}, guess={0: asdict(GUESS)}
    )
    for state in STATES:
        for relax in RELAXES:
            n0 = ringdown(relax, PHOTONS[state], kappa)
            prob = residual_photons_model(
                WAITS,
                n0,
                state * np.pi,
                0.5,
                0.45,
                detuning,
                1 / GUESS.t2,
                1.0,
                replace(CONSTANTS, kappa=kappa),
            )
            data.register_qubit(
                ResidualPhotonsType,
                (0, state),
                {
                    "relax": np.full_like(WAITS, relax),
                    "wait": WAITS,
                    "prob": prob,
                    "error": np.full_like(WAITS, 1e-3),
                },
            )
    return data


def test_registration():
    assert PROTOCOLS["resonator_depletion"] is not None


def test_fit_ringdown():
    kappa = 3e6
    relax = [RELAXES, RELAXES[::2]]
    n0 = [ringdown(r, n, kappa) for r, n in zip(relax, PHOTONS)]
    error = [np.full_like(r, 0.01) for r in relax]
    popt, perr = fit_ringdown(relax, n0, error)
    assert popt[:2] == pytest.approx(PHOTONS, rel=1e-6)
    assert popt[2] == pytest.approx(kappa, rel=1e-6)
    assert all(e >= 0 for e in perr)


@pytest.mark.parametrize("kappa", [3.0e6, 6.0e6])
def test_fit(kappa):
    """The ring-down gives kappa, even if 30% off from the calibrated one."""
    results = _fit(synthetic_data(kappa=kappa))
    assert results.kappa[0][0] == pytest.approx(kappa, rel=1e-3)
    for state in STATES:
        assert results.photons[0][state][0] == pytest.approx(PHOTONS[state], rel=1e-3)
        assert len(results.n0[0][state]) == len(RELAXES)


def test_fit_consistent():
    """With the calibrated kappa, the ring-down is exact."""
    results = _fit(synthetic_data())
    assert results.kappa[0][0] == pytest.approx(CONSTANTS.kappa, rel=1e-3)
    for state in STATES:
        assert results.photons[0][state][0] == pytest.approx(PHOTONS[state], rel=1e-3)


def test_update(platform):
    calibration = platform.calibration.single_qubits[0]
    results = _fit(synthetic_data(native=False))
    _update(results, platform, 0)
    assert calibration.resonator.kappa == pytest.approx(CONSTANTS.kappa, rel=1e-3)
    assert calibration.readout.residual_photons == {}

    _update(_fit(synthetic_data()), platform, 0)
    for state in STATES:
        assert calibration.readout.residual_photons[state][0] == pytest.approx(
            PHOTONS[state], rel=1e-3
        )


def test_protocol(platform, tmp_path):
    calibration = platform.calibration.single_qubits[0]
    calibration.resonator.kappa = CONSTANTS.kappa
    calibration.resonator.dressed_frequencies = {0: 7e9, 1: 7e9 + 2 * CONSTANTS.chi}
    params = ResonatorDepletionParameters(
        delay=(0, 200, 20), detuning=-GUESS.detuning, relax=(0, 100, 50)
    )
    params.nshots = 100
    params.relaxation_time = 0

    data = _acquisition(params, platform, [0, 1])
    assert data.relaxes.tolist() == [0, 50]
    for values in data.data.values():
        assert len(values) == 2 * 10
        assert set(values.relax) == {0, 50}

    data.save(tmp_path)
    data = ResidualPhotonsData.load(tmp_path)
    results = _fit(data)
    assert 1 not in results.n0
    results.save(tmp_path)
    results = ResonatorDepletionResults.load(tmp_path)
    for qubit in [0, 1]:
        figures, _ = _plot(data, qubit, results)
        assert len(figures) == (2 if qubit in results.n0 else 1)


def test_fit_ringdown_single_state():
    kappa = 3e6
    popt, _ = fit_ringdown(
        [RELAXES], [ringdown(RELAXES, 2.0, kappa)], [np.full_like(RELAXES, 0.01)]
    )
    assert popt == pytest.approx([2.0, kappa], rel=1e-6)


def test_fit_missing_state(monkeypatch):
    """If only one state is fitted, kappa comes from it alone."""
    original = ringdown_module.fit_ramsey

    def fit_ground(data, qubit, state, relax, kappa=None, sign=None):
        return original(data, qubit, state, relax, kappa, sign) if state == 0 else None

    monkeypatch.setattr(ringdown_module, "fit_ramsey", fit_ground)
    results = _fit(synthetic_data(kappa=3.5e6))
    assert results.kappa[0][0] == pytest.approx(3.5e6, rel=1e-3)
    assert results.photons[0][0][0] == pytest.approx(PHOTONS[0], rel=1e-3)
    assert results.photons[0][1] is None


def test_update_missing_state(platform, monkeypatch):
    original = ringdown_module.fit_ramsey
    monkeypatch.setattr(
        ringdown_module,
        "fit_ramsey",
        lambda data, qubit, state, relax, kappa=None, sign=None: (
            original(data, qubit, state, relax, kappa, sign) if state == 0 else None
        ),
    )
    _update(_fit(synthetic_data()), platform, 0)
    assert set(platform.calibration.single_qubits[0].readout.residual_photons) == {0}


def test_fit_not_converged(monkeypatch):
    """An unconverged linewidth is not reported, nor stored."""
    monkeypatch.setattr(ringdown_module, "KAPPA_ITERATIONS", 1)
    results = _fit(synthetic_data(kappa=3.5e6))
    assert 0 not in results.kappa
    assert len(results.n0[0][0]) == len(RELAXES)


def test_plot_without_fit():
    """The acquired data are always shown."""
    data = synthetic_data()
    figures, report = _plot(data, 0, None)
    assert len(figures) == 1 and report == ""
    figures, report = _plot(data, 0, _fit(data))
    assert len(figures) == 2 and "Kappa" in report


@pytest.mark.parametrize("sign", [1, -1])
def test_fit_detuning_sign(sign):
    """The detuning sign is found once for all the traces, and stored."""
    results = _fit(synthetic_data(detuning=sign * GUESS.detuning))
    # the guess is opposite to the Ramsey detuning
    assert results.detuning_sign[0] == -sign
    assert results.kappa[0][0] == pytest.approx(CONSTANTS.kappa, rel=1e-3)
    for state in STATES:
        assert results.photons[0][state][0] == pytest.approx(PHOTONS[state], rel=1e-3)


def test_detuning_sign_choice():
    """Fewer failed fits come first, then the smallest total residuals."""

    def fits(*costs):
        return [[TraceFit([], [], cost=c) if c is not None else None for c in costs]]

    assert _detuning_sign({1: fits(1.0, 5.0), -1: fits(2.0, 3.0)}) == -1
    assert _detuning_sign({1: fits(1.0, 5.0), -1: fits(1.0, 6.0)}) == 1
    assert _detuning_sign({1: fits(1.0, None), -1: fits(9.0, 9.0)}) == -1
