import numpy as np
import pytest
from conftest import PATH_TESTING_DATA

from qibocal.protocols.flux_dependence import resonator_flux_dependence
from qibocal.protocols.flux_dependence.resonator_flux_dependence import (
    FIT_PARAMETERS,
    ResonatorFluxData,
    ResonatorFluxResults,
    _fit_function,
    _update,
)
from qibocal.protocols.flux_dependence.resonator_flux_dependence import (
    _fit as resonator_flux_fit,
)

RESULT_FOLDERS = sorted(PATH_TESTING_DATA.glob("resonator_flux-*"))


@pytest.mark.parametrize("results_folder", [p for p in RESULT_FOLDERS])
def test_resonator_flux_fit(results_folder):
    """Regression test based on example experimental data"""
    data = ResonatorFluxData.load(results_folder)
    expected = ResonatorFluxResults.load(results_folder)

    assert data is not None and expected is not None

    fitted = resonator_flux_fit(data)

    # the RANSAC consensus set is not reproducible across platforms, and the fit spreads
    # within its uncertainty, i.e. ~20 kHz on the frequency and ~3e-3 on the sweetspot:
    # the tolerances are about three standard deviations
    for qubit in expected.frequency:
        assert (
            pytest.approx(expected.frequency[qubit], abs=60e3)
            == fitted.frequency[qubit]
        )
        assert (
            pytest.approx(expected.sweetspot[qubit], abs=1e-2)
            == fitted.sweetspot[qubit]
        )
        assert fitted.successful_fit[qubit]


@pytest.mark.parametrize("results_folder", [p for p in RESULT_FOLDERS])
def test_resonator_flux_calibrated_bare_frequency(results_folder):
    """The calibrated bare frequency does not affect the fit."""
    data = ResonatorFluxData.load(results_folder)
    reference = resonator_flux_fit(data)

    for bare in (None, 6e9):
        data.bare_resonator_frequency = {q: bare for q in data.qubits}
        fitted = resonator_flux_fit(data)
        for q in data.qubits:
            assert fitted.sweetspot[q] == reference.sweetspot[q]
            assert fitted.frequency[q] == reference.frequency[q]


QUBIT = 0
TRUE = {
    "sweetspot": 0.1,
    "dressed_frequency": 7.2e9,
    "pull": 4e6,
    "d": 0.3,
    "normalization": 0.5,
    "charging_energy": 0.2e9,
}
"""Parameters of the synthetic data, in the order of :data:`FIT_PARAMETERS`."""


def synthetic_data(bias: np.ndarray, frequency_span: float = 10e6) -> ResonatorFluxData:
    """Lorentzian resonator peaks following the fit function, with noise."""
    data = ResonatorFluxData(
        resonator_type="2D",
        qubit_frequency={QUBIT: 4.8e9},
        bare_resonator_frequency={QUBIT: None},
        charging_energy={QUBIT: TRUE["charging_energy"]},
    )
    arc = _fit_function(data, QUBIT)(bias, *(TRUE[p] for p in FIT_PARAMETERS))
    freq = TRUE["dressed_frequency"] + np.linspace(-1, 0.5, 151) * frequency_span
    linewidth = 0.3e6
    signal = 1 / (1 + ((freq[np.newaxis] - arc[:, np.newaxis]) / linewidth) ** 2)
    signal += np.random.default_rng(0).normal(scale=0.02, size=signal.shape)
    data.register_qubit(QUBIT, freq=freq, bias=bias, signal=signal)
    return data


def test_resonator_flux_flat_arc():
    """A flat arc determines the sweetspot, but not the other parameters."""
    data = synthetic_data(np.linspace(-0.05, 0.25, 16), frequency_span=4e6)

    fitted = resonator_flux_fit(data)
    assert fitted.successful_fit[QUBIT]
    assert pytest.approx(TRUE["sweetspot"], abs=1e-2) == fitted.sweetspot[QUBIT]
    assert pytest.approx(TRUE["dressed_frequency"], abs=50e3) == fitted.frequency[QUBIT]
    assert "pull" in fitted.undetermined[QUBIT]


def test_resonator_flux_full_arc():
    """A full period of the arc determines the pull, thus bare frequency and coupling."""
    data = synthetic_data(np.linspace(-1, 1.2, 111))

    fitted = resonator_flux_fit(data)
    assert fitted.successful_fit[QUBIT]
    assert pytest.approx(TRUE["sweetspot"], abs=1e-2) == fitted.sweetspot[QUBIT]
    assert "pull" not in fitted.undetermined[QUBIT]
    # the pull is still partially degenerate with asymmetry and charging energy
    pull = fitted.frequency[QUBIT] - fitted.bare_frequency[QUBIT]
    assert pytest.approx(TRUE["pull"], rel=0.2) == pull


def test_resonator_flux_sweetspot_outside_window():
    """The sweetspot has to be in the acquired bias window."""
    data = synthetic_data(np.linspace(0.3, 0.6, 16))

    fitted = resonator_flux_fit(data)
    assert not fitted.successful_fit[QUBIT]


@pytest.mark.parametrize("pull_determined", [True, False])
def test_resonator_flux_update(platform, pull_determined):
    """Bare frequency and coupling are only updated if the pull is determined."""
    folder = RESULT_FOLDERS[0]
    results = ResonatorFluxResults.load(folder)
    qubit = next(iter(results.frequency))
    results.undetermined[qubit] = [] if pull_determined else ["pull"]
    calibration = platform.calibration.single_qubits[qubit]
    bare, coupling = calibration.resonator.bare_frequency, calibration.readout.coupling

    _update(results, platform, qubit)

    assert calibration.resonator.dressed_frequencies[0] == results.frequency[qubit]
    assert calibration.qubit.sweetspot == results.sweetspot[qubit]
    if pull_determined:
        assert calibration.resonator.bare_frequency == results.bare_frequency[qubit]
        assert calibration.readout.coupling == results.coupling[qubit]
    else:
        assert calibration.resonator.bare_frequency == bare
        assert calibration.readout.coupling == coupling


@pytest.mark.parametrize(
    "limit", ["MAX_SWEETSPOT_UNCERTAINTY", "MAX_FREQUENCY_UNCERTAINTY"]
)
def test_resonator_flux_undetermined_sweetspot(monkeypatch, limit):
    """The fit fails if the sweetspot or its dressed frequency are not determined."""
    folder = RESULT_FOLDERS[0]
    data = ResonatorFluxData.load(folder)
    monkeypatch.setattr(resonator_flux_dependence, limit, 0)

    fitted = resonator_flux_fit(data)
    for qubit in data.qubits:
        assert not fitted.successful_fit[qubit]


def test_resonator_flux_undetermined_at_zero_bound():
    """A parameter at a zero bound is undetermined, despite its zero uncertainty."""
    lower = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    upper = np.array([1.0, 1.0, 1.0, 1.0, np.inf, 3e8])
    popt = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 36.0])
    pcov = np.diag([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.0])

    assert resonator_flux_dependence._undetermined(popt, pcov, lower, upper) == [
        "charging_energy"
    ]
