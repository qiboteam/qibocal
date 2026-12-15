import pytest
from conftest import PATH_TESTING_DATA

from qibocal.protocols.flux_dependence.resonator_flux_dependence import (
    ResonatorFluxData,
    ResonatorFluxResults,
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

    for qubit in expected.frequency:
        assert (
            pytest.approx(expected.frequency[qubit], abs=20e3)
            == fitted.frequency[qubit]
        )
        # the sweetspot is weakly constrained: the RANSAC fit is not reproducible across
        # platforms better than a fraction of the bias step (0.02)
        assert (
            pytest.approx(expected.sweetspot[qubit], abs=1e-2)
            == fitted.sweetspot[qubit]
        )
        assert fitted.successful_fit[qubit]


@pytest.mark.parametrize("results_folder", [p for p in RESULT_FOLDERS])
def test_resonator_flux_bare_frequency(results_folder):
    """The bare frequency is fixed only when calibrated and consistent with the data."""
    data = ResonatorFluxData.load(results_folder)
    qubits = list(data.qubits)

    data.bare_resonator_frequency = {q: None for q in qubits}
    free = resonator_flux_fit(data)
    for q in qubits:
        assert free.successful_fit[q] and not free.bare_frequency_fixed[q]

    # a value consistent with the data is fixed, and preserves the dressed frequency
    data.bare_resonator_frequency = {
        q: free.fitted_parameters[q]["resonator_freq"] for q in qubits
    }
    fixed = resonator_flux_fit(data)
    for q in qubits:
        assert fixed.bare_frequency_fixed[q]
        assert pytest.approx(free.frequency[q], abs=100e3) == fixed.frequency[q]

    # a value far from the data is discarded
    data.bare_resonator_frequency = {
        q: free.fitted_parameters[q]["resonator_freq"] + 100e6 for q in qubits
    }
    inconsistent = resonator_flux_fit(data)
    for q in qubits:
        assert not inconsistent.bare_frequency_fixed[q]
