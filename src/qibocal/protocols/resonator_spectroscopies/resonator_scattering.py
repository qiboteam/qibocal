"""Resonator scattering: fit of the complex transmission of a notch resonator."""

from dataclasses import dataclass, field

from qibocal import update
from qibocal.auto.operation import Protocol, QubitId
from qibocal.calibration import CalibrationPlatform
from qibocal.protocols.utils import PowerLevel

from .resonator_spectroscopy import (
    ResonatorSpectroscopyData,
    ResonatorSpectroscopyResults,
    _acquisition,
    corrected_phase,
)
from .resonator_utils import (
    acquisition_window,
    s21_derived,
    s21_fit,
    s21_spectroscopy_plot,
)

__all__ = ["ResonatorScatteringResults", "resonator_scattering"]


@dataclass
class ResonatorScatteringResults(ResonatorSpectroscopyResults):
    """Resonator scattering outputs.

    The fitted parameters are the arguments of :func:`.resonator_utils.s21`.
    """

    kappa: dict[QubitId, float] = field(default_factory=dict)
    """Loaded resonator linewidth :math:`\\kappa/2\\pi` [Hz], only at low power."""
    kappa_error: dict[QubitId, float] = field(default_factory=dict)
    """Uncertainty of the loaded resonator linewidth [Hz]."""
    q_internal: dict[QubitId, float] = field(default_factory=dict)
    """Internal quality factor, cf. :func:`.resonator_utils.q_internal`."""
    q_internal_error: dict[QubitId, float] = field(default_factory=dict)
    """Uncertainty of the internal quality factor."""

    OPTIONAL = ResonatorSpectroscopyResults.OPTIONAL + (
        "kappa",
        "kappa_error",
        "q_internal",
        "q_internal_error",
    )


def _fit(data: ResonatorSpectroscopyData) -> ResonatorScatteringResults:
    """Fit of the s21 model, averaged over the acquisition window.

    Cf. :func:`.resonator_utils.s21_fit`.
    """
    results = ResonatorScatteringResults(
        frequency={},
        fitted_parameters={},
        amplitude=data.amplitudes,
    )
    for qubit in data.qubits:
        fit = s21_fit(
            corrected_phase(data, qubit), window=acquisition_window(data, qubit)
        )
        if fit is None:
            continue
        results.frequency[qubit] = fit.frequency
        results.fitted_parameters[qubit] = fit.parameters
        results.error_fit_parameters[qubit] = fit.errors
        if data.power_level == PowerLevel.high:
            results.bare_frequency[qubit] = fit.frequency
            continue
        derived = s21_derived(fit.parameters, fit.covariance)
        results.kappa[qubit], results.kappa_error[qubit] = derived["kappa"]
        results.q_internal[qubit], results.q_internal_error[qubit] = derived[
            "q_internal"
        ]
    return results


def _plot(
    data: ResonatorSpectroscopyData, target: QubitId, fit: ResonatorScatteringResults
):
    """Plotting function for the resonator scattering."""
    return s21_spectroscopy_plot(data, target, fit)


def _update(
    results: ResonatorScatteringResults,
    platform: CalibrationPlatform,
    target: QubitId,
):
    update.readout_frequency(results.frequency[target], platform, target)
    if len(results.bare_frequency) == 0:
        update.dressed_resonator_frequency(results.frequency[target], platform, target)
        if target in results.kappa:
            update.resonator_linewidth(results.kappa[target], platform, target)
    else:
        update.bare_resonator_frequency(
            results.bare_frequency[target], platform, target
        )
        platform.calibration.single_qubits[
            target
        ].resonator.bare_frequency_amplitude = results.amplitude[target]


resonator_scattering = Protocol(_acquisition, _fit, _plot, _update)
"""Resonator scattering, fitting the complex transmission of a notch resonator.

It shares the acquisition of :data:`.resonator_spectroscopy`, and fits the model of
:cite:p:`Probst2015`, averaged over the acquisition window, for the resonance
frequency, the linewidth and the quality factors.
"""
