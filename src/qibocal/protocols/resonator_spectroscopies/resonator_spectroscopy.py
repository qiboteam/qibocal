from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import numpy.typing as npt
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Parameter,
    PulseSequence,
    Sweeper,
)

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.utils import (
    PowerLevel,
    Range,
    RangeLike,
    lorentzian_fit,
    readout_frequency,
    to_range,
)
from qibocal.result import magnitude, phase

from .resonator_utils import spectroscopy_plot

__all__ = ["ResSpecType", "ResonatorSpectroscopyData", "resonator_spectroscopy"]

ResSpecType = np.dtype(
    [
        ("freq", np.float64),
        ("signal", np.float64),
        ("phase", np.float64),
    ]
)
"""Custom dtype for resonator spectroscopy."""


@dataclass
class ResonatorSpectroscopyParameters(Parameters):
    """ResonatorSpectroscopy runcard inputs.

    Shared by :data:`resonator_spectroscopy` and :data:`.resonator_scattering`.
    """

    frequency: RangeLike | None = None
    """Frequency range for sweep [Hz]."""
    freq_width: int | None = None
    """Width for frequency sweep relative  to the readout frequency [Hz].

    .. deprecated:: 0.2.6
        Use :attr:`frequency` instead.
    """
    freq_step: int | None = None
    """Frequency step for sweep [Hz].

    .. deprecated:: 0.2.6
        Use :attr:`frequency` instead.
    """
    power_level: PowerLevel | str = PowerLevel.low
    """Power regime (low or high). If low the readout frequency will be updated.
    If high both the readout frequency and the bare resonator frequency will be updated."""
    phase_sign: bool = True
    """Several instruments have their convention about the sign of the phase. If True, the routine
    will apply a minus to the phase data."""
    amplitude: float = field(kw_only=True)
    """Readout probe amplitude, the same for all qubits."""
    duration: float = update.DEFAULT_READOUT_DURATION
    """Readout probe duration [ns], the same for all qubits.

    The probe is rectangular, and it is acquired for its whole duration.
    """

    def __post_init__(self):
        if isinstance(self.power_level, str):
            self.power_level = PowerLevel(self.power_level)

    def frequency_range(self, q: QubitId, platform: CalibrationPlatform) -> Range:
        try:
            center = readout_frequency(q, platform, self.power_level)
        except KeyError:
            center = 0.0
        return (
            to_range(self.frequency, center=center)
            if self.frequency is not None
            else (
                center - self.freq_width / 2,
                center + self.freq_width / 2,
                self.freq_step,
            )
        )


@dataclass
class ResonatorSpectroscopyResults(Results):
    """ResonatorSpectroscopy outputs."""

    frequency: dict[QubitId, float]
    """Readout frequency [Hz] for each qubit."""
    fitted_parameters: dict[QubitId, list[float]]
    """Raw fitted parameters."""
    bare_frequency: dict[QubitId, float] | None = field(
        default_factory=dict,
    )
    """Bare resonator frequency [Hz] for each qubit."""
    amplitude: dict[QubitId, float] | None = field(
        default_factory=dict,
    )
    """Readout amplitude for each qubit."""
    error_fit_parameters: dict[QubitId, list[float]] = field(default_factory=dict)
    """Uncertainties of the fitted parameters."""

    OPTIONAL = ("bare_frequency", "error_fit_parameters")
    """Results which may be missing for a qubit with a successful fit."""

    def __contains__(self, key: QubitId):
        return all(
            key in getattr(self, field.name)
            for field in fields(self)
            if isinstance(getattr(self, field.name), dict)
            and field.name not in self.OPTIONAL
        )


OBSOLETE_DATA = ("fit_function", "window_start")
"""Data attributes of older versions, ignored when loading."""


@dataclass
class ResonatorSpectroscopyData(Data):
    """Data structure for resonator spectroscopy with attenuation."""

    resonator_type: str
    """Resonator type."""
    amplitudes: dict[QubitId, float]
    """Amplitudes provided by the user."""
    phase_sign: bool = False
    """Several instruments have their convention about the sign of the phase. If True, the routine
    will apply a minus to the phase data."""
    data: dict[QubitId, npt.NDArray[ResSpecType]] = field(default_factory=dict)
    """Raw data acquired."""
    power_level: PowerLevel = PowerLevel.low
    """Power regime of the resonator."""
    duration: float | None = None
    """Duration of the rectangular probe, acquired for its whole length [ns].

    ``None`` for data acquired before it was recorded, which are fitted with the
    steady-state model.
    """
    acquisition_delay: dict[QubitId, float] = field(default_factory=dict)
    """Acquisition delay of each qubit [ns], a configuration of the instrument."""
    time_of_flight: dict[QubitId, float | None] = field(default_factory=dict)
    """Calibrated time of flight of each qubit [ns], ``None`` if not calibrated.

    It is a property of the setup, cf. :attr:`.calibration.Readout.time_of_flight`.
    The acquisition starts at the delay minus the time of flight, after the arrival
    of the probe front, cf. :func:`.resonator_utils.acquisition_window`.
    """

    @staticmethod
    def load_params(path: Path, filename: str):
        """Load the parameters, ignoring the obsolete ones, cf. :data:`OBSOLETE_DATA`."""
        params = Data.load_params(path, filename)
        if params is not None:
            for key in OBSOLETE_DATA:
                params.pop(key, None)
        return params


def _acquisition(
    params: ResonatorSpectroscopyParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResonatorSpectroscopyData:
    """Data acquisition for resonator spectroscopy.

    The sequence is made of simultaneous rectangular readouts, whose amplitude and
    duration are given as inputs. The acquisition delay and the time of flight are
    recorded, to locate the acquisition window.
    """
    sequence = PulseSequence()
    ro_pulses = {}
    amplitudes = {}

    for q in targets:
        readout = update.rectangular_readout(params.amplitude, params.duration)
        amplitudes[q] = params.amplitude
        ro_pulses[q] = readout
        sequence.append((platform.qubits[q].acquisition, readout))

    sweepers = [
        Sweeper(
            parameter=Parameter.frequency,
            range=params.frequency_range(q, platform),
            channels=[platform.qubits[q].probe],
        )
        for q in targets
    ]

    time_of_flight = {
        q: platform.calibration.single_qubits[q].readout.time_of_flight for q in targets
    }
    for q, value in time_of_flight.items():
        if value is None:
            log.warning(
                f"No time of flight calibrated for qubit {q}: the acquisition is "
                "assumed to start with the probe arrival."
            )

    data = ResonatorSpectroscopyData(
        resonator_type=platform.resonator_type,
        power_level=params.power_level,
        amplitudes=amplitudes,
        phase_sign=params.phase_sign,
        duration=params.duration,
        acquisition_delay={
            q: float(platform.config(platform.qubits[q].acquisition).delay)
            for q in targets
        },
        time_of_flight=time_of_flight,
    )

    results = platform.execute(
        [sequence],
        [sweepers],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    # retrieve the results for every qubit
    for q in targets:
        result = results[ro_pulses[q].id]
        # store the results
        signal = magnitude(result)
        phase_ = phase(result)
        data.register_qubit(
            ResSpecType,
            q,
            {
                "signal": signal,
                "phase": phase_,
                "freq": np.arange(*params.frequency_range(q, platform)).tolist(),
            },
        )
    return data


def corrected_phase(data: ResonatorSpectroscopyData, qubit: QubitId):
    """Data of ``qubit``, with the phase sign convention applied and unwrapped."""
    qubit_data = deepcopy(data[qubit])
    qubit_data.phase = (
        -qubit_data.phase if data.phase_sign else qubit_data.phase
    )  # TODO: tmp patch for the sign of the phase
    qubit_data.phase = np.unwrap(
        qubit_data.phase
    )  # TODO: move phase unwrapping in qibolab
    return qubit_data


def _fit(
    data: ResonatorSpectroscopyData,
) -> ResonatorSpectroscopyResults:
    """Lorentzian fit of the signal magnitude, with a linear background."""
    bare_frequency = {}
    frequency = {}
    fitted_parameters = {}
    errors = {}

    for qubit in data.qubits:
        fit_result = lorentzian_fit(
            corrected_phase(data, qubit),
            resonator_type=data.resonator_type,
            fit="resonator",
        )
        if fit_result is not None:
            frequency[qubit], fitted_parameters[qubit], perr = fit_result
            errors[qubit] = [float(e) for e in perr]
            if data.power_level == PowerLevel.high:
                bare_frequency[qubit] = frequency[qubit]

    return ResonatorSpectroscopyResults(
        frequency=frequency,
        fitted_parameters=fitted_parameters,
        bare_frequency=bare_frequency if data.power_level == PowerLevel.high else {},
        amplitude=data.amplitudes,
        error_fit_parameters=errors,
    )


def _plot(
    data: ResonatorSpectroscopyData, target: QubitId, fit: ResonatorSpectroscopyResults
):
    """Plotting function for ResonatorSpectroscopy."""
    return spectroscopy_plot(data, target, fit)


def _update(
    results: ResonatorSpectroscopyResults,
    platform: CalibrationPlatform,
    target: QubitId,
):
    update.readout_frequency(results.frequency[target], platform, target)
    if len(results.bare_frequency) == 0:
        update.dressed_resonator_frequency(results.frequency[target], platform, target)
    else:
        update.bare_resonator_frequency(
            results.bare_frequency[target], platform, target
        )
        platform.calibration.single_qubits[
            target
        ].resonator.bare_frequency_amplitude = results.amplitude[target]


resonator_spectroscopy = Protocol(_acquisition, _fit, _plot, _update)
"""Resonator spectroscopy, with a Lorentzian fit of the signal magnitude.

A quick identification of the resonance. For the linewidth and the quality factors,
cf. :data:`.resonator_scattering`, which shares the acquisition.
"""
