"""Drive-flux timing experiment, measuring the delay between flux and drive lines."""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    Parameter,
    Platform,
    Pulse,
    PulseSequence,
    Rectangular,
    Sweeper,
)
from scipy.optimize import curve_fit
from scipy.special import erf

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.config import log
from qibocal.protocols.utils import table_dict, table_html

from .cryoscope import to_samples

__all__ = ["drive_flux_timing"]

INITIAL_DELAY = 4
"""Delay [ns] at the start of the drive and flux lines.

It does not affect the result. It keeps the swept flux delay away from zero, since some
instruments cannot play delays shorter than a minimum duration.
"""

MIN_DIP_DEPTH = 0.1
"""Minimum excited state probability contrast required to fit the dip.

A calibrated RX pulse fully detuned by the flux pulse gives a contrast well above this.
"""


@dataclass
class DriveFluxTimingParameters(Parameters):
    """DriveFluxTiming runcard inputs."""

    shift_step: float
    """Shift step [ns]."""
    flux_pulse_amplitude: float
    """Flux pulse amplitude.

    The flux pulse should detune the qubit well beyond the bandwidth of the RX pulse
    (about 25 MHz for a 40 ns pulse), but not so far that the qubit crosses other
    transitions on the way. Larger amplitudes reduce the contrast and can bias the
    result.
    """
    shift_max: float | None = None
    """Maximum shift [ns] of the flux pulse start relative to the RX start. The sweep
    goes from -shift_max to shift_max.

    Defaults to 1.5 times the longest RX duration among the targets, which keeps the
    dip and both baselines inside the sweep for delays up to about half the RX
    duration.
    """


@dataclass
class DriveFluxTimingResults(Results):
    """DriveFluxTiming outputs."""

    flux_delay: dict[QubitId, list[float]] = field(default_factory=dict)
    """Flux delay [ns] with its error for every qubit.

    Positive values mean that pulses on the flux line reach the qubit later than pulses
    on the drive line scheduled at the same time.
    """
    fitted_parameters: dict[QubitId, list[float]] = field(default_factory=dict)
    """Fitted parameters for every qubit."""
    sampling_rate: float = 1.0
    """Sampling rate [GSps] of the instrument, used to round the updated latency."""


@dataclass
class DriveFluxTimingData(Data):
    """DriveFluxTiming acquisition outputs."""

    nshots: int
    """Number of shots per point."""
    sampling_rate: float
    """Sampling rate [GSps] of the instrument."""
    shift: list[float] = field(default_factory=list)
    """Flux pulse shifts (tau) [ns]. Same for all qubits."""
    drive_duration: dict[QubitId, float] = field(default_factory=dict)
    """Duration [ns] of the RX pulse for every qubit."""
    data: dict[QubitId, npt.NDArray] = field(default_factory=dict)
    """Excited state probability for every shift."""

    def error(self, qubit: QubitId) -> npt.NDArray:
        """Return the binomial error of the probability for a specific qubit.

        The probability is clipped to [0.01, 0.99], so that points measured at 0 or 1
        still get a finite error.
        """
        prob = np.clip(self.data[qubit], 0.01, 0.99)
        return np.sqrt(prob * (1 - prob) / self.nshots)


def _is_symmetric(pulse: Pulse, sampling_rate: float) -> bool:
    """Check that the envelope magnitude of a pulse is symmetric in time.

    Only the drive strength over time sets the timing, not its phase, so the
    magnitude is compared.
    """
    env = np.abs(pulse.i(sampling_rate) + 1j * pulse.q(sampling_rate))
    return np.allclose(env, env[::-1])


def _acquisition(
    params: DriveFluxTimingParameters,
    platform: Platform,
    targets: list[QubitId],
) -> DriveFluxTimingData:
    """Acquisition for the drive-flux timing experiment.

    The following sequence is played for each qubit, sweeping tau.

    drive:   [ Delay(INITIAL_DELAY + shift_max) ][ RX ]
    flux:    [ Delay(INITIAL_DELAY + shift_max + tau) ][ flux (RX duration) ]
    readout: [ Delay(INITIAL_DELAY + 2 * shift_max + RX duration) ][ MZ ]

    The readout always starts after the flux pulse with the largest tau, so the time
    between the RX pulse and the readout is the same for every tau. This way the qubit
    decays by the same amount before every measurement, and the decay does not distort
    the shape of the dip.
    """
    sampling_rate = platform.sampling_rate
    assert sampling_rate is not None
    shift_max = params.shift_max
    if shift_max is None:
        rx_duration = max(
            platform.natives.single_qubit[qubit].RX()[0][1].duration
            for qubit in targets
        )
        shift_max = round(1.5 * rx_duration * sampling_rate) / sampling_rate
    step_samples = to_samples(params.shift_step, sampling_rate)
    n = to_samples(shift_max, sampling_rate) // step_samples
    if n < 2:
        raise ValueError(
            f"shift_max ({shift_max} ns) must be at least twice shift_step "
            f"({params.shift_step} ns), to sweep the 5 points needed by the fit."
        )
    shifts = np.arange(-n, n + 1) * step_samples / sampling_rate

    data = DriveFluxTimingData(
        nshots=params.nshots, sampling_rate=sampling_rate, shift=shifts.tolist()
    )
    drive_delay = INITIAL_DELAY + shift_max
    sequence = PulseSequence()
    flux_delays = []
    ro_ids = {}
    for qubit in targets:
        native = platform.natives.single_qubit[qubit]
        drive_channel, rx = native.RX()[0]
        if not _is_symmetric(rx, sampling_rate):
            log.warning(
                f"The RX pulse of qubit {qubit} is not symmetric in time, so the "
                "measured flux delay may be biased."
            )
        ro_channel, ro_pulse = native.MZ()[0]
        flux_channel = platform.qubits[qubit].flux
        assert flux_channel is not None
        data.drive_duration[qubit] = rx.duration

        # built with the largest delay, so that the readout is aligned after it
        flux_delay = Delay(duration=drive_delay + shifts[-1])
        sequence.extend(
            [
                (drive_channel, Delay(duration=drive_delay)),
                (drive_channel, rx),
                (flux_channel, flux_delay),
                (
                    flux_channel,
                    Pulse(
                        duration=rx.duration,
                        amplitude=params.flux_pulse_amplitude,
                        envelope=Rectangular(),
                    ),
                ),
            ]
        )
        sequence.align([drive_channel, flux_channel, ro_channel])
        sequence.append((ro_channel, ro_pulse))
        flux_delays.append(flux_delay)
        ro_ids[qubit] = ro_pulse.id

    sweeper = Sweeper(
        parameter=Parameter.duration,
        values=drive_delay + shifts,
        pulses=flux_delays,
    )

    results = platform.execute(
        [sequence],
        [[sweeper]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for qubit in targets:
        data.data[qubit] = results[ro_ids[qubit]]

    return data


def drive_flux_timing_fit(tau, offset, depth, center, width, sigma):
    """Smoothed box dip in the excited state probability."""
    # To the best of our understanding, the erf edges are a heuristic interpolation of
    # the dip, rather than the result of an explicit dynamical model. The reference,
    # Neill et al., Science 360, 195 (2018), only says in the caption of Fig. S7 that
    # each curve "is fit to a sum of two error-functions".
    x, half_width = (tau - center) / sigma, width / (2 * sigma)
    return offset - depth / 2 * (erf(x + half_width) - erf(x - half_width))


def _fit(data: DriveFluxTimingData) -> DriveFluxTimingResults:
    fitted_parameters = {}
    flux_delay = {}
    for qubit in data.qubits:
        x = np.array(data.shift)
        y = data[qubit]
        error = data.error(qubit)
        duration = data.drive_duration[qubit]
        if np.ptp(y) < MIN_DIP_DEPTH:
            log.warning(
                f"Drive-flux timing fitting skipped for qubit {qubit}: the dip depth "
                f"{np.ptp(y):.3f} is below {MIN_DIP_DEPTH}. Check that the RX pulse "
                "excites the qubit and that the flux pulse detunes it."
            )
            continue
        p0 = [np.max(y), np.ptp(y), x[np.argmin(y)], duration, duration / 4]
        try:
            popt, pcov = curve_fit(drive_flux_timing_fit, x, y, p0=p0, sigma=error)
        except RuntimeError as e:
            log.warning(
                f"Drive-flux timing fitting failed for qubit {qubit} due to {e}."
            )
            continue
        if not x[0] < popt[2] < x[-1]:
            log.warning(
                f"Drive-flux timing fitting skipped for qubit {qubit}: the fitted "
                f"alignment {popt[2]:.1f} ns is outside the sweep. Increase shift_max."
            )
            continue
        fitted_parameters[qubit] = popt.tolist()
        flux_delay[qubit] = [float(-popt[2]), float(np.sqrt(pcov[2, 2]))]

    return DriveFluxTimingResults(
        flux_delay=flux_delay,
        fitted_parameters=fitted_parameters,
        sampling_rate=data.sampling_rate,
    )


def _plot(data: DriveFluxTimingData, fit: DriveFluxTimingResults, target: QubitId):
    """DriveFluxTiming plots."""

    fig = go.Figure()
    fitting_report = ""
    shift = data.shift
    fig.add_trace(
        go.Scatter(
            x=shift,
            y=data[target],
            error_y={"type": "data", "array": data.error(target)},
            name="Data",
            mode="markers",
        )
    )

    if fit is not None and target in fit:
        x = np.linspace(min(shift), max(shift), 100)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=drive_flux_timing_fit(x, *fit.fitted_parameters[target]),
                name="Fit",
                mode="lines",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[fit.fitted_parameters[target][2]] * 2,
                y=[np.min(data[target]), np.max(data[target])],
                mode="lines",
                line={"color": "black", "dash": "dash"},
                name="Best alignment",
            )
        )
        fitting_report = table_html(
            table_dict(
                target,
                ["Flux delay [ns]"],
                [fit.flux_delay[target]],
                display_error=True,
            )
        )

    fig.update_layout(
        showlegend=True,
        xaxis_title="Scheduled flux pulse start relative to RX [ns]",
        yaxis_title="Excited state probability",
    )

    return [fig], fitting_report


def _update(results: DriveFluxTimingResults, platform: Platform, target: QubitId):
    """Compensate the flux delay with the latencies of the flux and drive lines.

    The flux delay is measured with the current latencies applied, so it is subtracted
    from the latency of the flux line relative to the drive line. Latencies cannot be
    negative, so a flux line arriving late is compensated by postponing the drive line
    instead. The relative latency is rounded to whole samples, the resolution it is
    played with, so that a following update starts from the latency actually applied.
    """
    qubit = platform.qubits[target]
    relative = (
        platform.config(qubit.flux).latency
        - platform.config(qubit.drive).latency
        - results.flux_delay[target][0]
    )
    relative = round(relative * results.sampling_rate) / results.sampling_rate
    update.flux_latency(max(relative, 0.0), platform, target)
    update.drive_latency(max(-relative, 0.0), platform, target)


drive_flux_timing = Protocol(_acquisition, _fit, _plot, _update)
