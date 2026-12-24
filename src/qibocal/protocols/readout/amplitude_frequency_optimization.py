from dataclasses import dataclass, field
from itertools import product

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    Parameter,
    PulseLike,
    PulseSequence,
    Sweeper,
)

from qibocal import update
from qibocal.auto.operation import (
    Data,
    Parameters,
    Protocol,
    QubitId,
    QubitPairId,
    Results,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.utils import (
    HZ_TO_GHZ,
    RangeLike,
    classify,
    compute_assignment_fidelity,
    readout_frequency,
    table_dict,
    table_html,
    to_range,
)

from .utils import fit_classification_model

__all__ = ["ro_amplitude_frequency"]


def elaborate_raw_data(
    qubit: QubitId,
    pixel_measurements: dict[tuple[QubitId, int, int], np.ndarray],
    ampl_sweep: list[float],
    freq_sweep: list[float],
) -> dict[tuple[QubitId, str], np.ndarray]:
    """Compute readout-quality metrics over an amplitude-frequency grid.

    It returns a mapping from metric names to two-dimensional arrays indexed by
    amplitude and frequency. The computed metrics are assignment fidelity, classification
    angle and threshold, and QND probabilities.
    """

    # TODO: try to vectorize this function to avoid the for loops and speed up the computation
    shape = (len(ampl_sweep), len(freq_sweep))
    grid_keys = ["fidelity", "angle", "threshold", "qnd", "qnd-pi"]
    grids = {(qubit, key): np.zeros(shape) for key in grid_keys}
    for j, k in product(range(len(ampl_sweep)), range(len(freq_sweep))):
        measurements = {
            (m, state): pixel_measurements[qubit, state, m][:, j, k, :]
            for state in (0, 1)
            for m in range(3)
        }

        model = fit_classification_model(measurements[0, 0], measurements[0, 1])

        grids[qubit, "angle"][j, k] = model.angle
        grids[qubit, "threshold"][j, k] = model.threshold

        classified_states = {
            key: classify(val, model.angle, model.threshold)
            for key, val in measurements.items()
        }

        grids[qubit, "fidelity"][j, k] = compute_assignment_fidelity(
            classified_states[0, 1], classified_states[0, 0]
        )
        # outcomes of the three measurements, for both prepared states together
        m1, m2, m3 = (
            np.concatenate([classified_states[m, 0], classified_states[m, 1]])
            for m in range(3)
        )
        # The QND metrics follow section J of the supplementary material of
        # https://arxiv.org/pdf/2110.04285
        #
        # Eq. 7: probability that the second outcome is the same as the first
        grids[qubit, "qnd"][j, k] = (
            np.mean(m2[m1 == 0] == 0) + np.mean(m2[m1 == 1] == 1)
        ) / 2
        # Eq. 8: probability that the pi pulse flips the outcome
        grids[qubit, "qnd-pi"][j, k] = (
            np.mean(m3[m2 == 0] == 1) + np.mean(m3[m2 == 1] == 0)
        ) / 2

    return grids


@dataclass
class ReadoutAmplitudeFrequencyParameters(Parameters):
    """Resonator optimization runcard inputs"""

    frequency_range: RangeLike
    """Frequency RangeLike object.

    For further information, see
    :class:`qibocal.protocols.utils.RangeLike`."""
    amplitude_range: RangeLike
    """Amplitude RangeLike object.

    For further information, see
    :class:`qibocal.protocols.utils.RangeLike`."""
    delay: float = 0
    """Delay after the first and the second readout [ns].

    It should be several resonator lifetimes (1/kappa) long, such that the resonator is
    depleted before the pi pulse, which follows the second one."""
    save_iq: bool = False
    """Whether to save the IQ data during the acquisition."""


@dataclass
class ReadoutAmplitudeFrequencyResults(Results):
    """Resonator optimization outputs"""

    fidelity: dict[QubitId, float]
    """Assignment fidelity at optimal readout point."""
    qnd: dict[QubitId, float]
    """QND at optimal readout point."""
    qnd_pi: dict[QubitId, float]
    """QND-pi at optimal readout point."""
    frequency: dict[QubitId, float]
    """Frequency at optimal readout point."""
    amplitude: dict[QubitId, float]
    """Amplitude at optimal readout point."""
    angle: dict[QubitId, float]
    """Angle at optimal readout point."""
    threshold: dict[QubitId, float]
    """Threshold at optimal readout point."""


@dataclass
class ReadoutAmplitudeFrequencyData(Data):
    """Data class for readout optimization protocol."""

    frequencies_swept: dict[QubitId, list[float]]
    """Frequency swept for each qubit."""
    amplitudes_swept: dict[QubitId, list[float]]
    """Amplitude swept for each qubit."""
    data: dict[tuple, np.ndarray] = field(default_factory=dict)
    """Raw data acquired"""

    def __contains__(self, key: QubitId | QubitPairId | tuple[QubitId, ...]) -> bool:
        """Check whether plotting data is available for qubit."""
        return all(
            (key, metric) in self.data for metric in ["fidelity", "qnd", "qnd-pi"]
        )


def _acquisition(
    params: ReadoutAmplitudeFrequencyParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ReadoutAmplitudeFrequencyData:
    """Protocol to optimize readout frequency and readout amplitude."""

    ro_pulses: dict[tuple[QubitId, int, int], PulseLike] = {}
    sequences: list[PulseSequence] = []
    for state in [0, 1]:
        sequence = PulseSequence()
        for qubit in targets:
            natives = platform.natives.single_qubit[qubit]
            ro_channel = platform.qubits[qubit].acquisition
            drive_channel = platform.qubits[qubit].drive
            mz_pulses = [natives.MZ()[0][1] for _ in range(3)]
            for m, pulse in enumerate(mz_pulses):
                ro_pulses[qubit, state, m] = pulse
            ro_pulse_m1, ro_pulse_m2, ro_pulse_m3 = mz_pulses
            rx_duration = natives.RX().duration

            if state == 1:
                sequence += natives.RX()
                sequence.append((ro_channel, Delay(duration=rx_duration)))
            sequence.append((ro_channel, ro_pulse_m1))
            sequence.append((ro_channel, Delay(duration=params.delay)))
            sequence.append((ro_channel, ro_pulse_m2))
            sequence.append(
                (
                    drive_channel,
                    Delay(
                        duration=2 * params.delay
                        + ro_pulse_m1.duration
                        + ro_pulse_m2.duration
                    ),
                )
            )
            sequence += natives.RX()
            sequence.append((ro_channel, Delay(duration=rx_duration + params.delay)))
            sequence.append((ro_channel, ro_pulse_m3))
        sequences.append(sequence)

    freq_sweepers: list[Sweeper] = []
    amp_sweepers: list[Sweeper] = []
    freqs_dict: dict[QubitId, list[float]] = {}
    amps_dict: dict[QubitId, list[float]] = {}
    for qubit in targets:
        freqs = to_range(
            params.frequency_range, center=readout_frequency(qubit, platform)
        )
        freq_sweeper = Sweeper(
            parameter=Parameter.frequency,
            range=freqs,
            channels=[platform.qubits[qubit].probe],
        )
        freqs_dict[qubit] = freq_sweeper.values.tolist()
        freq_sweepers.append(freq_sweeper)

        _, native_ro = platform.parameters.native_gates.single_qubit[qubit].MZ()[0]
        amp_sweeper = Sweeper(
            parameter=Parameter.amplitude,
            range=to_range(
                spec=params.amplitude_range,
                center=native_ro.probe.amplitude,
            ),
            pulses=[ro_pulses[qubit, s, m] for s, m in product([0, 1], [0, 1, 2])],
        )
        amps_dict[qubit] = amp_sweeper.values.tolist()
        amp_sweepers.append(amp_sweeper)

    data = ReadoutAmplitudeFrequencyData(
        amplitudes_swept=amps_dict,
        frequencies_swept=freqs_dict,
    )

    results = platform.execute(
        sequences,
        [amp_sweepers, freq_sweepers],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=AveragingMode.SINGLESHOT,
    )

    for target in targets:
        pixel_data: dict[tuple[QubitId, int, int], np.ndarray] = {}
        for state in [0, 1]:
            for m in range(3):
                pixel_data[target, state, m] = results[ro_pulses[target, state, m].id]

        data.data |= elaborate_raw_data(
            qubit=target,
            pixel_measurements=pixel_data,
            ampl_sweep=data.amplitudes_swept[target],
            freq_sweep=data.frequencies_swept[target],
        )

        if params.save_iq:
            data.data |= pixel_data

    return data


def _fit(data: ReadoutAmplitudeFrequencyData) -> ReadoutAmplitudeFrequencyResults:
    frequency = {}
    amplitude = {}
    angle = {}
    threshold = {}
    best_fidelity = {}
    best_qnd = {}
    best_qnd_pi = {}

    for qubit in data.qubits:
        averaged_qnd = (data.data[qubit, "qnd"] + data.data[qubit, "qnd-pi"]) / 2

        # Mask low-fidelity points before selecting the optimum.
        averaged_qnd[data.data[qubit, "fidelity"] < 0.8] = np.nan
        try:
            i, j = np.unravel_index(np.nanargmax(averaged_qnd), averaged_qnd.shape)
            best_fidelity[qubit] = data.data[qubit, "fidelity"][i, j]
            best_qnd[qubit] = data.data[qubit, "qnd"][i, j]
            best_qnd_pi[qubit] = data.data[qubit, "qnd-pi"][i, j]
            frequency[qubit] = data.frequencies_swept[qubit][j]
            amplitude[qubit] = data.amplitudes_swept[qubit][i]
            angle[qubit] = data.data[qubit, "angle"][i, j]
            threshold[qubit] = data.data[qubit, "threshold"][i, j]
        except ValueError:
            log.warning("Fitting error.")

    return ReadoutAmplitudeFrequencyResults(
        fidelity=best_fidelity,
        qnd=best_qnd,
        qnd_pi=best_qnd_pi,
        frequency=frequency,
        amplitude=amplitude,
        angle=angle,
        threshold=threshold,
    )


def _plot(
    data: ReadoutAmplitudeFrequencyData,
    fit: ReadoutAmplitudeFrequencyResults,
    target: QubitId,
):
    """Plotting function for resonator optimization"""
    figures = []
    fitting_report = ""
    ncols = 3
    fig = make_subplots(
        rows=1,
        cols=ncols,
        subplot_titles=("Fidelity", "QND probability", "QND Pi probability"),
    )

    fig.add_trace(
        go.Heatmap(
            x=np.array(data.frequencies_swept[target]) * HZ_TO_GHZ,
            y=data.amplitudes_swept[target],
            z=data.data[target, "fidelity"],
            coloraxis="coloraxis",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Heatmap(
            x=np.array(data.frequencies_swept[target]) * HZ_TO_GHZ,
            y=data.amplitudes_swept[target],
            z=data.data[target, "qnd"],
            coloraxis="coloraxis",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Heatmap(
            x=np.array(data.frequencies_swept[target]) * HZ_TO_GHZ,
            y=data.amplitudes_swept[target],
            z=data.data[target, "qnd-pi"],
            coloraxis="coloraxis",
        ),
        row=1,
        col=3,
    )

    # Layout updates
    fig.update_layout(
        yaxis_title="Amplitude [a.u.]",
        xaxis_title="Frequency [GHz]",
        xaxis2_title="Frequency [GHz]",
        xaxis3_title="Frequency [GHz]",
        coloraxis={"colorscale": "Viridis", "cmin": 0, "cmax": 1},
        legend={"orientation": "h"},
    )

    # use fit.frequency as proxy for having found a best point
    if fit is not None and target in fit:
        for col in range(1, ncols + 1):
            fig.add_trace(
                go.Scatter(
                    x=[fit.frequency[target] * HZ_TO_GHZ],
                    y=[fit.amplitude[target]],
                    mode="markers",
                    marker={"size": 8, "color": "black", "symbol": "cross"},
                    name="Best Readout Point",
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )

        fitting_report = table_html(
            table_dict(
                target,
                [
                    "Assignment-Fidelity",
                    "QND probability",
                    "QND Pi probability",
                    "Best Frequency [Hz]",
                    "Best Amplitude",
                ],
                [
                    np.round(fit.fidelity[target], 4),
                    np.round(fit.qnd[target], 4),
                    np.round(fit.qnd_pi[target], 4),
                    np.round(fit.frequency[target], 4),
                    np.round(fit.amplitude[target], 4),
                ],
            )
        )
    else:
        fitting_report = "An error occurred when performing the fit."

    figures.append(fig)
    return figures, fitting_report


def _update(
    results: ReadoutAmplitudeFrequencyResults,
    platform: CalibrationPlatform,
    target: QubitId,
):
    update.readout_amplitude(results.amplitude[target], platform, target)
    update.readout_frequency(results.frequency[target], platform, target)
    update.iq_angle(results.angle[target], platform, target)
    update.threshold(results.threshold[target], platform, target)


ro_amplitude_frequency = Protocol(_acquisition, _fit, _plot, _update)
r"""Optimize the readout amplitude and frequency for each target qubit.

The protocol sweeps a two-dimensional grid of readout-pulse amplitudes and
frequencies.  At every grid point it prepares the qubit in the ground and
excited states, performs two consecutive readout measurements to evaluate the
assignment fidelity and QND probability, and applies a :math:`\pi` pulse before a
third measurement to evaluate the QND-:math:`\pi` probability
(see https://arxiv.org/pdf/2110.04285).
Single-shot IQsamples are classified independently at each grid point, yielding the
optimal classification angle and threshold as well as the three readout-quality
metrics.

The fit selects the grid point that optimizes the readout quality and returns
the corresponding amplitude, frequency, IQ angle, threshold, assignment
fidelity, QND probability, and QND-:math:`\pi` probability.
"""
