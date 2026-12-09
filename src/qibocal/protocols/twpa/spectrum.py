"""Protocol to characterize the TWPA over a dense probe frequency sweep.

The probe frequency is swept on the controller, around the readout frequency of each
target, with the pump off and on, and with the probe off and on. The single shots are
reduced to their average and power for each frequency.

With the probe off, the rise of the noise with the pump on, i.e. the noise visibility
ratio, maps the band amplified by the pump, needing neither a phase coherent readout
nor a reference. With the probe on, the power gain, the coherent gain (as measured by a
vector network analyzer), the coherent fraction and the SNR improvement show where the
gain is amplification, and where the pump changes the coherence of the readout.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    Acquisition,
    AcquisitionType,
    AveragingMode,
    Parameter,
    Pulse,
    PulseSequence,
    Readout,
    Rectangular,
    Sweeper,
)
from scipy.constants import giga

from ...auto.operation import Data, Parameters, Protocol, QubitId, Results
from ...calibration.platform import CalibrationPlatform
from ..utils import RangeLike, readout_frequency, table_dict, table_html, to_range
from .frequency_offset import PUMP_OFF_POWER, _power_config, _pump_power

STATES = ("probe, pump off", "probe, pump on", "noise, pump off", "noise, pump on")
"""Acquired states, in order: the probe on and off, each with the pump off and on."""


@dataclass
class TwpaSpectrumParameters(Parameters):
    frequency: RangeLike
    """Probe frequency range, around the readout frequency of each target."""
    pump_power: float | None = None
    """Pump power [dB] of the pump-on states, as reported by the pump scans.

    By default, the configured one. The pump is played as a continuous tone.
    """
    pump_frequency: float | None = None
    """Pump frequency [Hz] of the pump-on states, by default the configured one."""
    probe_amplitude: float | None = None
    """Probe wave amplitude, by default the calibrated readout of each target."""
    probe_duration: float = 4e3
    """Probe wave duration."""
    off_power: float = PUMP_OFF_POWER
    """Pump power [dB] of the pump-off states."""


@dataclass
class TwpaSpectrumData(Data):
    frequency: dict[QubitId, list[float]] = field(default_factory=dict)
    """Probe frequencies [Hz] of each target."""
    readout: dict[QubitId, float] = field(default_factory=dict)
    """Readout frequency [Hz] of each target."""
    data: dict[tuple[QubitId, int], npt.NDArray] = field(default_factory=dict)
    """Average I/Q and power of the shots, keyed by (target, state), shape
    ``(nfrequencies, 3)``, cf. :data:`STATES`."""

    @property
    def targets(self) -> list[QubitId]:
        return sorted({key[0] for key in self.data})

    def _state(self, target: QubitId, state: int) -> tuple[npt.NDArray, npt.NDArray]:
        """Magnitude of the averaged shots, and their power."""
        values = np.asarray(self.data[target, state])
        return np.hypot(values[:, 0], values[:, 1]), values[:, 2]

    def noise_rise(self, target: QubitId) -> npt.NDArray:
        """Noise power [dB] with the pump on, over the pump off, with the probe off."""
        return 10 * np.log10(self._state(target, 3)[1] / self._state(target, 2)[1])

    def power_gain(self, target: QubitId) -> npt.NDArray:
        """Probe power [dB] net of the noise, with the pump on over the pump off."""
        on = self._state(target, 1)[1] - self._state(target, 3)[1]
        off = self._state(target, 0)[1] - self._state(target, 2)[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return 10 * np.log10(np.where((on > 0) & (off > 0), on / off, np.nan))

    def coherent_gain(self, target: QubitId) -> npt.NDArray:
        """Magnitude of the averaged shots [dB], with the pump on over the pump off."""
        return 20 * np.log10(self._state(target, 1)[0] / self._state(target, 0)[0])

    def coherence(self, target: QubitId, state: int) -> npt.NDArray:
        """Coherent fraction: magnitude of the averaged shots over their RMS."""
        signal, power = self._state(target, state)
        return signal / np.sqrt(power)

    def snr(self, target: QubitId, state: int) -> npt.NDArray:
        """SNR [dB] of the shots: magnitude of their average over their spread."""
        signal, power = self._state(target, state)
        spread = np.sqrt(np.maximum(power - signal**2, np.finfo(float).tiny))
        return 20 * np.log10(signal / spread)

    def snr_improvement(self, target: QubitId) -> npt.NDArray:
        """SNR [dB] with the pump on, over the pump off."""
        return self.snr(target, 1) - self.snr(target, 0)


def _acquisition(
    params: TwpaSpectrumParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> TwpaSpectrumData:
    """Acquire the single shots of the probe frequency sweep, in each state.

    The frequencies of all the targets are swept in parallel, each around its own
    readout frequency.
    """

    def sequence(amplitude: float | None) -> tuple[PulseSequence, dict]:
        readouts = {
            q: Readout(
                probe=Pulse(
                    amplitude=(
                        platform.natives.single_qubit[q].MZ()[0][1].probe.amplitude
                        if amplitude is None
                        else amplitude
                    ),
                    duration=params.probe_duration,
                    envelope=Rectangular(),
                ),
                acquisition=Acquisition(duration=params.probe_duration),
            )
            for q in targets
        }
        seq = PulseSequence(
            [(platform.qubits[q].acquisition, r) for q, r in readouts.items()]
        )
        return seq, {q: r.acquisition.id for q, r in readouts.items()}

    pumps = list(
        dict.fromkeys(
            platform.channels[platform.qubits[q].acquisition].twpa_pump for q in targets
        )
    )
    on: dict = {
        _power_config(platform, ch): {
            "power": (
                params.pump_power
                if params.pump_power is not None
                else _pump_power(platform, ch)
            )
        }
        for ch in pumps
    }
    if params.pump_frequency is not None:
        on |= {ch: {"frequency": params.pump_frequency} for ch in pumps}
    off = {_power_config(platform, ch): {"power": params.off_power} for ch in pumps}

    readout = {q: readout_frequency(q, platform) for q in targets}
    sweepers = [
        Sweeper(
            parameter=Parameter.frequency,
            range=to_range(params.frequency, center=readout[q]),
            channels=[platform.qubits[q].probe],
        )
        for q in targets
    ]
    data = TwpaSpectrumData(
        frequency={q: s.values.tolist() for q, s in zip(targets, sweepers)},
        readout=readout,
    )
    for state, (amplitude, pump) in enumerate(
        [
            (params.probe_amplitude, off),
            (params.probe_amplitude, on),
            (0.0, off),
            (0.0, on),
        ]
    ):
        seq, ids = sequence(amplitude)
        results = platform.execute(
            [seq],
            [sweepers],
            nshots=params.nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.INTEGRATION,
            averaging_mode=AveragingMode.SINGLESHOT,
            updates=[pump],
        )
        for q in targets:
            shots = np.asarray(results[ids[q]])
            data.data[q, state] = np.concatenate(
                [shots.mean(axis=0), np.sum(shots**2, axis=-1).mean(axis=0)[:, None]],
                axis=-1,
            )
    return data


@dataclass
class TwpaSpectrumResults(Results):
    """Figures of merit at the readout frequency of each target."""

    noise_rise: dict[QubitId, float] = field(default_factory=dict)
    power_gain: dict[QubitId, float] = field(default_factory=dict)
    coherent_gain: dict[QubitId, float] = field(default_factory=dict)
    snr_improvement: dict[QubitId, float] = field(default_factory=dict)

    def __contains__(self, key: QubitId) -> bool:
        return key in self.noise_rise


LABELS = {
    "noise_rise": "Noise rise [dB]",
    "power_gain": "Power gain [dB]",
    "coherent_gain": "Coherent gain [dB]",
    "snr_improvement": "SNR improvement [dB]",
}
"""Labels of the figures of merit."""


def _fit(data: TwpaSpectrumData) -> TwpaSpectrumResults:
    """Evaluate the figures of merit at the probe frequency closest to the readout."""
    results = TwpaSpectrumResults()
    for q in data.targets:
        i = int(np.argmin(np.abs(np.array(data.frequency[q]) - data.readout[q])))
        for name in LABELS:
            getattr(results, name)[q] = float(getattr(data, name)(q)[i])
    return results


def _plot(data: TwpaSpectrumData, fit: TwpaSpectrumResults | None, target: QubitId):
    """Figures of merit over the probe frequency, and the coherent fractions."""
    frequency = np.array(data.frequency[target]) / giga
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.65, 0.35],
    )
    for name, label in LABELS.items():
        fig.add_trace(
            go.Scatter(x=frequency, y=getattr(data, name)(target), name=label),
            row=1,
            col=1,
        )
    for state, label in ((0, "pump off"), (1, "pump on")):
        fig.add_trace(
            go.Scatter(
                x=frequency,
                y=data.coherence(target, state),
                name=f"Coherent fraction, {label}",
            ),
            row=2,
            col=1,
        )
    fig.add_vline(x=data.readout[target] / giga, line_dash="dot", line_color="gray")
    fig.update_yaxes(title_text="[dB]", row=1, col=1)
    fig.update_yaxes(title_text="Coherent fraction", range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(title_text="Probe Frequency [GHz]", row=2, col=1)
    fig.update_layout(
        height=600,
        legend={"orientation": "h", "x": 0, "y": 1, "yanchor": "bottom"},
        margin={"t": 60, "b": 50},
    )
    if fit is None or target not in fit:
        return [fig], ""
    values = [np.round(getattr(fit, name)[target], 2) for name in LABELS]
    return [fig], table_html(table_dict(target, list(LABELS.values()), values))


twpa_spectrum = Protocol(_acquisition, _fit, _plot)
"""TWPA characterization over a dense probe frequency sweep, from single shots."""
