"""Diagnostic of the readout chain with the TWPA pump off and on, from single shots.

The gain measured by :mod:`.frequency_offset` is the ratio of the averaged readout
signals, with and without pump. It is the amplification only if the readout is phase
coherent across the shots, if the pump does not compress the amplifiers following the
TWPA, and if the probe does not saturate the chain. This protocol checks them: it
measures the single shots for a ladder of pump powers, with the probe at several
amplitudes, including the probe off, i.e. the noise alone.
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

from ...auto.operation import Data, Parameters, Protocol, QubitId, Results
from ...calibration.platform import CalibrationPlatform
from ..utils import readout_frequency, table_html
from .frequency_offset import PUMP_OFF_POWER, _power_config

BLOCKED_LEVEL = 0.3
"""Magnitude below which a shot is blocked, relative to the pump-off transmitting level."""

TRANSMITTING_QUANTILE = 0.9
"""Magnitude quantile of the pump-off shots taken as their transmitting level.

The pump-off shots may be partly blocked, thus their power underestimates it.
"""

TRACE_SLICE = 100
"""Duration [ns] of the slices in which the raw traces are demodulated."""

PUMP_OFFSET = 0.5
"""Offset of the pump in the pump-on states, as in the scans.

The pump power is the configured power scaled by the offset, thus the configured one is
set accordingly.
"""


@dataclass
class TwpaNoiseParameters(Parameters):
    pump_power: list[float]
    """Pump powers [dB] of the pump-on states, as reported by the pump scans."""
    pump_frequency: float | None = None
    """Pump frequency [Hz] of the pump-on states, by default the configured one."""
    probe_amplitude: list[float | None] = field(default_factory=lambda: [None, 0.0])
    """Probe amplitudes, each acquired with the pump off and with every pump power.

    ``None`` is the amplitude of the calibrated readout of each target, ``0`` the
    probe off, measuring the noise alone.
    """
    probe_duration: float = 4e3
    """Probe wave duration."""
    acquisition_duration: float | None = None
    """Acquisition window duration, by default as the probe.

    A window longer than the probe also captures the transients at its edges.
    """
    off_power: float = PUMP_OFF_POWER
    """Pump power [dB] of the pump-off states."""
    repetitions: int = 1
    """Repetitions of the whole sequence of states, to check their stability."""
    continuous_pump: bool = False
    """Play the pump as a continuous tone, at the given power, rather than sweeping it.

    The swept pump is synchronized with the readout, as in the scans, while the
    continuous one is free running, as in the raw traces, which can not be swept.
    """
    raw_target: QubitId | None = None
    """Target whose raw traces are acquired, with the probe and the pump off and on.

    It is probed alone, since a single raw acquisition per controller module is
    supported, and the probes can not be played without acquisition.

    The traces of the input of the controller, before demodulation, show every tone
    reaching it, and how close it gets to its full scale.
    """
    raw_traces: int = 3
    """Raw traces of each state, each of a single shot.

    The raw traces are not stored for each shot, thus each trace is a separate
    execution of a single shot.
    """
    raw_amplitude: float | None = None
    """Probe amplitude of the raw traces with the probe on, by default the readout one."""
    raw_pump_power: list[float] | None = None
    """Pump powers [dB] of the raw traces with the pump on, by default the first one.

    The pump is played as a continuous tone.
    """


State = tuple[float | None, float | None]
"""Probe amplitude and pump power of a state, ``None`` for the pump off."""


@dataclass
class TwpaNoiseData(Data):
    states: list[State] = field(default_factory=list)
    """Acquired states, in order."""
    data: dict[tuple[QubitId, int, int], npt.NDArray] = field(default_factory=dict)
    """Single shots I/Q, keyed by (target, state, repetition), shape ``(nshots, 2)``."""
    raw_states: list[State] = field(default_factory=list)
    """States of the raw traces."""
    raw: list[list[list[list[float]]]] = field(default_factory=list)
    """Raw traces, indexed by (state, trace, sample, path)."""

    @property
    def targets(self) -> list[QubitId]:
        return sorted({key[0] for key in self.data})

    def shots(self, target: QubitId, state: int) -> npt.NDArray:
        """Complex single shots of all the repetitions."""
        reps = sorted({k[2] for k in self.data if k[:2] == (target, state)})
        shots = np.concatenate([self.data[target, state, r] for r in reps])
        return shots[:, 0] + 1j * shots[:, 1]


def _label(state: State) -> str:
    amplitude, power = state
    probe = (
        "readout probe"
        if amplitude is None
        else ("probe off" if amplitude == 0 else f"probe {amplitude:g}")
    )
    return f"{probe}, " + ("pump off" if power is None else f"pump {power:g} dB")


def _states(params: TwpaNoiseParameters) -> list[State]:
    """Pump off and every pump power, for each probe amplitude."""
    return [
        (amplitude, power)
        for amplitude in params.probe_amplitude
        for power in [None, *params.pump_power]
    ]


def _acquisition(
    params: TwpaNoiseParameters, platform: CalibrationPlatform, targets: list[QubitId]
) -> TwpaNoiseData:
    """Acquire the single shots of each state.

    With the pump on, it is swept over a single point, as in the scans, i.e.
    synchronized with the readout. Two identical values are swept, since some
    controllers reject sweeps of a single value, and only the first is kept.
    """

    def amplitude_of(q: QubitId, amplitude: float | None) -> float:
        if amplitude is None:
            return platform.natives.single_qubit[q].MZ()[0][1].probe.amplitude
        return amplitude

    def sequence(amplitude: float | None, only: QubitId | None = None):
        readouts = {
            q: Readout(
                probe=Pulse(
                    amplitude=amplitude_of(q, amplitude),
                    duration=params.probe_duration,
                    envelope=Rectangular(),
                ),
                acquisition=Acquisition(
                    duration=(
                        params.acquisition_duration
                        if params.acquisition_duration is not None
                        else params.probe_duration
                    )
                ),
            )
            for q in targets
            if only is None or q == only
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
    frequency = (
        params.pump_frequency
        if params.pump_frequency is not None
        else platform.config(pumps[0]).frequency
    )
    probe_updates = {
        platform.qubits[q].probe: {"frequency": readout_frequency(q, platform)}
        for q in targets
    }

    def pump(power: float | None, continuous: bool = False) -> dict:
        if power is None:
            return {
                _power_config(platform, ch): {"power": params.off_power} for ch in pumps
            }
        if continuous:
            return {_power_config(platform, ch): {"power": power} for ch in pumps} | {
                ch: {"frequency": frequency} for ch in pumps
            }
        configured = power - 20 * np.log10(PUMP_OFFSET)
        return {_power_config(platform, ch): {"power": configured} for ch in pumps}

    sweepers = [
        [
            Sweeper(
                parameter=Parameter.offset,
                values=np.array([PUMP_OFFSET, PUMP_OFFSET]),
                channels=pumps,
            )
        ],
        [
            Sweeper(
                parameter=Parameter.frequency,
                values=np.array([frequency, frequency]),
                channels=pumps,
            )
        ],
    ]

    states = _states(params)
    data = TwpaNoiseData(states=states)
    for rep in range(params.repetitions):
        for index, (amplitude, power) in enumerate(states):
            seq, ids = sequence(amplitude)
            options = {
                "nshots": params.nshots,
                "relaxation_time": params.relaxation_time,
                "acquisition_type": AcquisitionType.INTEGRATION,
                "averaging_mode": AveragingMode.SINGLESHOT,
                "updates": [probe_updates, pump(power, params.continuous_pump)],
            }
            if power is None or params.continuous_pump:
                results = platform.execute([seq], **options)
            else:
                results = platform.execute([seq], sweepers, **options)
                results = {k: np.asarray(v)[:, 0, 0] for k, v in results.items()}
            for q in targets:
                data.data[q, index, rep] = np.asarray(results[ids[q]]).reshape(-1, 2)

    if params.raw_target is not None:
        # the pump is played as a continuous tone: the raw traces can not be swept
        on = (
            params.raw_pump_power
            if params.raw_pump_power is not None
            else params.pump_power[:1]
        )
        data.raw_states = [
            (a, p) for a in (0.0, params.raw_amplitude) for p in [None, *on]
        ]
        for amplitude, power in data.raw_states:
            seq, ids = sequence(amplitude, only=params.raw_target)
            updates = pump(power, continuous=True)
            traces = []
            for _ in range(params.raw_traces):
                results = platform.execute(
                    [seq],
                    nshots=1,
                    relaxation_time=params.relaxation_time,
                    acquisition_type=AcquisitionType.RAW,
                    averaging_mode=AveragingMode.CYCLIC,
                    updates=[probe_updates, updates],
                )
                traces.append(
                    np.asarray(results[ids[params.raw_target]]).reshape(-1, 2).tolist()
                )
            data.raw.append(traces)
    return data


@dataclass
class TwpaNoiseResults(Results):
    labels: list[str] = field(default_factory=list)
    """Labels of the states."""
    power_gain: dict[QubitId, list[float]] = field(default_factory=dict)
    """Power of the probe [dB], net of the noise, relative to the pump off."""
    coherent_gain: dict[QubitId, list[float]] = field(default_factory=dict)
    """Magnitude of the averaged shots [dB], relative to the pump off.

    It is the gain measured by :mod:`.frequency_offset`, before its power
    normalization of the reference.
    """
    coherence: dict[QubitId, list[float]] = field(default_factory=dict)
    """Coherent fraction: magnitude of the averaged shots over their root mean square."""
    snr: dict[QubitId, list[float]] = field(default_factory=dict)
    """SNR [dB] of the single shots: magnitude of their average over their spread."""
    noise_rise: dict[QubitId, list[float]] = field(default_factory=dict)
    """Power of the shots [dB] with the probe off, relative to the pump off."""
    phase_coherence: dict[QubitId, list[float]] = field(default_factory=dict)
    """Mean resultant length of the phases of the shots.

    Unlike the coherent fraction, it only drops for a random phase, not for a spread
    magnitude: about 0 for a random phase, 1 for a single phase.
    """
    blocked: dict[QubitId, list[float]] = field(default_factory=dict)
    """Fraction of blocked shots, below :data:`BLOCKED_LEVEL` of the transmitting level.

    The transmitting level is the one of the pump-off shots of the same probe amplitude.
    """
    contrast: dict[QubitId, list[float]] = field(default_factory=dict)
    """Ratio [dB] of the 10% and 90% magnitude quantiles of the shots."""

    def __contains__(self, key: QubitId) -> bool:
        return key in self.snr


def _fit(data: TwpaNoiseData) -> TwpaNoiseResults:
    """Reduce the single shots of each state to their figures of merit.

    The figures relative to the pump off compare states of the same probe amplitude.
    States of a different amplitude, or missing their reference, are ``NaN``.
    """
    index = {tuple(state): i for i, state in enumerate(map(tuple, data.states))}
    results = TwpaNoiseResults(labels=[_label(s) for s in data.states])
    for q in data.targets:
        mean, power = {}, {}
        for state, i in index.items():
            shots = data.shots(q, i)
            mean[state], power[state] = abs(shots.mean()), np.mean(np.abs(shots) ** 2)
        # the noise is not subtracted, if not measured
        noise = {p: power.get((0.0, p), 0.0) for _, p in index}
        for name in (
            "power_gain",
            "coherent_gain",
            "coherence",
            "snr",
            "noise_rise",
            "phase_coherence",
            "blocked",
            "contrast",
        ):
            getattr(results, name)[q] = []
        levels = {
            a: np.quantile(np.abs(data.shots(q, i)), TRANSMITTING_QUANTILE)
            for (a, p), i in index.items()
            if p is None
        }
        for (amplitude, pump), i in index.items():
            off = (amplitude, None)
            probe = power[amplitude, pump] - noise[pump]
            probe_off = power.get(off, np.nan) - noise[None]
            is_probe = amplitude != 0
            spread = np.sqrt(
                max(power[amplitude, pump] - mean[amplitude, pump] ** 2, 0)
            )
            results.power_gain[q].append(
                float(10 * np.log10(probe / probe_off))
                if is_probe and probe > 0 and probe_off > 0
                else np.nan
            )
            results.coherent_gain[q].append(
                float(20 * np.log10(mean[amplitude, pump] / mean[off]))
                if is_probe and off in mean
                else np.nan
            )
            results.coherence[q].append(
                float(mean[amplitude, pump] / np.sqrt(power[amplitude, pump]))
            )
            results.snr[q].append(
                float(20 * np.log10(mean[amplitude, pump] / spread))
                if spread > 0
                else np.nan
            )
            results.noise_rise[q].append(
                float(10 * np.log10(noise[pump] / noise[None]))
                if not is_probe and noise[None] > 0
                else np.nan
            )
            shots = data.shots(q, i)
            radii = np.abs(shots)
            units = shots[radii > 0] / radii[radii > 0]
            results.phase_coherence[q].append(float(np.abs(units.mean())))
            level = levels.get(amplitude)
            results.blocked[q].append(
                float(np.mean(radii < BLOCKED_LEVEL * level))
                if is_probe and level
                else np.nan
            )
            low, high = np.quantile(radii, [0.1, 0.9])
            results.contrast[q].append(
                float(20 * np.log10(low / high)) if low > 0 else np.nan
            )
    return results


COLUMNS = {
    "power_gain": "Power gain [dB]",
    "coherent_gain": "Coherent gain [dB]",
    "coherence": "Coherent fraction",
    "snr": "SNR [dB]",
    "noise_rise": "Noise rise [dB]",
    "phase_coherence": "Phase coherence",
    "blocked": "Blocked fraction",
    "contrast": "Radial contrast q10/q90 [dB]",
}
"""Columns of the report table, from the results."""


def _shots_figure(data: TwpaNoiseData, target: QubitId) -> go.Figure:
    """Single shots of `target` in each state with the probe on."""
    states = [i for i, (a, _) in enumerate(data.states) if a != 0]
    cols = min(len(states), 5)
    rows = -(-len(states) // cols)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[_label(data.states[i]) for i in states],
        x_title="I [a.u.]",
        y_title="Q [a.u.]",
    )
    for k, i in enumerate(states):
        shots = data.shots(target, i)
        fig.add_trace(
            go.Scattergl(
                x=shots.real, y=shots.imag, mode="markers", marker={"size": 2}
            ),
            row=k // cols + 1,
            col=k % cols + 1,
        )
    fig.update_layout(showlegend=False, height=260 * rows + 80)
    return fig


def _raw_figure(data: TwpaNoiseData) -> go.Figure:
    """Power spectra of the raw traces, averaged over the traces of each state."""
    fig = go.Figure()
    for state, traces in zip(data.raw_states, data.raw):
        x = np.array(traces)
        signal = (x[..., 0] + 1j * x[..., 1]) * np.hanning(x.shape[1])
        spectrum = np.mean(np.abs(np.fft.fftshift(np.fft.fft(signal), axes=1)) ** 2, 0)
        frequencies = np.fft.fftshift(np.fft.fftfreq(x.shape[1], 1e-9)) / 1e6
        peak = np.abs(x).max()
        fig.add_trace(
            go.Scatter(
                x=frequencies,
                y=10 * np.log10(spectrum),
                name=f"{_label(tuple(state))} (peak {peak:.3f} of full scale)",
            )
        )
    fig.update_layout(
        xaxis_title="Intermediate frequency [MHz]",
        yaxis_title="Power [dB, a.u.]",
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def _probe_frequency(data: TwpaNoiseData) -> float:
    """Frequency [Hz] of the probe in the raw traces, the peak of their spectrum.

    It is located on the probe-on traces, rather than assumed from the configured
    intermediate frequency, since the frequency of the raw path of the controller may
    differ from the demodulated one.
    """
    traces = np.concatenate(
        [np.array(t) for (a, _), t in zip(data.raw_states, data.raw) if a != 0]
    )
    signal = traces[..., 0] + 1j * traces[..., 1]
    spectrum = np.mean(np.abs(np.fft.fft(signal, axis=1)) ** 2, 0)
    return float(np.fft.fftfreq(signal.shape[1], 1e-9)[np.argmax(spectrum)])


def _traces_figure(data: TwpaNoiseData) -> go.Figure:
    """Time-resolved single shots: raw traces demodulated in slices.

    Each trace is a single shot. Magnitudes are relative to the transmitting level of
    the pump-off traces, the 90% quantile of their slices. They show blocked shots,
    switching ones and transients, while a phase drifting within a shot would reveal a
    frequency offset of the transmitted probe.
    """
    frequency = _probe_frequency(data)
    states = [k for k, (a, _) in enumerate(data.raw_states) if a != 0]
    fig = make_subplots(
        rows=2,
        cols=len(states),
        shared_xaxes=True,
        subplot_titles=[_label(tuple(data.raw_states[k])) for k in states],
        vertical_spacing=0.08,
    )
    sliced = {}
    for k in states:
        x = np.array(data.raw[k])
        signal = (x[..., 0] + 1j * x[..., 1]) * np.exp(
            -2j * np.pi * frequency * np.arange(x.shape[1]) * 1e-9
        )
        n = signal.shape[1] // TRACE_SLICE
        sliced[k] = signal[:, : n * TRACE_SLICE].reshape(len(signal), n, -1).mean(-1)
    off = [k for k in states if data.raw_states[k][1] is None]
    level = np.quantile(np.abs(sliced[off[0] if off else states[0]]), 0.9)
    for col, k in enumerate(states, start=1):
        times = (np.arange(sliced[k].shape[1]) + 0.5) * TRACE_SLICE * 1e-3
        for trace in sliced[k]:
            fig.add_trace(
                go.Scattergl(
                    x=times, y=np.abs(trace) / level, mode="lines", line={"width": 1}
                ),
                row=1,
                col=col,
            )
            fig.add_trace(
                go.Scattergl(
                    x=times,
                    y=np.degrees(np.angle(trace)),
                    mode="markers",
                    marker={"size": 2},
                ),
                row=2,
                col=col,
            )
    fig.update_yaxes(title_text="Magnitude / transmitting level", row=1, col=1)
    fig.update_yaxes(title_text="Phase [deg]", row=2, col=1)
    fig.update_xaxes(title_text="Time [µs]", row=2)
    fig.update_layout(
        showlegend=False,
        height=600,
        title=f"Raw traces demodulated at {frequency / 1e6:.2f} MHz, in {TRACE_SLICE} ns slices",
    )
    return fig


def _plot(data: TwpaNoiseData, fit: TwpaNoiseResults | None, target: QubitId):
    """Single shots, raw spectra, and the figures of merit of each state.

    The table reports the average across the targets, the shots the first of them.
    """
    if target != data.targets[0]:
        return [], ""
    figures = [_shots_figure(data, target)]
    if data.raw:
        figures.append(_raw_figure(data))
        if any(a != 0 for a, _ in data.raw_states):
            figures.append(_traces_figure(data))
    if fit is None:
        return figures, ""
    table = {"State": fit.labels} | {
        label: [
            "-" if np.isnan(v) else f"{v:.2f}"
            for v in np.mean([getattr(fit, name)[q] for q in data.targets], axis=0)
        ]
        for name, label in COLUMNS.items()
    }
    return figures, table_html(table)


twpa_noise = Protocol(_acquisition, _fit, _plot)
"""Single shots diagnostic of the readout with the TWPA pump off and on."""
