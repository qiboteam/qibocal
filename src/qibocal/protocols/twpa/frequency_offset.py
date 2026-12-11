"""Protocol to sweep TWPA signal control parameters (frequency and offset) using sweepers."""

from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Literal, cast, get_args

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    Acquisition,
    AcquisitionType,
    AveragingMode,
    ChannelId,
    IqConfig,
    OscillatorConfig,
    Parameter,
    Pulse,
    PulseId,
    PulseSequence,
    Readout,
    Rectangular,
    Sweeper,
)
from scipy.constants import nano
from scipy.ndimage import minimum_filter

from ...auto.operation import Data, Parameters, Protocol, QubitId, Results
from ...calibration.platform import CalibrationPlatform
from ...result import magnitude
from ..utils import (
    RangeLike,
    readout_frequency,
    table_dict,
    table_html,
    to_range,
)

PUMP_OFF_POWER = -60.0
"""Pump power [dB] of the TWPA-off reference.

Low enough to leave the TWPA unpumped, while within the range of both standalone
oscillators and controllers' ports, in the instruments it has been tuned on. It can
be overridden through :attr:`TwpaFrequencyOffsetParameters.off_power`.
"""


@dataclass
class TwpaFrequencyOffsetParameters(Parameters):
    amplitude: RangeLike
    """Range of amplitude (offset) values for TWPA sweep."""
    frequency: RangeLike
    """Range of TWPA frequency values for sweep."""
    probes: list[float] | None = None
    """List of probe frequencies to evaluate (Hz).

    If omitted, a single acquisition run is performed where each target is probed
    exclusively at its own calibrated readout frequency.
    """
    probe_duration: float = 4e3
    """Probe wave duration."""
    probe_amplitude: float | None = None
    """Probe wave amplitude.

    By default, the amplitude of the calibrated readout of each target: a stronger
    probe may saturate the readout chain, especially when multiplexed.
    """
    off_power: float = PUMP_OFF_POWER
    """Pump power [dB] of the TWPA-off reference.

    To be adjusted for instruments supporting different power ranges than the ones
    :data:`PUMP_OFF_POWER` has been tuned on. It should be low enough to leave the TWPA unpumped, and to suppress the
    LO leakage.
    """
    reference_nshots: int = 2000
    """Number of shots of the TWPA-off reference.

    The reference is a single point per probe, thus its shots have little impact on
    the runtime, while its unamplified signal is weak. Its fluctuations would shift
    the whole gain landscape, hence it is acquired with more shots than the scan.
    """


GainObjective = Literal["minimum", "average"]
"""Aggregation of the probes' gains optimized by the fit.

- ``minimum``: the minimum gain across the probes, i.e. the gain of the worst probe.
- ``average``: the ratio of the probe-averaged magnitudes, with and without pump,
  dominated by the probes with the largest signal.
"""


@dataclass
class TwpaFrequencyOffsetFitParameters:
    """Fit parameters of the TWPA operating point selection."""

    neighbourhood: int = 1
    """Half-width of the neighbourhood of each grid point, in grid steps.

    The operating point maximizes the minimum gain over the neighbourhood, such that
    it lies within the gain plateau, away from the over-pumping region, where small
    drifts of the pump cause large gain losses. ``0`` selects the plain maximum.
    """
    objective: GainObjective = "minimum"
    """Gain optimized across the probes, cf. :data:`GainObjective`.

    With a single probe, the two coincide.
    """

    def __post_init__(self):
        if self.objective not in get_args(GainObjective):
            raise ValueError(
                f"Unknown gain objective '{self.objective}', expected one of "
                f"{get_args(GainObjective)}."
            )


@dataclass
class TwpaFrequencyOffsetResults(Results):
    frequency: dict[QubitId, float]
    """Pump frequency [Hz]."""
    offset: dict[QubitId, float]
    """Pump offset [a.u.]."""
    gain: dict[QubitId, float]
    """TWPA gain [dB], aggregated across the probes as optimized by the fit."""
    power: dict[QubitId, float] = field(default_factory=dict)
    """Pump power [dB], corresponding to the optimal offset."""
    candidate: dict[QubitId, bool] = field(default_factory=dict)
    """Whether the point is only a candidate, rather than the result.

    It is a candidate when its neighbourhood reaches the edge of the scanned ranges,
    thus the optimum may lie outside of them. Candidates are reported, but not applied.
    """
    neighbourhood: int = 0
    """Neighbourhood of the selection.

    As in :class:`TwpaFrequencyOffsetFitParameters`.
    """
    objective: GainObjective = "average"
    """Gain optimized by the fit, cf. :attr:`TwpaFrequencyOffsetFitParameters.objective`.

    The default is the one of the results of previous versions.
    """

    def __contains__(self, key: QubitId) -> bool:
        """Whether the fit produced a point for `key`.

        Overwritten since `candidate` is missing in results of previous versions.
        """
        return all(
            key in getattr(self, f.name)
            for f in fields(self)
            if isinstance(getattr(self, f.name), dict) and f.name != "candidate"
        )

    def is_candidate(self, qubit: QubitId) -> bool:
        """Whether the point of `qubit` is only a candidate."""
        return self.candidate.get(qubit, False)


@dataclass
class TwpaFrequencyOffsetData(Data):
    data: dict[QubitId, npt.NDArray] = field(default_factory=dict)
    """Raw data acquired."""
    frequency: dict[QubitId, list[float]] = field(default_factory=dict)
    """List with twpa frequency values swept."""
    offset: dict[QubitId, list[float]] = field(default_factory=dict)
    """List with twpa offset values swept."""
    reference_value: dict[QubitId, list[list[float]]] = field(default_factory=dict)
    """Reference values with TWPA off for each probe frequency.

    Reference measurements are I/Q points themselves, as the acquired data, averaged
    over the shots.
    """
    reference_power: dict[QubitId, list[float]] = field(default_factory=dict)
    """Power of the single shots with TWPA off, :math:`\\langle |IQ|^2 \\rangle`, for each
    probe frequency.

    When the pump-off readout is not phase coherent across the shots, the magnitude of
    their average underestimates the signal, and it fluctuates widely, while their power
    does not. Missing in data of previous versions, which are normalized by
    :attr:`reference_value`.
    """
    probes: list[float] | None = None
    """List of probe frequencies evaluated.

    ``None`` if native readout frequencies were used.
    """
    power: dict[QubitId, float] = field(default_factory=dict)
    """Configured base pump power [dB] for each target."""
    pump: dict[QubitId, str] = field(default_factory=dict)
    """TWPA pump channel amplifying the readout of each target.

    Missing in data of previous versions, whose targets are then treated as
    amplified by distinct pumps.
    """

    def group(self, qubit: QubitId) -> list[QubitId]:
        """Targets amplified by the same pump as `qubit`, in acquisition order.

        Their probes are all amplified by the same pump working point, thus the gain
        is aggregated over all of them, and a single point is selected for the pump.
        """
        pump = self.pump.get(qubit)
        if pump is None:
            return [qubit]
        return [q for q in self.qubits if self.pump.get(q) == pump]

    def group_probes(self, qubit: QubitId) -> list[tuple[QubitId, int]]:
        """Probes amplified by the pump of `qubit`, as ``(target, probe index)``.

        They are ordered as the last axis of :meth:`probe_gain`.
        """
        return [
            (q, p)
            for q in self.group(qubit)
            for p in range(self.reference_value_array(q).shape[0])
        ]

    def _group_magnitudes(self, qubit: QubitId) -> tuple[npt.NDArray, npt.NDArray]:
        """Pump on and off magnitudes of all the probes on the pump of `qubit`.

        The shapes are ``(noffsets, nfrequencies, nprobes)`` and ``(nprobes,)``.
        """
        group = self.group(qubit)
        signal = np.concatenate([magnitude(self[q]) for q in group], axis=2)
        reference = np.concatenate([self.reference_magnitude(q) for q in group])
        return signal, reference

    def reference_magnitude(self, qubit: QubitId) -> npt.NDArray:
        """Magnitude of the TWPA-off signal of each probe of `qubit`.

        It is the root mean square of the single shots, if available, which the
        averaged pumped signal equals when it is phase coherent across the shots.
        """
        if qubit in self.reference_power:
            return np.sqrt(np.array(self.reference_power[qubit]))
        return magnitude(self.reference_value_array(qubit))

    def reference_coherence(self, qubit: QubitId) -> npt.NDArray | None:
        """Coherent fraction of the TWPA-off signal of each probe of `qubit`.

        The magnitude of the averaged shots over their root mean square: ``1`` for a
        stable signal, ``0`` for a signal of random phase. ``None`` for data of previous
        versions.
        """
        if qubit not in self.reference_power:
            return None
        return magnitude(self.reference_value_array(qubit)) / self.reference_magnitude(
            qubit
        )

    def reference_value_array(self, qubit: QubitId) -> npt.NDArray:
        """Return reference value as a numpy array.

        The shape is ``(nprobes, 2)``, with ``nprobes`` the number of probes used, and 2
        for the I/Q measurements.
        """
        return np.array(self.reference_value[qubit]).reshape(-1, 2)

    def averaged_gain(self, qubit: QubitId) -> npt.NDArray:
        """Ratio of the probe-averaged magnitudes [dB], with and without pump.

        The average runs over all the probes amplified by the pump of `qubit`, cf.
        :meth:`group_probes`.
        """
        signal, reference = self._group_magnitudes(qubit)
        reference = np.mean(reference)
        if not np.isfinite(reference) or np.isclose(reference, 0):
            raise ValueError(
                f"TWPA-off reference magnitude for qubit {qubit} must be finite "
                "and nonzero."
            )
        return 20 * np.log10(np.mean(signal, axis=2) / reference)

    def probe_gain(self, qubit: QubitId) -> npt.NDArray:
        """TWPA gain [dB] of each probe, with respect to its own reference.

        Unlike :meth:`averaged_gain`, it is not dominated by the probes with the
        largest signal. The probes are all the ones amplified by the pump of `qubit`,
        i.e. those of all the targets sharing it, as listed by :meth:`group_probes`.
        The shape is ``(noffsets, nfrequencies, nprobes)``.
        """
        signal, reference = self._group_magnitudes(qubit)
        if not np.all(np.isfinite(reference)) or np.any(np.isclose(reference, 0)):
            raise ValueError(
                f"TWPA-off reference magnitude for qubit {qubit} must be finite "
                "and nonzero, for every probe."
            )
        return 20 * np.log10(signal / reference)

    def gain(self, qubit: QubitId, objective: GainObjective) -> npt.NDArray:
        """TWPA gain [dB] map, aggregated across the probes as in `objective`."""
        if objective == "minimum":
            return np.min(self.probe_gain(qubit), axis=2)
        return self.averaged_gain(qubit)


Sweep = Callable[
    [CalibrationPlatform, PulseSequence, list[list[Sweeper]], dict],
    dict[PulseId, npt.NDArray],
]
"""Execution of the pump sweep, for a given probe configuration.

It receives the platform, the sequence, the offset and frequency sweepers, and the
probe updates. It returns, for each acquisition, an array of shape
``(noffsets, nfrequencies, ncomponents)``, whose first two components are the averaged
I/Q, as :func:`_averaged_sweep`.
"""


def _averaged_sweep(params: TwpaFrequencyOffsetParameters) -> Sweep:
    """Pump sweep averaged on the controller."""

    def sweep(platform, sequence, sweepers, probe_updates):
        return platform.execute(
            [sequence],
            sweepers,
            nshots=params.nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.INTEGRATION,
            averaging_mode=AveragingMode.CYCLIC,
            updates=[probe_updates],
        )

    return sweep


def _acquisition(
    params: TwpaFrequencyOffsetParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> TwpaFrequencyOffsetData:
    """Acquire reference scan and 2D gain landscape, for each probe.

    Cf. :func:`_acquire`.
    """
    data, _, _ = _acquire(params, platform, targets, _averaged_sweep(params))
    return data


def _acquire(
    params: TwpaFrequencyOffsetParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
    sweep: Sweep,
) -> tuple[
    TwpaFrequencyOffsetData, dict[QubitId, npt.NDArray], dict[QubitId, npt.NDArray]
]:
    """Acquire reference scan and 2D gain landscape, for each probe.

    First perform a scan over the readout probe with the TWPA off, then sweep the
    TWPA amplitude (offset) and frequency concurrently using a 2D sweeper.

    Besides the data, it returns for each target the components of the sweep past the
    averaged I/Q, of shape ``(noffsets, nfrequencies, nprobes, ncomponents - 2)``, and
    the single shots of the reference, of shape ``(nprobes, nshots, 2)``.

    Note on the probe frequencies handling:
    The TWPA gain oscillates quite fast in the probe frequency. Instead of obtaining
    the best gain on average across an arbitrary continuous frequency range, we optimize
    specifically for the frequencies of the expected readout resonators.
    When `params.probes` is omitted (None), the protocol performs a single acquisition run
    where each target qubit is updated and probed exclusively at its own calibrated
    readout frequency.
    When `params.probes` is provided as a discrete list of frequencies, the protocol
    iterates over each probe frequency in software, applying it to all targets across
    successive runs. Because not all control electronics support sweeping an arbitrary
    on-board list of values, this multi-probe evaluation is implemented as a software loop.
    The primary speed-up is achieved through the on-board 2D hardware sweep over
    the TWPA pump signal parameters (amplitude and frequency).
    """
    acquisition: dict[QubitId, ChannelId] = {}
    for q in targets:
        acq = platform.qubits[q].acquisition
        if acq is None:
            raise ValueError(f"Acquisition channel for qubit {q} not defined.")
        acquisition[q] = acq

    # The sequence is purely made by simultaneous rectangular readouts, whose duration
    # and amplitude are given as inputs
    readouts = {
        q: Readout(
            probe=Pulse(
                amplitude=(
                    params.probe_amplitude
                    if params.probe_amplitude is not None
                    else platform.natives.single_qubit[q].MZ()[0][1].probe.amplitude
                ),
                duration=params.probe_duration,
                envelope=Rectangular(),
            ),
            acquisition=Acquisition(duration=params.probe_duration),
        )
        for q in targets
    }
    sequence = PulseSequence([(acquisition[q], readouts[q]) for q in targets])
    acquisition_handles = {q: readouts[q].acquisition.id for q in targets}

    twpa_channels = {}
    twpa_configs = {}
    twpa_powers = {}
    for qubit in targets:
        pump = platform.channels[platform.qubits[qubit].acquisition].twpa_pump
        if pump is None:
            raise ValueError(
                f"Qubit {qubit} does not have a TWPA pump channel configured."
            )
        twpa_channels[qubit] = pump
        twpa_configs[qubit] = cast(OscillatorConfig | IqConfig, platform.config(pump))
        twpa_powers[qubit] = _pump_power(platform, pump)

    # Deduplicate TWPA channels preserving association to a target qubit
    unique_twpa_channels: dict[str, QubitId] = {}
    for q in targets:
        ch = twpa_channels[q]
        if ch not in unique_twpa_channels:
            unique_twpa_channels[ch] = q

    # Probe configurations to evaluate
    if params.probes is not None:
        probe_updates_list = [
            {platform.qubits[q].probe: {"frequency": probe} for q in targets}
            for probe in params.probes
        ]
    else:
        probe_updates_list = [
            {
                platform.qubits[q].probe: {"frequency": readout_frequency(q, platform)}
                for q in targets
            }
        ]

    # TWPA frequency ranges
    freq_ranges = {
        q: to_range(params.frequency, center=twpa_configs[q].frequency) for q in targets
    }

    # TWPA amplitude (offset) range (linear sweep)
    offset_range = to_range(params.amplitude)

    # Build 2D sweepers over TWPA pump parameters.
    # Use Sweeper-generated values to ensure consistency with backend semantics.
    freq_sweeps = [
        Sweeper(
            parameter=Parameter.frequency,
            range=freq_ranges[q],
            channels=[ch],
        )
        for ch, q in unique_twpa_channels.items()
    ]
    offset_sweeps = [
        Sweeper(
            parameter=Parameter.offset,
            range=offset_range,
            channels=[ch],
        )
        for ch in unique_twpa_channels
    ]
    offset_values = offset_sweeps[0].values
    if np.any(np.abs(offset_values) > 1.0):
        raise ValueError("TWPA amplitude values must be between -1 and 1.")

    # Reference value acquisition (TWPA off)
    reference_data: dict[QubitId, list[list[float]]] = {q: [] for q in targets}
    reference_power: dict[QubitId, list[float]] = {q: [] for q in targets}
    raw_data: dict[QubitId, list[npt.NDArray]] = {q: [] for q in targets}
    reference_shots: dict[QubitId, list[npt.NDArray]] = {q: [] for q in targets}

    # 1. Reference measurements with TWPA off
    # The pump is turned off by lowering its power, which also suppresses the LO
    # leakage, unlike a null offset.
    off_updates = {
        _power_config(platform, ch): {"power": params.off_power}
        for ch in unique_twpa_channels
    }
    # The single shots are acquired, to measure their power as well as their average
    for probe_updates in probe_updates_list:
        ref_results = platform.execute(
            [sequence],
            nshots=params.reference_nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.INTEGRATION,
            averaging_mode=AveragingMode.SINGLESHOT,
            updates=[probe_updates, off_updates],
        )
        for qubit in targets:
            shots = np.asarray(ref_results[acquisition_handles[qubit]]).reshape(-1, 2)
            reference_data[qubit].append(shots.mean(axis=0).tolist())
            reference_power[qubit].append(float(np.mean(np.sum(shots**2, axis=1))))
            reference_shots[qubit].append(shots)

    # 2. 2D TWPA sweeps (amplitude and frequency)
    for probe_updates in probe_updates_list:
        results = sweep(platform, sequence, [offset_sweeps, freq_sweeps], probe_updates)
        for qubit in targets:
            raw_data[qubit].append(np.asarray(results[acquisition_handles[qubit]]))

    data = TwpaFrequencyOffsetData(
        offset={q: offset_values.tolist() for q in targets},
        frequency={q: np.arange(*freq_ranges[q]).tolist() for q in targets},
        reference_value=reference_data,
        reference_power=reference_power,
        probes=params.probes,
        power=twpa_powers,
        pump=twpa_channels,
    )
    extra = {}
    for qubit in targets:
        stacked = np.stack(raw_data[qubit], axis=2)
        data.data[qubit] = stacked[..., :2]
        extra[qubit] = stacked[..., 2:]

    return data, extra, {q: np.stack(reference_shots[q]) for q in targets}


def _power_config(platform: CalibrationPlatform, pump: ChannelId) -> str:
    """Configuration holding the pump power.

    The pump is either a standalone oscillator, whose configuration holds the power,
    or an IQ channel of a controller, whose power is set by its LO.
    """
    if isinstance(platform.config(pump), OscillatorConfig):
        return pump
    return _pump_lo(platform, pump)


def _pump_power(platform: CalibrationPlatform, pump: ChannelId) -> float:
    """Configured pump power."""
    return cast(OscillatorConfig, platform.config(_power_config(platform, pump))).power


def _pump_lo(platform: CalibrationPlatform, pump: ChannelId) -> str:
    """LO of an IQ pump channel, holding its power."""
    if pump not in platform.channels:
        raise ValueError(f"TWPA pump channel {pump} not found in the platform.")
    lo = getattr(platform.channels[pump], "lo", None)
    if lo is None:
        raise ValueError(f"TWPA pump channel {pump} has no LO, holding its power.")
    return lo


def _edges(gain: npt.NDArray, i: int, j: int, neighbourhood: int = 0) -> list[str]:
    """Swept ranges whose edge is reached by the neighbourhood of `(i, j)`.

    Ranges with a single value are not swept, thus they have no edge.
    """
    edges = []
    for name, index, size in (
        ("amplitude", i, gain.shape[0]),
        ("frequency", j, gain.shape[1]),
    ):
        if size > 1 and (
            index - neighbourhood <= 0 or index + neighbourhood >= size - 1
        ):
            edges.append(name)
    return edges


def _select(gain: npt.NDArray, neighbourhood: int) -> tuple[int, int, bool]:
    """Select the operating point on the gain grid.

    The point maximizes the minimum gain over its neighbourhood. Since a single grid
    point may be the minimum of several overlapping neighbourhoods, ties are broken by
    the gain of the point itself.

    Only neighbourhoods fully contained in the scanned ranges are considered: those
    crossing the edge would be scored on fewer points, whose minimum is biased upwards
    by the noise, thus they would be favoured on a flat plateau. If the neighbourhood of
    the selected point reaches the edge of the scanned ranges, the optimum may lie
    outside of them, and the point is returned as a candidate.

    Ranges with a single value are not swept, thus the neighbourhood does not extend
    along them. Swept ranges too short to contain a full neighbourhood are instead
    padded with their edge values, and their points are always candidates.

    Returns:
        The amplitude and frequency indices, and whether the point is a candidate.
    """
    window = 2 * neighbourhood + 1
    smoothed = minimum_filter(
        gain,
        size=[window if size > 1 else 1 for size in gain.shape],
        mode=["constant" if size >= window else "nearest" for size in gain.shape],
        cval=-np.inf,
    )
    best = np.where(smoothed == smoothed.max(), gain, -np.inf)
    i, j = (int(index) for index in np.unravel_index(np.argmax(best), gain.shape))
    return i, j, bool(_edges(gain, i, j, neighbourhood))


def _select_points(
    data: TwpaFrequencyOffsetData,
    objective: Callable[[QubitId], npt.NDArray],
    neighbourhood: int,
) -> dict[str, dict]:
    """Select the operating point of each pump, maximizing its `objective` map.

    The point is selected as in :func:`_select`, once for all the targets sharing a
    pump. A null offset leaves the pump off, thus it is no operating point.

    Returns:
        The ``frequency``, ``offset``, ``gain`` (the objective at the point), ``power``
        and ``candidate`` of each target.
    """
    points = {k: {} for k in ("frequency", "offset", "gain", "power", "candidate")}
    for qubit in data.qubits:
        if qubit in points["frequency"]:
            # already selected, together with a target sharing its pump
            continue
        values = objective(qubit)
        unpumped = np.array(data.offset[qubit])[:, None] == 0
        i, j, is_candidate = _select(np.where(unpumped, -np.inf, values), neighbourhood)
        for q in data.group(qubit):
            points["candidate"][q] = is_candidate or bool(unpumped[i, 0])
            points["frequency"][q] = data.frequency[q][j]
            points["offset"][q] = data.offset[q][i]
            points["gain"][q] = values[i, j]
            points["power"][q] = data.power.get(q, 0.0) + 20 * np.log10(
                abs(points["offset"][q])
            )
    return points


def _fit(
    data: TwpaFrequencyOffsetData,
    fitpars: TwpaFrequencyOffsetFitParameters | None = None,
) -> TwpaFrequencyOffsetResults:
    """Select a robust operating point, within the gain plateau.

    After aggregating the gain across the evaluated probes, as in the `objective` fit
    parameter (by default, their minimum), select the TWPA frequency and offset as in
    :func:`_select`. The maximum gain may be just below the over-pumping region, where
    the gain drops sharply, and small drifts of the pump cause large gain losses:
    maximizing the gain over a neighbourhood trades a fraction of the gain for
    stability.

    Targets sharing a pump are amplified by the same working point: the gain is
    aggregated over all their probes, and the same point is selected for all of them.
    """
    fitpars = TwpaFrequencyOffsetFitParameters() if fitpars is None else fitpars
    points = _select_points(
        data, lambda q: data.gain(q, fitpars.objective), fitpars.neighbourhood
    )
    return TwpaFrequencyOffsetResults(
        **points,
        neighbourhood=fitpars.neighbourhood,
        objective=fitpars.objective,
    )


OBJECTIVE_LABELS = {
    "minimum": "Minimum TWPA Gain across probes [dB]",
    "average": "Average TWPA Gain [dB]",
}
"""Labels of the gain maps aggregated across the probes."""


def _probe_labels(data: TwpaFrequencyOffsetData, target: QubitId) -> list[str]:
    """Labels of the probes amplified by the pump of `target`.

    With several targets on the pump, they are prefixed by the target.
    """
    probes = data.group_probes(target)
    if data.probes is None:
        return [f"Qubit {q} readout" for q, _ in probes]
    prefix = len(data.group(target)) > 1
    return [
        (f"Qubit {q} " if prefix else "") + f"Probe {data.probes[p] * nano:.4f} GHz"
        for q, p in probes
    ]


MIN_REFERENCE_COHERENCE = 0.9
"""Smallest coherent fraction of the pump-off readout, cf.
:meth:`TwpaFrequencyOffsetData.reference_coherence`, for which the gain is reported as
the amplification.

A pump-off readout of random phase across the shots, at constant power, is not a
property of a phase-insensitive amplifier, but of the setup: the pump may then increase
the coherence of the readout, rather than its power, and the gain measures the former.
"""

POWER_AXIS_WIDTH = 70
"""Width [px] of the pump power axis, ticks and title, on the right of the heatmap."""


def _colorbar(title: str, xpad: int = 10) -> dict:
    """Colorbar of a gain map, as narrow as possible.

    The title runs vertically along the bar, instead of on top of it, where its length
    would reserve a wide margin, shrinking the heatmap. The bar is placed `xpad` pixels
    past the plot area, independently of the figure width.
    """
    return {
        "title": {"text": title, "side": "right"},
        "x": 1,
        "xref": "paper",
        "xanchor": "left",
        "xpad": xpad,
        "thickness": 20,
    }


def _gain_figure(
    data: TwpaFrequencyOffsetData,
    fit: TwpaFrequencyOffsetResults | None,
    target: QubitId,
    gain: npt.NDArray,
    title: str,
    colorscale: str = "inferno",
) -> go.Figure:
    """Heatmap of a gain map, with the points of maximum gain and of the fit.

    `colorscale` is a Plotly one, e.g. a cyclic one for phases.

    To relate the dimensionless amplitude offset to the effective pump power
    in dB, a secondary vertical axis is rendered on the right edge. Its tick positions
    and labels are generated dynamically from the platform pump power and the logarithmic
    offset scaling. Because Plotly requires an associated trace to render secondary layout
    axes, an invisible dummy scatter trace is attached to this secondary scale.
    """
    fig = go.Figure()
    base_power = data.power.get(target, 0.0)

    offsets = np.array(data.offset[target])
    frequencies = np.array(data.frequency[target]) * nano
    valid_mask = np.abs(offsets) > 1e-12
    tickvals = offsets[valid_mask]
    if len(tickvals) > 8:
        indices = np.linspace(0, len(tickvals) - 1, 8, dtype=int)
        tickvals = tickvals[indices]
    powers = base_power + 20 * np.log10(np.abs(tickvals))
    ticktext = [f"{np.round(power, 1)}" for power in powers]

    fig.add_trace(
        go.Heatmap(
            x=frequencies,
            y=data.offset[target],
            z=gain,
            colorscale=colorscale,
            # past the pump power axis, on its right
            colorbar=_colorbar(title, xpad=POWER_AXIS_WIDTH),
        ),
    )
    # Invisible trace required for Plotly to render the secondary y-axis (yaxis2).
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"size": 0, "opacity": 0},
            hoverinfo="skip",
            showlegend=False,
            yaxis="y2",
        )
    )
    i, j = np.unravel_index(np.argmax(gain), gain.shape)
    fig.add_trace(
        go.Scatter(
            x=[frequencies[j]],
            y=[offsets[i]],
            mode="markers",
            marker={
                "size": 12,
                "color": "deepskyblue",
                "symbol": "diamond-open",
                "line": {"width": 2},
            },
            name="Maximum Gain",
            showlegend=True,
        )
    )
    if fit is not None and target in fit:
        candidate = fit.is_candidate(target)
        fig.add_trace(
            go.Scatter(
                x=[fit.frequency[target] * nano],
                y=[fit.offset[target]],
                mode="markers",
                marker=(
                    {
                        "size": 16,
                        "color": "magenta",
                        "symbol": "circle-x-open",
                        "line": {"width": 2},
                    }
                    if candidate
                    else {"size": 10, "color": "black", "symbol": "cross"}
                ),
                name="Candidate Point (scan edge)" if candidate else "Optimal Point",
                showlegend=True,
            )
        )
    fig.update_xaxes(title_text="Pump Frequency [GHz]")
    fig.update_yaxes(title_text="Pump Amplitude")
    if len(frequencies) > 1:
        df = abs(frequencies[1] - frequencies[0]) / 2
        fig.update_xaxes(range=[np.min(frequencies) - df, np.max(frequencies) + df])
    if len(offsets) > 1:
        doff = abs(offsets[1] - offsets[0]) / 2
        fig.update_yaxes(range=[np.min(offsets) - doff, np.max(offsets) + doff])
    fig.update_layout(
        showlegend=True,
        # above the plot, not to add a further band below the axis title
        legend={"orientation": "h", "x": 0, "y": 1, "yanchor": "bottom"},
        margin={"t": 40, "b": 50},
        yaxis2={
            "title_text": "Pump power [dB]",
            "overlaying": "y",
            "side": "right",
            "matches": "y",
            "tickmode": "array",
            "tickvals": tickvals.tolist(),
            "ticktext": ticktext,
            "showgrid": False,
        },
    )
    return fig


PROBE_COLUMNS = 3
"""Maximum number of columns of the per-probe gain maps."""

PROBE_ROW_HEIGHT = 260
"""Height [px] of each row of the per-probe gain maps, subplot title included."""

PROBE_TITLE_HEIGHT = 25
"""Height [px] reserved to the title of each per-probe gain map."""


def _probes_figure(
    data: TwpaFrequencyOffsetData,
    fit: TwpaFrequencyOffsetResults | None,
    target: QubitId,
    maps: npt.NDArray | None = None,
    title: str = "TWPA Gain [dB]",
) -> go.Figure:
    """Maps of each probe, on a common color scale, with the point of the fit.

    By default, the gain maps, cf. :meth:`TwpaFrequencyOffsetData.probe_gain`.
    """
    gain = data.probe_gain(target) if maps is None else maps
    nprobes = gain.shape[2]
    cols = min(nprobes, PROBE_COLUMNS)
    rows = -(-nprobes // cols)
    margin = {"t": PROBE_TITLE_HEIGHT, "b": 50, "l": 60}
    height = PROBE_ROW_HEIGHT * rows + margin["t"] + margin["b"]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=_probe_labels(data, target),
        x_title="Pump Frequency [GHz]",
        y_title="Pump Amplitude",
        horizontal_spacing=0.015,
        vertical_spacing=PROBE_TITLE_HEIGHT / height,
    )
    frequencies = np.array(data.frequency[target]) * nano
    for p in range(nprobes):
        row, col = p // cols + 1, p % cols + 1
        fig.add_trace(
            go.Heatmap(
                x=frequencies,
                y=data.offset[target],
                z=gain[:, :, p],
                coloraxis="coloraxis",
            ),
            row=row,
            col=col,
        )
        if fit is not None and target in fit:
            fig.add_trace(
                go.Scatter(
                    x=[fit.frequency[target] * nano],
                    y=[fit.offset[target]],
                    mode="markers",
                    marker={"size": 8, "color": "black", "symbol": "cross"},
                    name="Selected Point",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
    fig.update_layout(
        coloraxis={"colorscale": "inferno", "colorbar": _colorbar(title)},
        margin=margin,
        height=height,
    )
    # subplot titles, preceding the axes titles among the annotations
    for subtitle in fig.layout.annotations[:nprobes]:
        subtitle.font.size = 13
    return fig


def _plot(
    data: TwpaFrequencyOffsetData,
    fit: TwpaFrequencyOffsetResults | None,
    target: QubitId,
):
    """Plot the TWPA gain, and report fit results - if any.

    The first figure is the gain map optimized by the fit, with the selected point.
    With several probes, the other aggregated map and the maps of each probe follow,
    since the aggregated maps alone hide how the gain is distributed among the probes.

    Targets sharing a pump share the maps and the fit, thus they are only reported for
    the first of them.
    """
    group = data.group(target)
    if target != group[0]:
        return [], ""

    objective = fit.objective if fit is not None else "minimum"
    objectives = [objective]
    if data.probe_gain(target).shape[2] > 1:
        # with a single probe the aggregated maps coincide
        objectives += [obj for obj in OBJECTIVE_LABELS if obj != objective]
    figures = [
        _gain_figure(data, fit, target, data.gain(target, obj), OBJECTIVE_LABELS[obj])
        for obj in objectives
    ]
    if len(objectives) > 1:
        figures.append(_probes_figure(data, fit, target))

    coherence = [data.reference_coherence(q) for q in group]
    note = ""
    if all(c is not None for c in coherence):
        worst = float(np.min(np.concatenate(coherence)))
        if worst < MIN_REFERENCE_COHERENCE:
            note = (
                f"<p><b>Incoherent pump-off readout</b> (coherent fraction {worst:.2f}):"
                " the gain is not the amplification.</p>"
            )
    if fit is None or target not in fit:
        return figures, note
    if fit.is_candidate(target):
        return figures, note + (
            "<p><b>Fit failed</b>: optimum at the edge of the scan.</p>"
        )
    labels = [
        "Pump Frequency [Hz]",
        "Pump Amplitude",
        "Pump power [dB]",
        OBJECTIVE_LABELS[fit.objective],
    ]
    values = [
        np.round(fit.frequency[target], 4),
        np.round(fit.offset[target], 4),
        np.round(fit.power[target], 4),
        np.round(fit.gain[target], 4),
    ]
    qubits = ", ".join(str(q) for q in group)
    return figures, note + table_html(table_dict(qubits, labels, values))


def _update(
    results: TwpaFrequencyOffsetResults,
    platform: CalibrationPlatform,
    target: QubitId,
):
    """Set the pump to the optimal frequency and power.

    A standalone oscillator pump holds both in its configuration. Instead, an IQ pump
    channel holds the frequency in its own configuration, and the power in its LO.

    The LO frequency is left unchanged, since the scan is performed at fixed LO: moving
    it would also move the LO leakage and the sideband image, which alter the pumping
    conditions, and thus the gain, of the selected point.

    Targets sharing the same pump are assigned the same point by the fit, thus their
    updates coincide.

    Candidate points are not results, thus there is nothing to apply.
    """
    if results.is_candidate(target):
        return
    pump = platform.channels[platform.qubits[target].acquisition].twpa_pump
    assert pump is not None
    frequency, power = results.frequency[target], results.power[target]
    power_config = _power_config(platform, pump)
    platform.update(
        {f"configs.{pump}.frequency": frequency, f"configs.{power_config}.power": power}
    )


twpa_frequency_offset = Protocol(_acquisition, _fit, _plot, _update)
"""Resonator TWPA Frequency and Offset Sweeper Protocol object."""

twpa_sweep = twpa_frequency_offset
"""Alias for twpa_frequency_offset."""
