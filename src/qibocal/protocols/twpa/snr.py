"""Protocol to scan the readout signal-to-noise ratio (SNR) over the TWPA pump.

The scan is the same as :mod:`.frequency_offset`, but the single shots are acquired,
and reduced to their average and power for each pump point. The SNR of the single
shots, i.e. the magnitude of their average over their spread, is what the readout
depends on. Unlike the gain, it needs no pump-off reference, and it accounts for the
noise added by the amplifier, and for any loss of phase coherence of the readout.

Since the readout may lose its phase coherence, rather than its power, the coherent
fraction, the phase spread and the magnitude quantiles of the shots are mapped as
well, the latter relative to the level of the transmitting pump-off shots.
"""

from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from qibolab import AcquisitionType, AveragingMode, Parameter, Sweeper

from ...auto.operation import Protocol, QubitId
from ...calibration.platform import CalibrationPlatform
from ...result import magnitude
from ..utils import table_dict, table_html
from .frequency_offset import (
    Sweep,
    TwpaFrequencyOffsetData,
    TwpaFrequencyOffsetParameters,
    TwpaFrequencyOffsetResults,
    _acquire,
    _gain_figure,
    _probes_figure,
    _select_points,
    _update,
)


@dataclass
class TwpaSnrParameters(TwpaFrequencyOffsetParameters):
    max_values: int = 2_000_000
    """Maximum number of single shots of a target in a single execution.

    The scan needs ``nshots * noffsets * nfrequencies`` shots for each target: the pump
    offsets are split in batches accordingly, not to exceed the acquisition memory.
    """


SnrObjective = Literal["snr", "power"]
"""Map optimized by the fit, aggregated across the probes by their minimum.

- ``snr``: the SNR of the single shots with the pump on;
- ``power``: the power gain, i.e. the ratio of the power of the single shots, with and
  without pump. It is the amplification, but it does not account for the added noise.
"""

OBJECTIVE_LABELS = {
    "snr": "Minimum SNR across probes [dB]",
    "power": "Minimum power gain across probes [dB]",
}
"""Labels of the maps aggregated across the probes."""

QUANTILES = (0.1, 0.5, 0.9)
"""Quantiles of the magnitude of the single shots, stored for each pump point."""

STATISTICS_LABELS = {
    "coherence": "Minimum coherent fraction across probes",
    "phase_coherence": "Minimum phase coherence across probes",
    "phase_spread": "Maximum phase spread across probes [deg]",
    "mean_phase": "Mean phase of the first probe [deg]",
    "contrast": "Minimum radial contrast q10/q90 across probes [dB]",
    **{
        f"level_{round(100 * q)}": (
            f"Minimum {round(100 * q)}% magnitude across probes,"
            " vs pump-off transmitting level [dB]"
        )
        for q in QUANTILES
    },
}
"""Labels of the single shots statistics maps, aggregated across the probes.

The phase coherence is the mean resultant length of the phases of the shots, which
only drops for a random phase, unlike the coherent fraction. The mean phase shows how
the locked state rotates across the pump landscape. The radial contrast is the ratio
of the 10% and 90% magnitude quantiles: low for partly blocked shots, as with the pump
off, and close to 0 dB for shots all transmitting, even with a random phase.
"""

CYCLIC_STATISTICS = {"mean_phase"}
"""Statistics maps plotted with a cyclic colorscale."""


@dataclass
class TwpaSnrFitParameters:
    """Fit parameters of the TWPA operating point selection by SNR."""

    neighbourhood: int = 1
    """Half-width of the neighbourhood of each grid point, in grid steps.

    As in :class:`~.frequency_offset.TwpaFrequencyOffsetFitParameters`.
    """
    objective: SnrObjective = "snr"
    """Map optimized across the probes, cf. :data:`SnrObjective`."""

    def __post_init__(self):
        if self.objective not in get_args(SnrObjective):
            raise ValueError(
                f"Unknown objective '{self.objective}', expected one of "
                f"{get_args(SnrObjective)}."
            )


@dataclass
class TwpaSnrResults(TwpaFrequencyOffsetResults):
    improvement: dict[QubitId, float] = field(default_factory=dict)
    """Minimum SNR improvement [dB] across the probes, at the selected point.

    The improvement of each probe is its SNR with the pump on, over the one of its
    pump-off reference.
    """
    objective: str = "snr"
    """Map optimized by the fit, cf. :data:`SnrObjective`."""


@dataclass
class TwpaSnrData(TwpaFrequencyOffsetData):
    signal_power: dict[QubitId, list] = field(default_factory=dict)
    """Power of the single shots, :math:`\\langle |IQ|^2 \\rangle`, of each pump point.

    The shape is ``(noffsets, nfrequencies, nprobes)``, as :attr:`data` without the
    I/Q components.
    """

    phase_coherence: dict[QubitId, list] = field(default_factory=dict)
    """Mean resultant length of the phases of the single shots, of each pump point.

    It is :math:`|\\langle IQ / |IQ| \\rangle|`, ``1`` for a common phase, ``0`` for a
    random one, irrespective of the magnitudes. The shape is the one of
    :attr:`signal_power`. Missing in data of previous versions.
    """
    magnitude_quantiles: dict[QubitId, list] = field(default_factory=dict)
    """Quantiles :data:`QUANTILES` of the magnitude of the single shots.

    The shape is ``(noffsets, nfrequencies, nprobes, nquantiles)``. Missing in data of
    previous versions.
    """
    reference_phase_coherence: dict[QubitId, list[float]] = field(default_factory=dict)
    """As :attr:`phase_coherence`, for the pump-off reference of each probe."""
    reference_quantiles: dict[QubitId, list[list[float]]] = field(default_factory=dict)
    """As :attr:`magnitude_quantiles`, for the pump-off reference of each probe.

    The shape is ``(nprobes, nquantiles)``.
    """

    def _group_power(self, qubit: QubitId) -> tuple[npt.NDArray, npt.NDArray]:
        """Single shots power, with pump on and off, of the probes on the pump."""
        group = self.group(qubit)
        on = np.concatenate([np.array(self.signal_power[q]) for q in group], axis=2)
        off = np.concatenate([np.array(self.reference_power[q]) for q in group])
        return on, off

    def probe_snr(self, qubit: QubitId) -> npt.NDArray:
        """SNR [dB] of the single shots of each probe, with the pump on."""
        signal = np.concatenate([magnitude(self[q]) for q in self.group(qubit)], axis=2)
        power, _ = self._group_power(qubit)
        return _snr(signal, power)

    def reference_snr(self, qubit: QubitId) -> npt.NDArray:
        """SNR [dB] of the single shots of each probe, with the pump off."""
        group = self.group(qubit)
        signal = np.concatenate(
            [magnitude(self.reference_value_array(q)) for q in group]
        )
        _, power = self._group_power(qubit)
        return _snr(signal, power)

    def snr_improvement(self, qubit: QubitId) -> npt.NDArray:
        """SNR improvement [dB] of each probe, with respect to the pump off."""
        return self.probe_snr(qubit) - self.reference_snr(qubit)

    def power_gain(self, qubit: QubitId) -> npt.NDArray:
        """Power gain [dB] of each probe, i.e. the ratio of the single shots powers.

        The power includes the noise: the gain is underestimated when the signal is
        not much larger than the noise.
        """
        on, off = self._group_power(qubit)
        return 10 * np.log10(on / off)

    def has_statistics(self, qubit: QubitId) -> bool:
        """Whether the single shots statistics are available for `qubit`."""
        return all(q in self.magnitude_quantiles for q in self.group(qubit))

    def probe_coherence(self, qubit: QubitId) -> npt.NDArray:
        """Coherent fraction of each probe, with the pump on.

        The magnitude of the averaged shots over their root mean square, as in
        :mod:`.noise`: it drops for a random phase, as well as for a spread magnitude.
        """
        signal = np.concatenate([magnitude(self[q]) for q in self.group(qubit)], axis=2)
        power, _ = self._group_power(qubit)
        return signal / np.sqrt(power)

    def probe_phase_spread(self, qubit: QubitId) -> npt.NDArray:
        """Circular standard deviation [deg] of the phases of each probe, pump on.

        It is :math:`\\sqrt{-2 \\ln R}`, with :math:`R` the :attr:`phase_coherence`,
        which tends to the standard deviation for a narrow spread, and diverges for a
        random phase.
        """
        coherence = np.concatenate(
            [np.array(self.phase_coherence[q]) for q in self.group(qubit)], axis=2
        )
        return _phase_spread(coherence)

    def reference_phase_spread(self, qubit: QubitId) -> npt.NDArray:
        """As :meth:`probe_phase_spread`, for the pump-off reference of each probe."""
        coherence = np.concatenate(
            [np.array(self.reference_phase_coherence[q]) for q in self.group(qubit)]
        )
        return _phase_spread(coherence)

    def transmitting_level(self, qubit: QubitId) -> npt.NDArray:
        """Pump-off transmitting level of each probe, the highest magnitude quantile.

        The pump-off shots may be partly blocked, thus their power underestimates the
        level of the transmitting ones.
        """
        return np.concatenate(
            [np.array(self.reference_quantiles[q])[:, -1] for q in self.group(qubit)]
        )

    def magnitude_level(self, qubit: QubitId) -> npt.NDArray:
        """Magnitude quantiles [dB] of each probe, relative to its transmitting level.

        The shape is ``(noffsets, nfrequencies, nprobes, nquantiles)``.
        """
        quantiles = np.concatenate(
            [np.array(self.magnitude_quantiles[q]) for q in self.group(qubit)], axis=2
        )
        return 20 * np.log10(quantiles / self.transmitting_level(qubit)[:, None])

    def probe_phase_coherence(self, qubit: QubitId) -> npt.NDArray:
        """Mean resultant length of the phases of each probe, with the pump on."""
        return np.concatenate(
            [np.array(self.phase_coherence[q]) for q in self.group(qubit)], axis=2
        )

    def probe_mean_phase(self, qubit: QubitId) -> npt.NDArray:
        """Phase [deg] of the averaged shots of each probe, with the pump on."""
        iq = np.concatenate([np.asarray(self[q]) for q in self.group(qubit)], axis=2)
        return np.degrees(np.arctan2(iq[..., 1], iq[..., 0]))

    def probe_contrast(self, qubit: QubitId) -> npt.NDArray:
        """Ratio [dB] of the 10% and 90% magnitude quantiles of each probe."""
        levels = self.magnitude_level(qubit)
        return levels[..., 0] - levels[..., -1]

    def statistics(self, qubit: QubitId) -> dict[str, npt.NDArray]:
        """Single shots statistics maps, aggregated across the probes by the worst one.

        The keys are the ones of :data:`STATISTICS_LABELS`. The mean phase is the one
        of the first probe, since the phases of different probes are unrelated.
        """
        levels = np.min(self.magnitude_level(qubit), axis=2)
        return {
            "coherence": np.min(self.probe_coherence(qubit), axis=2),
            "phase_coherence": np.min(self.probe_phase_coherence(qubit), axis=2),
            "phase_spread": np.max(self.probe_phase_spread(qubit), axis=2),
            "mean_phase": self.probe_mean_phase(qubit)[..., 0],
            "contrast": np.min(self.probe_contrast(qubit), axis=2),
            **{
                f"level_{round(100 * q)}": levels[..., k]
                for k, q in enumerate(QUANTILES)
            },
        }

    def objective(self, qubit: QubitId, objective: SnrObjective) -> npt.NDArray:
        """Map optimized by the fit, the minimum across the probes."""
        maps = self.probe_snr(qubit) if objective == "snr" else self.power_gain(qubit)
        return np.min(maps, axis=2)


def _snr(signal: npt.NDArray, power: npt.NDArray) -> npt.NDArray:
    """SNR [dB] from the magnitude of the averaged shots and their power.

    The noise is the spread of the shots around their average.
    """
    spread = np.sqrt(np.maximum(power - signal**2, np.finfo(float).tiny))
    return 20 * np.log10(signal / spread)


def _phase_spread(coherence: npt.NDArray) -> npt.NDArray:
    """Circular standard deviation [deg] from the mean resultant length."""
    coherence = np.clip(coherence, np.finfo(float).tiny, 1.0)
    return np.degrees(np.sqrt(-2 * np.log(coherence)))


def _shot_statistics(shots: npt.NDArray) -> npt.NDArray:
    """Reduce the single shots, along the first axis, to their statistics.

    The last axis of `shots` holds the I/Q components. The components of the result
    are the averaged I/Q, the power, the phase coherence and the magnitude
    :data:`QUANTILES`.
    """
    magnitudes = np.linalg.norm(shots, axis=-1)
    phases = shots / np.where(magnitudes > 0, magnitudes, 1.0)[..., None]
    return np.concatenate(
        [
            shots.mean(axis=0),
            np.mean(magnitudes**2, axis=0)[..., None],
            np.linalg.norm(phases.mean(axis=0), axis=-1)[..., None],
            np.moveaxis(np.quantile(magnitudes, QUANTILES, axis=0), 0, -1),
        ],
        axis=-1,
    )


def _singleshot_sweep(params: TwpaSnrParameters, nshots: int) -> Sweep:
    """Pump sweep in single shots, reduced to their statistics, cf. :func:`_shot_statistics`.

    The offsets are split in batches of at least two values, since some controllers
    reject sweeps of a single value.
    """

    def sweep(platform, sequence, sweepers, probe_updates):
        offsets, frequencies = sweepers
        values = offsets[0].values
        rows = max(2, params.max_values // (nshots * len(frequencies[0].values)))
        stats: dict = {}
        for start in range(0, len(values), rows):
            stop = min(start + rows, len(values))
            # extend a final batch of a single value backwards, dropping the overlap
            first = max(0, min(start, stop - 2))
            batch = [
                Sweeper(
                    parameter=Parameter.offset,
                    values=values[first:stop],
                    channels=s.channels,
                )
                for s in offsets
            ]
            results = platform.execute(
                [sequence],
                [batch, frequencies],
                nshots=nshots,
                relaxation_time=params.relaxation_time,
                acquisition_type=AcquisitionType.INTEGRATION,
                averaging_mode=AveragingMode.SINGLESHOT,
                updates=[probe_updates],
            )
            for key, shots in results.items():
                shots = np.asarray(shots)[:, start - first :]
                stats.setdefault(key, []).append(_shot_statistics(shots))
        return {key: np.concatenate(value, axis=0) for key, value in stats.items()}

    return sweep


def _acquisition(
    params: TwpaSnrParameters, platform: CalibrationPlatform, targets: list[QubitId]
) -> TwpaSnrData:
    """Acquire the pump-off reference and the pump scan, in single shots.

    The acquisition is the one of :func:`.frequency_offset._acquisition`, but for the
    single shots of the scan, which are reduced to their statistics. The pump-off
    shots are reduced to the same statistics.
    """
    nshots = params.nshots if params.nshots is not None else platform.settings.nshots
    data, extra, reference = _acquire(
        params, platform, targets, _singleshot_sweep(params, nshots)
    )
    reference = {q: _shot_statistics(np.moveaxis(reference[q], 1, 0)) for q in targets}
    return TwpaSnrData(
        **{f: getattr(data, f) for f in data.__dataclass_fields__},
        signal_power={q: extra[q][..., 0].tolist() for q in targets},
        phase_coherence={q: extra[q][..., 1].tolist() for q in targets},
        magnitude_quantiles={q: extra[q][..., 2:].tolist() for q in targets},
        reference_phase_coherence={q: reference[q][:, 3].tolist() for q in targets},
        reference_quantiles={q: reference[q][:, 4:].tolist() for q in targets},
    )


def _fit(
    data: TwpaSnrData, fitpars: TwpaSnrFitParameters | None = None
) -> TwpaSnrResults:
    """Select the pump point maximizing the minimum SNR across the probes.

    The point is selected within a plateau, as in :func:`.frequency_offset._fit`.
    """
    fitpars = TwpaSnrFitParameters() if fitpars is None else fitpars
    points = _select_points(
        data, lambda q: data.objective(q, fitpars.objective), fitpars.neighbourhood
    )
    improvement = {}
    for q, offset in points["offset"].items():
        i = data.offset[q].index(offset)
        j = data.frequency[q].index(points["frequency"][q])
        improvement[q] = float(np.min(data.snr_improvement(q)[i, j]))
    return TwpaSnrResults(
        **points,
        improvement=improvement,
        neighbourhood=fitpars.neighbourhood,
        objective=fitpars.objective,
    )


def _plot(data: TwpaSnrData, fit: TwpaSnrResults | None, target: QubitId):
    """Plot the SNR and power gain maps, and report the selected point.

    The first figure is the map optimized by the fit. With several probes, the SNR
    maps of each probe follow. Targets sharing a pump are reported for the first one.
    """
    group = data.group(target)
    if target != group[0]:
        return [], ""
    objective = fit.objective if fit is not None else "snr"
    figures = [
        _gain_figure(
            data, fit, target, data.objective(target, obj), OBJECTIVE_LABELS[obj]
        )
        for obj in sorted(OBJECTIVE_LABELS, key=lambda obj: obj != objective)
    ]
    if data.probe_snr(target).shape[2] > 1:
        figures.append(
            _probes_figure(data, fit, target, data.probe_snr(target), "SNR [dB]")
        )
    statistics = data.statistics(target) if data.has_statistics(target) else {}
    figures.extend(
        _gain_figure(
            data,
            fit,
            target,
            value,
            STATISTICS_LABELS[key],
            colorscale="twilight" if key in CYCLIC_STATISTICS else "inferno",
        )
        for key, value in statistics.items()
    )
    if fit is None or target not in fit:
        return figures, ""
    if fit.is_candidate(target):
        return figures, "<p><b>Fit failed</b>: optimum at the edge of the scan.</p>"
    labels = [
        "Pump Frequency [Hz]",
        "Pump Amplitude",
        "Pump power [dB]",
        OBJECTIVE_LABELS[objective],
        "Minimum SNR improvement across probes [dB]",
    ]
    values = [
        np.round(fit.frequency[target], 4),
        np.round(fit.offset[target], 4),
        np.round(fit.power[target], 4),
        np.round(fit.gain[target], 4),
        np.round(fit.improvement[target], 4),
    ]
    if statistics:
        i = data.offset[target].index(fit.offset[target])
        j = data.frequency[target].index(fit.frequency[target])
        for key in ("coherence", "phase_spread", "level_50"):
            labels.append(STATISTICS_LABELS[key].replace(" across probes", ""))
            values.append(np.round(statistics[key][i, j], 4))
    qubits = ", ".join(str(q) for q in group)
    return figures, table_html(table_dict(qubits, labels, values))


twpa_snr = Protocol(_acquisition, _fit, _plot, _update)
"""TWPA pump scan by the SNR of the single shots."""
