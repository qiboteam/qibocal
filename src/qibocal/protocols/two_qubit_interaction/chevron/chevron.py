"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    ParallelSweepers,
    Parameter,
    PulseId,
    PulseSequence,
    Sweeper,
)

from qibocal.auto.operation import (
    DATAFILE,
    Data,
    Parameters,
    Protocol,
    QubitPairId,
    Results,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.utils import Range, RangeLike, table_dict, table_html, to_range

from .... import update
from ..utils import order_pair
from .utils import check_parking_overlap, chevron_sequence, fit_gate_parameters

__all__ = ["chevron"]


@dataclass
class ChevronParameters(Parameters):
    """CzFluxTime runcard inputs."""

    amplitude: RangeLike | None = None
    """Flux pulse amplitudes."""
    duration: RangeLike | None = None
    """Flux pulse durations [ns]."""
    amplitude_min: float | None = None
    """Amplitude minimum, used when ``amplitude`` is not given."""
    amplitude_max: float | None = None
    """Amplitude maximum, used when ``amplitude`` is not given."""
    amplitude_step: float | None = None
    """Amplitude step, used when ``amplitude`` is not given."""
    duration_min: float | None = None
    """Duration minimum, used when ``duration`` is not given."""
    duration_max: float | None = None
    """Duration maximum, used when ``duration`` is not given."""
    duration_step: float | None = None
    """Duration step, used when ``duration`` is not given."""
    dt: int | None = 0
    """Time delay between flux pulses and readout."""
    parking: bool = True
    """Whether to park non interacting qubits or not."""
    native: Literal["CZ", "iSWAP"] = "CZ"
    """Two qubit interaction to be calibrated."""

    def amplitude_range(self) -> Range:
        if self.amplitude is not None:
            return to_range(self.amplitude)
        assert self.amplitude_min is not None
        assert self.amplitude_max is not None
        assert self.amplitude_step is not None
        return (self.amplitude_min, self.amplitude_max, self.amplitude_step)

    def duration_range(self) -> Range:
        if self.duration is not None:
            return to_range(self.duration)
        assert self.duration_min is not None
        assert self.duration_max is not None
        assert self.duration_step is not None
        return (self.duration_min, self.duration_max, self.duration_step)


@dataclass
class ChevronResults(Results):
    """CzFluxTime outputs when fitting will be done."""

    native: str = "CZ"
    """Two qubit interaction to be calibrated."""
    duration: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate duration [ns], the first return for CZ and the first exchange for iSWAP."""
    amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Resonance flux amplitude."""

    def __contains__(self, key):
        # results are stored under the frequency-ordered pair, the report may ask for
        # the pair in runcard order
        return super().__contains__(key) or super().__contains__(tuple(key)[::-1])


@dataclass
class ChevronData(Data):
    """Chevron acquisition outputs."""

    native: str
    """Two qubit interaction to be calibrated.

    iSWAP and CZ are the possible options.

    """
    amplitude: Range
    """Swept amplitudes."""
    duration: Range
    """Swept durations [ns]."""
    nshots: int
    """Shots per point, which set the binomial noise of the probabilities."""
    _sorted_pairs: list = field(init=False, repr=False, metadata={"exclude": True})
    """Pairs to be calibrated sorted by frequency."""
    data: dict[QubitPairId, np.ndarray] = field(default_factory=dict)
    """Raw data acquired."""
    label: str | None = None
    """Label for the data."""
    signal: ClassVar[bool] = False
    """Whether ``data`` is readout magnitude instead of probability."""

    @property
    def sorted_pairs(self) -> list:
        return [
            pair if isinstance(pair, tuple) else tuple(pair)
            for pair in self._sorted_pairs
        ]

    @sorted_pairs.setter
    def sorted_pairs(self, value):
        self._sorted_pairs = value

    @classmethod
    def load(cls, path: Path):
        """Generic load method."""
        data_dict = cls.load_data(path, DATAFILE)
        params = cls.load_params(path, DATAFILE)
        pairs = params.pop("_sorted_pairs")
        if data_dict is not None:
            if params is not None:
                instance = cls(data=data_dict, **params)
            else:
                instance = cls(data=data_dict)
        elif params is not None:
            instance = cls(**params)
        instance.sorted_pairs = pairs
        return instance


def _aquisition(
    params: ChevronParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> ChevronData:
    r"""Perform an CZ experiment between pairs of qubits by changing its
    frequency.

    Args:
        platform: CalibrationPlatform to use.
        params: Experiment parameters.
        targets (list): List of pairs to use sequentially.

    Returns:
        ChevronData: Acquisition data.
    """

    amplitude, duration = params.amplitude_range(), params.duration_range()
    data = ChevronData(
        native=params.native,
        amplitude=amplitude,
        duration=duration,
        nshots=params.nshots,
    )

    data.sorted_pairs = [order_pair(pair, platform) for pair in targets]
    check_parking_overlap(
        platform, data.sorted_pairs, native=params.native, parking=params.parking
    )

    readout_high_ids: dict[QubitPairId, PulseId] = {}
    readout_low_ids: dict[QubitPairId, PulseId] = {}

    parsweepers_amplitude: ParallelSweepers = []
    parsweepers_duration: ParallelSweepers = []
    complete_sequence = PulseSequence()
    for pair in data.sorted_pairs:
        sequence, flux_pulse, parking_pulses, delays = chevron_sequence(
            platform=platform,
            ordered_pair=pair,
            duration_max=duration[1],
            parking=params.parking,
            dt=params.dt,
            native=params.native,
        )
        parsweepers_amplitude.append(
            Sweeper(
                parameter=Parameter.amplitude,
                range=amplitude,
                pulses=[flux_pulse],
            )
        )
        parsweepers_duration.append(
            Sweeper(
                parameter=Parameter.duration,
                range=duration,
                pulses=[flux_pulse] + delays + parking_pulses,
            )
        )
        complete_sequence += sequence

        ro_high = list(sequence.channel(platform.qubits[pair[1]].acquisition))[-1]
        ro_low = list(sequence.channel(platform.qubits[pair[0]].acquisition))[-1]

        readout_high_ids |= {pair: ro_high.id}
        readout_low_ids |= {pair: ro_low.id}

    results = platform.execute(
        [complete_sequence],
        [parsweepers_duration, parsweepers_amplitude],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair in data.sorted_pairs:
        high_id = readout_high_ids[pair]
        low_id = readout_low_ids[pair]
        data.data[pair[0], pair[1]] = np.stack(
            [
                results[low_id],
                1 - results[high_id] if params.native == "CZ" else results[high_id],
            ]
        )
    return data


def _fit(data: ChevronData) -> ChevronResults:
    amplitude = {}
    duration = {}
    for pair in data.sorted_pairs:
        try:
            amplitude[pair], duration[pair] = fit_gate_parameters(
                data[pair],
                data.amplitude,
                data.duration,
                data.native,
                data.nshots,
                data.signal,
            )
        except Exception as e:
            log.warning(f"Chevron fit failed for pair {pair} due to {e}")
    return ChevronResults(native=data.native, amplitude=amplitude, duration=duration)


def _plot(data: ChevronData, fit: ChevronResults, target: QubitPairId):
    """Plot the experiment result for a single pair."""
    # Data is stored under the frequency-ordered pair, but the report may pass
    # the target in the platform's pair order.
    reversed_target = (target[1], target[0])
    data_target = target if target in data.data else reversed_target
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Qubit {data_target[0]} - Low Frequency - Data",
            f"Qubit {data_target[1]} - High Frequency - Data",
        ),
        shared_xaxes="all",
    )
    fitting_report = ""
    amplitude, duration = np.arange(*data.amplitude), np.arange(*data.duration)
    for i, _data in enumerate([data[data_target][0], data[data_target][1]]):
        fig.add_trace(
            go.Heatmap(
                x=duration,
                y=amplitude,
                z=_data.T,
                coloraxis="coloraxis",
            ),
            row=1,
            col=1 + i,
        )

    if fit is not None:
        amplitude0, duration0 = fit.amplitude[data_target], fit.duration[data_target]
        x_range = [duration[0], duration[-1]]
        y_range = [amplitude[0], amplitude[-1]]
        lines = {
            "Resonance amplitude": (x_range, [amplitude0] * 2),
            f"{fit.native} duration": ([duration0] * 2, y_range),
        }
        for col in [1, 2]:
            for name, (x, y) in lines.items():
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines",
                        # Green is a hue Inferno does not contain.
                        line={"color": "#00c853", "width": 3, "dash": "dash"},
                        name=name,
                        legendgroup=name,
                        showlegend=col == 1,
                    ),
                    row=1,
                    col=col,
                )

    fig.update_layout(
        xaxis_title="Duration [ns]",
        xaxis2_title="Duration [ns]",
        yaxis_title="Amplitude [a.u.]",
        yaxis2_title="Amplitude [a.u.]",
        coloraxis={
            "colorscale": "Inferno",
            # Fix colorbar range to [0, 1]: the plotted values are probabilities.
            "cmin": 0,
            "cmax": 1,
            "colorbar": {"title": {"text": "P<sub>e</sub>"}},
        },
        # Horizontal legend, so it does not overlap the colorbar on the right.
        legend={"orientation": "h", "y": -0.2},
        height=400,
    )
    for j in [1, 2]:
        fig.update_xaxes(showticklabels=True, showline=True, row=1, col=j)
        fig.update_yaxes(showticklabels=True, showline=True, row=1, col=j)

    if fit is not None:
        fitting_report = table_html(
            table_dict(
                data_target[1],
                ["Resonance amplitude", f"{fit.native} duration [ns]"],
                [
                    fit.amplitude[data_target],
                    np.round(fit.duration[data_target], 1),
                ],
            )
        )

    return [fig], fitting_report


def _update(
    results: ChevronResults, platform: CalibrationPlatform, target: QubitPairId
):
    # Fit results use the acquisition order
    reversed_target = (target[1], target[0])
    result_target = target if target in results.amplitude else reversed_target

    getattr(update, f"{results.native}_duration")(
        results.duration[result_target], platform, target
    )
    getattr(update, f"{results.native}_amplitude")(
        results.amplitude[result_target], platform, target
    )


chevron = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
