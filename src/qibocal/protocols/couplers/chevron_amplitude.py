"""Coupler chevron versus qubit and coupler flux amplitudes, at fixed gate time."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    Parameter,
    Pulse,
    PulseId,
    PulseSequence,
    Rectangular,
    Sweeper,
)

from qibocal.auto.operation import (
    DATAFILE,
    Data,
    Parameters,
    Protocol,
    QubitId,
    QubitPairId,
    Results,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import two_qubit_native
from qibocal.protocols.two_qubit_interaction.utils import order_pair
from qibocal.protocols.utils import (
    Range,
    RangeLike,
    table_dict,
    table_html,
    to_range,
)

__all__ = ["coupler_chevron_amplitude"]


@dataclass
class CouplerChevronAmplitudeParameters(Parameters):
    """CouplerChevronAmplitude runcard inputs."""

    qubit_amplitude: RangeLike
    """Flux pulse amplitudes of the high frequency qubit."""
    coupler_amplitude: RangeLike
    """Coupler flux pulse amplitudes."""
    duration: float | None = None
    """Interaction (gate) time [ns] of both flux pulses, kept fixed.

    If ``None``, the duration of the flux pulse of the high frequency qubit in the
    ``native`` gate of each pair is used.
    """
    dt: int = 0
    """Time delay between flux pulses and readout [ns]."""
    native: Literal["CZ", "iSWAP"] = "CZ"
    """Two qubit interaction to be calibrated."""

    @property
    def _qubit_amplitude(self) -> Range:
        return to_range(self.qubit_amplitude, center=0.0)

    @property
    def _coupler_amplitude(self) -> Range:
        return to_range(self.coupler_amplitude, center=0.0)


@dataclass
class CouplerChevronAmplitudeResults(Results):
    """CouplerChevronAmplitude outputs when fitting will be done."""

    native: str = "CZ"
    """Two qubit interaction to be calibrated."""
    qubit_amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate flux amplitude of the high frequency qubit."""
    coupler_amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate coupler flux amplitude."""
    duration: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate duration [ns]."""

    def __contains__(self, key):
        # results are stored under the frequency-ordered pair, the report may ask for
        # the pair in runcard order
        return super().__contains__(key) or super().__contains__(tuple(key)[::-1])


@dataclass
class CouplerChevronAmplitudeData(Data):
    """CouplerChevronAmplitude acquisition outputs."""

    native: str
    """Two qubit interaction to be calibrated, iSWAP or CZ."""
    qubit_amplitude: Range
    """Swept flux amplitudes of the high frequency qubit."""
    coupler_amplitude: Range
    """Swept coupler flux amplitudes."""
    duration: dict[QubitPairId, float] = field(default_factory=dict)
    """Fixed interaction time of each pair [ns]."""
    _sorted_pairs: list = field(init=False, repr=False, metadata={"exclude": True})
    """Pairs to be calibrated sorted by frequency."""
    data: dict[QubitPairId, np.ndarray] = field(default_factory=dict)
    """Raw data acquired, shape ``(2, n_qubit_amplitude, n_coupler_amplitude)``."""
    label: str | None = None
    """Label for the data."""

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
            instance = cls(data=data_dict, **params)
        else:
            instance = cls(**params)
        instance.sorted_pairs = pairs
        return instance


def native_flux_duration(
    platform: CalibrationPlatform, pair: QubitPairId, native: str
) -> float:
    """Duration of the flux pulse of the high frequency qubit in the ``native`` gate."""
    flux_channel = platform.qubits[pair[1]].flux
    sequence = two_qubit_native(platform, pair, native).create_sequence()
    durations = [pulse.duration for ch, pulse in sequence if ch == flux_channel]
    if not durations:
        raise ValueError(
            f"The {native} native gate of pair {pair} has no flux pulse on qubit "
            f"{pair[1]}: set the duration explicitly."
        )
    return float(durations[0])


def _aquisition(
    params: CouplerChevronAmplitudeParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> CouplerChevronAmplitudeData:
    r"""Sweep the flux amplitudes of the high frequency qubit and of the coupler.

    Both flux pulses last the fixed interaction time. For CZ both qubits are
    prepared in ``|1>``, for iSWAP only the high frequency one, and there is no final
    RX pulse, as in the chevron protocol. All pairs are acquired in parallel.

    Args:
        params: Experiment parameters.
        platform: CalibrationPlatform to use.
        targets (list): List of pairs.

    Returns:
        CouplerChevronAmplitudeData: Acquisition data.
    """
    data = CouplerChevronAmplitudeData(
        native=params.native,
        qubit_amplitude=params._qubit_amplitude,
        coupler_amplitude=params._coupler_amplitude,
    )
    data.sorted_pairs = [order_pair(pair, platform) for pair in targets]

    full_sequence = PulseSequence()
    qubit_pulses: list[Pulse] = []
    coupler_pulses: list[Pulse] = []
    ro_ids: dict[QubitId, PulseId] = {}
    for pair in data.sorted_pairs:
        duration = (
            params.duration
            if params.duration is not None
            else native_flux_duration(platform, pair, params.native)
        )
        data.duration[pair] = duration

        low_freq_q, high_freq_q = pair
        low_freq_natives = platform.natives.single_qubit[low_freq_q]
        high_freq_natives = platform.natives.single_qubit[high_freq_q]

        sequence = low_freq_natives.RX()
        if params.native == "CZ":
            sequence += high_freq_natives.RX()

        # adding high frequency flux pulse
        high_freq_flux_ch = platform.qubits[high_freq_q].flux
        assert high_freq_flux_ch is not None, (
            "High frequency flux channel should not be None"
        )

        high_freq_flux = Pulse(
            duration=duration,
            amplitude=params._qubit_amplitude[0],
            envelope=Rectangular(),
        )
        qubit_pulses.append(high_freq_flux)

        coupler_id = platform.calibration.two_qubits[pair].coupler
        if coupler_id is None:
            raise ValueError("Coupler ID should not be None")
        coupler_channel = platform.couplers[coupler_id].flux
        assert coupler_channel is not None, "Coupler channel should not be None"

        coupler_pulse = Pulse(
            duration=duration,
            amplitude=params._coupler_amplitude[0],
            envelope=Rectangular(),
        )
        coupler_pulses.append(coupler_pulse)

        low_freq_acq_ch, low_freq_acq_pulse = low_freq_natives.MZ()[0]
        high_freq_acq_ch, high_freq_acq_pulse = high_freq_natives.MZ()[0]
        readout_delay = Delay(duration=duration + params.dt)

        ro_ids |= {
            low_freq_q: low_freq_acq_pulse.id,
            high_freq_q: high_freq_acq_pulse.id,
        }

        sequence |= PulseSequence(
            [
                (high_freq_flux_ch, high_freq_flux),
                (coupler_channel, coupler_pulse),
                (low_freq_acq_ch, readout_delay),
                (high_freq_acq_ch, readout_delay),
                (low_freq_acq_ch, low_freq_acq_pulse),
                (high_freq_acq_ch, high_freq_acq_pulse),
            ]
        )
        full_sequence += sequence

    qubit_sweeper = Sweeper(
        parameter=Parameter.amplitude,
        range=params._qubit_amplitude,
        pulses=qubit_pulses,
    )
    coupler_sweeper = Sweeper(
        parameter=Parameter.amplitude,
        range=params._coupler_amplitude,
        pulses=coupler_pulses,
    )

    results = platform.execute(
        [full_sequence],
        [[qubit_sweeper], [coupler_sweeper]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair in data.sorted_pairs:
        data.data[pair] = np.stack([results[ro_ids[qubit]] for qubit in pair])
    return data


def _fit(data: CouplerChevronAmplitudeData) -> CouplerChevronAmplitudeResults:
    # TODO: write a sensible fit function
    return CouplerChevronAmplitudeResults(native=data.native)


def _plot(
    data: CouplerChevronAmplitudeData,
    fit: CouplerChevronAmplitudeResults,
    target: QubitPairId,
):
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
    qubit_amplitude = np.arange(*data.qubit_amplitude)
    coupler_amplitude = np.arange(*data.coupler_amplitude)
    for i, _data in enumerate([data[data_target][0], data[data_target][1]]):
        fig.add_trace(
            go.Heatmap(
                x=qubit_amplitude,
                y=coupler_amplitude,
                z=_data.T,
                coloraxis="coloraxis",
            ),
            row=1,
            col=1 + i,
        )

    if fit is not None and data_target in fit:
        result_target = (
            data_target
            if data_target in fit.duration
            else (data_target[1], data_target[0])
        )
        qubit0 = fit.qubit_amplitude[result_target]
        coupler0 = fit.coupler_amplitude[result_target]
        duration0 = np.round(fit.duration[result_target], 1)
        x_range = [qubit_amplitude[0], qubit_amplitude[-1]]
        y_range = [coupler_amplitude[0], coupler_amplitude[-1]]
        lines = {
            "Resonance coupler amplitude": (x_range, [coupler0] * 2),
            "Resonance qubit amplitude": ([qubit0] * 2, y_range),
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

        fitting_report = table_html(
            table_dict(
                data_target[1],
                [
                    "Resonance qubit amplitude [a.u.]",
                    "Resonance coupler amplitude [a.u.]",
                    "Interaction time [ns]",
                ],
                [qubit0, coupler0, duration0],
            )
        )

    fig.update_layout(
        xaxis_title="Qubit amplitude [a.u.]",
        xaxis2_title="Qubit amplitude [a.u.]",
        yaxis_title="Coupler amplitude [a.u.]",
        yaxis2_title="Coupler amplitude [a.u.]",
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

    return [fig], fitting_report


def _update(
    results: CouplerChevronAmplitudeResults,
    platform: CalibrationPlatform,
    target: QubitPairId,
):
    # TODO: write a sensible update function
    return


coupler_chevron_amplitude = Protocol(
    _aquisition, _fit, _plot, _update, two_qubit_gates=True
)
"""Coupler chevron versus qubit and coupler amplitudes, at fixed interaction time."""
