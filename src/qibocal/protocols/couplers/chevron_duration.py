"""SWAP experiment for two qubit gates, chevron plot."""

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
    PulseLike,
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
from qibocal.protocols.two_qubit_interaction.chevron.interaction_analysis import (
    cz_optimal_operating_point,
    cz_resonances,
    iswap_resonances,
    two_qubit_interaction_model,
)
from qibocal.protocols.two_qubit_interaction.utils import order_pair
from qibocal.protocols.utils import (
    Range,
    RangeLike,
    table_dict,
    table_html,
    to_range,
)

__all__ = ["coupler_chevron_duration"]


@dataclass
class CouplerChevronDurationParameters(Parameters):
    """CouplerChevronDuration runcard inputs."""

    coupler_amplitude: RangeLike
    """Coupler amplitude range."""
    duration: Range
    """Duration range."""
    """Two qubit interaction to be calibrated."""
    qubit_amplitude: float | None
    """Flux pulse amplitude of the high frequency qubit, bringing the pair in resonance.

    If ``None``, it is computed from the calibration, see
    :func:`resonance_amplitude`. Set it when the calibration values are stale.
    """
    dt: float = 0
    """Time delay between flux pulses and readout."""
    native: Literal["CZ", "iSWAP"] = "CZ"

    @property
    def _coupler_amplitude(self) -> Range:
        return to_range(self.coupler_amplitude, center=0.0)


@dataclass
class CouplerChevronDurationResults(Results):
    """CouplerChevronDuration outputs when fitting will be done."""

    native: str = "CZ"
    """Two qubit interaction to be calibrated."""
    duration: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate duration [ns]."""
    coupler_amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate coupler flux amplitude."""
    qubit_amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate qubit flux amplitude."""

    def __contains__(self, key):
        # results are stored under the frequency-ordered pair, the report may ask for
        # the pair in runcard order
        return super().__contains__(key) or super().__contains__(tuple(key)[::-1])


@dataclass
class CouplerChevronDurationData(Data):
    """Chevron acquisition outputs."""

    native: str
    """Two qubit interaction to be calibrated.

    iSWAP and CZ are the possible options.

    """
    duration: Range
    """Duration range."""
    coupler_amplitude: Range
    """Amplitude range."""
    qubit_amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    _sorted_pairs: list = field(init=False, repr=False, metadata={"exclude": True})
    """Pairs to be calibrated sorted by frequency."""
    data: dict[QubitPairId, np.ndarray] = field(default_factory=dict)
    """Raw data acquired."""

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
            if params is not None:
                instance = cls(data=data_dict, **params)
            else:
                instance = cls(data=data_dict)
        elif params is not None:
            instance = cls(**params)
        instance.sorted_pairs = pairs
        return instance


def resonance_amplitude(
    platform: CalibrationPlatform, pair: QubitPairId, native: Literal["CZ", "iSWAP"]
) -> float:
    """Flux amplitude of the high frequency qubit bringing ``pair`` in resonance.

    The resonance is ``|01> <-> |10>`` for iSWAP, ``|11> <-> |02>`` or
    ``|11> <-> |20>`` for CZ, from the energy model of
    :func:`~qibocal.protocols.two_qubit_interaction.chevron.interaction_analysis.two_qubit_interaction_model`.
    Among the interaction points, the one with the smallest amplitude modulus is
    selected, as the optimal operating point of the chevron energy levels analysis.

    Raises a ValueError if the calibration values are missing or no interaction
    point is found, since the amplitude enters the pulse sequence.
    """
    try:
        model = two_qubit_interaction_model(platform, pair, native)
    except (ValueError, KeyError) as error:
        raise ValueError(
            f"Cannot compute the resonance amplitude of pair {pair}: "
            f"{str(error).rstrip('.')}. Set qubit_amplitude instead."
        ) from error
    if native == "CZ":
        optimal = cz_optimal_operating_point(cz_resonances(model))
        amplitude = None if optimal is None else optimal[1]
    else:
        amplitude = min(iswap_resonances(model), key=abs, default=None)
    if amplitude is None:
        raise ValueError(
            f"No {native} interaction point found for pair {pair}: check the "
            "calibrated frequencies, anharmonicities and flux coefficients, or set "
            "qubit_amplitude."
        )
    return amplitude


def _aquisition(
    params: CouplerChevronDurationParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> CouplerChevronDurationData:
    r"""Perform an CZ experiment between pairs of qubits by changing its
    frequency.

    Args:
        platform: CalibrationPlatform to use.
        params: Experiment parameters.
        targets (list): List of pairs to use sequentially.

    Returns:
        CouplerChevronDurationData: Acquisition data.
    """

    data = CouplerChevronDurationData(
        native=params.native,
        duration=params.duration,
        coupler_amplitude=params._coupler_amplitude,
    )
    data.sorted_pairs = [order_pair(pair, platform) for pair in targets]

    coupler_pulse = Pulse(
        duration=params.duration[0],
        amplitude=params._coupler_amplitude[0],
        envelope=Rectangular(),
    )

    acq_delay = Delay(duration=params.duration[0])

    ro_ids: dict[QubitId, PulseId] = {}
    time_swept_pulses: list[PulseLike] = [coupler_pulse, acq_delay]
    full_sequence = PulseSequence()
    for pair in data.sorted_pairs:
        res_amp = (
            params.qubit_amplitude
            if params.qubit_amplitude is not None
            else resonance_amplitude(platform, pair, params.native)
        )
        data.qubit_amplitude[pair] = res_amp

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
            duration=params.duration[0],
            amplitude=res_amp,
            envelope=Rectangular(),
        )
        time_swept_pulses.append(high_freq_flux)

        coupler_id = platform.calibration.two_qubits[pair].coupler
        if coupler_id is None:
            raise ValueError("Coupler ID should not be None")
        coupler_channel = platform.couplers[coupler_id].flux
        assert coupler_channel is not None, "Coupler channel should not be None"

        low_freq_acq_ch, low_freq_acq_pulse = low_freq_natives.MZ()[0]
        high_freq_acq_ch, high_freq_acq_pulse = high_freq_natives.MZ()[0]

        ro_ids |= {
            low_freq_q: low_freq_acq_pulse.id,
            high_freq_q: high_freq_acq_pulse.id,
        }

        readout_delay = Delay(duration=params.dt)
        sequence |= PulseSequence(
            [
                (high_freq_flux_ch, high_freq_flux),
                (coupler_channel, coupler_pulse),
                (low_freq_acq_ch, acq_delay),
                (high_freq_acq_ch, acq_delay),
                (low_freq_acq_ch, readout_delay),
                (high_freq_acq_ch, readout_delay),
                (low_freq_acq_ch, low_freq_acq_pulse),
                (high_freq_acq_ch, high_freq_acq_pulse),
            ]
        )
        full_sequence += sequence

    sweeper_duration = Sweeper(
        parameter=Parameter.duration,
        range=params.duration,
        pulses=time_swept_pulses,
    )

    sweeper_amplitude = Sweeper(
        parameter=Parameter.amplitude,
        range=params._coupler_amplitude,
        pulses=[coupler_pulse],
    )

    results = platform.execute(
        [full_sequence],
        [[sweeper_duration], [sweeper_amplitude]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair in data.sorted_pairs:
        data.data[pair] = np.stack([results[ro_ids[qubit]] for qubit in pair])
    return data


def _fit(data: CouplerChevronDurationData) -> CouplerChevronDurationResults:
    # TODO: write a sensible fit function
    return CouplerChevronDurationResults(native=data.native)


def _plot(
    data: CouplerChevronDurationData,
    fit: CouplerChevronDurationResults,
    target: QubitPairId,
):
    """Plot the experiment result for a single pair."""
    # Data is stored under the frequency-ordered pair, but the report may pass
    # the target in the platform's pair order.
    reversed_target = (target[1], target[0])
    data_target = target if target in data.sorted_pairs else reversed_target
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
    amplitude, duration = np.arange(*data.coupler_amplitude), np.arange(*data.duration)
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

    if fit is not None and data_target in fit:
        result_target = (
            data_target
            if data_target in fit.duration
            else (data_target[1], data_target[0])
        )
        coupler0 = fit.coupler_amplitude[result_target]
        qubit0 = fit.qubit_amplitude[result_target]
        duration0 = fit.duration[result_target]
        x_range = [duration[0], duration[-1]]
        y_range = [amplitude[0], amplitude[-1]]
        lines = {
            "Resonance coupler amplitude": (x_range, [coupler0] * 2),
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

        fitting_report = table_html(
            table_dict(
                data_target[1],
                [
                    "Resonance qubit amplitude [a.u.]",
                    "Resonance coupler amplitude [a.u.]",
                    "Interaction time [ns]",
                ],
                [qubit0, coupler0, np.round(duration0, 1)],
            )
        )

    fig.update_layout(
        xaxis_title="Duration [ns]",
        xaxis2_title="Duration [ns]",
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
    results: CouplerChevronDurationResults,
    platform: CalibrationPlatform,
    target: QubitPairId,
):
    # TODO: write a sensible update function
    return


coupler_chevron_duration = Protocol(
    _aquisition, _fit, _plot, _update, two_qubit_gates=True
)
"""Coupler Chevron duration routine."""
