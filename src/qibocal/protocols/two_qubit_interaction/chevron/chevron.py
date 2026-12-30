"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import AcquisitionType, AveragingMode

from qibocal.auto.operation import (
    Data,
    Parameters,
    Protocol,
    QubitPairId,
    Results,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.natives import SYMMETRIC_NATIVES, canonical
from qibocal.protocols.utils import Range, RangeLike, table_html, to_range

from .... import update
from ..utils import order_pair
from . import interaction_analysis as interaction
from .utils import (
    chevron_sequence,
    fit_gate_parameters,
    interaction_gate,
    select_flux_channel,
)

__all__ = ["chevron"]


@dataclass
class ChevronParameters(Parameters):
    """CzFluxTime runcard inputs."""

    amplitude: RangeLike | None = None
    """Flux pulse amplitudes."""
    duration: RangeLike | None = None
    """Flux pulse durations [ns]."""
    amplitude_min: float | None = None
    """Amplitude minimum. Deprecated, use ``amplitude`` instead."""
    amplitude_max: float | None = None
    """Amplitude maximum. Deprecated, use ``amplitude`` instead."""
    amplitude_step: float | None = None
    """Amplitude step. Deprecated, use ``amplitude`` instead."""
    duration_min: float | None = None
    """Duration minimum. Deprecated, use ``duration`` instead."""
    duration_max: float | None = None
    """Duration maximum. Deprecated, use ``duration`` instead."""
    duration_step: float | None = None
    """Duration step. Deprecated, use ``duration`` instead."""
    dt: int = 0
    """Time delay between flux pulses and readout."""
    parking: bool = True
    """Whether to park non interacting qubits or not."""
    native: Literal["CZ", "iSWAP"] = "CZ"
    """Two qubit interaction to be calibrated."""
    flux_qubit: Literal["low", "high"] | None = None
    """Whether to flux the qubit with the lower or the higher frequency.

    By default it is the one fluxed by the gate in the platform, or the one with the
    higher frequency if the gate is missing.
    """
    energy_levels_analysis_only: bool = False
    """Run only the energy levels analysis without acquisition.

    The report shows the energies of the interacting states and their interaction
    points, for both CZ and iSWAP.
    """

    def __post_init__(self):
        # an unknown gate would be created as a missing one
        if self.native not in SYMMETRIC_NATIVES:
            raise ValueError(f"native must be CZ or iSWAP, not {self.native}.")

    def amplitude_range(self) -> Range | None:
        if self.energy_levels_analysis_only:
            return
        if self.amplitude is not None:
            return to_range(self.amplitude)
        assert self.amplitude_min is not None
        assert self.amplitude_max is not None
        assert self.amplitude_step is not None
        return (self.amplitude_min, self.amplitude_max, self.amplitude_step)

    def duration_range(self) -> Range | None:
        if self.energy_levels_analysis_only:
            return
        if self.duration is not None:
            return to_range(self.duration)
        assert self.duration_min is not None
        assert self.duration_max is not None
        assert self.duration_step is not None
        return (self.duration_min, self.duration_max, self.duration_step)


@dataclass
class ChevronResults(Results):
    """CzFluxTime outputs when fitting will be done."""

    native: Literal["CZ", "iSWAP"]
    """Two qubit interaction to be calibrated."""
    flux_channel: dict[QubitPairId, str]
    """Channel of the flux pulse, for each pair."""
    duration: dict[QubitPairId, float] = field(default_factory=dict)
    """Gate duration [ns], the first return for CZ and the first exchange for iSWAP."""
    amplitude: dict[QubitPairId, float] = field(default_factory=dict)
    """Resonance flux amplitude."""

    def __contains__(self, key):
        return super().__contains__(canonical(key))


@dataclass
class ChevronData(Data):
    """Chevron acquisition outputs."""

    native: Literal["CZ", "iSWAP"]
    """Two qubit interaction to be calibrated.

    iSWAP and CZ are the possible options.

    """
    amplitude: Range | None
    """Swept amplitudes."""
    duration: Range | None
    """Swept durations [ns]."""
    nshots: int
    """Shots per point, which set the binomial noise of the probabilities."""
    frequency_order: dict[QubitPairId, QubitPairId]
    """Lower- and higher-frequency qubit of each pair."""
    flux_channel: dict[QubitPairId, str]
    """Channel of the flux pulse, for each pair."""
    interaction_model: dict[QubitPairId, dict] = field(default_factory=dict)
    """Calibration values entering the meaningful parameters for the interaction.

    It differs from iSWAP and CZ.
    """
    data: dict[QubitPairId, np.ndarray] = field(default_factory=dict)
    """Populations of the lower- and of the higher-frequency qubit, for each pair."""
    label: str | None = None
    """Label for the data."""
    signal: ClassVar[bool] = False
    """Whether ``data`` is readout magnitude instead of probability."""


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
        targets (list): List of pairs.

    Returns:
        ChevronData: Acquisition data.
    """

    amplitude, duration = params.amplitude_range(), params.duration_range()
    data = ChevronData(
        native=params.native,
        amplitude=amplitude,
        duration=duration,
        nshots=params.nshots,
        frequency_order={
            canonical(pair): order_pair(pair, platform) for pair in targets
        },
        flux_channel={
            canonical(pair): select_flux_channel(
                platform, order_pair(pair, platform), params.native, params.flux_qubit
            )
            for pair in targets
        },
    )

    # energy levels analysis, only shown in the report
    data.interaction_model = interaction.interaction_models(
        platform,
        data.flux_channel,
        params.native,
        amplitude_range=amplitude,
        strict=params.energy_levels_analysis_only,
    )
    if params.energy_levels_analysis_only:
        return data

    assert amplitude and duration
    sequence, sweepers_list, readout_ids = chevron_sequence(
        platform=platform,
        ordered_pairs=list(data.frequency_order.values()),
        flux_channels=list(data.flux_channel.values()),
        amplitude=amplitude,
        duration=duration,
        parking=params.parking,
        native=params.native,
        dt=params.dt,
    )
    duration_sweeper, amplitude_sweeper = sweepers_list

    results = platform.execute(
        [sequence],
        [[duration_sweeper], [amplitude_sweeper]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair, ordered_pair in data.frequency_order.items():
        data.data[pair] = np.stack(
            [results[ro_id] for ro_id in readout_ids[ordered_pair]]
        )
    return data


def _fit(data: ChevronData) -> ChevronResults:
    amplitude = {}
    duration = {}
    # fitting only well-defined sweeps, especially for CZ chevron
    for pair in data.data:
        assert data.amplitude and data.duration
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
    return ChevronResults(
        native=data.native,
        flux_channel=data.flux_channel,
        amplitude=amplitude,
        duration=duration,
    )


def _plot(data: ChevronData, fit: ChevronResults | None, target: QubitPairId):
    """Plot the experiment result for a single pair."""
    figures = []
    fitting_report = ""

    target = canonical(target)
    low, high = data.frequency_order[target]
    # no entry if the model cannot be computed, e.g. missing calibration values
    if target in data.interaction_model:
        gate_amplitude = None
        if fit is not None and target in fit.amplitude:
            gate_amplitude = fit.amplitude[target]
        # energy levels analysis first, followed by the chevron
        figures.append(
            interaction.plot_two_qubits_state_energies(
                model=data.interaction_model[target],
                native=data.native,
                gate_amplitude=gate_amplitude,
                # None when the model ignored the sweep (energy levels analysis only)
                amplitude_sweep=data.interaction_model[target].get("amplitude_sweep"),
            )
        )

    if target not in data.data:
        # not acquired: only the energy levels analysis is shown
        return figures, fitting_report

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Qubit {low} - Low Frequency - Data",
            f"Qubit {high} - High Frequency - Data",
        ),
        shared_xaxes="all",
    )

    amplitude, duration = np.arange(*data.amplitude), np.arange(*data.duration)
    for i, _data in enumerate(data[target]):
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

    if fit is not None and target in fit:
        amplitude0, duration0 = fit.amplitude[target], fit.duration[target]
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

        fitting_report = table_html(
            {
                "Flux channel": data.flux_channel[target],
                "Parameters": [
                    "Resonance amplitude [a.u.]",
                    f"{fit.native} duration [ns]",
                ],
                "Values": [fit.amplitude[target], np.round(fit.duration[target], 1)],
            }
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

    # energy levels analysis first, followed by the chevron
    figures.append(fig)
    return figures, fitting_report


def _update(
    results: ChevronResults, platform: CalibrationPlatform, target: QubitPairId
):
    if target not in results:
        return

    pair = canonical(target)
    gate = interaction_gate(platform, pair, results.native, results.flux_channel[pair])
    channel, pulse_ = gate[0]
    pulse = update.replace(
        pulse_, amplitude=results.amplitude[pair], duration=results.duration[pair]
    )
    gate[0] = (channel, pulse)
    update.two_qubit_gate(gate, results.native, platform, pair)


chevron = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
