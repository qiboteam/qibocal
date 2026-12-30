"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass

import numpy as np
from qibolab import AcquisitionType, AveragingMode

from qibocal.auto.operation import Protocol, QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import canonical
from qibocal.result import magnitude

from ...utils import minmax_scaling, readout_frequency
from ..utils import order_pair
from . import interaction_analysis as interaction
from .chevron import (
    ChevronData,
    ChevronParameters,
    ChevronResults,
    _fit,
    _plot,
    _update,
)
from .utils import chevron_sequence, select_flux_channel

__all__ = ["chevron_signal"]


@dataclass
class ChevronSignalParameters(ChevronParameters):
    """ChevronSignal runcard inputs."""


@dataclass
class ChevronSignalResults(ChevronResults):
    """ChevronSignal outputs when fitting will be done."""


@dataclass
class ChevronSignalData(ChevronData):
    """Chevron acquisition outputs."""

    signal = True


def _aquisition(
    params: ChevronSignalParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> ChevronSignalData:
    r"""
    Perform an iSWAP/CZ experiment between pairs of qubits by changing its frequency.

    Args:
        params: Experiment parameters.
        platform: CalibrationPlatform to use.
        targets (list): List of pairs.

    Returns:
        ChevronData: Acquisition data.
    """

    amplitude, duration = params.amplitude_range(), params.duration_range()
    data = ChevronSignalData(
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

    updates = {
        platform.qubits[q].probe: {"frequency": readout_frequency(q, platform)}
        for pair in data.frequency_order
        for q in pair
    }

    results = platform.execute(
        [sequence],
        [[duration_sweeper], [amplitude_sweeper]],
        updates=[updates],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair, ordered_pair in data.frequency_order.items():
        data.data[pair] = np.stack(
            [
                minmax_scaling(magnitude(results[ro_id]), axis=None)
                for ro_id in readout_ids[ordered_pair]
            ]
        )

    return data


chevron_signal = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
