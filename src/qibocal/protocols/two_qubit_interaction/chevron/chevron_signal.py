"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass

import numpy as np
from qibolab import AcquisitionType, AveragingMode

from qibocal.auto.operation import Protocol, QubitPairId
from qibocal.calibration import CalibrationPlatform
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
from .utils import acquired_pairs, chevron_sequence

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
    )
    data.sorted_pairs = [order_pair(pair, platform) for pair in targets]
    data.interaction_model = interaction.interaction_models(
        platform,
        data.sorted_pairs,
        params.native,
        amplitude_range=amplitude,
    )

    if params.energy_levels_analysis_only:
        return data

    assert amplitude and duration
    # pairs whose energy levels cannot be computed have no model: skipped.
    # For CZ, the qubit receiving the final RX pulse (None for iSWAP).
    state2_qubits = acquired_pairs(data.interaction_model, params.native)
    if not state2_qubits:
        return data

    sequence, sweepers_list, readout_ids = chevron_sequence(
        platform=platform,
        ordered_pairs=list(state2_qubits),
        amplitude=amplitude,
        duration=duration,
        parking=params.parking,
        native=params.native,
        dt=params.dt,
        state2_qubits=state2_qubits,
    )
    duration_sweeper, amplitude_sweeper = sweepers_list

    updates = {
        platform.qubits[q].probe: {"frequency": readout_frequency(q, platform)}
        for pair in state2_qubits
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

    for pair, state2_qubit in state2_qubits.items():
        # for CZ, the signal of the qubit receiving the final RX pulse is
        # inverted, so that both traces follow the |11> population
        signals = [
            minmax_scaling(magnitude(results[ro_id]), axis=None)
            for ro_id in readout_ids[pair]
        ]
        data.data[pair[0], pair[1]] = np.stack(
            [
                1 - signal if qubit == state2_qubit else signal
                for qubit, signal in zip(pair, signals)
            ]
        )

    return data


chevron_signal = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
