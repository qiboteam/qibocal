"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass

import numpy as np
from qibolab import (
    AcquisitionType,
    AveragingMode,
    ParallelSweepers,
    Parameter,
    PulseId,
    PulseSequence,
    Sweeper,
)

from qibocal.auto.operation import Protocol, QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.result import magnitude

from ...utils import minmax_scaling, readout_frequency
from ..utils import order_pair
from .chevron import (
    ChevronData,
    ChevronParameters,
    ChevronResults,
    _fit,
    _plot,
    _update,
)
from .utils import check_parking_overlap, chevron_sequence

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
        targets (list): List of pairs to use sequentially.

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
    check_parking_overlap(
        platform, data.sorted_pairs, native=params.native, parking=params.parking
    )

    readout_high_ids: dict[QubitPairId, PulseId] = {}
    readout_low_ids: dict[QubitPairId, PulseId] = {}

    parsweepers_amplitude: ParallelSweepers = []
    parsweepers_duration: ParallelSweepers = []
    complete_sequence = PulseSequence()
    updates_list: list[dict] = []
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

        updates_list.append(
            {
                platform.qubits[q].probe: {"frequency": readout_frequency(q, platform)}
                for q in pair
            }
        )

    results = platform.execute(
        [complete_sequence],
        [parsweepers_duration, parsweepers_amplitude],
        updates=updates_list,
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair in data.sorted_pairs:
        high_id = readout_high_ids[pair]
        low_id = readout_low_ids[pair]
        data.data[pair[0], pair[1]] = np.stack(
            [
                minmax_scaling(magnitude(results[low_id]), axis=None),
                1 - minmax_scaling(magnitude(results[high_id]), axis=None)
                if params.native == "CZ"
                else minmax_scaling(magnitude(results[high_id]), axis=None),
            ]
        )

    return data


chevron_signal = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
