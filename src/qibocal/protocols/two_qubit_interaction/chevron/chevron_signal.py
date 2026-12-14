"""SWAP experiment for two qubit gates, chevron plot."""

from dataclasses import dataclass

import numpy as np
from qibolab import AcquisitionType, AveragingMode, Parameter, Sweeper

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
from .cz_analysis import cz_interaction
from .utils import chevron_sequence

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
    data.flux_coefficient = {
        pair: platform.calibration.single_qubits[pair[1]].qubit.flux_coefficients[0]
        for pair in data.sorted_pairs
    }
    data.detuning = {
        pair: (
            platform.calibration.single_qubits[pair[1]].qubit.frequency_01
            - platform.calibration.single_qubits[pair[0]].qubit.frequency_01
        )
        * HZ_TO_GHZ
        for pair in data.sorted_pairs
    }
    # qubit receiving the final RX pulse, i.e. occupying level 2 in the state
    # interacting with |11> within the sweep
    state2_qubit = {}
    for pair in data.sorted_pairs:
        if params.native == "CZ":
            (
                data.energy_model[pair],
                state2_qubit[pair],
                data.anharmonicity[pair],
            ) = cz_interaction(platform, pair, data.amplitude)
        else:
            data.anharmonicity[pair] = (
                platform.calibration.single_qubits[pair[1]].qubit.anharmonicity
                * HZ_TO_GHZ
            )

    for pair in data.sorted_pairs:
        sequence, flux_pulse, parking_pulses, delays = chevron_sequence(
            platform=platform,
            ordered_pair=pair,
            duration_max=duration[1],
            parking=params.parking,
            dt=params.dt,
            native=params.native,
            state2_qubit=state2_qubit.get(pair),
        )
        sweeper_amplitude = Sweeper(
            parameter=Parameter.amplitude,
            range=amplitude,
            pulses=[flux_pulse],
        )
        sweeper_duration = Sweeper(
            parameter=Parameter.duration,
            range=duration,
            pulses=[flux_pulse] + delays + parking_pulses,
        )

        ro_high = list(sequence.channel(platform.qubits[pair[1]].acquisition))[-1]
        ro_low = list(sequence.channel(platform.qubits[pair[0]].acquisition))[-1]

        results = platform.execute(
            [sequence],
            [[sweeper_duration], [sweeper_amplitude]],
            updates=[
                {
                    platform.qubits[q].probe: {
                        "frequency": readout_frequency(q, platform)
                    }
                }
                for q in pair
            ],
            nshots=params.nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.INTEGRATION,
            averaging_mode=AveragingMode.CYCLIC,
        )

        # for CZ, the signal of the qubit receiving the final RX pulse is
        # inverted, so that both traces follow the |11> population
        signals = [
            minmax_scaling(magnitude(results[ro.id]), axis=None)
            for ro in (ro_low, ro_high)
        ]
        data.data[pair[0], pair[1]] = np.stack(
            [
                1 - signal if qubit == state2_qubit.get(pair) else signal
                for qubit, signal in zip(pair, signals)
            ]
        )

    return data


chevron_signal = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Chevron routine."""
