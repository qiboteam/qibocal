from dataclasses import dataclass, field
from itertools import chain

import numpy as np
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    Parameter,
    PulseLike,
    PulseSequence,
    Sweeper,
)

from qibocal.auto.operation import (
    Protocol,
    QubitId,
    QubitPairId,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ..plotting import PROB_STATE_1, TIME_NS
from .jazz_fitting import jazz_fit, jazz_fitting_process
from .utils import (
    ZZInteractionData,
    ZZInteractionParameters,
    ZZInteractionResults,
    ZZIntType,
    coupling_strength,
    create_report_table,
    signal_plot,
    zz_update,
)

__all__ = ["jazz"]


@dataclass
class JAZZData(ZZInteractionData):
    data: dict[QubitPairId, ZZIntType] = field(default_factory=dict)
    """Raw data acquired."""


@dataclass
class JAZZResults(ZZInteractionResults):
    fitted_parameters: dict[QubitPairId, list[float]] = field(default_factory=dict)
    """Parameters fitted during the execution."""


def jazz_sequence(
    calibration_platform: CalibrationPlatform,
    target: QubitId,
    spectator: QubitId,
    delay_pulse: Delay,
) -> PulseSequence:
    """Create the JAZZ echo sequence for a target-spectator pair.

    Returns the full echo sequence: a π/2 rotation on the target, the
    requested delay pulse on both qubits, simultaneous X(π) refocusing pulses,
    the delay again, and a final π/2 rotation with phase π/2 on the target.
    Readout pulses are not included.
    """

    # target qubit channels and native pulses
    target_natives = calibration_platform.natives.single_qubit[target]
    target_ro_ch, _ = target_natives.MZ()[0]
    target_drive_ch, target_pi_pulse = target_natives.RX()[0]

    # spectator qubit channels and native pulses
    spectator_natives = calibration_platform.natives.single_qubit[spectator]
    spectator_ro_ch, _ = spectator_natives.MZ()[0]
    spectator_drive_ch, spectator_pi_pulse = spectator_natives.RX()[0]

    # first delay sequence
    delay_sequence = PulseSequence(
        [
            (target_drive_ch, delay_pulse),
            (spectator_drive_ch, delay_pulse),
            (target_ro_ch, delay_pulse),
            (spectator_ro_ch, delay_pulse),
        ]
    )

    max_flip_time = max(spectator_pi_pulse.duration, target_pi_pulse.duration)
    # X(pi) on both spectator and target qubits
    spectator_pi_seq = PulseSequence([(spectator_drive_ch, spectator_pi_pulse)])
    target_pi_seq = PulseSequence([(target_drive_ch, target_pi_pulse)])

    if spectator_pi_pulse.duration < max_flip_time:
        half_delay_duration = (max_flip_time - spectator_pi_pulse.duration) / 2
        half_delay = PulseSequence(
            [(spectator_drive_ch, Delay(duration=half_delay_duration))]
        )
        spectator_pi_seq = half_delay + spectator_pi_seq + half_delay

    if target_pi_pulse.duration < max_flip_time:
        half_delay_duration = (max_flip_time - target_pi_pulse.duration) / 2
        half_delay = PulseSequence(
            [(target_drive_ch, Delay(duration=half_delay_duration))]
        )
        target_pi_seq = half_delay + target_pi_seq + half_delay

    flip_sequence = (
        target_pi_seq
        + spectator_pi_seq
        + PulseSequence(
            [
                (target_ro_ch, Delay(duration=max_flip_time)),
                (spectator_ro_ch, Delay(duration=max_flip_time)),
            ]
        )
    )

    # rotating target on the equator
    target_rx90_seq = target_natives.R(theta=np.pi / 2)

    # rotating target on the equator with a pi/2 phase shift
    target_ry90_seq = target_natives.R(theta=np.pi / 2, phi=np.pi / 2)

    delay_flip_seq = delay_sequence | (flip_sequence + delay_sequence)

    return target_rx90_seq | (delay_flip_seq | target_ry90_seq)


def _acquisition(
    params: ZZInteractionParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> JAZZData:
    """Data acquisition for JAZZ"""

    # already deduplicated: the executor rejects repeated qubits across pairs
    qubits_list = list(chain.from_iterable(targets))

    data = JAZZData(
        qubit_freqs={
            q: platform.config(platform.qubits[q].drive).frequency for q in qubits_list
        },
        anharmonicity={
            q: platform.calibration.single_qubits[q].qubit.anharmonicity
            for q in qubits_list
        },
    )

    complete_sequence = PulseSequence()
    delay_pulse = Delay(duration=0)
    targets_ro_pulses: dict[QubitId, PulseLike] = {}
    spectator_ro_pulses: dict[QubitId, PulseLike] = {}
    for pair in targets:
        target, spectator = pair

        # target qubit readout
        target_natives = platform.natives.single_qubit[target]
        target_ro_channel, target_ro_pulse = target_natives.MZ()[0]

        # spectator qubit readout
        spectator_natives = platform.natives.single_qubit[spectator]
        spectator_ro_channel, spectator_ro_pulse = spectator_natives.MZ()[0]

        acquisition_seq = PulseSequence(
            [
                (target_ro_channel, target_ro_pulse),
                (spectator_ro_channel, spectator_ro_pulse),
            ]
        )
        targets_ro_pulses[target] = target_ro_pulse
        spectator_ro_pulses[spectator] = spectator_ro_pulse

        jazz_seq = jazz_sequence(
            calibration_platform=platform,
            target=target,
            spectator=spectator,
            delay_pulse=delay_pulse,
        )

        complete_sequence += jazz_seq | acquisition_seq

    sweeper = Sweeper(
        parameter=Parameter.duration,
        range=params.delay,
        pulses=[delay_pulse],
    )

    results = platform.execute(
        [complete_sequence],
        [[sweeper]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    for pair in targets:
        q_targ, q_spect = pair
        targ_prob = results[targets_ro_pulses[q_targ].id]
        targ_error = np.sqrt(targ_prob * (1 - targ_prob) / params.nshots)
        spect_prob = results[spectator_ro_pulses[q_spect].id]
        spect_error = np.sqrt(spect_prob * (1 - spect_prob) / params.nshots)
        data.register_qubit(
            ZZIntType,
            pair,
            {
                "delay": sweeper.values,
                "targ_prob": np.array(targ_prob),
                "targ_error": targ_error,
                "spect_prob": np.array(spect_prob),
                "spect_error": spect_error,
            },
        )

    return data


def _fit(data: JAZZData) -> JAZZResults:
    """Post-processing for JAZZ.

    All the pairs are fitted at once, as they share the same delays.
    """

    zz: dict[QubitPairId, list[float]] = {}
    coupling: dict[QubitPairId, list[float]] = {}
    fit_params: dict[QubitPairId, list[float]] = {}
    pairs = list(data.pairs)
    if len(pairs) == 0:
        return JAZZResults(zz=zz, coupling=coupling, fitted_parameters=fit_params)

    popts, zzs = jazz_fitting_process(
        probs=np.stack([data.data[pair]["targ_prob"] for pair in pairs]),
        delays=data.delays,
        err=np.stack([data.data[pair]["targ_error"] for pair in pairs]),
    )

    for pair, popt, zz_estimated in zip(pairs, popts, zzs):
        target, spectator = pair
        # the failure has already been reported by the fit
        if not np.all(np.isfinite(popt)):
            continue

        fit_params[pair] = popt.tolist()
        zz[pair] = zz_estimated.tolist()

        # here we compute coupling as a frequency, which fails if the
        # anharmonicities are unknown
        try:
            coupling[pair] = coupling_strength(
                omega1=data.qubit_freqs[target],
                omega2=data.qubit_freqs[spectator],
                anharmonicity1=data.anharmonicity[target],
                anharmonicity2=data.anharmonicity[spectator],
                zz=zz[pair],
            )
        except (RuntimeError, ValueError) as e:
            log.warning(f"JAZZ fit for pair {pair}: {e}.")

    return JAZZResults(zz=zz, coupling=coupling, fitted_parameters=fit_params)


def _plot(
    data: JAZZData,
    target: QubitPairId,
    fit: JAZZResults | None = None,
):
    """Plotting function for JAZZ Experiment."""

    targ, spect = target
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.1,
        subplot_titles=(
            f"Target qubit {targ}",
            f"Spectator qubit {spect}",
        ),
    )
    fitting_report = ""

    fitted = fit is not None and target in fit.fitted_parameters
    target_traces, spectator_trace = signal_plot(
        signal=data.data[target],
        module=jazz_fit,
        fit_params=fit.fitted_parameters[target] if fitted else None,
    )
    fig.add_traces(
        target_traces + spectator_trace,
        rows=1,
        cols=[1] * len(target_traces) + [2],
    )
    fig.update_layout(showlegend=True)
    fig.update_xaxes(title_text=TIME_NS, col=1)
    fig.update_xaxes(title_text=TIME_NS, col=2)
    fig.update_yaxes(title_text=PROB_STATE_1, col=1)
    fig.update_yaxes(title_text=PROB_STATE_1, col=2)
    fig.update_yaxes(range=[0, 1.1], col=2)

    if fitted:
        fitting_report = create_report_table(target, fit)

    return [fig], fitting_report


jazz = Protocol(_acquisition, _fit, _plot, zz_update)
"""JAZZ Protocol object."""
