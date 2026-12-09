from dataclasses import dataclass, field
from itertools import chain

import numpy as np
import scipy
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
import scipy.constants
from scipy.optimize import curve_fit

from qibocal.auto.operation import (
    Protocol,
    QubitId,
    QubitPairId,
)
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.utils import quinn_fernandes_algorithm

from ..plotting import PROB_STATE_1, TIME_NS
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


# same constant used for rabi experiments
# TODO: group this constant with rabi in a single file
QUANTILE_CONSTANT_JAZZ = 1.5
"""See :const:`rabi.utils.QUANTILE_CONSTANT_JAZZ` for details."""
AMPLITUDE_PERIODS_JAZZ = 1
"""Number of initial oscillation periods used to estimate the amplitude."""
AMPLITUDE_MIN_POINTS_JAZZ = 10
"""Minimum number of points in the amplitude window, below which the whole trace
is used."""


def jazz_fit(x, offset, amplitude, delta, decay) -> np.typing.NDArray | float:
    """Dumped sinusoidal fit."""
    return offset + amplitude * np.sin(x * delta) * np.exp(-x * decay)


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


def jazz_fitting_process(
    probs, delays, err, fast_fit: bool = False
) -> tuple[list[float], list[float]]:
    """Fit the JAZZ :cite:p:`Manenti:2023zzn {Sec. 14.8.1}` probability data
    with a damped sinusoidal model.

    The target probability is modelled, as in :func:`jazz_fit`, by

        f(t) = offset + amplitude * sin(delta * t) * exp(-decay * t)

    where ``t`` is the delay, ``delta`` the angular frequency of the
    ZZ-induced oscillation, from which the ZZ shift ``delta / 2 pi`` follows,
    and ``decay`` the damping rate. The model has no phase term: the
    oscillation is assumed to start at ``t = 0``.

    The fit proceeds as follows:

    0. A flat signal (peak-to-peak below ``1e-2``) has no oscillation: it
       returns ``[median, 0, 0, 1]`` and a zero ZZ.
    1. Min-max normalizes the input probability (probs) to the range [0, 1],
       and scales the delays by their maximum, without shifting them.
       Shifting the delays by their minimum would move the origin of the
       oscillation, which would require a phase ``delta * min(delays)``:
       since the model has none, the fitted ``delta`` would be biased.
       Measurement errors (err) are scaled consistently with the probability
       normalization.
    2. Estimates an initial angular frequency (``delta``) using the
       Quinn-Fernandes algorithm, as implemented in
       :func:`~qibocal.protocols.utils.quinn_fernandes_algorithm`, on the
       normalized data.
    3. Computes the offset from the median, and the amplitude from the
       quantiles over the first ``AMPLITUDE_PERIODS_JAZZ`` periods, where the
       decay is smaller; the whole trace is used if it is shorter, or if that
       window has fewer than ``AMPLITUDE_MIN_POINTS_JAZZ`` points.
    4. Refines the estimates by fitting the model with ``curve_fit``.

    With ``fast_fit`` step 4 is skipped and the initial estimates are returned:
    the decay is then the fixed guess ``1 / max(delays)``, and the ZZ error is
    zero since there is no fit covariance.
    """

    probs_max = np.max(probs)
    probs_min = np.min(probs)

    if np.isclose(probs_max, probs_min, atol=1e-2):
        # if the signal is flat, return a zero frequency and the median as offset
        popt = [np.median(probs), 0.0, 0.0, 1.0]
        zz_zeta = [0.0, 0.0]
        return popt, zz_zeta

    d_max = np.max(delays)
    delta_probs = probs_max - probs_min
    min_max_probs = (probs - probs_min) / delta_probs
    # delays are only divided by their maximum, not shifted: the phase-free
    # model cannot absorb the phase omega * d_min, which would bias omega
    max_delays = delays / d_max
    err = err / delta_probs

    omega = quinn_fernandes_algorithm(
        min_max_probs, max_delays, speedup_flag=True
    ).tolist()
    median_sig = np.median(min_max_probs)

    # amplitude from the first periods, where the decay is smaller (see step 3)
    period = abs(2 * np.pi / omega) if omega != 0 else np.inf
    window = np.ones(len(probs), dtype=bool)
    first = max_delays - max_delays[0] <= AMPLITUDE_PERIODS_JAZZ * period
    if np.count_nonzero(first) >= AMPLITUDE_MIN_POINTS_JAZZ:
        window = first
    q80, q20 = np.quantile(min_max_probs[window], [0.8, 0.2])
    amplitude_guess = abs(q80 - q20) / QUANTILE_CONSTANT_JAZZ

    p0 = [
        median_sig,
        amplitude_guess,
        omega,
        1,
    ]

    if fast_fit:
        popt = p0
        perr = np.zeros_like(p0)
    else:
        popt, perr = curve_fit(
            jazz_fit,
            max_delays,
            min_max_probs,
            p0=p0,
            maxfev=5000,
            bounds=(
                [0, 0, -np.inf, 0],
                [1, 1, np.inf, np.inf],
            ),
            sigma=err,
        )
        perr = np.sqrt(np.diag(perr))

    # inverting the scaling
    popt = [
        delta_probs * popt[0] + probs_min,
        delta_probs * popt[1],
        popt[2] / d_max,
        popt[3] / d_max,
    ]
    zz_zeta = [
        popt[2] * scipy.constants.giga / (2 * np.pi),
        # error propagating the error for delta and then converyting into frequency
        perr[2] / d_max * scipy.constants.giga / (2 * np.pi),
    ]

    return popt, zz_zeta


def _fit(data: JAZZData) -> JAZZResults:
    """Post-processing for JAZZ."""

    delays = data.delays
    zz: dict[QubitPairId, list[float]] = {}
    coupling: dict[QubitPairId, list[float]] = {}
    fit_params: dict[QubitPairId, list[float]] = {}
    for pair in data.pairs:
        target, spectator = pair

        probs = data.data[pair]["targ_prob"]
        err = data.data[pair]["targ_error"]

        try:
            popt, zz_estimated = jazz_fitting_process(
                probs=probs,
                delays=delays,
                err=err,
            )

            fit_params |= {pair: popt}

            zz |= {pair: zz_estimated}

            # here we compute coupling as a frequency
            coupling[pair] = coupling_strength(
                omega1=data.qubit_freqs[target],
                omega2=data.qubit_freqs[spectator],
                anharmonicity1=data.anharmonicity[target],
                anharmonicity2=data.anharmonicity[spectator],
                zz=zz_estimated,
            )

        # here we are catching two possible errors: fitting error in curve_fit
        # call or error in estimating coupling strenght because anharmonicities
        # are unknown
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
