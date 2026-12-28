import numpy as np
from numpy.typing import NDArray
from qibolab import (
    Delay,
    Parameter,
    PulseId,
    PulseLike,
    PulseSequence,
    Sweeper,
    VirtualZ,
)
from scipy.ndimage import uniform_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from qibocal.auto.operation import QubitId, QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import two_qubit_native
from qibocal.protocols.utils import Range, minmax_scaling
from qibocal.update import replace


def _pair_sequence(
    platform: CalibrationPlatform,
    ordered_pair: QubitPairId,
    duration_max: float | None = None,
    parking: bool = False,
    native: str = "CZ",
    dt: float = 0,
    state2_qubit: QubitId | None = None,
):
    """Chevron pulse sequence.

    For CZ, the final RX pulse is applied to ``state2_qubit``, the qubit occupying
    level 2 in the interacting non-computational state (``|02>`` or ``|20>``),
    see :func:`~.interaction_analysis.cz_interacting_state`. It is required for CZ, and
    ignored for iSWAP, which has no final RX pulse.
    """
    sequence = PulseSequence()
    low_natives = platform.natives.single_qubit[ordered_pair[0]]
    high_natives = platform.natives.single_qubit[ordered_pair[1]]

    state_preparation_seq = PulseSequence()
    if native == "CZ":
        # should never happen because we are already filtering out during chevron acquisition
        if state2_qubit is None:
            raise ValueError(
                "Must be known which qubit to rotate at the end of the pulse sequence."
            )
        state_preparation_seq += low_natives.RX()
    state_preparation_seq += high_natives.RX()

    raw_flux_sequence = two_qubit_native(
        platform, ordered_pair, native
    ).create_sequence()
    flux_channel, flux_pulse = next(
        (ch, pulse)
        for ch, pulse in raw_flux_sequence
        if ch == platform.qubits[ordered_pair[1]].flux
    )

    if duration_max is not None:
        flux_pulse = replace(flux_pulse, duration=duration_max)

    sequence |= PulseSequence([(flux_channel, flux_pulse)])

    parking_pulses = []
    if parking:
        for ch, pulse in raw_flux_sequence:
            if not isinstance(pulse, VirtualZ) and ch != flux_channel:
                sequence.append((ch, pulse))
                parking_pulses.append(pulse)

    flux_duration = max(flux_pulse.duration, raw_flux_sequence.duration)

    ro_low_channel, ro_high_channel = (
        platform.qubits[ordered_pair[0]].acquisition,
        platform.qubits[ordered_pair[1]].acquisition,
    )
    ro_low_delay = ro_high_delay = Delay(duration=flux_duration)
    dt_delay = Delay(duration=dt)

    sequence += [
        (ro_low_channel, ro_low_delay),
        (ro_high_channel, ro_high_delay),
        (ro_low_channel, dt_delay),
        (ro_high_channel, dt_delay),
    ]

    sequence_delays = [ro_low_delay, ro_high_delay]

    if native == "CZ":
        state2_channel, state2_rx = platform.natives.single_qubit[state2_qubit].RX()[0]
        drive_delay = Delay(duration=flux_duration)
        ro_additional_delay = Delay(duration=state2_rx.duration)
        sequence += [
            (state2_channel, drive_delay),
            (state2_channel, dt_delay),
            (state2_channel, state2_rx),
            (ro_high_channel, ro_additional_delay),
            (ro_low_channel, ro_additional_delay),
        ]
        sequence_delays.append(drive_delay)

    # add state preparation
    sequence = state_preparation_seq | sequence

    # add readout
    sequence += low_natives.MZ() + high_natives.MZ()

    return (
        sequence,
        flux_pulse,
        parking_pulses,
        sequence_delays,
    )


def chevron_sequence(
    platform: CalibrationPlatform,
    ordered_pairs: list[QubitPairId],
    amplitude: Range,
    duration: Range,
    parking: bool = False,
    native: str = "CZ",
    dt: int = 0,
    state2_qubits: dict[QubitPairId, QubitId | None] | None = None,
) -> tuple[
    PulseSequence,
    list[Sweeper],
    dict[QubitPairId, tuple[PulseId, PulseId]],
]:
    """Chevron sequence and sweepers acquiring all ``ordered_pairs`` in parallel.

    Raises a ValueError if two pairs play on a common channel, e.g. when one parks a
    qubit of the other.

    For CZ, ``state2_qubits`` maps each pair to the qubit receiving the final RX
    pulse, see :func:`_pair_sequence` and :func:`acquired_pairs`.

    Returns:
        The combined sequence, the ``[duration, amplitude]`` parallel sweepers to pass
        to ``platform.execute``, and for each pair the ids of its low- and
        high-frequency readouts.
    """
    complete_sequence = PulseSequence()
    used_channels: set = set()
    flux_pulses_list: list[PulseLike] = []
    delays_list: list[PulseLike] = []
    parking_pulses_list: list[PulseLike] = []
    readout_ids: dict[QubitPairId, tuple[PulseId, PulseId]] = {}
    for pair in ordered_pairs:
        sequence, flux_pulse, parking_pulses, delays = _pair_sequence(
            platform=platform,
            ordered_pair=pair,
            duration_max=duration[1],
            parking=parking,
            dt=dt,
            native=native,
            state2_qubit=(state2_qubits or {}).get(pair),
        )
        # a pulse on the flux channel of the non-fluxed qubit shifts it as well
        channels = sequence.channels | {
            flux for q in pair if (flux := platform.qubits[q].flux)
        }
        if shared := channels & used_channels:
            raise ValueError(
                f"The chevron sequence of {pair} plays on channels {sorted(shared)} "
                "used by other pairs. Acquire them in separate executions, or set "
                "parking to False."
            )
        used_channels |= channels

        flux_pulses_list.append(flux_pulse)
        parking_pulses_list += parking_pulses
        delays_list += delays

        complete_sequence += sequence

        ro_low, ro_high = (
            list(sequence.channel(platform.qubits[q].acquisition))[-1] for q in pair
        )
        readout_ids[pair] = (ro_low.id, ro_high.id)

    amplitude_sweeper = Sweeper(
        parameter=Parameter.amplitude, range=amplitude, pulses=flux_pulses_list
    )
    duration_sweeper = Sweeper(
        parameter=Parameter.duration,
        range=duration,
        pulses=flux_pulses_list + delays_list + parking_pulses_list,
    )

    return complete_sequence, [duration_sweeper, amplitude_sweeper], readout_ids


def acquired_pairs(
    interaction_model: dict[QubitPairId, dict], native: str
) -> dict[QubitPairId, QubitId | None]:
    """Pairs to acquire, each with the qubit receiving the final RX pulse.

    Pairs whose energy levels cannot be computed have no ``interaction_model`` and
    are not acquired, as well as ambiguous CZ interactions, without a known
    ``state2_qubit``: for them, only the energy levels analysis is shown.
    The qubit is None for iSWAP, which has no final RX pulse.
    """
    state2_qubits = {
        pair: model.get("state2_qubit") for pair, model in interaction_model.items()
    }
    if native == "CZ":
        return {pair: q for pair, q in state2_qubits.items() if q is not None}
    return state2_qubits


SNR_THRESHOLD = 2.0
"""Minimum readout SNR to contribute to the fit."""
FIT_FAILED = "no chevron found."
"""Error message for every failed check, since the plot shows the cause better."""


def cosine(
    t: NDArray[np.floating], offset: float, amplitude: float, omega: float, t0: float
) -> NDArray[np.floating]:
    """Population versus duration at the resonance amplitude."""
    return offset + amplitude * np.cos(omega * (t - t0))


def readout_snr(
    data: NDArray[np.floating], noise: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Contrast-to-noise ratio of each qubit's readout.

    ``data`` has shape ``(n_qubits, n_duration, n_amplitude)`` and ``noise`` holds the
    per-point noise of each readout.
    """
    contrast = np.ptp(data, axis=1).max(axis=1)
    # Normalised by the expected range of N Gaussian samples, 2 sigma sqrt(2 ln N),
    # with N the number of durations.
    return contrast / (2 * noise * np.sqrt(2 * np.log(data.shape[1])))


def find_population_exchanges(
    data: NDArray[np.floating], duration: NDArray[np.floating]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Locate the population exchanges of the first oscillation at each amplitude.

    Gives rough, grid-level estimates used to find the resonance and seed the
    cosine fit. Per amplitude, it returns the duration index of the first full exchange
    and of the following return, or -1 where absent or outside the first oscillation.
    """
    n_amplitude = data.shape[1]
    # Drop from the background to the deepest exchange, the scale for all thresholds.
    depth = np.median(data) - data.min()
    threshold = data.min() + 0.3 * depth

    exchange = np.full(n_amplitude, -1)
    revival = np.full(n_amplitude, -1)
    for amp_idx in range(n_amplitude):
        amplitude_data = data[:, amp_idx]
        # The exchange is the first minimum within 30 % of the depth from the bottom.
        minima, _ = find_peaks(-amplitude_data, height=-threshold)
        if len(minima) == 0:
            continue
        exchange_idx = minima[0]
        exchange[amp_idx] = exchange_idx
        # The revival is the next maximum, if it climbs back by 30 % of the depth.
        maxima, _ = find_peaks(amplitude_data)
        maxima = maxima[maxima > exchange_idx]
        if len(maxima):
            revival_idx = maxima[0]
            if (
                amplitude_data[revival_idx] - amplitude_data[exchange_idx]
                >= 0.3 * depth
            ):
                revival[amp_idx] = revival_idx

    # Exchanges later than 1.5x the earliest belong to a later oscillation.
    if (exchange >= 0).any():
        earliest = duration[exchange[exchange >= 0]].min()
        later = (exchange >= 0) & (duration[np.maximum(exchange, 0)] > 1.5 * earliest)
        exchange[later] = revival[later] = -1
    return exchange, revival


def clusters(indices: NDArray[np.intp], max_gap: int) -> list[NDArray[np.intp]]:
    """Split sorted amplitude indices at gaps larger than ``max_gap``."""
    return np.split(indices, np.flatnonzero(np.diff(indices) > max_gap) + 1)


def has_second_crossing(mask: NDArray[np.bool_], resonance_idx: int) -> bool:
    """Whether the exchanging amplitudes in ``mask`` form a cluster away from the
    resonance."""
    exchanging = np.flatnonzero(mask)
    if len(exchanging) == 0:
        return False

    def touches(cluster: NDArray[np.intp]) -> bool:
        return cluster[0] - 1 <= resonance_idx <= cluster[-1] + 1

    # Gaps narrower than the resonance cluster are noise.
    width = max(
        (np.ptp(c) + 1 for c in clusters(exchanging, 3) if touches(c)), default=0
    )

    return any(not touches(c) for c in clusters(exchanging, max(3, width)))


def fit_gate_parameters(
    data: NDArray[np.floating],
    amplitude_range: Range,
    duration_range: Range,
    native: str,
    nshots: int,
    signal: bool = False,
) -> tuple[float, float]:
    """Gate amplitude and duration from the first oscillation of the chevron.

    ``amplitude_range`` and ``duration_range`` are the swept ``(start, stop, step)``.
    Probabilities use the binomial noise of ``nshots``. With ``signal``, ``data`` is
    readout magnitude, whose direction and noise are unknown, so both are taken from the
    data instead.

    Returns:
        ``(amplitude0, duration0)``, the resonance amplitude and the gate duration [ns].
        For CZ this is the first return of the population, for iSWAP the first full
        exchange.
    """
    amplitude, duration = np.arange(*amplitude_range), np.arange(*duration_range)
    step = duration_range[2]
    n_amplitude = len(amplitude)

    # 1. combine the two chevrons
    # Oriented so the exchange is a minimum. For iSWAP the low qubit starts at 0 and is
    # inverted.
    scaled_data = minmax_scaling(data, axis=(1, 2))
    if native == "iSWAP":
        scaled_data[0] = 1 - scaled_data[0]
    if signal:
        # Whether |1> reads higher or lower depends on the readout point. Most of the
        # scan is off resonance, so the median is the background, which must be high.
        flip = np.median(scaled_data, axis=(1, 2)) < 0.5
        scaled_data[flip] = 1 - scaled_data[flip]
        # x[i+1] - 2 * x[i] + x[i-1] cancels the locally linear signal. What remains
        # at each duration is zero-mean noise of variance
        # (1**2 + (-2)**2 + 1**2) * sigma**2 = 6 * sigma**2, so the std over durations
        # is sqrt(6) * sigma. This holds only if the oscillation period spans many
        # duration steps. With coarser sampling the oscillation leaks into the
        # estimate, which overestimates the noise.
        second_diff = np.diff(scaled_data, n=2, axis=1)
        noise = np.median(np.std(second_diff, axis=1), axis=1) / np.sqrt(6)
    else:
        # Binomial shot noise, in units of the scaled data.
        p = np.clip(data, 0.01, 0.99)
        shot_noise = np.median(np.sqrt(p * (1 - p) / nshots), axis=(1, 2))
        noise = shot_noise / np.ptp(data, axis=(1, 2))
    snr = readout_snr(scaled_data, noise)
    # Chevrons measurements with low SNR get zero weight in the combination.
    weights = np.where(snr >= SNR_THRESHOLD, snr, 0.0)
    if not weights.any():
        raise ValueError(FIT_FAILED)
    smooth = [uniform_filter(y, size=3, mode="nearest") for y in scaled_data]
    combined = np.average(smooth, axis=0, weights=weights)

    # 2. locate the resonance amplitude
    exchange_idx_guess, revival_idx_guess = find_population_exchanges(
        combined, duration
    )
    # Lowest at resonance, where the swap is most complete. Inf without a revival.
    population_at_exchange = np.where(
        revival_idx_guess >= 0,
        combined[np.maximum(exchange_idx_guess, 0), np.arange(n_amplitude)],
        np.inf,
    )
    # The deepest amplitude is noisy, so the resonance is the centre of the contiguous
    # amplitudes within 5 % of its depth, assuming a symmetric chevron.
    deepest_idx = int(np.argmin(population_at_exchange))
    depth = np.median(combined) - combined.min()
    depth_limit = population_at_exchange[deepest_idx] + 0.05 * depth
    near_deepest = population_at_exchange <= depth_limit
    # The cumsum is constant where near_deepest is True
    runs = np.cumsum(~near_deepest)
    resonance_band = np.flatnonzero(near_deepest & (runs == runs[deepest_idx]))
    resonance_amplitude = float(amplitude[resonance_band].mean())
    resonance_amplitude_idx = int(np.abs(amplitude - resonance_amplitude).argmin())

    # 3. reject an unclear chevron
    # A resonance band touching the edge of the amplitude window may extend beyond it,
    # so its centre is unreliable.
    if resonance_band[0] == 0 or resonance_band[-1] == n_amplitude - 1:
        raise ValueError(FIT_FAILED)
    # A second crossing is another group of exchanging amplitudes. Readouts are also
    # checked individually, since the combination can dilute it.
    masks = [exchange_idx_guess >= 0] + [
        find_population_exchanges(s, duration)[0] >= 0
        for s, w in zip(smooth, weights)
        if w
    ]
    if any(has_second_crossing(mask, resonance_amplitude_idx) for mask in masks):
        raise ValueError(FIT_FAILED)

    # 4. fit a cosine versus duration at the resonance amplitude
    # Over the first oscillation, seeded with the exchange at half a period.
    resonance_exchange_idx = int(exchange_idx_guess[resonance_amplitude_idx])
    resonance_revival_idx = int(revival_idx_guess[resonance_amplitude_idx])
    exchange_time = float(duration[resonance_exchange_idx])
    half_oscillation = (resonance_revival_idx - resonance_exchange_idx) // 2
    end = resonance_revival_idx + half_oscillation + 2
    trace = np.average(
        scaled_data[:, :end, resonance_amplitude_idx], axis=0, weights=weights
    )
    omega0 = np.pi / max(exchange_time, step)
    lower = [0, 0, np.pi / np.ptp(duration), -0.25 * np.pi / omega0]
    upper = [1, 1, np.pi / (2 * step), 0.25 * np.pi / omega0]
    p0 = np.clip(np.array([trace.mean(), np.ptp(trace) / 2, omega0, 0.0]), lower, upper)
    (_, _, omega, t0), _ = curve_fit(
        cosine, duration[:end], trace, p0=p0, bounds=(lower, upper), max_nfev=2000
    )
    period = 2 * np.pi / omega

    # 5. gate duration
    # CZ lasts until the return (full period), iSWAP until the exchange (half).
    periods = 1 if native == "CZ" else 0.5
    return resonance_amplitude, t0 + periods * period
