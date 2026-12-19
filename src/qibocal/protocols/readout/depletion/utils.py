r"""Residual photons in the readout resonator, measured by a Ramsey on the qubit.

The model and the procedure follow McClure et al., Phys. Rev. Applied 5, 011001 (2016)
(https://arxiv.org/abs/1503.01456), Eq. (1) and Fig. 2.

Conventions are the ones of :mod:`qibocal.calibration.dispersive`. In particular,
:math:`\chi = (\omega_r^{(1)} - \omega_r^{(0)}) / 2` is half the separation of the dressed
resonator frequencies, which is the same :math:`\chi` of the paper, where the cavity pull
is :math:`2\chi`. A photon in the resonator thus shifts the qubit frequency by
:math:`2\chi`.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from qibolab import Delay, Envelope, Platform, Pulse, PulseSequence, Readout
from scipy.optimize import curve_fit

from qibocal.auto.operation import QubitId
from qibocal.calibration import CalibrationPlatform
from qibocal.protocols.utils import angle_wrap

__all__ = [
    "FREEZE_DECAY",
    "N0_GRID",
    "SATURATION",
    "DispersiveConstants",
    "RamseyGuess",
    "ResidualPhotonsSequences",
    "fit_residual_photons",
    "fit_residual_photons_cost",
    "fix_decay",
    "photon_dephasing",
    "populating_readout",
    "residual_photons_model",
    "residual_photons_sequences",
    "saturated",
]

STATES = (0, 1)
"""Qubit states prepared before the first measurement."""

HZ_TO_RAD_NS = 2 * np.pi * 1e-9
"""Conversion of an ordinary frequency [Hz] to an angular rate [rad/ns]."""


def regularize_errors(error: npt.ArrayLike | None) -> npt.NDArray | None:
    """Replace non-positive errors with the smallest positive one.

    ``None`` is returned if no error is given, or none is positive, for an unweighted
    fit.
    """
    if error is None:
        return None
    error = np.asarray(error, dtype=float)
    positive = error[error > 0]
    if positive.size == 0:
        return None
    return np.where(error > 0, error, positive.min())


T2_GUESS = 10_000
"""Initial guess for the Ramsey coherence time [ns], if not calibrated."""


@dataclass
class DispersiveConstants:
    """Fixed parameters of the residual photons model, for a single qubit.

    All the frequencies are ordinary frequencies [Hz].
    """

    kappa: float
    r"""Loaded resonator linewidth :math:`\kappa / 2\pi` [Hz]."""
    chi: float
    r"""Dispersive shift :math:`\chi / 2\pi` [Hz]."""

    @classmethod
    def from_platform(
        cls, platform: CalibrationPlatform, qubit: QubitId
    ) -> "DispersiveConstants | None":
        """Collect the constants from the platform calibration, if calibrated."""
        resonator = platform.calibration.single_qubits[qubit].resonator
        if resonator.kappa is None or resonator.dispersive_shift is None:
            return None
        return cls(kappa=resonator.kappa, chi=resonator.dispersive_shift)


@dataclass
class RamseyGuess:
    """Initial guess for the Ramsey parameters, which are fitted."""

    detuning: float
    r"""Detuning :math:`\Delta / 2\pi` of the qubit from the drive [Hz].

    Its magnitude is the Ramsey ``detuning``, assuming the drive to be resonant with the
    qubit. Its sign depends on the phase convention of the electronics, since the
    detuning is implemented by the phase of the second :math:`\pi/2` pulse, thus both
    signs are tried by :func:`fit_residual_photons`.
    """
    t2: float
    r"""Ramsey coherence time :math:`T_2^* = 1 / \Gamma_2` [ns]."""
    calibrated: bool = False
    """Whether :attr:`t2` is the calibrated Ramsey coherence time.

    Only in this case the decay may be fixed, cf. :func:`fix_decay`.
    """

    @classmethod
    def from_platform(
        cls, platform: CalibrationPlatform, qubit: QubitId, detuning: float
    ) -> "RamseyGuess":
        """Guess from the platform calibration.

        ``detuning`` is the shift of the drive frequency [Hz], as in the Ramsey
        protocols. The coherence time is the Ramsey one, falling back on the spin echo
        one, and on :data:`T2_GUESS`.
        """
        calibration = platform.calibration.single_qubits[qubit]
        candidates = [calibration.t2, calibration.t2_spin_echo]
        valid = [
            (t2[0], source == 0)
            for source, t2 in enumerate(candidates)
            if t2 is not None and _positive(t2[0])
        ]
        t2, calibrated = valid[0] if valid else (T2_GUESS, False)
        return cls(detuning=-detuning, t2=t2, calibrated=calibrated)


FREEZE_DECAY = 20
r"""Default ratio of :math:`T_2^*` to the delay range, above which the decay is fixed.

From simulations with :math:`T_2^*` off by 30%, the fixed decay halves the error on
:math:`n_0` above this ratio, and is at most slightly worse in the worst case, a
Gaussian decay with an underestimated :math:`T_2^*`, cf. :func:`fix_decay`.
"""


SATURATION = 3.0
"""Photon dephasing above which the photons are not measured, cf. :func:`saturated`.

It leaves 5% of the Ramsey contrast.
"""


def photon_dephasing(n0: float, constants: DispersiveConstants) -> float:
    r"""Loss of Ramsey contrast caused by the photons, as an exponent.

    Once the resonator is empty, the photons leave the contrast reduced by
    :math:`e^{-d}`, with :math:`d = 4 n_0 \chi^2 / (\kappa^2 + 4 \chi^2)`, from the
    imaginary part of :math:`2 n_0 \chi \tau` in :func:`residual_photons_model`.
    """
    chi2 = 4 * constants.chi**2
    return float(n0 * chi2 / (constants.kappa**2 + chi2))


def saturated(n0: float, constants: DispersiveConstants) -> bool:
    """Whether the photons are too many to be measured by the Ramsey.

    Above :data:`SATURATION`, the contrast is lost within the first delays, and the
    photons are only constrained by the few points before it, such that the fitted
    value is unreliable.
    """
    return photon_dephasing(n0, constants) > SATURATION


def fix_decay(t: npt.ArrayLike, guess: RamseyGuess, ratio: float | None) -> bool:
    r"""Whether to fix the decay of the Ramsey, instead of fitting it.

    The photons are only sensed within a few :math:`1/\kappa`, while the decay over
    delays much shorter than :math:`T_2^*` is a slow envelope, nearly constant, which is
    absorbed by the fitted amplitude. Fitting :math:`\Gamma_2` and the stretch exponent
    there is not constrained by the data, and trades them with :math:`n_0`, increasing
    its error, while even a rough :math:`T_2^*` leaves a negligible bias.

    The decay is thus fixed to the calibrated :math:`T_2^*`, with an exponential decay,
    if it is at least ``ratio`` times the delay range. It is always fitted if ``ratio``
    is ``None``, or if :math:`T_2^*` is not calibrated.
    """
    t = np.asarray(t, dtype=float)
    if ratio is None or not guess.calibrated or t.size < 2:
        return False
    return bool(guess.t2 >= ratio * (t.max() - t.min()))


def _positive(value: float | None) -> bool:
    """Whether a calibrated value is positive and finite."""
    return value is not None and bool(np.isfinite(value)) and value > 0


def residual_photons_model(
    t: npt.ArrayLike,
    n0: float,
    phi0: float,
    offset: float,
    amplitude: float,
    detuning: float,
    decay: float,
    stretch: float,
    constants: DispersiveConstants,
) -> npt.NDArray:
    r"""Excited state probability after a Ramsey, during the resonator ring-down.

    It is Eq. (1) of McClure et al.

    .. math::

        S(t) = \frac{1}{2} \left[ 1 - \operatorname{Im} \left(
            e^{-(\Gamma_2 + i\Delta) t + i(\phi_0 - 2 n_0 \chi \tau)} \right) \right],
        \qquad
        \tau = \frac{1 - e^{-(\kappa + 2i\chi) t}}{\kappa + 2i\chi}

    with :math:`n_0` the photons in the resonator at the beginning of the Ramsey, and
    :math:`t` the delay between the two :math:`\pi/2` pulses [ns]. The real part of
    :math:`\chi\tau` is the ac-Stark shift, its imaginary part the measurement-induced
    dephasing.

    ``detuning`` is :math:`\Delta / 2\pi` [Hz], the detuning of the qubit from the
    drive, and ``decay`` is :math:`\Gamma_2` [1/ns].

    The exponential decay :math:`e^{-\Gamma_2 t}` is generalized to
    :math:`e^{-(\Gamma_2 t)^\beta}`, with the ``stretch`` exponent :math:`\beta`. Markovian
    dephasing gives :math:`\beta = 1`, while quasi-static, e.g. :math:`1/f` flux, noise
    gives a Gaussian decay, :math:`\beta = 2`. The model of McClure et al. is recovered
    for :math:`\beta = 1`. The readout imperfections are
    accounted for replacing the ideal ``1/2`` offset and amplitude of the oscillation by
    ``offset`` and ``amplitude``.

    Only the relative sign of :math:`\Delta` and :math:`\chi` is relevant, since a global
    sign is absorbed by :math:`\phi_0`.
    """
    t = np.asarray(t, dtype=float)
    return offset - amplitude * np.imag(
        np.exp(1j * phi0) * _response(t, n0, detuning, decay, stretch, constants)
    )


def _response(
    t: npt.NDArray,
    n0: float,
    detuning: float,
    decay: float,
    stretch: float,
    constants: DispersiveConstants,
) -> npt.NDArray:
    """Complex Ramsey signal, without the initial phase."""
    kappa = constants.kappa * HZ_TO_RAD_NS
    chi = constants.chi * HZ_TO_RAD_NS
    z = kappa + 2j * chi
    tau = -np.expm1(-z * t) / z if z != 0 else t.astype(complex)
    return np.exp(
        -((decay * t) ** stretch)
        - 1j * detuning * HZ_TO_RAD_NS * t
        - 2j * n0 * chi * tau
    )


STRETCH_GUESS = 1.5
"""Initial stretch exponent, halfway between exponential and Gaussian decays."""


N0_GRID = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 601)])
"""Photon numbers scanned to initialize the fit."""


def _linear_fit(
    t: npt.NDArray, y: npt.NDArray, weights: npt.NDArray, response: npt.NDArray
) -> tuple[float, npt.NDArray]:
    r"""Best offset and oscillation, for a given complex response.

    At fixed :math:`n_0`, :math:`\Delta` and :math:`\Gamma_2`, the model is linear in
    the offset and in :math:`A \cos\phi_0, A \sin\phi_0`. The weighted residuals are
    returned, together with the solution.
    """
    design = np.stack([np.ones_like(t), -response.imag, -response.real], axis=1)
    coeffs, *_ = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)
    residuals = np.sum(((design @ coeffs - y) * weights) ** 2)
    return float(residuals), coeffs


def fit_residual_photons(
    t: npt.ArrayLike,
    y: npt.ArrayLike,
    error: npt.ArrayLike | None,
    constants: DispersiveConstants,
    guess: RamseyGuess,
    fixed: bool = False,
    sign: int | None = None,
) -> tuple[list[float], list[float]]:
    r"""Fit the residual photons model, with :math:`\kappa` and :math:`\chi` fixed.

    The other parameters are fitted: :math:`n_0` and :math:`\phi_0`, the readout offset
    and amplitude, the detuning, the decay rate, and its stretch exponent. If ``fixed``,
    the decay is instead fixed to the exponential one of the guessed :math:`T_2^*`, and
    returned with no error (cf. :func:`fix_decay`).

    The information on :math:`n_0` is in the transient, within a few :math:`1/\kappa`,
    while the photons leave only a constant phase and contrast afterwards. The detuning
    is instead set by the whole trace, such that fitting it costs little precision, and
    removes the bias of a drifted qubit frequency. The same holds for the decay, as long
    as the delays resolve it, removing the bias of a miscalibrated coherence time.
    Similarly, the stretch exponent removes the bias of a non-exponential decay, which
    the measurement-induced dephasing would otherwise compensate.

    The fit is initialized by scanning :math:`n_0` on :data:`N0_GRID`, with the
    detuning and the decay from ``guess``, solving the remaining linear problem for each
    value (cf. :func:`_linear_fit`). It is then refined by a non-linear least squares,
    first with an exponential decay, and finally on all the parameters (or once, with
    the decay fixed). Both signs of the detuning are tried, keeping the best fit, unless
    ``sign`` selects one, starting from ``sign * guess.detuning``.

    Returns the parameters and their errors, in the order of
    :func:`residual_photons_model`.
    """
    popt, perr, _ = fit_residual_photons_cost(
        t, y, error, constants, guess, fixed=fixed, sign=sign
    )
    return popt, perr


def fit_residual_photons_cost(
    t: npt.ArrayLike,
    y: npt.ArrayLike,
    error: npt.ArrayLike | None,
    constants: DispersiveConstants,
    guess: RamseyGuess,
    fixed: bool = False,
    sign: int | None = None,
) -> tuple[list[float], list[float], float]:
    """Same as :func:`fit_residual_photons`, also returning the weighted residuals.

    They allow comparing the detuning signs across several traces.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = regularize_errors(error)
    weights = 1 / sigma if sigma is not None else np.ones_like(t)

    # detuning in MHz and decay in 1/us, for a better conditioning
    def model(x, n0, phi0, offset, amplitude, detuning, decay, stretch):
        return residual_photons_model(
            x,
            n0,
            phi0,
            offset,
            amplitude,
            detuning * 1e6,
            decay * 1e-3,
            stretch,
            constants,
        )

    # detunings beyond the Nyquist frequency of the delays are aliases [MHz]
    nyquist = 500 / np.min(np.diff(np.unique(t))) if len(np.unique(t)) > 1 else np.inf
    lower = [0, -np.inf, 0, 0, -nyquist, 0]
    upper = [np.inf, np.inf, 1, 1, nyquist, np.inf]
    options = {"sigma": sigma, "absolute_sigma": sigma is not None, "maxfev": 10000}
    decay = 1 / guess.t2

    def refine(detuning: float) -> tuple[float, npt.NDArray, npt.NDArray]:
        """Fit starting from a detuning guess, returning the cost and the result."""
        scan = [
            _linear_fit(t, y, weights, _response(t, n0, detuning, decay, 1, constants))
            for n0 in N0_GRID
        ]
        best = int(np.argmin([residuals for residuals, _ in scan]))
        offset, a_cos, a_sin = scan[best][1]
        p0 = [
            N0_GRID[best],
            float(np.arctan2(a_sin, a_cos)),
            float(np.clip(offset, 0, 1)),
            float(np.clip(np.hypot(a_cos, a_sin), 0, 1)),
            detuning * 1e-6,
        ]
        if fixed:
            popt, pcov = curve_fit(
                lambda x, *p: model(x, *p, decay * 1e3, 1.0),
                t,
                y,
                p0=p0,
                bounds=(lower[:-1], upper[:-1]),
                **options,
            )
            perr = np.sqrt(np.diag(pcov))
            popt = np.array([*popt, decay * 1e3, 1.0])
            perr = np.array([*perr, 0.0, 0.0])
        else:
            exponential, _ = curve_fit(
                lambda x, *p: model(x, *p, 1.0),
                t,
                y,
                p0=[*p0, decay * 1e3],
                bounds=(lower, upper),
                **options,
            )
            popt, pcov = curve_fit(
                model,
                t,
                y,
                p0=[*exponential, STRETCH_GUESS],
                bounds=([*lower, 1], [*upper, 2]),
                **options,
            )
            perr = np.sqrt(np.diag(pcov))
        cost = float(np.sum(((model(t, *popt) - y) * weights) ** 2))
        return cost, popt, perr

    # the sign of the detuning depends on the phase convention of the electronics,
    # while only its relative sign with the dispersive shift is physical
    signs = (1, -1) if sign is None else (sign,)
    cost, popt, perr = min(
        (refine(s * guess.detuning) for s in signs), key=lambda fit: fit[0]
    )
    popt[1] = angle_wrap(popt[1])
    scale = np.array([1, 1, 1, 1, 1e6, 1e-3, 1])
    return (popt * scale).tolist(), (perr * scale).tolist(), cost


@dataclass
class ResidualPhotonsSequences:
    """Sequences of the residual photons experiment, with the handles to sweep them.

    The same delays are shared by the sequences of both states, so that a single
    sweeper acts on all of them.
    """

    sequences: dict[int, PulseSequence]
    """Sequence for each prepared state."""
    ramsey: list[Delay]
    """Delays between the two :math:`\\pi/2` pulses."""
    phase: list[Pulse]
    """Second :math:`\\pi/2` pulses, whose phase implements the Ramsey detuning."""
    relax: list[Delay]
    """Delays between the end of the first measurement and the Ramsey."""
    populate: dict[int, dict[QubitId, Readout]]
    """First measurement, populating the resonator, for each state and qubit."""
    offset: dict[QubitId, float]
    """Ring-down time before the Ramsey, in addition to the relax delay [ns].

    It is the time between the end of the probe and the end of the first measurement,
    i.e. the remaining acquisition time, including the time of flight.
    """
    measure: dict[int, dict[QubitId, Readout]]
    """Final measurement of the qubit, for each state and qubit."""


def residual_photons_sequences(
    platform: Platform,
    targets: list[QubitId],
    relax: float,
    buffer: float,
    amplitude: float | None = None,
    duration: float | None = None,
    envelope: Envelope | None = None,
) -> ResidualPhotonsSequences:
    r"""Sequences of the residual photons experiment.

    For each qubit, and each prepared state:

    .. code-block:: text

        drive:        [RX] ------------ relax -- RX90 -- wait -- RX90(phase)
        acquisition:  ---- [populate] - relax ------------ wait --------------- buffer -- MZ

    The first measurement is the native one, populating the resonator, possibly with
    the probe ``amplitude``, ``duration`` [ns] and ``envelope`` replaced (cf.
    :func:`populating_readout`). ``relax`` [ns] is the wait time after the end of the
    first measurement, before the Ramsey, and ``buffer`` [ns] separates the Ramsey from
    the final measurement, to empty the resonator before it.

    The drive frequency is not altered, since it would also detune the preparation of
    :math:`\ket{1}`: the Ramsey detuning is implemented by the phase of the second
    :math:`\pi/2` pulse, swept together with the delay.
    """
    sequences = {state: PulseSequence() for state in STATES}
    ramsey: list[Delay] = []
    phase: list[Pulse] = []
    relax_delays: list[Delay] = []
    populate: dict[int, dict[QubitId, Readout]] = {state: {} for state in STATES}
    measure: dict[int, dict[QubitId, Readout]] = {state: {} for state in STATES}
    offset: dict[QubitId, float] = {}

    for qubit in targets:
        natives = platform.natives.single_qubit[qubit]
        drive = platform.qubits[qubit].drive
        acquisition = platform.qubits[qubit].acquisition
        rx = natives.RX()
        rx90 = natives.R(theta=np.pi / 2)
        # distinct pulses, whose phase is swept
        second = PulseSequence([(ch, pulse.new()) for ch, pulse in rx90])
        phase += [pulse for _, pulse in second]
        wait = [Delay(duration=0), Delay(duration=0)]
        rest = [Delay(duration=relax), Delay(duration=relax)]
        ramsey += wait
        relax_delays += rest

        for state in STATES:
            native = natives.MZ()[0][1]
            m1 = populating_readout(native, amplitude, duration, envelope)
            m2 = native.new()
            # the Ramsey starts after both the probe and the acquisition
            start = max(m1.duration, m1.probe.duration)
            offset[qubit] = start - m1.probe.duration
            populate[state][qubit] = m1
            measure[state][qubit] = m2

            sequence = PulseSequence()
            if state == 1:
                sequence += rx
                sequence.append((acquisition, Delay(duration=rx.duration)))
            sequence.append((acquisition, m1))
            sequence.append((acquisition, Delay(duration=start - m1.duration)))
            sequence.append((drive, Delay(duration=start)))
            sequence.append((drive, rest[0]))
            sequence.append((acquisition, rest[1]))
            sequence += rx90
            sequence.append((drive, wait[0]))
            sequence += second
            sequence.append(
                (acquisition, Delay(duration=rx90.duration + second.duration))
            )
            sequence.append((acquisition, wait[1]))
            sequence.append((acquisition, Delay(duration=buffer)))
            sequence.append((acquisition, m2))
            sequences[state] += sequence

    return ResidualPhotonsSequences(
        sequences=sequences,
        ramsey=ramsey,
        phase=phase,
        relax=relax_delays,
        populate=populate,
        offset=offset,
        measure=measure,
    )


def populating_readout(
    native: Readout,
    amplitude: float | None = None,
    duration: float | None = None,
    envelope: Envelope | None = None,
) -> Readout:
    """First measurement, populating the resonator.

    It is a new copy of the ``native`` readout, with the probe ``amplitude``,
    ``duration`` [ns] and ``envelope`` replaced, if given. The acquisition is kept, to
    preserve its calibration, even if its result is not used.

    Only the first measurement is altered, so that the final one is always the
    calibrated readout.
    """
    replace = {"amplitude": amplitude, "duration": duration, "envelope": envelope}
    probe = native.probe.model_copy(
        update={key: value for key, value in replace.items() if value is not None}
    )
    return native.model_copy(update={"probe": probe}).new()
