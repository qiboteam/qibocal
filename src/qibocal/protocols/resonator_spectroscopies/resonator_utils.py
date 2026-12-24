import logging
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
import scipy.constants
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, leastsq, minimize

from qibocal.auto.operation import Results

from ..plotting import (
    FIT_WIDTH,
    FREQUENCY_GHZ,
    PHASE_RAD,
    REFERENCE_COLOR,
    SIGNAL,
    data_trace,
    fit_trace,
    transparent,
)
from ..utils import (
    DELAY_FIT_PERCENTAGE,
    DISTANCE_XY,
    DISTANCE_Z,
    FeatExtractionError,
    PowerLevel,
    clustering,
    lorentzian_with_linear_background,
    merging,
    minmax_scaling,
    peaks_finder,
    reshaping_raw_signal,
    table_dict,
    table_html,
)

logger = logging.getLogger(__name__)

PHASES_THRESHOLD_PERCENTAGE = 80
r"""Threshold percentage to ensure the phase data covers a significant portion of the full 2 :math:\pi circle."""
STD_DEV_GAUSSIAN_KERNEL = 30
"""Standard deviation for the Gaussian kernel."""
PHASE_ELEMENTS = 5
"""Number of values to better guess :math:`\theta` (in rad) in the phase fit function."""


S21_SLOPE_PRIOR = 0.1
"""Width of the Gaussian prior on the magnitude slope of the S21 environment.

It is the relative change of the background magnitude across the whole frequency
span, i.e. the prior on the slope :math:`a` has a width ``S21_SLOPE_PRIOR / span``.
"""


def s21_environment(
    frequencies: NDArray,
    resonance: float,
    amplitude: float = 1.0,
    alpha: float = 0.0,
    tau: float = 0.0,
    slope: float = 0.0,
) -> NDArray:
    r"""Environment of the S21 notch resonator model.

    A complex gain, :math:`A (1 + a (f - f_r)) e^{i\alpha} e^{-2\pi i (f - f_r) \tau}`,
    with a magnitude linear in the frequency.

    Both the slope and the phase shift are referenced to the resonance: :math:`\alpha`
    is the phase of the background at :math:`f_r`. Referenced to :math:`f = 0`, it
    would be extrapolated far from the data, and inherit an uncertainty
    :math:`2\pi f_r \sigma_\tau` from the cable delay.
    """
    return (
        amplitude
        * (1 + slope * (frequencies - resonance))
        * np.exp(1j * alpha)
        * np.exp(-2 * np.pi * 1j * (frequencies - resonance) * tau)
    )


class AcquisitionWindow(NamedTuple):
    """Timing of a rectangular probe and of its acquisition, at the digitizer [s].

    Times are measured from the arrival of the probe front.
    """

    start: float
    """Start of the acquisition, i.e. acquisition delay minus time of flight."""
    duration: float
    """Length of the acquisition."""
    probe: float
    """Probe duration."""


def _integral_exp(s: NDArray, a: float, b: float) -> NDArray:
    r""":math:`\int_a^b e^{-s t} dt`, for complex rates ``s``, zero if :math:`b \le a`."""
    if b <= a:
        return np.zeros_like(s)
    return (np.exp(-s * a) - np.exp(-s * b)) / s


def window_average(
    frequencies: NDArray,
    resonance: float,
    q_loaded: float,
    q_coupling: float,
    phi: float,
    window: AcquisitionWindow,
) -> NDArray:
    r"""Ideal notch resonator response, averaged over the acquisition window.

    A rectangular probe of duration :math:`T_p` reaches the digitizer at :math:`t = 0`.
    The resonator field relaxes towards its steady state at the complex rate
    :math:`s = \kappa/2 + 2\pi i (f - f_r)`, which is the pole of the steady resonant
    term :math:`R` of :func:`s21`: indeed :math:`1 + 2 i Q_l (f/f_r - 1) = 2 s/\kappa`.
    The transmitted field, normalized to the environment, is then

    .. math::

        o(t) = \begin{cases}
            0 & t < 0 \\
            1 - R \left(1 - e^{-s t}\right) & 0 \le t \le T_p \\
            - R \left(1 - e^{-s T_p}\right) e^{-s (t - T_p)} & t > T_p
        \end{cases}

    and it is averaged over :math:`[t_0, t_0 + T_a]`, in closed form. For a probe long
    compared to :math:`1/\kappa`, the average tends to the steady state :math:`1 - R`.
    """
    resonant = (q_loaded / np.abs(q_coupling)) * np.exp(1j * phi)
    resonant = resonant / (1 + 2j * q_loaded * (frequencies / resonance - 1))
    rate = np.pi * resonance / q_loaded + 2j * np.pi * (frequencies - resonance)
    start, end, probe = window.start, window.start + window.duration, window.probe
    # ring-up, during the probe
    up_start, up_end = max(start, 0.0), min(end, probe)
    ringup = max(up_end - up_start, 0.0) * (1 - resonant) + resonant * _integral_exp(
        rate, up_start, up_end
    )
    # ring-down, after the probe end, with time shifted to the probe end
    down_start = max(start, probe)
    ringdown = (
        -resonant
        * (1 - np.exp(-rate * probe))
        * _integral_exp(rate, down_start - probe, end - probe)
    )
    return (ringup + ringdown) / window.duration


def s21(
    frequencies: NDArray,
    resonance: float,
    q_loaded: float,
    q_coupling: float,
    phi: float = 0.0,
    amplitude: float = 1.0,
    alpha: float = 0.0,
    tau: float = 0.0,
    slope: float = 0.0,
    *,
    window: AcquisitionWindow | None = None,
) -> NDArray:
    r"""Full model of the S21 notch resonator based on eq. (1) described in:
    "Efficient and robust analysis of complex scattering data under noise in microwave resonators"
    (https://doi.org/10.1063/1.4907935) by S. Probst et al and on eq. (E.1) described in:
    "The Physics of Superconducting Microwave Resonators"
    (https://doi.org/10.7907/RAT0-VM75) by J. Gao.

    The equation is split into two parts describing the ideal resonator and the environment,
    cf. :func:`s21_environment`.

    The coupling quality factor is complex, :math:`Q_c = |Q_c| e^{-i\phi}`, thus the
    internal one is :math:`1/Q_i = 1/Q_l - \cos\phi / |Q_c|`, cf. :func:`q_internal`.

    Args:
        frequencies (NDArray[float]): frequencies (Hz) at which the measurement was taken.
        resonance (float): resonance frequency (Hz).
        q_loaded (float): loaded quality factor.
        q_coupling (float): magnitude :math:`|Q_c|` of the coupling quality factor.
        phi (float): argument of the coupling quality factor, from the impedance mismatch
            (Fano interference).
        amplitude (float): accounts for additional attenuation/amplification present in the setup.
        alpha (float): phase of the background at the resonance frequency.
        tau (float): cable delay caused by the length of the cable and finite speed of light.
        slope (float): linear slope (1/Hz) of the background magnitude, around the resonance.
        window (AcquisitionWindow | None): timing of the probe and of its acquisition.
            If given, the resonator response is averaged over the acquisition window,
            cf. :func:`window_average`. Otherwise, it is the steady state.

    Returns:
        S21 resonance profile array (NDArray) of a notch resonator.
    """
    environment = s21_environment(frequencies, resonance, amplitude, alpha, tau, slope)
    if window is not None:
        return environment * window_average(
            frequencies, resonance, q_loaded, q_coupling, phi, window
        )
    return environment * (
        1
        - ((q_loaded / (np.abs(q_coupling))) * np.exp(1j * phi))
        / (1 + 2j * q_loaded * (frequencies / resonance - 1))
    )


def s21_refine(
    frequencies: NDArray,
    z: NDArray,
    parameters: list[float],
    slope_prior: float | None = S21_SLOPE_PRIOR,
    window: AcquisitionWindow | None = None,
) -> tuple[NDArray, NDArray]:
    r"""Least-squares refinement of the full :func:`s21` model.

    All the parameters, including the magnitude slope, are fitted to the complex
    data, starting from ``parameters`` (e.g. the algebraic estimate, with a zero
    slope).

    The slope is partly degenerate with the Fano angle and the loaded quality
    factor: the tails of an asymmetric resonance are themselves antisymmetric in
    the magnitude. Thus a Gaussian prior centered on zero, of relative width
    ``slope_prior`` across the frequency span, favours a small slope: it is
    negligible when the data constrain the slope, and it stabilizes the fit when
    they do not. The prior is weighted by the noise level, estimated from the
    residuals of a first unconstrained pass. ``slope_prior=None`` fixes the slope
    to zero, i.e. a constant environment.

    The uncertainties are from the Jacobian at the optimum, scaled by the
    residual variance, since the data carry no point-wise errors.

    With a ``window``, the model is averaged over the acquisition, cf. :func:`s21`.

    Returns:
        The refined parameters and their uncertainties.
    """
    refined, perr, _, _ = _s21_least_squares(
        frequencies, z, parameters, slope_prior, window
    )
    return refined, perr


def _s21_least_squares(
    frequencies: NDArray,
    z: NDArray,
    parameters: list[float],
    slope_prior: float | None,
    window: AcquisitionWindow | None,
) -> tuple[NDArray, NDArray, NDArray, float]:
    """Implementation of :func:`s21_refine`.

    Also returns the covariance of the parameters, and the final cost.
    """
    p0 = np.array(parameters, dtype=float)
    if len(p0) == 7:
        p0 = np.append(p0, 0.0)
    span = np.ptp(frequencies)
    scale = np.mean(np.abs(z))
    kappa = p0[0] / abs(p0[1])
    # natural steps of the parameters, such that the optimizer moves O(1) values
    step = np.array(
        [
            kappa / 10,
            abs(p0[1]) / 10,
            abs(p0[2]) / 10,
            0.1,
            abs(p0[4]) / 10,
            0.1,
            1 / span / 10,
            1 / span / 10,
        ]
    )
    free = np.ones(8, dtype=bool)
    if slope_prior is None:
        free[7] = False
    noise = [None]

    def full(u):
        p = p0.copy()
        p[free] += u * step[free]
        return p

    def resid(u):
        p = full(u)
        r = (s21(frequencies, *p, window=window) - z) / scale
        out = [r.real, r.imag]
        if free[7] and noise[0] is not None:
            out.append([p[7] * span / slope_prior * noise[0]])
        return np.concatenate(out)

    u0 = np.zeros(free.sum())
    sol = least_squares(resid, u0, x_scale="jac", method="lm")
    if free[7]:
        n = 2 * len(frequencies)
        noise[0] = np.sqrt(np.sum(sol.fun[:n] ** 2) / (n - free.sum()))
        sol = least_squares(resid, sol.x, x_scale="jac", method="lm")
    n = 2 * len(frequencies)
    variance = np.sum(sol.fun[:n] ** 2) / (n - free.sum())
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * variance
    covariance = np.zeros((8, 8))
    covariance[np.ix_(free, free)] = cov * np.outer(step[free], step[free])
    perr = np.sqrt(np.abs(np.diag(covariance)))
    refined = full(sol.x)
    # the phase shift is only defined modulo 2π
    refined[5] = periodic_boundary(refined[5])
    return refined, perr, covariance, float(sol.cost)


def _refinement_valid(frequencies: NDArray, p: NDArray, perr: NDArray) -> bool:
    """Whether a refined model is physical, and inside the frequency window."""
    return bool(
        np.all(np.isfinite(p))
        and np.all(np.isfinite(perr))
        and p[1] > 0
        and np.min(frequencies) < p[0] < np.max(frequencies)
    )


def time_of_flight_calibrated(data, qubit) -> bool:
    """Whether the time of flight was calibrated when the data were acquired."""
    return (getattr(data, "time_of_flight", None) or {}).get(qubit) is not None


def acquisition_window(data, qubit) -> AcquisitionWindow | None:
    """Acquisition window of a spectroscopy, if recorded, cf. :class:`AcquisitionWindow`.

    The probe is rectangular and acquired for its whole duration. The acquisition
    starts at the acquisition delay minus the time of flight, after the arrival of the
    probe front. If the time of flight was not calibrated, the delay is assumed to
    compensate it exactly, i.e. the acquisition starts with the probe arrival. Data
    acquired before the window was recorded return ``None``, i.e. the steady state.
    """
    duration = getattr(data, "duration", None)
    delays = getattr(data, "acquisition_delay", None) or {}
    if duration is None or qubit not in delays:
        return None
    start = (
        delays[qubit] - data.time_of_flight[qubit]
        if time_of_flight_calibrated(data, qubit)
        else 0.0
    )
    nano = scipy.constants.nano
    return AcquisitionWindow(
        start=start * nano, duration=duration * nano, probe=duration * nano
    )


def window_decomposition(
    frequencies: NDArray, parameters: list[float], window: AcquisitionWindow | None
) -> tuple[float, NDArray]:
    r"""Probe and resonator weights of the windowed response, :math:`N = a - R B`.

    The transmitted field, normalized to the environment, is
    :math:`o(t) = p(t) - R\,g(t)`: :math:`p` is the probe (1 while it is on), and
    :math:`g` the build-up and decay of the resonator, normalized to its steady state,
    cf. :func:`window_average`. Its average over the window is linear in the steady
    resonant term :math:`R`, with weights :math:`a = \langle p \rangle`, the fraction
    of the window inside the probe, and :math:`B = \langle g \rangle`, which depends on
    the frequency through the pole :math:`s`. Without a window, :math:`a = B = 1`.
    """
    if window is None:
        return 1.0, np.ones_like(frequencies, dtype=complex)
    resonance, q_loaded, q_coupling, phi = parameters[:4]
    resonant = (q_loaded / np.abs(q_coupling)) * np.exp(1j * phi)
    resonant = resonant / (1 + 2j * q_loaded * (frequencies / resonance - 1))
    average = window_average(frequencies, resonance, q_loaded, q_coupling, phi, window)
    # with no resonant term, the average is the probe weight alone
    probe = float(
        np.real(
            window_average(frequencies[:1], resonance, q_loaded, np.inf, 0.0, window)
        )[0]
    )
    return probe, (probe - average) / resonant


def q_internal(parameters: list[float]) -> float:
    r"""Internal quality factor, :math:`1/Q_i = 1/Q_l - \cos\phi/|Q_c|`.

    Following :cite:p:`Probst2015`, with the complex :math:`Q_c = |Q_c| e^{-i\phi}`.
    It is negative or infinite for an unphysical fit, cf. :func:`s21_physical`.
    """
    _, q_loaded, q_coupling, phi = parameters[:4]
    inverse = 1 / q_loaded - np.cos(phi) / np.abs(q_coupling)
    return np.inf if inverse == 0 else float(1 / inverse)


PHYSICAL_SIGNIFICANCE = 2.0
"""Standard deviations by which the internal losses must be negative to flag a fit."""


def internal_losses(parameters: list[float]) -> float:
    r"""Internal losses :math:`1/Q_i = 1/Q_l - \cos\phi/|Q_c|`, cf. :func:`q_internal`.

    Unlike :math:`Q_i`, they are well behaved for an overcoupled resonator, where they
    approach zero, and their uncertainty is symmetric.
    """
    _, q_loaded, q_coupling, phi = parameters[:4]
    return float(1 / q_loaded - np.cos(phi) / np.abs(q_coupling))


def s21_physical(parameters: list[float], error: float = 0.0) -> bool:
    r"""Whether the internal losses are not significantly negative.

    Negative losses, :math:`Q_l \cos\phi > |Q_c|`, mean that the steady-state circle
    encloses the origin, and its phase winds by :math:`2\pi` across the resonance. A
    miscalibrated time of flight, or probe duration, may result in such a fit, since
    the timing trades off against the linewidth. For a strongly overcoupled resonator,
    the losses are close to zero, and the noise alone may make them negative: thus
    they are only flagged beyond :data:`PHYSICAL_SIGNIFICANCE` times their
    uncertainty ``error``, cf. :func:`s21_derived`.
    """
    return internal_losses(parameters) >= -PHYSICAL_SIGNIFICANCE * error


def s21_derived(
    parameters: list[float], covariance: NDArray
) -> dict[str, tuple[float, float]]:
    """Linewidth and internal quality factor, with uncertainties.

    The uncertainties are propagated linearly, with the full covariance of the fit,
    since the quality factors are strongly correlated.

    Returns:
        The values and uncertainties of the linewidth ``kappa`` (:math:`\\kappa/2\\pi`,
        in Hz), of the internal quality factor ``q_internal``, and of its inverse
        ``internal_losses``, cf. :func:`internal_losses`.
    """
    resonance, q_loaded, q_coupling, phi = parameters[:4]
    covariance = np.asarray(covariance)[:4, :4]
    kappa = resonance / q_loaded
    grad_kappa = np.array([1 / q_loaded, -resonance / q_loaded**2, 0.0, 0.0])
    q_i = q_internal(parameters)
    # 1/Qi = 1/QL - cos(phi)/|Qc|, thus dQi = -Qi^2 d(1/Qi)
    grad_inverse = np.array(
        [
            0.0,
            -1 / q_loaded**2,
            np.sign(q_coupling) * np.cos(phi) / q_coupling**2,
            np.sin(phi) / np.abs(q_coupling),
        ]
    )
    grad_q_i = -(q_i**2) * grad_inverse if np.isfinite(q_i) else np.zeros(4)

    def error(grad):
        return float(np.sqrt(max(grad @ covariance @ grad, 0.0)))

    return {
        "kappa": (float(kappa), error(grad_kappa)),
        "q_internal": (q_i, error(grad_q_i)),
        "internal_losses": (internal_losses(parameters), error(grad_inverse)),
    }


WINDOW_STARTS = (1.0, 0.75, 0.55, 0.4, 0.3)
"""Starting linewidths of the windowed fit, relative to the steady-state one.

A short acquisition broadens the resonance, hence the steady-state fit overestimates
the linewidth, by up to a few times for probes of about :math:`2/\\kappa`.
"""


def _window_fit(
    frequencies: NDArray,
    z: NDArray,
    start: list[float],
    slope_prior: float | None,
    window: AcquisitionWindow,
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Windowed least squares, from several starting linewidths.

    The steady-state estimate ``start`` is broadened by the window, thus each start
    rescales its loaded quality factor by one of :data:`WINDOW_STARTS`, and the solution
    with the lowest cost is kept. ``None`` is returned if none of them succeeds.

    Returns:
        The parameters, their uncertainties and covariance.
    """
    best = None
    for factor in WINDOW_STARTS:
        p0 = np.array(start, dtype=float)
        p0[1] /= factor
        try:
            p, perr, cov, cost = _s21_least_squares(
                frequencies, z, p0, slope_prior, window
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if _refinement_valid(frequencies, p, perr) and (best is None or cost < best[3]):
            best = (p, perr, cov, cost)
    return None if best is None else best[:3]


class S21Fit(NamedTuple):
    """Result of :func:`s21_fit`."""

    frequency: float
    """Resonance frequency [Hz]."""
    parameters: list[float]
    """Model parameters, i.e. the arguments of :func:`s21`."""
    errors: list[float]
    """Uncertainties of the parameters."""
    covariance: list[list[float]]
    """Covariance of the parameters, zero for the algebraic estimate."""


def s21_fit(
    data: NDArray,
    resonator_type=None,
    fit=None,
    slope_prior=S21_SLOPE_PRIOR,
    window: AcquisitionWindow | None = None,
) -> S21Fit | None:
    """
    Calibrates the S21 profile of a notch resonator, based on https://github.com/qkitgroup/qkit.

    The algebraic estimate (cable delay, circle and phase fits) is refined by a least
    squares fit of the full model, including a linear slope of the background magnitude,
    cf. :func:`s21_refine`. If the refinement fails, the algebraic estimate is returned,
    with no slope and zero uncertainties.

    The algebraic estimate assumes the steady state, whose normalized response is a
    circle. With a ``window``, the steady-state result is the starting point of a final
    fit of the model averaged over the acquisition window, cf. :func:`window_average`
    and :func:`_window_fit`. Since the steady-state linewidth is biased by the window,
    ``None`` is returned if the windowed fit fails.

        Args:
            data (NDArray[complex]): S21 scattering matrix element.
            slope_prior (float | None): relative width of the prior on the magnitude slope,
                cf. :data:`S21_SLOPE_PRIOR`. If ``None``, the environment is constant.
            window (AcquisitionWindow | None): timing of the probe and its acquisition.
        Returns:
            The resonance frequency, the model parameters, their uncertainties and
            covariance, cf. :class:`S21Fit`.

    A warning is logged if the fit is unphysical, cf. :func:`s21_physical`.
    """
    f_data = data.freq
    z_data = np.abs(data.signal) * np.exp(1j * data.phase)

    num_points = int(len(f_data) * DELAY_FIT_PERCENTAGE / 100)
    tau = cable_delay(f_data, data.phase, num_points)
    z_1 = remove_cable_delay(f_data, z_data, tau)

    z_c, r_0 = circle_fit(z_1)
    z_2 = z_1 - z_c

    phases = np.unwrap(np.angle(z_2))

    resonance, q_loaded, theta = phase_fit(f_data, phases)
    beta = periodic_boundary(theta - np.pi)
    off_resonant_point = z_c + r_0 * np.cos(beta) + 1j * r_0 * np.sin(beta)

    amplitude = np.abs(off_resonant_point)
    alpha = np.angle(off_resonant_point)
    phi = periodic_boundary(beta - alpha)
    # the normalized diameter is Q_l/|Q_c|
    r_0_norm = r_0 / amplitude
    q_coupling = q_loaded / (2 * r_0_norm)
    # the off-resonant point has the phase of the background at f = 0, since the
    # whole delay was removed: reference it to the resonance, cf. s21_environment
    alpha = periodic_boundary(alpha - 2 * np.pi * resonance * tau)

    model_parameters = [
        resonance,
        q_loaded,
        q_coupling,
        phi,
        amplitude,
        alpha,
        tau,
        0.0,
    ]
    perr = np.zeros(8)
    covariance = np.zeros((8, 8))

    try:
        refined, refined_err, refined_cov, _ = _s21_least_squares(
            f_data, z_data, model_parameters, slope_prior, None
        )
    except (ValueError, np.linalg.LinAlgError):
        logger.warning("S21 least-squares refinement failed: algebraic estimate kept.")
    else:
        if _refinement_valid(f_data, refined, refined_err):
            model_parameters, perr, covariance = refined, refined_err, refined_cov
        else:
            logger.warning(
                "S21 least-squares refinement is unphysical: algebraic estimate kept."
            )

    if window is not None:
        windowed = _window_fit(f_data, z_data, model_parameters, slope_prior, window)
        if windowed is None:
            logger.warning("S21 windowed fit failed: no result.")
            return None
        model_parameters, perr, covariance = windowed

    model_parameters = [float(p) for p in model_parameters]
    losses_error = s21_derived(model_parameters, covariance)["internal_losses"][1]
    if not s21_physical(model_parameters, losses_error):
        logger.warning(
            "Unphysical S21 fit, with negative internal losses: check the time of "
            "flight and the probe duration."
        )
    return S21Fit(
        model_parameters[0],
        model_parameters,
        [float(e) for e in perr],
        np.asarray(covariance, dtype=float).tolist(),
    )


def spectroscopy_plot(data, qubit, fit: Results = None):
    figures = []
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.1,
        vertical_spacing=0.1,
    )
    qubit_data = data[qubit]
    fitting_report = ""
    frequencies = qubit_data.freq
    signal = qubit_data.signal

    phase = qubit_data.phase
    fig.add_trace(
        data_trace(
            frequencies * scipy.constants.nano,
            signal,
            index=0,
            name="Signal",
            legendgroup="Signal",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        data_trace(
            frequencies * scipy.constants.nano,
            phase,
            index=1,
            name="Phase",
            legendgroup="Phase",
        ),
        row=1,
        col=2,
    )

    freqrange = np.linspace(
        min(frequencies),
        max(frequencies),
        2 * len(frequencies),
    )

    if fit is not None:
        params = fit.fitted_parameters[qubit]
        fig.add_trace(
            fit_trace(
                freqrange * scipy.constants.nano,
                lorentzian_with_linear_background(freqrange, *params),
                index=0,
                name="Signal fit",
                legendgroup="Signal",
            ),
            row=1,
            col=1,
        )

        if data.power_level == PowerLevel.low:
            label = "Dressed Resonator Frequency [Hz]"
            freq = fit.frequency
        else:
            label = "Bare Resonator Frequency [Hz]"
            freq = fit.bare_frequency

        if data.amplitudes[qubit] is not None:
            labels = [label, "Amplitude"]
            values = [freq[qubit], data.amplitudes[qubit]]

            fitting_report = table_html(
                table_dict(
                    qubit,
                    labels,
                    values,
                )
            )

    fig.update_layout(
        showlegend=True,
        xaxis_title=FREQUENCY_GHZ,
        yaxis_title=SIGNAL,
        xaxis2_title=FREQUENCY_GHZ,
        yaxis2_title=PHASE_RAD,
    )
    figures.append(fig)

    return figures, fitting_report


WINDOW_FACTOR_MIN = 0.3
"""Smallest window factor :math:`|B|` divided out in the calibrated figure.

Below it, the window is too short compared to :math:`1/\\kappa`, and dividing it out
mostly amplifies the noise, cf. :func:`s21_spectroscopy_plot`.
"""


def _stacked_figure(rows: int) -> go.Figure:
    """Complex plane on the left, and ``rows`` panels sharing the frequency on the right.

    The panels on the right have their vertical axes on the right, to leave the gap
    between the columns empty.
    """
    specs = [[{"rowspan": rows}, {}]] + [[None, {}] for _ in range(rows - 1)]
    fig = make_subplots(
        rows=rows,
        cols=2,
        column_widths=[0.45, 0.55],
        horizontal_spacing=0.04,
        vertical_spacing=0.03,
        specs=specs,
    )
    fig.update_xaxes(scaleanchor="y", scaleratio=1, title="Real [a.u.]", row=1, col=1)
    fig.update_yaxes(
        scaleanchor="x", scaleratio=1, title="Imaginary [a.u.]", row=1, col=1
    )
    for row in range(1, rows + 1):
        fig.update_yaxes(side="right", row=row, col=2)
        fig.update_xaxes(matches="x2", showticklabels=row == rows, row=row, col=2)
    fig.update_xaxes(title=FREQUENCY_GHZ, row=rows, col=2)
    fig.update_layout(
        height=230 * rows + 120, showlegend=True, legend={"x": 1.09, "y": 1}
    )
    return fig


def _complex_traces(
    fig: go.Figure,
    frequencies: NDArray,
    z: NDArray,
    names: tuple[str, str, str],
    fit: bool,
    suffix: str | None = None,
    phase: NDArray | None = None,
    **kwargs,
):
    """Complex plane, magnitude and phase of ``z``, as data or as a fitted curve.

    ``phase`` overrides the unwrapped phase of ``z``, cf. :func:`_aligned_phase`.
    """
    trace = fit_trace if fit else data_trace
    if suffix is None:
        suffix = " fit" if fit else ""
    freq = frequencies * scipy.constants.nano
    values = (
        (z.real, z.imag),
        (freq, np.abs(z)),
        (freq, np.unwrap(np.angle(z)) if phase is None else phase),
    )
    for index, ((x, y), name, (row, col)) in enumerate(
        zip(values, names, [(1, 1), (1, 2), (2, 2)])
    ):
        options = {"index": index, "name": name + suffix, "legendgroup": name}
        fig.add_trace(trace(x, y, **(options | kwargs)), row=row, col=col)


def _aligned_phase(
    frequencies: NDArray, z: NDArray, grid: NDArray, curve: NDArray
) -> NDArray:
    """Phase of the data ``z``, on the same branch as the fitted ``curve``.

    Unwrapping the data and the curve separately may leave them :math:`2\\pi` apart,
    e.g. across a deep dip, where the data phase jumps faster than the sampling can
    follow. Instead, the data phase is the curve phase plus the angle between them.
    """
    reference = np.interp(frequencies, grid, np.unwrap(np.angle(curve)))
    return reference + np.angle(z * np.exp(-1j * reference))


def _s21_report(data, qubit, fit: Results, window: AcquisitionWindow | None) -> str:
    """Fitting table of the s21 model, with the acquisition window and warnings."""
    params = fit.fitted_parameters[qubit]
    errors = getattr(fit, "error_fit_parameters", {}).get(qubit)
    if errors is None or len(errors) != len(params):
        errors = [0.0] * len(params)
    if data.power_level == PowerLevel.low:
        label, freq = "Dressed Resonator Frequency [Hz]", fit.frequency
    else:
        label, freq = "Bare Resonator Frequency [Hz]", fit.bare_frequency
    q_i = (q_internal(params), getattr(fit, "q_internal_error", {}).get(qubit, 0.0))
    kappa = (
        params[0] / params[1],
        getattr(fit, "kappa_error", {}).get(qubit, 0.0),
    )
    labels = [
        label,
        "Loaded Quality Factor",
        "Internal Quality Factor",
        "Coupling Quality Factor |Qc|",
        "Linewidth κ/2π [Hz]",
        "Fano Interference φ [rad]",
        "Amplitude [a.u.]",
        "Phase Shift at Resonance [rad]",
        "Electronic Delay [s]",
        "Magnitude Slope [1/Hz]",
    ]
    values = [
        (freq[qubit], errors[0]),
        (params[1], errors[1]),
        q_i,
        (params[2], errors[2]),
        kappa,
        *zip(params[3:8], errors[3:8]),
    ]
    report = table_html(table_dict(qubit, labels, values, display_error=True))
    if window is not None:
        # exact settings of the acquisition: no uncertainties
        report += table_html(
            table_dict(
                qubit,
                ["Probe Duration [ns]", "Acquisition Start t0 [ns]", "κ·T"],
                [
                    f"{window.probe / scipy.constants.nano:.0f}",
                    f"{window.start / scipy.constants.nano:.0f}",
                    f"{2 * np.pi * kappa[0] * window.duration:.1f}",
                ],
            )
        )
    warnings = []
    if window is not None and not time_of_flight_calibrated(data, qubit):
        warnings.append(
            "Time of flight not calibrated: the acquisition is assumed to start with "
            "the probe arrival, i.e. t0 = 0."
        )
    # 1/Qi = 1/QL - cos(phi)/|Qc|, thus d(1/Qi) = dQi / Qi^2
    losses = internal_losses(params)
    losses_error = q_i[1] * losses**2
    if not s21_physical(params, losses_error):
        warnings.append(
            "Unphysical fit, with negative internal losses (Q<sub>l</sub> cos φ > "
            "|Q<sub>c</sub>|): check the time of flight and the probe duration."
        )
    elif losses < PHYSICAL_SIGNIFICANCE * losses_error:
        bound = losses + PHYSICAL_SIGNIFICANCE * losses_error
        warnings.append(
            "Internal losses compatible with zero (overcoupled resonator): "
            f"Q<sub>i</sub> > {1 / bound:.3g} at {PHYSICAL_SIGNIFICANCE:g}σ."
            if bound > 0
            else "Internal losses compatible with zero (overcoupled resonator)."
        )
    return report + "".join(f"<p><b>⚠ {w}</b></p>" for w in warnings)


FIT_GRID_POINTS = 1000
"""Points of the fitted curves, besides those dense around the resonance."""


def _fit_grid(frequencies: NDArray, parameters: list[float]) -> NDArray:
    """Frequencies of the fitted curves, uniform in the angle around the circle.

    The steady-state circle is swept as :math:`2 \\arctan(2 Q_l (f/f_r - 1))`, i.e.
    mostly within a linewidth of the resonance: a uniform grid would draw it as a
    polygon, thus points uniform in that angle are added.
    """
    resonance, q_loaded = parameters[:2]
    low, high = min(frequencies), max(frequencies)
    angles = np.linspace(-np.pi / 2, np.pi / 2, FIT_GRID_POINTS + 2)[1:-1]
    dense = resonance * (1 + np.tan(angles) / (2 * q_loaded))
    grid = np.concatenate([np.linspace(low, high, FIT_GRID_POINTS), dense])
    return np.unique(grid[(grid >= low) & (grid <= high)])


def s21_spectroscopy_plot(data, qubit, fit: Results = None):
    """Figures and fitting table of the s21 fit.

    The calibrated figure divides the data by the fitted environment, and by the
    window, cf. :func:`window_decomposition`: from :math:`N = a - R B`, the estimate
    :math:`R = (a - N)/B` is the steady state that an infinitely long probe would
    measure, and it lies on the steady-state circle :math:`1 - R`, if the model holds.
    The division scales the noise by :math:`1/|B|`, thus it is skipped for windows
    much shorter than :math:`1/\\kappa`, cf. :data:`WINDOW_FACTOR_MIN`. The residuals of
    the windowed fit, normalized to the environment but not divided by :math:`B`,
    have a uniform noise.
    """
    figures = []
    qubit_data = data[qubit]
    fitting_report = ""
    frequencies = qubit_data.freq
    phase = qubit_data.phase
    phase = (
        -phase if data.phase_sign else phase
    )  # TODO: tmp patch for the sign of the phase
    phase = np.unwrap(phase)  # TODO: move phase unwrapping in qibolab
    s21_raw = np.abs(qubit_data.signal) * np.exp(1j * phase)
    names = ("S21", "Magnitude", "Phase")

    fig_raw = _stacked_figure(2)
    _complex_traces(fig_raw, frequencies, s21_raw, names, fit=False)
    fig_raw.update_yaxes(title="Magnitude [a.u.]", row=1, col=2)
    fig_raw.update_yaxes(title=PHASE_RAD, row=2, col=2)
    fig_raw.update_layout(title="Raw data")

    if fit is None or qubit not in fit.fitted_parameters:
        return [fig_raw], fitting_report

    params = fit.fitted_parameters[qubit]
    window = acquisition_window(data, qubit)
    freqrange = _fit_grid(frequencies, params)
    model = s21(freqrange, *params, window=window)
    # the data phase, on the branch of the fit: the third trace is the data phase
    fig_raw.data[2].y = _aligned_phase(frequencies, s21_raw, freqrange, model)
    _complex_traces(fig_raw, freqrange, model, names, fit=True)
    if window is not None:
        # same parameters in the steady state, hidden until clicked in the legend
        _complex_traces(
            fig_raw,
            freqrange,
            s21(freqrange, *params),
            ("Steady state",) * 3,
            fit=True,
            suffix="",
            line={"color": REFERENCE_COLOR, "dash": "dot", "width": FIT_WIDTH},
            visible="legendonly",
        )
        for trace in fig_raw.data[-2:]:
            trace.showlegend = False
    fitting_report = _s21_report(data, qubit, fit, window)

    normalized = s21_raw / s21_environment(frequencies, *params[:1], *params[4:])
    probe, factor = window_decomposition(frequencies, params, window)
    if np.min(np.abs(factor)) >= WINDOW_FACTOR_MIN:
        shown = 1 - (probe - normalized) / factor
        curve = s21(freqrange, *params[:4])
        title = "Calibrated data, steady-state equivalent"
    else:
        shown = normalized
        curve = s21(freqrange, *params[:4], window=window)
        title = "Calibrated data, windowed (probe too short to correct)"
    residuals = normalized - s21(frequencies, *params[:4], window=window)
    sigma = np.sqrt(np.mean(np.abs(residuals) ** 2) / 2)

    fig_calibrated = _stacked_figure(3)
    calibrated_names = ("S21", "Transmission", "Phase")
    _complex_traces(
        fig_calibrated,
        frequencies,
        shown,
        calibrated_names,
        fit=False,
        phase=_aligned_phase(frequencies, shown, freqrange, curve),
    )
    _complex_traces(fig_calibrated, freqrange, curve, calibrated_names, fit=True)
    freq = frequencies * scipy.constants.nano
    fig_calibrated.add_trace(
        go.Scatter(
            x=freq[[0, -1, -1, 0]],
            y=[-sigma, -sigma, sigma, sigma],
            fill="toself",
            mode="none",
            fillcolor=transparent(REFERENCE_COLOR, 0.25),
            name="±σ",
            legendgroup="Residual",
        ),
        row=3,
        col=2,
    )
    for index, (part, name) in enumerate(
        [(residuals.real, "Residual, real"), (residuals.imag, "Residual, imag")]
    ):
        fig_calibrated.add_trace(
            data_trace(freq, part, index=3 + index, name=name, legendgroup="Residual"),
            row=3,
            col=2,
        )
    fig_calibrated.update_yaxes(title="Transmission", row=1, col=2)
    fig_calibrated.update_yaxes(title=PHASE_RAD, row=2, col=2)
    fig_calibrated.update_yaxes(title="Residual / env", row=3, col=2)
    fig_calibrated.update_layout(title=title)
    figures = [fig_calibrated, fig_raw]

    return figures, fitting_report


def cable_delay(frequencies: NDArray, phases: NDArray, num_points: int) -> float:
    """Evaluates the cable delay :math:`\tau` (in s).

    The cable delay :math:`\tau` (in s) is caused by the length of the cable and the finite speed of light.
    This is estimated fitting a first-grade polynomial fit of the `phases` (in rad) as a function of the
    `frequencies` (in Hz), and extracting the angular coefficient, which is then expressed
    in seconds.

    The `num_points` is used to select how many points should be fitted, from both the
    start and the end of the frequency range.
    """
    frequencies_selected = np.concatenate(
        (frequencies[:num_points], frequencies[-num_points:])
    )
    phase_selected = np.concatenate((phases[:num_points], phases[-num_points:]))

    pvals = np.polyfit(frequencies_selected, phase_selected, 1)

    return pvals[0] / (-2 * np.pi)


def remove_cable_delay(frequencies: NDArray, z: NDArray, tau: float) -> NDArray:
    """Corrects the cable delay :math:`\tau` (in s).

    The cable delay :math:`\tau` (in s) is removed from the scattering matrix element array `z` by performing
    an exponential product which also depends from the `frequencies` (in Hz).
    """

    return z * np.exp(2j * np.pi * frequencies * tau)


def circle_fit(z: NDArray) -> tuple[complex, float]:
    """Fits the circle of a scattering matrix element array.

    The circle fit exploits the algebraic fit described in
    "Efficient and robust analysis of complex scattering data under noise in microwave resonators"
    (https://doi.org/10.1063/1.4907935) by S. Probst et al and
    "The physics of superconducting microwave resonators"
    (https://doi.org/10.7907/RAT0-VM75) by J. Gao.

    The function, from the scattering matrix element array, evaluates the center coordinates
    `x_c` and `y_c` and the radius of the circle `r_0`.
    """

    z = z.copy()
    x_norm = 0.5 * (np.max(z.real) + np.min(z.real))
    y_norm = 0.5 * (np.max(z.imag) + np.min(z.imag))
    z -= x_norm + 1j * y_norm

    amplitude_norm = np.max(np.abs(z))
    z /= amplitude_norm

    coords = np.stack(
        [np.abs(z) ** 2, z.real, z.imag, np.ones_like(z, dtype=np.float64)]
    )
    m_matrix = np.einsum("in,jn->ij", coords, coords)

    b_matrix = np.array([[0, 0, 0, -2], [0, 1, 0, 0], [0, 0, 1, 0], [-2, 0, 0, 0]])

    coefficients = np.linalg.eigvals(np.linalg.inv(b_matrix).dot(m_matrix))

    eta = np.min(
        np.real(
            [
                coefficient
                for coefficient in coefficients
                if np.isreal(coefficient) and coefficient > 0
            ]
        )
    )

    def f_matrix(a_vector, m_matrix, b_matrix, eta):
        return a_vector.T @ m_matrix @ a_vector - eta * (
            a_vector.T @ b_matrix @ a_vector - 1
        )

    def constraint(a_vector, b_matrix):
        return a_vector.T @ b_matrix @ a_vector - 1

    constraints = [{"type": "eq", "fun": constraint, "args": (b_matrix,)}]

    a_vector = np.ones(4)
    result = minimize(
        f_matrix, a_vector, args=(m_matrix, b_matrix, eta), constraints=constraints
    )
    a_vector = result.x

    x_c = -a_vector[1] / (2 * a_vector[0])
    y_c = -a_vector[2] / (2 * a_vector[0])
    r_0 = 1 / (
        2
        * np.abs(a_vector[0])
        * np.sqrt(
            a_vector[1] * a_vector[1]
            + a_vector[2] * a_vector[2]
            - 4 * a_vector[0] * a_vector[3]
        )
    )

    return (
        complex(x_c * amplitude_norm + x_norm, y_c * amplitude_norm + y_norm),
        r_0 * amplitude_norm,
    )


def phase_fit(frequencies: NDArray, phases: NDArray) -> NDArray:
    r"""Fits the phase response of a resonator.

    The phase fit firstly ensure the phase data (in rad) covers a significant portion of the full 2 :math:`\pi`
    circle evaluating a `roll_off`. If the data do not cover a full circle it is possible to increase
    the frequency span around the resonance. Data are smoothed using a Gaussian filter and the
    derivative is evaluated while initial guesses for the parameters (`resonance_guess` (in Hz)),
    `q_loaded_guess`, `tau_guess` (in s) and `theta_guess` (in rad) are computed with `frequencies` (in Hz).

    The parameter estimation is done through an iterative least squares process to optimize the model
    parameters. The defined functions: `residuals_q_loaded`, `residuals_resonance_theta`
    `residuals_resonance_theta`, `residuals_tau`, `residuals_resonance_q_loaded`, `residuals_full`
    take the parameters to be fitted and return the residuals calculated by subtracting the phase
    centered model from the phase data (in rad).
    """

    if np.max(phases) - np.min(phases) <= PHASES_THRESHOLD_PERCENTAGE / 100 * 2 * np.pi:
        roll_off = np.max(phases) - np.min(phases)
    else:
        roll_off = 2 * np.pi

    phases_smooth = gaussian_filter1d(phases, STD_DEV_GAUSSIAN_KERNEL)
    phases_derivative = np.gradient(phases_smooth)
    resonance_guess = frequencies[np.argmax(np.abs(phases_derivative))]
    q_loaded_guess = 2 * resonance_guess / (frequencies[-1] - frequencies[0])
    slope = phases[-1] - phases[0] + roll_off
    tau_guess = -slope / (2 * np.pi * (frequencies[-1] - frequencies[0]))
    theta_guess = 0.5 * (
        np.mean(phases[:PHASE_ELEMENTS]) + np.mean(phases[-PHASE_ELEMENTS:])
    )

    def residuals_q_loaded(params):
        (q_loaded,) = params
        return residuals_full((resonance_guess, q_loaded, theta_guess, tau_guess))

    def residuals_resonance_theta(params):
        resonance, theta = params
        return residuals_full((resonance, q_loaded_guess, theta, tau_guess))

    def residuals_tau(params):
        (tau,) = params
        return residuals_full((resonance_guess, q_loaded_guess, theta_guess, tau))

    def residuals_resonance_q_loaded(params):
        resonance, q_loaded = params
        return residuals_full((resonance, q_loaded, theta_guess, tau_guess))

    def residuals_full(params):
        return phase_dist(phases - phase_centered(frequencies, *params))

    p_final = leastsq(residuals_q_loaded, [q_loaded_guess])
    (q_loaded_guess,) = p_final[0]
    p_final = leastsq(residuals_resonance_theta, [resonance_guess, theta_guess])
    resonance_guess, theta_guess = p_final[0]
    p_final = leastsq(residuals_tau, [tau_guess])
    (tau_guess,) = p_final[0]
    p_final = leastsq(residuals_resonance_q_loaded, [resonance_guess, q_loaded_guess])
    resonance_guess, q_loaded_guess = p_final[0]
    p_final = leastsq(
        residuals_full, [resonance_guess, q_loaded_guess, theta_guess, tau_guess]
    )

    return p_final[0][:-1]


def phase_dist(phases: NDArray) -> NDArray:
    """Maps `phases` (in rad) [-2pi, 2pi] to phase distance on circle [0, pi]."""
    return np.pi - np.abs(np.pi - np.abs(phases))


def phase_centered(
    frequencies: NDArray,
    resonance: float,
    q_loaded: float,
    theta: float,
    tau: float = 0.0,
) -> NDArray:
    """Evaluates the phase (in rad) response of a resonator.

    The phase centered evaluates the phase angle (in rad) of a circle centered around the origin accounting
    for a phase offset :math:`\theta` (in rad), a linear background slope
    :math: 2\\pi `\tau` (in s) (`frequencies` (in Hz) - `resonance` (in Hz)) (if needed) and a dependency on
    the `q_loaded`.
    """
    return (
        theta
        - 2 * np.pi * tau * (frequencies - resonance)
        + 2.0 * np.arctan(2.0 * q_loaded * (1.0 - frequencies / resonance))
    )


def periodic_boundary(angle: float) -> float:
    """Maps arbitrary `angle` (in rad) to interval [-np.pi, np.pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def punchout_mask(matrix_z: np.ndarray) -> np.ndarray:
    """Mask function for punchout experiment. First a gaussian filter is applied, then a minmax-scaling is performed;
    sequently :func:`scipy.ndimage.gaussian_laplace` is applied and finally another mixmax-scaling."""

    gauss_layer_1 = ndimage.gaussian_filter(matrix_z, 1)

    # renormalizing
    minmax_layer_1 = minmax_scaling(gauss_layer_1, axis=1)

    laplace_layer_1 = -ndimage.gaussian_laplace(minmax_layer_1, sigma=1)

    global_minmax_layer_1 = minmax_scaling(laplace_layer_1, axis=None)

    return global_minmax_layer_1


def punchout_extract_feature(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    find_min: bool,
    min_points: int = 5,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Extract features of the signal by filtering out background noise.

    It first applies a custom filter mask (see `custom_filter_mask`)
    and then finds the biggest peak for each DC bias value;
    the masked signal is then clustered (see `clustering`) in order to classify the relevant signal for the experiment.
    If `find_min` is set to `True` it finds minimum peaks of the input signal;
    `min_points` is the minimum number of points for a cluster to be considered relevant signal.
    Position of the relevant signal is returned.
    """

    reshaped_x, reshaped_y, reshaped_z = reshaping_raw_signal(x, y, z)
    reshaped_z = -reshaped_z if find_min else reshaped_z

    z_masked = punchout_mask(reshaped_z)

    # filter data using find_peaks
    peaks_dict = peaks_finder(reshaped_x, reshaped_y, z_masked)
    if peaks_dict is None:  # if find_peaks fails
        logger.warning("""
        Peaks Detection Failed:
        no peaks found in peaks_finder routine.
        """)
        return None, None

    peaks, labels = clustering(peaks_dict, z_masked)

    # merging close clusters
    try:
        signal_clusters = merging(
            peaks,
            labels,
            min_points,
            distance_xy=DISTANCE_XY,
            distance_z=DISTANCE_Z,
        )

    except FeatExtractionError:
        return None, None

    medians = np.array(
        [
            [
                lab,
                np.median(cl["cluster"][2, :]),
                np.min(cl["cluster"][1, :]),
                np.max(cl["cluster"][1, :]),
            ]
            for lab, cl in signal_clusters.items()
        ]
    )
    signal_labels = np.zeros(labels.size, dtype=bool)
    # for resonator punchout protocol we cannot merge efficiently th two branches of the whole signal, hence we
    # select the two clusters that maximise the median value of the signal.
    # In case clustering by itself selects the whole signal, we also select the clusters with minimum and maximum amplitude values,
    # in order to filter out eventual noise clusters
    if medians.shape[0] > 1:
        sorted_medians = medians[medians[:, 1].argsort()[::-1]]
        min_amp_idx = np.argmin(sorted_medians[:2, -2])
        signal_labels[
            signal_clusters[sorted_medians[min_amp_idx, 0]]["cluster"][-1, :].astype(
                int
            )
        ] = True
        max_amp_idx = np.argmax(sorted_medians[:2, -1])
        signal_labels[
            signal_clusters[sorted_medians[max_amp_idx, 0]]["cluster"][-1, :].astype(
                int
            )
        ] = True
    else:
        signal_labels[signal_clusters[medians[0, 0]]["cluster"][-1, :].astype(int)] = (
            True
        )

    return peaks_dict["x"]["val"][signal_labels], peaks_dict["y"]["val"][signal_labels]


def fit_punchout(filtered_x, filtered_y):
    """Fit frequency and attenuation at high and low power for a given resonator."""

    # tolerance for frequencies
    diffs = np.abs(np.diff(filtered_x))
    if any(diffs != 0):
        tol_step = np.min(diffs[diffs != 0])
    else:
        tol_step = 0

    # new handling for detecting dressed and bare resonator frequencies
    # by definition bare resonator frequency is given for high amplitude (low attenuation) values,
    # while by applying low amplitude (high attenuation) readout signal we estimate dressed frequency.
    low_freq_idx = (filtered_x - np.min(filtered_x)) <= tol_step
    high_freq_idx = (np.max(filtered_x) - filtered_x) <= tol_step

    low_freq = np.median(filtered_x[low_freq_idx])
    high_freq = np.median(filtered_x[high_freq_idx])

    low_freq_amp = np.max(filtered_y[low_freq_idx])
    high_freq_amp = np.max(filtered_y[high_freq_idx])

    if low_freq_amp > high_freq_amp:
        readout_freq = high_freq
        bare_freq = low_freq
        ro_val = high_freq_amp
    else:
        readout_freq = low_freq
        bare_freq = high_freq
        ro_val = low_freq_amp

    return bare_freq, readout_freq, ro_val
