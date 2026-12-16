"""Fit of the JAZZ experiment, vectorized over a batch of traces."""

import numpy as np
import numpy.typing as npt
from scipy.constants import giga
from scipy.optimize import curve_fit

from qibocal.config import log
from qibocal.protocols.utils import quinn_fernandes_algorithm

__all__ = ["jazz_fit", "jazz_fitting_process", "jazz_initial_guess"]


# same constant used for rabi experiments
# TODO: group this constant with rabi in a single file
QUANTILE_CONSTANT_JAZZ = 1.5
"""See :const:`qibocal.protocols.rabi.utils.QUANTILE_CONSTANT_RABI` for details."""
AMPLITUDE_MIN_POINTS_JAZZ = 10
"""Minimum number of points in the amplitude window.

The window is extended by whole periods until it contains them, up to the whole
trace."""
FLAT_THRESHOLD_JAZZ = 1e-2
"""Peak-to-peak below which a JAZZ trace is considered flat, without oscillation."""


def jazz_fit(x, offset, amplitude, delta, decay) -> npt.NDArray | float:
    """Damped sinusoidal model of the JAZZ probability."""
    return offset + amplitude * np.sin(x * delta) * np.exp(-x * decay)


def _filter_flat_signals(probs: npt.NDArray) -> npt.NDArray:
    """Whether each trace is flat, along the last axis.

    ``probs`` has shape ``(..., ndelays)``, and the flags shape ``(...)``.
    """
    return np.isclose(
        np.max(probs, axis=-1), np.min(probs, axis=-1), atol=FLAT_THRESHOLD_JAZZ
    )


def _amplitude_window(delays: npt.NDArray, period: npt.NDArray) -> npt.NDArray:
    """Delays used to estimate the amplitude, for each period.

    The window spans the first period, where the decay is smaller. If it contains
    fewer than :const:`AMPLITUDE_MIN_POINTS_JAZZ` delays, it is extended by one
    period at a time until it does, eventually covering the whole trace, even if
    that still has fewer delays. Periods are half-open: a delay lying at the end of
    a period belongs to the following one.

    ``delays`` has shape ``(ndelays,)``, and ``period`` any shape ``(...)``: the
    window is returned as a mask with shape ``(..., ndelays)``.
    """
    # (ndelays,)
    elapsed = delays - delays[0]
    if len(delays) <= AMPLITUDE_MIN_POINTS_JAZZ:
        # (..., ndelays)
        return np.ones(period.shape + elapsed.shape, dtype=bool)
    # index of the period containing each delay: (...) periods against (ndelays,)
    # delays, broadcast to (..., ndelays)
    cycles = elapsed // period[..., np.newaxis]
    # the window ends with the period containing the last required delay: (...)
    last = np.sort(cycles, axis=-1)[..., AMPLITUDE_MIN_POINTS_JAZZ - 1]
    # (..., ndelays)
    return cycles <= last[..., np.newaxis]


def jazz_initial_guess(probs: npt.NDArray, delays: npt.NDArray) -> npt.NDArray:
    """Estimate the JAZZ model parameters, for a batch of normalized traces.

    ``probs`` has shape ``(..., ndelays)``, normalized to the range [0, 1], and
    ``delays`` has shape ``(ndelays,)``, shared by all traces, scaled by its
    maximum. The parameters of :func:`jazz_fit` are estimated in the same
    normalized units, as described in steps 2 and 3 of
    :func:`jazz_fitting_process`, and returned with shape ``(..., 4)``.

    The decay is not estimated, and its guess is fixed to ``1``, i.e. the inverse of
    the maximum delay.
    """
    # one value per trace, reducing the delays axis: (...)
    omega = quinn_fernandes_algorithm(probs, delays, speedup_flag=True)
    offset = np.median(probs, axis=-1)

    # amplitude from the first periods, where the decay is smaller
    # (...), infinite for a vanishing frequency
    period = np.divide(
        2 * np.pi,
        np.abs(omega),
        out=np.full_like(omega, np.inf),
        where=omega != 0,
    )
    # (..., ndelays)
    window = _amplitude_window(delays, period)
    # delays outside of the window are masked as NaN, and ignored by the
    # quantiles: (...) each
    q80, q20 = np.nanquantile(np.where(window, probs, np.nan), [0.8, 0.2], axis=-1)
    amplitude = np.abs(q80 - q20) / QUANTILE_CONSTANT_JAZZ

    # the parameters, in the order of jazz_fit, stacked last: (..., 4)
    return np.stack([offset, amplitude, omega, np.ones_like(omega)], axis=-1)


def _slow_fit(
    p0: npt.NDArray, probs: npt.NDArray, delays: npt.NDArray, err: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Fit the JAZZ model on each normalized trace, starting from ``p0``.

    The least-squares fit can not be vectorized, thus traces are fitted one at a
    time. Parameters and errors of traces whose fit fails are ``NaN``.

    ``p0`` has shape ``(..., 4)``, ``probs`` and ``err`` ``(..., ndelays)``, and
    ``delays`` ``(ndelays,)``. Parameters and errors are returned with shape
    ``(..., 4)`` each.
    """
    # (..., 4) each
    popt = np.full_like(p0, np.nan)
    perr = np.full_like(p0, np.nan)
    # a tuple indexing a single trace, over the leading dimensions
    for index in np.ndindex(p0.shape[:-1]):
        try:
            # (4,) parameters, and (4, 4) covariance, from (ndelays,) data
            popt[index], pcov = curve_fit(
                jazz_fit,
                delays,
                probs[index],
                p0=p0[index],
                maxfev=5000,
                bounds=(
                    [0, 0, -np.inf, 0],
                    [1, 1, np.inf, np.inf],
                ),
                sigma=err[index],
            )
        except (RuntimeError, ValueError) as e:
            log.warning(f"JAZZ fit failed: {e}.")
            continue
        perr[index] = np.sqrt(np.diag(pcov))
    return popt, perr


def jazz_fitting_process(
    probs: npt.ArrayLike,
    delays: npt.ArrayLike,
    err: npt.ArrayLike,
    fast_fit: bool = False,
    global_minmax: bool = False,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Fit the JAZZ :cite:p:`Manenti:2023zzn {Sec. 14.8.1}` probability data
    with a damped sinusoidal model.

    The target probability is modelled, as in :func:`jazz_fit`, by

        f(t) = offset + amplitude * sin(delta * t) * exp(-decay * t)

    where ``t`` is the delay, ``delta`` the angular frequency of the
    ZZ-induced oscillation, from which the ZZ shift ``delta / 2 pi`` follows,
    and ``decay`` the damping rate. The model has no phase term: the
    oscillation is assumed to start at ``t = 0``.

    The function is vectorized over a batch of traces: ``probs`` and ``err`` have
    shape ``(..., ndelays)``, while ``delays`` has shape ``(ndelays,)``, shared by
    all traces. The fitted parameters, with shape ``(..., 4)``, and the ZZ shift
    [Hz] with its error, with shape ``(..., 2)``, are returned.

    The fit proceeds as follows:

    0. A flat signal (peak-to-peak below :const:`FLAT_THRESHOLD_JAZZ`) has no
       oscillation: it returns ``[median, 0, 0, 1]`` and a zero ZZ.
    1. Min-max normalizes the input probability (probs) to the range [0, 1].
       Each trace is normalized with its own extrema, unless ``global_minmax``
       is set, in which case the extrema of the whole data, across all the
       traces, are used: all the traces share the same scaling, and each one
       spans a part of the range [0, 1]. Measurement errors (err) are scaled
       consistently with the probability normalization.
       The delays are scaled by their maximum, without shifting them: shifting
       the delays by their minimum would move the origin of the oscillation,
       which would require a phase ``delta * min(delays)``. Since the model has
       none, the fitted ``delta`` would be biased.
    2. Estimates an initial angular frequency (``delta``) using the
       Quinn-Fernandes algorithm, as implemented in
       :func:`~qibocal.protocols.utils.quinn_fernandes_algorithm`, on the
       normalized data.
    3. Computes the offset from the median, and the amplitude from the
       quantiles over the first period, where the decay is smaller. If that
       window has fewer than :const:`AMPLITUDE_MIN_POINTS_JAZZ` points, it is
       extended by one period at a time until it reaches them, up to the whole
       trace.
    4. Refines the estimates by fitting the model with ``curve_fit``, one trace
       at a time. Traces whose fit fails have ``NaN`` parameters and ZZ.

    Steps 2 and 3 are performed by :func:`jazz_initial_guess`. With ``fast_fit``
    step 4 is skipped and the initial estimates are returned: the decay is then
    the fixed guess ``1 / max(delays)``, and the ZZ error is zero since there is
    no fit covariance.
    """
    # (..., ndelays), with (ndelays,) delays shared by all the traces
    probs = np.asarray(probs, dtype=float)
    delays = np.asarray(delays, dtype=float)
    err = np.asarray(err, dtype=float).reshape(probs.shape)

    # outputs: (..., 4) parameters, and (..., 2) ZZ with its error
    popt = np.zeros(probs.shape[:-1] + (4,))
    zz = np.zeros(probs.shape[:-1] + (2,))

    # step 0: flat traces are not fitted
    # (...), one flag per trace
    flat = _filter_flat_signals(probs)
    popt[flat] = [0.0, 0.0, 0.0, 1.0]
    popt[flat, 0] = np.median(probs[flat], axis=-1)
    if np.all(flat):
        return popt, zz

    # from here on, only the oscillating traces are processed: indexing with the
    # (...) mask flattens the leading dimensions into a single one, of ``ntraces``
    # elements, e.g. (..., ndelays) -> (ntraces, ndelays)

    # step 1: normalization of the oscillating traces, with the extrema of each
    # trace, or of the whole data, broadcast to each trace
    axis = None if global_minmax else -1
    # (..., 1), with the trailing axis kept to broadcast against the delays
    shape = probs.shape[:-1] + (1,)
    # (ntraces, 1) each
    probs_min = np.broadcast_to(np.min(probs, axis=axis, keepdims=True), shape)[~flat]
    delta_probs = np.broadcast_to(np.ptp(probs, axis=axis, keepdims=True), shape)[~flat]
    # (ntraces, ndelays) each
    normalized_probs = (probs[~flat] - probs_min) / delta_probs
    normalized_err = err[~flat] / delta_probs
    # scalar maximum, and (ndelays,) delays
    d_max = np.max(delays)
    scaled_delays = delays / d_max

    # steps 2 and 3: (ntraces, 4)
    p0 = jazz_initial_guess(normalized_probs, scaled_delays)

    # step 4: (ntraces, 4) parameters and errors, in normalized units
    if fast_fit:
        fitted, perr = p0, np.zeros_like(p0)
    else:
        fitted, perr = _slow_fit(p0, normalized_probs, scaled_delays, normalized_err)

    # inverting the scaling, column by column: (ntraces,) each, stacked into
    # (ntraces, 4), and scattered back to the oscillating traces of (..., 4)
    popt[~flat] = np.stack(
        [
            delta_probs[:, 0] * fitted[:, 0] + probs_min[:, 0],
            delta_probs[:, 0] * fitted[:, 1],
            fitted[:, 2] / d_max,
            fitted[:, 3] / d_max,
        ],
        axis=-1,
    )
    # the angular frequency is converted into a frequency [Hz], with its error:
    # (ntraces, 2), scattered back to (..., 2)
    zz[~flat] = (
        np.stack([fitted[:, 2], perr[:, 2]], axis=-1) / d_max * giga / (2 * np.pi)
    )

    return popt, zz
