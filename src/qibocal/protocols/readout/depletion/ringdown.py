"""Resonator depletion: residual photons as a function of the relax time."""

from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit

from qibocal import update
from qibocal.auto.operation import Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ...plotting import PROB_STATE_1, TIME_NS, data_trace, fit_trace
from ...utils import RangeLike, table_dict, table_html
from .acquisition import DepletionParameters, ResidualPhotonsData, acquire
from .ramsey import STATE_NAMES, TraceFit, fit_ramsey
from .utils import (
    HZ_TO_RAD_NS,
    STATES,
    DispersiveConstants,
    regularize_errors,
    saturated,
)

__all__ = ["resonator_depletion"]


@dataclass(kw_only=True)
class ResonatorDepletionParameters(DepletionParameters):
    """Resonator depletion inputs."""

    relax: RangeLike
    """Wait times between the end of the first measurement and the Ramsey [ns].

    They should span a few :math:`1/\\kappa`, until the photons are below the
    sensitivity of the Ramsey, such that the constant offset of the ring-down is
    resolved, cf. :func:`ringdown`. At least :data:`MIN_POINTS` of them are needed.
    """
    freeze_decay: float | None = None
    """Cf. :attr:`.acquisition.DepletionParameters.freeze_decay`.

    The decay is fitted on each trace by default. Fixed to a stale :math:`T_2^*`, the
    missing decay is absorbed by the dephasing of the photons, which appears as a
    constant offset of the ring-down: on hardware, a Gaussian 1.6 µs decay with a
    calibrated 36 µs one gave 0.2 photons, and biased :math:`\\kappa`. Fitting the
    decay roughly doubles the error on :math:`\\kappa`.
    """


@dataclass
class ResonatorDepletionResults(Results):
    """Resonator depletion outputs."""

    relax: dict[QubitId, list[float]] = field(default_factory=dict)
    """Relax times [ns]."""
    n0: dict[QubitId, list[list[list[float] | None]]] = field(default_factory=dict)
    """Photons at the beginning of the Ramsey, and their error.

    They are lists over the prepared states, of lists over the relax times, with
    ``None`` where the Ramsey fit failed.
    """
    kappa: dict[QubitId, list[float]] = field(default_factory=dict)
    r"""Resonator linewidth :math:`\kappa / 2\pi` [Hz], from the ring-down, and its
    error."""
    photons: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Photons left right after the first measurement, and their error.

    They are the decaying part of the ring-down extrapolated to ``relax = 0``, without
    the constant offset, for each prepared state, with ``None`` where not enough Ramsey
    traces are fitted.
    """
    offset: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Constant offset of the photons, and its error, for each prepared state.

    It is the part of the fitted photons which does not decay with the relax time, cf.
    :func:`ringdown`, with ``None`` where not enough Ramsey traces are fitted.
    """
    chi2: dict[QubitId, float] = field(default_factory=dict)
    """Reduced :math:`\\chi^2` of the ring-down fit.

    Well above 1, the ring-down is not described by :func:`ringdown`, or the errors of
    the photons are underestimated.
    """
    detuning_sign: dict[QubitId, int] = field(default_factory=dict)
    """Sign of the fitted qubit detuning, relative to the Ramsey ``detuning``.

    It is the phase convention of the electronics, chosen once for all the traces of a
    qubit, cf. :func:`_detuning_sign`.
    """
    native: bool = False
    """Whether the first measurement is the native one.

    Only in this case the photons are stored in the calibration.
    """


def ringdown(
    relax: npt.ArrayLike, photons: float, kappa: float, offset: float = 0.0
) -> npt.NDArray:
    r"""Photons fitted after a relax time [ns], :math:`n e^{-\kappa t} + c`.

    ``kappa`` is :math:`\kappa / 2\pi` [Hz].

    The constant ``offset`` :math:`c` is the part of the photons fitted from the Ramsey
    which does not decay with the relax time. It is not asserted to be photons: any
    constant bias of the Ramsey fit appears in the same way, e.g. an offset of the
    frequency reference of the Ramsey, which shifts the qubit as :math:`c = \delta /
    2\chi` photons would, or a distortion of its first delays. Without it, the
    exponential is pulled towards the flat tail, underestimating :math:`\kappa`.
    """
    return photons * np.exp(-kappa * HZ_TO_RAD_NS * np.asarray(relax)) + offset


MIN_POINTS = 3
"""Minimum number of Ramsey fits of a state, to fit its ring-down.

They constrain its photons and offset, and the shared linewidth.
"""


def fit_ringdown(
    relax: list[npt.NDArray], n0: list[npt.NDArray], error: list[npt.NDArray]
) -> tuple[list[float], list[float], float]:
    r"""Fit the ring-down of several prepared states, with a shared :math:`\kappa`.

    The arguments are lists over the states. Each state has its own photons at
    ``relax = 0`` and constant offset, cf. :func:`ringdown`.

    Returns the photons for each state, the offsets for each state, and
    :math:`\kappa / 2\pi` [Hz], with their errors, and the reduced :math:`\chi^2`.
    """
    nstates = len(relax)
    # the state index is packed with the relax time, as independent variable
    xdata = np.stack(
        [
            np.concatenate(relax),
            np.concatenate([np.full(len(r), i) for i, r in enumerate(relax)]),
        ]
    )
    y = np.concatenate(n0)
    sigma = regularize_errors(np.concatenate(error))

    # kappa in MHz, for a better conditioning
    def model(x, *params):
        state = x[1].astype(int)
        photons = np.asarray(params[:nstates])[state]
        offset = np.asarray(params[nstates:-1])[state]
        return ringdown(x[0], photons, params[-1] * 1e6, offset)

    # initial kappa from the decay of the most populated state
    best = int(np.argmax([np.max(n) for n in n0]))
    positive = n0[best] > 0
    slope = (
        np.polyfit(relax[best][positive], np.log(n0[best][positive]), 1)[0]
        if positive.sum() > 1
        else -1e-2
    )
    p0 = (
        [max(float(np.max(n)), 1e-3) for n in n0]
        + [0.0] * nstates
        + [max(-slope / HZ_TO_RAD_NS * 1e-6, 1e-3)]
    )
    dof = len(y) - len(p0)
    if dof < 1:
        raise ValueError(f"{len(y)} points for {len(p0)} ring-down parameters.")
    # the offset is a generic bias, which may be negative
    lower = [0.0] * nstates + [-np.inf] * nstates + [0.0]
    popt, pcov = curve_fit(
        model,
        xdata,
        y,
        p0=p0,
        sigma=sigma,
        absolute_sigma=sigma is not None,
        bounds=(lower, np.inf),
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))
    weights = 1 / sigma if sigma is not None else 1.0
    chi2 = float(np.sum(((model(xdata, *popt) - y) * weights) ** 2) / dof)
    scale = np.array([1.0] * 2 * nstates + [1e6])
    return (popt * scale).tolist(), (perr * scale).tolist(), chi2


def _acquisition(
    params: ResonatorDepletionParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResidualPhotonsData:
    """Ramsey after a measurement, sweeping the relax time, for both qubit states."""
    return acquire(params, platform, targets, params.relax)


KAPPA_ITERATIONS = 10
"""Maximum number of refinements of the linewidth, in the Ramsey fits."""
KAPPA_TOLERANCE = 1e-4
"""Relative change of the linewidth, below which it is considered converged."""


@dataclass
class _Ringdown:
    """Ramsey fits of all the traces of a qubit, with a given linewidth, and their
    ring-down."""

    n0: list[list[list[float] | None]]
    """Photons of each trace, for each state and relax time."""
    photons: list[list[float] | None]
    """Photons at ``relax = 0``, for each state, if its ring-down is fitted."""
    offset: list[list[float] | None]
    """Constant offset of the photons, for each state, if its ring-down is fitted."""
    kappa: list[float]
    """Linewidth from the ring-down [Hz], and its error."""
    chi2: float
    """Reduced :math:`\\chi^2` of the ring-down fit."""


TraceFits = list[list[TraceFit | None]]
"""Ramsey fits of all the traces of a qubit, for each state and relax time."""


def _trace_fits(
    data: ResidualPhotonsData, qubit: QubitId, kappa: float, sign: int
) -> TraceFits:
    """Fit all the Ramsey traces of a qubit, with ``kappa`` [Hz] and a detuning sign."""
    return [
        [
            fit_ramsey(data, qubit, state, r, kappa=kappa, sign=sign)
            for r in data.relaxes
        ]
        for state in STATES
    ]


def _detuning_sign(fits: dict[int, TraceFits]) -> int:
    """Detuning sign fitting best all the traces of a qubit together.

    The sign is the same for all the traces, since it is set by the electronics. A
    single trace only determines it through the ac-Stark shift of its photons, i.e.
    poorly when they are few, as after long relax times. Summing the residuals of all
    the traces lets the most populated ones decide. The sign with fewer failed fits is
    preferred, and then the one with the smallest residuals.
    """

    def score(sign: int) -> tuple[int, float]:
        traces = [fit for state in fits[sign] for fit in state]
        return (
            sum(fit is None for fit in traces),
            sum(fit.cost for fit in traces if fit is not None),
        )

    return min(fits, key=score)


def _unsaturated(
    n0: list[list[float] | None], constants: DispersiveConstants
) -> list[int]:
    """Indices of the fitted photons after the last saturated one, over the relax times.

    The photons decrease with the relax time, thus the ones before a saturated fit are
    saturated as well, even when their fit aliases to few photons, as a saturated Ramsey
    hardly constrains them (cf. :func:`.utils.saturated`).
    """
    last = max(
        (i for i, n in enumerate(n0) if n is not None and saturated(n[0], constants)),
        default=-1,
    )
    return [i for i, n in enumerate(n0) if i > last and n is not None]


def _ringdown(
    data: ResidualPhotonsData, qubit: QubitId, fits: TraceFits, kappa: float
) -> _Ringdown | None:
    """Fit the ring-down of the Ramsey traces of a qubit.

    The ring-down is fitted for the states with at least :data:`MIN_POINTS` Ramsey
    fits, sharing the linewidth. The photons too many to be measured, with the linewidth
    ``kappa`` [Hz] of the Ramsey fits, are excluded, cf. :func:`_unsaturated`.
    ``None`` is returned if there is no such state, or the fit fails.
    """
    relaxes = data.relaxes
    constants = replace(data.dispersive_constants(qubit), kappa=kappa)
    n0 = [
        [fit.n0 if fit is not None else None for fit in state_fits]
        for state_fits in fits
    ]
    valid = {state: _unsaturated(n0[state], constants) for state in STATES}
    states = [state for state in STATES if len(valid[state]) >= MIN_POINTS]
    if not states:
        log.warning(f"Not enough Ramsey fits for the ring-down of qubit {qubit}.")
        return None
    try:
        popt, perr, chi2 = fit_ringdown(
            [relaxes[valid[s]] for s in states],
            [np.array([n0[s][i][0] for i in valid[s]]) for s in states],
            [np.array([n0[s][i][1] for i in valid[s]]) for s in states],
        )
    except (RuntimeError, ValueError) as e:
        log.warning(f"Ring-down fit failed for qubit {qubit}: {e}")
        return None
    nstates = len(states)
    photons = {s: [p, e] for s, p, e in zip(states, popt[:nstates], perr[:nstates])}
    offset = {s: [p, e] for s, p, e in zip(states, popt[nstates:-1], perr[nstates:-1])}
    return _Ringdown(
        n0=n0,
        photons=[photons.get(state) for state in STATES],
        offset=[offset.get(state) for state in STATES],
        kappa=[popt[-1], perr[-1]],
        chi2=chi2,
    )


def _fit(data: ResidualPhotonsData) -> ResonatorDepletionResults:
    r"""Fit the residual photons of each trace, then their ring-down.

    The photons fitted from each Ramsey depend on :math:`\kappa` (cf.
    :func:`.utils.residual_photons_model`), which is in turn fitted from their
    ring-down, including its constant offset (cf. :func:`ringdown`). Thus, the Ramsey
    fits start from the calibrated :math:`\kappa`, and are repeated with the one of the
    ring-down, until it converges. If it does not, no
    linewidth is reported. Qubits whose constants are not calibrated are skipped.
    """
    results = ResonatorDepletionResults(native=data.native)
    for qubit in data.qubits:
        constants = data.dispersive_constants(qubit)
        if constants is None:
            continue
        results.relax[qubit] = data.relaxes.tolist()
        kappa, last, converged = constants.kappa, None, False
        # the detuning sign is chosen once, with the calibrated linewidth
        candidates = {sign: _trace_fits(data, qubit, kappa, sign) for sign in (1, -1)}
        sign = _detuning_sign(candidates)
        # the guess is opposite to the Ramsey detuning, cf. RamseyGuess.from_platform
        results.detuning_sign[qubit] = -sign
        fits = candidates[sign]
        for _ in range(KAPPA_ITERATIONS):
            current = _ringdown(data, qubit, fits, kappa)
            if current is None:
                break
            last = current
            previous, kappa = kappa, current.kappa[0]
            if abs(kappa - previous) <= KAPPA_TOLERANCE * max(previous, kappa):
                converged = True
                break
            fits = _trace_fits(data, qubit, kappa, sign)
        if last is None:
            continue
        # the photons of the last pass, which used the previous linewidth
        results.n0[qubit] = last.n0
        if not converged:
            log.warning(f"Linewidth not converged for qubit {qubit}: not reported.")
            continue
        results.photons[qubit] = last.photons
        results.offset[qubit] = last.offset
        results.kappa[qubit] = last.kappa
        results.chi2[qubit] = last.chi2
    return results


def _data_figure(data: ResidualPhotonsData, target: QubitId) -> go.Figure:
    """Excited state probability, as a function of relax time and Ramsey delay."""
    fig = make_subplots(
        rows=1,
        cols=len(STATES),
        shared_yaxes=True,
        subplot_titles=[STATE_NAMES[s] for s in STATES],
    )
    for state in STATES:
        values = data.data[target, state]
        fig.add_trace(
            go.Heatmap(
                x=values.wait,
                y=values.relax,
                z=values.prob,
                coloraxis="coloraxis",
            ),
            row=1,
            col=state + 1,
        )
        fig.update_xaxes(title_text=TIME_NS, row=1, col=state + 1)
    fig.update_yaxes(title_text="Relax time [ns]", row=1, col=1)
    fig.update_layout(coloraxis={"colorbar": {"title": PROB_STATE_1}})
    return fig


def _plot(
    data: ResidualPhotonsData,
    target: QubitId,
    fit: ResonatorDepletionResults | None = None,
) -> tuple[list[go.Figure], str]:
    """Residual photons as a function of the relax time, with the ring-down fit, and
    the acquired data."""
    figures = [_data_figure(data, target)]
    if fit is None or target not in fit.n0:
        return figures, ""
    fig = go.Figure()
    relaxes = np.array(fit.relax[target])
    fitted = target in fit.kappa
    names, values = [], []
    if fitted:
        names.append("Kappa [Hz]")
        values.append(fit.kappa[target])
    for state in STATES:
        name = STATE_NAMES[state]
        n0 = fit.n0[target][state]
        valid = [i for i, n in enumerate(n0) if n is not None]
        fig.add_trace(
            data_trace(
                relaxes[valid],
                [n0[i][0] for i in valid],
                [n0[i][1] for i in valid],
                index=state,
                name=name,
                legendgroup=name,
            )
        )
        photons = fit.photons[target][state] if fitted else None
        if photons is None:
            continue
        grid = np.linspace(relaxes.min(), relaxes.max(), 200)
        fig.add_trace(
            fit_trace(
                grid,
                ringdown(
                    grid,
                    photons[0],
                    fit.kappa[target][0],
                    fit.offset[target][state][0],
                ),
                index=state,
                name=f"{name} fit",
                legendgroup=name,
            )
        )
        names += [f"{name} photons", f"{name} offset [photons]"]
        values += [photons, fit.offset[target][state]]
    fig.update_layout(
        showlegend=True,
        xaxis_title="Relax time [ns]",
        yaxis_title="Residual photons",
    )
    report = (
        table_html(table_dict(target, names, values, display_error=True))
        if names
        else ""
    )
    if fitted:
        report += table_html(
            table_dict(target, ["Ring-down chi2/dof"], [round(fit.chi2[target], 2)])
        )
    return [fig, *figures], report


def _update(
    results: ResonatorDepletionResults, platform: CalibrationPlatform, target: QubitId
):
    """Store the linewidth, and the photons left by the native measurement."""
    if target not in results.kappa:
        return
    update.resonator_linewidth(results.kappa[target][0], platform, target)
    if results.native:
        photons = {
            state: n
            for state, n in zip(STATES, results.photons[target])
            if n is not None
        }
        update.residual_photons(photons, platform, target)


resonator_depletion = Protocol(_acquisition, _fit, _plot, _update)
"""Ring-down of the readout resonator, after a measurement.

It is the residual photons protocol, sweeping the relax time between the first
measurement and the Ramsey. The photons fitted from each Ramsey decay as
:math:`n e^{-\\kappa t} + c`, which gives the linewidth :math:`\\kappa`, shared by the two
qubit states, and the photons :math:`n` left right after the measurement, for each
state. The constant offset :math:`c` absorbs a bias of the photons fitted from the
Ramsey, which does not decay with the relax time.
"""
