"""Resonator depletion: residual photons as a function of the relax time."""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from scipy.optimize import curve_fit

from qibocal import update
from qibocal.auto.operation import Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ...plotting import data_trace, fit_trace
from ...utils import RangeLike, table_dict, table_html
from .acquisition import DepletionParameters, ResidualPhotonsData, acquire
from .ramsey import STATE_NAMES, fit_ramsey
from .utils import STATES

__all__ = ["resonator_depletion"]

TIME_TO_RATE = 2 * np.pi * 1e-9
"""Conversion of an ordinary frequency [Hz] to a rate [1/ns]."""


@dataclass(kw_only=True)
class ResonatorDepletionParameters(DepletionParameters):
    """Resonator depletion inputs."""

    relax: RangeLike
    """Wait times between the end of the first measurement and the Ramsey [ns].

    They should span a few :math:`1/\\kappa`, until the photons are below the
    sensitivity of the Ramsey.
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
    photons: dict[QubitId, list[list[float]]] = field(default_factory=dict)
    """Photons left right after the first measurement, and their error.

    They are the ring-down extrapolated to ``relax = 0``, for each prepared state.
    """
    native: bool = False
    """Whether the first measurement is the native one.

    Only in this case the photons are stored in the calibration.
    """


def ringdown(relax: npt.ArrayLike, photons: float, kappa: float) -> npt.NDArray:
    r"""Photons left after a relax time [ns], :math:`n e^{-\kappa t}`.

    ``kappa`` is :math:`\kappa / 2\pi` [Hz].
    """
    return photons * np.exp(-kappa * TIME_TO_RATE * np.asarray(relax))


def fit_ringdown(
    relax: list[npt.NDArray], n0: list[npt.NDArray], error: list[npt.NDArray]
) -> tuple[list[float], list[float]]:
    r"""Fit the ring-down of all the prepared states, with a shared :math:`\kappa`.

    The arguments are lists over the prepared states. Returns the photons at
    ``relax = 0`` for each state, followed by :math:`\kappa / 2\pi` [Hz], and their
    errors.
    """
    nstates = len(relax)
    x = np.concatenate([np.full(len(r), i) for i, r in enumerate(relax)])
    t = np.concatenate(relax)
    y = np.concatenate(n0)
    sigma = np.concatenate(error)
    sigma = np.where(sigma > 0, sigma, sigma[sigma > 0].min() if any(sigma > 0) else 1)

    # kappa in MHz, for a better conditioning
    def model(_, *params):
        return ringdown(t, np.asarray(params[:nstates])[x], params[-1] * 1e6)

    # initial kappa from the decay of the most populated state
    best = int(np.argmax([np.max(n) for n in n0]))
    positive = n0[best] > 0
    slope = (
        np.polyfit(relax[best][positive], np.log(n0[best][positive]), 1)[0]
        if positive.sum() > 1
        else -1e-2
    )
    p0 = [max(float(np.max(n)), 1e-3) for n in n0] + [
        max(-slope / TIME_TO_RATE * 1e-6, 1e-3)
    ]
    popt, pcov = curve_fit(
        model,
        t,
        y,
        p0=p0,
        sigma=sigma,
        absolute_sigma=True,
        bounds=(0, np.inf),
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))
    scale = np.array([1.0] * nstates + [1e6])
    return (popt * scale).tolist(), (perr * scale).tolist()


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


def _ringdown(
    data: ResidualPhotonsData, qubit: QubitId, kappa: float
) -> tuple[list, tuple[list[float], list[float]] | None]:
    """Fit all the Ramsey traces of a qubit with ``kappa`` [Hz], then their ring-down.

    Returns the photons of each trace, and the ring-down fit, if successful.
    """
    relaxes = data.relaxes
    n0 = []
    for state in STATES:
        fits = [fit_ramsey(data, qubit, state, r, kappa=kappa) for r in relaxes]
        n0.append([fit.n0 if fit is not None else None for fit in fits])
    valid = [[i for i, n in enumerate(ns) if n is not None] for ns in n0]
    if any(len(v) < 2 for v in valid):
        log.warning(f"Not enough Ramsey fits for the ring-down of qubit {qubit}.")
        return n0, None
    try:
        return n0, fit_ringdown(
            [relaxes[v] for v in valid],
            [np.array([ns[i][0] for i in v]) for ns, v in zip(n0, valid)],
            [np.array([ns[i][1] for i in v]) for ns, v in zip(n0, valid)],
        )
    except (RuntimeError, ValueError) as e:
        log.warning(f"Ring-down fit failed for qubit {qubit}: {e}")
        return n0, None


def _fit(data: ResidualPhotonsData) -> ResonatorDepletionResults:
    r"""Fit the residual photons of each trace, then their ring-down.

    The photons fitted from each Ramsey depend on :math:`\kappa` (cf.
    :func:`.utils.residual_photons_model`), which is in turn fitted from their
    ring-down. Thus, the Ramsey fits start from the calibrated :math:`\kappa`, and are
    repeated with the one of the ring-down, until it converges. Qubits whose constants
    are not calibrated are skipped.
    """
    results = ResonatorDepletionResults(native=data.native)
    for qubit in data.qubits:
        constants = data.dispersive_constants(qubit)
        if constants is None:
            continue
        kappa = constants.kappa
        for _ in range(KAPPA_ITERATIONS):
            n0, ringdown_fit = _ringdown(data, qubit, kappa)
            if ringdown_fit is None:
                break
            previous, kappa = kappa, ringdown_fit[0][-1]
            if abs(kappa - previous) < KAPPA_TOLERANCE * previous:
                break
        else:
            log.warning(f"Linewidth not converged for qubit {qubit}.")
        results.relax[qubit] = data.relaxes.tolist()
        results.n0[qubit] = n0
        if ringdown_fit is None:
            continue
        popt, perr = ringdown_fit
        results.photons[qubit] = [[p, e] for p, e in zip(popt[:-1], perr[:-1])]
        results.kappa[qubit] = [popt[-1], perr[-1]]
    return results


def _plot(
    data: ResidualPhotonsData,
    target: QubitId,
    fit: ResonatorDepletionResults | None = None,
) -> tuple[list[go.Figure], str]:
    """Residual photons as a function of the relax time, with the ring-down fit."""
    fig = go.Figure()
    if fit is None or target not in fit.n0:
        return [fig], ""
    relaxes = np.array(fit.relax[target])
    fitted = target in fit.kappa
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
        if fitted:
            grid = np.linspace(relaxes.min(), relaxes.max(), 200)
            fig.add_trace(
                fit_trace(
                    grid,
                    ringdown(grid, fit.photons[target][state][0], fit.kappa[target][0]),
                    index=state,
                    name=f"{name} fit",
                    legendgroup=name,
                )
            )
    fig.update_layout(
        showlegend=True,
        xaxis_title="Relax time [ns]",
        yaxis_title="Residual photons",
    )
    if not fitted:
        return [fig], ""
    names = ["Kappa [Hz]"] + [f"{STATE_NAMES[s]} photons" for s in STATES]
    values = [fit.kappa[target]] + fit.photons[target]
    return [fig], table_html(table_dict(target, names, values, display_error=True))


def _update(
    results: ResonatorDepletionResults, platform: CalibrationPlatform, target: QubitId
):
    """Store the linewidth, and the photons left by the native measurement."""
    if target not in results.kappa:
        return
    update.resonator_linewidth(results.kappa[target][0], platform, target)
    if results.native:
        update.residual_photons(
            dict(zip(STATES, results.photons[target])), platform, target
        )


resonator_depletion = Protocol(_acquisition, _fit, _plot, _update)
"""Ring-down of the readout resonator, after a measurement.

It is the residual photons protocol, sweeping the relax time between the first
measurement and the Ramsey. The photons fitted from each Ramsey decay as
:math:`n e^{-\\kappa t}`, which gives the linewidth :math:`\\kappa`, shared by the two
qubit states, and the photons :math:`n` left right after the measurement, for each
state.
"""
