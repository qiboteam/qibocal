"""Residual photons after a measurement, from a Ramsey on the qubit."""

from dataclasses import dataclass, field, replace

import numpy as np
import plotly.graph_objects as go

from qibocal import update
from qibocal.auto.operation import Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ...plotting import PROB_STATE_1, TIME_NS, data_trace, fit_trace
from ...utils import table_dict, table_html
from .acquisition import DepletionParameters, ResidualPhotonsData, acquire
from .utils import (
    STATES,
    fit_residual_photons_cost,
    fix_decay,
    residual_photons_model,
    saturated,
)

__all__ = ["residual_photons"]

STATE_NAMES = {0: "Ground", 1: "Excited"}
"""Labels of the prepared states."""


@dataclass
class ResidualPhotonsParameters(DepletionParameters):
    """Residual photons inputs."""

    relax: float = 0
    """Wait time between the end of the first measurement and the Ramsey [ns]."""


@dataclass
class ResidualPhotonsResults(Results):
    """Residual photons outputs.

    All the values are lists over the prepared states (cf. :data:`.utils.STATES`), with
    ``None`` where the fit failed.
    """

    n0: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Photons in the resonator at the beginning of the Ramsey, and their error."""
    phi0: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Initial phase of the Ramsey [rad], and its error."""
    detuning: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Detuning of the qubit from the drive [Hz], and its error."""
    t2: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Ramsey coherence time [ns], and its error."""
    stretch: dict[QubitId, list[list[float] | None]] = field(default_factory=dict)
    """Stretch exponent of the decay, and its error.

    It is 1 for an exponential decay, and 2 for a Gaussian one.
    """
    saturated: dict[QubitId, list[bool]] = field(default_factory=dict)
    """Whether the photons are too many to be measured, for each state.

    Cf. :func:`.utils.saturated`. They are not stored in the calibration.
    """
    decay_fixed: dict[QubitId, bool] = field(default_factory=dict)
    """Whether the decay was fixed to the calibrated one, instead of fitted.

    In this case, :attr:`t2` and :attr:`stretch` are not fitted, and have no error.
    """
    fitted_parameters: dict[QubitId, list[list[float] | None]] = field(
        default_factory=dict
    )
    """Parameters of :func:`.utils.residual_photons_model`."""
    native: bool = False
    """Whether the photons are the ones left right after the native measurement.

    Only in this case they are stored in the calibration.
    """


@dataclass
class TraceFit:
    """Fit of a single Ramsey trace, cf. :func:`.utils.fit_residual_photons`."""

    popt: list[float]
    """Parameters of :func:`.utils.residual_photons_model`."""
    perr: list[float]
    """Errors of the parameters."""
    fixed: bool = False
    """Whether the decay was fixed, cf. :func:`.utils.fix_decay`."""
    cost: float = 0.0
    """Weighted residuals of the fit."""

    @property
    def n0(self) -> list[float]:
        """Photons at the beginning of the Ramsey, and their error."""
        return [self.popt[0], self.perr[0]]

    @property
    def phi0(self) -> list[float]:
        """Initial phase [rad], and its error."""
        return [self.popt[1], self.perr[1]]

    @property
    def detuning(self) -> list[float]:
        """Detuning of the qubit from the drive [Hz], and its error."""
        return [self.popt[4], self.perr[4]]

    @property
    def t2(self) -> list[float] | None:
        """Ramsey coherence time [ns], and its error.

        ``None`` if no decay is observed, i.e. it is much longer than the delays.
        """
        decay, error = self.popt[5], self.perr[5]
        return [1 / decay, error / decay**2] if decay > 0 else None

    @property
    def stretch(self) -> list[float]:
        """Stretch exponent of the decay, and its error."""
        return [self.popt[6], self.perr[6]]


def fit_ramsey(
    data: ResidualPhotonsData,
    qubit: QubitId,
    state: int,
    relax: float,
    kappa: float | None = None,
    sign: int | None = None,
) -> TraceFit | None:
    """Fit a single Ramsey trace.

    ``kappa`` [Hz] replaces the calibrated linewidth, if given, and ``sign`` selects the
    sign of the detuning guess (cf. :func:`.utils.fit_residual_photons`). ``None`` is
    returned if the constants are not calibrated, or the fit fails.
    """
    constants = data.dispersive_constants(qubit)
    if constants is not None and kappa is not None:
        constants = replace(constants, kappa=kappa)
    if constants is None:
        return None
    values = data.trace(qubit, state, relax)
    guess = data.ramsey_guess(qubit)
    fixed = fix_decay(values.wait, guess, data.freeze_decay)
    try:
        popt, perr, cost = fit_residual_photons_cost(
            values.wait,
            values.prob,
            values.error,
            constants,
            guess,
            fixed=fixed,
            sign=sign,
        )
    except (RuntimeError, ValueError) as e:
        log.warning(
            f"Residual photons fit failed for qubit {qubit}, state {state}, relax "
            f"{relax} ns: {e}"
        )
        return None
    return TraceFit(popt, perr, fixed, cost)


def _acquisition(
    params: ResidualPhotonsParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResidualPhotonsData:
    """Ramsey after a measurement, for the qubit prepared in both states."""
    return acquire(params, platform, targets, params.relax)


def _fit(data: ResidualPhotonsData) -> ResidualPhotonsResults:
    """Fit the residual photons, for each qubit and prepared state.

    Qubits whose constants are not calibrated are skipped.
    """
    (relax,) = data.relaxes
    results = ResidualPhotonsResults(native=bool(data.native and relax == 0))
    for qubit in data.qubits:
        if data.dispersive_constants(qubit) is None:
            continue
        fits = [fit_ramsey(data, qubit, state, relax) for state in STATES]
        for name in ("n0", "phi0", "detuning", "t2", "stretch"):
            getattr(results, name)[qubit] = [
                getattr(fit, name) if fit is not None else None for fit in fits
            ]
        results.fitted_parameters[qubit] = [
            fit.popt if fit is not None else None for fit in fits
        ]
        results.decay_fixed[qubit] = any(fit is not None and fit.fixed for fit in fits)
        constants = data.dispersive_constants(qubit)
        results.saturated[qubit] = [
            fit is not None and saturated(fit.n0[0], constants) for fit in fits
        ]
    return results


def _plot(
    data: ResidualPhotonsData,
    target: QubitId,
    fit: ResidualPhotonsResults | None = None,
) -> tuple[list[go.Figure], str]:
    """Excited state probability, for both prepared states, with their fits."""
    fig = go.Figure()
    constants = data.dispersive_constants(target)
    (relax,) = data.relaxes
    names, values = [], []
    for state in STATES:
        values_ = data.trace(target, state, relax)
        name = STATE_NAMES[state]
        fig.add_trace(
            data_trace(
                values_.wait,
                values_.prob,
                values_.error,
                index=state,
                name=name,
                legendgroup=name,
            )
        )
        if (
            fit is None
            or target not in fit
            or fit.fitted_parameters[target][state] is None
        ):
            continue
        waits = np.linspace(values_.wait.min(), values_.wait.max(), 20 * len(values_))
        fig.add_trace(
            fit_trace(
                waits,
                residual_photons_model(
                    waits, *fit.fitted_parameters[target][state], constants
                ),
                index=state,
                name=f"{name} fit",
                legendgroup=name,
            )
        )
        rows = {
            "n0": fit.n0,
            "phi0 [rad]": fit.phi0,
            "detuning [Hz]": fit.detuning,
        }
        if not fit.decay_fixed.get(target, False):
            rows |= {"T2* [ns]": fit.t2, "decay exponent": fit.stretch}
        for label, quantity in rows.items():
            # e.g. no T2* is reported, if no decay is observed
            if quantity[target][state] is not None:
                names.append(f"{name} {label}")
                values.append(quantity[target][state])

    fig.update_layout(
        showlegend=True,
        xaxis_title=TIME_NS,
        yaxis_title=PROB_STATE_1,
    )

    if constants is None:
        return [fig], ""
    report = ""
    if names:
        report += table_html(table_dict(target, names, values, display_error=True))
    report += table_html(
        table_dict(
            target,
            [
                "Readout amplitude [a.u.]",
                "Readout duration [ns]",
                "Readout envelope",
                "Relax [ns]",
                "Ring-down offset [ns]",
                "Kappa [Hz]",
                "Chi [Hz]",
                "Expected detuning [Hz]",
                "Expected T2* [ns]",
                "Decay",
            ],
            [
                data.amplitude[target],
                data.duration[target],
                data.envelope[target]["kind"],
                relax,
                data.offset[target],
                constants.kappa,
                constants.chi,
                data.guess[target]["detuning"],
                data.guess[target]["t2"],
                _decay_label(fit, target),
            ],
        )
    )
    return [fig], report


def _decay_label(fit: ResidualPhotonsResults | None, target: QubitId) -> str:
    """Whether the decay was fixed to the expected one, or fitted."""
    if fit is None or target not in fit:
        return "-"
    return "fixed (expected T2*)" if fit.decay_fixed.get(target, False) else "fitted"


def _update(
    results: ResidualPhotonsResults, platform: CalibrationPlatform, target: QubitId
):
    """Store the photons left after the native measurement, for each prepared state.

    Nothing is stored if the first measurement was altered, or followed by a relax time.
    The photons too many to be measured are not stored, cf. :func:`.utils.saturated`.
    """
    if not results.native:
        return
    saturation = results.saturated.get(target, [False] * len(STATES))
    photons = {}
    for state, n0, lost in zip(STATES, results.n0[target], saturation):
        if n0 is None:
            continue
        if lost:
            log.warning(
                f"Residual photons of qubit {target}, state {state}, not stored: the "
                "Ramsey contrast is lost, so they are too many to be measured. A lower "
                "probe amplitude, or the ring-down, measures them."
            )
            continue
        photons[state] = n0
    # the previous values are kept, rather than replaced by none
    if photons:
        update.residual_photons(photons, platform, target)


residual_photons = Protocol(_acquisition, _fit, _plot, _update)
"""Residual photons in the readout resonator, after a measurement.

A first measurement populates the resonator. After a wait time ``relax``, a detuned
Ramsey measures the ac-Stark shift and the dephasing induced by the photons left, and
a final measurement, after a ``buffer`` time, reads out the qubit. The qubit is
prepared in both states, before the first measurement.

The photons left at the beginning of the Ramsey are fitted with Eq. (1) of McClure et
al., Phys. Rev. Applied 5, 011001 (2016), cf. :func:`.utils.residual_photons_model`.
It requires the calibrated resonator linewidth and dispersive shift, while the qubit
detuning and coherence time are fitted. A Ramsey should be run first, to calibrate the
drive frequency and the coherence time used as initial guesses.
"""
