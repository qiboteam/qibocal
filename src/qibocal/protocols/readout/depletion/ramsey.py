"""Residual photons after a measurement, from a Ramsey on the qubit."""

from dataclasses import asdict, dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from pydantic import TypeAdapter
from qibolab import AcquisitionType, AveragingMode, Envelope, Parameter, Sweeper

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ...plotting import PROB_STATE_1, TIME_NS, data_trace, fit_trace
from ...utils import RangeLike, binomial_error, table_dict, table_html, to_range
from .utils import (
    STATES,
    DispersiveConstants,
    RamseyGuess,
    fit_residual_photons,
    residual_photons_model,
    residual_photons_sequences,
)

__all__ = ["residual_photons"]

STATE_NAMES = {0: "Ground", 1: "Excited"}
"""Labels of the prepared states."""


@dataclass
class ResidualPhotonsParameters(Parameters):
    """Residual photons inputs."""

    delay: RangeLike
    """Delay between the two RX90 pulses of the Ramsey [ns]."""
    detuning: float
    """Ramsey detuning [Hz], added to the drive frequency.

    It should be large compared to the ac-Stark shift of the residual photons, in order
    to separate the frequency modulation from the oscillation. The actual detuning of
    the qubit is fitted, such that only a rough drive frequency calibration is needed.
    """
    amplitude: float | None = None
    """Probe amplitude of the first measurement, populating the resonator.

    The first measurement is the native one, and its amplitude is kept, if not given.
    """
    duration: float | None = None
    """Probe duration of the first measurement [ns].

    The native one is kept, if not given. The acquisition is stretched to the same
    duration.
    """
    envelope: Envelope | None = None
    """Probe envelope of the first measurement.

    The native one is kept, if not given. E.g. ``{kind: rectangular}`` gives the square
    pulse of a passive depletion, while a shaped envelope assesses a depletion pulse,
    before promoting it to the native readout. The final measurement is never altered.
    """
    relax: float = 0
    """Wait time between the end of the first measurement and the Ramsey [ns]."""
    buffer: float = 400
    """Wait time between the end of the Ramsey and the final measurement [ns].

    It prevents the photons left from the first measurement from affecting the final
    one.
    """

    def __post_init__(self):
        if self.envelope is not None:
            self.envelope = TypeAdapter(Envelope).validate_python(self.envelope)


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
    fitted_parameters: dict[QubitId, list[list[float] | None]] = field(
        default_factory=dict
    )
    """Parameters of :func:`.utils.residual_photons_model`."""
    native: bool = False
    """Whether the photons are the ones left right after the native measurement.

    Only in this case they are stored in the calibration.
    """


ResidualPhotonsType = np.dtype(
    [("wait", np.float64), ("prob", np.float64), ("error", np.float64)]
)
"""Excited state probability, as a function of the Ramsey delay [ns]."""


@dataclass
class ResidualPhotonsData(Data):
    """Residual photons acquisition outputs."""

    amplitude: dict[QubitId, float] = field(default_factory=dict)
    """Probe amplitude of the first measurement."""
    duration: dict[QubitId, float] = field(default_factory=dict)
    """Probe duration of the first measurement [ns]."""
    envelope: dict[QubitId, dict] = field(default_factory=dict)
    """Probe envelope of the first measurement, serialized."""
    relax: float = 0
    """Wait time between the first measurement and the Ramsey [ns]."""
    native: bool = True
    """Whether the first measurement is the native one, without overrides."""
    offset: dict[QubitId, float] = field(default_factory=dict)
    """Further ring-down time before the Ramsey [ns].

    Cf. :attr:`.utils.ResidualPhotonsSequences.offset`.
    """
    constants: dict[QubitId, dict[str, float] | None] = field(default_factory=dict)
    """Fixed model parameters, cf. :class:`.utils.DispersiveConstants`."""
    guess: dict[QubitId, dict[str, float]] = field(default_factory=dict)
    """Initial guess of the Ramsey parameters, cf. :class:`.utils.RamseyGuess`."""
    data: dict[tuple[QubitId, int], npt.NDArray[ResidualPhotonsType]] = field(
        default_factory=dict
    )
    """Raw data, for each qubit and prepared state."""

    def dispersive_constants(self, qubit: QubitId) -> DispersiveConstants | None:
        """Fixed model parameters of a qubit, if calibrated."""
        constants = self.constants.get(qubit)
        return DispersiveConstants(**constants) if constants is not None else None

    def ramsey_guess(self, qubit: QubitId) -> RamseyGuess:
        """Initial guess of the Ramsey parameters of a qubit."""
        return RamseyGuess(**self.guess[qubit])


def _acquisition(
    params: ResidualPhotonsParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResidualPhotonsData:
    """Ramsey after a measurement, for the qubit prepared in both states."""
    constants = {}
    for qubit in targets:
        qubit_constants = DispersiveConstants.from_platform(platform, qubit)
        if qubit_constants is None:
            log.warning(
                f"Resonator linewidth or dispersive shift not calibrated for qubit "
                f"{qubit}: the residual photons will not be fitted."
            )
        constants[qubit] = (
            asdict(qubit_constants) if qubit_constants is not None else None
        )

    experiment = residual_photons_sequences(
        platform,
        targets,
        relax=params.relax,
        buffer=params.buffer,
        amplitude=params.amplitude,
        duration=params.duration,
        envelope=params.envelope,
    )

    updates = []
    for qubit in targets:
        channel = platform.qubits[qubit].drive
        frequency = platform.config(channel).frequency
        updates.append({channel: {"frequency": frequency + params.detuning}})

    sweeper = Sweeper(
        parameter=Parameter.duration,
        range=to_range(params.delay),
        pulses=experiment.ramsey,
    )
    results = platform.execute(
        [experiment.sequences[state] for state in STATES],
        [[sweeper]],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        updates=updates,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    populate = experiment.populate[STATES[0]]
    data = ResidualPhotonsData(
        amplitude={q: populate[q].probe.amplitude for q in targets},
        duration={q: populate[q].probe.duration for q in targets},
        envelope={q: populate[q].probe.envelope.model_dump() for q in targets},
        relax=params.relax,
        native=all(
            value is None
            for value in (params.amplitude, params.duration, params.envelope)
        ),
        offset=experiment.offset,
        constants=constants,
        guess={
            q: asdict(RamseyGuess.from_platform(platform, q, params.detuning))
            for q in targets
        },
    )
    for qubit in targets:
        for state in STATES:
            prob = results[experiment.measure[state][qubit].id]
            data.register_qubit(
                ResidualPhotonsType,
                (qubit, state),
                {
                    "wait": sweeper.values,
                    "prob": prob,
                    "error": binomial_error(prob, params.nshots),
                },
            )
    return data


def _fit(data: ResidualPhotonsData) -> ResidualPhotonsResults:
    """Fit the residual photons, for each qubit and prepared state.

    Qubits whose constants are not calibrated are skipped.
    """
    results = ResidualPhotonsResults(native=data.native and data.relax == 0)
    for qubit in data.qubits:
        constants = data.dispersive_constants(qubit)
        if constants is None:
            continue
        n0, phi0, detuning, t2, stretch, popts = [], [], [], [], [], []
        for state in STATES:
            values = data[qubit, state]
            try:
                popt, perr = fit_residual_photons(
                    values.wait,
                    values.prob,
                    values.error,
                    constants,
                    data.ramsey_guess(qubit),
                )
            except (RuntimeError, ValueError) as e:
                log.warning(
                    f"Residual photons fit failed for qubit {qubit}, state {state}: {e}"
                )
                for values_ in (n0, phi0, detuning, t2, stretch, popts):
                    values_.append(None)
                continue
            n0.append([popt[0], perr[0]])
            phi0.append([popt[1], perr[1]])
            detuning.append([popt[4], perr[4]])
            t2.append(
                [1 / popt[5], perr[5] / popt[5] ** 2]
                if popt[5] > 0
                else [float("inf"), None]
            )
            stretch.append([popt[6], perr[6]])
            popts.append(popt)
        results.n0[qubit] = n0
        results.phi0[qubit] = phi0
        results.detuning[qubit] = detuning
        results.t2[qubit] = t2
        results.stretch[qubit] = stretch
        results.fitted_parameters[qubit] = popts
    return results


def _plot(
    data: ResidualPhotonsData,
    target: QubitId,
    fit: ResidualPhotonsResults | None = None,
) -> tuple[list[go.Figure], str]:
    """Excited state probability, for both prepared states, with their fits."""
    fig = go.Figure()
    constants = data.dispersive_constants(target)
    names, values = [], []
    for state in STATES:
        values_ = data[target, state]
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
        names += [
            f"{name} n0",
            f"{name} phi0 [rad]",
            f"{name} detuning [Hz]",
            f"{name} T2* [ns]",
            f"{name} decay exponent",
        ]
        values += [
            fit.n0[target][state],
            fit.phi0[target][state],
            fit.detuning[target][state],
            fit.t2[target][state],
            fit.stretch[target][state],
        ]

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
            ],
            [
                data.amplitude[target],
                data.duration[target],
                data.envelope[target]["kind"],
                data.relax,
                data.offset[target],
                constants.kappa,
                constants.chi,
                data.guess[target]["detuning"],
                data.guess[target]["t2"],
            ],
        )
    )
    return [fig], report


def _update(
    results: ResidualPhotonsResults, platform: CalibrationPlatform, target: QubitId
):
    """Store the photons left after the native measurement, for each prepared state.

    Nothing is stored if the first measurement was altered, or followed by a relax time.
    """
    if not results.native:
        return
    photons = {
        state: n0 for state, n0 in zip(STATES, results.n0[target]) if n0 is not None
    }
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
