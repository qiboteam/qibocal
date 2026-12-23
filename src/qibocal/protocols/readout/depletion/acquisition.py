"""Acquisition shared by the resonator depletion protocols.

The qubit is prepared in both states, a first measurement populates the resonator,
and after a ``relax`` time a detuned Ramsey is swept, followed by the final
measurement. The relax time is either fixed, or swept as well.
"""

from dataclasses import asdict, dataclass, field

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter
from qibolab import AcquisitionType, AveragingMode, Envelope, Parameter, Sweeper

from qibocal.auto.operation import Data, Parameters, QubitId
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log

from ...utils import RangeLike, binomial_error, to_range
from .utils import (
    FREEZE_DECAY,
    STATES,
    DispersiveConstants,
    RamseyGuess,
    residual_photons_sequences,
)

__all__ = ["DepletionParameters", "ResidualPhotonsData", "acquire"]


@dataclass
class DepletionParameters(Parameters):
    """Inputs shared by the resonator depletion protocols."""

    delay: RangeLike
    """Delay between the two RX90 pulses of the Ramsey [ns]."""
    detuning: float
    """Ramsey detuning [Hz].

    It is implemented by the phase of the second RX90 pulse, which advances by
    :math:`2\\pi \\Delta t` with the delay :math:`t`, keeping the drive frequency, and
    thus the preparation of the excited state, calibrated.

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
    buffer: float = 400
    """Wait time between the end of the Ramsey and the final measurement [ns].

    It prevents the photons left from the first measurement from affecting the final
    one.
    """
    freeze_decay: float | None = FREEZE_DECAY
    """Ratio of the calibrated :math:`T_2^*` to the delay range, above which the decay
    is fixed, instead of fitted.

    Delays much shorter than :math:`T_2^*` do not constrain the decay, which would only
    increase the error on the photons, cf. :func:`.utils.fix_decay`. If ``None``, the
    decay is always fitted.
    """

    def __post_init__(self):
        if self.envelope is not None:
            self.envelope = TypeAdapter(Envelope).validate_python(self.envelope)

    @property
    def native(self) -> bool:
        """Whether the first measurement is the native one, without overrides."""
        return all(
            value is None for value in (self.amplitude, self.duration, self.envelope)
        )


ResidualPhotonsType = np.dtype(
    [
        ("relax", np.float64),
        ("wait", np.float64),
        ("prob", np.float64),
        ("error", np.float64),
    ]
)
"""Excited state probability, as a function of the relax time and Ramsey delay [ns]."""


@dataclass
class ResidualPhotonsData(Data):
    """Resonator depletion acquisition outputs."""

    amplitude: dict[QubitId, float] = field(default_factory=dict)
    """Probe amplitude of the first measurement."""
    duration: dict[QubitId, float] = field(default_factory=dict)
    """Probe duration of the first measurement [ns]."""
    envelope: dict[QubitId, dict] = field(default_factory=dict)
    """Probe envelope of the first measurement, serialized."""
    native: bool = True
    """Whether the first measurement is the native one, without overrides."""
    offset: dict[QubitId, float] = field(default_factory=dict)
    """Further ring-down time before the Ramsey, besides the relax time [ns].

    Cf. :attr:`.utils.ResidualPhotonsSequences.offset`.
    """
    constants: dict[QubitId, dict[str, float] | None] = field(default_factory=dict)
    """Fixed model parameters, cf. :class:`.utils.DispersiveConstants`."""
    guess: dict[QubitId, dict[str, float]] = field(default_factory=dict)
    """Initial guess of the Ramsey parameters, cf. :class:`.utils.RamseyGuess`."""
    freeze_decay: float | None = FREEZE_DECAY
    """Cf. :attr:`DepletionParameters.freeze_decay`."""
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

    @property
    def relaxes(self) -> npt.NDArray:
        """Relax times [ns], without repetitions."""
        return np.unique(next(iter(self.data.values())).relax)

    def trace(
        self, qubit: QubitId, state: int, relax: float
    ) -> npt.NDArray[ResidualPhotonsType]:
        """Ramsey trace of a qubit and prepared state, at a given relax time."""
        values = self.data[qubit, state]
        return values[values.relax == relax]


def acquire(
    params: DepletionParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
    relax: float | RangeLike,
) -> ResidualPhotonsData:
    """Ramsey after a measurement, for the qubit prepared in both states.

    ``relax`` is either a fixed relax time [ns], or a range to sweep, as the outer loop
    of the Ramsey delay.
    """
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

    swept = not np.isscalar(relax)
    experiment = residual_photons_sequences(
        platform,
        targets,
        relax=0 if swept else relax,
        buffer=params.buffer,
        amplitude=params.amplitude,
        duration=params.duration,
        envelope=params.envelope,
    )

    wait = Sweeper(
        parameter=Parameter.duration,
        range=to_range(params.delay),
        pulses=experiment.ramsey,
    )
    # the detuning is a phase ramp of the second pi/2 pulse, keeping the drive
    # frequency, and thus the preparation of the excited state, calibrated
    # the ramp is not wrapped: the drivers sweep a range with a fixed step, and wrap
    # the phase themselves
    phase = Sweeper(
        parameter=Parameter.relative_phase,
        values=2 * np.pi * params.detuning * wait.values * 1e-9,
        pulses=experiment.phase,
    )
    sweepers = [[wait, phase]]
    relaxes = np.array([relax], dtype=float)
    if swept:
        relax_sweeper = Sweeper(
            parameter=Parameter.duration,
            range=to_range(relax),
            pulses=experiment.relax,
        )
        sweepers.insert(0, [relax_sweeper])
        relaxes = relax_sweeper.values
    results = platform.execute(
        [experiment.sequences[state] for state in STATES],
        sweepers,
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    populate = experiment.populate[STATES[0]]
    data = ResidualPhotonsData(
        amplitude={q: populate[q].probe.amplitude for q in targets},
        duration={q: populate[q].probe.duration for q in targets},
        envelope={
            q: populate[q].probe.envelope.model_dump(mode="json") for q in targets
        },
        native=params.native,
        freeze_decay=params.freeze_decay,
        offset=experiment.offset,
        constants=constants,
        guess={
            q: asdict(RamseyGuess.from_platform(platform, q, params.detuning))
            for q in targets
        },
    )
    relax_grid, wait_grid = np.meshgrid(relaxes, wait.values, indexing="ij")
    for qubit in targets:
        for state in STATES:
            prob = np.asarray(results[experiment.measure[state][qubit].id])
            data.register_qubit(
                ResidualPhotonsType,
                (qubit, state),
                {
                    "relax": relax_grid.ravel(),
                    "wait": wait_grid.ravel(),
                    "prob": prob.ravel(),
                    "error": binomial_error(prob, params.nshots).ravel(),
                },
            )
    return data
