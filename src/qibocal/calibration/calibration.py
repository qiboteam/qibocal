import warnings
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)
from scipy.sparse import lil_matrix

from .serialize import NdArray, SparseArray

QubitId = Annotated[int | str, Field(union_mode="left_to_right")]
"""Qubit name."""

QubitPairId = Annotated[
    tuple[QubitId, QubitId],
    BeforeValidator(lambda p: tuple(p.split("-")) if isinstance(p, str) else p),
    PlainSerializer(lambda p: f"{p[0]}-{p[1]}"),
]
"""Qubit pair name."""

CALIBRATION = "calibration.json"
"""Calibration file."""

Measure = tuple[float, float | None]
"""Measured is represented as two values: mean and error."""


class Model(BaseModel):
    """Global model, holding common configurations."""

    model_config = ConfigDict(extra="forbid")


class Resonator(Model):
    """Representation of resonator parameters."""

    bare_frequency: float | None = None
    """Bare resonator frequency [Hz]."""
    dressed_frequency: float | None = None
    """Dressed resonator frequency, with the qubit in :math:`|0\\rangle` [Hz]."""
    qudits_frequency: dict[int, float] = Field(default_factory=dict)
    r"""Dressed resonator frequency for each qudit state above the ground [Hz].

    It maps the state :math:`|j\rangle` of the qubit to the resonance frequency of the
    resonator, with the qubit in that state. The ground state one is
    :attr:`dressed_frequency`.
    """
    kappa: float | None = None
    r"""Loaded resonator linewidth :math:`\kappa / 2\pi` [Hz].

    It is the full width at half maximum of the resonance, and the decay rate of the
    resonator energy (thus of the photon number).
    """
    depletion_time: int | None = None
    """Depletion time [ns]."""
    bare_frequency_amplitude: float | None = None
    """Readout amplitude at high frequency."""
    punchout_amplitude: float | None = None
    """Readout amplitude found by the resonator punchout.

    It is a starting point for the measurement amplitude, which may be refined
    later on, e.g. optimizing the readout fidelity.
    """

    @property
    def dressed_shift(self) -> float | None:
        r"""Shift of the dressed resonator frequency from the bare one [Hz].

        It is the pull of the resonator by the qubit in :math:`|0\rangle`, i.e. the gap
        between the low and high power regimes of the punchout, approximately
        :math:`-g^2 / \Delta` (cf. :func:`.dispersive.dressed_resonator_frequency`).

        Null frequencies, used as placeholders, are not calibrated.
        """
        if not self.dressed_frequency or not self.bare_frequency:
            return None
        return self.dressed_frequency - self.bare_frequency

    @property
    def dispersive_shift(self) -> float | None:
        r"""Dispersive shift :math:`\chi` [Hz].

        Half the separation of the dressed resonator frequencies, with the qubit in
        :math:`|1\rangle` and :math:`|0\rangle` (cf. :func:`.dispersive.dispersive_shift`).

        Null frequencies, used as placeholders, are not calibrated.
        """
        excited = self.qudits_frequency.get(1)
        if not excited or not self.dressed_frequency:
            return None
        return (excited - self.dressed_frequency) / 2


class Transmon(Model):
    """Representation of Transmon parameters"""

    frequency_01: float | None = None
    """"0->1 transition frequency [Hz]."""
    frequency_12: float | None = None
    """1->2 transition frequency [Hz]."""
    maximum_frequency: float | None = None
    """Maximum transition frequency [Hz]."""
    asymmetry: float | None = None
    """Junctions asymmetry."""
    sweetspot: float | None = None
    """Transmon sweetspot [V]."""
    flux_coefficients: list[float] | None = None
    """Amplitude - frequency dispersion relation coefficients [Hz].

    Polynomial coefficients mapping the flux pulse amplitude [a.u.]
    to the qubit detuning [Hz].
    """

    @property
    def anharmonicity(self):
        """Anharmonicity of the qubit [Hz]."""
        if self.frequency_12 is None:
            return 0
        return self.frequency_12 - self.frequency_01

    @property
    def charging_energy(self):
        """Charging energy Ec [Hz]."""
        return -self.anharmonicity

    @property
    def josephson_energy(self):
        """Josephson energy [Hz].

        The following formula is the inversion of the maximum frequency
        obtained from the flux dependence protoco.

        """
        return (
            (self.maximum_frequency + self.charging_energy) ** 2
            / 8
            / self.charging_energy
        )

    def detuning(self, amplitude):
        """Qubit detuning [Hz] induced by a flux pulse of the given amplitude."""
        if self.flux_coefficients is None:
            return 0
        return np.polyval(self.flux_coefficients, amplitude)


class Readout(Model):
    """Readout parameters."""

    fidelity: float | None = None
    """Readout fidelity."""
    coupling: float | None = None
    r"""Qubit-resonator coupling :math:`g / 2\pi` [Hz]."""
    effective_temperature: float | None = None
    """Qubit effective temperature."""
    ground_state: list[float] = Field(default_factory=list)
    """Ground state position in IQ plane."""
    excited_state: list[float] = Field(default_factory=list)
    """Excited state position in IQ plane."""

    @property
    def assignment_fidelity(self):
        """Assignment fidelity."""
        return (1 + self.fidelity) / 2


class QubitCalibration(Model):
    """Container for calibration of single qubit."""

    resonator: Resonator = Field(default_factory=Resonator)
    """Resonator calibration."""
    qubit: Transmon = Field(default_factory=Transmon)
    """Transmon calibration."""
    readout: Readout = Field(default_factory=Readout)
    """Readout information."""
    t1: Measure | None = None
    """Relaxation time [ns]."""
    t2: Measure | None = None
    """T2 of the qubit [ns]."""
    t2_spin_echo: Measure | None = None
    """T2 hanh echo [ns]."""
    rb_fidelity: Measure | None = None
    """Standard rb pulse fidelity."""

    @model_validator(mode="before")
    @classmethod
    def _legacy_qudits_frequency(cls, data: Any) -> Any:
        """Load ``readout.qudits_frequency``, moved to :attr:`Resonator.qudits_frequency`."""
        if not isinstance(data, dict):
            return data
        readout = data.get("readout")
        if not isinstance(readout, dict) or "qudits_frequency" not in readout:
            return data
        warnings.warn(
            "'readout.qudits_frequency' is deprecated, and loaded as "
            "'resonator.qudits_frequency'. Dump the calibration again to update it.",
            DeprecationWarning,
            stacklevel=2,
        )
        readout = dict(readout)
        legacy = readout.pop("qudits_frequency")
        resonator = dict(data.get("resonator") or {})
        if resonator.get("qudits_frequency"):
            raise ValueError(
                "'qudits_frequency' is defined both in 'readout' and in 'resonator'."
            )
        resonator["qudits_frequency"] = legacy
        return data | {"readout": readout, "resonator": resonator}

    @property
    def resonator_detuning(self) -> float | None:
        r"""Detuning :math:`\Delta = \omega_{01} - \omega_r` of qubit and resonator [Hz].

        The bare resonator frequency is used, falling back on the dressed one if the
        former is not available. Their difference is of order :math:`g^2 / \Delta`, thus
        negligible in the dispersive regime. Null frequencies, used as placeholders, are
        not calibrated.
        """
        resonator = self.resonator.bare_frequency or self.resonator.dressed_frequency
        if not self.qubit.frequency_01 or not resonator:
            return None
        return self.qubit.frequency_01 - resonator


class CouplerCalibration(Model):
    """Container for calibration of a coupler."""

    coupler: Transmon = Field(default_factory=Transmon)
    """Transmon calibration."""
    idle_bias: float | None = None
    """Idle bias [a.u.] for minimizing always-on ZZ-interaction between adjacent qubits."""


class TwoQubitCalibration(Model):
    """Container for calibration of qubit pair."""

    rb_fidelity: Measure | None = None
    """Two qubit standard rb fidelity."""
    cz_fidelity: Measure | None = None
    """CZ interleaved rb fidelity."""
    coupling: list[float] | None = None
    """Qubit-qubit coupling."""
    coupler: QubitId | None = None
    """Coupler mediating the interaction if available."""


class Calibration(Model):
    """Calibration container."""

    single_qubits: dict[QubitId, QubitCalibration] = Field(default_factory=dict)
    """Dict with single qubit calibration."""
    couplers: dict[QubitId, CouplerCalibration] = Field(default_factory=dict)
    """Dict with couplers calibration."""
    two_qubits: dict[QubitPairId, TwoQubitCalibration] = Field(default_factory=dict)
    """Dict with qubit pairs calibration."""
    readout_mitigation_matrix: SparseArray | None = None
    """Readout mitigation matrix."""
    flux_crosstalk_matrix: NdArray | None = None
    """Crosstalk flux matrix."""

    def __eq__(self, other):
        if not isinstance(other, Calibration):
            return NotImplemented

        if (
            self.readout_mitigation_matrix is None
            and other.readout_mitigation_matrix is None
        ):
            rm_equal = True
        elif (
            self.readout_mitigation_matrix is None
            or other.readout_mitigation_matrix is None
        ):
            rm_equal = False
        else:
            rm_equal = np.array_equal(
                self.readout_mitigation_matrix.toarray(),
                other.readout_mitigation_matrix.toarray(),
            )

        if self.flux_crosstalk_matrix is None and other.flux_crosstalk_matrix is None:
            fc_equal = True
        elif self.flux_crosstalk_matrix is None or other.flux_crosstalk_matrix is None:
            fc_equal = False
        else:
            fc_equal = np.array_equal(
                self.flux_crosstalk_matrix, other.flux_crosstalk_matrix
            )

        return (
            self.single_qubits == other.single_qubits
            and self.couplers == other.couplers
            and self.two_qubits == other.two_qubits
            and rm_equal
            and fc_equal
        )

    def dump(self, path: Path):
        """Dump calibration model."""
        (path / CALIBRATION).write_text(
            self.model_dump_json(indent=4), encoding="utf-8"
        )

    @property
    def qubits(self) -> list:
        """List of qubits available in the model."""
        return list(self.single_qubits)

    @property
    def nqubits(self) -> int:
        """Number of qubits available."""
        return len(self.qubits)

    def qubit_index(self, qubit: QubitId):
        """Return qubit index from platform qubits."""
        return self.qubits.index(qubit)

    # TODO: add crosstalk object where I can do this
    def get_crosstalk_element(self, qubit1: QubitId, qubit2: QubitId):
        if self.flux_crosstalk_matrix is None:
            self.flux_crosstalk_matrix = np.zeros((self.nqubits, self.nqubits))
        a, b = self.qubit_index(qubit1), self.qubit_index(qubit2)
        return self.flux_crosstalk_matrix[a, b]

    def set_crosstalk_element(self, qubit1: QubitId, qubit2: QubitId, value: float):
        if self.flux_crosstalk_matrix is None:
            self.flux_crosstalk_matrix = np.zeros((self.nqubits, self.nqubits))
        a, b = self.qubit_index(qubit1), self.qubit_index(qubit2)
        self.flux_crosstalk_matrix[a, b] = value

    def _readout_mitigation_matrix_indices(self, target: tuple[QubitId, ...]):
        mask = sum(1 << self.qubit_index(i) for i in target)
        indices = [i for i in range(2**self.nqubits) if (i & mask) == i]
        return np.ix_(indices, indices)

    def set_readout_mitigation_matrix_element(
        self,
        target: list[QubitId],
        readout_mitigation_dict: dict[tuple[QubitId, ...], npt.NDArray[np.float64]],
    ):
        # create empty matrix if it doesn't exist
        if self.readout_mitigation_matrix is None:
            self.readout_mitigation_matrix = lil_matrix(
                (2**self.nqubits, 2**self.nqubits)
            )
        # compute indices
        ids = self._readout_mitigation_matrix_indices(target)
        # update matrix
        self.readout_mitigation_matrix[ids] = readout_mitigation_dict[tuple(target)]

    def get_readout_mitigation_matrix_element(
        self, target: list[QubitId]
    ) -> SparseArray:
        assert self.readout_mitigation_matrix is not None
        ids = self._readout_mitigation_matrix_indices(target)
        return self.readout_mitigation_matrix[ids]
