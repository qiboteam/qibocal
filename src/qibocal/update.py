"""Helper functions to update parameters in platform."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, TypeAdapter
from qibolab import (
    Platform,
    Pulse,
    PulseSequence,
    Readout,
    Rectangular,
    VirtualZ,
)

from qibocal.auto.operation import QubitId, QubitPairId
from qibocal.calibration.calibration import TwoQubitCalibration
from qibocal.natives import native_pair, two_qubit_native

if TYPE_CHECKING:
    from qibocal.calibration import CalibrationPlatform

CLASSIFICATION_PARAMS = [
    "threshold",
    "iq_angle",
    "mean_gnd_states",
    "mean_exc_states",
    "classifier_hpars",
]


_QPAIR_DUMPER = TypeAdapter(QubitPairId)


def _dump_pair(pair: QubitPairId) -> str:
    """Convert a QubitPairId to its string representation."""
    return _QPAIR_DUMPER.dump_python(pair)


def replace[M: BaseModel](model: M, **update: Any) -> M:
    """Replace interface for pydantic models."""
    return model.model_copy(update=update)


def readout_frequency(freq: float, platform: Platform, qubit: QubitId):
    """Update readout frequency value in platform for specific qubit."""
    ro_channel = platform.qubits[qubit].probe
    platform.update({f"configs.{ro_channel}.frequency": freq})


def bare_resonator_frequency(freq: float, platform: Platform, qubit: QubitId):
    """Update bare resonator frequency value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].resonator.bare_frequency = freq


def dressed_resonator_frequency(
    freq: float, platform: Platform, qubit: QubitId, state: int = 0
):
    """Update dressed resonator frequency, with the qubit in ``state``."""
    resonator = platform.calibration.single_qubits[qubit].resonator
    resonator.dressed_frequencies[state] = freq


def resonator_linewidth(kappa: float, platform: Platform, qubit: QubitId):
    """Update loaded resonator linewidth [Hz] for specific qubit."""
    platform.calibration.single_qubits[qubit].resonator.kappa = kappa


def time_of_flight(tof: float, platform: Platform, qubit: QubitId):
    """Update the time of flight [ns] of the readout signal, for specific qubit."""
    platform.calibration.single_qubits[qubit].readout.time_of_flight = tof


DEFAULT_READOUT_DURATION = 2000
"""Duration [ns] of a :func:`rectangular_readout`, unless specified.

It is the default probe duration of the resonator spectroscopies, and the duration of
the measurement created by :func:`default_measurement`.
"""


def rectangular_readout(
    amplitude: float, duration: float = DEFAULT_READOUT_DURATION
) -> Readout:
    """Rectangular readout, acquired for the whole probe duration.

    This is the probe used by the resonator spectroscopies, and the measurement that
    is created when none is available (cf. :func:`default_measurement`).
    """
    return Readout.from_probe(
        Pulse(duration=duration, amplitude=amplitude, envelope=Rectangular())
    )


def default_measurement(amp: float, platform: Platform, qubit: QubitId) -> bool:
    """Create the measurement for specific qubit, only if it has none yet.

    The measurement is a :func:`rectangular_readout`, of duration
    :data:`DEFAULT_READOUT_DURATION`. An existing measurement is never modified.

    Returns whether the measurement has been created.
    """
    if platform.natives.single_qubit[qubit].MZ is not None:
        return False
    channel = platform.qubits[qubit].acquisition
    readout = rectangular_readout(amp)
    # the native measurement, in its serialized form
    platform.update(
        {f"native_gates.single_qubit.{qubit}.MZ": [(channel, readout.model_dump())]}
    )
    return True


def readout_amplitude(amp: float, platform: Platform, qubit: QubitId):
    """Update readout amplitude value in platform for specific qubit.

    If the qubit has no measurement yet, it is created by :func:`default_measurement`.
    """
    if default_measurement(amp, platform, qubit):
        return
    platform.update({f"native_gates.single_qubit.{qubit}.MZ.0.1.probe.amplitude": amp})


def punchout_amplitude(amp: float, platform: "CalibrationPlatform", qubit: QubitId):
    """Record the readout amplitude found by the punchout, for specific qubit."""
    platform.calibration.single_qubits[qubit].resonator.punchout_amplitude = amp


def drive_frequency(freq: float | tuple | list, platform: Platform, qubit: QubitId):
    """Update drive frequency value in platform for specific qubit."""
    if isinstance(freq, Iterable):
        freq = freq[0]
    drive_channel = platform.qubits[qubit].drive
    platform.update({f"configs.{drive_channel}.frequency": freq})


def drive_amplitude(
    amp: float | tuple | list, rx90: bool, platform: Platform, qubit: QubitId
):
    """Update drive frequency value in platform for specific qubit."""
    if isinstance(amp, Iterable):
        amp = amp[0]
    if rx90:
        platform.update({f"native_gates.single_qubit.{qubit}.RX90.0.1.amplitude": amp})
    else:
        platform.update({f"native_gates.single_qubit.{qubit}.RX.0.1.amplitude": amp})


def drive_duration(
    duration: float | tuple | list, rx90: bool, platform: Platform, qubit: QubitId
):
    """Update drive duration value in platform for specific qubit."""
    if isinstance(duration, Iterable):
        duration = duration[0]
    if rx90:
        platform.update(
            {f"native_gates.single_qubit.{qubit}.RX90.0.1.duration": duration}
        )
    else:
        platform.update(
            {f"native_gates.single_qubit.{qubit}.RX.0.1.duration": duration}
        )


def lo_frequency(
    freq: float,
    platform: Platform,
    qubit: QubitId,
    channel_type: Literal["probe", "drive"] = "probe",
):
    """Update LO frequency value in platform for specific qubit."""
    channel = getattr(platform.qubits[qubit], channel_type)
    lo_channel = platform.channels[channel].lo
    platform.update({f"configs.{lo_channel}.frequency": freq})


def lo_attenuation(
    attenuation: float,
    platform: Platform,
    qubit: QubitId,
    channel_type: Literal["probe", "drive"] = "probe",
):
    """Update LO attenuation value in platform for specific qubit."""
    channel = getattr(platform.qubits[qubit], channel_type)
    lo_channel = platform.channels[channel].lo
    platform.update({f"configs.{lo_channel}.power": attenuation})


def crosstalk_matrix(
    matrix_element: float, platform: Platform, qubit: QubitId, flux_qubit: QubitId
):
    """Update crosstalk_matrix element."""
    if platform.calibration.flux_crosstalk_matrix is None:
        platform.calibration.flux_crosstalk_matrix = np.zeros(
            (platform.calibration.nqubits, platform.calibration.nqubits)
        )
    platform.calibration.set_crosstalk_element(qubit, flux_qubit, matrix_element)


def iq_angle(angle: float, platform: Platform, qubit: QubitId):
    """Update iq angle value in platform for specific qubit."""
    ro_channel = platform.qubits[qubit].acquisition
    platform.update({f"configs.{ro_channel}.iq_angle": angle})


def threshold(threshold: float, platform: Platform, qubit: QubitId):
    ro_channel = platform.qubits[qubit].acquisition
    platform.update({f"configs.{ro_channel}.threshold": threshold})


def mean_gnd_states(ground_state: list, platform: Platform, qubit: QubitId):
    """Update mean ground state value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].readout.ground_state = ground_state


def mean_exc_states(excited_state: list, platform: Platform, qubit: QubitId):
    """Update mean excited state value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].readout.excited_state = excited_state


def readout_fidelity(fidelity: float, platform: Platform, qubit: QubitId):
    """Update fidelity of single shot classification."""
    platform.calibration.single_qubits[qubit].readout.fidelity = fidelity


def residual_photons(
    photons: dict[int, tuple[float, float | None]], platform: Platform, qubit: QubitId
):
    """Update the photons left in the resonator after the measurement, by qubit state.

    The previous values are all replaced, such that they always come from the same
    measurement.
    """
    platform.calibration.single_qubits[qubit].readout.residual_photons = {
        state: tuple(value) for state, value in photons.items()
    }


def virtual_phases(
    phases: dict[QubitId, float], native: str, platform: Platform, pair: QubitPairId
):
    native_sequence = two_qubit_native(platform, pair, native)
    new_native = PulseSequence()
    if len(native_sequence) > 1:
        new_native.append(native_sequence[0])
    else:  # pragma: no cover
        new_native = native_sequence
    for qubit, phase in phases.items():
        if set(qubit) == set(pair):
            new_native.append((platform.qubits[qubit[0]].drive, VirtualZ(phase=phase)))

    path = f"native_gates.two_qubit.{_dump_pair(native_pair(pair, native))}.{native}"
    platform.update({path: new_native})


def cz_flux_path(pair: QubitPairId) -> str:
    """Parameters path of the CZ flux pulse of ``pair``."""
    return f"native_gates.two_qubit.{_dump_pair(native_pair(pair, 'CZ'))}.CZ.0.1"


def CZ_duration(duration: float, platform: Platform, pair: QubitPairId):
    """Update CZ duration for specific pair."""
    platform.update({f"{cz_flux_path(pair)}.duration": duration})


def CZ_amplitude(amp: float, platform: Platform, pair: QubitPairId):
    """Update CZ amplitude for specific pair."""
    platform.update({f"{cz_flux_path(pair)}.amplitude": amp})


def iSWAP_duration(duration: float, platform: Platform, pair: QubitPairId):
    """Update iSWAP_duration duration for specific pair."""
    platform.update(
        {
            f"native_gates.two_qubit.{_dump_pair(native_pair(pair, 'iSWAP'))}"
            ".iSWAP.0.1.duration": duration
        }
    )


def iSWAP_amplitude(amp: float, platform: Platform, pair: QubitPairId):
    """Update iSWAP_duration amplitude for specific pair."""
    platform.update(
        {
            f"native_gates.two_qubit.{_dump_pair(native_pair(pair, 'iSWAP'))}"
            ".iSWAP.0.1.amplitude": amp
        }
    )


def cnot_sequence(cr_sequence: PulseSequence, platform: Platform, pair: QubitPairId):
    """Update CNOT gate for specific pair."""
    platform.update({f"native_gates.two_qubit.{_dump_pair(pair)}.CNOT": cr_sequence})


def t1(t1: int, platform: Platform, qubit: QubitId):
    """Update t1 value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].t1 = tuple(t1)


def t2(t2: float, platform: Platform, qubit: QubitId):
    """Update t2 value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].t2 = tuple(t2)


def t2_spin_echo(t2_spin_echo: float, platform: Platform, qubit: QubitId):
    """Update t2 echo value in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].t2_spin_echo = tuple(t2_spin_echo)


def drag_pulse_beta(beta: float, platform: Platform, qubit: QubitId):
    """Update beta parameter value in platform for specific qubit."""
    platform.update(
        {
            f"native_gates.single_qubit.{qubit}.RX.0.1.envelope.kind": "drag",
            f"native_gates.single_qubit.{qubit}.RX.0.1.envelope.beta": beta,
        }
    )


def sweetspot(sweetspot: float, platform: Platform, qubit: QubitId):
    """Update sweetspot parameter in platform for specific qubit."""
    platform.calibration.single_qubits[qubit].qubit.sweetspot = sweetspot


def flux_offset(offset: float, platform: Platform, qubit: QubitId):
    """Update flux offset parameter in platform for specific qubit."""
    platform.update({f"configs.{platform.qubits[qubit].flux}.offset": offset})


def flux_latency(latency: float, platform: Platform, qubit: QubitId):
    """Update the latency of the flux line in platform for specific qubit."""
    platform.update({f"configs.{platform.qubits[qubit].flux}.latency": latency})


def drive_latency(latency: float, platform: Platform, qubit: QubitId):
    """Update the latency of the drive line in platform for specific qubit."""
    platform.update({f"configs.{platform.qubits[qubit].drive}.latency": latency})


def frequency_12_transition(frequency: float, platform: Platform, qubit: QubitId):
    channel = platform.qubits[qubit].drive_extra[1, 2]
    platform.update({f"configs.{channel}.frequency": frequency})
    platform.calibration.single_qubits[qubit].qubit.frequency_12 = frequency


def readout_coupling(g: float, platform: Platform, qubit: QubitId):
    platform.calibration.single_qubits[qubit].readout.coupling = g


def pair_coupling(g: list[float], platform: Platform, pair: QubitPairId):
    platform.calibration.two_qubits.setdefault(pair, TwoQubitCalibration()).coupling = g


def kernel(kernel: np.ndarray, platform: Platform, qubit: QubitId):
    ro_channel = platform.qubits[qubit].acquisition
    platform.update({f"configs.{ro_channel}.kernel": kernel})
