import numpy as np
import pytest
from scipy.sparse import lil_matrix

from qibocal.calibration.calibration import (
    CALIBRATION,
    QubitCalibration,
    Resonator,
    TwoQubitCalibration,
)
from qibocal.calibration.dispersive import (
    coupling_from_dispersive_shift,
    dispersive_shift,
    dressed_resonator_frequency,
)
from qibocal.calibration.platform import Calibration


def assert_close_lil_sparse(a, b, atol=1e-8, rtol=1e-5):
    a_csr, b_csr = a.tocsr(), b.tocsr()
    return (
        a_csr.shape == b_csr.shape
        and np.allclose(a_csr.data, b_csr.data, atol=atol, rtol=rtol)
        and np.array_equal(a_csr.indices, b_csr.indices)
        and np.array_equal(a_csr.indptr, a_csr.indptr)
    )


def test_serialization_single_qubits(tmp_path):
    """Testing serialization forn single qubits."""

    cal = Calibration()

    for i in range(2):
        cal.single_qubits[i] = QubitCalibration()

        assert cal.single_qubits[i].resonator.dressed_shift is None
        assert cal.single_qubits[i].resonator.dispersive_shift is None
        assert cal.single_qubits[i].resonator_detuning is None
        cal.single_qubits[i].resonator.bare_frequency = 7e9
        cal.single_qubits[i].resonator.dressed_frequencies[0] = 7.001e9
        cal.single_qubits[i].resonator.dressed_frequencies[1] = 7.0006e9
        cal.single_qubits[i].resonator.kappa = 1e6
        assert np.isclose(cal.single_qubits[i].resonator.dressed_shift, 0.001e9)
        assert np.isclose(cal.single_qubits[i].resonator.dispersive_shift, -0.0002e9)
        cal.single_qubits[i].qubit.frequency_01 = 5e9
        assert cal.single_qubits[i].resonator_detuning == -2e9
        assert cal.single_qubits[i].qubit.anharmonicity == 0.0
        cal.single_qubits[i].qubit.frequency_12 = 4.8e9
        cal.single_qubits[i].qubit.maximum_frequency = cal.single_qubits[
            0
        ].qubit.frequency_01
        cal.single_qubits[i].t1 = (10e6, 1e6)

        assert cal.single_qubits[i].qubit.anharmonicity == -0.2e9
        assert cal.single_qubits[i].qubit.charging_energy == 0.2e9
        assert (
            cal.single_qubits[i].qubit.josephson_energy
            == (
                cal.single_qubits[i].qubit.maximum_frequency
                + cal.single_qubits[i].qubit.charging_energy
            )
            ** 2
            / 8
            / cal.single_qubits[i].qubit.charging_energy
        )

        cal.single_qubits[i].readout.fidelity = 0.9
        assert cal.single_qubits[i].readout.assignment_fidelity == 0.95
    assert cal.nqubits == 2
    assert cal.qubits == list(range(2))

    cal.dump(tmp_path)
    new_cal = cal.model_validate_json((tmp_path / CALIBRATION).read_text())

    assert new_cal == cal


def test_serialization_qubit_pairs(tmp_path):
    """Testing serialization for qubit pairs."""

    cal = Calibration()
    cal.two_qubits[0, 1] = TwoQubitCalibration(
        rb_fidelity=[0.99, 0.1], coupling=[0.5, 0.01], coupler="coupler_01"
    )
    cal.dump(tmp_path)
    new_cal = cal.model_validate_json((tmp_path / CALIBRATION).read_text())
    assert new_cal == cal
    assert new_cal.two_qubits[0, 1].coupler == "coupler_01"


def test_serialization_crosstalk_matrix(tmp_path):
    """Testing serialization from crosstalk matrix."""

    cal = Calibration()
    for i in range(5):
        cal.single_qubits[f"A{i}"] = QubitCalibration()

    nqubits = cal.nqubits
    assert cal.get_crosstalk_element("A0", "A1") == 0
    cal.flux_crosstalk_matrix = None
    cal.set_crosstalk_element("A0", "A1", 1)
    assert cal.get_crosstalk_element("A0", "A1") == 1

    cal.flux_crosstalk_matrix = np.random.rand(nqubits, nqubits)
    assert cal.get_crosstalk_element("A0", "A1") == cal.flux_crosstalk_matrix[0, 1]

    cal.set_crosstalk_element("A3", "A4", 99)

    cal.dump(tmp_path)
    new_cal = cal.model_validate_json((tmp_path / CALIBRATION).read_text())
    assert cal.get_crosstalk_element("A3", "A4") == 99
    np.testing.assert_allclose(
        new_cal.flux_crosstalk_matrix, new_cal.flux_crosstalk_matrix
    )


def test_serialization_readout(tmp_path):
    """Test serialization for readout mitigation matrix."""

    cal = Calibration()
    for i in range(5):
        cal.single_qubits[f"A{i}"] = QubitCalibration()

    cal.readout_mitigation_matrix = lil_matrix((2**cal.nqubits, 2**cal.nqubits))

    cal.readout_mitigation_matrix[0, 5] = 42
    cal.dump(tmp_path)
    new_cal = cal.model_validate_json((tmp_path / CALIBRATION).read_text())
    assert_close_lil_sparse(
        new_cal.readout_mitigation_matrix, new_cal.readout_mitigation_matrix
    )


def _transmon_resonator_frequencies(qubit, resonator, coupling, anharmonicity):
    """Exact dressed resonator frequencies, for the qubit in 0 and 1.

    Duffing oscillator coupled to a resonator, in the rotating-wave approximation.
    """
    levels = 6
    b = np.diag(np.sqrt(np.arange(1, levels)), 1)
    eye = np.eye(levels)
    q, r = np.kron(b, eye), np.kron(eye, b)
    hamiltonian = (
        qubit * q.T @ q
        + anharmonicity / 2 * q.T @ q.T @ q @ q
        + resonator * r.T @ r
        + coupling * (r.T @ q + q.T @ r)
    )
    energies, states = np.linalg.eigh(hamiltonian)
    # label eigenstates by their largest overlap with bare states
    labels = np.argmax(np.abs(states) ** 2, axis=0)
    energy = {divmod(label, levels): e for label, e in zip(labels, energies)}
    return [energy[(j, 1)] - energy[(j, 0)] for j in (0, 1)]


@pytest.mark.parametrize("qubit", [5.0e9, 6.0e9, 6.5e9, 7.6e9, 8.0e9])
def test_dispersive_relations(qubit):
    resonator, coupling, anharmonicity = 7.0e9, 50e6, -200e6
    detuning = qubit - resonator
    exact = _transmon_resonator_frequencies(qubit, resonator, coupling, anharmonicity)

    # within a few percent of the shifts, i.e. the dispersive approximation
    shift = dressed_resonator_frequency(resonator, qubit, coupling) - resonator
    assert np.isclose(exact[0] - resonator, shift, rtol=0.05)
    chi = dispersive_shift(coupling, detuning, anharmonicity)
    assert np.isclose((exact[1] - exact[0]) / 2, chi, rtol=0.05)

    # inversions
    assert np.isclose(
        coupling_from_dispersive_shift(chi, detuning, anharmonicity), coupling
    )
    two_level = dispersive_shift(coupling, detuning)
    assert np.isclose(two_level, coupling**2 / detuning)
    assert np.isclose(coupling_from_dispersive_shift(two_level, detuning), coupling)


def test_resonator_detuning_fallback():
    cal = QubitCalibration()
    cal.qubit.frequency_01 = 5e9
    cal.resonator.dressed_frequencies[0] = 7.001e9
    assert np.isclose(cal.resonator_detuning, -2.001e9)
    # null frequencies are placeholders, thus not calibrated
    cal.resonator.bare_frequency = 0.0
    assert np.isclose(cal.resonator_detuning, -2.001e9)
    assert cal.resonator.dressed_shift is None
    cal.resonator.dressed_frequencies[1] = 0.0
    assert cal.resonator.dispersive_shift is None
    cal.resonator.bare_frequency = 7e9
    assert np.isclose(cal.resonator_detuning, -2e9)
    cal.qubit.frequency_01 = 0.0
    assert cal.resonator_detuning is None


def test_legacy_qudits_frequency():
    """``readout.qudits_frequency`` is still loaded, in ``resonator.dressed_frequencies``."""
    legacy = {"readout": {"qudits_frequency": {"1": 6.1e9}}}
    with pytest.warns(DeprecationWarning):
        cal = QubitCalibration.model_validate(legacy)
    assert cal.resonator.dressed_frequencies == {1: 6.1e9}
    assert "qudits_frequency" not in cal.readout.model_dump()

    with pytest.raises(ValueError), pytest.warns(DeprecationWarning):
        QubitCalibration.model_validate(
            legacy | {"resonator": {"qudits_frequency": {"1": 6.2e9}}}
        )


def test_legacy_dressed_frequency():
    """Legacy resonator fields are merged in ``resonator.dressed_frequencies``."""
    legacy = {"dressed_frequency": 7.001e9, "qudits_frequency": {"1": 7.0006e9}}
    with pytest.warns(DeprecationWarning):
        res = Resonator.model_validate(legacy)
    assert res.dressed_frequencies == {0: 7.001e9, 1: 7.0006e9}
    dumped = res.model_dump()
    assert "dressed_frequency" not in dumped
    assert "qudits_frequency" not in dumped
    assert Resonator.model_validate(dumped) == res

    # a null ground state frequency is not calibrated
    with pytest.warns(DeprecationWarning):
        res = Resonator.model_validate({"dressed_frequency": None})
    assert res.dressed_frequencies == {}

    # repeated consistent values are accepted, conflicting ones are not
    with pytest.warns(DeprecationWarning):
        res = Resonator.model_validate(legacy | {"dressed_frequencies": {"0": 7.001e9}})
    assert res.dressed_frequencies == {0: 7.001e9, 1: 7.0006e9}
    with pytest.raises(ValueError), pytest.warns(DeprecationWarning):
        Resonator.model_validate(legacy | {"dressed_frequencies": {"0": 7.002e9}})
    with pytest.raises(ValueError), pytest.warns(DeprecationWarning):
        Resonator.model_validate(legacy | {"qudits_frequency": {"0": 7.002e9}})

    # the readout legacy location is merged as well
    with pytest.warns(DeprecationWarning):
        cal = QubitCalibration.model_validate(
            {"resonator": legacy, "readout": {"qudits_frequency": {"2": 7.0003e9}}}
        )
    assert cal.resonator.dressed_frequencies == {0: 7.001e9, 1: 7.0006e9, 2: 7.0003e9}
