import pytest

from qibocal.natives import canonical, native_pair, two_qubit_native


def test_canonical():
    assert canonical((2, 0)) == (0, 2)
    assert canonical(("q1", 0)) == (0, "q1")


def test_native_pair():
    assert native_pair((1, 0), "CZ") == (0, 1)
    assert native_pair((1, 0), "CNOT") == (1, 0)


def test_two_qubit_native(platform):
    cz = platform.natives.two_qubit[(0, 1)]["CZ"]
    assert two_qubit_native(platform, (1, 0), "CZ") == cz
    # asymmetric natives are looked up in their direction only
    with pytest.raises(KeyError, match=r"No CNOT defined for qubits \(1, 0\)"):
        two_qubit_native(platform, (1, 0), "CNOT")


def test_two_qubit_native_not_canonical(platform):
    """A symmetric native stored under the other order is pointed out."""
    two_qubit = platform.natives.two_qubit
    two_qubit[(1, 0)] = {"CZ": two_qubit[(0, 1)].pop("CZ")}
    with pytest.raises(KeyError, match=r"stored under \(1, 0\).*canonical pair"):
        two_qubit_native(platform, (0, 1), "CZ")
