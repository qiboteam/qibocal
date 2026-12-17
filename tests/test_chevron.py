from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import approx_for_regression
from qibolab import Pulse, PulseSequence, Rectangular, VirtualZ

from qibocal.protocols.two_qubit_interaction.chevron.chevron import (
    ChevronData,
    ChevronResults,
    _fit,
)
from qibocal.protocols.two_qubit_interaction.chevron.utils import (
    check_parking_overlap,
    fit_gate_parameters,
)

PATH_TESTING_DATA = Path(__file__).resolve().parent / "tests_data"


def test_chevron_fit():
    folder = PATH_TESTING_DATA / "chevron-0"
    data, expected = ChevronData.load(folder), ChevronResults.load(folder)
    fitted = _fit(data)
    pair = (2, 4)
    assert fitted.amplitude[pair] == approx_for_regression(expected.amplitude[pair])
    assert fitted.duration[pair] == approx_for_regression(expected.duration[pair])


def chevron(duration, amplitude, amplitude0, slope, g):
    """Excited-state population of a chevron, shape ``(len(amplitude), len(duration))``.

    Eq. 14.80 of Manenti and Motta, Quantum Information Science (Oxford University
    Press, 2023), with the detuning ``2 pi slope (amplitude - amplitude0)`` linear
    around the resonance. The population returns at ``pi / g``.
    """
    delta = 2 * np.pi * slope * (amplitude[:, None] - amplitude0)
    omega = np.sqrt(delta**2 + 4 * g**2)
    return delta**2 / omega**2 + 4 * g**2 / omega**2 * np.cos(omega * duration / 2) ** 2


@pytest.mark.parametrize("signal", [False, True])
@pytest.mark.parametrize("native,gate_time", [("CZ", 40.0), ("iSWAP", 20.0)])
def test_chevron_fit_synthetic(native, gate_time, signal):
    duration_range, amplitude_range = (4, 100, 1.0), (0.24, 0.31, 0.001)
    duration, amplitude = np.arange(*duration_range), np.arange(*amplitude_range)
    pe = chevron(duration, amplitude, amplitude0=0.275, slope=4.0, g=np.pi / 40)
    low = pe if native == "CZ" else 1 - pe
    data = np.stack([low, pe]).transpose(0, 2, 1)
    data = data + np.random.default_rng(0).normal(0, 0.03, data.shape)
    if signal:
        # Signal magnitudes have an arbitrary offset and scale, and the excited state
        # can read lower than the ground state.
        data = np.stack([2e-3 + 1e-3 * data[0], 4e-3 - 1.5e-3 * data[1]])
    amp, dur = fit_gate_parameters(
        data, amplitude_range, duration_range, native, 250, signal
    )
    assert amp == pytest.approx(0.275, abs=0.001)
    assert dur == pytest.approx(gate_time, rel=0.03)


def _parking_platform(parked: dict):
    """Fake four-qubit platform whose CZ on each pair parks the given channels."""
    pulse = Pulse(duration=40, amplitude=0.1, envelope=Rectangular())

    def cz(pair):
        channels = [f"{pair[1]}/flux", *parked.get(pair, [])]
        sequence = PulseSequence([(ch, pulse) for ch in channels])
        sequence.append((f"{pair[0]}/drive", VirtualZ(phase=0.1)))
        return lambda: sequence

    pairs = [(0, 1), (2, 3)]
    return SimpleNamespace(
        qubits={q: SimpleNamespace(flux=f"{q}/flux") for q in range(5)},
        natives=SimpleNamespace(
            two_qubit={pair: SimpleNamespace(CZ=cz(pair)) for pair in pairs}
        ),
    )


@pytest.mark.parametrize(
    "parked",
    [{}, {(0, 1): ["4/flux"]}, {(0, 1): ["0/flux", "4/flux"]}],
)
def test_check_parking_overlap_disjoint(parked):
    check_parking_overlap(
        _parking_platform(parked), [(0, 1), (2, 3)], native="CZ", parking=True
    )


@pytest.mark.parametrize(
    "parked",
    [{(0, 1): ["2/flux"]}, {(0, 1): ["4/flux"], (2, 3): ["4/flux"]}],
)
def test_check_parking_overlap_shared(parked):
    platform = _parking_platform(parked)
    with pytest.raises(ValueError, match="parking"):
        check_parking_overlap(platform, [(0, 1), (2, 3)], native="CZ", parking=True)
    check_parking_overlap(platform, [(0, 1), (2, 3)], native="CZ", parking=False)
    check_parking_overlap(platform, [(0, 1)], native="CZ", parking=True)
