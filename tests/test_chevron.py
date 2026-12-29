from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import approx_for_regression
from qibolab import Pulse, PulseSequence, Rectangular, VirtualZ

from qibocal.natives import canonical
from qibocal.protocols.two_qubit_interaction.chevron.chevron import (
    ChevronData,
    ChevronResults,
    _fit,
    _update,
)
from qibocal.protocols.two_qubit_interaction.chevron.utils import (
    chevron_sequence,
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


@pytest.mark.parametrize("target", [(0, 1), (1, 0)])
def test_chevron_update(platform, target):
    _update(
        ChevronResults(native="CZ", amplitude={(0, 1): 0.3}, duration={(0, 1): 32.0}),
        platform,
        target,
    )
    _, pulse = platform.natives.two_qubit[0, 1]["CZ"][0]
    assert (pulse.amplitude, pulse.duration) == (0.3, 32.0)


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
    """Fake platform whose CZ on each pair parks the given channels.

    Qubits 5 and 6 are fixed-frequency, without a flux channel.
    """
    pulse = Pulse(duration=40, amplitude=0.1, envelope=Rectangular())

    def cz(pair):
        channels = [f"{pair[1]}/flux", *parked.get(pair, [])]
        sequence = PulseSequence([(ch, pulse) for ch in channels])
        sequence.append((f"{pair[0]}/drive", VirtualZ(phase=0.1)))
        return lambda: sequence

    def single_qubit(q):
        return SimpleNamespace(
            RX=lambda: PulseSequence([(f"{q}/drive", pulse)]),
            MZ=lambda: PulseSequence([(f"{q}/acquisition", pulse)]),
        )

    qubits = range(8)
    pairs = [(0, 1), (2, 3), (5, 4), (6, 7)]
    return SimpleNamespace(
        qubits={
            q: SimpleNamespace(
                flux=None if q in (5, 6) else f"{q}/flux",
                acquisition=f"{q}/acquisition",
            )
            for q in qubits
        },
        natives=SimpleNamespace(
            single_qubit={q: single_qubit(q) for q in qubits},
            two_qubit={
                canonical(pair): {"CZ": SimpleNamespace(create_sequence=cz(pair))}
                for pair in pairs
            },
        ),
    )


def _chevron_sequence(platform, pairs, parking=True):
    return chevron_sequence(
        platform,
        pairs,
        (0.1, 0.2, 0.05),
        (10, 20, 5),
        parking=parking,
        native="CZ",
    )


@pytest.mark.parametrize(
    "pairs,parked",
    [
        ([(0, 1), (2, 3)], {}),
        ([(0, 1), (2, 3)], {(0, 1): ["4/flux"]}),
        ([(0, 1), (2, 3)], {(0, 1): ["0/flux", "4/flux"]}),
        # fixed-frequency qubits do not share a flux channel
        ([(5, 4), (6, 7)], {}),
    ],
)
def test_chevron_sequence_disjoint(pairs, parked):
    _chevron_sequence(_parking_platform(parked), pairs)


@pytest.mark.parametrize(
    "pairs,parked",
    [
        ([(0, 1), (2, 3)], {(0, 1): ["2/flux"]}),
        ([(0, 1), (2, 3)], {(0, 1): ["4/flux"], (2, 3): ["4/flux"]}),
        # a conflict between two of three pairs
        ([(0, 1), (2, 3), (6, 7)], {(0, 1): ["2/flux"]}),
    ],
)
def test_chevron_sequence_shared(pairs, parked):
    platform = _parking_platform(parked)
    with pytest.raises(ValueError, match="parking"):
        _chevron_sequence(platform, pairs)
    _chevron_sequence(platform, pairs, parking=False)
    _chevron_sequence(platform, pairs[:1])
