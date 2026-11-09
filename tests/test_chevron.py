from pathlib import Path

import numpy as np
import pytest
from conftest import approx_for_regression

from qibocal.protocols.two_qubit_interaction.chevron.chevron import (
    ChevronData,
    ChevronResults,
    _fit,
)
from qibocal.protocols.two_qubit_interaction.chevron.utils import chevron_sequence, fit_gate_parameters
from qibocal.protocols.two_qubit_interaction.utils import (
    determine_cz_hybridization_state,
)
from qibolab import Pulse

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

PAIR = (0, 1)
"""Pair of the mock platform, ordered as (low, high) frequency qubit."""


def _set_11_20_branch(platform):
    """Lower the high qubit frequency below the |11>-|02> resonance.

    With f01_high + eta_high < f01_low, the |11>-|02> resonance is not reachable,
    while the |11>-|20> one still is.
    """
    qubit = platform.calibration.single_qubits[PAIR[1]].qubit
    eta = qubit.anharmonicity
    qubit.frequency_01 = 4.05e9
    qubit.frequency_12 = qubit.frequency_01 + eta


def _rx_qubits(sequence, platform):
    """Qubits receiving a drive pulse, in order of appearance."""
    drive = {platform.qubits[q].drive: q for q in PAIR}
    return [
        drive[ch] for ch, pulse in sequence if ch in drive and isinstance(pulse, Pulse)
    ]


def test_hybridization_11_02(platform):
    mapping, roots = determine_cz_hybridization_state(platform, PAIR)
    assert mapping == {0: PAIR[0], 2: PAIR[1]}
    # f_high(x) = f01_low - eta_high, with the mock flux coefficients
    np.testing.assert_allclose(roots, np.sort(np.roots([-2.0, 0.1, 0.101])), rtol=1e-10)


def test_hybridization_reversed_pair(platform):
    """Pairs are found in the calibration regardless of their order."""
    assert determine_cz_hybridization_state(platform, PAIR[::-1]) == (
        determine_cz_hybridization_state(platform, PAIR)
    )


def test_hybridization_11_20(platform):
    _set_11_20_branch(platform)
    mapping, roots = determine_cz_hybridization_state(platform, PAIR)
    assert mapping == {0: PAIR[1], 2: PAIR[0]}
    assert len(roots) == 2


@pytest.mark.parametrize(
    "qubit,field",
    [(1, "flux_coefficients"), (0, "frequency_12"), (1, "frequency_01")],
)
def test_hybridization_missing_calibration(platform, qubit, field):
    setattr(platform.calibration.single_qubits[qubit].qubit, field, None)
    with pytest.raises(ValueError):
        determine_cz_hybridization_state(platform, PAIR)


def test_hybridization_missing_pair(platform):
    platform.calibration.two_qubits.clear()
    with pytest.raises(ValueError):
        determine_cz_hybridization_state(platform, PAIR)


def test_chevron_sequence_default(platform):
    """By default the final RX targets the high qubit, without calibration data."""
    _set_11_20_branch(platform)
    platform.calibration.single_qubits[PAIR[1]].qubit.flux_coefficients = None
    sequence, *_ = chevron_sequence(platform, PAIR)
    assert _rx_qubits(sequence, platform) == [PAIR[0], PAIR[1], PAIR[1]]


@pytest.mark.parametrize("branch_11_20", [False, True])
def test_chevron_sequence_infer_hybridization(platform, branch_11_20):
    if branch_11_20:
        _set_11_20_branch(platform)
    sequence, *_ = chevron_sequence(platform, PAIR, infer_hybridization=True)
    state2_qubit = PAIR[0] if branch_11_20 else PAIR[1]
    assert _rx_qubits(sequence, platform) == [PAIR[0], PAIR[1], state2_qubit]


def test_chevron_sequence_iswap_ignores_inference(platform):
    """iSWAP does not require CZ calibration data, nor applies a final RX."""
    platform.calibration.single_qubits[PAIR[1]].qubit.flux_coefficients = None
    sequence, *_ = chevron_sequence(
        platform, PAIR, native="iSWAP", infer_hybridization=True
    )
    assert _rx_qubits(sequence, platform) == [PAIR[1]]