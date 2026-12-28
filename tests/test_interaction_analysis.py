"""Unit tests for the CZ and iSWAP energy levels analysis of the chevron protocol."""

import logging

import numpy as np
import pytest

from qibocal.protocols.two_qubit_interaction.chevron import interaction_analysis
from qibocal.protocols.two_qubit_interaction.chevron.interaction_analysis import (
    cz_optimal_operating_point,
    cz_resonances,
    interaction_models,
    iswap_resonances,
    plot_two_qubits_state_energies,
    two_qubit_interaction_model,
)

# calibration of the mock platform pair (0, 1): frequencies and anharmonicities
# in Hz, flux coefficients [a, b, c] in Hz too, f_H(A) = f01_H + a A^2 + b A + c
MODEL = {
    "low_qubit": 0,
    "high_qubit": 1,
    "low_f01": 4.0e9,
    "high_f01": 4.2e9,
    "flux_coefficients": [-2.0e9, 0.1e9, 0.001e9],
    "low_eta": -0.1e9,
    "high_eta": -0.1e9,
}


def high_frequency(model, amplitude):
    """Frequency of the flux pulsed qubit [Hz]."""
    return model["high_f01"] + np.polyval(model["flux_coefficients"], amplitude)


def expected_roots(model, target):
    """Amplitudes at which the high frequency qubit reaches ``target`` [Hz]."""
    a, b, c = model["flux_coefficients"]
    shift = target - model["high_f01"]
    return sorted(np.roots([a, b, c - shift]).real)


def test_interaction_model(platform):
    cz = two_qubit_interaction_model(platform, (0, 1), "CZ")
    iswap = two_qubit_interaction_model(platform, (0, 1), "iSWAP")
    # qubits are ordered by frequency, independently of the pair order
    assert two_qubit_interaction_model(platform, (1, 0), "CZ") == cz
    assert cz["low_f01"] < cz["high_f01"]
    assert len(cz["flux_coefficients"]) == 3
    # anharmonicities only enter the CZ interaction
    assert {"low_eta", "high_eta"} <= cz.keys()
    assert not {"low_eta", "high_eta"} & iswap.keys()
    assert {k: v for k, v in cz.items() if not k.endswith("_eta")} == iswap


def test_cz_resonances():
    resonances = cz_resonances(MODEL)
    np.testing.assert_allclose(
        resonances["02"],
        expected_roots(MODEL, MODEL["low_f01"] - MODEL["high_eta"]),
    )
    np.testing.assert_allclose(
        resonances["20"],
        expected_roots(MODEL, MODEL["low_f01"] + MODEL["low_eta"]),
    )

    # at the interaction points |11> is degenerate with |02> and |20>
    def e11(x):
        return high_frequency(MODEL, x) + MODEL["low_f01"]

    for x in resonances["02"]:
        e02 = 2 * high_frequency(MODEL, x) + MODEL["high_eta"]
        assert e11(x) == pytest.approx(e02)
    for x in resonances["20"]:
        e20 = 2 * MODEL["low_f01"] + MODEL["low_eta"]
        assert e11(x) == pytest.approx(e20)


def test_cz_resonances_without_11_02():
    # f12 of the high frequency qubit below f01 of the low one: 11 and 02 never cross
    model = MODEL | {"high_eta": -0.3e9}
    resonances = cz_resonances(model)
    assert resonances["02"] == []
    assert len(resonances["20"]) == 2


# a parabola opening upwards never brings the high frequency qubit down: stale
# calibration values, with no interaction point at all
UPWARDS = {"flux_coefficients": [2.0e9, 0.1e9, 0.001e9]}


def test_cz_resonances_missing_11_20():
    # only plotted: a missing interaction point is not an error
    assert cz_resonances(MODEL | UPWARDS) == {"02": [], "20": []}
    assert cz_optimal_operating_point(cz_resonances(MODEL | UPWARDS)) is None


def test_cz_optimal_operating_point():
    resonances = cz_resonances(MODEL)
    state, amplitude = cz_optimal_operating_point(resonances)
    assert state == "02"
    assert amplitude == min(resonances["02"], key=abs)
    assert all(abs(amplitude) <= abs(r) for roots in resonances.values() for r in roots)


def test_iswap_resonances():
    model = {k: v for k, v in MODEL.items() if not k.endswith("_eta")}
    resonances = iswap_resonances(model)
    np.testing.assert_allclose(resonances, expected_roots(model, model["low_f01"]))
    # E_01 = E_10 at both interaction points, symmetric around the sweet spot
    for x in resonances:
        assert high_frequency(model, x) == pytest.approx(model["low_f01"])
    a, b, _ = model["flux_coefficients"]
    assert np.mean(resonances) == pytest.approx(-b / (2 * a))


def test_iswap_resonances_missing():
    model = {k: v for k, v in MODEL.items() if not k.endswith("_eta")}
    assert iswap_resonances(model | UPWARDS) == []


@pytest.mark.parametrize("native", ["CZ", "iSWAP"])
@pytest.mark.parametrize("sweep,gate_amplitude", [(None, None), ((0.1, 0.3), 0.2)])
def test_plot_without_interaction_points(native, sweep, gate_amplitude):
    model = MODEL | UPWARDS
    if native == "iSWAP":
        model = {k: v for k, v in model.items() if not k.endswith("_eta")}
    fig = plot_two_qubits_state_energies(model, native, gate_amplitude, sweep)
    names = [trace.name for trace in fig.data]
    # the energy levels are plotted anyway, without interaction points
    states = ["|01⟩", "|10⟩"] if native == "iSWAP" else ["|11⟩", "|02⟩", "|20⟩"]
    assert all(state in names for state in states)
    assert not any("interaction points" in n or "Optimal" in n for n in names)
    assert "no interaction point found" in fig.layout.title.text
    # around the sweet spot, covering the sweep if any
    a, b, _ = model["flux_coefficients"]
    amplitudes = fig.data[0].x
    assert np.mean([amplitudes[0], amplitudes[-1]]) == pytest.approx(-b / (2 * a))
    if sweep is not None:
        assert amplitudes[0] <= min(sweep) and max(sweep) <= amplitudes[-1]


@pytest.mark.parametrize("native", ["CZ", "iSWAP"])
def test_plot_with_interaction_points(native):
    model = MODEL
    if native == "iSWAP":
        model = {k: v for k, v in model.items() if not k.endswith("_eta")}
    fig = plot_two_qubits_state_energies(model, native)
    names = [trace.name for trace in fig.data]
    assert any("interaction points" in n for n in names)
    assert any(n.startswith("Optimal operating point") for n in names)
    assert "no interaction point found" not in fig.layout.title.text


@pytest.mark.parametrize("native", ["CZ", "iSWAP"])
def test_interaction_models(platform, native):
    model = two_qubit_interaction_model(platform, (0, 1), native)
    models = interaction_models(platform, [(0, 1)], native)
    assert list(models) == [(0, 1)]
    assert models[(0, 1)]["amplitude_sweep"] is None
    # the models are only plotted: nothing selects the pulse sequence
    assert "state2_qubit" not in models[(0, 1)]
    # the sweep shaded in the plot is stored with the model, as given:
    # the plot takes its minimum and maximum
    models = interaction_models(platform, [(0, 1)], native, (0.35, 0.15, -0.01))
    assert tuple(models[(0, 1)]["amplitude_sweep"]) == (0.35, 0.15)
    assert {k: models[(0, 1)][k] for k in model} == model


@pytest.mark.parametrize("native", ["CZ", "iSWAP"])
def test_interaction_models_missing_calibration(platform, native, monkeypatch, caplog):
    def missing(*args):
        raise ValueError("Calibration data not available.")

    monkeypatch.setattr(interaction_analysis, "two_qubit_interaction_model", missing)
    # the pair is left out of the report, but its chevron is still acquired
    with caplog.at_level(logging.WARNING, logger="qibocal"):
        assert interaction_models(platform, [(0, 1)], native) == {}
    assert "Calibration data not available" in caplog.text
    # when the energy levels analysis is the only output, it raises instead
    with pytest.raises(ValueError, match="cannot be computed"):
        interaction_models(platform, [(0, 1)], native, strict=True)
