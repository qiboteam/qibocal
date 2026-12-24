"""Tests for the raw resonator ring-down fit."""

import numpy as np
import pytest
from qibolab import AcquisitionType

from qibocal.protocols.readout.depletion.raw_ringdown import (
    BACKGROUND,
    MINIMUM_TOF,
    ResonatorRingdownData,
    ResonatorRingdownParameters,
    TraceType,
    _acquisition,
    _fit,
    _plot,
    analyse_trace,
    boxcar,
    fit_ringdown,
    if_window,
    probe_arrival,
)

KAPPA = 480e3
"""Linewidth κ/2π [Hz]."""
TWO_CHI = 650e3
"""Dressed frequency difference [Hz]."""


def synthetic_trace(
    kappa=KAPPA,
    detuning=30e3,
    duration=2000,
    ringdown=2500,
    tof=250,
    intermediate_frequency=-55e6,
    mixture=0.0,
    noise=0.0,
    seed=0,
):
    """Notch resonator driven on resonance, as seen by a 1 GSps digitizer.

    The output is the input minus the resonator emission; a residual ripple at
    twice the IF mimics the mixer image, and ``mixture`` adds the other state's
    emission, rotating at ``detuning - 2χ``.
    """
    rng = np.random.default_rng(seed)
    t = MINIMUM_TOF + np.arange(duration + ringdown)  # [ns]
    tau = (t - tof) * 1e-9
    on = (tau >= 0) & (tau < duration * 1e-9)
    after = tau >= duration * 1e-9

    def emission(det):
        s = np.pi * kappa + 2j * np.pi * det
        a = np.zeros_like(tau, dtype=complex)
        a[on] = 0.9 * (1 - np.exp(-s * tau[on]))
        a[after] = (
            0.9
            * (1 - np.exp(-s * duration * 1e-9))
            * np.exp(-s * (tau[after] - duration * 1e-9))
        )
        return a

    z = np.where(on, 1.0, 0.0) - (1 - mixture) * emission(detuning)
    z -= mixture * emission(detuning - TWO_CHI)
    z = z * np.exp(0.7j) + 0.01
    z += (
        0.02
        * np.exp(-2j * np.pi * 2 * intermediate_frequency * t * 1e-9)
        * (on | after)
    )
    z += noise * (rng.normal(size=t.size) + 1j * rng.normal(size=t.size))
    trace = np.empty(t.size, dtype=TraceType)
    trace["i"], trace["q"] = z.real, z.imag
    return trace


def test_boxcar_and_window():
    assert np.allclose(boxcar(np.arange(10.0), 3), [1, 4, 7])
    # 55 MHz at 1 GSps: 18.18 ns per period, rounded to an integer number of periods
    assert if_window(-55e6, 1.0) == 18
    assert if_window(239e6, 1.0) == 8
    assert if_window(0, 1.0) == 8


def test_probe_arrival():
    trace = synthetic_trace()
    z = trace["i"] + 1j * trace["q"]
    assert abs(MINIMUM_TOF + probe_arrival(z) - 250) <= 4


def test_fit_ringdown_exact():
    t = np.linspace(0, 2e-6, 200)
    s = np.pi * KAPPA + 2j * np.pi * 40e3
    z = (0.3 - 0.2j) * np.exp(-s * t) + 0.01j
    res = fit_ringdown(t, z, 0.6e6)
    assert res["kappa"] == pytest.approx(KAPPA, rel=1e-6)
    assert res["detuning"] == pytest.approx(40e3, abs=1)


@pytest.mark.parametrize("intermediate_frequency", [-55e6, 239e6])
def test_analyse_trace_noisy(intermediate_frequency):
    trace = synthetic_trace(intermediate_frequency=intermediate_frequency, noise=0.02)
    res = analyse_trace(trace, 1.0, 2000, intermediate_frequency, skip=40)
    assert res["t_end"] == pytest.approx(2250, abs=4)
    assert abs(res["kappa"] - KAPPA) < 4 * res["kappa_err"]
    assert res["kappa_err"] < 0.05 * KAPPA
    assert res["chi2"] == pytest.approx(1, abs=0.5)


def test_analyse_trace_mixture():
    trace = synthetic_trace(mixture=0.15, noise=0.002)
    single = analyse_trace(trace, 1.0, 2000, -55e6, skip=40)
    mixed = analyse_trace(trace, 1.0, 2000, -55e6, skip=40, rotations=(0.0, -TWO_CHI))
    assert abs(mixed["kappa"] - KAPPA) < 4 * mixed["kappa_err"]
    # the beat biases the single-component fit
    assert abs(single["kappa"] - KAPPA) > abs(mixed["kappa"] - KAPPA)


def test_background_subtraction():
    trace = synthetic_trace()
    bg = synthetic_trace(mixture=0.0).copy()
    bg["i"], bg["q"] = 0.01, -0.02
    data = ResonatorRingdownData(
        sampling_rate=1.0, duration=2000, skip=40, fit_length=None, mixture=False
    )
    data.data[0, 0] = trace
    data.data[0, 0, BACKGROUND] = bg
    signal = data.signal((0, 0))
    assert np.allclose(signal["i"], trace["i"] - 0.01)
    assert np.allclose(signal["q"], trace["q"] + 0.02)
    data.data.pop((0, 0, BACKGROUND))
    assert data.traces == [(0, 0)]
    assert data.signal((0, 0)) is trace


def test_acquisition_mock(platform, mocker):
    execute = mocker.spy(platform, "execute")
    params = ResonatorRingdownParameters.load(
        {"duration": 500, "ringdown": 500, "nshots": 10, "states": [0, 1]}
    )
    data = _acquisition(params, platform, [0])
    # one execution per state, each with the reference sequence
    assert execute.call_count == 2
    for call in execute.call_args_list:
        sequences = call.args[0]
        assert len(sequences) == 2
        assert call.kwargs["acquisition_type"] is AcquisitionType.RAW
        probes = [
            p.probe.amplitude for s in sequences for _, p in s if hasattr(p, "probe")
        ]
        assert probes[1] == 0.0 and probes[0] > 0
    assert set(data.traces) == {(0, 0), (0, 1)}
    assert (0, 1, BACKGROUND) in data.data
    assert len(data.data[0, 0]) == 1000


def test_parameters_validation():
    with pytest.raises(ValueError, match="scope memory"):
        ResonatorRingdownParameters.load({"duration": 10000, "ringdown": 10000})
    with pytest.raises(ValueError, match="states"):
        ResonatorRingdownParameters.load({"states": [2]})


def test_data_roundtrip_and_fit(platform, tmp_path):
    params = ResonatorRingdownParameters.load(
        {"duration": 500, "ringdown": 500, "nshots": 10, "states": [0, 1]}
    )
    data = _acquisition(params, platform, [0])
    data.save(tmp_path)
    loaded = ResonatorRingdownData.load(tmp_path)
    assert set(loaded.data) == set(data.data)
    assert set(loaded.traces) == {(0, 0), (0, 1)}
    assert loaded.two_chi == data.two_chi
    # random mock traces: the fit may fail, but it must not raise
    results = _fit(loaded)
    results.save(tmp_path)
    _plot(loaded, 0, results)


def test_time_of_flight_result():
    trace = synthetic_trace(tof=250)
    data = ResonatorRingdownData(
        sampling_rate=1.0, duration=2000, skip=40, fit_length=None, mixture=False
    )
    data.data[0, 0] = trace
    data.intermediate_frequency[0, 0] = -55e6
    results = _fit(data)
    assert results.time_of_flight[0] == pytest.approx(250, abs=4)


def test_full_trace_fit():
    """The whole trace gives κ, Δ and the coupling, through rounded edges."""
    trace = synthetic_trace(noise=0.02, seed=3)
    z = trace["i"] + 1j * trace["q"]
    # round the edges, as the analog chain does
    kernel = np.exp(-np.arange(80) / 8.0)
    z = np.convolve(z, kernel / kernel.sum())[: len(z)]
    trace["i"], trace["q"] = z.real, z.imag
    data = ResonatorRingdownData(
        sampling_rate=1.0, duration=2000, skip=40, fit_length=None, mixture=False
    )
    data.data[0, 0] = trace
    data.intermediate_frequency[0, 0] = -55e6
    results = _fit(data)
    kappa, err = results.kappa_state[0, 0]
    assert kappa == pytest.approx(KAPPA, abs=4 * err)
    assert err < results.kappa_tail[0, 0][1]
    # the synthetic emission is 0.9 (1 - e^{-st}): c_R = 0.9 s / (π κ)
    s = np.pi * KAPPA + 2j * np.pi * 30e3
    ratio, eratio, phi, ephi = results.coupling[0, 0]
    assert ratio == pytest.approx(abs(0.9 * s / (np.pi * KAPPA)), abs=4 * eratio)
    assert phi == pytest.approx(np.angle(s), abs=4 * ephi)
    assert 4 < results.trace_fit[0, 0][3] < 12
    _plot(data, 0, results)
