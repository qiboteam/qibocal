import numpy as np
import pytest

from qibocal.protocols.twpa.noise import (
    TwpaNoiseData,
    TwpaNoiseParameters,
    _acquisition,
    _fit,
    _label,
    _plot,
)

RNG = np.random.default_rng(0)
N = 20000


def shots(mean, incoherent=0.0, noise=0.01):
    """Shots of given coherent `mean`, random-phase part, and Gaussian noise."""
    phase = np.exp(2j * np.pi * RNG.random(N))
    z = (
        mean
        + incoherent * phase
        + noise * (RNG.normal(size=N) + 1j * RNG.normal(size=N))
    )
    return np.stack([z.real, z.imag], axis=-1)


def test_incoherent_reference():
    """A pump restoring coherence, without power gain, has no power gain."""
    states = [(1.0, None), (1.0, -20.0), (0.0, None), (0.0, -20.0)]
    data = TwpaNoiseData(
        states=states,
        data={
            (0, 0, 0): shots(0.0, incoherent=1.0),
            (0, 1, 0): shots(1.0),
            (0, 2, 0): shots(0.0),
            (0, 3, 0): shots(0.0, noise=0.02),
        },
    )
    fit = _fit(data)
    assert fit.labels[1] == "probe 1, pump -20 dB" == _label(states[1])
    assert fit.power_gain[0][1] == pytest.approx(0.0, abs=0.1)
    # the coherent gain is large, the average of the reference averaging out
    assert fit.coherent_gain[0][1] > 15
    assert fit.coherence[0][0] < 0.05 and fit.coherence[0][1] > 0.99
    assert fit.noise_rise[0][3] == pytest.approx(20 * np.log10(2), abs=0.1)
    assert np.isnan(fit.noise_rise[0][1]) and np.isnan(fit.power_gain[0][2])
    figures, report = _plot(data, fit, 0)
    assert len(figures) == 1
    assert "Coherent fraction" in report and "probe 1, pump off" in report


def test_acquisition(platform, tmp_path):
    params = TwpaNoiseParameters.load(
        {
            "pump_power": [-30, -20],
            "probe_amplitude": [None, 0.1, 0],
            "nshots": 20,
            "repetitions": 2,
            "raw_target": 1,
            "raw_traces": 2,
        }
    )
    data = _acquisition(params, platform, [0, 1])
    assert len(data.states) == 3 * 3
    assert data.shots(0, 0).shape == (2 * 20,)
    assert len(data.raw) == 4 and len(data.raw[0]) == 2
    data.save(tmp_path)
    loaded = TwpaNoiseData.load(tmp_path)
    fit = _fit(loaded)
    assert 0 in fit and len(fit.snr[1]) == 9
    figures, report = _plot(loaded, fit, 0)
    assert len(figures) == 2 and "<table" in report
    assert _plot(loaded, fit, 1) == ([], "")


def test_raw_states_and_continuous_pump(platform, mocker):
    params = TwpaNoiseParameters.load(
        {
            "pump_power": [-20],
            "probe_amplitude": [1.0],
            "continuous_pump": True,
            "nshots": 10,
            "raw_target": 0,
            "raw_traces": 1,
            "raw_amplitude": 1.0,
            "raw_pump_power": [-24, -20],
        }
    )
    spy = mocker.spy(platform, "execute")
    data = _acquisition(params, platform, [0, 1])
    # no sweepers with the continuous pump
    assert all(len(c.args) == 1 for c in spy.call_args_list)
    assert [tuple(s) for s in data.raw_states] == [
        (0.0, None),
        (0.0, -24),
        (0.0, -20),
        (1.0, None),
        (1.0, -24),
        (1.0, -20),
    ]


def test_acquisition_duration(platform, mocker):
    params = TwpaNoiseParameters.load(
        {
            "pump_power": [-20],
            "probe_amplitude": [1.0],
            "probe_duration": 2000,
            "acquisition_duration": 8000,
            "nshots": 5,
            "raw_target": 0,
            "raw_traces": 1,
        }
    )
    spy = mocker.spy(platform, "execute")
    _acquisition(params, platform, [0])
    for call in spy.call_args_list:
        (_, readout), *_ = list(call.args[0][0])
        assert readout.probe.duration == 2000
        assert readout.acquisition.duration == 8000
