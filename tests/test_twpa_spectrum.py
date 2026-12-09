import numpy as np
import pytest

from qibocal.protocols.twpa.spectrum import (
    TwpaSpectrumData,
    TwpaSpectrumParameters,
    _acquisition,
    _fit,
    _plot,
)

FREQUENCIES = 7.0e9 + np.arange(-5e6, 5.1e6, 1e6)


def state(mean, power):
    mean = np.broadcast_to(mean, FREQUENCIES.shape)
    power = np.broadcast_to(power, FREQUENCIES.shape)
    return np.stack([mean, np.zeros_like(mean), power], axis=-1)


def test_figures_of_merit():
    """An amplifier of 10 dB, with a readout of random phase when unpumped."""
    noise = 1e-4
    data = TwpaSpectrumData(
        frequency={0: FREQUENCIES.tolist()},
        readout={0: 7.0e9},
        data={
            # incoherent pump-off probe: average 10% of its amplitude
            (0, 0): state(0.1, 1.0 + noise),
            (0, 1): state(np.sqrt(10.0), 10.0 + 10 * noise),
            (0, 2): state(0.0, noise),
            (0, 3): state(0.0, 10 * noise),
        },
    )
    np.testing.assert_allclose(data.noise_rise(0), 10)
    np.testing.assert_allclose(data.power_gain(0), 10)
    np.testing.assert_allclose(data.coherent_gain(0), 20 * np.log10(np.sqrt(10) / 0.1))
    np.testing.assert_allclose(data.coherence(0, 0), 0.1 / np.sqrt(1 + noise))
    fit = _fit(data)
    assert fit.power_gain[0] == pytest.approx(10)
    figures, report = _plot(data, fit, 0)
    assert len(figures) == 1 and "Noise rise [dB]" in report


def test_acquisition(platform, tmp_path):
    params = TwpaSpectrumParameters.load(
        {"frequency": ["center", 4_000_000, 1_000_000], "pump_power": -20, "nshots": 20}
    )
    data = _acquisition(params, platform, [0, 1])
    assert np.asarray(data.data[1, 3]).shape == (len(data.frequency[1]), 3)
    data.save(tmp_path)
    loaded = TwpaSpectrumData.load(tmp_path)
    fit = _fit(loaded)
    assert 0 in fit and 1 in fit
    assert len(_plot(loaded, fit, 1)[0]) == 1
