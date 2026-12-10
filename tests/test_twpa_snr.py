import numpy as np
import pytest

from qibocal.protocols.twpa.snr import (
    QUANTILES,
    STATISTICS_LABELS,
    TwpaSnrData,
    TwpaSnrFitParameters,
    TwpaSnrParameters,
    _acquisition,
    _fit,
    _plot,
    _shot_statistics,
)

OFFSETS = np.round(np.arange(0.1, 1.0, 0.05), 2)
FREQUENCIES = 6.0e9 + np.arange(-30e6, 31e6, 5e6)


def landscape(center=6.0e9, cliff=0.8):
    """Signal magnitude [dB] growing with the pump up to an over-pumping cliff."""
    power = 20 * np.log10(OFFSETS)[:, None]
    detuning = ((FREQUENCIES - center) / 20e6)[None, :] ** 2
    gain = 20 + 1.5 * power - 2 * detuning
    return np.where(OFFSETS[:, None] > cliff, -5.0, gain)


def snr_data(noise_rise=0.0, coherence_off=1.0, statistics=False):
    """Two probes, the pumped noise raised by `noise_rise` dB everywhere.

    The pump-off reference has unit power, and the given coherent fraction. With
    `statistics`, the pumped shots have a phase coherence of 0.9 and magnitude
    quantiles at 0.5, 1 and 1.5 times their average, the pump-off ones a random
    phase, and a transmitting level of 0.2.
    """
    gains = np.stack([landscape(), landscape(center=6.01e9) - 3], axis=2)
    signal = 10 ** (gains / 20) * 0.1
    noise = 0.01 * 10 ** (noise_rise / 20)
    extra = (
        {
            "phase_coherence": {0: np.full_like(signal, 0.9).tolist()},
            "magnitude_quantiles": {
                0: (signal[..., None] * np.array([0.5, 1.0, 1.5])).tolist()
            },
            "reference_phase_coherence": {0: [0.0, 0.0]},
            "reference_quantiles": {0: [[0.0, 0.1, 0.2]] * 2},
        }
        if statistics
        else {}
    )
    return gains, TwpaSnrData(
        **extra,
        data={0: np.stack([signal, np.zeros_like(signal)], axis=-1)},
        signal_power={0: (signal**2 + noise**2).tolist()},
        reference_value={0: [[coherence_off * 0.1, 0.0]] * 2},
        reference_power={0: [0.1**2 + 0.01**2] * 2},
        offset={0: list(OFFSETS)},
        frequency={0: list(FREQUENCIES)},
        power={0: 0.0},
        probes=[7.0e9, 7.2e9],
    )


def test_snr_and_power_gain():
    gains, data = snr_data(noise_rise=6)
    noise = 0.01 * 10 ** (6 / 20)
    np.testing.assert_allclose(
        data.probe_snr(0), 20 * np.log10(0.1 * 10 ** (gains / 20) / noise), rtol=1e-6
    )
    # the reference SNR is 20 dB, the pumped noise is 6 dB larger
    np.testing.assert_allclose(data.reference_snr(0), [20.0, 20.0], rtol=1e-6)
    np.testing.assert_allclose(
        data.snr_improvement(0), data.probe_snr(0) - 20, rtol=1e-6
    )
    # the power gain includes the noise
    expected = 10 * np.log10(
        ((0.1 * 10 ** (gains / 20)) ** 2 + noise**2) / (0.1**2 + 0.01**2)
    )
    np.testing.assert_allclose(data.power_gain(0), expected, rtol=1e-6)


def test_snr_needs_no_coherent_reference():
    """The SNR objective is independent of the coherence of the pump-off readout."""
    _, coherent = snr_data(coherence_off=1.0)
    _, incoherent = snr_data(coherence_off=0.1)
    np.testing.assert_allclose(coherent.probe_snr(0), incoherent.probe_snr(0))
    assert _fit(coherent).frequency == _fit(incoherent).frequency
    # but its improvement accounts for it
    assert _fit(incoherent).improvement[0] > _fit(coherent).improvement[0]


def test_fit_and_plot():
    _, data = snr_data()
    fit = _fit(data)
    assert fit.objective == "snr"
    assert not fit.is_candidate(0)
    i, j = list(OFFSETS).index(fit.offset[0]), list(FREQUENCIES).index(fit.frequency[0])
    assert fit.gain[0] == pytest.approx(np.min(data.probe_snr(0)[i, j]))
    figures, report = _plot(data, fit, 0)
    assert len(figures) == 3
    assert figures[0].data[0].colorbar.title.text == "Minimum SNR across probes [dB]"
    assert "SNR improvement" in report and "<table" in report
    power = _fit(data, TwpaSnrFitParameters(objective="power"))
    assert power.objective == "power"
    assert (
        _plot(data, power, 0)[0][0]
        .data[0]
        .colorbar.title.text.startswith("Minimum power gain")
    )
    with pytest.raises(ValueError):
        TwpaSnrFitParameters(objective="gain")


def test_shot_statistics():
    rng = np.random.default_rng(0)
    nshots = 20_000
    # random phase at unit magnitude, and a common phase with spread magnitudes
    phases = rng.uniform(0, 2 * np.pi, nshots)
    random = np.stack([np.cos(phases), np.sin(phases)], axis=-1)
    magnitudes = rng.uniform(1.0, 3.0, nshots)
    common = np.stack([magnitudes, np.zeros(nshots)], axis=-1)
    stats = _shot_statistics(np.stack([random, common], axis=1))
    assert stats.shape == (2, 4 + len(QUANTILES))
    np.testing.assert_allclose(stats[:, 2], [1.0, np.mean(magnitudes**2)])
    assert stats[0, 3] < 0.03 and stats[1, 3] == pytest.approx(1.0)
    np.testing.assert_allclose(stats[0, 4:], 1.0)
    np.testing.assert_allclose(stats[1, 4:], [1.2, 2.0, 2.8], atol=0.05)
    # null shots have no phase, and are not counted as coherent
    assert np.all(np.isfinite(_shot_statistics(np.zeros((10, 2)))))


def test_statistics():
    gains, data = snr_data(statistics=True)
    signal = 10 ** (gains / 20) * 0.1
    coherence = signal / np.sqrt(signal**2 + 0.01**2)
    np.testing.assert_allclose(data.probe_coherence(0), coherence, rtol=1e-6)
    stats = data.statistics(0)
    assert list(stats) == list(STATISTICS_LABELS)
    np.testing.assert_allclose(stats["coherence"], np.min(coherence, axis=2))
    np.testing.assert_allclose(
        stats["phase_spread"], np.degrees(np.sqrt(-2 * np.log(0.9)))
    )
    # relative to the pump-off transmitting level, the 90% quantile
    level = 20 * np.log10(np.min(signal, axis=2) / 0.2)
    np.testing.assert_allclose(stats["level_50"], level, rtol=1e-6)
    np.testing.assert_allclose(stats["level_10"], level + 20 * np.log10(0.5), rtol=1e-6)
    np.testing.assert_allclose(stats["level_90"], level + 20 * np.log10(1.5), rtol=1e-6)
    # the pump-off phase is random
    assert np.all(data.reference_phase_spread(0) > 180)


def test_plot_statistics():
    _, data = snr_data(statistics=True)
    fit = _fit(data)
    figures, report = _plot(data, fit, 0)
    assert len(figures) == 3 + len(STATISTICS_LABELS)
    titles = [f.data[0].colorbar.title.text for f in figures[3:]]
    assert titles == list(STATISTICS_LABELS.values())
    assert "Minimum coherent fraction" in report and "phase spread" in report
    # data of previous versions have no statistics
    _, old = snr_data()
    assert not old.has_statistics(0)
    assert len(_plot(old, _fit(old), 0)[0]) == 3


@pytest.mark.parametrize("max_values", [10**9, 300])
def test_acquisition(platform, tmp_path, mocker, max_values):
    """The offsets are split in batches of at least two, covering them once."""
    params = TwpaSnrParameters.load(
        {
            "amplitude": [0.1, 0.6, 0.1],
            "frequency": ["center", 6_000_000, 2_000_000],
            "probes": [7.0e9, 7.2e9],
            "nshots": 50,
            "max_values": max_values,
        }
    )
    spy = mocker.spy(platform, "execute")
    data = _acquisition(params, platform, [0, 1])
    sweeps = [c for c in spy.call_args_list if len(c.args) > 1]
    batches = [len(c.args[1][0][0].values) for c in sweeps]
    assert all(b >= 2 for b in batches)
    if max_values == 300:
        # 50 shots x 3 frequencies: 2 offsets per batch, the last one extended
        assert len(sweeps) == 2 * 3
    noffsets = len(data.offset[0])
    assert np.array(data.signal_power[0]).shape == (noffsets, 3, 2)
    assert data.data[0].shape == (noffsets, 3, 2, 2)
    assert np.array(data.phase_coherence[0]).shape == (noffsets, 3, 2)
    assert np.array(data.magnitude_quantiles[0]).shape == (noffsets, 3, 2, 3)
    assert np.array(data.reference_quantiles[0]).shape == (2, 3)
    assert np.array(data.reference_phase_coherence[0]).shape == (2,)
    assert data.has_statistics(0)
    fit = _fit(data)
    assert 0 in fit and 1 in fit
    data.save(tmp_path)
    loaded = TwpaSnrData.load(tmp_path)
    np.testing.assert_allclose(loaded.probe_snr(0), data.probe_snr(0))
    for key, value in data.statistics(0).items():
        np.testing.assert_allclose(loaded.statistics(0)[key], value)
