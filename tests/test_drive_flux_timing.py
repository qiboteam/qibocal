import numpy as np
import pytest
from qibolab import Delay

from qibocal.protocols.flux_dependence.drive_flux_timing import (
    INITIAL_DELAY,
    DriveFluxTimingData,
    DriveFluxTimingParameters,
    DriveFluxTimingResults,
    _acquisition,
    _fit,
    _update,
    drive_flux_timing_fit,
)

SHIFT = np.arange(-40.0, 41.0)


def _data(prob, nshots=1000):
    prob = np.random.default_rng(42).binomial(nshots, prob) / nshots
    return DriveFluxTimingData(
        nshots=nshots, shift=SHIFT.tolist(), drive_duration={0: 40}, data={0: prob}
    )


def _params(shift_max, shift_step):
    params = DriveFluxTimingParameters(
        shift_max=shift_max, shift_step=shift_step, flux_pulse_amplitude=0.1
    )
    params.nshots = 10
    params.relaxation_time = 0
    return params


def test_drive_flux_timing_fit():
    prob = drive_flux_timing_fit(SHIFT, 0.9, 0.7, -6, 40, 5)
    np.testing.assert_allclose(_fit(_data(prob)).flux_delay[0][0], 6, atol=0.5)


def test_drive_flux_timing_center_outside_sweep():
    # dip centered beyond the sweep: only its right edge is visible
    assert 0 not in _fit(_data(drive_flux_timing_fit(SHIFT, 0.9, 0.7, -60, 40, 5)))


def test_drive_flux_timing_no_dip():
    # qubit never excited: about one count in 1000 shots outside the overlap
    assert 0 not in _fit(_data(np.where(np.abs(SHIFT) > 20, 0.001, 0.0)))


def test_drive_flux_timing_timeline(platform, monkeypatch):
    calls = []
    execute = platform.execute

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return execute(*args, **kwargs)

    monkeypatch.setattr(platform, "execute", spy)
    _acquisition(_params(8, 4), platform, [0])
    [((sequences, sweepers), kwargs)] = calls
    sequence = sequences[0].align_to_delays()
    qubit = platform.qubits[0]
    # the latencies are cleared during the experiment
    assert kwargs["updates"] == [
        {qubit.flux: {"latency": 0.0}, qubit.drive: {"latency": 0.0}}
    ]

    def starts(channel):
        """Start time of every non-delay event on a channel."""
        time, out = 0, []
        for ch, pulse in sequence:
            if ch == channel:
                if not isinstance(pulse, Delay):
                    out.append((time, pulse.duration))
                time += pulse.duration
        return out

    [(rx_start, rx_duration)] = starts(qubit.drive)
    assert rx_start == INITIAL_DELAY + 8
    # the flux delay is swept so that the flux pulse starts from 8 ns before the RX
    # to 8 ns after it
    np.testing.assert_allclose(
        sweepers[0][0].values, rx_start + np.array([-8, -4, 0, 4, 8])
    )
    # the readout follows the latest flux pulse
    assert starts(qubit.acquisition)[0][0] == rx_start + 8 + rx_duration


def test_drive_flux_timing_default_shift_max(platform):
    rx = platform.natives.single_qubit[0].RX()[0][1]
    data = _acquisition(_params(None, 4), platform, [0])
    assert data.shift[0] == -1.5 * rx.duration


def test_drive_flux_timing_too_few_points(platform):
    with pytest.raises(ValueError, match="shift_max"):
        _acquisition(_params(4, 4), platform, [0])


def test_drive_flux_timing_update(platform):
    qubit = platform.qubits[0]

    def update(flux_delay):
        results = DriveFluxTimingResults(flux_delay={0: [flux_delay, 0.1]})
        _update(results, platform, 0)
        return (
            platform.config(qubit.flux).latency,
            platform.config(qubit.drive).latency,
        )

    # a flux line arriving early is postponed
    assert update(-2.0) == (2, 0)
    # a following measurement replaces the latencies already applied
    assert update(-1.0) == (1, 0)
    # a flux line arriving late postpones the drive line instead
    assert update(3.0) == (0, 3)
    assert update(-5.0) == (5, 0)
