import numpy as np
import pytest
from qibolab import Delay

from qibocal.protocols.readout.amplitude_frequency_optimization import (
    ReadoutAmplitudeFrequencyParameters,
    elaborate_raw_data,
    ro_amplitude_frequency,
)


def test_qnd_with_errors_in_second_readout():
    """Measure, measure, X, measure, with 20% errors in the second readout only."""
    rng = np.random.default_rng(0)

    def shots(ones: int):
        """100 shots, of which the given number are ones."""
        i = np.where(np.arange(100) < ones, 1, -1)
        return rng.normal(np.stack([i, 0 * i], axis=1), 0.1).reshape(100, 1, 1, 2)

    # qubit, prepared state, measurement
    measurements = {
        (0, 0, 0): shots(ones=0),
        (0, 0, 1): shots(ones=20),
        (0, 0, 2): shots(ones=100),
        (0, 1, 0): shots(ones=100),
        (0, 1, 1): shots(ones=80),
        (0, 1, 2): shots(ones=0),
    }

    metrics = elaborate_raw_data(0, measurements, ampl_sweep=[0.1], freq_sweep=[7e9])

    # the threshold can be on the outermost shot, which is then misclassified
    assert metrics[0, "qnd"].item() == pytest.approx(0.8, abs=0.03)
    assert metrics[0, "qnd-pi"].item() == pytest.approx(0.8, abs=0.03)


def test_pi_pulse_is_right_before_the_third_readout(platform, mocker):
    """The resonator has the whole delay to deplete before the pi pulse."""
    execute = mocker.spy(platform, "execute")
    params = ReadoutAmplitudeFrequencyParameters.load(
        {
            "frequency_range": ["lincenter", 1e6, 2],
            "amplitude_range": ["linspace", 0.1, 0.2, 2],
            "delay": 1000,
            "nshots": 10,
        }
    )
    ro_amplitude_frequency.acquisition(params, platform, [0])
    [prepare_0, prepare_1] = execute.call_args.args[0]

    def timeline(sequence, channel):
        """Start and end of each pulse and readout, in ns."""
        time, events = 0, []
        for event in sequence.channel(channel):
            if not isinstance(event, Delay):
                events.append((time, time + event.duration))
            time += event.duration
        return events

    readouts = [(0, 2000), (3000, 5000), (6040, 8040)]
    assert timeline(prepare_0, "0/acquisition") == readouts
    assert timeline(prepare_0, "0/drive") == [(6000, 6040)]

    # everything is 40 ns later, after the pi pulse preparing the 1
    readouts = [(40, 2040), (3040, 5040), (6080, 8080)]
    assert timeline(prepare_1, "0/acquisition") == readouts
    assert timeline(prepare_1, "0/drive") == [(0, 40), (6040, 6080)]
