import numpy as np
import pytest

from qibocal.protocols.readout.amplitude_frequency_optimization import (
    elaborate_raw_data,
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
