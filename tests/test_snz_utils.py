import numpy as np

from qibocal.protocols.two_qubit_interaction.utils import best_snz_point


def test_best_snz_point():
    x, y = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 11))
    angles = np.mod(2 * np.pi * x + np.pi / 2, 2 * np.pi)  # pi at x = 0.25
    # leakage drops slowly with x, so the lowest leakage within 10% of pi is at
    # x = 0.3 (18 degrees off), but the lowest total error is at x = 0.25
    leakages = 0.05 * (1 - x) + 0.01 * y

    bx, by, angle, _ = best_snz_point(angles, leakages, x, y)
    assert np.isclose(bx, 0.25) and np.isclose(by, 0) and np.isclose(angle, np.pi)

    assert best_snz_point(np.zeros_like(x), leakages, x, y) is None
