import numpy as np
import pytest
from pydantic import ValidationError

from qibocal.protocols.utils import (
    binomial_error,
    cumulative,
    eval_magnitude,
    to_range,
)
from qibocal.protocols.two_qubit_interaction.utils import solve_quadratic


def test_cumulative():
    data = np.arange(10, dtype=float)
    assert np.array_equal(cumulative(data, data), data)


def test_eval_magnitude():
    assert 0 == eval_magnitude(0)
    assert 0 == eval_magnitude(np.inf)
    assert 3 == eval_magnitude(2000)


def test_range_conversion():
    assert to_range((0, 100, 2)) == (0, 100, 2)
    assert to_range(("linspace", 0, 100, int(1e3)))[:2] == (0, 100)
    assert pytest.approx(to_range(("window", 50, 10, 1e-1))) == (45, 55, 1e-1)
    assert pytest.approx(to_range(("linwindow", 50, 10, int(5e2)))[:2]) == (45, 55)
    assert pytest.approx(to_range(("center", 1e5, 1e-1), center=1e6)[0]) == 1e6 - 5e4
    assert pytest.approx(to_range(("lincenter", 1e5, 1234), center=1e6)[1]) == 1e6 + 5e4
    assert pytest.approx(to_range(("asym", (1e5, -2e4), 1e-1), center=1e6)[0]) == 0.9e6
    assert (
        pytest.approx(to_range(("linasym", (1e5, -2e4), 987), center=1e6)[1])
        == 1e6 - 2e4
    )

    with pytest.raises(ValueError, match="center"):
        to_range(("center", 1e6, 10))
    with pytest.raises(ValueError, match="2 steps"):
        to_range(("lincenter", 1e6, 1), center=5e9)

    with pytest.raises(ValidationError):
        to_range(("linwindow", 50, 10))
    with pytest.raises(ValidationError):
        to_range(("center", 50, 10, 20))
    with pytest.raises(ValidationError):
        to_range(("asym", -10, 10, 20))


<<<<<<< HEAD
def test_binomial_error():
    nshots = 1000
    edges = binomial_error(np.array([0.0, 1.0]), nshots)
    # no shot in the counted outcome still leaves an error of order 1 / nshots
    assert np.all(edges > 0)
    assert edges == pytest.approx(np.sqrt((1 / 1002) * (1001 / 1002) / nshots))
    # away from the edges, the plain binomial error
    assert binomial_error(0.5, nshots) == pytest.approx(np.sqrt(0.25 / nshots))
=======
@pytest.mark.parametrize(
    "coefficients,roots",
    [
        ((1, -3, 2), [1.0, 2.0]),
        ((-2, 0.1, 0.001), [(0.1 - np.sqrt(0.018)) / 4, (0.1 + np.sqrt(0.018)) / 4]),
        ((1, 2, 1), [-1.0]),
        ((1, 0, 1), []),
        ((0, 2, -1), [0.5]),
        ((0, 0, 1), []),
        # large b: the naive formula loses the small root to cancellation
        ((1, 1e8, 1), [-1e8, -1e-8]),
    ],
)
def test_solve_quadratic(coefficients, roots):
    solution = solve_quadratic(*coefficients)
    assert len(solution) == len(roots)
    np.testing.assert_allclose(solution, roots, rtol=1e-12)
>>>>>>> 2310963ea (Remove sympy dependency from CZ hybridization analysis)
