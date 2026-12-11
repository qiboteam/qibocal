import numpy as np

from qibocal.protocols.plotting import (
    PALETTE,
    data_trace,
    fit_color,
    fit_trace,
    series_color,
)


def test_series_color_cycles():
    assert series_color(0) == PALETTE[0]
    assert series_color(len(PALETTE) + 1) == PALETTE[1]


def test_data_trace():
    x = np.arange(3)
    trace = data_trace(x, x, index=1)
    assert trace.mode == "markers"
    assert trace.marker.color == PALETTE[1]
    assert trace.error_y.array is None

    trace = data_trace(x, x, error=0.1 * x)
    np.testing.assert_allclose(trace.error_y.array, 0.1 * x)


def test_fit_color():
    assert fit_color(0) == "rgb(59, 66, 150)"  # darker #636EFA
    assert fit_color(len(PALETTE)) == fit_color(0)


def test_fit_matches_data_series():
    x = np.arange(3)
    for index in range(len(PALETTE) + 2):
        data, fit = data_trace(x, x, index=index), fit_trace(x, x, index=index)
        assert fit.mode == "lines"
        assert data.marker.color == series_color(index)
        assert fit.line.color == fit_color(index)
        assert fit.line.color != data.marker.color
