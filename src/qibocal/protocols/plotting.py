"""Shared plotting style for protocol reports.

Measured data are drawn as markers, with error bars when uncertainties are available,
and fits as solid lines. Each series gets a colour from :data:`PALETTE` by index, and
its fit reuses that colour, so colours no longer depend on the order in which traces are
added.
"""

import plotly.express as px
import plotly.graph_objects as go
from numpy.typing import ArrayLike

__all__ = [
    "PALETTE",
    "REFERENCE_LINE",
    "data_trace",
    "fit_trace",
    "series_color",
]

PALETTE = px.colors.qualitative.Plotly
"""Colours of data series, indexed by series (or prepared state)."""
MARKER_SIZE = 6
"""Size of data markers."""
FIT_WIDTH = 2
"""Width of fit lines."""
REFERENCE_LINE = {"color": "grey", "dash": "dash", "width": 2}
"""Line style of reference markers, e.g. a fitted optimum or a theoretical bound."""

PROB_EXCITED = "Excited state probability"
TIME_NS = "Time [ns]"
FREQUENCY_GHZ = "Frequency [GHz]"
SIGNAL = "Signal [a.u.]"
PHASE_RAD = "Phase [rad]"


def series_color(index: int) -> str:
    """Colour of the series with the given index, cycling through :data:`PALETTE`."""
    return PALETTE[index % len(PALETTE)]


def data_trace(
    x: ArrayLike,
    y: ArrayLike,
    error: ArrayLike | dict | None = None,
    *,
    index: int = 0,
    name: str = "Data",
    marker: dict | None = None,
    **kwargs,
) -> go.Scatter:
    """Measured data as markers, with error bars if ``error`` is given.

    ``error`` is either an array of symmetric errors or a full plotly ``error_y``
    specification, e.g. for asymmetric or constant errors. ``marker`` entries override
    the default marker style. Extra keyword arguments are passed to
    :class:`plotly.graph_objects.Scatter`.
    """
    if error is not None and not isinstance(error, dict):
        error = {"type": "data", "array": error}
    return go.Scatter(
        x=x,
        y=y,
        mode="markers",
        name=name,
        marker={"color": series_color(index), "size": MARKER_SIZE} | (marker or {}),
        error_y=error,
        **kwargs,
    )


def fit_trace(
    x: ArrayLike,
    y: ArrayLike,
    *,
    index: int = 0,
    name: str = "Fit",
    line: dict | None = None,
    **kwargs,
) -> go.Scatter:
    """Fitted curve as a solid line, in the colour of the series it fits.

    ``x`` should be a dense grid, so that the curve looks smooth. Add the fit after
    its data, so that it is drawn on top of the markers. ``line`` entries override the
    default line style. Extra keyword arguments are passed to
    :class:`plotly.graph_objects.Scatter`.
    """
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line={"color": series_color(index), "width": FIT_WIDTH} | (line or {}),
        **kwargs,
    )
