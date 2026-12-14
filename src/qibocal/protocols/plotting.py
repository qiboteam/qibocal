"""Shared plotting style for protocol reports.

Measured data are drawn as markers, with error bars when uncertainties are available,
and fits as solid lines. Each series gets a colour from :data:`PALETTE` by index, and
its fit a darker shade of that colour, so colours no longer depend on the order in which
traces are added.
"""

import plotly.express as px
import plotly.graph_objects as go
from numpy.typing import ArrayLike
from plotly.colors import hex_to_rgb

PALETTE = px.colors.qualitative.Plotly
"""Colours of data series, indexed by series (or prepared state)."""
MARKER_SIZE = 6
"""Size of data markers."""
FIT_WIDTH = 2
"""Width of fit lines."""
FIT_SHADE = 0.6
"""Brightness of fit lines relative to their series colour."""
REFERENCE_COLOR = "#808080"
"""Colour of reference elements, e.g. ideal values, optima or theoretical bounds."""
REFERENCE_LINE = {"color": REFERENCE_COLOR, "dash": "dash", "width": 2}
"""Line style of reference markers, e.g. a fitted optimum or a theoretical bound."""
TEMPLATE = "plotly_white"
"""Plotly template applied to every protocol figure, see :func:`apply_template`."""

PROB_STATE_1 = "|1⟩ probability"
TIME_NS = "Time [ns]"
FREQUENCY_GHZ = "Frequency [GHz]"
SIGNAL = "Signal [a.u.]"
PHASE_RAD = "Phase [rad]"


def apply_template(figures: list[go.Figure]) -> list[go.Figure]:
    """Apply :data:`TEMPLATE` to the figures produced by a protocol report.

    Called where protocol figures are collected, instead of setting plotly's global
    default, because a library should not change the global settings of its
    dependencies. Properties set explicitly by a protocol take precedence over the
    template.
    """
    for figure in figures:
        figure.update_layout(template=TEMPLATE)
    return figures


def series_color(index: int) -> str:
    """Colour of the series with the given index, cycling through :data:`PALETTE`."""
    return PALETTE[index % len(PALETTE)]


def fit_color(index: int) -> str:
    """Colour of the fit of the series with the given index.

    A darker shade of :func:`series_color`, so that the fit stands out from its data
    while remaining recognisable as belonging to it.
    """
    r, g, b = (round(c * FIT_SHADE) for c in hex_to_rgb(series_color(index)))
    return f"rgb({r}, {g}, {b})"


def transparent(color: str, alpha: float) -> str:
    """Hex ``color`` as an rgba string with the given opacity."""
    r, g, b = hex_to_rgb(color)
    return f"rgba({r}, {g}, {b}, {alpha})"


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
    """Fitted curve as a solid line, in a darker shade of the series it fits.

    ``x`` should be a dense grid, so that the curve looks smooth. Add the fit after its
    data, so that it is drawn on top of the markers. ``line`` entries override the
    default line style. Extra keyword arguments are passed to
    :class:`plotly.graph_objects.Scatter`.
    """
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line={"color": fit_color(index), "width": FIT_WIDTH} | (line or {}),
        **kwargs,
    )
