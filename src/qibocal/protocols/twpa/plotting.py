"""Figures of the TWPA gain maps, over the pump frequency and offset."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.constants import nano

from ...auto.operation import QubitId

if TYPE_CHECKING:
    from .frequency_offset import TwpaFrequencyOffsetData, TwpaFrequencyOffsetResults

OBJECTIVE_LABELS = {
    "minimum": "Minimum TWPA Gain across probes [dB]",
    "average": "Average TWPA Gain [dB]",
}
"""Labels of the gain maps aggregated across the probes."""

POWER_AXIS_WIDTH = 70
"""Width [px] of the pump power axis, ticks and title, on the right of the heatmap."""

PROBE_COLUMNS = 3
"""Maximum number of columns of the per-probe gain maps."""

PROBE_ROW_HEIGHT = 260
"""Height [px] of each row of the per-probe gain maps, subplot title included."""

PROBE_TITLE_HEIGHT = 25
"""Height [px] reserved to the title of each per-probe gain map."""


def probe_labels(data: "TwpaFrequencyOffsetData", target: QubitId) -> list[str]:
    """Labels of the probes amplified by the pump of `target`.

    With several targets on the pump, they are prefixed by the target.
    """
    probes = data.group_probes(target)
    if data.probes is None:
        return [f"Qubit {q} readout" for q, _ in probes]
    prefix = len(data.group(target)) > 1
    return [
        (f"Qubit {q} " if prefix else "") + f"Probe {data.probes[p] * nano:.4f} GHz"
        for q, p in probes
    ]


def colorbar(title: str, xpad: int = 10) -> dict:
    """Colorbar of a gain map, as narrow as possible.

    The title runs vertically along the bar, instead of on top of it, where its length
    would reserve a wide margin, shrinking the heatmap. The bar is placed `xpad` pixels
    past the plot area, independently of the figure width.
    """
    return {
        "title": {"text": title, "side": "right"},
        "x": 1,
        "xref": "paper",
        "xanchor": "left",
        "xpad": xpad,
        "thickness": 20,
    }


def fit_axes(fig: go.Figure, x: npt.NDArray, y: npt.NDArray):
    """Fit the axes of all the subplots to the cells of the heatmaps on `x` and `y`.

    Otherwise, the autorange includes the points of the other traces, and with shared
    axes those of the other subplots, leaving empty strips past the heatmaps.
    """
    for values, update in ((x, fig.update_xaxes), (y, fig.update_yaxes)):
        if len(values) > 1:
            half = abs(values[1] - values[0]) / 2
            update(range=[np.min(values) - half, np.max(values) + half])


def pump_axes(
    data: "TwpaFrequencyOffsetData", target: QubitId
) -> tuple[npt.NDArray, npt.NDArray]:
    """Pump frequencies [Hz] and offsets of the gain maps of `target`."""
    return np.array(data.frequency[target]), np.array(data.offset[target])


def fit_point(
    fit: "TwpaFrequencyOffsetResults | None",
    target: QubitId,
    marker: dict,
    name: str,
    showlegend: bool = True,
) -> go.Scatter | None:
    """Marker of the point selected by the fit, if any."""
    if fit is None or target not in fit:
        return None
    return go.Scatter(
        x=[fit.frequency[target] * nano],
        y=[fit.offset[target]],
        mode="markers",
        marker=marker,
        name=name,
        showlegend=showlegend,
    )


def gain_figure(
    data: "TwpaFrequencyOffsetData",
    fit: "TwpaFrequencyOffsetResults | None",
    target: QubitId,
    gain: npt.NDArray,
    title: str,
) -> go.Figure:
    """Heatmap of a gain map, with the points of maximum gain and of the fit.

    To relate the dimensionless amplitude offset to the effective pump power
    in dB, a secondary vertical axis is rendered on the right edge. Its tick positions
    and labels are generated dynamically from the platform pump power and the logarithmic
    offset scaling. Because Plotly requires an associated trace to render secondary layout
    axes, an invisible dummy scatter trace is attached to this secondary scale.
    """
    fig = go.Figure()
    base_power = data.power.get(target, 0.0)

    frequencies, offsets = pump_axes(data, target)
    valid_mask = np.abs(offsets) > 1e-12
    tickvals = offsets[valid_mask]
    if len(tickvals) > 8:
        indices = np.linspace(0, len(tickvals) - 1, 8, dtype=int)
        tickvals = tickvals[indices]
    powers = base_power + 20 * np.log10(np.abs(tickvals))
    ticktext = [f"{np.round(power, 1)}" for power in powers]

    fig.add_trace(
        go.Heatmap(
            x=frequencies * nano,
            y=offsets,
            z=gain,
            colorscale="inferno",
            # past the pump power axis, on its right
            colorbar=colorbar(title, xpad=POWER_AXIS_WIDTH),
        ),
    )
    # Invisible trace required for Plotly to render the secondary y-axis (yaxis2).
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"size": 0, "opacity": 0},
            hoverinfo="skip",
            showlegend=False,
            yaxis="y2",
        )
    )
    i, j = np.unravel_index(np.argmax(gain), gain.shape)
    fig.add_trace(
        go.Scatter(
            x=[frequencies[j] * nano],
            y=[offsets[i]],
            mode="markers",
            marker={
                "size": 12,
                "color": "deepskyblue",
                "symbol": "diamond-open",
                "line": {"width": 2},
            },
            name="Maximum Gain",
            showlegend=True,
        )
    )
    candidate = fit is not None and fit.is_candidate(target)
    point = fit_point(
        fit,
        target,
        marker=(
            {
                "size": 16,
                "color": "magenta",
                "symbol": "circle-x-open",
                "line": {"width": 2},
            }
            if candidate
            else {"size": 10, "color": "black", "symbol": "cross"}
        ),
        name="Candidate Point (scan edge)" if candidate else "Optimal Point",
    )
    if point is not None:
        fig.add_trace(point)
    fig.update_xaxes(title_text="Pump Frequency [GHz]")
    fig.update_yaxes(title_text="Pump Amplitude")
    fit_axes(fig, frequencies * nano, offsets)
    fig.update_layout(
        showlegend=True,
        # above the plot, not to add a further band below the axis title
        legend={"orientation": "h", "x": 0, "y": 1, "yanchor": "bottom"},
        margin={"t": 40, "b": 50},
        yaxis2={
            "title_text": "Pump power [dB]",
            "overlaying": "y",
            "side": "right",
            "matches": "y",
            "tickmode": "array",
            "tickvals": tickvals.tolist(),
            "ticktext": ticktext,
            "showgrid": False,
        },
    )
    return fig


def probes_figure(
    data: "TwpaFrequencyOffsetData",
    fit: "TwpaFrequencyOffsetResults | None",
    target: QubitId,
) -> go.Figure:
    """Gain maps of each probe, on a common color scale, with the point of the fit."""
    gain = data.probe_gain(target)
    nprobes = gain.shape[2]
    cols = min(nprobes, PROBE_COLUMNS)
    rows = -(-nprobes // cols)
    margin = {"t": PROBE_TITLE_HEIGHT, "b": 50, "l": 60}
    height = PROBE_ROW_HEIGHT * rows + margin["t"] + margin["b"]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=probe_labels(data, target),
        x_title="Pump Frequency [GHz]",
        y_title="Pump Amplitude",
        horizontal_spacing=0.015,
        vertical_spacing=PROBE_TITLE_HEIGHT / height,
    )
    frequencies, offsets = pump_axes(data, target)
    for p in range(nprobes):
        row, col = p // cols + 1, p % cols + 1
        fig.add_trace(
            go.Heatmap(
                x=frequencies * nano,
                y=offsets,
                z=gain[:, :, p],
                coloraxis="coloraxis",
            ),
            row=row,
            col=col,
        )
        point = fit_point(
            fit,
            target,
            marker={"size": 8, "color": "black", "symbol": "cross"},
            name="Selected Point",
            showlegend=False,
        )
        if point is not None:
            fig.add_trace(point, row=row, col=col)
    fit_axes(fig, frequencies * nano, offsets)
    fig.update_layout(
        coloraxis={"colorscale": "inferno", "colorbar": colorbar("TWPA Gain [dB]")},
        margin=margin,
        height=height,
    )
    # subplot titles, preceding the axes titles among the annotations
    for title in fig.layout.annotations[:nprobes]:
        title.font.size = 13
    return fig
