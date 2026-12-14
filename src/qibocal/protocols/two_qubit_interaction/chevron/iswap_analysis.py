"""Energy levels analysis of the iSWAP interaction.

The high frequency qubit of the pair is flux pulsed, and its frequency follows
the calibrated quadratic flux coefficients. The single excitation states
``|01>`` and ``|10>`` interact when the high frequency qubit is fluxed down to
the low frequency one: their energies are used to locate the 01-10 interaction
points, to suggest the optimal operating point, and to plot them.
"""

import numpy as np
import plotly.graph_objects as go
import scipy.constants

from qibocal.protocols.utils import solve_quadratic

__all__ = ["plot_iswap_state_energies"]


def _iswap_resonances(model: dict) -> list[float]:
    """Flux amplitudes of the 01-10 interaction points.

    ``model`` holds the calibration values of :func:`iswap_interaction`. The high frequency
    qubit follows ``f_high(x) = f01_high + a x^2 + b x + c``, with all
    frequencies in Hz, so that

        E_01(x) = f_high(x)
        E_10    = f01_low

    The resonance condition ``f_high(x) = f01_low`` is the intersection of the
    parabola with a horizontal line, solved in closed form. Since the high
    frequency qubit starts above the low frequency one, and is fluxed down
    moving away from its sweet spot, the solution always exists: two interaction
    points, symmetric around the sweet spot. An error is raised if it is not found.
    """
    # flux coefficients are fitted in GHz, hence they are converted to Hz
    a, b, c = (coeff * scipy.constants.giga for coeff in model["flux_coefficients"])
    # E_01 = E_10  <=>  f_high(x) = f01_low
    resonances = solve_quadratic(a, b, c + model["high_f01"] - model["low_f01"])
    if not resonances:
        raise ValueError(
            "No 01-10 interaction point found, while it must exist: check the "
            f"calibrated frequencies and flux coefficients of qubits "
            f"{model['low_qubit']} and {model['high_qubit']}."
        )
    return resonances


def plot_iswap_state_energies(
    model: dict,
    iswap_amplitude: float | None = None,
    margin: float = 0.1,
) -> go.Figure:
    """Plot the energies of the 01 and 10 states as a function of flux amplitude.

    ``model`` is the energy model returned by :func:`iswap_interaction`: only
    the high frequency qubit is flux pulsed. States are labelled as
    |low, high⟩, with qubits ordered by frequency, and energies are shown as
    frequencies (E / h) in GHz.

    The plot does not depend on the swept amplitudes: it is centred on the sweet
    spot of the high frequency qubit and extends past the interaction points by a
    ``margin`` fraction of their distance. Both 01-10 interaction points are
    shown, and the one with the smallest amplitude is marked as the optimal
    operating point. If given, ``iswap_amplitude`` is marked as well, e.g. to
    compare the fitted chevron amplitude with the suggested one.
    """
    low_f01, high_f01 = model["low_f01"], model["high_f01"]
    a, b, _ = model["flux_coefficients"]

    def high_frequency(x):
        # detuning is fitted in GHz, hence it is converted to Hz
        return (
            high_f01 + np.polyval(model["flux_coefficients"], x) * scipy.constants.giga
        )

    resonances = _iswap_resonances(model)
    optimal = min(resonances, key=abs)

    sweet_spot = -b / (2 * a) if a != 0 else 0.0
    half_width = max(abs(r - sweet_spot) for r in resonances)
    half_width *= 1 + margin
    amplitudes = np.linspace(sweet_spot - half_width, sweet_spot + half_width, 501)

    energies = {
        "01": high_frequency(amplitudes),
        "10": np.full_like(amplitudes, low_f01),
    }

    def energy_01(x):
        return high_frequency(np.asarray(x)) * scipy.constants.nano

    fig = go.Figure()
    for state, energy in energies.items():
        fig.add_trace(
            go.Scatter(
                x=amplitudes,
                y=energy * scipy.constants.nano,
                mode="lines",
                name=f"|{state}⟩",
            )
        )
    fig.add_vline(
        x=sweet_spot,
        line_dash="dot",
        line_color="gray",
        annotation_text="Sweet spot",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=resonances,
            y=energy_01(resonances),
            mode="markers",
            marker={"size": 10, "symbol": "x"},
            name="01-10 interaction points",
            hovertemplate=(
                "|01⟩-|10⟩<br>amplitude: %{x:.4f}<br>"
                "E / h: %{y:.4f} GHz<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=optimal, line_dash="dash", line_color="black")
    fig.add_trace(
        go.Scatter(
            x=[optimal],
            y=energy_01([optimal]),
            mode="markers",
            marker={
                "size": 18,
                "symbol": "circle-open",
                "line": {"width": 3},
                "color": "black",
            },
            name="Optimal operating point",
            hovertemplate=(
                "Optimal operating point, |01⟩-|10⟩<br>"
                "amplitude: %{x:.4f}<br>E / h: %{y:.4f} GHz<extra></extra>"
            ),
        )
    )
    if iswap_amplitude is not None:
        fig.add_vline(
            x=iswap_amplitude,
            line_dash="dashdot",
            line_color="purple",
            annotation_text="Fitted iSWAP amplitude",
            annotation_position="bottom right",
        )

    fig.add_annotation(
        text=(
            "Fluxing the high frequency qubit down from its sweet spot, |01⟩ meets "
            "|10⟩ at two interaction points, symmetric around the sweet spot.<br>"
            "No other state is crossed on the way: the suggested optimal operating "
            "point is the one requiring the smallest flux pulse amplitude."
        ),
        xref="paper",
        yref="paper",
        x=0,
        y=-0.22,
        xanchor="left",
        yanchor="top",
        align="left",
        showarrow=False,
        font={"size": 12},
    )
    fig.update_layout(
        title=(
            "State energies for qubits (low, high) = "
            f"({model['low_qubit']}, {model['high_qubit']})"
        ),
        xaxis_title="Flux pulse amplitude [a.u.]",
        yaxis_title="Energy / h [GHz]",
        showlegend=True,
        margin={"b": 130},
    )
    return fig
