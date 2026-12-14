"""Energy levels analysis of the CZ interaction.

The high frequency qubit of the pair is flux pulsed, and its frequency follows
the calibrated quadratic flux coefficients. The resulting energies of the
``|11>``, ``|02>`` and ``|20>`` states are used to locate the 11-02 and 11-20
interaction points, to suggest the optimal operating point, and to plot them.
"""

import numpy as np
import plotly.graph_objects as go
import scipy.constants

from qibocal.auto.operation import QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.protocols.utils import Range

from qibocal.protocols.utils import solve_quadratic
from .utils import two_qubit_interaction_model

__all__ = [
    "cz_interaction",
    "plot_cz_state_energies",
]


def _cz_resonances(model: dict) -> dict[str, list[float]]:
    """Flux amplitudes of the 11-02 and 11-20 resonances.

    ``model`` is the output of :func:`cz_energy_model`. The high frequency qubit
    follows ``f_high(x) = f01_high + a x^2 + b x + c``, with all frequencies in
    Hz, so that

        E_11(x) = f_high(x) + f01_low
        E_02(x) = 2 f_high(x) + eta_high
        E_20    = 2 f01_low + eta_low

    Both resonance conditions reduce to a quadratic in ``x`` that is solved in closed form.

    By physics, there is always a solution between |11> and |20> state,
    since |11> starts above |20> at the starting configuration of the high frequency qubit,
    which can then be fluxed down to meet |20>, and an error is raised if it is
    not found. On the other hand the |11> and |02> states may not cross.
    """
    # flux coefficients are fitted in GHz, hence they are converted to Hz
    a, b, c = (coeff * scipy.constants.giga for coeff in model["flux_coefficients"])
    offset = c + model["high_f01"]

    # If Omega(high)_12 < Omega(low)_01, the 11 and 02 levels never cross
    # as flux is varied, and the 11-20 crossing is the only one.
    # In fact, since Omega(20) = 2 * Omega(low)_01 + anharm(low)
    # and Omega(11) = Omega(low)_01 + Omega(high)_01, but Omega(high)_12 < Omega(low)_01 so for
    # transmons (negative anharmonicity), then is also true that
    # Omega(high)_01 > Omega(low)_01 + anharm(low).
    resonances = {
        # E_11 = E_02  <=>  f_high(x) = f01_low - eta_high
        "02": solve_quadratic(a, b, offset - (model["low_f01"] - model["high_eta"])),
        # E_11 = E_20  <=>  f_high(x) = f01_low + eta_low
        "20": solve_quadratic(a, b, offset - (model["low_f01"] + model["low_eta"])),
    }
    if not resonances["20"]:
        raise ValueError(
            "No 11-20 interaction point found, while it must exist: check the "
            f"calibrated frequencies, anharmonicities and flux coefficients of qubits "
            f"{model['low_qubit']} and {model['high_qubit']}."
        )
    return resonances


def _cz_optimal_operating_point(
    resonances: dict[str, list[float]],
) -> tuple[str, float]:
    """Interaction point with the smallest flux amplitude modulus.
    """
    points = [(state, root) for state, roots in resonances.items() for root in roots]
    return min(points, key=lambda point: abs(point[1]))


def cz_interaction(
    calibration_platform: CalibrationPlatform,
    pair: QubitPairId,
    amplitude_range: Range | None = None,
) -> dict:
    """State interacting with ``|11>`` within an amplitude sweep.

    If the interaction points of a single state (``"02"`` or ``"20"``) lie in
    ``amplitude_range``, that state is selected. If none does, the state whose
    interaction point is closest to the sweep extremes is selected. The choice
    is ambiguous, and an error is raised, when interaction points of both states
    lie in the sweep, or when they are equidistant from it.
    """

    model = two_qubit_interaction_model(calibration_platform, pair, "CZ")
    low_qubit, high_qubit = model["low_qubit"], model["high_qubit"]
    resonances = _cz_resonances(model)

    if amplitude_range is None:
        closest_state, _ = _cz_optimal_operating_point(resonances)
    else:
        amplitude_min, amplitude_max = amplitude_range[:2]
        sweep = f"[{amplitude_min:.4g}, {amplitude_max:.4g}]"
        points = {state: roots for state, roots in resonances.items() if roots}

        def describe(points):
            return ", ".join(
                f"11-{state} at {', '.join(f'{r:.4g}' for r in roots)}"
                for state, roots in points.items()
            )

        inside = {
            state: [r for r in roots if amplitude_min <= r <= amplitude_max]
            for state, roots in points.items()
        }
        inside = {state: roots for state, roots in inside.items() if roots}
        if len(inside) == 1:
            return next(iter(inside))
        if len(inside) > 1:
            raise ValueError(
                f"The amplitude sweep {sweep} contains the interaction points of both "
                f"states ({describe(inside)}): change the sweep to include only one of "
                "them."
            )

        distances = {
            state: min(min(abs(r - amplitude_min), abs(r - amplitude_max)) for r in roots)
            for state, roots in points.items()
        }
        closest_state = min(distances, key=distances.get)
        if len(distances) > 1 and np.isclose(*distances.values()):
            raise ValueError(
                f"The amplitude sweep {sweep} contains no interaction point, and the "
                f"closest ones are equidistant from it ({describe(points)}): change the "
                "sweep to include one of them."
            )

    hybridization_state = {0: low_qubit, 2: high_qubit} if closest_state == "02" else {0: high_qubit, 2: low_qubit}
    state2_qubit = hybridization_state[2]
    
    return model | {"state2_qubit": "high" if state2_qubit == model["high_qubit"] else "low"}


def plot_cz_state_energies(
    model: dict,
    cz_amplitude: float | None = None,
    margin: float = 0.1,
) -> go.Figure:
    """Plot the energies of the 11, 02 and 20 states as a function of flux amplitude.

    ``model`` is the energy model returned by
    :func:`determine_cz_hybridization_state`: only the high frequency qubit is
    flux pulsed. States are labelled as |low, high⟩, with qubits ordered by
    frequency, and energies are shown as frequencies (E / h) in GHz.

    The plot does not depend on the swept amplitudes: it is centred on the sweet
    spot of the high frequency qubit and extends past the farthest interaction
    point by a ``margin`` fraction of its distance. All the 11-02 and 11-20
    interaction points are shown, and the one with the smallest amplitude is
    marked as the optimal operating point. If given, ``cz_amplitude`` is marked
    as well, e.g. to compare the fitted chevron amplitude with the suggested one.
    """
    low_f01, low_eta = model["low_f01"], model["low_eta"]
    high_f01, high_eta = model["high_f01"], model["high_eta"]
    a, b, _ = model["flux_coefficients"]

    def high_frequency(x):
        # detuning is fitted in GHz, hence it is converted to Hz
        return (
            high_f01 + np.polyval(model["flux_coefficients"], x) * scipy.constants.giga
        )

    resonances = _cz_resonances(model)
    optimal = _cz_optimal_operating_point(resonances)

    sweet_spot = -b / (2 * a) if a != 0 else 0.0
    points = [root for roots in resonances.values() for root in roots]
    half_width = max(abs(r - sweet_spot) for r in points)
    half_width *= 1 + margin
    amplitudes = np.linspace(sweet_spot - half_width, sweet_spot + half_width, 501)

    energies = {
        "11": high_frequency(amplitudes) + low_f01,
        "02": 2 * high_frequency(amplitudes) + high_eta,
        "20": np.full_like(amplitudes, 2 * low_f01 + low_eta),
    }

    def energy_11(x):
        return (high_frequency(np.asarray(x)) + low_f01) * scipy.constants.nano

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
    for state, roots in resonances.items():
        if not roots:
            continue
        fig.add_trace(
            go.Scatter(
                x=roots,
                y=energy_11(roots),
                mode="markers",
                marker={"size": 10, "symbol": "x"},
                name=f"11-{state} interaction points",
                legendgroup=state,
                hovertemplate=(
                    f"|11⟩-|{state}⟩<br>amplitude: %{{x:.4f}}<br>"
                    "E / h: %{y:.4f} GHz<extra></extra>"
                ),
            )
        )
    state, root = optimal
    fig.add_vline(x=root, line_dash="dash", line_color="black")
    fig.add_trace(
        go.Scatter(
            x=[root],
            y=energy_11([root]),
            mode="markers",
            marker={
                "size": 18,
                "symbol": "circle-open",
                "line": {"width": 3},
                "color": "black",
            },
            name=f"Optimal operating point (11-{state})",
            hovertemplate=(
                f"Optimal operating point, |11⟩-|{state}⟩<br>"
                "amplitude: %{x:.4f}<br>E / h: %{y:.4f} GHz<extra></extra>"
            ),
        )
    )
    if cz_amplitude is not None:
        fig.add_vline(
            x=cz_amplitude,
            line_dash="dashdot",
            line_color="purple",
            annotation_text="Fitted CZ amplitude",
            annotation_position="bottom right",
        )

    fig.add_annotation(
        text=(
            "Moving the high frequency qubit away from its sweet spot, |11⟩ meets the "
            "interaction point closest in amplitude first. Operating at a farther "
            "one<br>requires crossing it, losing population on the way: the "
            "suggested optimal operating point is the one with the smallest amplitude."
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
