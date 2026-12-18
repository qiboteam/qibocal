from typing import Literal

import numpy as np
import plotly.graph_objects as go
import scipy.constants

from qibocal.auto.operation import QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.two_qubit_interaction.utils import order_pair
from qibocal.protocols.utils import Range, solve_quadratic

__all__ = []


def two_qubit_interaction_model(
    calibration_platform: CalibrationPlatform,
    pair: QubitPairId,
    native: Literal["iSWAP", "CZ"],
) -> dict:
    """Energy model of the two qubit interaction of ``native``.

    Qubits are ordered by frequency, and only the high frequency qubit is
    assumed to be flux pulsed. Returns the calibration values describing the
    energies of the interacting states: the qubits, their frequencies in Hz,
    and the flux coefficients of the high frequency qubit,
    also in Hz. For CZ, the anharmonicities ``"low_eta"`` and
    ``"high_eta"`` [Hz] are included as well.
    """
    calibration = calibration_platform.calibration
    if calibration is None:
        raise ValueError("Calibration data not available.")

    low_qubit, high_qubit = order_pair(pair, calibration_platform)

    high_drive = calibration_platform.config(
        calibration_platform.qubits[high_qubit].drive
    )
    low_drive = calibration_platform.config(
        calibration_platform.qubits[low_qubit].drive
    )

    low = calibration.single_qubits[low_qubit].qubit
    high = calibration.single_qubits[high_qubit].qubit

    high_freq = high_drive.frequency
    low_freq = low_drive.frequency

    if not (high_freq and low_freq) or np.any(np.isclose([high_freq, low_freq], 0)):
        raise ValueError("Qubits must have frequency 0-1 defined.")

    if not high.flux_coefficients or len(high.flux_coefficients) != 3:
        raise ValueError(
            f"Qubit {high_qubit} must be flux tunable, with quadratic flux coefficients."
        )

    model = {
        "low_qubit": low_qubit,
        "high_qubit": high_qubit,
        "low_f01": low_freq,
        "high_f01": high_freq,
        "flux_coefficients": list(high.flux_coefficients),
    }

    if native == "CZ":
        high_eta, low_eta = high.anharmonicity, low.anharmonicity
        if np.any(np.isclose([high_eta, low_eta], 0)):
            raise ValueError("Qubits must have frequency 1-2 defined.")
        model |= {"high_eta": high.anharmonicity, "low_eta": low.anharmonicity}

    return model


###################
##  CZ analysis  ##
###################


def cz_resonances(model: dict) -> dict[str, list[float]]:
    """Flux amplitudes of the 11-02 and 11-20 resonances.

    ``model`` is the energy model of :func:`two_qubit_interaction_model`. The high frequency qubit
    follows ``f_high(x) = f01_high + a x^2 + b x + c``, with all frequencies in
    Hz, so that

        E_11(x) = f_high(x) + f01_low
        E_02(x) = 2 f_high(x) + eta_high
        E_20    = 2 f01_low + eta_low

    Both resonance conditions reduce to a quadratic in ``x`` that is solved in closed form.

    By physics, there is always a solution between ``|11>`` and ``|20>`` state,
    since ``|11>`` starts above ``|20>`` at the starting configuration of the high frequency qubit,
    which can then be fluxed down to meet ``|20>``, and an error is raised if it is
    not found. On the other hand the ``|11>`` and ``|02>`` states may not cross.
    """
    # flux coefficients are in Hz, as the frequencies
    a, b, c = model["flux_coefficients"]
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


def cz_optimal_operating_point(
    resonances: dict[str, list[float]],
) -> tuple[str, float]:
    """Interaction point with the smallest flux amplitude modulus."""
    points = [(state, root) for state, roots in resonances.items() for root in roots]
    return min(points, key=lambda point: abs(point[1]))


def cz_interacting_state(
    model: dict,
    amplitude_range: Range | None = None,
) -> dict:
    """State interacting with ``|11>`` within an amplitude sweep.

    If the interaction points of a single state (``"02"`` or ``"20"``) lie in
    ``amplitude_range``, that state is selected. If none does, the state whose
    interaction point is closest to the sweep extremes is selected. The choice
    is ambiguous when interaction points of both states lie in the sweep, or
    when they are equidistant from it: a warning is logged and ``state2_qubit``
    is ``None``, so that only the energy levels analysis is performed.
    """

    low_qubit, high_qubit = model["low_qubit"], model["high_qubit"]
    resonances = cz_resonances(model)

    if amplitude_range is None:
        closest_state, _ = cz_optimal_operating_point(resonances)
    else:
        amplitude_min, amplitude_max = sorted(amplitude_range[:2])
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
        if len(inside) > 1:
            log.warning(
                f"The amplitude sweep {sweep} contains the interaction points of both "
                f"states ({describe(inside)}): only the energy levels analysis is "
                "performed. Change the sweep to include only one of them."
            )
            return model | {"state2_qubit": None}
        if len(inside) == 1:
            closest_state = next(iter(inside))
        else:
            distances = {
                state: min(
                    min(abs(r - amplitude_min), abs(r - amplitude_max)) for r in roots
                )
                for state, roots in points.items()
            }
            closest_state = min(distances, key=distances.get)
            if len(distances) > 1 and np.isclose(*distances.values()):
                log.warning(
                    f"The amplitude sweep {sweep} contains no interaction point, and "
                    f"the closest ones are equidistant from it ({describe(points)}): "
                    "only the energy levels analysis is performed. Change the sweep "
                    "to include one of them."
                )
                return model | {"state2_qubit": None}

    # states are labelled |low, high>: in |02> the high qubit occupies level 2
    return model | {"state2_qubit": high_qubit if closest_state == "02" else low_qubit}


def interaction_models(
    calibration_platform: CalibrationPlatform,
    pairs: list[QubitPairId],
    native: Literal["CZ", "iSWAP"],
    amplitude_range: Range | None = None,
) -> dict[QubitPairId, dict]:
    """Energy models of the frequency ordered ``pairs``, shared by the chevrons.

    Returns the model of each pair, see :func:`two_qubit_interaction_model`, with
    the ``"amplitude_sweep"`` (minimum and maximum) it was evaluated against, or
    ``None`` when no ``amplitude_range`` is given. For CZ, the model also holds
    ``"state2_qubit"``, the qubit receiving the final RX pulse of the chevron
    sequence, i.e. occupying level 2 in the state interacting with ``|11>`` within
    ``amplitude_range``, see :func:`cz_interacting_state`. It is ``None`` when the
    interaction is ambiguous, and the pair is not to be acquired. With no
    ``amplitude_range``, the optimal operating point selects the state.

    If the model cannot be computed for a pair, e.g. because of missing
    calibration values, a warning is logged and the pair is left out, so that the
    other pairs are still analysed and acquired.
    """
    # start and stop of the sweep, stored with the data
    amplitude_sweep = None if amplitude_range is None else amplitude_range[:2]
    models = {}
    for pair in pairs:
        try:
            model = two_qubit_interaction_model(calibration_platform, pair, native)
            # for CZ we need to determine if |11> is either interacting with |02> or |20>
            # and define the pulse sequence accordingly. Determining theinteracting state is
            # done by `cz_interacting_state`
            # NOTE: for iSWAP there is only one transition allowed so there is not any analogous
            # function for this interaction
            if native == "CZ":
                model = cz_interacting_state(model, amplitude_range)
        except (ValueError, KeyError) as error:
            log.warning(
                f"Skipping acquisition for pair {pair}, its energy levels cannot be computed: "
                f"{str(error).rstrip('.')}."
            )
            continue
        models[pair] = model | {"amplitude_sweep": amplitude_sweep}
    return models


######################
##  iSWAP analysis  ##
######################


def iswap_resonances(model: dict) -> list[float]:
    """Flux amplitudes of the 01-10 interaction points.

    ``model`` is the energy model of :func:`two_qubit_interaction_model`. The high frequency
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
    # flux coefficients are in Hz, as the frequencies
    a, b, c = model["flux_coefficients"]
    # E_01 = E_10  <=>  f_high(x) = f01_low
    resonances = solve_quadratic(a, b, c + model["high_f01"] - model["low_f01"])
    if not resonances:
        raise ValueError(
            "No 01-10 interaction point found, while it must exist: check the "
            f"calibrated frequencies and flux coefficients of qubits "
            f"{model['low_qubit']} and {model['high_qubit']}."
        )
    return resonances


#########################
##  Analysis plotting  ##
#########################


def plot_two_qubits_state_energies(
    model: dict,
    native: Literal["iSWAP", "CZ"],
    gate_amplitude: float | None = None,
    amplitude_sweep: tuple[float, float] | None = None,
) -> go.Figure:
    """Plot the energies of the interacting states as a function of flux amplitude.

    ``model`` is the energy model of
    :func:`~.interaction_analysis.two_qubit_interaction_model`: only the high
    frequency qubit is flux pulsed. States are labelled as ``|low, high>``, with
    qubits ordered by frequency, and energies are shown as frequencies (E / h)
    in GHz: ``|01>`` and ``|10>`` for iSWAP, ``|11>``, ``|02>`` and ``|20>`` for CZ.

    The plot is centred on the sweet spot of the high frequency qubit and extends
    past the farthest interaction point by a 10% margin of its distance. The
    interaction points are shown grouped by the interacting states, and the one
    with the smallest amplitude is marked as the optimal operating point. If
    given, ``gate_amplitude`` is marked as well, e.g. to compare the fitted
    chevron amplitude with the suggested one, and ``amplitude_sweep`` (minimum
    and maximum swept amplitudes) is shaded, extending the plotted range to
    include it.
    """
    low_f01, high_f01 = model["low_f01"], model["high_f01"]
    a, b, _ = model["flux_coefficients"]

    def high_frequency(x):
        return high_f01 + np.polyval(model["flux_coefficients"], x)

    if native == "iSWAP":
        resonances = iswap_resonances(model)
        optimal = min(resonances, key=abs)
        # interaction points grouped by the pair of interacting states
        interactions = {"01-10": resonances}
        optimal_interaction = "01-10"

        def energy_01(x):
            return high_frequency(np.asarray(x))

        energy_func = energy_01

    else:
        resonances_dict = cz_resonances(model)
        resonances = [root for roots in resonances_dict.values() for root in roots]
        optimal_state, optimal = cz_optimal_operating_point(resonances_dict)
        # interaction points grouped by the state interacting with |11>
        interactions = {
            f"11-{state}": roots for state, roots in resonances_dict.items() if roots
        }
        optimal_interaction = f"11-{optimal_state}"

        def energy_11(x):
            return high_frequency(np.asarray(x)) + low_f01

        energy_func = energy_11

    sweet_spot = -b / (2 * a) if a != 0 else 0.0
    margin = 0.1  # adding a margin in the plot
    half_width = max(abs(r - sweet_spot) for r in resonances) * (1 + margin)
    amplitude_min, amplitude_max = sweet_spot - half_width, sweet_spot + half_width
    if amplitude_sweep is not None:
        # always show the whole swept region
        amplitude_min = min(amplitude_min, *amplitude_sweep)
        amplitude_max = max(amplitude_max, *amplitude_sweep)
    amplitudes = np.linspace(amplitude_min, amplitude_max, 501)

    if native == "iSWAP":
        energies = {
            "01": energy_func(amplitudes),
            "10": np.full_like(amplitudes, low_f01),
        }
    else:
        energies = {
            "11": energy_func(amplitudes),
            "02": 2 * high_frequency(amplitudes) + model["high_eta"],
            "20": np.full_like(amplitudes, 2 * low_f01 + model["low_eta"]),
        }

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
    for interaction, roots in interactions.items():
        states = "-".join(f"|{state}⟩" for state in interaction.split("-"))
        fig.add_trace(
            go.Scatter(
                x=roots,
                y=energy_func(roots) * scipy.constants.nano,
                mode="markers",
                marker={"size": 10, "symbol": "x"},
                name=f"{interaction} interaction points",
                hovertemplate=(
                    f"{states}<br>amplitude: %{{x:.4f}}<br>"
                    "E / h: %{y:.4f} GHz<extra></extra>"
                ),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[optimal],
            y=energy_func([optimal]) * scipy.constants.nano,
            mode="markers",
            marker={
                "size": 18,
                "symbol": "circle-open",
                "line": {"width": 3},
                "color": "black",
            },
            name=f"Optimal operating point ({optimal_interaction})",
            hovertemplate=(
                f"Optimal operating point, {optimal_interaction}<br>"
                "amplitude: %{x:.4f}<br>E / h: %{y:.4f} GHz<extra></extra>"
            ),
        )
    )
    # The swept region and the fitted amplitude are traces, rather than shapes,
    # so that they can be toggled from the legend. They live on a hidden y axis
    # spanning [0, 1], so that they cover the whole plot height whatever the
    # energies.
    fig.update_layout(yaxis2={"overlaying": "y", "range": [0, 1], "visible": False})
    if amplitude_sweep is not None:
        sweep_min, sweep_max = min(amplitude_sweep), max(amplitude_sweep)
        fig.add_trace(
            go.Scatter(
                x=[sweep_min, sweep_max, sweep_max, sweep_min, sweep_min],
                y=[0, 0, 1, 1, 0],
                yaxis="y2",
                mode="lines",
                fill="toself",
                fillcolor="rgba(128, 128, 128, 0.2)",
                # contour of the swept region
                line={"color": "dimgray", "width": 2},
                name="Swept amplitudes",
                hoveron="fills",
                hoverinfo="text",
                text=f"Swept amplitudes: [{sweep_min:.4f}, {sweep_max:.4f}]",
            )
        )
    if gate_amplitude is not None:
        fig.add_trace(
            go.Scatter(
                x=[gate_amplitude, gate_amplitude],
                y=[0, 1],
                yaxis="y2",
                mode="lines",
                line={"color": "purple", "dash": "dashdot"},
                name=f"Fitted {native} amplitude",
                hovertemplate=(
                    f"Fitted {native} amplitude: {gate_amplitude:.4f}<extra></extra>"
                ),
            )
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
        height=600,
    )
    return fig
