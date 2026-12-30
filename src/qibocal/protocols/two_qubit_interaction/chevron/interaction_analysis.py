from typing import Literal

import numpy as np
import plotly.graph_objects as go
import scipy.constants

from qibocal.auto.operation import QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.two_qubit_interaction.utils import order_pair
from qibocal.protocols.utils import Range

__all__ = []


def real_roots(a: float, b: float, c: float) -> list[float]:
    """Real roots of ``a x^2 + b x + c = 0``, in no particular order.

    The roots are only plotted: complex ones, i.e. no interaction point, are
    dropped.
    """
    roots = np.roots([a, b, c])
    return roots[np.isreal(roots)].tolist()


def two_qubit_interaction_model(
    calibration_platform: CalibrationPlatform,
    pair: QubitPairId,
    native: Literal["iSWAP", "CZ"],
    flux_channel: str,
) -> dict:
    """Energy model of the two qubit interaction of ``native``.

    Qubits are ordered by frequency, and only one of them, ``"fluxed"``, is flux
    pulsed: the ``"low"`` frequency one if ``flux_channel`` is its flux channel, else
    the ``"high"`` frequency one. Returns the calibration values describing the
    energies of the interacting states: the qubits, their frequencies in Hz,
    and the flux coefficients of the fluxed qubit,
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

    low_fluxed = flux_channel == calibration_platform.qubits[low_qubit].flux
    fluxed_qubit = low_qubit if low_fluxed else high_qubit
    flux_coefficients = calibration.single_qubits[fluxed_qubit].qubit.flux_coefficients
    if not flux_coefficients or len(flux_coefficients) != 3:
        raise ValueError(
            f"Qubit {fluxed_qubit} must be flux tunable, with quadratic flux coefficients."
        )

    model = {
        "low_qubit": low_qubit,
        "high_qubit": high_qubit,
        "low_f01": low_freq,
        "high_f01": high_freq,
        "fluxed": "low" if low_fluxed else "high",
        "flux_coefficients": list(flux_coefficients),
    }

    if native == "CZ":
        high_eta, low_eta = high.anharmonicity, low.anharmonicity
        if np.any(np.isclose([high_eta, low_eta], 0)):
            raise ValueError(
                "Qubits must have frequency 0-1 and frequency 1-2 defined."
            )
        model |= {"high_eta": high.anharmonicity, "low_eta": low.anharmonicity}

    return model


def _fluxed_and_static(model: dict) -> tuple[str, str]:
    """Which of the ``"low"`` and ``"high"`` frequency qubits is fluxed, and which not."""
    return ("low", "high") if model["fluxed"] == "low" else ("high", "low")


###################
##  CZ analysis  ##
###################


def cz_resonances(model: dict) -> dict[str, list[float]]:
    """Flux amplitudes of the 11-02 and 11-20 resonances.

    ``model`` is the energy model of :func:`two_qubit_interaction_model`.
    With all frequencies in Hz, the energies are

        E_11 = f_low + f_high
        E_02 = 2 f_high + eta_high
        E_20 = 2 f_low + eta_low

    where the frequency of the fluxed qubit follows ``f(x) = f01 + a x^2 + b x + c``,
    and the other one stays at its ``f01``. Both resonance conditions reduce to a
    quadratic in ``x``.

    Physically ``|11>`` always meets ``|20>`` if the high frequency qubit is fluxed,
    since it starts above it and the qubit is fluxed down, while ``|11>`` and ``|02>``
    may not cross.
    Either list is empty when no solution is found, e.g. with stale calibration
    values: the energy levels are still plotted.
    """
    # flux coefficients are in Hz, as the frequencies
    a, b, c = model["flux_coefficients"]
    offset = c + model[f"{model['fluxed']}_f01"]

    # If Omega(high)_12 < Omega(low)_01, the 11 and 02 levels never cross
    # as the high frequency qubit is fluxed, and the 11-20 crossing is the only one.
    # In fact, since Omega(20) = 2 * Omega(low)_01 + anharm(low)
    # and Omega(11) = Omega(low)_01 + Omega(high)_01, but
    # Omega(high)_12 < Omega(low)_01 so for transmons (negative anharmonicity),
    # then is also true that
    # Omega(high)_01 > Omega(low)_01 + anharm(low).
    # Fluxing down the low frequency qubit instead reaches the 11-02 crossing.

    # frequency of the fluxed qubit at which |11> meets each state
    if model["fluxed"] == "high":
        f_02 = model["low_f01"] - model["high_eta"]
        f_20 = model["low_f01"] + model["low_eta"]
    else:
        f_02 = model["high_f01"] + model["high_eta"]
        f_20 = model["high_f01"] - model["low_eta"]
    return {
        "02": real_roots(a, b, offset - f_02),
        "20": real_roots(a, b, offset - f_20),
    }


def interaction_models(
    calibration_platform: CalibrationPlatform,
    flux_channels: dict[QubitPairId, str],
    native: Literal["CZ", "iSWAP"],
    amplitude_range: Range | None = None,
    strict: bool = False,
) -> dict[QubitPairId, dict]:
    """Energy models of the pairs in ``flux_channels``, for the report.

    Returns the model of each pair, see :func:`two_qubit_interaction_model`, with
    the ``"amplitude_sweep"`` (minimum and maximum) to shade in the plot, or
    ``None`` when no ``amplitude_range`` is given. The models do not enter the
    acquisition nor the fit.

    If the model cannot be computed for a pair, e.g. because of missing
    calibration values, the error is raised when ``strict``, e.g. when the energy
    levels analysis is the only output. Otherwise a warning is logged and the pair
    is left out: its chevron is still acquired, without the energy levels plot.
    """
    # start and stop of the sweep, stored with the data
    amplitude_sweep = None if amplitude_range is None else amplitude_range[:2]
    models = {}
    for pair, channel in flux_channels.items():
        try:
            model = two_qubit_interaction_model(
                calibration_platform, pair, native, channel
            )
        except (ValueError, KeyError) as error:
            message = (
                f"Energy levels of pair {pair} cannot be computed: "
                f"{str(error).rstrip('.')}."
            )
            if strict:
                raise ValueError(message) from error
            log.warning(f"{message} Its energy levels analysis is not shown.")
            continue
        models[pair] = model | {"amplitude_sweep": amplitude_sweep}
    return models


DEFAULT_AMPLITUDE_HALF_WIDTH = 1.0
"""Plotted flux amplitudes around the sweet spot, without any other reference."""


######################
##  iSWAP analysis  ##
######################


def iswap_resonances(model: dict) -> list[float]:
    """Flux amplitudes of the 01-10 interaction points.

    ``model`` is the energy model of :func:`two_qubit_interaction_model`. The fluxed
    qubit follows ``f(x) = f01 + a x^2 + b x + c``, with all frequencies in Hz, so that
    the resonance condition, ``f(x)`` equal to the frequency of the other qubit, is the
    intersection of the parabola with a horizontal line. If the high frequency qubit is
    fluxed down, moving away from its sweet spot, there are physically two interaction
    points, symmetric around the sweet spot. The list is empty when no solution is
    found, e.g. if the low frequency qubit is fluxed down, or with stale calibration
    values: the energy levels are still plotted.
    """
    # flux coefficients are in Hz, as the frequencies
    a, b, c = model["flux_coefficients"]
    fluxed, static = _fluxed_and_static(model)
    # E_01 = E_10  <=>  f(x) = f01 of the other qubit
    return real_roots(a, b, c + model[f"{fluxed}_f01"] - model[f"{static}_f01"])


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
    :func:`~.interaction_analysis.two_qubit_interaction_model`: only one of the qubits
    is flux pulsed. States are labelled as ``|low, high>``, with
    qubits ordered by frequency, and energies are shown as frequencies (E / h)
    in GHz: ``|01>`` and ``|10>`` for iSWAP, ``|11>``, ``|02>`` and ``|20>`` for CZ.

    The plot is centred on the sweet spot of the fluxed qubit and extends
    past the farthest interaction point by a 10% margin of its distance. The
    interaction points are shown grouped by the interacting states. Without
    interaction points, e.g. with stale calibration values, the energies are still
    plotted, over the swept and fitted amplitudes or else over
    ``DEFAULT_AMPLITUDE_HALF_WIDTH``, and the title reports it. If
    given, ``gate_amplitude`` is marked as well, e.g. to compare the fitted
    chevron amplitude with the interaction points, and ``amplitude_sweep`` (minimum
    and maximum swept amplitudes) is shaded, extending the plotted range to
    include it.
    """
    a, b, _ = model["flux_coefficients"]
    fluxed, static = _fluxed_and_static(model)

    def frequencies(x) -> tuple[np.ndarray, np.ndarray]:
        """Frequencies of the low and of the high frequency qubit."""
        x = np.asarray(x, dtype=float)
        frequency = {
            fluxed: model[f"{fluxed}_f01"] + np.polyval(model["flux_coefficients"], x),
            static: np.full_like(x, model[f"{static}_f01"]),
        }
        return frequency["low"], frequency["high"]

    if native == "iSWAP":
        resonances = iswap_resonances(model)
        # interaction points grouped by the pair of interacting states
        interactions = {"01-10": resonances} if resonances else {}

        def state_energies(x):
            low, high = frequencies(x)
            return {"01": high, "10": low}

    else:
        resonances_dict = cz_resonances(model)
        resonances = [root for roots in resonances_dict.values() for root in roots]
        # interaction points grouped by the state interacting with |11>
        interactions = {
            f"11-{state}": roots for state, roots in resonances_dict.items() if roots
        }

        def state_energies(x):
            low, high = frequencies(x)
            return {
                "11": low + high,
                "02": 2 * high + model["high_eta"],
                "20": 2 * low + model["low_eta"],
            }

    sweet_spot = -b / (2 * a) if a != 0 else 0.0
    margin = 0.1  # adding a margin in the plot
    # without interaction points, the swept and fitted amplitudes set the range
    extremes = resonances or [
        x
        for x in [*(amplitude_sweep or []), gate_amplitude]
        if x is not None and x != sweet_spot
    ]
    half_width = (
        max(abs(x - sweet_spot) for x in extremes) * (1 + margin)
        if extremes
        else DEFAULT_AMPLITUDE_HALF_WIDTH
    )
    amplitude_min, amplitude_max = sweet_spot - half_width, sweet_spot + half_width
    if amplitude_sweep is not None:
        # always show the whole swept region
        amplitude_min = min(amplitude_min, *amplitude_sweep)
        amplitude_max = max(amplitude_max, *amplitude_sweep)
    amplitudes = np.linspace(amplitude_min, amplitude_max, 501)

    fig = go.Figure()
    for state, energy in state_energies(amplitudes).items():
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
        # both states have the same energy there
        energy = state_energies(roots)[interaction.split("-")[0]]
        fig.add_trace(
            go.Scatter(
                x=roots,
                y=energy * scipy.constants.nano,
                mode="markers",
                marker={"size": 10, "symbol": "x"},
                name=f"{interaction} interaction points",
                hovertemplate=(
                    f"{states}<br>amplitude: %{{x:.4f}}<br>"
                    "E / h: %{y:.4f} GHz<extra></extra>"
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
            + ("" if interactions else ": no interaction point found")
        ),
        xaxis_title=f"Flux pulse amplitude on qubit {model[f'{fluxed}_qubit']} [a.u.]",
        yaxis_title="Energy / h [GHz]",
        showlegend=True,
        height=600,
    )
    return fig
