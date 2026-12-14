from typing import Literal

import numpy as np
import scipy.constants

from qibocal.auto.operation import QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.two_qubit_interaction.utils import order_pair
from qibocal.protocols.utils import Range, solve_quadratic

__all__ = [
    "cz_interaction",
    "cz_optimal_operating_point",
    "cz_resonances",
    "iswap_resonances",
    "two_qubit_interaction_model",
]


def two_qubit_interaction_model(
    calibration_platform: CalibrationPlatform,
    pair: QubitPairId,
    native: Literal["iSWAP", "CZ"],
) -> dict:
    """Energy model of the two qubit interaction of ``native``.

    Qubits are ordered by frequency, and only the high frequency qubit is
    assumed to be flux pulsed. Returns the calibration values describing the
    energies of the interacting states: the qubits, their frequencies and
    ``"detuning"`` in Hz, and the flux coefficients of the high frequency qubit
    in the GHz units of their fit. For CZ, the anharmonicities ``"low_eta"`` and
    ``"high_eta"`` [Hz] are included as well.
    """
    calibration = calibration_platform.calibration
    if calibration is None:
        raise ValueError("Calibration data not available.")
    # pairs may be stored in either order, independently of the frequency ordering
    if pair not in calibration.two_qubits and pair[::-1] not in calibration.two_qubits:
        raise ValueError(f"Qubit pair {pair} not found in the two-qubit system.")

    low_qubit, high_qubit = order_pair(pair, calibration_platform)
    low = calibration.single_qubits[low_qubit].qubit
    high = calibration.single_qubits[high_qubit].qubit

    high_freq = high.frequency_01
    low_freq = low.frequency_01

    if not (high_freq and low_freq):
        raise ValueError("Qubits must have frequency 01 defined.")

    if not high.flux_coefficients or len(high.flux_coefficients) != 3:
        raise ValueError(
            f"Qubit {high_qubit} must be flux tunable, with quadratic flux coefficients."
        )

    model = {
        "low_qubit": low_qubit,
        "high_qubit": high_qubit,
        "low_f01": low_freq,
        "high_f01": high_freq,
        "detuning": high_freq - low_freq,
        "flux_coefficients": list(high.flux_coefficients),
    }

    if native == "CZ":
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


def cz_optimal_operating_point(
    resonances: dict[str, list[float]],
) -> tuple[str, float]:
    """Interaction point with the smallest flux amplitude modulus."""
    points = [(state, root) for state, roots in resonances.items() for root in roots]
    return min(points, key=lambda point: abs(point[1]))


def cz_interaction(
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

    hybridization_state = (
        {0: low_qubit, 2: high_qubit}
        if closest_state == "02"
        else {0: high_qubit, 2: low_qubit}
    )
    state2_qubit = hybridization_state[2]

    return model | {
        "state2_qubit": "high" if state2_qubit == model["high_qubit"] else "low"
    }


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
