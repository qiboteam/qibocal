from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go

from qibocal import calibration, update
from qibocal.auto.operation import (
    Data,
    Parameters,
    QubitId,
    QubitPairId,
    Results,
)
from qibocal.protocols.utils import Range, table_dict, table_html


@dataclass
class ZZInteractionParameters(Parameters):
    """Parameters for ZZ-interaction experiments."""

    delay: Range
    """Delay time range in the sequence, as a
    :data:`~qibocal.protocols.utils.Range`. Applied twice."""

    @property
    def delay_range(self) -> Range:
        """Alias of :attr:`delay`, as ``(start, stop, step)``."""
        return self.delay


ZZIntType = np.dtype(
    [
        ("delay", np.float64),
        ("targ_prob", np.float64),
        ("targ_error", np.float64),
        ("spect_prob", np.float64),
        ("spect_error", np.float64),
    ]
)
"""Custom dtype for ZZ-Interaction routines."""


@dataclass
class ZZInteractionData(Data):
    """Data for ZZ-interaction experiments."""

    qubit_freqs: dict[QubitId, float] = field(default_factory=dict)
    """Qubit freqs for each qubit."""
    anharmonicity: dict[QubitId, float] = field(default_factory=dict)
    """Targets qubit anharmonicity."""

    @property
    def delays(self) -> npt.NDArray:
        """
        Return a list with the delay times without repetitions.
        """
        qubit = next(iter(self.data))
        return np.unique(self.data[qubit].delay)


@dataclass
class ZZInteractionResults(Results):
    """Container for ZZ-interaction experiments results."""

    zz: dict[QubitPairId, list[float]] = field(default_factory=dict)
    """Estimated ZZ coupling of a qubit pair."""
    coupling: dict[QubitPairId, list[float]] = field(default_factory=dict)
    """Estimated coupling strength of a qubit pair."""


def coupling_strength(
    omega1: float,
    omega2: float,
    anharmonicity1: float,
    anharmonicity2: float,
    zz: list[float],
) -> list[float]:
    """Compute the coupling strength from the ZZ, the detuning and the anharmonicities.

    The coupling ``g`` is computed by inverting

    .. math::

        \\zeta = 2 g^2 \\left(\\frac{1}{\\Delta - \\alpha_2}
        - \\frac{1}{\\Delta + \\alpha_1}\\right), \\qquad \\Delta = \\omega_1 - \\omega_2,

    where :math:`\\alpha_i` are the anharmonicities, and its error is propagated
    from the ZZ error.

    Args:
        omega1: Frequency of the first qubit [Hz].
        omega2: Frequency of the second qubit [Hz].
        anharmonicity1: Anharmonicity of the first qubit [Hz].
        anharmonicity2: Anharmonicity of the second qubit [Hz].
        zz: ZZ coupling and its error ``[zz, zz_error]`` [Hz].

    Returns:
        The coupling strength and its error ``[g, g_error]`` [Hz], both finite.

    Raises:
        ValueError: If the anharmonicities are not calibrated, an input is not
            finite, the coupling is undefined (detuning at a resonance, where
            the formula diverges or vanishes), or the coupling or its error is
            not finite (e.g. for a vanishing ZZ, where the error cannot be
            propagated).
    """
    if anharmonicity1 == 0 or anharmonicity2 == 0:
        raise ValueError(
            "Anharmonicities are not estimated: cannot compute coupling strength."
        )

    values = np.array(
        [omega1, omega2, anharmonicity1, anharmonicity2, *zz[:2]], dtype=float
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite input.")
    omega1, omega2, anharmonicity1, anharmonicity2, zz_value, zz_error = values

    # numpy floats: divisions by zero give inf/nan, checked below, instead of raising
    with np.errstate(divide="ignore", invalid="ignore"):
        detuning = omega1 - omega2
        term1 = 1 / (detuning - anharmonicity2)
        term2 = 1 / (detuning + anharmonicity1)
        denominator = term1 - term2
        if not np.isfinite(denominator) or np.isclose(term1, term2, atol=0.0):
            raise ValueError("Detuning at a resonance with the anharmonicities")

        # here we compute coupling as a frequency and do error propagation
        coupling = np.sqrt(np.abs(zz_value / (2 * denominator)))
        error = np.abs(zz_error) / (2 * np.sqrt(2 * np.abs(denominator * zz_value)))

    # the error of sqrt(|zz|) diverges at zz = 0, where it cannot be propagated
    if not np.isfinite(coupling) or not np.isfinite(error):
        raise ValueError("Coupling strength or its error is not finite.")

    return [float(coupling), float(error)]


def signal_plot(
    signal: npt.NDArray[ZZIntType],
    module: Callable,
    fit_params: list[float] | None = None,
    label: Literal["I", "X", ""] = "",
) -> tuple[list[go.Scatter], list[go.Scatter]]:
    """Plotting function for ZZ Interaction experiments."""

    target_scatters: list[go.Scatter] = []
    spectator_scatter: list[go.Scatter] = []

    delays = np.unique(signal.delay)

    signal_style = {"color": "red" if label == "I" else "blue"}

    target_scatters.append(
        go.Scatter(
            x=delays,
            y=signal.targ_prob,
            error_y={
                "type": "data",
                "array": signal.targ_error,
            },
            opacity=1,
            name="Data " + label,
            showlegend=True,
            legendgroup="Data" + label,
            mode="markers",
            marker=signal_style,
        )
    )

    spectator_scatter.append(
        go.Scatter(
            x=delays,
            y=signal.spect_prob,
            error_y={
                "type": "data",
                "array": signal.spect_error,
            },
            opacity=1,
            name="Data " + label,
            showlegend=False,
            legendgroup="Data" + label,
            mode="markers",
            marker=signal_style,
        )
    )

    if fit_params is not None:
        fit_delays = np.linspace(min(delays), max(delays), 500)
        target_scatters.append(
            go.Scatter(
                x=fit_delays,
                y=module(fit_delays, *fit_params),
                name=f"Fit {label}",
                mode="lines",
                line=signal_style,
            ),
        )

    return target_scatters, spectator_scatter


def create_report_table(target: QubitPairId, fit: ZZInteractionResults):
    """Create an HTML table summarizing ZZ-interaction fit results for a qubit pair."""

    labels = []
    values = []
    targ, spect = target
    if target in fit.zz:
        labels.append(f"ZZ with {spect} [Hz]")
        values.append(fit.zz[target])
    if target in fit.coupling:
        labels.append(f"Coupling with {spect} [Hz]")
        values.append(fit.coupling[target])

    # just fine to check labels because they are added only if the corresponding values exist
    if labels:
        fitting_report = table_html(
            table_dict(
                [targ] * len(labels),
                labels,
                values,
                display_error=True,
            ),
        )
        return fitting_report

    return ""


def zz_update(
    results: ZZInteractionResults,
    platform: calibration.CalibrationPlatform,
    target: QubitPairId,
) -> None:
    """Update the platform calibration with the results of the Ramsey ZZ experiment."""
    if target in results.coupling:
        update.pair_coupling(results.coupling[target], platform, target)
