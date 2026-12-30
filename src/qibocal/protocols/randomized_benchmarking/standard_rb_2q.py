from dataclasses import dataclass

import plotly.graph_objects as go

from qibocal.auto.operation import Protocol, QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import canonical
from qibocal.protocols.randomized_benchmarking.standard_rb import (
    StandardRBParameters,
    survival_figure,
)

from ...calibration.calibration import TwoQubitCalibration
from ..utils import table_dict, table_html
from .utils import (
    RB2QData,
    StandardRBResult,
    fit,
    twoq_rb_acquisition,
)

__all__ = ["StandardRB2QParameters", "standard_rb_2q"]


FILE_CLIFFORDS = "2qubitCliffs.json"
FILE_INV = "2qubitCliffsInv.npz"


@dataclass
class StandardRB2QParameters(StandardRBParameters):
    """Parameters for the standard 2q randomized benchmarking protocol."""

    file: str = FILE_CLIFFORDS
    """File with the cliffords to be used."""
    file_inv: str = FILE_INV
    """File with the cliffords to be used in an inverted dict."""


def _acquisition(
    params: StandardRB2QParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> RB2QData:
    """Data acquisition for two qubit Standard Randomized Benchmarking."""

    return twoq_rb_acquisition(params, platform, targets)


def _fit(data: RB2QData) -> StandardRBResult:
    return fit(data, single_qubit=False)


def metadata_table(data: RB2QData, target: QubitPairId) -> str:
    """Table with the acquisition parameters of a two qubit RB experiment."""
    return table_html(
        table_dict(
            str(target),
            ["niter", "nshots"],
            [data.niter, data.nshots],
        )
    )


def _plot(
    data: RB2QData, fit: StandardRBResult | None, target: QubitPairId
) -> tuple[list[go.Figure], str]:
    """Survival probability figure and two qubit Clifford fidelity table."""
    fig = survival_figure(data, fit, target, single_qubit=False)
    if fit is None:
        return [fig], ""

    fitting_report = table_html(
        table_dict(
            str(target),
            ["F_Cl"],
            [(fit.fidelity[target], fit.fidelity_uncertainty[target])],
            display_error=True,
        )
    )
    return [fig], metadata_table(data, target) + fitting_report


def _update(
    results: StandardRBResult, platform: CalibrationPlatform, target: QubitPairId
):
    """Write rb fidelity in calibration."""
    pair = canonical(target)
    if pair not in platform.calibration.two_qubits:
        platform.calibration.two_qubits[pair] = TwoQubitCalibration()

    platform.calibration.two_qubits[pair].rb_fidelity = (
        results.fidelity[target],
        results.fidelity_uncertainty[target],
    )


standard_rb_2q = Protocol(_acquisition, _fit, _plot, _update)
