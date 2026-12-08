"""JAZZ (Joint Amplification of ZZ) versus coupler DC flux offset.

A single echoed Ramsey sequence on the target qubit, with a simultaneous
:math:`\\pi` pulse on both qubits at the echo::

    target:  RX90 -- w -- RX  -- w -- RY90 -- MZ
    control:      -- w -- RX  --
    coupler: DC offset held for the whole sequence

The control qubit spends the first half-wait in :math:`|0\\rangle` and the second
in :math:`|1\\rangle`, while the target is flipped. Any unconditional target
detuning (drive miscalibration, coupler-induced shifts) is echoed away, whereas
the conditional ZZ phases of the two halves add up: the target accumulates
:math:`2\\pi\\zeta w` per half-wait :math:`w`.
Finally, an :math:`R_Y(\\pi/2)` rotation is applied and :math:`\\zeta` is extracted from the
fringe frequency of the target population.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
import scipy.constants as const
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    Parameter,
    PulseLike,
    PulseSequence,
    Sweeper,
)

from qibocal import update
from qibocal.auto.operation import Protocol, QubitPairId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.calibration.calibration import CouplerCalibration
from qibocal.config import log
from qibocal.protocols.utils import (
    RangeLike,
    table_dict,
    table_html,
    to_range,
)
from qibocal.protocols.zz_interaction.jazz import (
    jazz_fitting_process,
    jazz_sequence,
)
from qibocal.protocols.zz_interaction.utils import (
    ZZInteractionData,
    ZZInteractionParameters,
)

__all__ = ["coupler_jazz"]


@dataclass
class CouplerJAZZParameters(ZZInteractionParameters):
    """Coupler JAZZ inputs.

    ``delay`` specifies each echo half-wait in ns, not their sum.
    """

    coupler_offset: RangeLike
    """Coupler flux DC offset sweep, as a :data:`~qibocal.protocols.utils.RangeLike`.

    Relative variants (e.g. ``center``) are centered on the current coupler offset.
    """
    fast_evaluation: bool = True
    """Whether to estimate ZZ with only the Quinn-Fernandes frequency estimator
    (:func:`~qibocal.protocols.utils.quinn_fernandes_algorithm`), skipping the curve fit.

    If ``False``, a full fit with :func:`scipy.optimize.curve_fit` is performed instead.

    Use ``True`` for first (coarse) scans. ZZ can vary strongly with the coupler frequency,
    so the oscillations may be undersampled, and a full fit then becomes unreliable.
    """
    loss_weight: float = 0.5
    """Weight of the normalized oscillation frequency in the nulling point loss.

    See ``find_nulling_point``.
    """


CouplerZZType = np.dtype(
    [
        ("delay", np.float64),
        ("offset", np.float64),
        ("prob", np.float64),
        ("error", np.float64),
        ("prob_spectator", np.float64),
        ("error_spectator", np.float64),
    ]
)


@dataclass
class CouplerJAZZData(ZZInteractionData):
    """JAZZ target probabilities and acquisition DC offsets."""

    data: dict[QubitPairId, npt.NDArray[CouplerZZType]] = field(default_factory=dict)
    """Raw data acquired."""
    fast_evaluation: bool = True
    """Whether fast evaluation was used, as configured by
    :attr:`CouplerJAZZParameters.fast_evaluation`.
    """
    loss_weight: float = 0.5
    """Weight of the normalized oscillation frequency in the nulling point loss, as
    configured by :attr:`CouplerJAZZParameters.loss_weight`.
    """

    def pair_offsets(self, pair: QubitPairId) -> npt.NDArray:
        return np.unique(self.data[pair]["offset"])

    def return_data_per_offset(
        self, pair: QubitPairId, bias: float
    ) -> npt.NDArray[CouplerZZType]:
        return self.data[pair][np.array(self.data[pair])["offset"] == bias]


@dataclass
class CouplerJAZZResults(Results):
    """ZZ estimates, fitted parameters and the absolute nulling-point bias."""

    zz: dict[QubitPairId, list[list[float]]] = field(default_factory=dict)
    """ZZ estimates for each qubit pair [Hz]."""
    nulling_point: dict[QubitPairId, list[float]] = field(default_factory=dict)
    """Absolute minimum-loss (nulling) bias; omitted when all fits for the pair failed."""
    fitting_params: dict[QubitPairId, dict[float, list[float]]] = field(
        default_factory=dict
    )
    """Fitting parameters for each qubit pair."""


def _acquisition(
    params: CouplerJAZZParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> CouplerJAZZData:
    """Run the JAZZ echo while sweeping the coupler DC offset and the delay."""

    complete_sequence = PulseSequence()

    delay_pulse = Delay(duration=params.delay_range[0])

    updates: dict = {}
    target_ro_pulses: dict[QubitPairId, PulseLike] = {}
    spectator_ro_pulses: dict[QubitPairId, PulseLike] = {}
    offset_parsweepers: dict[QubitPairId, Sweeper] = {}
    for pair in targets:
        target, spectator = pair

        # target qubit readout
        target_natives = platform.natives.single_qubit[target]
        target_ro_channel, target_ro_pulse = target_natives.MZ()[0]

        # spectator qubit readout
        spectator_natives = platform.natives.single_qubit[spectator]
        spectator_ro_channel, spectator_ro_pulse = spectator_natives.MZ()[0]

        acquisition_seq = PulseSequence(
            [
                (target_ro_channel, target_ro_pulse),
                (spectator_ro_channel, spectator_ro_pulse),
            ]
        )
        target_ro_pulses[pair] = target_ro_pulse
        spectator_ro_pulses[pair] = spectator_ro_pulse

        jazz_seq = jazz_sequence(
            calibration_platform=platform,
            target=target,
            spectator=spectator,
            delay_pulse=delay_pulse,
        )

        coupler_id = platform.calibration.two_qubits[pair].coupler
        if coupler_id is None:
            raise ValueError("Coupler ID should not be None")

        coupler_channel = platform.couplers[coupler_id].flux
        assert coupler_channel is not None, "Coupler channel should not be None"
        current_offset = platform.config(coupler_channel).offset

        # resetting the coupler offset to 0 before the sweep
        updates |= {coupler_channel: {"offset": 0.0}}

        complete_sequence += jazz_seq | acquisition_seq

        offset_parsweepers[pair] = Sweeper(
            parameter=Parameter.offset,
            range=to_range(params.coupler_offset, center=current_offset),
            channels=[coupler_channel],
        )

    data = CouplerJAZZData(
        fast_evaluation=params.fast_evaluation,
        loss_weight=params.loss_weight,
    )

    duration_sweeper = Sweeper(
        parameter=Parameter.duration,
        range=params.delay_range,
        pulses=[delay_pulse],
    )
    acquired = platform.execute(
        [complete_sequence],
        [list(offset_parsweepers.values()), [duration_sweeper]],
        updates=[updates],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
    )

    # offset is the outer sweep: flattening varies delays fastest.
    delay_values = np.array(duration_sweeper.values)
    for pair in targets:
        off_values = np.array(offset_parsweepers[pair].values)
        t_ro_pulse = target_ro_pulses[pair]
        s_ro_pulse = spectator_ro_pulses[pair]

        t_probs = np.asarray(acquired[t_ro_pulse.id])
        t_error = np.sqrt(t_probs * (1 - t_probs) / params.nshots)

        s_probs = np.asarray(acquired[s_ro_pulse.id])
        s_error = np.sqrt(s_probs * (1 - s_probs) / params.nshots)

        # Store absolute bias here; fitting and updates must not add DC again.
        data.register_qubit(
            CouplerZZType,
            pair,
            {
                "delay": np.tile(delay_values, len(off_values)),
                "offset": np.repeat(off_values, len(delay_values)),
                "prob": t_probs.ravel(),
                "error": t_error.ravel(),
                "prob_spectator": s_probs.ravel(),
                "error_spectator": s_error.ravel(),
            },
        )

    return data


def find_nulling_point(
    popts_dict: dict[float, list[float]], offsets: npt.NDArray, weight: float
) -> np.intp:
    """Return the index of the offset with the lowest nulling loss.

    The fitted parameter vector for each offset is taken from ``popts_dict``.
    The loss combines the min-max-normalized third parameter with a term that
    favors a second parameter near zero and a first parameter near 0.5:

    ``weight * normalized_third + (1 - weight) * 0.5 * (second + abs(first - 0.5))``

    If the third parameter is constant across the offsets, its normalized
    values are treated as zero. The returned index corresponds to the order
    of ``offsets`` and can be used to select the chosen offset.

    Args:
        popts_dict: Mapping from each offset to its fitted parameter vector.
            Vectors must contain at least three values.
        offsets: Offset values to evaluate, in the desired selection order;
            each must be present in ``popts_dict``.
        weight: Relative contribution of the normalized third-parameter term
            to the loss.

    Returns:
        The integer index of the offset with the minimum loss.
    """
    popts = np.asarray([popts_dict[off] for off in offsets], dtype=float)
    third_param = popts[:, 2]
    third_param_range = np.ptp(third_param)
    scaled_third_param = (
        (third_param - np.min(third_param)) / third_param_range
        if third_param_range
        else np.zeros_like(third_param)
    )
    loss_func = weight * scaled_third_param + (1 - weight) * 0.5 * (
        popts[:, 1] + np.abs(popts[:, 0] - 0.5)
    )
    return np.argmin(loss_func)


def _fit(data: CouplerJAZZData) -> CouplerJAZZResults:
    """Convert the echoed fringe frequency to ZZ and bracket its minimum."""

    zz_strengths: dict[QubitPairId, list[list[float]]] = {}
    fitting_params: dict[QubitPairId, dict[float, list[float]]] = {}
    nulling_point: dict[QubitPairId, list[float]] = {}
    for pair in data.pairs:
        pair_offsets = data.pair_offsets(pair)
        for off in pair_offsets:
            offset_data = data.return_data_per_offset(pair, off)
            try:
                popt, zz_estimated = jazz_fitting_process(
                    probs=offset_data["prob"],
                    delays=data.delays,
                    err=offset_data["error"],
                    fast_evaluation=data.fast_evaluation,
                )

            except (RuntimeError, ValueError) as e:
                log.warning(f"JAZZ fit for pair {pair} at offset {off}: {e}.")
                continue

            zz_strengths.setdefault(pair, []).append([float(off), zz_estimated[0]])
            fitting_params.setdefault(pair, {})[float(off)] = popt

        if pair in zz_strengths:
            loss_min_idx = find_nulling_point(
                fitting_params[pair], pair_offsets, weight=data.loss_weight
            )
            nulling_point[pair] = zz_strengths[pair][loss_min_idx]

    return CouplerJAZZResults(
        zz=zz_strengths,
        nulling_point=nulling_point,
        fitting_params=fitting_params,
    )


def _plot(
    data: CouplerJAZZData,
    target: QubitPairId,
    fit: CouplerJAZZResults | None = None,
):
    """Report target/control fringes above the estimated ZZ coupling."""
    pair_data = data[target]
    offsets = data.pair_offsets(target)
    delays = data.delays
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{"colspan": 2}, None]],
        subplot_titles=("Target qubit", "Control qubit", "Estimated ZZ"),
    )
    for col, probability_field in enumerate(("prob", "prob_spectator"), start=1):
        probabilities = pair_data[probability_field].reshape(len(offsets), len(delays))
        fig.add_trace(
            go.Heatmap(
                x=offsets,
                y=delays,
                z=probabilities.T,
                coloraxis="coloraxis",
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text="Coupler Offset [a.u.]", row=1, col=col)
        fig.update_yaxes(title_text="Time [ns]", row=1, col=col)
    fitting_report = ""

    if fit is not None:
        if target in fit.nulling_point:
            null_bias, null_interaction = fit.nulling_point[target]
            fig.add_vline(
                x=null_bias,
                line={"color": "red", "dash": "dash", "width": 2},
                row=1,
                col=1,
            )

            fitting_report = table_html(
                table_dict(
                    str(target),
                    [
                        "Coupler nulling point [a.u.]",
                        "Coupler minimum Interaction [kHz]",
                    ],
                    [null_bias, null_interaction * const.milli],
                )
            )

        if target in fit.zz:
            zz_fit = np.asarray(fit.zz[target])
            fig.add_trace(
                go.Scatter(
                    x=zz_fit[:, 0],
                    y=zz_fit[:, 1] * const.milli,
                    mode="lines+markers",
                    name="ZZ",
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

    fig.update_xaxes(title_text="Coupler pulse offset [a.u.]", row=2, col=1)
    fig.update_yaxes(title_text="ZZ coupling [kHz]", row=2, col=1)
    fig.update_layout(
        height=800,
        coloraxis={
            "colorscale": "inferno",
            "cmin": 0,
            "cmax": 1,
            "colorbar": {
                "title": {"text": "Excited State Probability", "side": "right"},
                "len": 0.4,
                "y": 1,
                "yanchor": "top",
            },
        },
        showlegend=True,
    )

    return [fig], fitting_report


def _update(
    results: CouplerJAZZResults, platform: CalibrationPlatform, target: QubitPairId
) -> None:
    """Set the coupler flux offset and idle bias to the nulling point.

    The bias is absolute, so repeated updates never accumulate the DC offset.
    The residual ZZ at the nulling point is stored as the pair coupling.
    Pairs without a nulling point, e.g. because all fits failed, are skipped.
    """
    assert platform.calibration is not None

    # skip pairs whose fits all failed
    if target not in results.nulling_point:
        log.warning(f"No nulling point found for pair {target}: skipping update.")
        return

    # coupler of the pair
    coupler_id = platform.calibration.two_qubits[target].coupler
    if coupler_id is None:
        raise ValueError("Coupler ID should not be None.")
    # coupler flux channel
    coupler_channel = platform.couplers[coupler_id].flux
    assert coupler_channel is not None, "Coupler channel should not be None"

    nulling_bias, nulling_coupling = results.nulling_point[target]

    # bias the coupler at the nulling point
    platform.update({f"configs.{coupler_channel}.offset": nulling_bias})
    platform.calibration.couplers.setdefault(
        coupler_id, CouplerCalibration()
    ).idle_bias = nulling_bias

    # store the residual ZZ as the pair coupling
    update.pair_coupling([nulling_coupling, 0.0], platform, target)


coupler_jazz = Protocol(_acquisition, _fit, _plot, _update, two_qubit_gates=True)
"""Coupler JAZZ nulling-point calibration."""
