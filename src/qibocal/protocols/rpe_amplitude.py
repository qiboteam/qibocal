"""Robust Phase Estimation (RPE) of the RX90 rotation angle.

Calibrates the amplitude of the native ``RX90`` pulse using the robust phase
estimation scheme of Kimmel, Low and Yoder, PRA 92, 062315 (2015),
arXiv:1502.02677.

For each depth ``N = 2**j`` (``j = 0..max_generation``) two experiments are run:

* *cos* experiment: ``RX90^N`` then measure, giving ``1 - 2 P1 = cos(N theta)``;
* *sin* experiment: ``RX90^(N+1)`` then measure, giving
  ``2 P1 - 1 = sin(N theta + (theta - pi/2))``.

The extra pulse in the sin experiment acts as the ``Y`` measurement. Its own
error gives an offset that is the same for every ``N``, so it biases the final
angle by only ``O(delta theta / N_max)``. This is the robustness of RPE.

``phi_N = atan2(s_N, c_N)`` estimates ``N theta mod 2 pi``. Each generation removes
the ``2 pi`` ambiguity using the previous estimate. Precision then improves
as ``1 / N_max`` (Heisenberg-like scaling) instead of ``1 / sqrt(N_max)``.

Qblox notes
-----------
* Repeating a pulse costs only one waveform slot, since qibolab deduplicates
  waveforms, but every repetition costs Q1ASM instructions. Qibolab estimates about
  1.6 lines per pulse and sums them over every module in a sequence against a
  16384-line QCM budget. A single sequence that does not fit raises an error, so
  ``max_generation`` is checked against that budget before execution.
* All ``2 (max_generation + 1)`` sequences go to ``platform.execute`` in one call.
  Qibolab's Qblox driver splits them into batches that fit in memory.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import AcquisitionType, AveragingMode, PulseSequence, Readout

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.config import log
from qibocal.protocols.utils import (
    COLORBAND,
    COLORBAND_LINE,
    table_dict,
    table_html,
)

__all__ = ["rpe_amplitude"]

TARGET_ANGLE = np.pi / 2
"""Ideal rotation angle of the RX90 native."""

CONSISTENCY_THRESHOLD = np.pi / 2
"""Largest allowed ``|wrap(N_j theta_{j-1} - phi_j)|`` for a generation to count as
consistent. Past this, the 2 pi unwrapping of that generation cannot be trusted,
and it is excluded from the final estimate (Kimmel et al., Sec. III)."""

QBLOX_LINES_PER_PULSE = 1.6
QBLOX_BASE_LINES = 50
QBLOX_QCM_INSTRUCTION_MEMORY = 2**14
"""Mirrors ``qibolab._core.instruments.qblox.batching`` / ``limits`` (qibolab
commit 60416dbc). Copied here so that the protocol does not import the optional
``qblox_instruments`` dependency."""


def rpe_sequence(
    platform: CalibrationPlatform,
    qubit: QubitId,
    npulses: int,
    delta_amplitude: float,
) -> PulseSequence:
    """``npulses`` back-to-back RX90 pulses followed by a measurement."""
    natives = platform.natives.single_qubit[qubit]
    qd_channel, qd_pulse = natives.ensure("RX90")[0]
    pulse = update.replace(qd_pulse, amplitude=qd_pulse.amplitude + delta_amplitude)
    sequence = PulseSequence()
    sequence.extend([(qd_channel, pulse)] * npulses)
    sequence |= natives.MZ()
    return sequence


@dataclass
class RPEAmplitudeParameters(Parameters):
    """RPE amplitude runcard inputs."""

    max_generation: int
    """Largest generation ``K``: depths ``N = 1, 2, 4, ..., 2**K`` are measured."""
    delta_amplitude: float = 0
    """Amplitude detuning added to the RX90 pulse (useful for testing)."""

    def __post_init__(self):
        if not isinstance(self.max_generation, int) or isinstance(
            self.max_generation, bool
        ):
            raise TypeError(
                f"max_generation must be int, got {type(self.max_generation).__name__}"
            )
        if self.max_generation < 0:
            raise ValueError("max_generation must be non-negative.")


@dataclass
class RPEAmplitudeResults(Results):
    """RPE amplitude outputs."""

    amplitude: dict[QubitId, list[float]]
    """Corrected RX90 amplitude ``[value, error]``."""
    delta_amplitude: dict[QubitId, list[float]]
    """Corrected minus original amplitude."""
    delta_amplitude_detuned: dict[QubitId, list[float]]
    """Corrected minus played (detuned) amplitude."""
    angle: dict[QubitId, list[float]]
    """Estimated rotation angle of the played pulse ``[value, error]`` [rad]."""
    angle_estimates: dict[QubitId, list[float]]
    """Angle estimate after each generation [rad]."""
    angle_errors: dict[QubitId, list[float]]
    """Shot-noise error of each generation's estimate [rad]."""
    last_generation: dict[QubitId, int]
    """Last generation passing the consistency check, used for the final value."""


RPEType = np.dtype(
    [
        ("depth", np.int64),
        ("prob_cos", np.float64),
        ("error_cos", np.float64),
        ("prob_sin", np.float64),
        ("error_sin", np.float64),
    ]
)
"""Per-depth excited-state probabilities for cos and sin experiments."""


@dataclass
class RPEAmplitudeData(Data):
    """RPE amplitude acquisition outputs."""

    delta_amplitude: float
    """Amplitude detuning."""
    pulse_amplitudes: dict[QubitId, float]
    """Original RX90 amplitudes."""
    data: dict[QubitId, npt.NDArray[RPEType]] = field(default_factory=dict)
    """Raw data acquired."""


def estimated_qblox_lines(ntargets: int, max_depth: int) -> int:
    """Qibolab's instruction estimate for the deepest (sin) sequence."""
    # drive pulses on all targets, plus one readout per target
    return QBLOX_BASE_LINES + math.ceil(
        QBLOX_LINES_PER_PULSE * ntargets * (max_depth + 1 + 1)
    )


def _acquisition(
    params: RPEAmplitudeParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> RPEAmplitudeData:
    """Acquire cos and sin RPE experiments for depths ``2**j``."""
    depths = [2**j for j in range(params.max_generation + 1)]

    lines = estimated_qblox_lines(len(targets), depths[-1])
    if lines > QBLOX_QCM_INSTRUCTION_MEMORY:
        raise ValueError(
            f"Deepest RPE sequence ({depths[-1] + 1} pulses x {len(targets)} qubits) "
            f"needs ~{lines} Q1 instructions, above the Qblox limit of "
            f"{QBLOX_QCM_INSTRUCTION_MEMORY}. Lower max_generation or split targets."
        )

    data = RPEAmplitudeData(
        delta_amplitude=params.delta_amplitude,
        pulse_amplitudes={
            q: platform.natives.single_qubit[q].ensure("RX90")[0][1].amplitude
            for q in targets
        },
    )

    sequences: list[PulseSequence] = []
    for depth in depths:
        sequence = PulseSequence()
        for qubit in targets:
            sequence += rpe_sequence(
                platform, qubit, depth, params.delta_amplitude
            )
        sequences.append(sequence)

    results = platform.execute(
        sequences,
        acquisition_type=AcquisitionType.DISCRIMINATION,
        averaging_mode=AveragingMode.CYCLIC,
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
    )

    print(results)

    def prob(sequence: PulseSequence, qubit: QubitId) -> float:
        acq_channel = platform.qubits[qubit].acquisition
        assert acq_channel is not None
        ro_pulse = list(sequence.channel(acq_channel))[-1]
        assert isinstance(ro_pulse, Readout)
        return float(results[ro_pulse.id])

    for j, depth in enumerate(depths):
        seq_cos, seq_sin = sequences[2 * j], sequences[2 * j + 1]
        for qubit in targets:
            p_cos, p_sin = prob(seq_cos, qubit), prob(seq_sin, qubit)
            data.register_qubit(
                RPEType,
                qubit,
                {
                    "depth": np.array([depth]),
                    "prob_cos": np.array([p_cos]),
                    "error_cos": np.array(
                        [np.sqrt(p_cos * (1 - p_cos) / params.nshots)]
                    ),
                    "prob_sin": np.array([p_sin]),
                    "error_sin": np.array(
                        [np.sqrt(p_sin * (1 - p_sin) / params.nshots)]
                    ),
                },
            )
    return data


def _wrap(x):
    """Wrap angle into ``(-pi, pi]``."""
    return np.pi - (np.pi - x) % (2 * np.pi)


def rpe_estimate(
    depths: npt.ArrayLike,
    prob_cos: npt.ArrayLike,
    prob_sin: npt.ArrayLike,
    error_cos: npt.ArrayLike | None = None,
    error_sin: npt.ArrayLike | None = None,
) -> tuple[list[float], list[float], int]:
    """RPE estimator.

    Args:
        depths: ``N_j = 2**j`` sorted ascending, starting at 1.
        prob_cos, prob_sin: P(1) of the cos (``N`` pulses) and sin (``N+1`` pulses)
            experiments.
        error_cos, error_sin: their standard errors (optional).

    Returns:
        ``(estimates, errors, last_good)``: angle estimate per generation, its
        shot-noise error, and index of the last consistent generation.
    """
    depths = np.asarray(depths, dtype=float)
    c = 1 - 2 * np.asarray(prob_cos, dtype=float)
    s = 2 * np.asarray(prob_sin, dtype=float) - 1
    phis = np.arctan2(s, c) % (2 * np.pi)

    if error_cos is None or error_sin is None:
        sigma_phi = np.full_like(phis, np.nan)
    else:
        sc, ss = 2 * np.asarray(error_cos), 2 * np.asarray(error_sin)
        norm = np.maximum(c**2 + s**2, 1e-12)
        sigma_phi = np.sqrt((s * sc) ** 2 + (c * ss) ** 2) / norm

    estimates, errors = [], []
    last_good, consistent = 0, True
    theta = None
    for j, (n, phi) in enumerate(zip(depths, phis)):
        if theta is None:
            theta = phi / n
        else:
            residual = _wrap(n * theta - phi)
            if consistent and abs(residual) > CONSISTENCY_THRESHOLD:
                consistent = False
            theta = theta - residual / n
        if consistent:
            last_good = j
        estimates.append(float(theta))
        errors.append(float(sigma_phi[j] / n))
    return estimates, errors, last_good


def _fit(data: RPEAmplitudeData) -> RPEAmplitudeResults:
    r"""Turn RPE angle estimates into a corrected amplitude.

    Assumes the rotation angle is linear in amplitude (the Rabi regime of the
    native pulse):

    .. math::

        A_{new} = A_{played} \frac{\pi/2}{\hat\theta}.
    """
    amplitude, delta, delta_detuned, angle = {}, {}, {}, {}
    estimates, errors, last = {}, {}, {}
    for qubit in data.qubits:
        qd = data[qubit]
        order = np.argsort(qd.depth)
        est, err, good = rpe_estimate(
            qd.depth[order],
            qd.prob_cos[order],
            qd.prob_sin[order],
            qd.error_cos[order],
            qd.error_sin[order],
        )
        if good < len(est) - 1:
            log.warning(
                f"RPE qubit {qubit}: generation {good + 1} failed the consistency "
                f"check; using generation {good} (N={2**good})."
            )
        theta, sigma = est[good], err[good]
        if abs(theta - TARGET_ANGLE) > np.pi / 4:
            log.warning(
                f"RPE qubit {qubit}: estimated angle {theta:.3f} rad is far from "
                "pi/2; check the RX90 with a Rabi or flipping experiment first."
            )
        played = data.pulse_amplitudes[qubit] + data.delta_amplitude
        new = played * TARGET_ANGLE / theta
        new_err = abs(new) * sigma / theta
        amplitude[qubit] = [float(new), float(new_err)]
        delta_detuned[qubit] = [float(new - played), float(new_err)]
        delta[qubit] = [float(new - data.pulse_amplitudes[qubit]), float(new_err)]
        angle[qubit] = [float(theta), float(sigma)]
        estimates[qubit], errors[qubit], last[qubit] = est, err, int(good)

    return RPEAmplitudeResults(
        amplitude, delta, delta_detuned, angle, estimates, errors, last
    )


def _plot(
    data: RPEAmplitudeData, target: QubitId, fit: RPEAmplitudeResults | None = None
):
    """Plot raw cos/sin probabilities and per-generation angle estimates."""
    qd = data[target]
    order = np.argsort(qd.depth)
    depth = qd.depth[order]

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=("Excited state probability", "Angle error per generation"),
    )
    for key, name in (("cos", "cos: RX90^N"), ("sin", "sin: RX90^(N+1)")):
        fig.add_trace(
            go.Scatter(
                x=depth,
                y=qd[f"prob_{key}"][order],
                error_y={"type": "data", "array": qd[f"error_{key}"][order]},
                mode="markers+lines",
                name=name,
            ),
            row=1,
            col=1,
        )

    fitting_report = ""
    if fit is not None and target in fit.angle_estimates:
        est = np.array(fit.angle_estimates[target])
        err = np.array(fit.angle_errors[target])
        dev = (est - TARGET_ANGLE) * 1e3
        fig.add_trace(
            go.Scatter(
                x=np.concatenate((depth, depth[::-1])),
                y=np.concatenate(((dev + err * 1e3), (dev - err * 1e3)[::-1])),
                fill="toself",
                fillcolor=COLORBAND,
                line={"color": COLORBAND_LINE},
                name="Shot-noise error",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=depth, y=dev, mode="markers+lines", name="theta_j - pi/2"
            ),
            row=1,
            col=2,
        )
        good = fit.last_generation[target]
        fig.add_trace(
            go.Scatter(
                x=[depth[good]],
                y=[dev[good]],
                mode="markers",
                marker={"size": 12, "symbol": "star"},
                name="Final estimate",
            ),
            row=1,
            col=2,
        )
        fitting_report = table_html(
            table_dict(
                target,
                [
                    "Angle [rad]",
                    "Delta amplitude [a.u.]",
                    "Delta amplitude (with detuning) [a.u.]",
                    "Corrected amplitude [a.u.]",
                ],
                [
                    fit.angle[target],
                    fit.delta_amplitude[target],
                    fit.delta_amplitude_detuned[target],
                    fit.amplitude[target],
                ],
                display_error=True,
            )
        ) + table_html(
            table_dict(
                target,
                ["Generations used", "Max depth N"],
                [f"{good} / {len(est) - 1}", int(depth[good])],
            )
        )

    fig.update_xaxes(type="log", title_text="Depth N", row=1, col=1)
    fig.update_xaxes(type="log", title_text="Depth N", row=1, col=2)
    fig.update_yaxes(title_text="P(1)", row=1, col=1)
    fig.update_yaxes(title_text="Angle error [mrad]", row=1, col=2)
    fig.update_layout(showlegend=True)
    return [fig], fitting_report


def _update(
    results: RPEAmplitudeResults, platform: CalibrationPlatform, qubit: QubitId
):
    update.drive_amplitude(results.amplitude[qubit], True, platform, qubit)


rpe_amplitude = Protocol(_acquisition, _fit, _plot, _update)
"""RPE RX90 amplitude calibration Protocol object."""
