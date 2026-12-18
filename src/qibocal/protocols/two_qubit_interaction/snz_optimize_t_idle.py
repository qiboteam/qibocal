from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import AcquisitionType, AveragingMode, Parameter, Pulse, Sweeper
from qibolab._core.pulses.envelope import Snz

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitPairId
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import two_qubit_native

from ..flux_dependence.cryoscope import to_samples
from ..utils import table_dict, table_html
from .snz_optimize import (
    SNZFinetuningResults,
)
from .utils import best_snz_point, fit_virtualz, order_pair, pi_contour_z
from .virtual_z_phases import create_sequence


@dataclass
class SNZIdlingParameters(Parameters):
    amplitude_min: float
    """Amplitude minimum."""
    amplitude_max: float
    """Amplitude maximum."""
    amplitude_step: float
    """Amplitude step."""
    t_idle_min: float
    """Idling time minimum [ns]."""
    t_idle_max: float
    """Idling time maximum [ns]."""
    t_idle_step: float
    """Idling time step [ns]."""
    tp: float
    """Pulse time, i.e. the non-zero flux part of the SNZ shape [ns]."""
    theta_start: float
    """Virtual phase start angle."""
    theta_end: float
    """Virtual phase end angle."""
    theta_step: float
    """Virtual phase stop angle."""
    b_amplitude: float
    """SNZ B amplitude."""
    padding_duration: float = 0
    """Duration of the zero padding added before and after the SNZ pulse [ns]."""

    @property
    def theta_range(self) -> np.ndarray:
        return np.arange(self.theta_start, self.theta_end, self.theta_step)

    @property
    def amplitude_range(self) -> np.ndarray:
        return np.arange(
            self.amplitude_min,
            self.amplitude_max,
            self.amplitude_step,
        )

    @property
    def t_idle_range(self) -> np.ndarray:
        return np.arange(self.t_idle_min, self.t_idle_max, self.t_idle_step)


@dataclass
class SNZIdlingResults(SNZFinetuningResults):
    best_t_idle: dict = field(default_factory=dict)
    """Best idling time [ns]."""
    b_amplitude: float | None = None
    """SNZ B amplitude."""


@dataclass
class SNZIdlingData(Data):
    sampling_rate: float = 1
    """Sampling rate of devices."""
    _sorted_pairs: list[QubitPairId] = field(default_factory=dict)
    """List of sorted pairs."""
    thetas: list = field(default_factory=list)
    """Angles swept."""
    amplitudes: list = field(default_factory=list)
    """"Amplitudes swept."""
    t_idles: list = field(default_factory=list)
    """Idling times swept [ns]."""
    data: dict[tuple, npt.NDArray] = field(default_factory=dict)
    tp: float | None = None
    """Pulse time, i.e. the non-zero flux part of the SNZ shape [ns]."""
    b_amplitude: float | None = None
    """SNZ B amplitude."""
    padding_duration: float = 0
    """Duration of the zero padding added before and after the SNZ pulse [ns]."""

    @property
    def sorted_pairs(self) -> list:
        return [
            pair if isinstance(pair, tuple) else tuple(pair)
            for pair in self._sorted_pairs
        ]

    @sorted_pairs.setter
    def sorted_pairs(self, value):
        self._sorted_pairs = value

    def parse(self, i, j) -> dict:
        return {
            key: value[
                :,
                i,
                j,
            ]
            for key, value in self.data.items()
        }


def _aquisition(
    params: SNZIdlingParameters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> SNZIdlingData:
    """Acquisition for the optimization of SNZ amplitudes. The amplitude of the
    SNZ pulse and its idling time are swept while the virtual phase correction
    experiment is performed.
    """
    data = SNZIdlingData(
        sampling_rate=platform.sampling_rate,
        _sorted_pairs=[order_pair(pair, platform) for pair in targets],
        thetas=params.theta_range.tolist(),
        amplitudes=params.amplitude_range.tolist(),
        t_idles=params.t_idle_range.tolist(),
        tp=params.tp,
        b_amplitude=params.b_amplitude,
        padding_duration=params.padding_duration,
    )
    padding = to_samples(params.padding_duration, platform.sampling_rate)
    for ordered_pair in data.sorted_pairs:
        target_vz = ordered_pair[0]
        other_qubit_vz = ordered_pair[1]

        # Find CZ flux pulse
        cz_sequence = two_qubit_native(platform, ordered_pair, "CZ").create_sequence()
        flux_channel = platform.qubits[ordered_pair[1]].flux
        flux_pulses = list(cz_sequence.channel(flux_channel))
        assert len(flux_pulses) == 1, "Only 1 flux pulse is supported"
        cz_flux_pulse = flux_pulses[0]

        data.data[target_vz, other_qubit_vz, "I"] = []
        data.data[target_vz, other_qubit_vz, "X"] = []
        # One sequence per (t_idle, setup), all acquired in a single execute call.
        sequences = []
        flux_pulses_to_sweep = []
        theta_pulses_to_sweep = []
        readout_ids = {}
        for t_idle in params.t_idle_range:
            for setup in ("I", "X"):
                flux_pulse = Pulse(
                    amplitude=cz_flux_pulse.amplitude,
                    duration=params.tp + t_idle + 2 * params.padding_duration,
                    envelope=Snz(
                        t_idling=to_samples(t_idle, platform.sampling_rate),
                        b_amplitude=params.b_amplitude,
                        padding_duration=padding,
                    ),
                )
                (
                    sequence,
                    flux_pulse,
                    theta_pulse,
                ) = create_sequence(
                    platform,
                    setup,
                    target_vz,
                    other_qubit_vz,
                    ordered_pair,
                    dt=0,
                    flux_pulse=flux_pulse,
                )
                ro_target = list(
                    sequence.channel(platform.qubits[target_vz].acquisition)
                )[-1]
                ro_control = list(
                    sequence.channel(platform.qubits[other_qubit_vz].acquisition)
                )[-1]
                sequences.append(sequence)
                flux_pulses_to_sweep.append(flux_pulse)
                theta_pulses_to_sweep.append(theta_pulse)
                readout_ids[(setup, t_idle)] = (ro_target.id, ro_control.id)

        sweeper_theta = Sweeper(
            parameter=Parameter.phase,
            range=(-params.theta_start, -params.theta_end, -params.theta_step),
            pulses=theta_pulses_to_sweep,
        )
        sweeper_amplitude = Sweeper(
            parameter=Parameter.amplitude,
            range=(
                params.amplitude_min,
                params.amplitude_max,
                params.amplitude_step,
            ),
            pulses=flux_pulses_to_sweep,
        )
        results = platform.execute(
            sequences,
            [[sweeper_amplitude], [sweeper_theta]],
            nshots=params.nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.DISCRIMINATION,
            averaging_mode=AveragingMode.CYCLIC,
        )

        for t_idle in params.t_idle_range:
            for setup in ("I", "X"):
                ro_target_id, ro_control_id = readout_ids[(setup, t_idle)]
                data.data[target_vz, other_qubit_vz, setup].append(
                    np.stack([results[ro_target_id], results[ro_control_id]])
                )

        for setup in ("I", "X"):
            data.data[target_vz, other_qubit_vz, setup] = np.moveaxis(
                np.array(data.data[target_vz, other_qubit_vz, setup]), [0, 1], [2, 0]
            )

    return data


def _fit(
    data: SNZIdlingData,
) -> SNZIdlingResults:
    """Repetition of correct virtual phase fit for all configurations."""
    fitted_parameters = {}
    virtual_phases = {}
    angles = {}
    leakages = {}
    best_amplitude, best_t_idle = {}, {}
    best_leakage, best_angle = {}, {}
    for pair in data.sorted_pairs:
        _pair = tuple(pair)
        angles[_pair], leakages[_pair], virtual_phases[_pair] = [], [], []
        (
            fitted_parameters[_pair[0], _pair[1], "I"],
            fitted_parameters[_pair[0], _pair[1], "X"],
        ) = [], []

        for i in range(len(data.amplitudes)):
            for j in range(len(data.t_idles)):
                new_fitted_parameter, new_phases, new_angle, new_leak = fit_virtualz(
                    data.parse(i, j),
                    _pair,
                    thetas=data.thetas,
                )
                angles[_pair].append(new_angle[_pair])
                leakages[_pair].append(new_leak[_pair])
                virtual_phases[_pair].append(new_phases[_pair])
                for setup in ["I", "X"]:
                    fitted_parameters[_pair[0], _pair[1], setup].append(
                        new_fitted_parameter[_pair, setup]
                    )

        angles_ = (
            np.array(angles[_pair]).reshape(len(data.amplitudes), len(data.t_idles)).T
        )
        leakages_ = (
            np.array(leakages[_pair]).reshape(len(data.amplitudes), len(data.t_idles)).T
        )

        x, y = np.meshgrid(data.amplitudes, data.t_idles)
        best = best_snz_point(angles_, leakages_, x, y)
        if best is not None:
            (
                best_amplitude[_pair],
                best_t_idle[_pair],
                best_angle[_pair],
                best_leakage[_pair],
            ) = best
    return SNZIdlingResults(
        virtual_phases=virtual_phases,
        fitted_parameters=fitted_parameters,
        leakages=leakages,
        angles=angles,
        best_amplitude=best_amplitude,
        best_t_idle=best_t_idle,
        best_leakage=best_leakage,
        best_angle=best_angle,
        tp=data.tp,
        b_amplitude=data.b_amplitude,
        padding_duration=data.padding_duration,
    )


def _plot(
    data: SNZIdlingData,
    fit: SNZIdlingResults,
    target: QubitPairId,
):
    """Plot routine for OptimizeTwoQubitGate."""
    fitting_report = ""
    if target not in data.sorted_pairs:
        target = (target[1], target[0])
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Angle",
            "Leakage",
        ),
        shared_xaxes=True,
    )
    if fit is not None:
        angles = (
            np.array(fit.angles[target])
            .reshape(len(data.amplitudes), len(data.t_idles))
            .T
        )
        leakages = (
            np.array(fit.leakages[target])
            .reshape(len(data.amplitudes), len(data.t_idles))
            .T
        )
        fig.add_trace(
            go.Heatmap(
                x=data.amplitudes,
                y=data.t_idles,
                z=angles,
                zmin=0,
                zmax=2 * np.pi,
                name="{fit.native} angle",
                colorbar_x=-0.1,
                colorscale="Twilight",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Heatmap(
                x=data.amplitudes,
                y=data.t_idles,
                z=leakages,
                name="Leakage",
                colorscale="Inferno",
                zmin=0,
                zmax=0.25,
            ),
            row=1,
            col=2,
        )

        contour_z = pi_contour_z(angles)
        for i in range(2):
            if target in fit.best_amplitude:
                fig.add_trace(
                    go.Scatter(
                        x=[fit.best_amplitude[target]],
                        y=[fit.best_t_idle[target]],
                        name="Best SNZ",
                        legendgroup="Best SNZ",
                        showlegend=i == 0,
                        mode="markers",
                        marker={
                            "symbol": "star",
                            "color": "#00e5ff",
                            "size": 15,
                            "line": {"color": "black", "width": 1.5},
                        },
                    ),
                    row=1,
                    col=i + 1,
                )
            fig.add_trace(
                go.Contour(
                    z=contour_z,
                    x=data.amplitudes,
                    y=data.t_idles,
                    contours={
                        "start": np.pi,
                        "end": np.pi,
                        "coloring": "none",
                        "showlines": True,
                        "showlabels": False,
                    },
                    line={"color": "#00e5ff", "width": 1.5},
                    name="Pi contour",
                    legendgroup="Pi contour",
                    showlegend=i == 0,
                    hoverinfo="skip",
                ),
                row=1,
                col=i + 1,
            )

        fig.update_layout(
            xaxis1_title="Amplitude A [a.u.]",
            xaxis2_title="Amplitude A [a.u.]",
            yaxis1_title="t_idle [ns]",
            yaxis2_title="t_idle [ns]",
            xaxis2={"matches": "x"},
            yaxis2={"matches": "y"},
        )

        if target in fit.best_amplitude:
            fitting_report = table_html(
                table_dict(
                    [target, target, target, target],
                    [
                        "Amplitude",
                        "T idle [ns]",
                        "Angle [rad]",
                        "Leakage [a.u.]",
                    ],
                    [
                        np.round(fit.best_amplitude[target], 4),
                        np.round(
                            fit.best_t_idle[target],
                            4,
                        ),
                        np.round(fit.best_angle[target], 4),
                        np.round(fit.best_leakage[target], 4),
                    ],
                )
            )
    return [fig], fitting_report


def _update(
    results: SNZIdlingResults, platform: CalibrationPlatform, target: QubitPairId
):
    path = update.cz_flux_path(target)
    if target not in results.best_amplitude:
        target = (target[1], target[0])
    if target not in results.best_amplitude:
        return  # no point close enough to a CZ was found
    t_idle = results.best_t_idle[target]  # ns
    # write the whole pulse as acquired, not to inherit fields of the previous envelope
    platform.update(
        {
            f"{path}.amplitude": results.best_amplitude[target],
            f"{path}.duration": results.tp + t_idle + 2 * results.padding_duration,
            f"{path}.envelope": Snz(
                t_idling=to_samples(t_idle, platform.sampling_rate),
                b_amplitude=results.b_amplitude,
                padding_duration=to_samples(
                    results.padding_duration, platform.sampling_rate
                ),
            ).model_dump(),
        }
    )


snz_optimize_t_idle = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
