from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import AcquisitionType, AveragingMode, Parameter, Pulse, Sweeper
from qibolab._core.pulses.envelope import Snz

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitPairId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.natives import two_qubit_native

from ..flux_dependence.cryoscope import to_samples
from ..utils import table_dict, table_html
from .utils import best_snz_point, fit_virtualz, order_pair, pi_contour_z
from .virtual_z_phases import create_sequence


@dataclass
class SNZFinetuningParamteters(Parameters):
    amplitude_min: float
    """Amplitude minimum."""
    amplitude_max: float
    """Amplitude maximum."""
    amplitude_step: float
    """Amplitude step."""
    amp_ratio_min: float
    """Minimum amplitude ratio of the two SNZ amplitudes"""
    amp_ratio_max: float
    """Maximum amplitude ratio of the two SNZ amplitudes"""
    amp_ratio_step: float
    """Amplitude ratio step of the two SNZ amplitudes"""
    theta_start: float
    """Virtual phase start angle."""
    theta_end: float
    """Virtual phase end angle."""
    theta_step: float
    """Virtual phase stop angle."""
    t_idling: float
    """SNZ idling time [ns]."""
    tp: float
    """Pulse time, i.e. the non-zero flux part of the SNZ shape [ns]."""
    padding_duration: float = 0
    """Duration of the zero padding added before and after the SNZ pulse [ns]."""
    flux_time_delay: float = 0
    """Wait time after flux pulse."""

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
    def amplitude_ratio_range(self) -> np.ndarray:
        return np.arange(
            self.amp_ratio_min,
            self.amp_ratio_max,
            self.amp_ratio_step,
        )


@dataclass
class SNZFinetuningResults(Results):
    leakages: dict = field(default_factory=dict)

    """Qubit leakage."""
    virtual_phases: dict = field(default_factory=dict)

    """Virtual Z phase correction."""
    fitted_parameters: dict = field(default_factory=dict)

    """Fit parameters."""
    angles: dict = field(default_factory=dict)

    """Native SNZ angle."""
    best_amplitude: dict = field(default_factory=dict)

    best_leakage: dict = field(default_factory=dict)

    best_angle: dict = field(default_factory=dict)

    best_rel_amplitude: dict = field(default_factory=dict)

    tp: float | None = None
    """Pulse time, i.e. the non-zero flux part of the SNZ shape [ns]."""
    t_idling: float | None = None
    """SNZ idling time [ns]."""
    padding_duration: float = 0
    """Duration of the zero padding added before and after the SNZ pulse [ns]."""

    def __contains__(self, key: QubitPairId):
        """Check if key is in class.

        Additional  manipulations required because of the Results class.
        """
        return key in self.leakages


@dataclass
class SNZFinetuningData(Data):
    rel_amplitudes: list[float] = field(default_factory=list)
    _sorted_pairs: list[QubitPairId] = field(default_factory=dict)
    thetas: list = field(default_factory=list)
    """Angles swept."""
    amplitudes: list = field(default_factory=list)
    """"Amplitudes swept."""
    data: dict[tuple, npt.NDArray] = field(default_factory=dict)
    tp: float | None = None
    """Pulse time, i.e. the non-zero flux part of the SNZ shape [ns]."""
    t_idling: float | None = None
    """SNZ idling time [ns]."""
    padding_duration: float = 0
    """Duration of the zero padding added before and after the SNZ pulse [ns]."""

    @property
    def sorted_pairs(self):
        return [
            pair if isinstance(pair, tuple) else tuple(pair)
            for pair in self._sorted_pairs
        ]

    @sorted_pairs.setter
    def sorted_pairs(self, value):
        self._sorted_pairs = value

    def parse(self, i, j):
        return {
            key: value[
                :,
                i,
                j,
            ]
            for key, value in self.data.items()
        }


def _aquisition(
    params: SNZFinetuningParamteters,
    platform: CalibrationPlatform,
    targets: list[QubitPairId],
) -> SNZFinetuningData:
    """Acquisition for the optimization of SNZ amplitudes. The amplitude of the
    SNZ pulse and its amplitude ratio (B/A) are swept while the virtual phase correction
    experiment is performed.
    """
    data = SNZFinetuningData(
        _sorted_pairs=[order_pair(pair, platform) for pair in targets],
        thetas=params.theta_range.tolist(),
        amplitudes=params.amplitude_range.tolist(),
        rel_amplitudes=params.amplitude_ratio_range.tolist(),
        tp=params.tp,
        t_idling=params.t_idling,
        padding_duration=params.padding_duration,
    )
    t_idling = to_samples(params.t_idling, platform.sampling_rate)
    padding = to_samples(params.padding_duration, platform.sampling_rate)

    for ordered_pair in data.sorted_pairs:
        target_vz = ordered_pair[0]
        other_qubit_vz = ordered_pair[1]
        # Find CZ flux pulse
        cz_sequence = two_qubit_native(platform, ordered_pair, "CZ")
        flux_channel = platform.qubits[ordered_pair[1]].flux
        flux_pulses = list(cz_sequence.channel(flux_channel))
        assert len(flux_pulses) == 1, "Only 1 flux pulse is supported"
        cz_flux_pulse = flux_pulses[0]

        data.data[target_vz, other_qubit_vz, "I"] = []
        data.data[target_vz, other_qubit_vz, "X"] = []

        # Build all sequences (one per amplitude-ratio/setup combination) so that a
        # single platform.execute call can acquire the whole sweep grid.
        sequences = []
        flux_pulses_to_sweep = []
        theta_pulses_to_sweep = []
        readout_ids = {}
        for ratio in params.amplitude_ratio_range:
            for setup in ("I", "X"):
                flux_pulse = Pulse(
                    amplitude=cz_flux_pulse.amplitude,
                    duration=params.tp + params.t_idling + 2 * params.padding_duration,
                    envelope=Snz(
                        t_idling=t_idling,
                        b_amplitude=ratio,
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
                    dt=params.flux_time_delay,  # TODO: when dt is zero a 16 ns is added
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
                readout_ids[(setup, ratio)] = (ro_target.id, ro_control.id)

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

        for ratio in params.amplitude_ratio_range:
            for setup in ("I", "X"):
                ro_target_id, ro_control_id = readout_ids[(setup, ratio)]
                data.data[target_vz, other_qubit_vz, setup].append(
                    np.stack([results[ro_target_id], results[ro_control_id]])
                )

        for setup in ("I", "X"):
            data.data[target_vz, other_qubit_vz, setup] = np.moveaxis(
                np.array(data.data[target_vz, other_qubit_vz, setup]), [0, 1], [2, 0]
            )
    return data


def _fit(
    data: SNZFinetuningData,
) -> SNZFinetuningResults:
    """Repetition of correct virtual phase fit for all configurations."""

    fitted_parameters = {}
    virtual_phases = {}
    angles = {}
    leakages = {}
    best_amplitude, best_rel_amplitude = {}, {}
    best_leakage, best_angle = {}, {}
    for pair in data.sorted_pairs:
        _pair = tuple(pair)
        angles[_pair], leakages[_pair], virtual_phases[_pair] = [], [], []
        (
            fitted_parameters[_pair[0], _pair[1], "I"],
            fitted_parameters[_pair[0], _pair[1], "X"],
        ) = [], []

        for i in range(len(data.amplitudes)):
            for j in range(len(data.rel_amplitudes)):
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
            np.array(angles[_pair])
            .reshape(len(data.amplitudes), len(data.rel_amplitudes))
            .T
        )
        leakages_ = (
            np.array(leakages[_pair])
            .reshape(len(data.amplitudes), len(data.rel_amplitudes))
            .T
        )

        x, y = np.meshgrid(data.amplitudes, data.rel_amplitudes)
        best = best_snz_point(angles_, leakages_, x, y)
        if best is not None:
            (
                best_amplitude[_pair],
                best_rel_amplitude[_pair],
                best_angle[_pair],
                best_leakage[_pair],
            ) = best
    return SNZFinetuningResults(
        virtual_phases=virtual_phases,
        fitted_parameters=fitted_parameters,
        leakages=leakages,
        angles=angles,
        best_amplitude=best_amplitude,
        best_rel_amplitude=best_rel_amplitude,
        best_leakage=best_leakage,
        best_angle=best_angle,
        tp=data.tp,
        t_idling=data.t_idling,
        padding_duration=data.padding_duration,
    )


def _plot(
    data: SNZFinetuningData,
    fit: SNZFinetuningResults,
    target: QubitPairId,
):
    """Plot routine for SNZ optimization."""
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
            .reshape(len(data.amplitudes), len(data.rel_amplitudes))
            .T
        )
        leakages = (
            np.array(fit.leakages[target])
            .reshape(len(data.amplitudes), len(data.rel_amplitudes))
            .T
        )

        fig.add_trace(
            go.Heatmap(
                x=data.amplitudes,
                y=data.rel_amplitudes,
                z=angles,
                zmin=0,
                zmax=2 * np.pi,
                colorbar_x=-0.1,
                colorscale="Twilight",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Heatmap(
                x=data.amplitudes,
                y=data.rel_amplitudes,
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
                        y=[fit.best_rel_amplitude[target]],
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
                    y=data.rel_amplitudes,
                    contours={
                        "start": np.pi,
                        "end": np.pi,
                        "coloring": "none",
                        "showlines": True,
                        "showlabels": False,
                    },
                    line={"color": "#00e5ff", "width": 3},
                    name="Pi contour",
                    legendgroup="Pi contour",
                    showlegend=i == 0,
                    hoverinfo="skip",
                ),
                row=1,
                col=i + 1,
            )

        if target in fit.best_amplitude:
            fitting_report = table_html(
                table_dict(
                    [target, target, target, target],
                    [
                        "Amplitude",
                        "Relative amplitude",
                        "Angle [rad]",
                        "Leakage [a.u.]",
                    ],
                    [
                        np.round(fit.best_amplitude[target], 4),
                        np.round(
                            fit.best_rel_amplitude[target],
                            4,
                        ),
                        np.round(fit.best_angle[target], 4),
                        np.round(fit.best_leakage[target], 4),
                    ],
                )
            )

        fig.update_layout(
            xaxis1_title="Amplitude A [a.u.]",
            xaxis2_title="Amplitude A [a.u.]",
            yaxis1_title="Rel. Amp. B/A [a.u.]",
            yaxis2_title="Rel. Amp. B/A [a.u.]",
            xaxis2={"matches": "x"},
            yaxis2={"matches": "y"},
            legend={"orientation": "h"},
        )

    return [fig], fitting_report


def _update(
    results: SNZFinetuningResults, platform: CalibrationPlatform, target: QubitPairId
):
    path = update.cz_flux_path(target)
    if target not in results.best_amplitude:
        target = (target[1], target[0])
    if target not in results.best_amplitude:
        return  # no point close enough to a CZ was found
    # write the whole pulse as acquired, not to inherit fields of the previous envelope
    platform.update(
        {
            f"{path}.amplitude": results.best_amplitude[target],
            f"{path}.duration": results.tp
            + results.t_idling
            + 2 * results.padding_duration,
            f"{path}.envelope": Snz(
                t_idling=to_samples(results.t_idling, platform.sampling_rate),
                b_amplitude=results.best_rel_amplitude[target],
                padding_duration=to_samples(
                    results.padding_duration, platform.sampling_rate
                ),
            ).model_dump(),
        }
    )


snz_optimize = Protocol(_aquisition, _fit, _plot, _update, two_qubit_gates=True)
