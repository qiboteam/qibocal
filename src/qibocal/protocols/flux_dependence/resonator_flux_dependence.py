from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Parameter,
    PulseSequence,
    Sweeper,
)
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from qibocal.calibration import CalibrationPlatform

from ... import update
from ...auto.operation import Data, Protocol, QubitId, Results
from ...config import log
from ...result import magnitude
from ..utils import (
    readout_frequency,
    table_dict,
    table_html,
)
from . import utils

__all__ = ["ResonatorFluxParameters", "resonator_flux"]

# approximate width of a peak in the resonator spectroscopy in Hz
APPROXIMATE_RESONATOR_PEAK_WIDTH = 0.25e6


@dataclass
class ResonatorFluxParameters(utils.FluxFrequencySweepParameters):
    """ResonatorFlux runcard inputs."""

    bias_center: float | None = None
    freq_center: float | None = None
    amplitude: float = field(kw_only=True)
    """Readout probe amplitude, the same for all qubits."""
    duration: float = update.DEFAULT_READOUT_DURATION
    """Readout probe duration [ns], the same for all qubits.

    The probe is rectangular, and it is acquired for its whole duration.
    """


@dataclass
class ResonatorFluxResults(Results):
    """ResonatoFlux outputs."""

    frequency: dict[QubitId, float] = field(default_factory=dict)
    """Readout frequency, i.e. the dressed resonator frequency at the sweetspot."""
    bare_frequency: dict[QubitId, float] = field(default_factory=dict)
    """Bare resonator frequency.

    It is only meaningful if the pull is determined (cf. :attr:`undetermined`).
    """
    coupling: dict[QubitId, float] = field(default_factory=dict)
    """Qubit-resonator coupling.

    It is only meaningful if the pull is determined (cf. :attr:`undetermined`).
    """
    undetermined: dict[QubitId, list[str]] = field(default_factory=dict)
    """Fit parameters not constrained by the data (cf. :data:`FIT_PARAMETERS`).

    The sweetspot and its dressed frequency are always determined, if the fit succeeds.
    """
    asymmetry: dict[QubitId, float] = field(default_factory=dict)
    """Asymmetry between junctions."""
    sweetspot: dict[QubitId, float] = field(default_factory=dict)
    """Sweetspot for each qubit."""
    matrix_element: dict[QubitId, float] = field(default_factory=dict)
    """Sweetspot for each qubit."""
    fitted_parameters: dict[QubitId, dict[str, float]] = field(default_factory=dict)
    """Optimal parameters found from the fit."""
    successful_fit: dict[QubitId, bool] = field(default_factory=dict)
    """flag for each qubit to see whether the fit was successful."""
    # The attributes below are only for visualizing the inliers/outliers for debugging
    peak_biases: dict[QubitId, list[float]] = field(default_factory=dict)
    """Bias of extracted peaks (for visualization)."""
    peak_frequencies: dict[QubitId, list[int]] = field(default_factory=dict)
    """Frequency of extracted peaks (for visualization)."""
    inliers: dict[QubitId, list[bool]] = field(default_factory=dict)
    """Boolean mask indicating which peaks are inliers (for visualization)."""


ResFluxType = np.dtype(
    [
        ("freq", np.float64),
        ("bias", np.float64),
        ("signal", np.float64),
    ]
)
"""Custom dtype for resonator flux dependence."""


@dataclass
class ResonatorFluxData(Data):
    """ResonatorFlux acquisition outputs."""

    resonator_type: str
    """Resonator type."""
    qubit_frequency: dict[QubitId, float] = field(default_factory=dict)
    """Qubit frequencies."""
    bare_resonator_frequency: dict[QubitId, float | None] = field(default_factory=dict)
    """Calibrated bare resonator frequency, if available."""
    charging_energy: dict[QubitId, float] = field(default_factory=dict)
    """Qubit charging energy in Hz."""
    data: dict[QubitId, npt.NDArray[ResFluxType]] = field(default_factory=dict)
    """Raw data acquired."""

    def register_qubit(self, qubit, freq, bias, signal):
        """Store output for single qubit."""
        self.data[qubit] = utils.create_data_array(
            freq, bias, signal, dtype=ResFluxType
        )


def _acquisition(
    params: ResonatorFluxParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResonatorFluxData:
    """Data acquisition for ResonatorFlux experiment.

    The resonators are probed with rectangular readouts, independent of the calibrated
    measurements.
    """
    # taking advantage of multiplexing, apply the same set of gates to all qubits in parallel
    sequence = PulseSequence()
    ro_pulses = {}
    qubit_frequency = {}
    bare_resonator_frequency = {}
    charging_energy = {}
    matrix_element = {}
    offset = {}
    freq_sweepers = []
    offset_sweepers = []
    for q in targets:
        ro_channel = platform.qubits[q].acquisition
        ro_pulses[q] = update.rectangular_readout(params.amplitude, params.duration)
        sequence.append((ro_channel, ro_pulses[q]))

        qubit = platform.qubits[q]
        offset0 = platform.config(qubit.flux).offset

        freq_sweepers.append(
            Sweeper(
                parameter=Parameter.frequency,
                range=params.frequency_range(readout_frequency(q, platform)),
                channels=[qubit.probe],
            )
        )
        offset_sweepers.append(
            Sweeper(
                parameter=Parameter.offset,
                range=params.bias_range(offset0),
                channels=[qubit.flux],
            )
        )

        qubit_frequency[q] = platform.config(qubit.drive).frequency
        bare_resonator_frequency[q] = platform.calibration.single_qubits[
            q
        ].resonator.bare_frequency
        matrix_element[q] = platform.calibration.get_crosstalk_element(q, q)
        offset[q] = -offset0 * matrix_element[q]
        charging_energy[q] = platform.calibration.single_qubits[q].qubit.charging_energy

    data = ResonatorFluxData(
        resonator_type=platform.resonator_type,
        qubit_frequency=qubit_frequency,
        bare_resonator_frequency=bare_resonator_frequency,
        charging_energy=charging_energy,
    )
    results = platform.execute(
        [sequence],
        [offset_sweepers, freq_sweepers],
        updates=[{platform.qubits[q].flux: {"offset": 0.0}} for q in targets],
        nshots=params.nshots,
        relaxation_time=params.relaxation_time,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=AveragingMode.CYCLIC,
    )
    # retrieve the results for every qubit
    for i, qubit in enumerate(targets):
        result = results[ro_pulses[qubit].id]
        data.register_qubit(
            qubit,
            signal=magnitude(result),
            freq=freq_sweepers[i].values,
            bias=offset_sweepers[i].values,
        )
    return data


def _extract_peak_coordinates(
    freq: npt.NDArray[np.float64],
    bias: npt.NDArray[np.float64],
    signal: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract the most prominent peaks in the resonator (flux,frequency) landscape. At
    most one peak per flux bin.
    """
    # Sometimes there are bright spots for a given bias. Not sure what causes them,
    # but this should get rid of them.
    median_per_bias = np.median(signal, axis=1, keepdims=True)
    centered_signal = signal - median_per_bias

    bias_pts, freq_pts = [], []
    is_peak = []
    for bias_val, row in zip(bias, centered_signal):
        # There may be fluctuations along the frequency axis caused by elements such
        # cables or amplifiers. In principle this is bias independent, so ideally we
        # would do the same as we did before and subtract the median per frequency.
        # However, the arc may be very flat and take up the majority of the window
        # (perhaps together with another background feature of the same extremum), in
        # which case we end up subtracting the arc rather than background.
        #
        # Instead, estimate the background with a median filter whose window is much
        # wider than twice the expected resonator peak. This removes slowly varying
        # background features while preserving the resonator peak.
        samples_per_peak = np.ceil(
            APPROXIMATE_RESONATOR_PEAK_WIDTH / (freq[1] - freq[0])
        )
        baseline = median_filter(row, size=5 * int(samples_per_peak), mode="mirror")
        residual = row - baseline

        # Detect both peaks and dips by finding prominent extrema in the absolute
        # residual
        peaks, props = find_peaks(np.abs(residual), prominence=0)
        if len(peaks) == 0:
            continue

        # Keep the most prominent extremum, along with its prominence, and whether it is
        # a peak or dip
        best = peaks[np.argmax(props["prominences"])]
        bias_pts.append(bias_val)
        freq_pts.append(freq[best])
        is_peak.append(residual[best] > 0)

    # Keep only the dominant extremum type and ignore extrema of the opposite feature.
    # This is because it depends on the measurement setup (transition or reflection) and
    # does not change with the bias point.
    select_peaks = sum(is_peak) >= (len(is_peak) / 2)
    mask = np.equal(is_peak, select_peaks)
    bias_pts = np.asarray(bias_pts)[mask]
    freq_pts = np.asarray(freq_pts)[mask]

    return bias_pts, freq_pts


FIT_PARAMETERS = (
    "sweetspot",
    "dressed_frequency",
    "pull",
    "d",
    "normalization",
    "charging_energy",
)
"""Parameters of the fit function, cf. :func:`_fit_function`."""

MAX_COUPLING = 0.5e9
"""Upper bound on the qubit-resonator coupling [Hz]."""

UNDETERMINED_RELATIVE_UNCERTAINTY = 0.5
"""Relative uncertainty above which a fit parameter is considered undetermined."""

MAX_SWEETSPOT_UNCERTAINTY = 2
"""Maximal uncertainty on the sweetspot, in units of the bias step.

The sweetspot is required, so the fit fails above it.
"""

MAX_FREQUENCY_UNCERTAINTY = 0.5
"""Maximal uncertainty on the dressed frequency at the sweetspot, in units of the
peak residual threshold (cf. :func:`utils.adaptive_residual_threshold`).

The dressed frequency is required, so the fit fails above it.
"""


def _bare_and_coupling(
    w_max: float, dressed_frequency: float, pull: float
) -> tuple[float, float]:
    r"""Bare resonator frequency and coupling, from the dressed frequency and the pull.

    At the sweetspot the qubit is at :math:`\omega_{max}`, so that the dressed frequency
    is :math:`\omega_0 = \omega_r - g^2 / (\omega_{max} - \omega_r)`. Thus, from the
    pull :math:`\omega_0 - \omega_r`, :math:`g^2 = (\omega_0 - \omega_r) (\omega_r -
    \omega_{max})`.
    """
    bare = dressed_frequency - pull
    return bare, np.sqrt(np.abs(pull * (bare - w_max)))


def _fit_function(data: ResonatorFluxData, qubit: QubitId):
    """Fit function for resonator flux dependence.

    It is the resonator frequency dressed by the qubit in its ground state (cf.
    :func:`utils.transmon_readout_frequency`), parametrized by the sweetspot and the
    dressed frequency at the sweetspot, which are the parameters of interest, together
    with the pull at the sweetspot, the asymmetry, the normalization and the charging
    energy (cf. :data:`FIT_PARAMETERS`).

    The bare resonator frequency and the coupling are derived from the pull (cf.
    :func:`_bare_and_coupling`).
    """
    w_max = data.qubit_frequency[qubit]

    def model(
        bias, sweetspot, dressed_frequency, pull, d, normalization, charging_energy
    ):
        bare, g = _bare_and_coupling(w_max, dressed_frequency, pull)
        return utils.transmon_readout_frequency(
            xi=bias,
            xj=0,
            w_max=w_max,
            d=d,
            normalization=normalization,
            crosstalk_element=1,
            offset=-normalization * sweetspot,
            resonator_freq=bare,
            g=g,
            charging_energy=charging_energy,
        )

    return model


def _fit_setup(
    data: ResonatorFluxData,
    qubit: QubitId,
    peak_biases: npt.NDArray,
    peak_frequencies: npt.NDArray,
    bias_window: tuple[float, float],
    threshold: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Bounds and initial guess of the fit parameters, in the order of
    :data:`FIT_PARAMETERS`.

    The sweetspot is bounded to the acquired bias window, and the fit starts from the
    extremal peak. The pull has the sign fixed by the side of the qubit: with the qubit
    below the resonator, the dressed frequency is above the bare one, and the arc has a
    maximum.
    """
    w_max = data.qubit_frequency[qubit]
    charging_energy = data.charging_energy[qubit]
    detuning = float(np.median(peak_frequencies)) - w_max
    sign = 1 if detuning > 0 else -1
    extremum = np.argmax(sign * peak_frequencies)
    max_pull = min(MAX_COUPLING**2 / abs(detuning), abs(detuning) / 2)
    margin = np.ptp(peak_frequencies) + threshold

    lower = {
        "sweetspot": bias_window[0],
        "dressed_frequency": peak_frequencies.min() - margin,
        "pull": 0 if sign > 0 else -max_pull,
        "d": 0,
        "normalization": 0,
        "charging_energy": 0,
    }
    upper = {
        "sweetspot": bias_window[1],
        "dressed_frequency": peak_frequencies.max() + margin,
        "pull": max_pull if sign > 0 else 0,
        "d": 1,
        "normalization": np.inf,
        "charging_energy": charging_energy + 0.3e9,
    }
    p0 = {
        "sweetspot": peak_biases[extremum],
        "dressed_frequency": peak_frequencies[extremum],
        "pull": sign * min(5e6, max_pull / 2),
        "d": 0.5,
        "normalization": 0.5,
        "charging_energy": max(charging_energy, 0.2e9),
    }
    return lower, upper, p0


def _undetermined(
    popt: npt.NDArray,
    pcov: npt.NDArray,
    lower: npt.NDArray,
    upper: npt.NDArray,
) -> list[str]:
    """Fit parameters not constrained by the data.

    A parameter is undetermined if it is at a bound, or its relative uncertainty is
    above :data:`UNDETERMINED_RELATIVE_UNCERTAINTY`. The uncertainty is only used for
    this classification, and not propagated.

    The bound check is needed, since an active bound is reported with zero uncertainty.
    Its tolerance is relative to the width of the bounds, since a bound may be zero.
    """
    sigma = np.sqrt(np.abs(np.diag(pcov)))
    width = upper - lower
    scale = np.where(np.isfinite(width), width, np.abs(popt))
    at_bound = np.minimum(popt - lower, upper - popt) <= 1e-6 * scale
    loose = ~np.isfinite(sigma) | (
        sigma > UNDETERMINED_RELATIVE_UNCERTAINTY * np.abs(popt)
    )
    return [name for name, flag in zip(FIT_PARAMETERS, at_bound | loose) if flag]


def _fit_peaks(
    data: ResonatorFluxData,
    qubit: QubitId,
    peak_biases: npt.NDArray,
    peak_frequencies: npt.NDArray,
    freq: npt.NDArray,
    bias_window: tuple[float, float],
    bias_step: float,
) -> tuple[dict[str, float], npt.NDArray[np.bool_], list[str]]:
    """Fit the resonator peaks, with RANSAC.

    Returns the fit parameters, the inliers mask, and the undetermined parameters.

    Raises:
        ValueError: if the sweetspot is not in the acquired bias window, i.e. the fit
            pins it at the window edge, or if the sweetspot or its dressed frequency
            are not determined (cf. :data:`MAX_SWEETSPOT_UNCERTAINTY` and
            :data:`MAX_FREQUENCY_UNCERTAINTY`).
    """
    threshold = utils.adaptive_residual_threshold(
        APPROXIMATE_RESONATOR_PEAK_WIDTH, freq
    )
    lower, upper, p0 = _fit_setup(
        data, qubit, peak_biases, peak_frequencies, bias_window, threshold
    )
    bounds = (np.array(list(lower.values())), np.array(list(upper.values())))
    fit_function = _fit_function(data, qubit)
    popt, inliers = utils.ransac_fit(
        peak_biases,
        peak_frequencies,
        fit_function=fit_function,
        residual_threshold=threshold,
        bounds=bounds,
        p0=np.clip(list(p0.values()), *bounds),
    )
    # the least-squares refinement starts from the RANSAC optimum, only to obtain the
    # covariance of the parameters
    popt, pcov = curve_fit(
        fit_function,
        peak_biases[inliers],
        peak_frequencies[inliers],
        p0=popt,
        bounds=bounds,
        method="trf",
        maxfev=100000,
    )
    params = dict(zip(FIT_PARAMETERS, popt))
    low, high = bias_window
    if min(params["sweetspot"] - low, high - params["sweetspot"]) < 1e-3 * (high - low):
        raise ValueError(
            f"Sweetspot not in the acquired bias window, the fit pins it at its edge "
            f"({params['sweetspot']:.4f})."
        )
    sigma = dict(zip(FIT_PARAMETERS, np.sqrt(np.abs(np.diag(pcov)))))
    if not sigma["sweetspot"] <= MAX_SWEETSPOT_UNCERTAINTY * bias_step:
        raise ValueError(
            f"Sweetspot not determined: uncertainty {sigma['sweetspot']:.4f}, above "
            f"{MAX_SWEETSPOT_UNCERTAINTY} bias steps ({bias_step:.4f})."
        )
    if not sigma["dressed_frequency"] <= MAX_FREQUENCY_UNCERTAINTY * threshold:
        raise ValueError(
            f"Dressed frequency not determined: uncertainty "
            f"{sigma['dressed_frequency']:.0f} Hz, above {MAX_FREQUENCY_UNCERTAINTY} "
            f"times the peak threshold ({threshold:.0f} Hz)."
        )
    return params, inliers, _undetermined(popt, pcov, *bounds)


def _fit(data: ResonatorFluxData) -> ResonatorFluxResults:
    """PostProcessing for resonator_flux protocol.

    The maximum qubit frequency is assumed to be the frequency at which the qubit is
    placed, while the charging energy is fitted, bounded by its calibrated value.

    The protocol aims at extracting the sweetspot and the dressed resonator frequency
    there, which are directly fitted (cf. :func:`_fit_function`), and thus determined
    from the data, independently of the other parameters. The sweetspot has to be in
    the acquired bias window, and both have to be determined within
    :data:`MAX_SWEETSPOT_UNCERTAINTY` and :data:`MAX_FREQUENCY_UNCERTAINTY`.

    The asymmetry, the flux dependence and the coupling are extracted as well, but they
    may not be constrained by the data, e.g. if the arc is flat. They are then reported
    in :attr:`ResonatorFluxResults.undetermined`. Notably, the bare frequency and the
    coupling are degenerate, unless the qubit is tuned close enough to the resonator
    for the pull to be determined.
    """

    coupling = {}
    bare_frequency = {}
    undetermined = {}
    resonator_freq = {}
    asymmetry = {}
    fitted_parameters = {}
    sweetspot = {}
    matrix_element = {}
    successful_fit = {}
    peak_biases_dict = {}
    peak_frequencies_dict = {}
    inliers_dict = {}

    for qubit in data.qubits:
        qubit_data = data[qubit]

        freq = np.unique(qubit_data.freq)
        bias = np.unique(qubit_data.bias)
        signal = qubit_data.signal.reshape(len(bias), len(freq))
        bias_window = (float(bias.min()), float(bias.max()))
        bias_step = float(np.median(np.diff(bias)))

        peak_biases, peak_frequencies = _extract_peak_coordinates(
            freq=freq,
            bias=bias,
            signal=signal,
        )

        try:
            fitted, inliers_mask, undetermined[qubit] = _fit_peaks(
                data,
                qubit,
                peak_biases,
                peak_frequencies,
                freq,
                bias_window,
                bias_step,
            )
            w_max = data.qubit_frequency[qubit]
            bare, g = _bare_and_coupling(
                w_max, fitted["dressed_frequency"], fitted["pull"]
            )
            offset = -fitted["normalization"] * fitted["sweetspot"]
            fitted_parameters[qubit] = {
                "w_max": w_max,
                "xj": 0,
                "d": fitted["d"],
                "normalization": fitted["normalization"],
                "offset": offset,
                "crosstalk_element": 1,
                "charging_energy": fitted["charging_energy"],
                "resonator_freq": bare,
                "g": g,
            }
            matrix_element[qubit] = fitted["normalization"]
            # in case of multiple sweetspots in the window, the closest to zero bias
            sweetspot[qubit] = utils.select_sweetspot(
                offset, fitted["normalization"], bias_window
            )
            resonator_freq[qubit] = float(
                utils.transmon_readout_frequency(
                    sweetspot[qubit], **fitted_parameters[qubit]
                )
            )
            coupling[qubit] = g
            bare_frequency[qubit] = bare
            asymmetry[qubit] = fitted["d"]
            successful_fit[qubit] = True

            # Store peak coordinates and inliers/outliers for plotting
            peak_biases_dict[qubit] = peak_biases.tolist()
            peak_frequencies_dict[qubit] = peak_frequencies.tolist()
            inliers_dict[qubit] = inliers_mask.tolist()

        except (ValueError, RuntimeError) as e:
            successful_fit[qubit] = False
            undetermined.pop(qubit, None)
            log.error(f"Error in resonator_flux protocol fit: {e} ")

    return ResonatorFluxResults(
        frequency=resonator_freq,
        bare_frequency=bare_frequency,
        coupling=coupling,
        undetermined=undetermined,
        matrix_element=matrix_element,
        sweetspot=sweetspot,
        asymmetry=asymmetry,
        fitted_parameters=fitted_parameters,
        successful_fit=successful_fit,
        peak_biases=peak_biases_dict,
        peak_frequencies=peak_frequencies_dict,
        inliers=inliers_dict,
    )


def _plot(data: ResonatorFluxData, fit: ResonatorFluxResults, target: QubitId):
    """Plotting function for ResonatorFlux Experiment."""

    inliers_data = None
    outliers_data = None
    if fit is not None and target in fit.peak_biases:
        peak_biases = np.asarray(fit.peak_biases.get(target, []))
        peak_frequencies = np.asarray(fit.peak_frequencies.get(target, []))
        coordinates_all_peaks = np.column_stack([peak_biases, peak_frequencies])

        inliers_mask = np.asarray(fit.inliers.get(target, []), dtype=bool)

        inliers_data = coordinates_all_peaks[inliers_mask]
        outliers_data = coordinates_all_peaks[~inliers_mask]

    figures = utils.flux_dependence_plot(
        data,
        fit,
        target,
        fit_function=utils.transmon_readout_frequency,
        inliers=inliers_data,
        outliers=outliers_data,
    )

    if fit is not None and fit.successful_fit[target]:
        undetermined = fit.undetermined.get(target, [])

        def value(val: float, decimals: int, *parameters: str):
            rounded = np.round(val, decimals)
            if any(p in undetermined for p in parameters):
                return f"{rounded} (undetermined)"
            return rounded

        fitting_report = table_html(
            table_dict(
                target,
                [
                    "Sweetspot [V]",
                    "Dressed resonator freq [Hz]",
                    "Bare resonator freq [Hz]",
                    "Coupling g [Hz]",
                    "Asymmetry",
                    "Flux dependence [V]^-1",
                ],
                [
                    np.round(fit.sweetspot[target], 4),
                    np.round(fit.frequency[target], 0),
                    value(fit.bare_frequency[target], 0, "pull"),
                    value(fit.coupling[target], 0, "pull"),
                    value(fit.asymmetry[target], 3, "d"),
                    value(fit.matrix_element[target], 4, "normalization"),
                ],
            )
        )
        return figures, fitting_report
    return figures, ""


def _update(
    results: ResonatorFluxResults, platform: CalibrationPlatform, qubit: QubitId
):
    if results.successful_fit[qubit]:
        update.dressed_resonator_frequency(results.frequency[qubit], platform, qubit)
        update.readout_frequency(results.frequency[qubit], platform, qubit)
        # bare frequency and coupling are degenerate, unless the pull is determined
        if "pull" not in results.undetermined[qubit]:
            update.bare_resonator_frequency(
                results.bare_frequency[qubit], platform, qubit
            )
            update.readout_coupling(results.coupling[qubit], platform, qubit)
        update.flux_offset(results.sweetspot[qubit], platform, qubit)
        update.sweetspot(results.sweetspot[qubit], platform, qubit)


resonator_flux = Protocol(_acquisition, _fit, _plot, _update)
"""ResonatorFlux Protocol object."""
