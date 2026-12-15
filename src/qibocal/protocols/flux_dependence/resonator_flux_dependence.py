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
    """Readout frequency."""
    coupling: dict[QubitId, float] = field(default_factory=dict)
    """Qubit-resonator coupling.

    It is only constrained by the fit if :attr:`bare_frequency_fixed`.
    """
    bare_frequency_fixed: dict[QubitId, bool] = field(default_factory=dict)
    r"""Whether the bare resonator frequency was fixed to its calibrated value.

    Otherwise, it is a free parameter of the fit, which only constrains the dressed
    frequency, i.e. the combination :math:`f_r - g^2 / \Delta`, while bare frequency and
    coupling are degenerate, unless the qubit is tuned close to the resonator.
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
    """Calibrated bare resonator frequency, if available.

    When available, it is not fitted, constraining the coupling (cf.
    :attr:`ResonatorFluxResults.bare_frequency_fixed`).
    """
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


BARE_FREQUENCY_CONSISTENCY = 0.9
"""Minimal fraction of inliers retained by fixing the bare resonator frequency.

The fit with the calibrated bare frequency, refined from the one fitting it, is compared
with the latter: if the former explains fewer peaks than this fraction of the latter,
the calibrated value is considered inconsistent with the data, and discarded.
"""


def _fit_function(
    data: ResonatorFluxData, qubit: QubitId, bare_frequency: float | None = None
):
    """Fit function for resonator flux dependence.

    Its parameters are ``(g, d, offset, normalization, resonator_freq,
    charging_energy)``, but the bare resonator frequency ``resonator_freq`` is not a
    parameter, if ``bare_frequency`` is given.
    """

    def model(bias, g, d, offset, normalization, resonator_freq, charging_energy):
        return utils.transmon_readout_frequency(
            xi=bias,
            w_max=data.qubit_frequency[qubit],
            xj=0,
            d=d,
            normalization=normalization,
            offset=offset,
            crosstalk_element=1,
            charging_energy=charging_energy,
            resonator_freq=resonator_freq,
            g=g,
        )

    if bare_frequency is None:
        return model

    def fixed_bare(bias, g, d, offset, normalization, charging_energy):
        return model(bias, g, d, offset, normalization, bare_frequency, charging_energy)

    return fixed_bare


def _fit_bounds(
    data: ResonatorFluxData,
    qubit: QubitId,
    peak_frequencies: npt.NDArray,
    bare_frequency: float | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Bounds of the fit parameters, in the order of :func:`_fit_function`."""
    lower = {"g": 0, "d": 0, "offset": -1, "normalization": 0}
    upper = {"g": 0.5e9, "d": 1, "offset": 1, "normalization": np.inf}
    if bare_frequency is None:
        center = float(np.median(peak_frequencies))
        lower["resonator_freq"] = center - 0.5e9
        upper["resonator_freq"] = center + 0.5e9
    lower["charging_energy"] = 0
    upper["charging_energy"] = data.charging_energy[qubit] + 0.3e9
    return lower, upper


def _fit_peaks(
    data: ResonatorFluxData,
    qubit: QubitId,
    peak_biases: npt.NDArray,
    peak_frequencies: npt.NDArray,
    freq: npt.NDArray,
) -> tuple[dict[str, float], npt.NDArray[np.bool_]]:
    """Fit the resonator peaks, with RANSAC, fitting the bare resonator frequency.

    Returns the fit parameters, including the bare frequency, and the inliers mask.
    """
    lower, upper = _fit_bounds(data, qubit, peak_frequencies, None)
    popt, inliers = utils.ransac_fit(
        peak_biases,
        peak_frequencies,
        fit_function=_fit_function(data, qubit),
        residual_threshold=utils.adaptive_residual_threshold(
            APPROXIMATE_RESONATOR_PEAK_WIDTH, freq
        ),
        bounds=(list(lower.values()), list(upper.values())),
    )
    return dict(zip(lower, popt)), inliers


def _refit_fixed_bare(
    data: ResonatorFluxData,
    qubit: QubitId,
    peak_biases: npt.NDArray,
    peak_frequencies: npt.NDArray,
    freq: npt.NDArray,
    bare_frequency: float,
    fitted: dict[str, float],
    inliers: npt.NDArray[np.bool_],
) -> tuple[dict[str, float], npt.NDArray[np.bool_]]:
    """Refine the fit of :func:`_fit_peaks`, fixing the bare resonator frequency.

    The least-squares fit starts from the parameters ``fitted``, on their ``inliers``,
    and the inliers are then recomputed over all peaks. Unlike an independent RANSAC
    search, this is deterministic: the outcome does not depend on which random samples
    happen to converge, which is platform dependent for the ill-conditioned minimal
    fits.

    Returns the fit parameters, including the bare frequency, and the inliers mask.
    """
    fit_function = _fit_function(data, qubit, bare_frequency)
    lower, upper = _fit_bounds(data, qubit, peak_frequencies, bare_frequency)
    bounds = (list(lower.values()), list(upper.values()))
    popt, _ = curve_fit(
        fit_function,
        peak_biases[inliers],
        peak_frequencies[inliers],
        p0=np.clip([fitted[key] for key in lower], *bounds),
        bounds=bounds,
        method="trf",
        maxfev=100000,
    )
    residuals = np.abs(peak_frequencies - fit_function(peak_biases, *popt))
    threshold = utils.adaptive_residual_threshold(
        APPROXIMATE_RESONATOR_PEAK_WIDTH, freq
    )
    return dict(zip(lower, popt)) | {"resonator_freq": bare_frequency}, (
        residuals < threshold
    )


def _fit(data: ResonatorFluxData) -> ResonatorFluxResults:
    """PostProcessing for resonator_flux protocol.

    The maximum qubit frequency is assumed to be the frequency at which the qubit is
    placed, while the charging energy is fitted, bounded by its calibrated value.

    The protocol aims at extracting the sweetspot, the flux coefficient, the coupling,
    the asymmetry and the dressed resonator frequency.

    The data only constrain the dressed frequency :math:`f_r - g^2 / \\Delta`, so that
    the bare resonator frequency :math:`f_r` and the coupling :math:`g` are degenerate,
    unless the qubit is tuned close to the resonator. Thus, the bare frequency is fixed
    to its calibrated value, if available and consistent with the data (cf.
    :data:`BARE_FREQUENCY_CONSISTENCY`). Otherwise, it is fitted, and the coupling is
    reported but not updated (cf. :attr:`ResonatorFluxResults.bare_frequency_fixed`).
    """

    coupling = {}
    bare_frequency_fixed = {}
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

        peak_biases, peak_frequencies = _extract_peak_coordinates(
            freq=freq,
            bias=bias,
            signal=signal,
        )

        peaks = (data, qubit, peak_biases, peak_frequencies, freq)

        try:
            fitted, inliers_mask = _fit_peaks(*peaks)
            bare = data.bare_resonator_frequency.get(qubit)
            fixed = False
            if bare is None:
                log.warning(
                    f"Bare resonator frequency of qubit {qubit} not calibrated: it is "
                    "fitted, thus the coupling is not constrained, and not updated."
                )
            else:
                try:
                    fixed_fit, fixed_inliers = _refit_fixed_bare(
                        *peaks, bare, fitted, inliers_mask
                    )
                    consistent = (
                        fixed_inliers.sum()
                        >= BARE_FREQUENCY_CONSISTENCY * inliers_mask.sum()
                    )
                except (ValueError, RuntimeError):
                    consistent = False
                if consistent:
                    fitted, inliers_mask, fixed = fixed_fit, fixed_inliers, True
                else:
                    log.warning(
                        f"Calibrated bare resonator frequency of qubit {qubit} "
                        f"({bare:.0f} Hz) inconsistent with the data: it is fitted, "
                        "thus the coupling is not constrained, and not updated."
                    )

            fitted_parameters[qubit] = {
                "w_max": data.qubit_frequency[qubit],
                "xj": 0,
                "d": fitted["d"],
                "normalization": fitted["normalization"],
                "offset": fitted["offset"],
                "crosstalk_element": 1,
                "charging_energy": fitted["charging_energy"],
                "resonator_freq": fitted["resonator_freq"],
                "g": fitted["g"],
            }
            matrix_element[qubit] = fitted["normalization"]
            sweetspot[qubit] = utils.select_sweetspot(
                fitted["offset"],
                fitted["normalization"],
                (np.min(data[qubit].bias), np.max(data[qubit].bias)),
                max_distance=0.3,
            )
            resonator_freq[qubit] = float(
                utils.transmon_readout_frequency(
                    sweetspot[qubit], **fitted_parameters[qubit]
                )
            )
            coupling[qubit] = fitted["g"]
            bare_frequency_fixed[qubit] = fixed
            asymmetry[qubit] = fitted["d"]
            successful_fit[qubit] = True

            # Store peak coordinates and inliers/outliers for plotting
            peak_biases_dict[qubit] = peak_biases.tolist()
            peak_frequencies_dict[qubit] = peak_frequencies.tolist()
            inliers_dict[qubit] = inliers_mask.tolist()

        except (ValueError, RuntimeError) as e:
            successful_fit[qubit] = False
            log.error(f"Error in resonator_flux protocol fit: {e} ")

    return ResonatorFluxResults(
        frequency=resonator_freq,
        coupling=coupling,
        bare_frequency_fixed=bare_frequency_fixed,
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
        fixed = fit.bare_frequency_fixed.get(target, False)
        bare = fit.fitted_parameters[target]["resonator_freq"]
        fitting_report = table_html(
            table_dict(
                target,
                [
                    "Coupling g [Hz]",
                    "Bare resonator freq [Hz]",
                    "Dressed resonator freq [Hz]",
                    "Dressed shift [Hz]",
                    "Asymmetry",
                    "Sweetspot [V]",
                    "Flux dependence [V]^-1",
                ],
                [
                    np.round(fit.coupling[target], 2)
                    if fixed
                    else f"{fit.coupling[target]:.2f} (not constrained)",
                    f"{bare:.0f} ({'calibrated' if fixed else 'fitted'})",
                    np.round(fit.frequency[target], 6),
                    np.round(fit.frequency[target] - bare, 2),
                    np.round(fit.asymmetry[target], 3),
                    np.round(fit.sweetspot[target], 4),
                    np.round(fit.matrix_element[target], 4),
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
        # the coupling is degenerate with the bare frequency, unless the latter is fixed
        if results.bare_frequency_fixed.get(qubit, False):
            update.readout_coupling(results.coupling[qubit], platform, qubit)
        update.flux_offset(results.sweetspot[qubit], platform, qubit)
        update.sweetspot(results.sweetspot[qubit], platform, qubit)


resonator_flux = Protocol(_acquisition, _fit, _plot, _update)
"""ResonatorFlux Protocol object."""
