r"""Resonator ring-down, from raw traces.

A rectangular probe drives the readout resonator on resonance, at the dressed
frequency of the prepared qubit state, and the transmitted field is acquired in
:attr:`AcquisitionType.RAW` well past the end of the probe. Once the drive is
off, the field emitted by the resonator is the only signal left, and its
envelope decays as

.. math::

    z(t) = c + A \, e^{-(\kappa / 2 + i \Delta) (t - t_\text{end})},

where :math:`c` is a constant baseline (e.g. a residual offset), :math:`A` a
complex amplitude, :math:`\Delta` the residual detuning between the probe and
the resonator, and :math:`t_\text{end}` the end of the probe at the digitizer.
The energy decays as :math:`|z - c|^2 \propto e^{-\kappa t}`.

The whole trace is fitted, the probe included, cf. :func:`fit_trace`: normalized to
the line, the transmitted field is :math:`o(t) = p(t) - R\,g(t)`, the same model
that the windowed s21 fit of :mod:`.resonator_scattering` averages over the
acquisition. Besides :math:`\kappa` and :math:`\Delta`, it thus measures the
coupling ratio :math:`Q_l/|Q_c|` and the Fano angle :math:`\phi`, which validate the
spectroscopy in the time domain. The ring-down alone, after the probe end, is still
fitted as a cross-check, and it is the main result with :attr:`mixture`.

The fits are variable projections: :math:`\kappa` and :math:`\Delta` are fitted
by least squares, while the complex amplitudes are solved linearly for each
trial. Optionally, a second component rotating at :math:`\Delta \pm 2\chi`
accounts for the population of the other qubit state, due to the state
preparation error or to qubit decay during the ring-down: both components decay
at the same rate :math:`\kappa / 2`, but they beat in the magnitude.

Technical notes:

- The trace is acquired from :data:`MINIMUM_TOF`, to see the probe arrival. The
  arrival is detected from the sharp step at the probe front, and the end of the
  probe follows from its duration.
- The traces are demodulated at the intermediate frequency in software, without
  filtering. They are then averaged over boxcar windows of an integer number of
  IF periods, which removes the residual ripple at multiples of the IF (e.g.
  from the IQ mixer image). A boxcar maps an exponential into an exponential
  with the same rate, so it does not bias :math:`\kappa`. The decimated samples
  are uncorrelated, which keeps the uncertainties meaningful.
- The first :attr:`ResonatorRingdownParameters.skip` ns after the probe end are
  excluded, to avoid the analog and digitizer response to the drive step.
- The raw traces are hardware-averaged, hence uncertainties are estimated from
  the scatter of the fit residuals.
- The Qblox scope is module-wide: one execution is performed for each qubit
  and state.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Pulse,
    PulseSequence,
    Rectangular,
)
from scipy.optimize import least_squares

from qibocal import update
from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.calibration import CalibrationPlatform
from qibocal.protocols.plotting import TIME_NS
from qibocal.protocols.signal_experiments.utils import _get_lo_frequency
from qibocal.protocols.utils import table_dict, table_html
from qibocal.update import replace

__all__ = ["fit_ringdown", "resonator_ringdown"]

MINIMUM_TOF = 28
"""Smallest acquisition delay [ns], such that the probe arrival is recorded."""
SCOPE_SAMPLES = 2**14
"""Length of the Qblox scope memory, in samples (1 GSps)."""

TraceType = np.dtype([("i", np.float64), ("q", np.float64)])
"""Raw demodulated trace."""
BACKGROUND = "background"
"""Key marking the reference traces, in :attr:`ResonatorRingdownData.data`."""


@dataclass
class ResonatorRingdownParameters(Parameters):
    """ResonatorRingdown runcard inputs."""

    duration: float = 2000
    """Probe duration [ns]."""
    ringdown: float = 2500
    """Acquisition time after the probe end [ns]."""
    amplitude: float | None = None
    """Probe amplitude. Default: the native readout one."""
    states: list[int] = field(default_factory=lambda: [0, 1])
    """Qubit states to prepare: the probe is at the dressed frequency of each."""
    detuning: float = 0.0
    """Probe detuning from the dressed frequency [Hz]."""
    skip: float = 40
    """Time excluded from the fit after the probe end [ns]."""
    fit_length: float | None = None
    """Length of the fit window [ns]. Default: until the end of the trace."""
    window: float | None = None
    """Boxcar length [ns] for the fit. Default: an integer number of IF periods.

    A window of :math:`1/f_s` nulls a spurious tone at an offset :math:`f_s` from the
    probe frequency.
    """
    mixture: bool = False
    """Fit a second component rotating at the other state's detuning ±2χ.

    It accounts for the population of the other qubit state, at the price of two more
    free amplitudes, which are poorly constrained unless the traces are well averaged.
    """
    background: bool = True
    """Acquire a reference trace with a zero probe amplitude, and subtract it.

    It removes any background which is phase-locked to the sequence, e.g. spurious
    tones and offsets, at the price of one more execution per trace.
    """

    def __post_init__(self):
        total = MINIMUM_TOF + self.duration + self.ringdown
        if total > SCOPE_SAMPLES:
            raise ValueError(
                f"Acquisition of {total} ns exceeds the scope memory "
                f"({SCOPE_SAMPLES} samples at 1 GSps)."
            )
        if any(s not in (0, 1) for s in self.states):
            raise ValueError("`states` may only contain 0 and 1.")


@dataclass
class ResonatorRingdownResults(Results):
    """ResonatorRingdown outputs."""

    kappa: dict[QubitId, list[float]]
    """Linewidth κ/2π [Hz] and its uncertainty, from all the states."""
    kappa_state: dict[tuple[QubitId, int], list[float]]
    """Linewidth κ/2π [Hz] and its uncertainty, for each state."""
    detuning: dict[tuple[QubitId, int], list[float]]
    """Residual detuning Δ/2π [Hz] of the probe from the resonator."""
    t_end: dict[tuple[QubitId, int], float]
    """Probe end at the digitizer [ns], from the acquisition start."""
    chi2: dict[tuple[QubitId, int], float]
    """Reduced χ² of the ring-down fit, with the noise from the pre-arrival baseline."""
    fit: dict[tuple[QubitId, int], list[float]] = field(default_factory=dict)
    """Fitted complex amplitudes, as [re, im] pairs: A, A_mix, c."""
    rotations: dict[tuple[QubitId, int], list[float]] = field(default_factory=dict)
    """Fixed rotations [Hz] of the fitted components."""
    kappa_tail: dict[tuple[QubitId, int], list[float]] = field(default_factory=dict)
    """Linewidth κ/2π [Hz] and its uncertainty, from the ring-down alone.

    The main result with :attr:`ResonatorRingdownData.mixture`, otherwise a
    cross-check of the fit of the whole trace.
    """
    coupling: dict[tuple[QubitId, int], list[float]] = field(default_factory=dict)
    """Coupling ratio :math:`Q_l/|Q_c|`, Fano angle :math:`\\phi` [rad], and their
    uncertainties, from the whole trace, cf. :func:`fit_trace`."""
    trace_fit: dict[tuple[QubitId, int], list[float]] = field(default_factory=dict)
    """Fit of the whole trace: κ/2π, Δ/2π [Hz], probe arrival [ns], rise time [ns],
    and the complex amplitudes A, A c_R, c as [re, im] pairs, cf. :func:`fit_trace`."""
    time_of_flight: dict[QubitId, float] = field(default_factory=dict)
    """Arrival of the probe front at the digitizer [ns], averaged over the states.

    It is measured from the probe start, as in :mod:`.time_of_flight_readout`.
    """

    def __contains__(self, key: QubitId):
        return key in self.kappa


@dataclass
class ResonatorRingdownData(Data):
    """ResonatorRingdown acquisition outputs."""

    sampling_rate: float
    """ADC sampling rate [GSps]."""
    duration: float
    """Probe duration [ns]."""
    skip: float
    """Time excluded from the fit after the probe end [ns]."""
    fit_length: float | None
    """Length of the fit window [ns]."""
    mixture: bool
    """Whether to fit the other state's component."""
    window: float | None = None
    """Boxcar length [ns]."""
    intermediate_frequency: dict[tuple[QubitId, int], float] = field(
        default_factory=dict
    )
    """Probe IF [Hz] for each qubit and state."""
    two_chi: dict[QubitId, float] = field(default_factory=dict)
    """Dressed frequency difference f_0 - f_1 [Hz], when calibrated."""
    data: dict[tuple, npt.NDArray[TraceType]] = field(default_factory=dict)
    """Demodulated traces, from the acquisition start (:data:`MINIMUM_TOF`).

    The keys are ``(qubit, state)``, and ``(qubit, state, BACKGROUND)`` for the
    reference traces, acquired with a zero probe amplitude.
    """

    @property
    def traces(self) -> list[tuple[QubitId, int]]:
        """Keys of the probe traces."""
        return [key for key in self.data if len(key) == 2]

    def signal(self, key: tuple[QubitId, int]) -> npt.NDArray[TraceType]:
        """Trace of ``key``, with the background subtracted when available."""
        trace = self.data[key]
        background = self.data.get((*key, BACKGROUND))
        if background is None:
            return trace
        out = np.empty(len(trace), dtype=TraceType)
        for c in ("i", "q"):
            out[c] = trace[c] - background[c]
        return out


def _acquisition(
    params: ResonatorRingdownParameters,
    platform: CalibrationPlatform,
    targets: list[QubitId],
) -> ResonatorRingdownData:
    """Raw traces of an on-resonance probe and of the following ring-down."""
    assert platform.sampling_rate is not None
    data = ResonatorRingdownData(
        sampling_rate=platform.sampling_rate,
        duration=params.duration,
        skip=params.skip,
        fit_length=params.fit_length,
        mixture=params.mixture,
        window=params.window,
    )
    for qubit in targets:
        natives = platform.natives.single_qubit[qubit]
        resonator = platform.calibration.single_qubits[qubit].resonator
        dressed = resonator.dressed_frequencies
        if 0 in dressed and 1 in dressed:
            data.two_chi[qubit] = dressed[0] - dressed[1]
        ro_channel, ro_pulse = natives.MZ()[0]
        amplitude = (
            params.amplitude
            if params.amplitude is not None
            else ro_pulse.probe.amplitude
        )
        readout = replace(
            ro_pulse,
            probe=Pulse(
                duration=params.duration,
                amplitude=amplitude,
                envelope=Rectangular(),
            ),
            acquisition=replace(
                ro_pulse.acquisition, duration=params.duration + params.ringdown
            ),
        )
        lo = _get_lo_frequency(platform, qubit)
        for state in params.states:
            frequency = dressed.get(state)
            if frequency is None:
                frequency = platform.config(platform.qubits[qubit].probe).frequency
            frequency += params.detuning
            sequence = PulseSequence()
            if state == 1:
                sequence += natives.RX() | [(ro_channel, readout)]
            else:
                sequence.append((ro_channel, readout))
            # RAW acquisitions use one scope per module: one execution per trace
            sequences = [sequence]
            if params.background:
                silent = replace(
                    readout, probe=replace(readout.probe, amplitude=0.0)
                ).new()
                reference = PulseSequence()
                if state == 1:
                    reference += natives.RX() | [(ro_channel, silent)]
                else:
                    reference.append((ro_channel, silent))
                sequences.append(reference)
            results = platform.execute(
                sequences,
                nshots=params.nshots,
                relaxation_time=params.relaxation_time,
                acquisition_type=AcquisitionType.RAW,
                averaging_mode=AveragingMode.CYCLIC,
                updates=[
                    {
                        platform.qubits[qubit].acquisition: {"delay": MINIMUM_TOF},
                        platform.qubits[qubit].probe: {"frequency": frequency},
                    }
                ],
            )
            trace = np.asarray(results[readout.id])
            data.intermediate_frequency[qubit, state] = frequency - lo
            data.register_qubit(
                TraceType,
                (qubit, state),
                {"i": trace[..., 0], "q": trace[..., 1]},
            )
            if params.background:
                ref = np.asarray(results[silent.id])
                bg = np.empty(len(ref), dtype=TraceType)
                bg["i"], bg["q"] = ref[..., 0], ref[..., 1]
                data.data[qubit, state, BACKGROUND] = bg
    return data


def boxcar(z: npt.NDArray, window: int) -> npt.NDArray:
    """Average ``z`` over consecutive, non-overlapping windows."""
    n = len(z) // window
    return z[: n * window].reshape(n, window).mean(axis=1)


def if_window(intermediate_frequency: float, sampling_rate: float, minimum: int = 8):
    """Samples spanning an integer number of IF periods, at least ``minimum``."""
    if intermediate_frequency == 0:
        return minimum
    period = sampling_rate * 1e9 / abs(intermediate_frequency)
    periods = max(1, int(np.ceil(minimum / period)))
    return max(1, round(periods * period))


def probe_arrival(
    z: npt.NDArray, baseline: int = 50, smooth: int = 36, hold: int = 50
) -> int:
    """Index of the probe arrival: the first sample past half the maximum step.

    On resonance, the transmitted field jumps to the full input at the probe front,
    and only later drops into the resonance dip, while the ring-down starts from at
    most the same level. Hence the first crossing of half the maximum is the front.

    The complex trace is smoothed with a centered moving average of ``smooth``
    samples, before taking its magnitude, so that the noise is not rectified, and
    the crossing has to persist for ``hold`` samples.
    """
    level = z[:baseline].mean()
    kernel = np.ones(smooth) / smooth
    step = np.abs(np.convolve(z - level, kernel, mode="same"))
    above = step > step[smooth:-smooth].max() / 2
    persistent = np.convolve(above, np.ones(hold), mode="full")[hold - 1 :] >= hold
    return int(np.flatnonzero(persistent)[0])


def _design(t, kappa, detuning, rotations):
    s = np.pi * kappa + 2j * np.pi * detuning
    cols = [np.exp(-(s + 2j * np.pi * r) * t) for r in rotations]
    cols.append(np.ones_like(t, dtype=complex))
    return np.stack(cols, axis=1)


def fit_ringdown(
    t: npt.NDArray,
    z: npt.NDArray,
    kappa0: float,
    rotations: tuple[float, ...] = (0.0,),
    sigma: float | None = None,
) -> dict:
    r"""Fit a complex ring-down by variable projection.

    The model is :math:`c + \sum_k A_k e^{-(\kappa/2 + i(\Delta + r_k)) t}`, with
    time ``t`` [s], angular quantities in Hz, the extra rotations :math:`r_k`
    fixed, and the complex amplitudes :math:`A_k, c` linear.

    Args:
        t: sample times [s], from the probe end.
        z: complex samples.
        kappa0: initial linewidth κ/2π [Hz].
        rotations: fixed frequency offsets of the components [Hz]; the first one is
            the main component, and should be 0.
        sigma: noise per real quadrature. Default: from the fit residuals.

    Returns:
        Fitted linewidth κ/2π and detuning Δ/2π [Hz], their uncertainties, the
        linear amplitudes, and the reduced χ².
    """
    scale = np.abs(z).max()
    zs = z / scale

    def linear(x):
        m = _design(t, x[0] * kappa0, x[1] * kappa0, rotations)
        amps, *_ = np.linalg.lstsq(m, zs, rcond=None)
        return m, amps

    def resid(x):
        m, amps = linear(x)
        r = m @ amps - zs
        return np.concatenate([r.real, r.imag])

    # with several components, bound the main detuning to half their minimum
    # separation, such that they can not be exchanged
    extra = [abs(r) for r in rotations[1:] if r != 0]
    dmax = min(extra) / 2 / kappa0 if extra else np.inf
    lower, upper = [1e-3, -dmax], [np.inf, dmax]
    # coarse scan of the detuning, to avoid local minima of the rotation
    best = None
    for d0 in np.linspace(-1, 1, 9):
        d0 = float(np.clip(d0, -0.9 * dmax, 0.9 * dmax))
        sol = least_squares(resid, [1.0, d0], x_scale=[0.1, 0.1], bounds=(lower, upper))
        if best is None or sol.cost < best.cost:
            best = sol
    sol = best
    n_par = 2 + 2 * (len(rotations) + 1)
    dof = 2 * len(t) - n_par
    r = sol.fun
    s2 = np.sum(r**2) / dof
    noise2 = (sigma / scale) ** 2 if sigma is not None else s2
    # variable projection: the Jacobian of the projected residuals gives the
    # covariance of the nonlinear parameters
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * noise2
    err = np.sqrt(np.diag(cov)) * kappa0
    _, amps = linear(sol.x)
    return {
        "kappa": sol.x[0] * kappa0,
        "kappa_err": err[0],
        "detuning": sol.x[1] * kappa0,
        "detuning_err": err[1],
        "amplitudes": amps * scale,
        "chi2": s2 / noise2 if sigma is not None else 1.0,
        "residual_sigma": np.sqrt(s2) * scale,
    }


def _bin_columns(lo, hi, arrival, duration, kappa, detuning):
    """Averages over ``[lo, hi]`` [s] of the probe, of the resonator response, and of 1.

    The probe arrives at ``arrival`` and lasts ``duration`` [s]. The resonator response
    is :math:`R\\,g(t)` with :math:`R = \\pi\\kappa / s`, i.e. the steady resonant term
    of the s21 model for :math:`Q_l/|Q_c| e^{i\\phi} = 1`, cf. :func:`fit_trace`.
    """

    def int_exp(a, b):
        # int_a^b e^{-s u} du, zero where b <= a
        out = (np.exp(-s * a) - np.exp(-s * np.maximum(a, b))) / s
        return np.where(b > a, out, 0)

    s = np.pi * kappa + 2j * np.pi * detuning
    u1, u2 = lo - arrival, hi - arrival
    width = hi - lo
    a, b = np.clip(u1, 0, duration), np.clip(u2, 0, duration)
    probe = (b - a) / width
    during = (b - a) - int_exp(a, b)
    a, b = np.maximum(u1, duration), np.maximum(u2, duration)
    after = -np.expm1(-s * duration) * np.exp(s * duration) * int_exp(a, b)
    response = (during + after) / width * (np.pi * kappa / s)
    return np.stack([probe, -response, np.ones_like(probe)], axis=1)


def _trace_design(
    samples, window, sampling_rate, arrival, duration, kappa, detuning, rise
):
    """Design matrix of :func:`fit_trace`, for the boxcar bins of ``window`` samples.

    The model is evaluated per sample, filtered by a first-order response of time
    constant ``rise`` [s], which rounds the edges as the analog chain and the digitizer
    do, and averaged over the bins.
    """
    dt = 1e-9 / sampling_rate
    t = np.arange(samples) * dt
    m = _bin_columns(t, t + dt, arrival, duration, kappa, detuning)
    if rise > 0:
        kernel = np.exp(-np.arange(int(np.ceil(10 * rise / dt))) * dt / rise)
        kernel /= kernel.sum()
        m = np.stack(
            [np.convolve(m[:, i], kernel)[:samples] for i in range(m.shape[1])], axis=1
        )
    n = samples // window
    return m[: n * window].reshape(n, window, m.shape[1]).mean(axis=1)


def fit_trace(
    z: npt.NDArray,
    sampling_rate: float,
    duration: float,
    window: int,
    arrival: float,
    kappa0: float,
    sigma: float | None = None,
) -> dict:
    r"""Fit the whole trace, probe on and off.

    Normalized to the line, the transmitted field of a notch resonator is
    :math:`o(t) = p(t) - R\,g(t)`: the probe :math:`p`, 1 while it is on, and the
    build-up and decay of the resonator :math:`g`, i.e. :math:`1 - e^{-s	au}` during
    the probe and :math:`(1 - e^{-sT}) e^{-s(	au - T)}` after it, with
    :math:`	au` the time from the probe arrival and :math:`s = \kappa/2 + i\Delta`.
    The steady resonant term is :math:`R = c_R \, (\kappa/2)/s`, with
    :math:`c_R = (Q_l/|Q_c|) e^{i\phi}`, as in the s21 model. The trace is

    .. math::

        z = A \, p - A c_R rac{\kappa/2}{s} g + c,

    through a first-order response of rise time :math:`t_r`, which rounds the edges,
    and averaged over boxcar bins. :math:`A, c_R, c` are complex and linear, while
    :math:`\kappa, \Delta`, the arrival and :math:`t_r` are fitted by variable
    projection. The edges are needed to determine the arrival, which is otherwise
    degenerate with :math:`A` and :math:`c_R`.

    Args:
        z: complex demodulated samples, from the acquisition start.
        sampling_rate: [GSps].
        duration: probe duration [ns].
        window: boxcar length [samples].
        arrival: initial probe arrival [ns], from the acquisition start.
        kappa0: initial linewidth κ/2π [Hz].
        sigma: noise per real quadrature, per bin. Default: from the residuals.

    Returns:
        κ/2π, Δ/2π [Hz], arrival and rise time [ns], :math:`Q_l/|Q_c|`, :math:`\phi`,
        their uncertainties, the linear amplitudes, and the reduced χ².
    """
    zb = boxcar(z, window)
    scale = np.abs(zb).max()
    zs = zb / scale

    def design(x):
        return _trace_design(
            len(z),
            window,
            sampling_rate,
            x[2] * 1e-9,
            duration * 1e-9,
            x[0] * kappa0,
            x[1] * kappa0,
            abs(x[3]) * 1e-9,
        )

    def projected(x):
        m = design(x)
        amps, *_ = np.linalg.lstsq(m, zs, rcond=None)
        r = m @ amps - zs
        return np.concatenate([r.real, r.imag])

    best = None
    for d0 in np.linspace(-1, 1, 5):
        sol = least_squares(
            projected, [1.0, d0, arrival, 5.0], x_scale=[0.1, 0.1, 1.0, 1.0]
        )
        if best is None or sol.cost < best.cost:
            best = sol
    amps, *_ = np.linalg.lstsq(design(best.x), zs, rcond=None)
    ratio = amps[1] / amps[0]
    x0 = np.concatenate(
        [best.x, [amps[0].real, amps[0].imag, ratio.real, ratio.imag]]
        + [[amps[2].real, amps[2].imag]]
    )

    def residuals(x):
        a, c_r, c = complex(*x[4:6]), complex(*x[6:8]), complex(*x[8:10])
        r = design(x) @ np.array([a, a * c_r, c]) - zs
        return np.concatenate([r.real, r.imag])

    # all the parameters, for their covariance
    sol = least_squares(
        residuals, x0, x_scale=[0.1, 0.1, 1, 1, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01]
    )
    dof = sol.fun.size - x0.size
    s2 = np.sum(sol.fun**2) / dof
    noise2 = s2 if sigma is None else (sigma / scale) ** 2
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * noise2
    x = sol.x
    c_r = complex(*x[6:8])
    # |c_R| and arg c_R, from the covariance of its real and imaginary parts
    jac = np.array(
        [
            np.array([c_r.real, c_r.imag]) / abs(c_r),
            np.array([-c_r.imag, c_r.real]) / abs(c_r) ** 2,
        ]
    )
    polar = jac @ cov[6:8, 6:8] @ jac.T
    a = complex(*x[4:6]) * scale
    return {
        "kappa": x[0] * kappa0,
        "kappa_err": np.sqrt(cov[0, 0]) * kappa0,
        "detuning": x[1] * kappa0,
        "detuning_err": np.sqrt(cov[1, 1]) * kappa0,
        "arrival": x[2],
        "rise": abs(x[3]),
        "coupling": float(abs(c_r)),
        "coupling_err": float(np.sqrt(polar[0, 0])),
        "phi": float(np.angle(c_r)),
        "phi_err": float(np.sqrt(polar[1, 1])),
        "amplitudes": np.array([a, a * c_r, complex(*x[8:10]) * scale]),
        "chi2": s2 / noise2,
    }


def analyse_trace(
    trace: npt.NDArray,
    sampling_rate: float,
    duration: float,
    intermediate_frequency: float,
    skip: float,
    fit_length: float | None = None,
    rotations: tuple[float, ...] = (0.0,),
    kappa0: float = 0.5e6,
    window: float | None = None,
) -> dict:
    """Locate the probe end in a raw demodulated trace, and fit its ring-down.

    ``window`` [ns] overrides the boxcar length, e.g. to null a spurious tone at
    ``1 / window``. By default, it spans an integer number of IF periods.
    """
    z = trace["i"] + 1j * trace["q"]
    t_ns = MINIMUM_TOF + np.arange(len(z)) / sampling_rate
    arrival = probe_arrival(z)
    t_end = t_ns[arrival] + duration
    start = t_end + skip
    stop = t_ns[-1] if fit_length is None else start + fit_length
    win = (
        if_window(intermediate_frequency, sampling_rate)
        if window is None
        else max(1, round(window * sampling_rate))
    )
    zb = boxcar(z, win)
    tb = boxcar(t_ns, win)
    # noise per quadrature, from the averaged baseline before the arrival
    pre = boxcar(z[: max(arrival - win, win)], win)
    sigma = float(np.sqrt(0.5 * np.var(pre - pre.mean()))) if len(pre) > 3 else None
    mask = (tb >= start) & (tb <= stop)
    tf = (tb[mask] - t_end) * 1e-9
    res = fit_ringdown(tf, zb[mask], kappa0, rotations=rotations, sigma=sigma)
    res["rotations"] = rotations
    if len(rotations) > 1:
        # the sign of the extra rotation depends on the demodulation convention
        flipped = tuple(-r for r in rotations)
        alt = fit_ringdown(tf, zb[mask], kappa0, rotations=flipped, sigma=sigma)
        if alt["residual_sigma"] < res["residual_sigma"]:
            res = alt
            res["rotations"] = flipped
    res["t_end"] = float(t_end)
    res["arrival"] = float(t_ns[arrival])
    res["window"] = win
    res["sigma"] = sigma
    return res


def analyse_full_trace(
    trace: npt.NDArray,
    sampling_rate: float,
    duration: float,
    window: int,
    arrival: float,
    kappa0: float,
    sigma: float | None,
) -> dict:
    """Fit the whole trace, cf. :func:`fit_trace`, from the results of
    :func:`analyse_trace`: its boxcar ``window``, the probe ``arrival`` [ns] and the
    noise per bin ``sigma``."""
    z = trace["i"] + 1j * trace["q"]
    res = fit_trace(
        z, sampling_rate, duration, window, arrival - MINIMUM_TOF, kappa0, sigma
    )
    res["arrival"] += MINIMUM_TOF
    return res


def _fit(data: ResonatorRingdownData) -> ResonatorRingdownResults:
    """Fit κ from each trace, and combine the states.

    The whole trace is fitted, cf. :func:`fit_trace`, starting from the fit of the
    ring-down alone, which is the result with a ``mixture``, or if the former fails.
    """
    kappa_state, detuning, t_end, chi2, amps, rots = {}, {}, {}, {}, {}, {}
    kappa_tail, coupling, trace_fit = {}, {}, {}
    arrivals: dict[QubitId, list[float]] = {}
    for qubit, state in data.traces:
        trace = data.signal((qubit, state))
        two_chi = data.two_chi.get(qubit)
        rotations = (0.0,)
        if data.mixture and two_chi is not None:
            # the other state's resonance, seen from the probe of this one:
            # f_1 = f_0 - 2χ, hence an extra rotation ±2χ in the demodulated frame
            rotations = (0.0, two_chi if state == 0 else -two_chi)
        try:
            res = analyse_trace(
                trace,
                data.sampling_rate,
                data.duration,
                data.intermediate_frequency[qubit, state],
                data.skip,
                data.fit_length,
                rotations,
                window=data.window,
            )
        except (ValueError, np.linalg.LinAlgError, IndexError):
            continue
        kappa_tail[qubit, state] = [res["kappa"], res["kappa_err"]]
        tail = res
        if not data.mixture:
            try:
                res = analyse_full_trace(
                    trace,
                    data.sampling_rate,
                    data.duration,
                    tail["window"],
                    tail["arrival"],
                    tail["kappa"],
                    tail["sigma"],
                )
            except (ValueError, np.linalg.LinAlgError):
                res = tail
            else:
                coupling[qubit, state] = [
                    res["coupling"],
                    res["coupling_err"],
                    res["phi"],
                    res["phi_err"],
                ]
                trace_fit[qubit, state] = [
                    res["kappa"],
                    res["detuning"],
                    res["arrival"],
                    res["rise"],
                ] + [v for a in res["amplitudes"] for v in (a.real, a.imag)]
        kappa_state[qubit, state] = [res["kappa"], res["kappa_err"]]
        detuning[qubit, state] = [res["detuning"], res["detuning_err"]]
        t_end[qubit, state] = tail["t_end"]
        arrivals.setdefault(qubit, []).append(tail["arrival"])
        chi2[qubit, state] = res["chi2"]
        amps[qubit, state] = [
            [float(a.real), float(a.imag)] for a in tail["amplitudes"]
        ]
        rots[qubit, state] = [float(r) for r in tail["rotations"]]

    kappa = {}
    for qubit in {q for q, _ in kappa_state}:
        values = np.array([v for (q, _), v in kappa_state.items() if q == qubit])
        w = 1 / values[:, 1] ** 2
        mean = float(np.sum(w * values[:, 0]) / np.sum(w))
        kappa[qubit] = [mean, float(1 / np.sqrt(np.sum(w)))]
    return ResonatorRingdownResults(
        kappa=kappa,
        kappa_state=kappa_state,
        detuning=detuning,
        t_end=t_end,
        chi2=chi2,
        fit=amps,
        rotations=rots,
        kappa_tail=kappa_tail,
        coupling=coupling,
        trace_fit={k: [float(v) for v in vals] for k, vals in trace_fit.items()},
        time_of_flight={q: float(np.mean(a)) for q, a in arrivals.items()},
    )


def _plot(data: ResonatorRingdownData, target: QubitId, fit: ResonatorRingdownResults):
    """Trace magnitudes, linear and logarithmic, with the fitted ring-down."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12)
    report = ""
    colors = {0: "royalblue", 1: "firebrick"}
    rows = []
    for qubit, state in data.traces:
        if qubit != target:
            continue
        trace = data.signal((qubit, state))
        z = trace["i"] + 1j * trace["q"]
        t = MINIMUM_TOF + np.arange(len(z)) / data.sampling_rate
        win = (
            if_window(data.intermediate_frequency[qubit, state], data.sampling_rate)
            if data.window is None
            else max(1, round(data.window * data.sampling_rate))
        )
        zb, tb = boxcar(z, win), boxcar(t, win)
        for col in (1, 2):
            fig.add_trace(
                go.Scatter(
                    x=tb,
                    y=np.abs(zb),
                    mode="lines",
                    line={"color": colors[state], "width": 1},
                    name=f"|{state}⟩",
                    legendgroup=str(state),
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
        if fit is not None and (qubit, state) in fit.trace_fit:
            k, d, arrival, rise, *parts = fit.trace_fit[qubit, state]
            amps = np.array(parts[0::2]) + 1j * np.array(parts[1::2])
            design = _trace_design(
                len(z),
                win,
                data.sampling_rate,
                (arrival - MINIMUM_TOF) * 1e-9,
                data.duration * 1e-9,
                k,
                d,
                rise * 1e-9,
            )
            model = design @ amps
            for col in (1, 2):
                fig.add_trace(
                    go.Scatter(
                        x=tb[: len(model)],
                        y=np.abs(model),
                        mode="lines",
                        line={"color": "black", "dash": "dash", "width": 1.5},
                        name=f"fit |{state}⟩",
                        legendgroup=f"fit {state}",
                        showlegend=col == 1,
                    ),
                    row=1,
                    col=col,
                )
            rows.append((state, k, fit.kappa_state[qubit, state][1], d, arrival))
        elif fit is not None and (qubit, state) in fit.kappa_state:
            k, _ = fit.kappa_state[qubit, state]
            d, _ = fit.detuning[qubit, state]
            te = fit.t_end[qubit, state]
            rot = fit.rotations[qubit, state]
            amps = np.array([a[0] + 1j * a[1] for a in fit.fit[qubit, state]])
            tt = tb[tb >= te + data.skip]
            m = _design((tt - te) * 1e-9, k, d, rot)
            fig.add_trace(
                go.Scatter(
                    x=tt,
                    y=np.abs(m @ amps),
                    mode="lines",
                    line={"color": "black", "dash": "dash", "width": 1.5},
                    name=f"fit |{state}⟩",
                ),
                row=1,
                col=2,
            )
            rows.append((state, k, fit.kappa_state[qubit, state][1], d, te))
    fig.update_xaxes(title_text=TIME_NS)
    fig.update_yaxes(title_text="|z| [a.u.]", row=1, col=1)
    fig.update_yaxes(title_text="|z| [a.u.]", type="log", row=1, col=2)
    if fit is not None and target in fit.kappa:
        names, values = [], []
        for state, k, ek, d, te in rows:
            key = (target, state)
            names += [f"κ/2π |{state}⟩ [kHz]", f"Δ/2π |{state}⟩ [kHz]"]
            values += [f"{k / 1e3:.1f} ± {ek / 1e3:.1f}", f"{d / 1e3:.1f}"]
            if key in fit.coupling:
                ratio, eratio, phi, ephi = fit.coupling[key]
                rise = fit.trace_fit[key][3]
                kt, ekt = fit.kappa_tail[key]
                names += [
                    f"Q_l/|Q_c| |{state}⟩",
                    f"φ |{state}⟩ [rad]",
                    f"κ/2π, ring-down only |{state}⟩ [kHz]",
                    f"Probe arrival, rise time |{state}⟩ [ns]",
                ]
                values += [
                    f"{ratio:.4f} ± {eratio:.4f}",
                    f"{phi:+.3f} ± {ephi:.3f}",
                    f"{kt / 1e3:.1f} ± {ekt / 1e3:.1f}",
                    f"{te:.1f}, {rise:.1f}",
                ]
            else:
                names.append(f"Probe end |{state}⟩ [ns]")
                values.append(f"{te:.0f}")
            names.append(f"Reduced χ² |{state}⟩")
            values.append(f"{fit.chi2[key]:.2f}")
        k, ek = fit.kappa[target]
        names.append("κ/2π [kHz]")
        values.append(f"{k / 1e3:.1f} ± {ek / 1e3:.1f}")
        report = table_html(table_dict(target, names, values))
    return [fig], report


def _update(
    results: ResonatorRingdownResults, platform: CalibrationPlatform, target: QubitId
):
    update.resonator_linewidth(results.kappa[target][0], platform, target)
    if target in results.time_of_flight:
        update.time_of_flight(results.time_of_flight[target], platform, target)


resonator_ringdown = Protocol(_acquisition, _fit, _plot, _update)
"""ResonatorRingdown Protocol object."""
