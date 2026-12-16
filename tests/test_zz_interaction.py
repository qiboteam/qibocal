import json

import numpy as np
import pytest
from conftest import TEST_FILE_DIR
from scipy import constants

from qibocal.protocols.ramsey.processing import fitting as ramsey_fitting
from qibocal.protocols.zz_interaction import jazz_fitting
from qibocal.protocols.zz_interaction.jazz_fitting import (
    AMPLITUDE_MIN_POINTS_JAZZ,
    _amplitude_window,
    jazz_fitting_process,
)
from qibocal.protocols.zz_interaction.utils import coupling_strength


def test_zz_coupling_fit():
    test_folder = TEST_FILE_DIR / "zz_fit_data"

    subfolders = [p for p in test_folder.iterdir() if p.is_dir()]
    for sub in subfolders:
        data_file = sub / "data.npz"
        results_file = str(sub / "results.json")
        numpy_data = np.load(data_file)

        with open(results_file) as file1:
            results = json.load(file1)

        if "jazz" in str(sub):
            for f in numpy_data.files:
                tq, cq = json.loads(f)
                dataset = numpy_data[f]

                times, signal, error, _, _ = zip(*dataset)
                times = np.asarray(times)
                signal = np.asarray(signal)
                error = np.asarray(error)

                popt, zz = jazz_fitting_process(
                    probs=signal,
                    delays=times,
                    err=error,
                )

                assert np.allclose(
                    results['"fitted_parameters"'][f],
                    popt,
                    rtol=2.5e-2,
                )

                assert np.isclose(results['"zz"'][f][0], zz[0], rtol=2.5e-2)

        else:
            signals_freqs: dict[tuple[int, int, str], float] = {}
            popts_dict: dict[tuple[int, int, str], list[float]] = {}
            targets, controls = set(), set()
            for f in numpy_data.files:
                dataset = numpy_data[f]
                times, signal, error, _, _ = zip(*dataset)
                times = np.asarray(times)
                signal = np.asarray(signal)
                error = np.asarray(error)

                targ_q, ctrl_q, control_status = json.loads(f)

                popt, perr = ramsey_fitting(times, signal, error)
                delta_fit = [
                    -popt[2] / (2 * np.pi) * constants.giga,
                    perr[2] * constants.giga / (2 * np.pi),
                ]

                signals_freqs[targ_q, ctrl_q, control_status] = delta_fit[0]
                popts_dict[targ_q, ctrl_q, control_status] = popt
                targets |= {targ_q}
                controls |= {ctrl_q}

            for tq, cq in zip(targets, controls):
                assert np.allclose(
                    results['"fitted_parameters"'][str([tq, cq])]['"I"'],
                    popts_dict[tq, cq, "I"],
                    rtol=2.5e-2,
                )
                assert np.allclose(
                    results['"fitted_parameters"'][str([tq, cq])]['"X"'],
                    popts_dict[tq, cq, "X"],
                    rtol=2.5e-2,
                )

                zz = signals_freqs[tq, cq, "X"] - signals_freqs[tq, cq, "I"]

                assert np.isclose(
                    results['"zz"'][str([tq, cq])][0],
                    zz,
                    rtol=2.5e-2,
                )


def test_jazz_fitting_flat_signal(mocker):
    """A flat signal is not fitted: its offset is the median, with no oscillation."""
    estimator = mocker.patch.object(jazz_fitting, "quinn_fernandes_algorithm")
    delays = np.linspace(0, 400, 21)
    probs = np.full_like(delays, 0.3)
    for fast_fit in (True, False):
        popt, zz = jazz_fitting_process(
            probs, delays, np.full_like(delays, 0.01), fast_fit=fast_fit
        )
        np.testing.assert_array_equal(popt, [0.3, 0.0, 0.0, 1])
        np.testing.assert_array_equal(zz, [0.0, 0.0])
    estimator.assert_not_called()


def _jazz_traces(ntraces: int, seed: int = 0):
    """Noisy damped sinusoids, with the delays shared by all traces."""
    rng = np.random.default_rng(seed)
    delays = np.linspace(20, 2000, 100)
    omega = 2 * np.pi * rng.uniform(0.5e-3, 5e-3, (ntraces, 1))
    amplitude = rng.uniform(0.1, 0.45, (ntraces, 1))
    decay = 1 / rng.uniform(500, 5000, (ntraces, 1))
    probs = 0.5 + amplitude * np.sin(omega * delays) * np.exp(-decay * delays)
    probs += rng.normal(0, 0.02, probs.shape)
    return probs, delays, np.full_like(probs, 0.02)


@pytest.mark.parametrize("fast_fit", [True, False])
def test_jazz_fitting_batch(fast_fit):
    """Fitting a batch of traces is equivalent to fitting them one at a time."""
    probs, delays, err = _jazz_traces(6)
    # a flat trace, mixed with the oscillating ones
    probs[2] = 0.3
    popt, zz = jazz_fitting_process(probs, delays, err, fast_fit=fast_fit)
    assert popt.shape == (6, 4)
    assert zz.shape == (6, 2)
    for i in range(len(probs)):
        popt_i, zz_i = jazz_fitting_process(probs[i], delays, err[i], fast_fit=fast_fit)
        # the batched frequency estimation iterates until all the traces converge
        np.testing.assert_allclose(popt[i], popt_i, rtol=1e-5)
        np.testing.assert_allclose(zz[i], zz_i, rtol=1e-5)
    np.testing.assert_array_equal(popt[2], [0.3, 0.0, 0.0, 1])
    np.testing.assert_array_equal(zz[2], [0.0, 0.0])

    # leading dimensions are preserved
    popt_2d, zz_2d = jazz_fitting_process(
        probs.reshape(2, 3, -1), delays, err.reshape(2, 3, -1), fast_fit=fast_fit
    )
    np.testing.assert_array_equal(popt_2d, popt.reshape(2, 3, 4))
    np.testing.assert_array_equal(zz_2d, zz.reshape(2, 3, 2))


def test_jazz_fitting_failure(mocker):
    """A failed fit yields NaN parameters, only for the failing trace."""
    curve_fit = jazz_fitting.curve_fit
    calls = []

    def flaky(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("Optimal parameters not found")
        return curve_fit(*args, **kwargs)

    mocker.patch.object(jazz_fitting, "curve_fit", side_effect=flaky)
    probs, delays, err = _jazz_traces(3)
    popt, zz = jazz_fitting_process(probs, delays, err)
    assert np.all(np.isnan(popt[1])) and np.all(np.isnan(zz[1]))
    assert np.all(np.isfinite(popt[[0, 2]])) and np.all(np.isfinite(zz[[0, 2]]))


# transmon-like parameters [Hz]
# (detuning -350 MHz, away from the resonances at +-200 MHz)
OMEGA1, OMEGA2, ALPHA = 4.0e9, 4.35e9, -200e6


def test_coupling_strength_inverts_zz():
    """The coupling reproduces the ZZ it was computed from."""
    g, g_error = coupling_strength(OMEGA1, OMEGA2, ALPHA, ALPHA, [50e3, 1e3])
    delta = OMEGA1 - OMEGA2
    zz = 2 * g**2 * (1 / (delta - ALPHA) - 1 / (delta + ALPHA))
    assert np.isclose(abs(zz), 50e3)
    assert np.isclose(g, 2.271e6, rtol=1e-3)
    assert np.isfinite(g_error) and g_error > 0


@pytest.mark.parametrize("zz", [[0.0, 0.0], [0.0, 1e3]])
def test_coupling_strength_vanishing_zz(zz):
    """A vanishing ZZ gives an error that cannot be propagated: a ValueError is raised."""
    with pytest.raises(ValueError, match="not finite"):
        coupling_strength(OMEGA1, OMEGA2, ALPHA, ALPHA, zz)


@pytest.mark.parametrize(
    ("omega1", "omega2", "alpha1", "alpha2"),
    [
        # detuning equal to the second anharmonicity
        (OMEGA2 + ALPHA, OMEGA2, ALPHA, ALPHA),
        # detuning opposite to the first anharmonicity
        (OMEGA2 - ALPHA, OMEGA2, ALPHA, ALPHA),
    ],
)
def test_coupling_strength_resonances(omega1, omega2, alpha1, alpha2):
    """At a resonance a term diverges and g vanishes: a ValueError is raised."""
    with pytest.raises(ValueError, match="resonance"):
        coupling_strength(omega1, omega2, alpha1, alpha2, [50e3, 1e3])


@pytest.mark.parametrize(
    ("omega1", "alpha1", "zz"),
    [
        (OMEGA1, ALPHA, [np.nan, 1e3]),
        (OMEGA1, ALPHA, [50e3, np.inf]),
        (OMEGA1, ALPHA, [np.inf, 0.0]),
        (np.nan, ALPHA, [50e3, 1e3]),
        # the two terms cancel: vanishing denominator, diverging coupling
        (OMEGA2, -ALPHA, [50e3, 1e3]),
    ],
)
def test_coupling_strength_not_finite(omega1, alpha1, zz):
    """Non-finite inputs or couplings are caught by the final finiteness check."""
    with pytest.raises(ValueError, match="not finite"):
        coupling_strength(omega1, OMEGA2, alpha1, ALPHA, zz)


def test_coupling_strength_uncalibrated_anharmonicity():
    with pytest.raises(ValueError, match="Anharmonicities are not estimated"):
        coupling_strength(OMEGA1, OMEGA2, 0, ALPHA, [50e3, 1e3])


def _amplitude_window_loop(delays, period):
    """Reference: extend the window by one period at a time.

    Periods are half-open, thus a delay lying at the end of a period belongs to the
    following one.
    """
    elapsed = delays - delays[0]
    periods = 1
    while True:
        window = elapsed < periods * period
        if np.count_nonzero(window) >= AMPLITUDE_MIN_POINTS_JAZZ or np.all(window):
            return window
        periods += 1


@pytest.mark.parametrize("ndelays", [5, AMPLITUDE_MIN_POINTS_JAZZ, 11, 37, 100])
def test_jazz_amplitude_window(ndelays):
    """The window is extended by whole periods, until it has enough points."""
    # integer delays [ns], scaled by their maximum, as in the fit
    delays = 20 * np.arange(ndelays)
    delays = delays / delays.max()
    step = delays[1] - delays[0]
    periods = np.concatenate(
        [
            # estimated periods, from shorter than a step to longer than the trace
            np.random.default_rng(0).uniform(step / 2, 2, 200),
            [10, np.inf],
        ]
    )
    windows = _amplitude_window(delays, periods)
    assert windows.shape == (len(periods), ndelays)
    for period, window in zip(periods, windows):
        expected = _amplitude_window_loop(delays, period)
        np.testing.assert_array_equal(window, expected, err_msg=f"period {period}")
        assert np.count_nonzero(window) >= min(ndelays, AMPLITUDE_MIN_POINTS_JAZZ)
