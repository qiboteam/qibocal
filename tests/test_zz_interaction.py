import json

import numpy as np
import pytest
from conftest import TEST_FILE_DIR
from scipy import constants

from qibocal.protocols.ramsey.processing import fitting as ramsey_fitting
from qibocal.protocols.zz_interaction.jazz import jazz_fitting_process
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
    estimator = mocker.patch(
        "qibocal.protocols.zz_interaction.jazz.quinn_fernandes_algorithm"
    )
    delays = np.linspace(0, 400, 21)
    probs = np.full_like(delays, 0.3)
    for fast_evaluation in (True, False):
        popt, zz = jazz_fitting_process(
            probs, delays, np.full_like(delays, 0.01), fast_evaluation=fast_evaluation
        )
        assert popt == [0.3, 0.0, 0.0, 1]
        assert zz == [0.0, 0.0]
    estimator.assert_not_called()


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
