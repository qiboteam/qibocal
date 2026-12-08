"""Tests for the coupler JAZZ protocol."""

import logging

import numpy as np
import pytest

from qibocal.calibration.calibration import CouplerCalibration
from qibocal.protocols import PROTOCOLS
from qibocal.protocols.couplers import jazz
from qibocal.protocols.couplers.jazz import (
    CouplerJAZZParameters,
    CouplerJAZZResults,
    _acquisition,
    _fit,
    _plot,
    _update,
    coupler_jazz,
    find_nulling_point,
)
from qibocal.protocols.utils import to_range
from qibocal.protocols.zz_interaction.utils import coupling_strength

PAIR = (0, 1)
COUPLER = 1

PARAMETERS = {
    "delay": [0, 400, 20],
    "coupler_offset": [-0.1, 0.1, 0.05],
    "nshots": 100,
}


@pytest.fixture
def coupler_platform(platform):
    """Mock platform with the coupler linked to the qubit pair."""
    platform.calibration.two_qubits[PAIR].coupler = COUPLER
    platform.calibration.couplers[COUPLER] = CouplerCalibration()
    return platform


def test_coupler_jazz_registration():
    assert PROTOCOLS["coupler_jazz"] is coupler_jazz


def test_coupler_jazz(coupler_platform):
    params = CouplerJAZZParameters.load(PARAMETERS)
    data = _acquisition(params, coupler_platform, [PAIR])

    offsets = np.arange(*to_range(PARAMETERS["coupler_offset"]))
    np.testing.assert_allclose(data.pair_offsets(PAIR), offsets)
    assert len(data[PAIR]) == len(offsets) * len(data.delays)

    results = _fit(data)
    null_bias, *null_zz = results.nulling_point[PAIR]
    assert null_bias in data.pair_offsets(PAIR)
    assert [null_bias, *null_zz] in results.zz[PAIR]

    figures, report = _plot(data, PAIR, results)
    assert len(figures) == 1
    assert report

    _update(results, coupler_platform, PAIR)
    coupler_flux = coupler_platform.couplers[COUPLER].flux
    assert coupler_platform.config(coupler_flux).offset == null_bias
    assert coupler_platform.calibration.couplers[COUPLER].idle_bias == null_bias
    # the mock platform has calibrated anharmonicities: the coupling is computed
    qubits = coupler_platform.calibration.single_qubits
    expected = coupling_strength(
        omega1=coupler_platform.config(coupler_platform.qubits[0].drive).frequency,
        omega2=coupler_platform.config(coupler_platform.qubits[1].drive).frequency,
        anharmonicity1=qubits[0].qubit.anharmonicity,
        anharmonicity2=qubits[1].qubit.anharmonicity,
        zz=null_zz,
    )
    assert coupler_platform.calibration.two_qubits[PAIR].coupling == expected


def test_coupler_jazz_without_coupler(platform):
    params = CouplerJAZZParameters.load(PARAMETERS)
    with pytest.raises(ValueError, match="Coupler ID"):
        _acquisition(params, platform, [PAIR])


def test_coupler_jazz_update_without_nulling_point(coupler_platform, caplog):
    """A pair whose fits all failed is skipped, leaving the platform unchanged."""
    coupler_flux = coupler_platform.couplers[COUPLER].flux
    offset = coupler_platform.config(coupler_flux).offset
    calibration = coupler_platform.calibration.model_copy(deep=True)

    with caplog.at_level(logging.WARNING, logger="qibocal.config"):
        _update(CouplerJAZZResults(), coupler_platform, PAIR)

    assert "No nulling point" in caplog.text
    assert coupler_platform.config(coupler_flux).offset == offset
    assert coupler_platform.calibration == calibration


def test_coupler_jazz_partial_fit_failure(coupler_platform, mocker):
    """Offsets whose fit fails are skipped, and the nulling point is still found."""
    data = _acquisition(
        CouplerJAZZParameters.load(PARAMETERS), coupler_platform, [PAIR]
    )
    failing = data.pair_offsets(PAIR)[1]
    original = jazz.jazz_fitting_process
    calls = iter(data.pair_offsets(PAIR))

    def fitting(**kwargs):
        if next(calls) == failing:
            raise RuntimeError("fit failed")
        return original(**kwargs)

    mocker.patch.object(jazz, "jazz_fitting_process", side_effect=fitting)
    results = _fit(data)

    fitted = [zz[0] for zz in results.zz[PAIR]]
    assert failing not in fitted
    assert len(fitted) == len(data.pair_offsets(PAIR)) - 1
    assert results.nulling_point[PAIR][0] in fitted


def test_coupler_jazz_without_anharmonicity(coupler_platform, caplog):
    """Without anharmonicities the bias is updated, but not the coupling."""
    # an unset 1-2 transition frequency means an uncalibrated anharmonicity
    for qubit in PAIR:
        coupler_platform.calibration.single_qubits[qubit].qubit.frequency_12 = None
    data = _acquisition(
        CouplerJAZZParameters.load(PARAMETERS), coupler_platform, [PAIR]
    )
    results = _fit(data)
    coupling = coupler_platform.calibration.two_qubits[PAIR].coupling
    with caplog.at_level(logging.WARNING, logger="qibocal.config"):
        _update(results, coupler_platform, PAIR)

    null_bias = results.nulling_point[PAIR][0]
    assert coupler_platform.calibration.couplers[COUPLER].idle_bias == null_bias
    assert "Coupling strength for pair" in caplog.text
    assert coupler_platform.calibration.two_qubits[PAIR].coupling == coupling


def test_find_nulling_point_negative_frequency():
    # [offset, amplitude, frequency]: a large negative frequency is not the slowest
    popts = {
        -0.1: [0.5, 0.0, -3.0],
        0.0: [0.5, 0.0, 1.0],
        0.1: [0.5, 0.0, 2.0],
    }
    offsets = np.array(list(popts))
    assert find_nulling_point(popts, offsets, weight=1.0) == 1


def test_find_nulling_point():
    # [offset, amplitude, frequency] per coupler offset
    popts = {
        -0.1: [0.9, 0.4, 3.0],
        0.0: [0.5, 0.0, 2.0],
        0.1: [0.9, 0.4, 0.0],
    }
    offsets = np.array(list(popts))
    # only the frequency term: the slowest oscillation is selected
    assert find_nulling_point(popts, offsets, weight=1.0) == 2
    # only the signal term: the flat signal centered at 1/2 is selected
    assert find_nulling_point(popts, offsets, weight=0.0) == 1


def test_find_nulling_point_scaled_signal_terms():
    """Amplitude and centering are min-max scaled, like the frequency."""
    # [offset, amplitude, frequency]: amplitudes in probability units
    popts = {
        -0.1: [0.5, 0.02, 0.0],
        0.0: [0.52, 0.01, 0.0],
        0.1: [0.9, 0.0, 0.0],
    }
    offsets = np.array(list(popts))
    # unscaled, the small amplitude differences would be dwarfed by the offset term;
    # scaled, each term spans [0, 1] and the balanced middle offset wins
    assert find_nulling_point(popts, offsets, weight=0.0) == 1
