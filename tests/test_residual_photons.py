"""Tests for the residual photons protocol."""

from dataclasses import asdict, replace

import numpy as np
import pytest
from qibolab import Custom, Delay, Parameter, Readout, Rectangular

from qibocal.protocols import PROTOCOLS
from qibocal.protocols.readout.depletion.acquisition import ResidualPhotonsType
from qibocal.protocols.readout.depletion.ramsey import (
    ResidualPhotonsData,
    ResidualPhotonsParameters,
    ResidualPhotonsResults,
    _acquisition,
    _fit,
    _plot,
    _update,
)
from qibocal.protocols.readout.depletion.utils import (
    STATES,
    T2_GUESS,
    DispersiveConstants,
    RamseyGuess,
    fit_residual_photons,
    fix_decay,
    photon_dephasing,
    populating_readout,
    residual_photons_model,
    residual_photons_sequences,
    saturated,
)

CONSTANTS = DispersiveConstants(kappa=4.3e6, chi=-1.3e6)
"""Close to the parameters of McClure et al."""
GUESS = RamseyGuess(detuning=10e6, t2=5_000)
"""Ramsey parameters, close to the ones of McClure et al."""

WAITS = np.arange(0, 600, 4.0)


def model(t, n0, phi0, offset=0.5, amplitude=0.45, detuning=None, t2=None, stretch=1.0):
    """Residual photons model, with the default Ramsey parameters."""
    detuning = GUESS.detuning if detuning is None else detuning
    t2 = GUESS.t2 if t2 is None else t2
    return residual_photons_model(
        t, n0, phi0, offset, amplitude, detuning, 1 / t2, stretch, CONSTANTS
    )


def synthetic_data(n0, relax=0.0, native=True, **kwargs) -> ResidualPhotonsData:
    """Protocol data generated from the model, with ``n0`` for each state."""
    data = ResidualPhotonsData(
        amplitude={0: 0.1},
        duration={0: 1000.0},
        envelope={0: {"kind": "rectangular"}},
        native=native,
        offset={0: 0.0},
        constants={0: asdict(CONSTANTS)},
        guess={0: asdict(GUESS)},
    )
    for state in STATES:
        prob = model(WAITS, n0[state], state * np.pi, **kwargs)
        data.register_qubit(
            ResidualPhotonsType,
            (0, state),
            {
                "relax": np.full_like(WAITS, relax),
                "wait": WAITS,
                "prob": prob,
                "error": np.full_like(WAITS, 1e-3),
            },
        )
    return data


def test_registration():
    assert PROTOCOLS["residual_photons"] is not None


def test_model_without_photons():
    """Without photons, the model is a standard damped Ramsey oscillation."""
    phi0 = 0.3
    expected = 0.5 - 0.5 * np.exp(-WAITS / GUESS.t2) * np.sin(
        phi0 - 2 * np.pi * GUESS.detuning * 1e-9 * WAITS
    )
    np.testing.assert_allclose(model(WAITS, 0, phi0, 0.5, 0.5), expected)


def test_model_stark_shift():
    """Without decay, photons shift the qubit frequency by 2 chi each."""
    n0, chi = 2, 1e5
    constants = DispersiveConstants(kappa=0, chi=chi)
    # dephasing is of order (chi t)^2, negligible at short times
    waits = np.linspace(0, 100, 51)
    np.testing.assert_allclose(
        residual_photons_model(waits, n0, 0, 0.5, 0.5, 1e6, 0, 1, constants),
        residual_photons_model(
            waits, 0, 0, 0.5, 0.5, 1e6 + 2 * n0 * chi, 0, 1, replace(constants, chi=0)
        ),
        atol=1e-2,
    )


def test_model_global_sign():
    """A global sign of detuning and dispersive shift is absorbed by the phase."""
    flipped = replace(CONSTANTS, chi=-CONSTANTS.chi)
    decay = 1 / GUESS.t2
    np.testing.assert_allclose(
        residual_photons_model(
            WAITS, 3, 0.4, 0.5, 0.5, GUESS.detuning, decay, 1, CONSTANTS
        ),
        residual_photons_model(
            WAITS, 3, np.pi - 0.4, 0.5, 0.5, -GUESS.detuning, decay, 1, flipped
        ),
        atol=1e-12,
    )


@pytest.mark.parametrize("n0", [0.0, 0.5, 3.0, 10.0])
@pytest.mark.parametrize("phi0", [-2.0, 0.0, 1.0, 3.0])
def test_fit(n0, phi0):
    rng = np.random.default_rng(42)
    nshots = 2000
    prob = model(WAITS, n0, phi0, 0.48, 0.42)
    measured = rng.binomial(nshots, prob) / nshots
    error = np.sqrt(measured * (1 - measured) / nshots)

    popt, perr = fit_residual_photons(WAITS, measured, error, CONSTANTS, GUESS)

    assert popt[0] == pytest.approx(n0, abs=max(5 * perr[0], 0.05))
    # without photons, the detuning sign is not determined, and flipping it maps the
    # phase to pi - phi0
    sign = np.sign(popt[4] / GUESS.detuning)
    expected = phi0 if sign > 0 else np.pi - phi0
    assert np.angle(np.exp(1j * (popt[1] - expected))) == pytest.approx(0, abs=0.1)
    if n0 > 0:
        assert sign > 0
    assert popt[2] == pytest.approx(0.48, abs=0.02)
    assert popt[3] == pytest.approx(0.42, abs=0.02)


@pytest.mark.parametrize("n0", [0.1, 1.0])
@pytest.mark.parametrize(
    "drift",
    [
        {"detuning": 10.05e6},
        {"detuning": 9.98e6},
        {"detuning": 11e6},
        {"t2": 1_500},
        {"t2": 2_000, "stretch": 2.0},
        {"t2": 3_000, "stretch": 1.4},
    ],
)
def test_fit_drifts(n0, drift):
    """Drifted qubit frequency, T2, and decay shape do not bias n0."""
    prob = model(WAITS, n0, 0.3, **drift)
    popt, _ = fit_residual_photons(WAITS, prob, None, CONSTANTS, GUESS)
    assert popt[0] == pytest.approx(n0, rel=1e-3)
    assert popt[4] == pytest.approx(drift.get("detuning", GUESS.detuning), abs=1)
    assert 1 / popt[5] == pytest.approx(drift.get("t2", GUESS.t2), rel=1e-3)
    assert popt[6] == pytest.approx(drift.get("stretch", 1.0), abs=1e-3)


@pytest.mark.parametrize("n0", [0.1, 1.0])
def test_fit_detuning_sign(n0):
    """The sign of the virtual detuning is found by the fit."""
    prob = model(WAITS, n0, 0.3, detuning=-GUESS.detuning)
    popt, _ = fit_residual_photons(WAITS, prob, None, CONSTANTS, GUESS)
    assert popt[0] == pytest.approx(n0, rel=1e-3)
    assert popt[4] == pytest.approx(-GUESS.detuning, abs=1)


def test_fit_without_errors():
    popt, _ = fit_residual_photons(
        WAITS, model(WAITS, 2.0, 0.5), None, CONSTANTS, GUESS
    )
    assert popt[0] == pytest.approx(2.0, rel=1e-4)


def test_guess(platform):
    calibration = platform.calibration.single_qubits[0]
    calibration.t2 = None
    calibration.t2_spin_echo = None
    assert RamseyGuess.from_platform(platform, 0, 1e6) == RamseyGuess(-1e6, T2_GUESS)
    calibration.t2_spin_echo = (3_000, None)
    assert RamseyGuess.from_platform(platform, 0, 1e6).t2 == 3_000
    assert not RamseyGuess.from_platform(platform, 0, 1e6).calibrated
    calibration.t2 = (2_000, None)
    assert RamseyGuess.from_platform(platform, 0, 1e6) == RamseyGuess(
        -1e6, 2_000, calibrated=True
    )


def test_fix_decay():
    """The decay is fixed only for a calibrated T2* much longer than the delays."""
    guess = RamseyGuess(detuning=10e6, t2=30_000, calibrated=True)
    assert fix_decay(WAITS, guess, 30)
    assert not fix_decay(WAITS, guess, 100)
    assert not fix_decay(WAITS, guess, None)
    assert not fix_decay(WAITS, replace(guess, calibrated=False), 30)
    assert not fix_decay(WAITS[:1], guess, 30)


@pytest.mark.parametrize("n0", [0.1, 1.0])
def test_fit_fixed_decay(n0):
    """With the decay fixed, the other parameters are still fitted."""
    t2 = 30_000
    guess = RamseyGuess(detuning=GUESS.detuning, t2=t2, calibrated=True)
    prob = model(WAITS, n0, 0.3, detuning=GUESS.detuning + 20e3, t2=t2)
    popt, perr = fit_residual_photons(WAITS, prob, None, CONSTANTS, guess, fixed=True)
    assert popt[0] == pytest.approx(n0, rel=1e-3)
    assert popt[4] == pytest.approx(GUESS.detuning + 20e3, abs=1)
    assert popt[5:] == pytest.approx([1 / t2, 1.0])
    assert perr[5:] == [0.0, 0.0]


def test_fit_decay_fixed_report():
    """The protocol fixes the decay of a long calibrated T2*, and reports it."""
    t2 = 30_000
    data = synthetic_data([0.2, 1.2], t2=t2)
    data.guess = {0: asdict(RamseyGuess(GUESS.detuning, t2, calibrated=True))}
    results = _fit(data)
    assert results.decay_fixed[0]
    for state, n0 in enumerate([0.2, 1.2]):
        assert results.n0[0][state][0] == pytest.approx(n0, rel=1e-3)
    _, report = _plot(data, 0, results)
    assert "fixed" in report
    assert "T2*" in report  # only the expected one
    assert "Ground T2*" not in report

    data.freeze_decay = None
    assert not _fit(data).decay_fixed[0]


def test_sequences(platform):
    targets = [0, 1]
    experiment = residual_photons_sequences(
        platform,
        targets,
        relax=50,
        buffer=400,
        amplitude=0.1,
        duration=1000,
    )
    assert len(experiment.ramsey) == len(experiment.relax) == 2 * len(targets)
    assert all(delay.duration == 50 for delay in experiment.relax)

    ids = set()
    for state in STATES:
        sequence = experiment.sequences[state]
        for qubit in targets:
            ids |= {
                experiment.populate[state][qubit].id,
                experiment.measure[state][qubit].id,
            }
            acquisition = list(sequence.channel(platform.qubits[qubit].acquisition))
            readouts = [p for p in acquisition if isinstance(p, Readout)]
            assert readouts == [
                experiment.populate[state][qubit],
                experiment.measure[state][qubit],
            ]
            assert readouts[0].probe.amplitude == 0.1
            assert readouts[0].probe.duration == 1000
            offset = experiment.offset[qubit]
            assert readouts[0].duration == pytest.approx(1000 + offset)

            # the Ramsey starts after the first measurement and the relax time
            drive = list(sequence.channel(platform.qubits[qubit].drive))
            first = next(i for i, p in enumerate(drive) if not isinstance(p, Delay))
            if state == 0:
                start = sum(p.duration for p in drive[:first])
                assert start == pytest.approx(1000 + offset + 50)

            # the final measurement waits for the Ramsey and the buffer
            ramsey_end = sum(p.duration for p in drive)
            final_start = sum(p.duration for p in acquisition[:-1])
            assert final_start == pytest.approx(ramsey_end + 400)

    # acquisitions are unique across sequences
    assert len(ids) == 2 * len(STATES) * len(targets)


def test_populating_readout(platform):
    native = platform.natives.single_qubit[0].MZ()[0][1]
    native = native.model_copy(update={"time_of_flight": 120.0})

    same = populating_readout(native)
    assert same.id != native.id
    assert same.probe.id != native.probe.id
    assert same.probe.envelope == native.probe.envelope
    assert same.probe.amplitude == native.probe.amplitude
    assert same.duration == native.duration

    changed = populating_readout(native, amplitude=0.3, duration=1500)
    assert changed.probe.envelope == native.probe.envelope
    assert changed.probe.amplitude == 0.3
    assert changed.probe.duration == 1500
    assert changed.acquisition == native.acquisition.model_copy(
        update={"id_": changed.acquisition.id_}
    )
    assert changed.time_of_flight == 120.0
    assert native.probe.amplitude != 0.3

    square = populating_readout(native, envelope=Rectangular())
    assert square.probe.envelope == Rectangular()
    assert native.probe.envelope != Rectangular()


def test_envelope_parameter():
    params = ResidualPhotonsParameters(
        delay=(0, 10, 1), detuning=1e6, envelope={"kind": "rectangular"}
    )
    assert params.envelope == Rectangular()
    assert ResidualPhotonsParameters(delay=(0, 10, 1), detuning=1e6).envelope is None


def _calibrate(platform, qubit):
    calibration = platform.calibration.single_qubits[qubit]
    calibration.resonator.kappa = CONSTANTS.kappa
    calibration.resonator.dressed_frequencies = {0: 7e9, 1: 7e9 + 2 * CONSTANTS.chi}
    calibration.t2 = (GUESS.t2, None)


def test_protocol(platform, tmp_path):
    _calibrate(platform, 0)
    params = ResidualPhotonsParameters(
        delay=(0, 200, 20),
        detuning=-GUESS.detuning,
        amplitude=0.2,
        envelope={"kind": "rectangular"},
    )
    params.nshots = 100
    params.relaxation_time = 0

    data = _acquisition(params, platform, [0, 1])
    assert data.constants[0] == pytest.approx(asdict(CONSTANTS))
    assert data.constants[1] is None
    assert data.guess[0] == pytest.approx(asdict(replace(GUESS, calibrated=True)))
    assert data.amplitude == {0: 0.2, 1: 0.2}
    assert data.envelope == {q: {"kind": "rectangular"} for q in [0, 1]}
    assert set(data.data) == {(q, s) for q in [0, 1] for s in STATES}

    data.save(tmp_path)
    data = ResidualPhotonsData.load(tmp_path)
    assert data.dispersive_constants(0) == CONSTANTS
    assert data.ramsey_guess(0) == replace(GUESS, calibrated=True)

    results = _fit(data)
    assert 1 not in results
    results.save(tmp_path)
    results = ResidualPhotonsResults.load(tmp_path)

    for qubit in [0, 1]:
        figures, report = _plot(data, qubit, results)
        assert len(figures) == 1
        assert (report != "") == (qubit == 0)


def test_fit_synthetic_data():
    """Fit the protocol data, generated from the model."""
    n0 = [1.5, 2.5]
    results = _fit(synthetic_data(n0, detuning=10.03e6, t2=3_000))
    for state in STATES:
        assert results.n0[0][state][0] == pytest.approx(n0[state], rel=1e-3)
        assert results.detuning[0][state][0] == pytest.approx(10.03e6, abs=1)
        assert results.t2[0][state][0] == pytest.approx(3_000, rel=1e-3)


def test_update(platform):
    data = synthetic_data([0.2, 1.2])
    readout = platform.calibration.single_qubits[0].readout

    # altered first measurement, or relax time: nothing stored
    for altered in [{"native": False}, {"relax": 100.0}]:
        _update(_fit(synthetic_data([0.2, 1.2], **altered)), platform, 0)
        assert readout.residual_photons == {}

    _update(_fit(data), platform, 0)
    assert set(readout.residual_photons) == set(STATES)
    for state in STATES:
        assert readout.residual_photons[state][0] == pytest.approx(
            0.2 + state, rel=1e-3
        )

    # the calibration is serialized
    dumped = type(platform.calibration).model_validate_json(
        platform.calibration.model_dump_json()
    )
    assert dumped.single_qubits[0].readout.residual_photons == readout.residual_photons


def test_photon_dephasing():
    """The contrast left after the ring-down is exp(-photon_dephasing)."""
    n0 = 2.0
    t = np.array([50_000.0])  # long after the ring-down, with no decay nor detuning

    def quadrature(phi0):
        return residual_photons_model(t, n0, phi0, 0.0, 1.0, 0.0, 0.0, 1.0, CONSTANTS)

    # the model is minus the imaginary part of the response, rotated by phi0
    contrast = np.abs(quadrature(np.pi / 2) + 1j * quadrature(0.0))
    assert contrast[0] == pytest.approx(np.exp(-photon_dephasing(n0, CONSTANTS)))
    limit = 3 * (CONSTANTS.kappa**2 + 4 * CONSTANTS.chi**2) / (4 * CONSTANTS.chi**2)
    assert not saturated(0.99 * limit, CONSTANTS)
    assert saturated(1.01 * limit, CONSTANTS)


def test_update_saturated(platform):
    """Photons too many to be measured are not stored, and keep the previous ones."""
    readout = platform.calibration.single_qubits[0].readout
    results = _fit(synthetic_data([0.5, 30.0]))
    assert results.saturated[0] == [False, True]
    _update(results, platform, 0)
    assert set(readout.residual_photons) == {0}

    _update(_fit(synthetic_data([30.0, 30.0])), platform, 0)
    assert set(readout.residual_photons) == {0}


def test_results_save_native(tmp_path):
    """Results of a native measurement are serializable."""
    results = _fit(synthetic_data([0.2, 1.2]))
    assert results.native is True
    results.save(tmp_path)
    assert ResidualPhotonsResults.load(tmp_path).native is True


def test_report_without_decay():
    """No T2* is reported if no decay is observed, without failing."""
    data = synthetic_data([0.2, 1.2], t2=1e12)
    results = _fit(data)
    _, report = _plot(data, 0, results)
    assert "n0" in report


def test_guess_invalid(platform):
    calibration = platform.calibration.single_qubits[0]
    calibration.t2 = (0.0, None)
    calibration.t2_spin_echo = (-1.0, None)
    assert RamseyGuess.from_platform(platform, 0, 1e6).t2 == T2_GUESS
    calibration.t2_spin_echo = (3_000, None)
    assert RamseyGuess.from_platform(platform, 0, 1e6).t2 == 3_000


def test_sequences_long_probe(platform):
    """The Ramsey starts after the probe, even if longer than the acquisition."""
    native = platform.natives.single_qubit[0].MZ()[0][1]
    duration = native.duration + 1000
    experiment = residual_photons_sequences(
        platform, [0], relax=0, buffer=400, duration=duration
    )
    m1 = experiment.populate[0][0]
    assert m1.acquisition.duration == native.acquisition.duration
    drive = list(experiment.sequences[0].channel(platform.qubits[0].drive))
    first = next(i for i, p in enumerate(drive) if not isinstance(p, Delay))
    assert sum(p.duration for p in drive[:first]) == pytest.approx(duration)
    assert experiment.offset[0] == 0


def test_sequences_phase(platform):
    """The phase of the second pi/2 pulse can be swept alone."""
    experiment = residual_photons_sequences(platform, [0], relax=0, buffer=400)
    drive = list(experiment.sequences[0].channel(platform.qubits[0].drive))
    pulses = [p for p in drive if not isinstance(p, Delay)]
    phase = {p.id for p in experiment.phase}
    assert phase == {p.id for p in pulses[-len(phase) :]}
    assert not phase & {p.id for p in pulses[: -len(phase)]}


def test_sweepers_fixed_step(platform, monkeypatch):
    """The sweepers have a fixed step, even when the phase ramp exceeds a period.

    Real-time sweeps, e.g. on Qblox, are compiled from :attr:`qibolab.Sweeper.irange`,
    which requires a fixed step. The emulator does not, so it is checked explicitly.
    """
    _calibrate(platform, 0)
    sweepers = []
    execute = platform.execute

    def spy(sequences, parallel_sweepers, **kwargs):
        sweepers.extend(s for parallel in parallel_sweepers for s in parallel)
        return execute(sequences, parallel_sweepers, **kwargs)

    monkeypatch.setattr(platform, "execute", spy)
    params = ResidualPhotonsParameters(delay=(0, 600, 40), detuning=10e6)
    params.nshots = 10
    params.relaxation_time = 0
    _acquisition(params, platform, [0])

    for sweeper in sweepers:
        assert len(sweeper.irange) == 3
    phase = next(s for s in sweepers if s.parameter is Parameter.relative_phase)
    assert phase.values[-1] > 2 * np.pi


def test_custom_envelope_data(tmp_path):
    """Data with a custom envelope are serializable."""
    envelope = Custom(i_=np.ones(10), q_=np.zeros(10)).model_dump(mode="json")
    data = synthetic_data([0.2, 1.2])
    data.envelope = {0: envelope}
    data.save(tmp_path)
    assert ResidualPhotonsData.load(tmp_path).envelope[0]["kind"] == "custom"
