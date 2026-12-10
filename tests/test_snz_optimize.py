from qibolab._core.pulses.envelope import Snz

from qibocal.protocols.two_qubit_interaction.snz_optimize import (
    SNZFinetuningResults,
)
from qibocal.protocols.two_qubit_interaction.snz_optimize import (
    _update as snz_update,
)
from qibocal.protocols.two_qubit_interaction.snz_optimize_t_idle import (
    SNZIdlingResults,
)
from qibocal.protocols.two_qubit_interaction.snz_optimize_t_idle import (
    _update as snz_t_idle_update,
)

PAIR = (0, 1)


def _cz_flux_pulse(platform):
    return platform.natives.two_qubit[PAIR]["CZ"][0][1]


def test_snz_optimize_update(platform):
    results = SNZFinetuningResults(
        best_amplitude={PAIR: 0.3},
        best_rel_amplitude={PAIR: 0.7},
        tp=40,
        t_idling=4,
        padding_duration=3,
    )
    snz_update(results, platform, PAIR)

    pulse = _cz_flux_pulse(platform)
    assert pulse.amplitude == 0.3
    assert pulse.duration == 40 + 4 + 2 * 3
    assert pulse.envelope == Snz(
        t_idling=round(4 * platform.sampling_rate),
        b_amplitude=0.7,
        padding_duration=round(3 * platform.sampling_rate),
    )


def test_snz_update_without_best_point(platform):
    before = _cz_flux_pulse(platform)
    snz_update(SNZFinetuningResults(tp=40, t_idling=4), platform, PAIR)
    snz_t_idle_update(SNZIdlingResults(tp=40, b_amplitude=0.5), platform, PAIR)
    assert _cz_flux_pulse(platform) == before


def test_snz_optimize_t_idle_update(platform):
    results = SNZIdlingResults(
        best_amplitude={PAIR: 0.3},
        best_t_idle={PAIR: 6.0},
        tp=40,
        b_amplitude=0.5,
        padding_duration=3,
    )
    snz_t_idle_update(results, platform, PAIR)

    pulse = _cz_flux_pulse(platform)
    assert pulse.amplitude == 0.3
    assert pulse.duration == 40 + 6 + 2 * 3
    assert pulse.envelope == Snz(
        t_idling=round(6 * platform.sampling_rate),
        b_amplitude=0.5,
        padding_duration=round(3 * platform.sampling_rate),
    )
