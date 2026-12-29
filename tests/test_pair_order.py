"""Two-qubit results when the canonical pair is not the frequency order."""

import pytest

from qibocal import protocols

CHEVRON = {"amplitude": (0.1, 0.3, 0.05), "duration": (10, 30, 5)}
SNZ = {
    "amplitude_min": 0.1,
    "amplitude_max": 0.3,
    "amplitude_step": 0.1,
    "theta_start": 0,
    "theta_end": 6,
    "theta_step": 1,
    "tp": 20,
}
RATIO = {"amp_ratio_min": 0, "amp_ratio_max": 1, "amp_ratio_step": 0.5, "t_idling": 1}
IDLE = {"t_idle_min": 0, "t_idle_max": 2, "t_idle_step": 1, "b_amplitude": 0.5}
PARAMETERS = {
    "chevron": CHEVRON,
    "chevron_signal": CHEVRON,
    "snz_optimize": SNZ | RATIO,
    "snz_optimize_t_idle": SNZ | IDLE,
}


@pytest.mark.parametrize("target", [(0, 1), (1, 0)])
@pytest.mark.parametrize("name", PARAMETERS)
def test_first_qubit_with_higher_frequency(platform, name, target):
    # above qubit 1, so that the frequency order is (1, 0)
    platform.update({"configs.0/drive.frequency": 9e9})
    protocol = getattr(protocols, name)
    parameters = protocol.parameters_type.load(PARAMETERS[name] | {"nshots": 10})
    data = protocol.acquisition(parameters, platform, [target])
    results = protocol.fit(data)
    protocol.report(data, results, target)
    if "chevron" in name:
        # the random data of the mock platform has no chevron to fit
        assert data.frequency_order == {(0, 1): (1, 0)}
    else:
        assert data.pairs == [(1, 0)]
        assert target in results
