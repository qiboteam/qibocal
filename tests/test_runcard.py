import json
import shutil

import pytest
import yaml
from qibo import Circuit, gates

from qibocal.auto.mode import ExecutionMode
from qibocal.auto.operation import DummyRes, Protocol, dummy_operation
from qibocal.auto.runcard import Action, Runcard
from qibocal.auto.task import CIRCUIT, SINGLE_ACTION, Completed, Task

EXAMPLE = {
    "targets": [0, 1],
    "actions": [
        {
            "id": "readout characterization",
            "operation": "readout_characterization",
            "parameters": {
                "nshots": 5000,
                "delay": 1000,
            },
        }
    ],
}


def test_load():
    ex = Runcard.load(EXAMPLE)

    assert ex.targets == [0, 1]
    assert len(ex.actions) == 1


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize("runcard_update", [False, True])
@pytest.mark.parametrize("action_update", [False, True])
@pytest.mark.parametrize("fit", [False, True])
def test_run_update_controls(
    tmp_path, platform, mocker, update, runcard_update, action_update, fit
):
    protocol = Protocol(
        dummy_operation.acquisition, fit=mocker.Mock(), update=mocker.Mock()
    )
    mocker.patch("qibocal.protocols.test_protocol", protocol, create=True)
    action = Action("test", "test_protocol", update=action_update, parameters={})
    completed = Completed(Task(action, protocol), tmp_path, _results=DummyRes())
    run = mocker.patch.object(Task, "run", return_value=completed)
    apply_update = mocker.patch.object(completed, "update_platform")
    mode = ExecutionMode.ACQUIRE
    if fit:
        mode |= ExecutionMode.FIT
    runcard = Runcard(actions=[action], targets=[0], update=runcard_update)

    history = runcard.run(output=tmp_path, platform=platform, mode=mode, update=update)

    assert next(history.values()) is completed
    assert run.call_args.kwargs["platform"] is platform
    assert run.call_args.kwargs["targets"] == [0]
    assert run.call_args.kwargs["mode"] == mode
    assert run.call_args.kwargs["folder"] == tmp_path / "data" / "test-0"
    if fit and update and runcard_update and action_update:
        apply_update.assert_called_once_with(platform=platform)
    else:
        apply_update.assert_not_called()


def _circuit():
    circuit = Circuit(1)
    circuit.add(gates.H(0))
    return circuit


def test_action_circuit_reloads_after_move(tmp_path):
    circuit = _circuit()
    action = Action(
        id="tomo", operation="state_tomography", parameters={"circuit": circuit}
    )
    action.dump(tmp_path / "taken")
    assert action.parameters["circuit"] is circuit

    shutil.move(tmp_path / "taken", tmp_path / "moved")
    loaded = Action.load(tmp_path / "moved")
    assert loaded.parameters["circuit"].raw == circuit.raw


def test_action_circuit_absolute_path_falls_back_to_local_copy(tmp_path):
    (tmp_path / CIRCUIT).write_text(json.dumps(_circuit().raw))
    (tmp_path / SINGLE_ACTION).write_text(
        yaml.safe_dump(
            {
                "id": "tomo",
                "operation": "state_tomography",
                "parameters": {"circuit": f"/elsewhere/data/tomo-0/{CIRCUIT}"},
            }
        )
    )
    assert Action.load(tmp_path).parameters["circuit"].raw == _circuit().raw


def test_action_circuit_survives_redump_elsewhere(tmp_path):
    circuit = _circuit()
    Action(
        id="tomo", operation="state_tomography", parameters={"circuit": circuit}
    ).dump(tmp_path / "first")
    Action.load(tmp_path / "first").dump(tmp_path / "second")
    shutil.rmtree(tmp_path / "first")

    assert (tmp_path / "second" / CIRCUIT).exists()
    assert Action.load(tmp_path / "second").parameters["circuit"].raw == circuit.raw
