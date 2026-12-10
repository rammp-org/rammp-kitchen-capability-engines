"""Offline flow tests for manual_close: node.py imported with capability_engine stubbed (no ROS), on the real
capability_ui.RunUI against a fake ctx. Mock tests: nothing here is robot validation."""

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared/capability_ui"))
sys.path.insert(0, str(ROOT / "capabilities/manual_close"))


class EngineError(Exception):
    def __init__(self, error_code, message="", recoverable=False):
        super().__init__(message or error_code)
        self.error_code, self.recoverable = error_code, recoverable


class Cancelled(Exception):
    pass


class ArmError(Exception):
    pass


class Action:
    def __init__(self, action_id, label, perception_classes=()):
        self.action_id, self.label, self.perception_classes = action_id, label, list(perception_classes)


engine = types.ModuleType("capability_engine")
engine.Action, engine.CapabilityEngine, engine.EngineError, engine.run = Action, object, EngineError, None
driver_state = types.ModuleType("capability_engine.driver_state")
driver_state.ArmError = ArmError
sys.modules.setdefault("capability_engine", engine)
sys.modules.setdefault("capability_engine.driver_state", driver_state)

from capability_ui import panels  # noqa: E402

from manual_close import node  # noqa: E402


class Ctx:
    def __init__(self, taps=(), ui=True):
        self.taps, self.ui = list(taps), ui
        self.panels, self.updates, self.beats = [], [], 0
        self.is_cancelled = False

    def update_user_panel(self, panel_json, **_):
        self.panels.append(panel_json)
        return self.ui

    def poll_ui_event(self):  # the user taps only once the Closed question is up
        asked = self.panels and "closed" in str(self.panels[-1]["buttons"])
        return {"type": "button", "button_id": self.taps.pop(0)} if asked and self.taps else None

    def progress(self, phase, *_args, **_kwargs):
        self.beats += phase == "wait"

    def cancelled(self):
        return self.is_cancelled

    def checkpoint(self):
        if self.is_cancelled:
            raise Cancelled()

    def update_object(self, instance_id, **fields):
        self.updates.append((instance_id, fields))


class Arm:
    def __init__(self, reached=True, raises=None):
        self.reached, self.raises, self.goals = reached, raises, []
        self.last_error = "no plan"

    def go_to_joint_config(self, q, label, speed_scale=None):
        self.goals.append((list(q), label, speed_scale))
        if self.raises:
            raise self.raises
        return self.reached


class Log:
    def info(self, *_):
        pass

    warning = info


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.0)
    monkeypatch.setattr(panels.RunUI, "notice", lambda *a, **k: None)
    monkeypatch.setattr(node, "BEAT_S", 0.01)


def cap(arm, ctx):
    c = node.Capability.__new__(node.Capability)
    c.cfg = dict(node.PARAMS)
    c.arm, c.instance_id = arm, "microwave_1"
    c.get_logger = Log
    node.cancel_own_run = lambda _engine: setattr(ctx, "is_cancelled", True)
    return c


def test_each_appliance_has_its_own_action():
    assert {a.action_id: a.perception_classes for a in node.Capability.actions} == {
        "microwave_manual_close": ["microwave"],
        "fridge_manual_close": ["fridge"],
    }


@pytest.mark.parametrize("action_id", ["microwave_manual_close", "fridge_manual_close"])
def test_closed_ends_the_action_and_marks_the_door_closed(action_id):
    arm, ctx = Arm(), Ctx(taps=["closed"])
    result = cap(arm, ctx).execute(action_id, {}, ctx)
    assert result == {"closed": True, "ui": True}
    assert arm.goals == [(node.READY_JOINTS, node.DOORS[action_id][1], 0.3)]
    assert ctx.updates == [("microwave_1", {"opened": False})]
    assert [b["button_id"] for b in ctx.panels[-1]["buttons"]] == ["closed", "stop"]


def test_waiting_keeps_the_run_alive():
    ctx = Ctx(taps=["closed"])
    taps, polls = ctx.poll_ui_event, iter(range(10**6))
    ctx.poll_ui_event = lambda: taps() if ctx.beats >= 3 else next(polls) and None
    cap(Arm(), ctx).execute("microwave_manual_close", {}, ctx)
    assert ctx.beats >= 2


def test_stop_while_waiting_cancels():
    ctx = Ctx(taps=["stop"])
    with pytest.raises(Cancelled):
        cap(Arm(), ctx).execute("fridge_manual_close", {}, ctx)
    assert ctx.updates == []


@pytest.mark.parametrize("arm", [Arm(reached=False), Arm(raises=ArmError("fault"))])
def test_arm_not_in_place_fails_without_asking(arm):
    ctx = Ctx(taps=["closed"])
    with pytest.raises(EngineError) as error:
        cap(arm, ctx).execute("microwave_manual_close", {}, ctx)
    assert error.value.error_code == "stopped"
    assert ctx.updates == [] and not any("Closed" in str(p["buttons"]) for p in ctx.panels)


def test_bad_joints_refuse_before_moving():
    arm, ctx = Arm(), Ctx()
    c = cap(arm, ctx)
    c.cfg["fridge_joints"] = [0.0] * 6
    with pytest.raises(EngineError) as error:
        c.execute("fridge_manual_close", {}, ctx)
    assert error.value.error_code == "bad_params" and arm.goals == []


def test_standalone_ends_once_in_place():
    arm, ctx = Arm(), Ctx(ui=False)
    assert cap(arm, ctx).execute("microwave_manual_close", {}, ctx) == {"closed": False, "ui": False}
    assert len(arm.goals) == 1
