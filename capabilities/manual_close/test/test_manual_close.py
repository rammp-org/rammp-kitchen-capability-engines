"""Offline flow tests for manual_close: node.py imported with capability_engine stubbed (no ROS), on the real
capability_ui.RunUI against a fake ctx. Mock tests: nothing here is robot validation."""

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared/capability_ui"))
sys.path.insert(0, str(ROOT / "shared/door_common"))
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
engine.Cancelled = Cancelled
driver_state = types.ModuleType("capability_engine.driver_state")
driver_state.ArmError = ArmError
sys.modules.setdefault("capability_engine", engine)
sys.modules.setdefault("capability_engine.driver_state", driver_state)

from capability_ui import panels  # noqa: E402

from manual_close import node  # noqa: E402


class Ctx:
    def __init__(self, taps=(), drop=()):
        self.taps, self.drop = list(taps), set(drop)  # drop: buttons whose panel the bridge fails to show
        self.panels, self.updates, self.notices, self.beats = [], [], [], 0
        self.is_cancelled = False

    def update_user_panel(self, panel_json, **_):
        self.panels.append(panel_json)
        return not self.drop & {b["button_id"] for b in panel_json["buttons"]}

    def poll_ui_event(self):  # a tap "x" (or ("y", "x"): tap x on the panel with y) once that panel is up
        if not (self.panels and self.taps):
            return None
        on, tap = self.taps[0] if isinstance(self.taps[0], tuple) else (self.taps[0],) * 2
        if on not in [b["button_id"] for b in self.panels[-1]["buttons"]]:
            return None
        self.taps.pop(0)
        return {"type": "button", "button_id": tap}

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
    def __init__(self, out=True, home=True, raises=None, on_home=None):
        self.out, self.home, self.raises, self.on_home, self.goals = out, home, raises, on_home, []
        self.last_error = "no plan"

    def go_to_joint_config(self, q, label, speed_scale=None):
        self.goals.append((list(q), label, speed_scale))
        if self.raises:
            raise self.raises
        return self.out

    def go_to_preset(self, name, speed_scale=None):
        self.goals.append((name, speed_scale))
        if self.on_home:
            self.on_home()
        return self.home


class Log:
    def info(self, *_):
        pass

    warning = error = info


class Driver:
    """/set_contact_thresholds, in place of ContactThresholds._set: records each request with how many arm goals came
    before it. `restore_ok` False: the driver refuses the default."""

    def __init__(self, arm, restore_ok=True):
        self.arm, self.restore_ok, self.calls = arm, restore_ok, []

    def __call__(self, custom):
        self.calls.append((custom, len(self.arm.goals)))
        return (True, "ok") if custom is not None or self.restore_ok else (False, "refused")


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.0)
    monkeypatch.setattr(panels.RunUI, "notice", lambda ui, message, **_: ui.ctx.notices.append(message))
    monkeypatch.setattr(node, "BEAT_S", 0.01)


def cap(arm, ctx, orchestrated=True, instance_id="microwave_1"):
    c = node.Capability.__new__(node.Capability)
    c.cfg = dict(node.PARAMS, fridge_joints=[0.1] * 7)
    c.arm, c.instance_id, c.orchestrated = arm, instance_id, orchestrated
    c.get_logger = Log
    c.driver = Driver(arm)
    c._contact = node.ContactThresholds(c, arm)
    c._contact._set = c.driver
    node.cancel_own_run = lambda _engine: setattr(ctx, "is_cancelled", True)
    return c


RAISED = [30.0, 30.0, 22.0, 22.0, 9.0, 9.0, 9.0]


def buttons(ctx):
    return [[b["button_id"] for b in p["buttons"]] for p in ctx.panels]


def test_each_appliance_has_its_own_action():
    assert {a.action_id: a.perception_classes for a in node.Capability.actions} == {
        "microwave_manual_close": ["microwave"],
        "fridge_manual_close": ["fridge"],
    }


@pytest.mark.parametrize(
    "action_id, instance_id, joints",
    [("microwave_manual_close", "microwave_1", node.READY_JOINTS), ("fridge_manual_close", "fridge_1", [0.1] * 7)],
)
def test_clear_then_closed_goes_out_marks_the_door_and_goes_home(action_id, instance_id, joints):
    arm, ctx = Arm(), Ctx(taps=["clear", "closed"])
    result = cap(arm, ctx, instance_id=instance_id).execute(action_id, {}, ctx)
    assert result == {"closed": True, "home": True}
    assert arm.goals == [(joints, node.DOORS[action_id][1], 0.3), ("home", 0.3)]
    assert ctx.updates == [(instance_id, {"opened": False})]
    asked = [b for b in buttons(ctx) if b != ["stop"]]
    assert asked == [["clear", "stop"], ["closed", "stop"]]


def test_stop_on_the_path_question_moves_nothing():
    arm, ctx = Arm(), Ctx(taps=[("clear", "stop")])
    with pytest.raises(Cancelled):
        cap(arm, ctx).execute("microwave_manual_close", {}, ctx)
    assert arm.goals == [] and ctx.updates == []


def test_stop_while_waiting_for_closed_says_how_to_bring_the_arm_home():
    arm, ctx = Arm(), Ctx(taps=["clear", ("closed", "stop")])
    with pytest.raises(Cancelled):
        cap(arm, ctx).execute("fridge_manual_close", {}, ctx)
    assert len(arm.goals) == 1 and ctx.updates == []
    assert ctx.notices == [f"{panels.STOPPED_MESSAGE} {node.STILL_OUT}"]


def test_a_stop_as_the_move_home_ends_is_a_cancel():
    ctx = Ctx(taps=["clear", "closed"])
    arm = Arm(on_home=lambda: setattr(ctx, "is_cancelled", True))
    with pytest.raises(Cancelled):
        cap(arm, ctx).execute("microwave_manual_close", {}, ctx)
    assert ctx.updates == [("microwave_1", {"opened": False})]


def test_a_dropped_closed_panel_still_waits_for_closed():
    arm, ctx = Arm(), Ctx(taps=["clear", "closed"], drop={"closed"})
    assert cap(arm, ctx).execute("microwave_manual_close", {}, ctx) == {"closed": True, "home": True}
    assert ctx.updates == [("microwave_1", {"opened": False})]


def test_waiting_keeps_the_run_alive():
    ctx = Ctx(taps=["clear", "closed"])
    taps, polls = ctx.poll_ui_event, iter(range(10**6))
    ctx.poll_ui_event = lambda: taps() if ctx.beats >= 3 else next(polls) and None
    cap(Arm(), ctx).execute("microwave_manual_close", {}, ctx)
    assert ctx.beats >= 4


@pytest.mark.parametrize("arm", [Arm(out=False), Arm(raises=ArmError("fault"))])
def test_arm_not_out_fails_without_asking_closed(arm):
    ctx = Ctx(taps=["clear", "closed"])
    with pytest.raises(EngineError) as error:
        cap(arm, ctx).execute("microwave_manual_close", {}, ctx)
    assert error.value.error_code == "stopped"
    assert ctx.updates == [] and ["closed", "stop"] not in buttons(ctx)


def test_home_failing_still_marks_the_door_closed():
    arm, ctx = Arm(home=False), Ctx(taps=["clear", "closed"])
    with pytest.raises(EngineError) as error:
        cap(arm, ctx).execute("microwave_manual_close", {}, ctx)
    assert error.value.error_code == "stopped"
    assert ctx.updates == [("microwave_1", {"opened": False})]


def test_bad_joints_refuse_before_asking_or_moving():
    arm, ctx = Arm(), Ctx()
    c = cap(arm, ctx)
    c.cfg["fridge_joints"] = [0.0] * 6
    with pytest.raises(EngineError) as error:
        c.execute("fridge_manual_close", {}, ctx)
    assert error.value.error_code == "bad_params" and arm.goals == [] and ctx.panels == []


def test_standalone_goes_out_and_ends_there():
    arm, ctx = Arm(), Ctx()
    c = cap(arm, ctx, orchestrated=False)
    assert c.execute("microwave_manual_close", {}, ctx) == {"closed": False, "home": False}
    assert len(arm.goals) == 1 and ctx.updates == []


def test_thresholds_raised_once_out_and_the_default_back_after_home():
    arm, ctx = Arm(), Ctx(taps=["clear", "closed"])
    c = cap(arm, ctx)
    c.execute("microwave_manual_close", {}, ctx)
    assert c.driver.calls == [(RAISED, 1), (None, 2)]  # raised after the move out, default after the move home


@pytest.mark.parametrize(
    "taps, arm",
    [
        ([("clear", "stop")], Arm()),  # Stop before anything moved
        (["clear", "closed"], Arm(out=False)),  # the arm never got out
    ],
)
def test_thresholds_untouched_until_the_arm_is_out(taps, arm):
    ctx = Ctx(taps=taps)
    c = cap(arm, ctx)
    with pytest.raises((Cancelled, EngineError)):
        c.execute("microwave_manual_close", {}, ctx)
    assert c.driver.calls == []


def test_the_default_comes_back_after_a_stop_on_closed():
    arm, ctx = Arm(), Ctx(taps=["clear", ("closed", "stop")])
    c = cap(arm, ctx)
    with pytest.raises(Cancelled):
        c.execute("fridge_manual_close", {}, ctx)
    assert c.driver.calls == [(RAISED, 1), (None, 1)]


def test_standalone_never_raises_them():
    arm, ctx = Arm(), Ctx()
    c = cap(arm, ctx, orchestrated=False)
    c.execute("microwave_manual_close", {}, ctx)
    assert c.driver.calls == []


def test_a_refused_default_is_asked_for_again_at_the_next_start():
    arm, ctx = Arm(), Ctx(taps=["clear", "closed"])
    c = cap(arm, ctx)
    c.driver.restore_ok = False
    c.execute("microwave_manual_close", {}, ctx)
    c.driver.restore_ok, ctx.taps = True, [("clear", "stop")]
    with pytest.raises(Cancelled):
        c.execute("microwave_manual_close", {}, ctx)
    assert c.driver.calls == [(RAISED, 1), (None, 2), (None, 2)]
