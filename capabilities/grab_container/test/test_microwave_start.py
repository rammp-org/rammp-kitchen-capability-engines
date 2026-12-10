"""Get Ready for Microwave (after a grab, from home): ready.plan's legs to microwave_place's start, the container kept
level, refused before anything moves when it can't be; and the grab's final panel that offers it."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rammp_arm
from scipy.spatial.transform import Rotation
from test_grab_container_ui_flow import (  # noqa: F401 (scope, fast: the fixtures)
    NODE,
    UI_TEXT,
    Cancelled,
    FakeCtx,
    fast,
    make,
    make_real,
    scope,
)

from grab_container import floor, ready, route_check

URDF = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()
MODEL = route_check.ToolModel(URDF)
START = np.array(ready.START_JOINTS)


def fk(q):
    return MODEL.fk(np.asarray(q, dtype=float))[:2]


class Refused(Exception):
    pass


class FakeArm:
    """At joints `q`, the hand held as at the start unless the last joint says otherwise. cuRobo's level move ends at
    `end`, through `through`. `calls`: what was asked, in order."""

    def __init__(self, q, end=None, through=None, success=True, errors=()):
        self.q, self.end, self.through = np.asarray(q, dtype=float), START if end is None else end, through
        self.success, self.errors, self.calls = success, list(errors), []

    def raw_joints(self):
        return list(self.q)

    def robot_description(self):
        return URDF

    def _plan(self, kind, *goal):
        self.calls.append((kind, *goal))
        if not self.success:
            return SimpleNamespace(success=False, message="PLANNING_FAILED IK_FAIL", t=[], q=[], qd=[])
        end = np.asarray(self.end, dtype=float)
        q = np.array([self.q, *([] if self.through is None else [self.through]), end])
        return SimpleNamespace(success=True, message="", t=np.arange(len(q)) * 2.0, q=q, qd=np.zeros_like(q))

    def plan_to_pose(self, pos, quat, start, hold=0):
        return self._plan("level", np.asarray(pos), np.asarray(quat), hold)

    def plan_to_joints(self, q, start):
        return self._plan("joints", np.asarray(q))

    def execute_joint_trajectory(self, names, points, speed_scale=1.0):
        points = list(points)
        self.calls.append(("execute", speed_scale))
        error = self.errors.pop(0) if self.errors else 0
        if not error:
            self.q = np.asarray(points[-1][1], dtype=float)
        return SimpleNamespace(error_code=error, error_string="halted: unexpected contact" if error else "")


def nothing(text):
    pass


def plan(arm, holding=False):
    return ready.plan(arm, fk, 1, nothing, holding)


NEAR = START + np.radians([8, 0, 0, 0, 0, 0, 0])  # the hand turned about vertical only: held as at the start
TURNED = START + np.radians([8, 0, 0, 0, 0, 0, 60])  # the wrist rolled, as at home with nothing held
IN_FRONT = np.radians([0.0, 60.0, 180.0, -20.0, 0.0, 40.0, 0.0])  # the hand far out in front


def test_already_there_plans_nothing():
    arm = FakeArm(START)
    assert plan(arm) == [] and arm.calls == []


def test_a_hand_holding_as_after_a_grab_is_kept_level_then_every_joint_goes_to_the_start():
    arm = FakeArm(NEAR, end=START + np.radians([0, 0, 0, 0, 0, 0, 6]))
    legs = plan(arm)
    ((kind, pos, quat, hold),) = arm.calls
    assert kind == "level" and hold == 1 and np.allclose(pos, fk(START)[0])
    tilt = Rotation.from_quat(quat).as_matrix()[2, 2]
    assert np.isclose(tilt, fk(NEAR)[1].as_matrix()[2, 2], atol=1e-9)  # turned about vertical only
    assert [leg[0] for leg in legs] == ["level move", "last joints"]
    assert np.allclose(legs[-1][1].q[-1], START, atol=1e-6)


def test_a_turned_hand_goes_straight_to_every_joint():
    arm = FakeArm(TURNED)
    legs = plan(arm)
    assert [c[0] for c in arm.calls] == ["joints"] and [leg[0] for leg in legs] == ["all joints"]


def test_a_turned_hand_holding_a_container_is_refused():
    arm = FakeArm(TURNED)
    with pytest.raises(ready.NotReady, match="would tip the container"):
        plan(arm, holding=True)
    assert arm.calls == []


@pytest.mark.parametrize(
    "arm, why",
    [
        (FakeArm(IN_FRONT), "reaching out in front"),
        (FakeArm(NEAR, success=False), "cuRobo refused the level move"),
        (FakeArm(TURNED, success=False), "cuRobo refused the move"),
        (FakeArm(NEAR, end=START + np.radians([0, 10, 0, 0, 0, 0, 0])), "ends .* cm off"),
        (FakeArm(NEAR, through=START + np.radians([0, 0, 0, 0, 0, 20, 0])), "tip the container"),
        (FakeArm(TURNED, end=START + np.radians([0, 5, 0, 0, 0, 0, 0])), "deg off the start"),
    ],
    ids=["inside the microwave", "level refused", "joints refused", "ends off", "tips", "joints off"],
)
def test_refusals_before_anything_moves(arm, why):
    with pytest.raises(ready.NotReady, match=why):
        plan(arm)
    assert not [c for c in arm.calls if c[0] == "execute"]


# -- the node ------------------------------------------------------------------------------------------------------


def with_ready(scope):  # noqa: F811
    """node.py's _get_ready_for_microwave, which the harness's load() does not pick up, into the scope."""
    cls = next(n for n in ast.parse(NODE.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    keep = [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "_get_ready_for_microwave"]
    scope.update(Refused=Refused, rammp_arm=rammp_arm, route_check=route_check, ready=ready, floor=floor)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])), str(NODE), "exec"), scope)
    scope["Capability"]._get_ready_for_microwave = scope.pop("_get_ready_for_microwave")


def go(scope, arm, checkpoint=lambda: None, grabbed=None):  # noqa: F811
    with_ready(scope)
    node = make_real(scope, FakeCtx(), selected=None)
    node.arm = arm
    return node._get_ready_for_microwave(nothing, checkpoint, grabbed or {})


def test_it_gets_there_and_never_touches_the_gripper(scope):  # noqa: F811
    arm = FakeArm(NEAR, end=START + np.radians([0, 0, 0, 0, 0, 0, 6]))  # no gripper method: a call would raise
    out = go(scope, arm)
    assert out["microwave_start"] is True and [c[0] for c in arm.calls] == ["level", "execute", "execute"]


def test_a_refusal_holds_where_it_is(scope):  # noqa: F811
    arm = FakeArm(NEAR, success=False)
    out = go(scope, arm)
    assert out["microwave_start"] is False and "refused" in out["why"] and [c[0] for c in arm.calls] == ["level"]


def test_a_way_under_the_grabs_floor_is_refused(scope, monkeypatch):  # noqa: F811
    class Low:
        def __init__(self, z, container):
            assert z == 0.2

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def check(self, qs, gripper, what, held):
            raise floor.TooLow(f"{what} would take the container down to 12 cm")

    monkeypatch.setattr(floor, "Floor", Low)
    arm = FakeArm(NEAR, end=START + np.radians([0, 0, 0, 0, 0, 0, 6]))
    grabbed = dict(floor=dict(z=0.2, container=[0.8, 0.0, 0.2]), grasp_rotation=fk(START)[1].as_matrix().tolist())
    out = go(scope, arm, grabbed=grabbed)
    assert out["microwave_start"] is False and "12 cm" in out["why"] and [c[0] for c in arm.calls] == ["level"]


def test_a_move_that_fails_holds_and_runs_no_further_leg(scope):  # noqa: F811
    arm = FakeArm(NEAR, end=START + np.radians([0, 0, 0, 0, 0, 0, 6]), errors=[-11])
    out = go(scope, arm)
    assert out["microwave_start"] is False and "unexpected contact" in out["why"]
    assert [c[0] for c in arm.calls] == ["level", "execute"]


def test_a_cancel_stops_between_the_legs(scope):  # noqa: F811
    def cancelled():
        raise Cancelled()

    arm = FakeArm(NEAR, end=START + np.radians([0, 0, 0, 0, 0, 0, 6]))
    with pytest.raises(Cancelled):
        go(scope, arm, cancelled)
    assert [c[0] for c in arm.calls] == ["level"]


class ReadyCtx(FakeCtx):
    """Presses `button` on the panel that offers Get Ready for Microwave, and Done on the notices."""

    def __init__(self, button=UI_TEXT.READY["button_id"]):
        super().__init__()
        self.button = button

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        if UI_TEXT.READY["button_id"] in [b["button_id"] for b in panel_json.get("buttons", [])]:
            self.sent.append(panel_json)
            self.tap(self.button)
            return self.session
        return super().update_user_panel(panel_json, objects, selected_instance_id)


def ui_run(scope, ctx, outcome):  # noqa: F811
    node, calls = make(scope, ctx), []

    def get_ready(log, checkpoint, grabbed):
        calls.append(1)
        return outcome

    node._get_ready_for_microwave = get_ready
    return lambda: node.execute(scope["UI_GRAB"], {}, ctx), calls


def test_done_on_the_grabs_panel_moves_nothing_more(scope):  # noqa: F811
    press, calls = ui_run(scope, ReadyCtx("done"), {})
    assert press()["microwave_ready"] == "declined" and calls == []


def test_get_ready_for_microwave_moves_then_says_it_is_ready(scope):  # noqa: F811
    ctx = ReadyCtx()
    press, calls = ui_run(scope, ctx, {"microwave_start": True, "why": ""})
    assert press()["microwave_ready"] == "there" and len(calls) == 1
    assert UI_TEXT.READY_MOVING in [m.get("message") for m in ctx.sent]
    assert ctx.sent[-1]["message"] == UI_TEXT.READY_DONE


def test_get_ready_that_cannot_go_says_why_and_fails_the_action(scope):  # noqa: F811
    ctx = ReadyCtx()
    why = "cuRobo refused the level move (PLANNING_FAILED IK_FAIL) -- holding where it is"
    press, _ = ui_run(scope, ctx, {"microwave_start": False, "why": why})
    with pytest.raises(scope["EngineError"]) as failed:
        press()
    assert failed.value.error_code == "get_ready_failed"
    message = ctx.sent[-1]["message"]
    assert message.startswith("Couldn't get ready for the microwave:") and "holding the tupperware" in message
    assert "--" not in message and "PLANNING_FAILED" not in message


def test_stop_on_the_panel_that_offers_it_cancels_the_action(scope):  # noqa: F811
    ctx = ReadyCtx("stop")
    press, calls = ui_run(scope, ctx, {})
    with pytest.raises(Cancelled):
        press()
    assert calls == [] and ctx.cancelled()
