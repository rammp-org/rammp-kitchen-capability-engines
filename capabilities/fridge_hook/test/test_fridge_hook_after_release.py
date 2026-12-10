"""push_open.after_release: what follows the release, from the plan checked before the swing or planned again; offline
(the function loaded through `ast`, with stand-ins for planning)."""

import ast
import types
from pathlib import Path

import numpy as np
import pytest

PUSH_OPEN = Path(__file__).resolve().parents[1] / "fridge_hook" / "push_open.py"


class Refused(Exception):
    pass


def _after_release():
    tree = ast.parse(PUSH_OPEN.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "after_release"]
    pl = types.SimpleNamespace(START_TOL_DEG=1.0, _short_delta=lambda a, b: np.asarray(b) - np.asarray(a))
    scope = dict(
        np=np, pl=pl, Refused=Refused, wait_settled=lambda ai, checkpoint=None: ai.get_state()
    )  # one read: the arm still
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PUSH_OPEN), "exec"), scope)
    return scope["after_release"]


class After:
    def __init__(self, q0, ok=True):
        self.motion = types.SimpleNamespace(q0=np.asarray(q0, float))
        self.ok, self.planned = ok, []

    def plan(self, planner, door, q, pose, from_arm=False):
        self.planned.append(door)
        return self.ok, "planned again"


class Arm:
    def get_state(self):
        return {"position": np.zeros(7), "ee_pos": np.zeros(7)}


PLANNER = types.SimpleNamespace(search=lambda: None, checkpoint=lambda: None)


def test_the_arm_at_the_checked_plans_start_runs_it():
    after = After(np.zeros(7))
    assert "checked before the swing" in _after_release()(after, PLANNER, Arm(), {"door_open_deg": 60})
    assert after.planned == []


def test_a_short_swing_plans_again_against_the_door_as_measured():
    """11-20: the swing ran to its end with the door at 54 of 60. The arm may be near the checked plan's start, but
    that plan was for a door at 60: execute_open sets `replan`, and only a new plan against the measured door runs."""
    after = After(np.zeros(7))
    after.replan = True
    door = {"door_open_deg": 54.2}
    assert "planned again" in _after_release()(after, PLANNER, Arm(), door)
    assert after.planned == [door]


def test_a_short_swing_whose_new_plan_fails_refuses():
    after = After(np.zeros(7), ok=False)
    after.replan = True
    with pytest.raises(Refused, match="gripper open"):
        _after_release()(after, PLANNER, Arm(), {"door_open_deg": 54.2})


def _wait_settled():
    """push_open.wait_settled and its settings, with a clock the test steps (each sleep moves it on)."""
    tree = ast.parse(PUSH_OPEN.read_text())
    names = {"SETTLE_DEG", "SETTLE_WINDOW_S", "SETTLE_MAX_S", "SETTLE_POLL_S"}
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "wait_settled")
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names)
    ]
    said = []
    pl = types.SimpleNamespace(_short_delta=lambda a, b: np.asarray(b) - np.asarray(a))
    scope = dict(np=np, pl=pl, say=said.append, time=types.SimpleNamespace(monotonic=None, sleep=None))
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PUSH_OPEN), "exec"), scope)
    return scope, said


class SettlingArm:
    """J5 relaxing after the jaws let the bar go: `deg_per_s` until `stops_at` s, then still."""

    def __init__(self, deg_per_s, stops_at):
        self.t, self.rate, self.stops_at = 0.0, deg_per_s, stops_at

    def sleep(self, s):
        self.t += s

    def get_state(self):
        q = np.zeros(7)
        q[4] = np.radians(self.rate * min(self.t, self.stops_at))
        return {"position": q, "ee_pos": np.zeros(7)}


def test_a_still_arm_is_read_after_one_window():
    scope, said = _wait_settled()
    arm = SettlingArm(0.0, 0.0)
    st = scope["wait_settled"](arm, clock=lambda: arm.t, sleep=arm.sleep)
    assert np.allclose(st["position"], 0.0)
    assert scope["SETTLE_WINDOW_S"] <= arm.t < scope["SETTLE_WINDOW_S"] + 0.05
    assert said == []


def test_the_arm_is_read_once_it_has_stopped_not_while_the_wrist_unloads():
    # 2026-12-10 03:48: J5 relaxed ~4 deg/s after the jaws opened; read at once, the back-off started 1.3 deg off
    scope, said = _wait_settled()
    arm = SettlingArm(4.0, 1.2)
    st = scope["wait_settled"](arm, clock=lambda: arm.t, sleep=arm.sleep)
    assert np.degrees(st["position"][4]) == pytest.approx(4.0 * 1.2)  # where the arm stays: a plan from it runs
    assert 1.2 + scope["SETTLE_WINDOW_S"] <= arm.t < 1.2 + scope["SETTLE_WINDOW_S"] + 0.05
    assert said and "settled" in said[0]


def test_an_arm_still_moving_is_read_after_the_longest_wait():
    scope, said = _wait_settled()
    arm = SettlingArm(2.0, 99.0)
    st = scope["wait_settled"](arm, clock=lambda: arm.t, sleep=arm.sleep)
    assert scope["SETTLE_MAX_S"] <= arm.t < scope["SETTLE_MAX_S"] + 0.05
    assert np.degrees(st["position"][4]) == pytest.approx(2.0 * arm.t)
    assert said and "still moving" in said[0]


def test_a_cancel_during_the_wait_stops_it():
    # the action's cancel or pause (the planner's checkpoint) is checked on every read, not only after the wait
    scope, said = _wait_settled()
    arm = SettlingArm(4.0, 99.0)

    class Cancelled(Exception):
        pass

    def checkpoint():
        if arm.t >= 0.3:
            raise Cancelled

    with pytest.raises(Cancelled):
        scope["wait_settled"](arm, checkpoint, clock=lambda: arm.t, sleep=arm.sleep)
    assert arm.t < 0.3 + 2 * scope["SETTLE_POLL_S"]
