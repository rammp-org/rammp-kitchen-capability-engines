"""twitch.py on the chair's arm model: each item's twitch goal is a few degrees, level, the camera
turned about its own centre; on a selection the move starts at once, the newest selection wins
(no backlog), and centre() puts the arm back at the look-at's end."""

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

_stubbed = "rammp_arm" not in sys.modules
if _stubbed:
    sys.modules["rammp_arm"] = types.SimpleNamespace(
        FRAME="arm_mount",
        TOOL_Z=0.0,
        GO_TO_SPEED_SCALE=0.3,
        JOINTS=[f"arm_joint_{i}" for i in range(1, 8)],
        CONTINUOUS=[0, 2, 4, 6],
    )
from fridge_peering_mode import level, poses, twitch  # noqa: E402

if _stubbed:
    del sys.modules["rammp_arm"]

from test_level import FRONT_O, HOME, T_EE_CAM, UP  # noqa: E402

URDF = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()
CFG = {"pan_twitch_max_deg": 4.0, "pan_twitch_speed": 15.0}
CONT = [0, 2, 4, 6]


class Arm:
    """Runs a trajectory in real time; its monitor cancels it where the arm is (PREEMPTED)."""

    def __init__(self, q, plan_ok=True):
        self.q, self.plan_ok = np.asarray(q, float).copy(), plan_ok
        self.sent, self.planned = [], 0
        self.lock = threading.Lock()

    def raw_joints(self):
        with self.lock:
            q = self.q.copy()
        q[CONT] = (q[CONT] + np.pi) % (2 * np.pi) - np.pi  # as the driver reports them
        return q

    def plan_to_joints(self, q, start):
        self.planned += 1
        return types.SimpleNamespace(success=self.plan_ok, message="" if self.plan_ok else "hit")

    def execute_joint_trajectory(self, names, points, feedback=None, monitor=None, **kw):
        points = list(points)
        start = np.asarray(points[0][1])
        d = (start - self.raw_joints() + np.pi) % (2 * np.pi) - np.pi
        assert np.max(np.abs(d)) < 1e-6, "not from the arm's joints"
        self.sent.append([np.asarray(p[1]) for p in points])
        t0 = time.monotonic()
        if feedback:
            feedback(None)
        for t, q, _ in points:
            while time.monotonic() - t0 < t:
                if monitor is not None and monitor():
                    return types.SimpleNamespace(error_code=-6, error_string="preempted")
                time.sleep(0.005)
            with self.lock:
                self.q = np.asarray(q, float).copy()
        return types.SimpleNamespace(error_code=0, error_string="")


class Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **_):
        self.lines.append(m)

    warning = info


def items():
    mk = lambda i, d: types.SimpleNamespace(item_id=i, center=tuple(FRONT_O + d))  # noqa: E731
    return [
        mk("left", [0.1, 0.15, 0.05]),
        mk("right", [0.1, -0.15, 0.05]),
        mk("low", [0.1, 0.0, -0.2]),
        mk("middle", [0.0, 0.0, 0.0]),
    ]


@pytest.fixture(scope="module")
def lv():
    return level.Level(URDF, T_EE_CAM)


@pytest.fixture
def centre(lv):
    """The look-at's end from home (level, at the front's centre)."""
    T0 = lv.cameras(HOME)[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = poses.look_at(T0[:3, 3], FRONT_O, UP), T0[:3, 3]
    q, _ = lv.goal(T, HOME)
    return q


def make(lv, centre, **kw):
    arm, log = Arm(centre, **kw), Log()
    t = twitch.Twitcher(arm, lv, CFG, arm.raw_joints(), log, UP)
    t.prepare(items())
    return t, arm, log


def test_goals_turn_the_camera_a_few_degrees_level_about_its_centre(lv, centre):
    t, arm, log = make(lv, centre)
    assert set(t.goals) == {"left", "right", "low", "middle"} and arm.planned == 4
    c0 = lv.cameras(t.q_centre)[0]
    for q, angle in t.goals.values():
        c = lv.cameras(q)[0]
        turn = np.degrees(np.arccos(np.clip(c[:3, 2] @ c0[:3, 2], -1, 1)))
        assert (
            turn == pytest.approx(np.degrees(angle), abs=0.1) and turn <= 4.0 + 0.12
        )  # the IK tolerance
        assert np.linalg.norm(c[:3, 3] - c0[:3, 3]) < 1e-3  # about its own centre
        assert abs(np.degrees(lv.rolls(q)[0])) < 0.2  # level
        assert np.degrees(np.max(np.abs(q - t.q_centre))) < 15.0
    assert t.goals["middle"][1] < np.radians(0.5)  # the item it looks at already: ~no turn
    assert max(a for _, a in t.goals.values()) == pytest.approx(np.radians(4.0))  # the cap
    assert any("pan twitch: 4 of 4" in m for m in log.lines)
    t.stop()


def test_a_goal_curobo_refuses_gets_no_twitch(lv, centre):
    t, arm, log = make(lv, centre, plan_ok=False)
    assert not t.goals and t._thread is None
    t.aim("left")
    assert not arm.sent and any("none for" in m for m in log.lines)


def test_the_newest_selection_wins_and_centre_returns(lv, centre):
    t, arm, _ = make(lv, centre)
    t.aim("left")
    time.sleep(0.08)  # under way
    t.aim("right")
    t.aim("low")  # right never sent: no backlog
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (len(arm.sent) >= 2 and t._at == "low"):
        time.sleep(0.01)
    ends = [s[-1] for s in arm.sent]
    assert len(arm.sent) == 2
    assert np.allclose(ends[0], twitch.same_branch(t.goals["left"][0], ends[0]))
    assert np.allclose(ends[1], twitch.same_branch(t.goals["low"][0], ends[1]))
    assert len(arm.sent[0]) == twitch.POINTS + 1  # sent whole, cut short by its monitor
    # every move is level on the way: no roll past 0.3 deg
    for s in arm.sent:
        assert np.max(np.abs(np.degrees(lv.rolls(np.array(s))))) < 0.3
    lat = [v for _, v in t.fired]
    assert lat and max(lat) < 0.2  # from the selection to the arm's first feedback
    t.centre()
    q = arm.raw_joints()
    assert np.max(np.abs(twitch.same_branch(t.q_centre, q) - q)) < 1e-6
    n = len(arm.sent)
    t.aim("right")  # after centre(): nothing
    time.sleep(0.05)
    assert len(arm.sent) == n


def test_same_branch_and_min_jerk():
    q = np.array([3.5, 0, -3.0, 0, 0, 0, 0])
    ref = np.array([-2.8, 0, 3.2, 0, 0, 0, 0])
    got = twitch.same_branch(q, ref)
    assert got[0] == pytest.approx(3.5 - 2 * np.pi) and got[2] == pytest.approx(-3.0 + 2 * np.pi)
    pts = twitch.min_jerk(np.zeros(7), np.ones(7) * 0.1, 0.4)
    assert pts[0][0] == 0.0 and pts[-1][0] == pytest.approx(0.4)
    assert np.allclose(pts[-1][1], 0.1) and np.allclose(pts[0][2], 0) and np.allclose(pts[-1][2], 0)
    assert twitch.duration_for(np.zeros(7), np.zeros(7), 0.0, 1.0) == twitch.MIN_S


def test_in_the_background_the_goals_arrive_and_the_twitch_follows(lv, centre):
    arm, log = Arm(centre), Log()
    t = twitch.Twitcher(arm, lv, CFG, arm.raw_joints(), log, UP)
    t.prepare(items(), background=True)  # returns at once
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and len(t.goals) < 4:
        time.sleep(0.01)
    assert set(t.goals) == {"left", "right", "low", "middle"}
    t.aim("left")
    while time.monotonic() < deadline and t._at != "left":
        time.sleep(0.01)
    assert t._at == "left"
    t.stop()
    assert t._thread is None


def test_stopped_during_the_background_checks_no_more_are_made(lv, centre):
    arm, log = Arm(centre), Log()
    gate = threading.Event()
    plan = arm.plan_to_joints

    def slow_plan(q, start):
        gate.wait(1.0)
        return plan(q, start)

    arm.plan_to_joints = slow_plan
    t = twitch.Twitcher(arm, lv, CFG, arm.raw_joints(), log, UP)
    t.prepare(items(), background=True)
    t._closed = True  # stop()'s flag, set while the first check is in flight
    gate.set()
    t.stop()
    assert arm.planned == 1 and not arm.sent


def test_go_to_takes_the_arm_to_a_routes_start_by_the_twitchs_own_move(lv, centre):
    t, arm, _ = make(lv, centre)
    t.aim("left")
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and t._at != "left":
        time.sleep(0.01)
    t.stop()
    assert t.go_to(t.q_centre)  # a route planned before the goal was known starts at the centre
    q = arm.raw_joints()
    assert np.max(np.abs(twitch.same_branch(t.q_centre, q) - q)) < 1e-6
    assert t.go_to(t.goals["right"][0])
    assert not t.go_to(t.q_centre + 0.5)  # not a twitch configuration: the caller replans
