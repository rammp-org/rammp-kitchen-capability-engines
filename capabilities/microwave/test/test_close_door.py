"""CPU tests for the microwave close's plan and its line controller, on the gen_1_5 arm.

make test-arm ARGS=capabilities/microwave/test/test_close_door.py
"""

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet
import pytest
from capability_engine import sim
from capability_engine.arm_messages import GripperTarget, Plan

from microwave import close_door as cd
from microwave.kinematics import Chain
from microwave.open_door import VIEW_JOINTS_DEG

URDF = Path("/fixtures/urdf/gen_1_5.urdf")  # rammp-arm-test's fixture
VIEW = np.radians((21.5, -43.7, -92.4, -110.6, -58.7, -93.8, -165.6))  # open_door's view pose
# the door file the chair's open saved on 2026-12-04 (arm_mount)
DOOR = {
    "closed_normal": [-0.99960, 0.02812, 0.0],
    "closed_handle": [0.77037, -0.22251, 0.29906],
    "door_z": [0.22443, 0.41997],
    "door_mid": [0.80068, -0.12664, 0.34854],
    "hinge": [0.81529, 0.06447, 0.29618],
    "hinge_pivot": [0.83453, 0.08477, 0.29618],
    "door_open_deg": 90.0,
    "open_sign": -1.0,
}
# microwave_grab's level carry to near home: idealised (home's joints 1-4, the fingers' line exactly up), and as the
# arm held it on 12-08 9 pm (gripper 0.974), the fingers' line 10 deg off vertical
CARRY = np.radians((27.0, -114.9, 178.8, -125.2, 8.4, -54.5, -19.3))
REAL_CARRY = np.radians((29.92535, -117.9044, -178.58218, -127.31677, 2.11236, -64.75482, -14.4783))
# the door the open saved on 12-08 9 pm (its log), the microwave 7 cm nearer than on 12-04
DOOR_1208 = {
    "closed_normal": [-0.99955, 0.02999, 0.0],
    "closed_handle": [0.7122, -0.2517, 0.3311],
    "door_z": [0.242, 0.454],
    "hinge": [0.7532, 0.0359, 0.3271],
    "hinge_pivot": [0.7721, 0.0562, 0.3271],
    "door_open_deg": 90.0,
    "open_sign": -1.0,
}
# the door file the 12-09 closes ran on (its door_mid gives the face) and the carry they started from (gripper 0.987)
DOOR_1209 = {
    "closed_normal": [-0.99890, 0.04687, 0.0],
    "closed_handle": [0.68700, -0.17882, 0.32313],
    "door_z": [0.23599, 0.44796],
    "door_mid": [0.72222, -0.06650, 0.41921],
    "hinge": [0.72522, 0.13905, 0.31882],
    "hinge_pivot": [0.74370, 0.15915, 0.31882],
    "door_open_deg": 90.0,
    "open_sign": -1.0,
}
CARRY_1209 = np.radians((26.99283, -114.8788, 178.80666, -125.17741, 3.5148, -67.57959, 166.1579))
# 12-09 afternoon on the arm (data/microwave_runs_20261209_afternoon): the open 21:53's door (as its console logged
# it: the mean handle, the hinge's detected edge and its pivot, the door's heights; no door_mid), pushed to 101 deg, and
# the carry every close that afternoon started from (gripper 0.925)
DOOR_1209PM = {
    "closed_normal": [-1.0, 0.0054, 0.0],
    "closed_handle": [0.7192, -0.1404, 0.337],
    "door_z": [0.2505, 0.456],
    "hinge": [0.7635, 0.1415, 0.2953],
    "hinge_pivot": [0.7828, 0.1622, 0.2953],
    "door_open_deg": 100.76,
    "open_sign": -1.0,
}
CARRY_1209PM = np.radians((26.99545, -114.88397, 178.80797, -125.18245, 3.51666, -67.582, 156.7473))
# 12-10's two empty-hand closes on the arm (data/microwave_runs_20261209_night_20261210_morning), their door files as
# the opens wrote them (door_mid rebuilt from the close's logged plan). On the arm the hand met the shut door with the
# tool 3.5 cm (A, the first 10 N) and 4.0 cm (B, 13 N) out from the pivot along the normal; A's seat ended 1.6 cm past
# that
DOOR_1210A = {
    "closed_normal": [-1.0, 0.0005, 0.0],
    "closed_handle": [0.6776, -0.1646, 0.3229],
    "door_z": [0.2455, 0.442],
    "hinge": [0.718, 0.1116, 0.2552],
    "hinge_pivot": [0.7371, 0.1324, 0.2552],
    "door_mid": [0.7083, -0.0176, 0.3438],
    "door_open_deg": 101.256,
    "open_sign": -1.0,
}
DOOR_1210B = {
    "closed_normal": [-0.9995, 0.0319, 0.0],
    "closed_handle": [0.728, -0.1707, 0.3383],
    "door_z": [0.2835, 0.46],
    "hinge": [0.7633, 0.1393, 0.3364],
    "hinge_pivot": [0.7817, 0.1597, 0.3364],
    "door_mid": [0.7763, 0.0098, 0.3718],
    "door_open_deg": 99.63,
    "open_sign": -1.0,
}
MET_1210 = {"A": 0.035, "B": 0.040}


@pytest.fixture(scope="module")
def fk():
    return Chain(URDF.read_text())


@pytest.mark.parametrize(("door", "deg"), [(DOOR, 70.0), (DOOR, 90.0), (DOOR, 105.0), (DOOR_1209, 105.0)])
def test_plans_from_the_view_pose(fk, door, deg):
    df = cd.door_frame(door, deg)
    p = cd.plan(fk, df, VIEW)
    # the seat goes straight into the closed door's face, past where the hand's side meets it -- on the deeper of the
    # door file's face and the pivot's
    into = (p["near"] - p["end"])[:2] @ df["n"]
    assert into == pytest.approx(cd.SEAT_FROM_M + cd.EXT_M + df["face"] - cd.seat_face(df), abs=1e-6)
    assert cd.seat_face(df) <= min(df["face"], cd.HINGE_BEHIND_FACE)
    np.testing.assert_allclose(fk.pose(p["knots"][-1])[0], p["above"], atol=0.005)


def test_refuses_a_door_too_short_to_push(fk):
    df = cd.door_frame({**DOOR, "door_z": [0.30, 0.34]})
    with pytest.raises(cd.Refused, match="door too small"):
        cd.plan(fk, df, VIEW)


class FakeArm:
    """A perfect arm under the stream: the joints integrate the commanded velocities; the force is
    force(tool position). Records what was sent."""

    def __init__(self, fk, force=lambda pos: (0.0, 0.0, 0.0)):
        self.fk, self.force, self.q, self.sent, self.t = fk, force, VIEW.copy(), [], 0.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt

    def joint_states(self):
        return SimpleNamespace(position=self.q.copy(), age_s=0.0)

    def ee_state(self):
        return SimpleNamespace(force=self.force(self.fk.pose(self.q)[0]), age_s=0.0)

    @contextmanager
    def stream(self, controller, gains=None, timeout_s=None):
        arm = self

        class Stream:
            def send(self, qd):
                arm.sent.append(np.asarray(qd, float))
                arm.q = arm.q + np.asarray(qd, float) * cd.DT

        yield Stream()


def _push(fk, at, n=30.0):
    """A force of n N once the tool is `at` m along +x from the view pose's tool point."""
    x0 = fk.pose(VIEW)[0][0]
    return lambda pos: (0.0, 0.0, n if pos[0] - x0 > at else 0.0)


def _seat(fk, arm, **kw):
    quat = fk.pose(VIEW)[1]
    line = cd.Line(fk, None, quat, 10.0, seat=True, offset=(0.06, 0.0, 0.0), **kw)
    cd.stream_lines(arm, [line], clock=arm)
    return line


def test_seat_is_done_only_on_contact_between_the_thresholds(fk):
    arm = FakeArm(fk, _push(fk, 0.03, 15.0))
    line = _seat(fk, arm)
    assert line.done and line.why.startswith("contact")
    assert np.allclose(arm.sent[-1], 0.0)


def test_seat_has_no_force_ceiling_of_its_own(fk):
    arm = FakeArm(fk, _push(fk, 0.03, 30.0))
    line = _seat(fk, arm)
    assert line.done and line.why == "contact 30.0 N"
    assert np.allclose(arm.sent[-1], 0.0)


def test_a_line_without_force_done_runs_through_any_force(fk):
    quat = fk.pose(VIEW)[1]
    arm = FakeArm(fk, _push(fk, 0.0, 50.0))
    line = cd.Line(fk, None, quat, offset=(0.04, 0.0, 0.0))
    cd.stream_lines(arm, [line], clock=arm)
    assert line.done and line.why == "line end" and line.peak == pytest.approx(50.0)


def _latch(fk, at=0.02, gives=0.03, frame=0.045, n=25.0, ticks=10):
    """A door with a latch: n N from `at` m out for its first `ticks` (then it gives, nothing until `gives`), and n N
    again from `frame` (the door against its frame)."""
    x0, pressed = fk.pose(VIEW)[0][0], [0]

    def force(pos):
        x = pos[0] - x0
        if x > frame:
            return (0.0, 0.0, n)
        if at < x < gives and pressed[0] < ticks:
            pressed[0] += 1
            return (0.0, 0.0, n)
        return (0.0, 0.0, 0.0)

    return force


def test_a_seat_holds_its_force_before_it_counts_and_goes_on_through_a_latch(fk):
    """12-11 on the arm: the seat met 20 N 1.8-2.8 cm before the door stopped moving (a latch's resistance), stopped,
    and left it unlatched. With hold_s it counts only once the force has stayed past push_force that long."""
    arm = FakeArm(fk, _latch(fk))
    line = _seat(fk, arm, hold_s=cd.SEAT_HOLD_S)
    assert line.done and line.why.startswith("contact")
    assert fk.pose(arm.q)[0][0] - fk.pose(VIEW)[0][0] > 0.045  # through the latch, on to the frame
    held = [t for t, *_, f, _x, _y, _z, _tx, _ty, _tz in line.trace if f > 10.0]
    assert held and line.trace[-1][0] - min(t for t in held if t > line.trace[-1][0] - 1.0) >= cd.SEAT_HOLD_S - 0.05


def test_without_a_hold_the_seat_stops_at_the_latch(fk):
    arm = FakeArm(fk, _latch(fk))
    line = _seat(fk, arm)
    assert line.done and fk.pose(arm.q)[0][0] - fk.pose(VIEW)[0][0] < 0.035  # what 12-11 did


def test_a_held_seat_does_not_push_on_into_a_stiff_door(fk):
    """While it holds, its command isn't pushed on and eases back past SEAT_MAX_N: a stiff contact (here 50 N/cm, the
    twin's) doesn't build up to the 40-75 N it did with the command still advancing."""
    x0 = fk.pose(VIEW)[0][0]
    arm = FakeArm(fk, lambda pos: (0.0, 0.0, max(0.0, 5000.0 * (pos[0] - x0 - 0.02))))
    line = _seat(fk, arm, hold_s=cd.SEAT_HOLD_S)
    assert line.done and line.peak < cd.SEAT_MAX_N + 10.0


@pytest.mark.parametrize(("force_from", "force_to", "early"), [(0.005, 0.03, False), (0.045, 1.0, True)])
def test_the_empty_hands_sweep_ends_on_its_force_only_near_its_end(fk, force_from, force_to, early):
    """`watch`: the sweep's force counts only within SWEEP_WATCH_M of its end -- the door met its frame early (the real
    door nearer the arm than the model); further out it's the door's swing, and the sweep runs on."""
    quat, x0 = fk.pose(VIEW)[1], fk.pose(VIEW)[0][0]
    arm = FakeArm(fk, lambda pos: (0.0, 0.0, 25.0 if force_from < pos[0] - x0 < force_to else 0.0))
    line = cd.Line(fk, None, quat, 20.0, offset=(0.08, 0.0, 0.0), watch=(np.array([-1.0, 0.0, 0.0]), 0.03))
    cd.stream_lines(arm, [line], clock=arm)
    assert line.done
    assert line.why.startswith("met the shut door early") if early else line.why == "line end"


def test_seat_that_never_meets_the_door_is_not_done(fk):
    line = _seat(fk, FakeArm(fk))
    assert not line.done and line.why == "line end, no contact"


def test_lines_run_on_one_stream_and_stop_at_the_first_failure(fk):
    quat = fk.pose(VIEW)[1]
    arm = FakeArm(fk, _push(fk, 0.05))
    a = cd.Line(fk, None, quat, 8.0, offset=(0.04, 0.0, 0.0))
    b = cd.Line(fk, None, quat, 8.0, offset=(0.04, 0.0, 0.0))
    c = cd.Line(fk, None, quat, 8.0, offset=(0.04, 0.0, 0.0))
    ran = cd.stream_lines(arm, [a, b, c], clock=arm)
    assert ran == [a, b] and a.done and a.why == "line end"
    assert not b.done and b.why.startswith("contact")
    assert np.linalg.norm(b.start - a.goal) < 0.005  # a stopped at its end, not past it: b starts there


@pytest.mark.parametrize("force", [0.0, 5.0])  # never meets the door / pressed on it under the seat's threshold
def test_the_back_off_runs_after_a_seat_that_was_not_done(fk, force):
    """12-11 on the arm: a seat that ran to its line's end (or stopped making progress) left the stream with the hand
    pressed on the door; leaving the stream restored the driver's default contact limits (J6 4 N.m) and tripped them.
    The back-off (`always`) runs first, on the same stream, then the stream ends."""
    quat = fk.pose(VIEW)[1]
    arm = FakeArm(fk, _push(fk, 0.02, force))
    seat = cd.Line(fk, None, quat, 10.0, seat=True, offset=(0.06, 0.0, 0.0))
    back = cd.Line(fk, None, quat, offset=(-cd.BACK_OFF_M, 0.0, 0.0), carry_f0=True, always=True)
    after = cd.Line(fk, None, quat, offset=(0.0, 0.0, 0.02))
    ran = cd.stream_lines(arm, [seat, back, after], clock=arm)
    assert ran == [seat, back] and not seat.done and seat.why == "line end, no contact"
    assert back.done and np.linalg.norm(fk.pose(arm.q)[0] - back.goal) < 0.005
    assert np.allclose(arm.sent[-1], 0.0)


def test_the_back_off_does_not_run_on_a_stale_arm_state(fk):
    quat = fk.pose(VIEW)[1]
    arm = FakeArm(fk, lambda pos: (float("nan"), 0.0, 0.0))
    seat = cd.Line(fk, None, quat, 10.0, seat=True, offset=(0.06, 0.0, 0.0))
    back = cd.Line(fk, None, quat, offset=(-cd.BACK_OFF_M, 0.0, 0.0), carry_f0=True, always=True)
    assert cd.stream_lines(arm, [seat, back], clock=arm) == [seat] and seat.why == cd.STALE_WHY


def test_only_the_back_off_follows_a_line_that_stopped(fk):
    """A sweep that stopped: the seat isn't run, nor the back-off (it follows the seat only)."""
    quat = fk.pose(VIEW)[1]
    arm = FakeArm(fk, _push(fk, 0.02, 30.0))
    sweep = cd.Line(fk, None, quat, 8.0, offset=(0.06, 0.0, 0.0))
    seat = cd.Line(fk, None, quat, 10.0, seat=True, offset=(0.06, 0.0, 0.0))
    back = cd.Line(fk, None, quat, offset=(-cd.BACK_OFF_M, 0.0, 0.0), carry_f0=True, always=True)
    assert cd.stream_lines(arm, [sweep, seat, back], clock=arm) == [sweep] and not sweep.done


def test_a_non_finite_force_stops_the_stream(fk):
    arm = FakeArm(fk, lambda pos: (float("nan"), 0.0, 0.0))
    line = _seat(fk, arm)
    assert not line.done and line.why == "stale or invalid arm state"
    assert np.allclose(arm.sent[-1], 0.0)


def test_the_gripper_closes_with_the_reach_above_the_door(fk, tmp_path, monkeypatch):
    """No gripper call of its own while the arm stands still: the reach above the door carries the gripper's target."""
    monkeypatch.setattr(cd.dc, "RUNS_DIR", tmp_path / "runs")
    arm = FakeArm(fk)
    arm.calls = []
    arm.get_state = lambda: {"position": arm.q, "ee_pos": np.r_[fk.pose(arm.q)], "gripper_pos": 1.0}
    arm.gripper = lambda *a, **kw: arm.calls.append(("gripper", a, kw)) or True
    arm.go_to_joint_configs = lambda targets, label, **kw: arm.calls.append(("reach", label, kw)) or True
    assert cd.run(arm, fk, True, mock=True, door=DOOR)  # mock: it ends once above the door
    assert arm.calls == [("reach", "close: above the door", {"gripper": _MOVING_GRIP})]


def _reach(fk, tmp_path, monkeypatch, answer, q0=None, **run_kw):
    """What cd.run's reach above the door asks of an arm with a planner, for a door open 90 deg: `answer(start,
    goal, plan)` is the planner's Plan to the joints asked (`plan`: the close's own, from VIEW). `q0`: where the arm
    starts (default VIEW). The calls, in order."""
    monkeypatch.setattr(cd.dc, "RUNS_DIR", tmp_path / "runs")
    arm = FakeArm(fk)
    arm.calls = []
    plan = cd.plan(fk, cd.door_frame(DOOR), VIEW)
    plan["way"] = cd.reach_above(fk, VIEW, plan["above"], plan["quat"])[0]
    arm.get_state = lambda: {"position": arm.q, "ee_pos": np.r_[fk.pose(arm.q)], "gripper_pos": 1.0}
    arm.gripper = lambda *a, **kw: arm.calls.append(("gripper", *a)) or True
    arm.go_to_joint_configs = lambda targets, label, **kw: arm.calls.append(("knots", len(targets), kw)) or True
    arm.set_obstacles = lambda boxes, **kw: arm.calls.append(("world", [b["name"] for b in boxes])) or (True, "")
    arm.plan_to_joints = lambda goal, start: answer(np.asarray(start), np.asarray(goal), plan)

    def execute(names, points, speed_scale=None, **kw):
        arm.calls.append(("run", len(points), speed_scale, kw))
        arm.q = np.asarray(points[-1][1], float)
        return SimpleNamespace(error_code=0, error_string="")

    def to_start(ai, q, label, **kw):
        arm.calls.append(("to start", label))
        arm.q = np.asarray(q, float)
        return True

    monkeypatch.setattr(cd.dc, "checked_curobo_move", to_start)
    arm.execute_joint_trajectory = execute
    if q0 is not None:
        arm.q = np.asarray(q0, float)
    assert cd.run(arm, fk, True, mock=True, door=DOOR, **run_kw)  # mock: it ends once above the door
    return arm.calls, plan


_MOVING_GRIP = GripperTarget(1.0, speed=cd.dc.GRIPPER_ON_THE_MOVE_SPEED)  # closing while the arm moves: slower


def _as_plan(qs):
    qs = np.asarray(qs, float)
    return Plan(True, "ok", t=np.linspace(0.0, 2.0, len(qs)), q=qs, qd=np.zeros_like(qs))


def _direct(start, goal, plan):
    """Every joint straight to the goal together, as cuRobo plans with nothing in the way."""
    return _as_plan(np.linspace(start, goal, 40))


def test_the_reach_above_the_door_is_one_curobo_move_with_the_door_in_its_world(fk, tmp_path, monkeypatch):
    """12-08 on the arm: three legs planned one by one at full speed and joined ran the hand at 0.17 then 0.47 m/s."""
    calls, _ = _reach(fk, tmp_path, monkeypatch, _direct)
    boxes = ["door_model_door", "door_model_handle", "door_model_body", "door_model_wall"]
    assert calls[0] == ("world", boxes) and calls[-1] == ("world", [])  # cuRobo plans round them; cleared after
    assert sorted(calls[1:-1], key=str) == [("gripper", 1.0), ("run", 40, cd.dc.rammp_arm.GO_TO_SPEED_SCALE, {})]


def _through_the_door(start, goal, plan):
    """A path that takes the hand down beside the door and on into its face before it ends above it."""
    df = cd.door_frame(DOOR)
    down, _ = cd.follow(fk_ := Chain(URDF.read_text()), plan["way"][-1], plan["above"], plan["pre"], plan["quat"])
    face = plan["pre"] - np.r_[cd.outward(df, df["deg"]), 0.0] * (cd.HAND_HALF_M + cd.PRE_M)
    into, _ = cd.follow(fk_, down[-1], plan["pre"], face, plan["quat"])
    return _as_plan([start, *plan["way"], *down, *into, goal])


@pytest.mark.parametrize("answer", [lambda *a: Plan(False, "PLANNING_FAILED"), _through_the_door])
def test_the_reach_goes_through_the_checked_ways_points_where_curobo_has_no_clear_move(
    fk, tmp_path, monkeypatch, answer
):
    monkeypatch.setattr(cd.dc, "FREE_MOVE_MAX_SWING_RAD", np.pi)  # the free move's own checks pass that path
    calls, _ = _reach(fk, tmp_path, monkeypatch, answer)
    assert [c[0] for c in calls] == ["world", "world", "knots"]  # nothing run of cuRobo's; the door out of its world
    assert calls[-1] == ("knots", cd.APPROACH_KNOTS, {"gripper": _MOVING_GRIP})


_HOME = np.asarray(VIEW, float) + np.radians([20.0, -30.0, 0.0, -20.0, 0.0, 30.0, 0.0])


def test_planned_from_the_view_pose_the_reach_starts_where_the_arm_is(fk, tmp_path, monkeypatch):
    """12-08, the user: skip the view pose. The way is planned from it; cuRobo's one move starts from here."""
    starts = []

    def answer(start, goal, plan):
        starts.append(start)
        np.testing.assert_allclose(goal, plan["way"][-1])  # the way planned from VIEW
        return _direct(start, goal, plan)

    calls, _ = _reach(fk, tmp_path, monkeypatch, answer, q0=_HOME, plan_from=VIEW)
    np.testing.assert_allclose(starts[0], _HOME)
    assert "to start" not in [c[0] for c in calls]


def test_without_curobos_move_the_arm_goes_where_the_way_was_planned_from_first(fk, tmp_path, monkeypatch):
    fail = lambda *a: Plan(False, "PLANNING_FAILED")  # noqa: E731
    calls, _ = _reach(fk, tmp_path, monkeypatch, fail, q0=_HOME, plan_from=VIEW)
    assert [c[0] for c in calls] == ["world", "world", "to start", "knots"]
    calls, _ = _reach(fk, tmp_path, monkeypatch, fail, plan_from=VIEW)  # already there: straight on
    assert [c[0] for c in calls] == ["world", "world", "knots"]


def test_the_plan_from_its_own_process_is_the_same_plan(fk):
    df = cd.door_frame(DOOR, 90.0)
    here, apart = cd.plan(fk, df, VIEW), cd.plan_apart(fk, df, VIEW)
    assert here.keys() == apart.keys()
    for k in here:
        np.testing.assert_array_equal(np.asarray(here[k]), np.asarray(apart[k]))


@pytest.mark.parametrize(
    ("door", "start", "holding"),
    [(DOOR_1210B, VIEW, False), (DOOR_1208, VIEW, False), (DOOR_1209, CARRY_1209, True)],
)
def test_the_plan_search_sends_each_candidate_as_it_checks_it(fk, door, start, holding):
    """plan_apart's on_try (the UI's planning view) gets every candidate the forked search checks, in order: the
    refused ones with their reason, then the plan, whose path ends above the door, down, the sweep and the seat."""
    df = cd.door_frame(door)
    tries = []
    p = cd.plan_apart(fk, df, start, holding=holding, on_try=lambda pts, ok, why: tries.append((pts, ok, why)))
    assert tries and tries[-1][1] and all(not ok and why for _, ok, why in tries[:-1])
    np.testing.assert_array_equal(p["above"], cd.plan(fk, df, start, holding=holding)["above"])  # the same plan
    path = np.asarray(tries[-1][0])
    assert path.shape[1] == 3 and len(path) > 4
    np.testing.assert_allclose(path[-4:], [p["above"], p["pre"], p["near"], p["end"]], atol=1e-9)


def test_a_view_that_fails_never_stops_the_search(fk):
    def broken(*_):
        raise RuntimeError("UI down")

    df = cd.door_frame(DOOR_1208)
    np.testing.assert_array_equal(cd.plan_apart(fk, df, VIEW, on_try=broken)["above"], cd.plan(fk, df, VIEW)["above"])


def test_a_refusal_comes_back_from_the_plan_process(fk):
    df = cd.door_frame({**DOOR, "door_z": [0.30, 0.34]})
    with pytest.raises(cd.Refused, match="door too small"):
        cd.plan_apart(fk, df, VIEW)


def test_the_close_ends_at_home_with_the_shut_door_in_curobos_world(fk):
    calls = []
    arm = SimpleNamespace(
        set_obstacles=lambda boxes, **kw: calls.append(("world", [b["name"] for b in boxes])) or (True, ""),
        go_to_preset=lambda name, *a, **kw: calls.append(("preset", name)) or True,
    )
    assert cd.return_home(arm, cd.door_frame(DOOR))
    assert calls[1] == ("preset", "home") and calls[0] == (
        "world",
        ["door_model_door", "door_model_handle", "door_model_body", "door_model_wall"],
    )
    assert calls[-1] == ("world", [])  # the door out of cuRobo's world again


def test_the_empty_hand_goes_to_the_look_pose_with_the_open_door_in_curobos_world(fk):
    calls = []
    arm = SimpleNamespace(
        joint_states=lambda: SimpleNamespace(position=np.radians(VIEW)),
        set_obstacles=lambda boxes, **kw: calls.append(("world", [b["name"] for b in boxes])) or (True, ""),
        go_to_preset=lambda name, *a, **kw: calls.append(("preset", name)) or True,
    )
    assert cd.to_peer(arm, cd.door_frame(DOOR))
    assert calls[1] == ("preset", "home") and calls[0][0] == "world" and len(calls[0][1]) == 4
    assert calls[-1] == ("world", [])


def test_no_move_to_the_look_pose_from_there(fk):
    arm = SimpleNamespace(
        joint_states=lambda: SimpleNamespace(position=np.radians(np.add(cd.PEER_JOINTS_DEG, 2.0))),
        go_to_preset=lambda *a, **kw: pytest.fail("moved"),
    )
    assert cd.to_peer(arm, cd.door_frame(DOOR))


@pytest.mark.parametrize(("why", "raises"), [("ended PLANNING_FAILED no path", False), ("goal REJECTED", True)])
def test_a_look_pose_cuRobo_cannot_reach_looks_from_where_the_arm_is_a_rejected_goal_fails(fk, why, raises):
    arm = SimpleNamespace(
        joint_states=lambda: SimpleNamespace(position=np.radians(VIEW)),
        set_obstacles=lambda boxes, **kw: (True, ""),
        go_to_preset=lambda *a, **kw: False,
        last_error=f"RammpArm: go_to_preset home {why}",
    )
    if raises:
        with pytest.raises(cd.ArmGoalFailed, match="look at the microwave"):
            cd.to_peer(arm, cd.door_frame(DOOR))
    else:
        assert not cd.to_peer(arm, cd.door_frame(DOOR))


@pytest.mark.parametrize("holding", [False, True])
def test_the_close_extends_its_seat_and_watches_only_the_empty_hands_sweep(fk, tmp_path, monkeypatch, holding):
    monkeypatch.setattr(cd.dc, "RUNS_DIR", tmp_path / "runs")
    arm = FakeArm(fk)
    arm.get_state = lambda: {"position": arm.q, "ee_pos": np.r_[fk.pose(arm.q)], "gripper_pos": 1.0}
    monkeypatch.setattr(cd, "reach", lambda *a, **kw: True)
    monkeypatch.setattr(cd, "return_home", lambda ai, df, found_m=0.0: True)
    got = []

    def stream(ai, lines):
        got.extend(lines)
        for line in lines:
            line.done, line.why = True, "line end"
        return lines

    monkeypatch.setattr(cd, "stream_lines", stream)
    try:
        cd.run(arm, fk, True, door=DOOR, holding=holding)
    except cd.Refused:
        pytest.skip("this door doesn't plan for this hand from VIEW")
    _down, sweep, seat, _back = got
    assert (sweep.watch is None) == holding
    assert seat.hold_s == cd.SEAT_HOLD_S and seat.seat and sweep.goal is not None and seat.goal is not None
    # the seat aims SEAT_EXTRA_M further in than the planned end, which is SEAT_FROM_M + EXT_M past the sweep's end
    assert np.linalg.norm(seat.goal[:2] - sweep.goal[:2]) == pytest.approx(
        cd.SEAT_FROM_M + cd.EXT_M + cd.SEAT_EXTRA_M, abs=0.03
    )


def test_a_refused_return_home_says_so_and_holds(fk):
    arm = SimpleNamespace(
        set_obstacles=lambda boxes, **kw: (True, ""),
        go_to_preset=lambda *a, **kw: False,
        last_error="RammpArm: go_to_preset home ended PLANNING_FAILED no path",
    )
    assert not cd.return_home(arm, cd.door_frame(DOOR))


@pytest.mark.parametrize(
    "why",
    ["RammpArm: go_to_preset home: goal REJECTED -- nothing moved", "RammpArm: go_to_preset home ended PREEMPTED"],
)
def test_a_home_goal_the_driver_rejected_or_aborted_fails_the_close_not_asked_again(why):
    """REVIEW_RULES C5: a rejected or aborted arm goal ends the action failed, no automatic retry (it can mean an
    e-stop or lost control); a way cuRobo couldn't find (PLANNING_FAILED) is only "not home"."""
    sent = []
    arm = SimpleNamespace(set_obstacles=lambda boxes, **kw: (True, ""), last_error=why)
    arm.go_to_preset = lambda name, *a, **kw: sent.append(name) or False
    with pytest.raises(cd.ArmGoalFailed, match="the door is shut"):
        cd.return_home(arm, cd.door_frame(DOOR), -0.03)
    assert sent == ["home"]


@pytest.mark.parametrize(("off", "found"), [(-0.03, -0.03), (0.0, 0.0), (0.025, 0.025), (0.09, 0.0)])
def test_where_the_seat_found_the_shut_door(off, found):
    """The back-off ends BACK_OFF_M out from where the seat met the door; the sweep ended SEAT_FROM_M out from the
    model's shut face: a door `off` further out shows as that (beyond DOOR_FOUND_MAX_M: not a measurement, 0)."""
    df = cd.door_frame(DOOR)
    n = np.r_[df["n"], 0.0]
    near = np.array([0.6, -0.2, 0.4])
    tool = SimpleNamespace(pose=lambda q: (np.asarray(q, float), None))  # the joints are the tool's position here
    backed = near + n * (cd.BACK_OFF_M - cd.SEAT_FROM_M + off) + np.array([0.0, 0.0, 0.01])
    assert cd.door_found_m(tool, df, backed, near) == pytest.approx(found, abs=1e-9)


@pytest.mark.parametrize(
    ("found", "first_error", "plans"),
    [
        (-0.03, "PLANNING_FAILED MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start collides", 2),
        (-0.03, "PLANNING_FAILED MotionGenStatus.IK_FAIL", 1),  # not the start: not asked again
        (0.02, "PLANNING_FAILED MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start collides", 1),
        (0.0, "PLANNING_FAILED MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start collides", 1),
    ],
)
def test_a_start_in_the_modelled_door_is_planned_again_with_the_door_where_the_seat_found_it(found, first_error, plans):
    """The back-off ends BACK_OFF_M off the real door: the world state's microwave 3 cm in front of it took the
    empty hand's start into the padded model (cuRobo, twin back-offs: INVALID_START_STATE_WORLD_COLLISION). Then the
    door goes where the seat found it, only deeper, and the way home is planned again."""
    sent, answers = [], [False, True]
    arm = SimpleNamespace(set_obstacles=lambda boxes, **kw: sent.append(boxes) or (True, ""), last_error="")

    def go(name, *a, **kw):
        ok = answers.pop(0)
        arm.last_error = "" if ok else f"RammpArm: go_to_preset {name} ended {first_error}"
        return ok

    arm.go_to_preset = go
    df = cd.door_frame(DOOR)
    assert cd.return_home(arm, df, found) is (plans == 2)
    worlds = [b for b in sent if b]  # (each followed by the world cleared)
    assert len(worlds) == plans
    if plans == 2:
        for a, b in zip(*worlds, strict=True):
            np.testing.assert_allclose(
                np.subtract(b["position"], a["position"]), np.r_[df["n"], 0.0] * found, atol=1e-4
            )
            assert a["dims"] == b["dims"] and a["rpy_deg"] == b["rpy_deg"]


def _shut_then(fk, tmp_path, monkeypatch, done=("down", "sweep", "seat", "back-off"), home=True, why="stopped"):
    """cd.run with the streamed lines ending done where named (`done`), the others with `why`, the way home answering
    `home`: what it returns, and RETURNED_HOME."""
    monkeypatch.setattr(cd.dc, "RUNS_DIR", tmp_path / "runs")
    arm = FakeArm(fk)
    arm.get_state = lambda: {"position": arm.q, "ee_pos": np.r_[fk.pose(arm.q)], "gripper_pos": 1.0}
    monkeypatch.setattr(cd, "reach", lambda *a, **kw: True)
    monkeypatch.setattr(cd, "return_home", lambda ai, df, found_m=0.0: home)

    def stream(ai, lines):  # as stream_lines: after a line that stopped, only an `always` one (the back-off)
        names = ["down", "sweep", "seat", "back-off"]
        for k, (name, line) in enumerate(zip(names, lines, strict=True)):
            line.done, line.why = name in done, "line end" if name in done else why
            if not line.done:
                nxt = lines[k + 1] if k + 1 < len(lines) and lines[k + 1].always else None
                if nxt is not None:
                    nxt.done, nxt.why = names[k + 1] in done, "line end"
                return lines[: k + 2] if nxt is not None else lines[: k + 1]
        return lines

    monkeypatch.setattr(cd, "stream_lines", stream)
    return cd.run(arm, fk, True, door=DOOR), cd.RETURNED_HOME


@pytest.mark.parametrize("done", [("down", "sweep", "seat", "back-off"), ("down",)])
def test_a_close_records_a_rosbag_when_record_bag_is_on(fk, tmp_path, monkeypatch, done):
    """record_bag (the node sets recording.BAG): each close records into its run folder, as each open does, and
    closes it however the close ended."""
    from microwave import recording

    bags = []

    class Bag:
        def __init__(self, run_dir):
            self.run_dir, self.closed = run_dir, False
            bags.append(self)

        def close(self):
            self.closed = True
            return 0

    monkeypatch.setattr(recording, "BAG", Bag)
    _shut_then(fk, tmp_path, monkeypatch, done=done)
    assert len(bags) == 1 and bags[0].closed and bags[0].run_dir.parent == tmp_path / "runs"
    assert bags[0].run_dir.name.endswith("_close")


@pytest.mark.parametrize("home", [True, False])
def test_a_shut_door_is_a_done_close_home_or_not(fk, tmp_path, monkeypatch, home):
    """12-11 on the arm: a close whose way home failed was reported failed, though the door was shut."""
    assert _shut_then(fk, tmp_path, monkeypatch, home=home) == (True, home)


def test_a_back_off_that_stopped_after_the_seat_is_a_done_close_not_home(fk, tmp_path, monkeypatch):
    assert _shut_then(fk, tmp_path, monkeypatch, done=("down", "sweep", "seat")) == (True, False)


def test_a_close_whose_sweep_stopped_stopped_short(fk, tmp_path, monkeypatch):
    assert _shut_then(fk, tmp_path, monkeypatch, done=("down",)) == (False, None)


@pytest.mark.parametrize("why", ["line end, no contact", "no progress at 3.1 cm", "tracking error 4.2 cm"])
def test_a_seat_under_its_force_after_a_full_sweep_is_a_done_close(fk, tmp_path, monkeypatch, capsys, why):
    """12-11 on the arm: the door shut (the sweep had it within SEAT_FROM_M of its frame, the seat pushed on), but a
    seat that ended under its force was reported a failed close. It backs off and goes home as any done close."""
    assert _shut_then(fk, tmp_path, monkeypatch, done=("down", "sweep", "back-off"), why=why) == (True, True)
    assert f"({why}) after a full sweep -- the door is shut" in capsys.readouterr().out


def test_a_seat_on_a_stale_arm_state_stops_short(fk, tmp_path, monkeypatch):
    assert _shut_then(fk, tmp_path, monkeypatch, done=("down", "sweep"), why=cd.STALE_WHY) == (False, None)


@pytest.mark.parametrize(
    ("door", "deg", "start"),
    [
        (DOOR, 70.0, CARRY),
        (DOOR, 90.0, REAL_CARRY),
        (DOOR_1209, 70.0, CARRY_1209),
        (DOOR_1209, 90.0, CARRY),
        (DOOR_1209, 90.0, REAL_CARRY),
        (DOOR_1208, 90.0, REAL_CARRY),
        (DOOR_1209, 90.0, CARRY_1209),
        (DOOR_1209PM, None, CARRY_1209PM),  # 12-09 afternoon: the door at the file's 101 deg, its handle 30 cm out
        (DOOR_1209PM, 90.0, CARRY_1209PM),
    ],
)
def test_holding_plans_the_container_level(fk, door, deg, start):
    df = cd.door_frame(door, deg)
    p = cd.plan(fk, df, start, holding=True)
    assert p["holding"] and cd.carry_tilt_deg(p["quat"]) < 1e-6  # level at the door
    # never tipped further than carried, on the way over and on the way back
    most = max(cd.carry_tilt_deg(fk.pose(start)[1]), cd.HOLD_TILT_TOL_DEG)
    assert all(cd.carry_tilt_deg(fk.pose(q)[1]) <= most for q in [*p["over"], *p["knots"]])
    # the container, not the hand, meets the door; and nowhere near the hinge
    assert cd.container_leads(df, p["quat"]) == ""
    for at in (p["pre"], p["near"], p["end"]):
        gap = np.linalg.norm(at[:2] + cd.container_tool(p["quat"])[:, :2] - df["H"], axis=1).min()
        assert gap >= cd.HOLD_HINGE_CLEAR_M
    # u is the container's on the closed door: the seat's end puts its axis u from the hinge
    axis = p["end"][:2] + cd.container_axis(p["quat"])[:2]
    assert (axis - df["H"]) @ df["e"] == pytest.approx(p["u"], abs=1e-6)
    # the way back from the back-off's end passes, and ends level over where the close started
    off = p["near"] + np.r_[df["n"], 0.0] * (cd.BACK_OFF_M - cd.SEAT_FROM_M)
    q_off = cd.follow(fk, p["knots"][-1], p["above"], p["pre"], p["quat"])[0][-1]
    q_off = cd.follow(fk, q_off, p["pre"], p["near"], p["quat"])[0][-1]
    q_off = cd.follow(fk, q_off, p["near"], off, p["quat"])[0][-1]
    back, why = cd.way_back(fk, df, q_off, p["over"], p["above"], p["pre"], p["quat"])
    assert back is not None, why
    end = fk.pose(back[-1])[0]
    assert np.linalg.norm(end[:2] - fk.pose(start)[0][:2]) < 0.01 and cd.carry_tilt_deg(fk.pose(back[-1])[1]) < 0.5


def test_the_wall_stands_beside_the_microwave_on_its_hinge_side():
    df = cd.door_frame(DOOR_1209)
    (c, half, yaw), body = cd.wall_box(df), cd.boxes(df, 0.0)[2]
    assert cd.boxes(df, 0.0)[3][0] == pytest.approx(c)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    assert rot[:, 0] == pytest.approx(df["e"])  # its x along the closed door, hinge -> handle
    corners = c[:2] + np.array([[sx * half[0], sy * half[1]] for sx in (-1, 1) for sy in (-1, 1)]) @ rot.T
    u, v = (corners - df["H"]) @ df["e"], (corners - df["H"]) @ df["n"]
    body_u = (body[0][:2] - df["H"]) @ df["e"] - body[1][0]  # the body's hinge side
    assert u.max() == pytest.approx(body_u - cd.WALL_GAP_M)  # WALL_GAP_M out from the microwave's side
    assert v.max() == pytest.approx(df["face"] + cd.WALL_FRONT_M)  # ahead of the door's face at the hinge
    assert v.min() == pytest.approx(df["face"] - cd.DOOR_T - cd.BODY_DEPTH_M)  # back to the body's back
    assert c[2] - half[2] < df["z"][0] and c[2] + half[2] > df["z"][1]


def test_holding_pushes_the_shut_door_nearer_the_hinge_clear_of_the_handle(fk):
    """12-09 on the arm the container pushed the shut door 14 cm in from the handle, the model's handle 3.6 cm off its
    side, and caught the handle. It pushes nearer the hinge, the handle further off."""
    df = cd.door_frame(DOOR_1209)
    p = cd.plan(fk, df, CARRY_1209, holding=True)
    assert df["u_h"] - p["u"] >= cd.HOLD_U_FROM_HANDLE_M[2] - 1e-9  # 12-09: 0.14
    down, _ = cd.follow(fk, p["knots"][-1], p["above"], p["pre"], p["quat"])
    sweep, _ = cd.follow(fk, down[-1], p["pre"], p["near"], p["quat"])
    seat, _ = cd.follow(fk, sweep[-1], p["near"], p["end"], p["quat"])
    for q in seat:
        pos, qt = fk.pose(q)
        handle = cd.boxes(df, cd.touch_deg(df, pos, np.vstack(cd.push_body(qt))), body=False)[1:]
        assert cd._container_clearance(fk, q, handle) >= cd.HOLD_HANDLE_CLEAR_M
    assert cd._container_clearance(fk, seat[-1], cd.boxes(df, 0.0, body=False)[1:]) > 0.05
    # and nothing comes near the wall beside the microwave
    wall = [cd.wall_box(df)]
    assert min(cd._container_clearance(fk, q, wall) for q in [*down, *sweep, *seat]) > 0.10


def test_holding_plans_a_way_over_clear_of_the_chair(fk, monkeypatch):
    """The 12-08 door with its handle at (0.70, -0.05): the first heading's lift from the 12-09 carry takes half_arm_2
    under the chair's 1.5 cm margin from the armrest, which run_level would refuse. With the keep-out on (as the
    node runs), the plan, in its own process as the node plans, takes a heading whose way over clears it."""
    dx, dy = np.r_[0.70, -0.05] - DOOR_1208["closed_handle"][:2]
    door = {
        k: [v[0] + dx, v[1] + dy, *v[2:]] if k in ("closed_handle", "hinge", "hinge_pivot") else v
        for k, v in DOOR_1208.items()
    }
    df = cd.door_frame(door)
    blind = cd.plan(fk, df, CARRY_1209, holding=True)  # no keep-out on: the chair isn't seen
    monkeypatch.setattr(sim, "_KEEP_OUT", sim._KEEP_OUT)
    sim.make_sim(str(URDF))  # as the other tests make it: the copy is one per process
    cd.dc.enable_chair_collision()
    assert "armrest" in cd._chair_keep_out(fk, CARRY_1209, blind["knots"])
    p = cd.plan_apart(fk, df, CARRY_1209, holding=True)
    assert p["toward"] != blind["toward"] and cd._chair_keep_out(fk, CARRY_1209, p["knots"]) == ""


def _streamed(fk, df, p):
    """A plan's streamed lines' joints: down, sweep, seat, back-off, as follow() samples them."""
    down, _ = cd.follow(fk, p["knots"][-1], p["above"], p["pre"], p["quat"])
    sweep, _ = cd.follow(fk, down[-1], p["pre"], p["near"], p["quat"])
    seat, _ = cd.follow(fk, sweep[-1], p["near"], p["end"], p["quat"])
    back, _ = cd.follow(fk, seat[-1], p["end"], p["end"] + np.r_[df["n"], 0.0] * cd.BACK_OFF_M, p["quat"])
    return [*down, *sweep, *seat, *(back or [])]


def test_empty_hand_plans_lines_clear_of_the_chair(fk, monkeypatch):
    """The 12-08 9 pm door (with its door_mid) with its handle at (0.675, -0.500): the first empty-hand plan from the
    view pose takes half_arm_1 under the chair's 1.5 cm margin from the user's lap (1.3 cm), and the
    stream doesn't check the chair. With the keep-out on (as the node runs), the plan takes another way whose lines
    clear it."""
    door = dict(DOOR_1208, door_mid=[0.74412, -0.12782, 0.348])
    dx, dy = np.r_[0.675, -0.500] - door["closed_handle"][:2]
    door = {
        k: [v[0] + dx, v[1] + dy, *v[2:]] if k in ("closed_handle", "hinge", "hinge_pivot", "door_mid") else v
        for k, v in door.items()
    }
    df = cd.door_frame(door)
    view = np.radians(VIEW_JOINTS_DEG)
    blind = cd.plan(fk, df, view)  # no keep-out on: the chair isn't seen
    monkeypatch.setattr(sim, "_KEEP_OUT", sim._KEEP_OUT)
    sim.make_sim(str(URDF))
    cd.dc.enable_chair_collision()
    assert "person/lap" in cd._chair_streamed(_streamed(fk, df, blind))
    p = cd.plan_apart(fk, df, view)
    assert cd._chair_streamed(_streamed(fk, df, p)) == ""
    assert (p["u"], p["z"], p["tilt"], p["toward"]) != (blind["u"], blind["z"], blind["tilt"], blind["toward"])


def test_holding_now_is_an_empty_hand_unless_the_goal_says_holding(fk):
    carry = {"ee_pos": np.r_[fk.pose(CARRY)], "gripper_pos": 0.97}
    view = {"ee_pos": np.r_[fk.pose(VIEW)], "gripper_pos": 0.97}
    assert cd.holding_now(True, {}, view)[0] is True
    assert cd.holding_now(False, {"gripper": {"holding": "container_1"}}, carry)[0] is False
    # unset: an empty hand, whatever the world state names or the gripper reads (12-11)
    assert cd.holding_now(None, {"gripper": {"holding": "container_1"}}, carry)[0] is False
    assert cd.holding_now(None, {"gripper": {"holding": None}}, carry)[0] is False
    assert cd.holding_now(None, {}, carry)[0] is False
    real = {"ee_pos": np.r_[fk.pose(REAL_CARRY)], "gripper_pos": 0.974}
    assert cd.holding_now(None, None, real)[0] is False


def test_holding_runs_the_levelled_way_exactly_and_leaves_the_gripper(fk, tmp_path, monkeypatch):
    """Holding: the way above the door runs as checked (one timed joint trajectory through its knots), not as
    cuRobo's one move or its own way between knots; the gripper is left as it is."""
    monkeypatch.setattr(cd.dc, "RUNS_DIR", tmp_path / "runs")
    arm = FakeArm(fk)
    arm.q, arm.calls = CARRY.copy(), []
    arm.get_state = lambda: {"position": arm.q, "ee_pos": np.r_[fk.pose(arm.q)], "gripper_pos": 0.97}
    arm.gripper = lambda *a, **kw: arm.calls.append(("gripper", a, kw)) or True
    arm.go_to_joint_configs = lambda *a, **kw: arm.calls.append(("knots",)) or True
    arm.set_obstacles = lambda boxes, **kw: arm.calls.append(("world",)) or (True, "")
    arm.plan_to_joints = lambda *a, **kw: arm.calls.append(("plan",)) or Plan(False, "PLANNING_FAILED")
    sent = []

    def execute(names, points, **kw):
        sent.append(points)
        arm.calls.append(("run", kw.get("gripper")))
        arm.q = np.asarray(points[-1][1], float)
        return SimpleNamespace(error_code=0, error_string="")

    arm.execute_joint_trajectory = execute
    # holding: planned from the arm's state, whatever plan_from says
    assert cd.run(arm, fk, True, mock=True, plan_from=VIEW, door=DOOR_1209, holding=True)
    assert arm.calls == [("run", None)]
    p = cd.plan(fk, cd.door_frame(DOOR_1209), CARRY, holding=True)
    np.testing.assert_allclose(sent[0][0][1], CARRY, atol=1e-9)
    np.testing.assert_allclose(sent[0][-1][1], p["knots"][-1], atol=1e-9)
    # every sample on the joints' straight lines between the checked knots: never tipped further than carried
    most = max(cd.carry_tilt_deg(fk.pose(CARRY)[1]), cd.HOLD_TILT_TOL_DEG)
    assert max(cd.carry_tilt_deg(fk.pose(q)[1]) for _, q, _ in sent[0]) <= most + 1e-6
    t = [pt[0] for pt in sent[0]]
    assert all(b > a for a, b in zip(t[:-1], t[1:], strict=True))


def test_a_level_move_from_elsewhere_does_not_run(fk):
    arm = SimpleNamespace(joint_states=lambda: SimpleNamespace(position=VIEW), execute_joint_trajectory=None)
    assert not cd.run_level(arm, fk, CARRY, [CARRY], "test", 1.0)


def test_the_plan_search_builds_the_sim_before_it_forks(fk, monkeypatch):
    """12-09 afternoon on the arm: the holding close's search (forked, plan_apart) reached its first chair check and
    built the sim there, reading the arm's model through the node's ROS subscription, which doesn't work in a forked
    process: no model in 10 s, then no answer at all for the search's 40 s. As the node has it: the model only from a
    provider that works in the process that set it, no sim yet, the keep-out on; the afternoon's door at 90 deg (as
    the operator set it) from the afternoon's carry. The search plans, and reads the model only here."""
    for name in ("_SIM", "_SIM_ARGS", "_MODEL_PROVIDER", "_KEEP_OUT"):
        monkeypatch.setattr(sim, name, None)
    here, reads = os.getpid(), []

    def provider():  # as the node's: /arm/robot_description, readable only in the node's own process
        reads.append(os.getpid())
        if os.getpid() != here:
            raise RuntimeError("no /arm/robot_description in a forked process")
        return sim._resolve_meshes(URDF.read_text(), URDF.parent)

    sim.set_model_provider(provider)
    cd.dc.enable_chair_collision()
    try:
        p = cd.plan_apart(fk, cd.door_frame(DOOR_1209PM, 90.0), CARRY_1209PM, holding=True)
        assert p["holding"] and reads == [here]
    finally:
        if sim._SIM is not None:
            pybullet.disconnect(physicsClientId=sim._SIM[1].physics_client_id)


@pytest.mark.parametrize(("name", "door"), [("A", DOOR_1210A), ("B", DOOR_1210B)])
def test_the_seat_goes_on_well_past_where_the_hand_met_the_door_on_the_arm(fk, name, door):
    """12-10: the seat's line ended 1.6 cm past where the hand met the shut door (door_mid's face 2.9 cm out from the
    pivot), the force reached 6 N of 20 and the close failed. It now ends at least 3 cm past it on both doors."""
    df = cd.door_frame(door)
    p = cd.plan(fk, df, np.radians(VIEW_JOINTS_DEG))
    end_out = float((p["end"][:2] - df["H"]) @ df["n"])
    assert end_out <= MET_1210[name] - 0.03


@pytest.mark.parametrize("door", [DOOR_1210A, DOOR_1210B, DOOR_1209PM, DOOR_1208])
def test_the_gripper_and_its_camera_clear_the_door_on_the_way_down(fk, door):
    """12-10 on the arm: the tilted gripper reaches 7.6 cm toward the open door (the capsules' 5), its box 0.4 cm off
    the door at the bottom of the way down, and the hand met the door at 25 N there. Now HAND_CLEAR_M off it all the
    way down."""
    df = cd.door_frame(door)
    p = cd.plan(fk, df, np.radians(VIEW_JOINTS_DEG))
    down, _ = cd.follow(fk, p["knots"][-1], p["above"], p["pre"], p["quat"])
    hand = cd._hand_surface(p["quat"])
    gap = min(cd._box_clearance(fk.pose(q)[0] + hand, cd.boxes(df, df["deg"])) for q in down)
    assert gap >= cd.HAND_CLEAR_M


@pytest.mark.parametrize("door", [DOOR_1210A, DOOR_1210B, DOOR_1209PM, DOOR_1208])
def test_an_empty_hand_pushes_with_its_camera_over_the_door(fk, door):
    """12-10's doors measured 17.7 and 19.7 cm tall (the door is 25.4): from their middle the push came low enough
    that, in the twin, the wrist camera pushed the door on the sweep (15-40 N). Now the push is placed from the door's
    top and the camera stays CAMERA_ABOVE_TOP_M over it, all along the sweep and the seat (the hand's height is the
    push's)."""
    df = cd.door_frame(door)
    p = cd.plan(fk, df, np.radians(VIEW_JOINTS_DEG))
    assert p["z"] + cd.camera_bottom(p["quat"]) >= df["z"][1] + cd.CAMERA_ABOVE_TOP_M
    assert p["z"] <= df["z"][1] - 0.04  # still on the door


def test_the_way_down_stays_on_its_line_from_a_near_straight_elbow(fk):
    """12-10 B on the arm: the way down started with the elbow nearly straight (J4 -18 deg); three joints at QD_MAX,
    clipped one by one, and the hand left the line by 4-5 cm. Scaled together, a perfect arm stays on it."""
    df = cd.door_frame(DOOR_1210B)
    p = cd.plan(fk, df, np.radians(VIEW_JOINTS_DEG))
    q = np.asarray(p["knots"][-1], float)
    assert np.linalg.svd(fk.jacobian(q), compute_uv=False)[-1] < 0.05  # near singular
    line = cd.Line(fk, p["pre"], p["quat"])
    line.anchor(fk.pose(q)[0])
    t, off, fastest = 0.0, 0.0, 0.0
    while not line.why and t < 10.0:
        qd = line.tick(t, q, np.zeros(3))
        q, t = q + qd * cd.DT, t + cd.DT
        v = fk.pose(q)[0] - line.start
        off, fastest = max(off, float(np.linalg.norm(v - (v @ line.u) * line.u))), max(fastest, np.abs(qd).max())
    assert line.done
    assert fastest == pytest.approx(cd.QD_MAX)  # it did need to slow
    assert off < 0.002


def test_stop_is_heard_while_the_plan_search_runs(fk):
    """REVIEW_RULES C1: plan_apart calls the action's checkpoint between polls; a Cancelled from it ends the search
    (its process with the pool) and propagates."""

    class Cancelled(Exception):
        pass

    calls = []

    def checkpoint():
        calls.append(1)
        if len(calls) >= 2:
            raise Cancelled()

    with pytest.raises(Cancelled):
        cd.plan_apart(fk, cd.door_frame(DOOR_1208), VIEW, checkpoint=checkpoint)
    assert len(calls) == 2
