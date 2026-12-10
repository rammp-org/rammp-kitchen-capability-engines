"""CPU tests for the plane geometry and coordinated close controller."""

import contextlib
import types
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from fridge_hook import base_close as bc
from fridge_hook.kinematics import Chain


@pytest.fixture
def door():
    rng = np.random.default_rng(10)
    n = 1200
    door_pts = np.c_[rng.uniform(0.56, 1.0, n), np.zeros(n), rng.uniform(0.0, 0.7, n)]
    cabinet_pts = np.c_[np.ones(n), rng.uniform(-0.65, -0.03, n), rng.uniform(0.0, 0.7, n)]
    points = np.vstack([door_pts, cabinet_pts]) + rng.normal(0.0, 0.001, (2 * n, 3))
    return bc.find_door(bc.fit_planes(points, np.array([0.0, -0.2, 0.5]), n_planes=2))


def test_two_planes_recover_hinge_and_edge(door):
    assert door is not None
    np.testing.assert_allclose(door["H"], [1.0, 0.0], atol=0.003)
    np.testing.assert_allclose(door["E"], [1.0 - bc.DOOR_WIDTH_M, 0.0], atol=0.003)
    assert door["open_deg"] == pytest.approx(90.0, abs=0.5)


def test_chair_clears_door_until_it_drives_into_cabinet(door):
    start = np.array([0.65, 0.15, 0.62])
    goal, _ = bc.plan_line(door, start)
    assert bc.chair_clear(door, start, goal, 0.0)
    assert not bc.chair_clear(door, start, goal, 0.8)


def test_door_thickness_extends_from_back_skin_towards_front(door):
    pts = bc.door_points(door, abs(door["open_deg"]))
    depth = (pts - door["hinge"]) @ door["n"][:2]
    assert depth.min() == pytest.approx(-0.01, abs=0.001)
    assert depth.max() == pytest.approx(0.08, abs=0.001)


def _in_box(box, pts, margin=0.0):
    """Which of the 2D points are inside the box's footprint grown by `margin`."""
    yaw = np.radians(box["rpy_deg"][2])
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = (pts - box["position"][:2]) @ axes.T
    return np.all(np.abs(local) <= np.array(box["dims"][:2]) / 2 + margin, axis=1)


def test_door_box_is_the_slab_the_chair_check_uses(door):
    box = bc.door_box(door)
    assert box["dims"] == pytest.approx([0.04, bc.DOOR_WIDTH_M, 0.7], abs=0.02)  # the height: the look's 1-99 %
    assert box["position"][2] == pytest.approx(0.35, abs=0.01)
    # door_points is the same slab with 1 cm more on each skin and 2 cm past the free edge; the box stops BOX_BACK_M
    # short of the back skin, the side the points' first row is on
    pts = bc.door_points(door, abs(door["open_deg"]))
    assert _in_box(box, pts, margin=0.01 + bc.BOX_BACK_M + 0.001).all()
    assert not _in_box(box, pts[:24], margin=bc.BOX_BACK_M).any()
    assert _in_box(box, pts[-24:-2], margin=0.011).all()


def test_door_box_blocks_the_way_through_the_open_door_but_not_the_reach_round(door):
    box = bc.door_box(door)
    through = np.array([[0.8, -0.05], [0.8, 0.01], [0.8, 0.035], [0.8, 0.06], [0.8, 0.12]])
    assert _in_box(box, through).tolist() == [False, True, True, False, False]  # the back skin is at y 0.07
    # the pre-push pose and the reach-round's waypoint, as plan_prepush places them: further than PRE_M from the box
    # with the planner's 2 cm on it
    pre = (door["F"] @ bc.CONTACT_IN_DOOR)[:2, 3] + door["F"][:2, 1] * bc.PRE_M
    along = (door["H"] - door["E"]) / bc.DOOR_WIDTH_M
    waypoint = pre - along * ((pre - door["E"]) @ along + bc.WAYPOINT_PAST_M)
    assert not _in_box(box, np.array([pre, waypoint]), margin=0.02 + bc.PRE_M).any()


@pytest.mark.parametrize("distance", [0.0, 0.025, 0.25, 0.35])
def test_trapezoid_covers_distance(distance):
    profile = bc.Trapezoid(distance, 0.06)
    times = np.arange(0.0, profile.t_end + bc.DT, bc.DT)
    speeds = np.array([profile.speed(t) for t in times])
    assert speeds.sum() * bc.DT == pytest.approx(distance, abs=5e-6)
    assert profile.travel(profile.t_end) == pytest.approx(distance)
    assert profile.travel(profile.t_end / 2) == pytest.approx(distance / 2)
    assert speeds[0] == speeds[-1] == 0.0
    assert np.max(speeds) <= 0.06


def test_close_stops_base_on_force_and_commands_forward_room_motion():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.25, 0.06, 12.0)
    x = vb = 0.0
    commands = []
    for tick in range(161):
        force = [0.0, 0.0, 0.0] if tick < 130 else [13.0, 0.0, 0.0]
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, force)
        trace = close.trace[-1]
        room_v = (np.array(trace[-3:]) + [trace[5], 0.0, 0.0]) @ close.u_o
        assert room_v >= -1e-12 or close.hold  # never back, until the back-off after contact
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        commands.append(cmd)
    assert close.moving
    assert close.why == "contact 13.0 N, then force 13.0 N"  # the hold came first: a seated door, stopped on force
    assert commands[132] > 0.0  # the hold (at the force stop's level by default) stops the base on its 3rd tick
    assert commands[133:] == [0.0] * len(commands[133:])


def test_contact_holds_the_hand_in_the_room_and_stops_the_base():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.25, 0.06, 12.0, hold_force=8.0)
    x = vb = 0.0
    commands, held = [], None
    for tick in range(1200):
        force = [0.0, 0.0, 0.0] if tick < 130 else [9.0, 0.0, 0.0]  # contact, under the force stop
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, force)
        if close.hold and held is None:
            held = close.s_cmd
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        commands.append(cmd)
        if close.why:
            break
    assert close.hold == close.why == "contact 9.0 N"
    assert close.s_cmd == pytest.approx(held - bc.BACK_OFF_M, abs=1e-3)  # at contact the hand backed off the door
    assert close.backed_off
    assert commands[132] > 0.0 and commands[133:] == [0.0] * len(commands[133:])  # the base stops at contact
    assert x < 0.25  # short of its planned distance


def test_base_cruises_past_its_distance_until_the_hand_shuts_the_door():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.05, 0.06, 12.0, hold_force=8.0, base_cap=0.40)
    x = vb = 0.0
    for tick in range(3000):
        contact = close.s_cmd > 0.20
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, [9.0, 0.0, 0.0] if contact else [0.0, 0.0, 0.0])
        if not contact:
            x_before = x
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        if close.why:
            break
    assert close.why == "contact 9.0 N"
    assert 0.05 < x_before < 0.40  # it drove on past base_m to the contact
    assert close.base_done


def _push(hz, seconds, base_m=0.25, base_cap=None, door=None, goal_dy=0.30):
    """Close on a simple plant, ticked at `hz` for `seconds`; the arm follows qd exactly, the base lags TAU_PLANT."""
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, goal_dy, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), base_m, 0.10, 12.0, base_cap=base_cap, door=door)
    x = vb = 0.0
    dt = 1.0 / hz
    for tick in range(round(seconds * hz)):
        qd, cmd = close.tick(tick * dt, (x, 0.0, 0.0), 0.0, q, [0.0, 0.0, 0.0])
        vb += (cmd - vb) * dt / (bc.TAU_PLANT + dt)
        x += vb * dt
        q = q + qd * dt
        if close.why:
            break
    return close, x


def test_the_hand_keeps_time_with_the_base_at_any_loop_rate():
    """12-08 close_base: the loop ran at 48 Hz and the hand, stepped DT per tick, went at half its speed while the
    base kept the clock; the chair came within 1 cm of the door it had not yet shut."""
    fast, x_fast = _push(100, 2.5)
    slow, x_slow = _push(50, 2.5)
    assert fast.s_cmd > 0.1
    assert slow.s_cmd == pytest.approx(fast.s_cmd, abs=0.01)
    assert x_slow == pytest.approx(x_fast, abs=0.005)


def test_the_base_estimate_holds_the_odometry_speed_at_a_slow_loop():
    """12-08: at 48 Hz the estimate's speed read 0.20-0.26 m/s with the base at 0.10; the arm backed off for it."""
    est = bc.BaseEstimate(0.0, 0.0, 0.0)
    dt, speeds = 0.02, []
    for tick in range(200):
        speeds.append(est.step(0.10, (0.10 * tick * dt, 0.0, 0.0), 0.0, dt))
    assert np.max(np.abs(np.array(speeds[100:]) - 0.10)) < 0.005


def test_the_base_stops_where_the_chair_would_meet_the_door_and_the_hand_goes_on(monkeypatch, door):
    """The chair's clearance from the door, as the hand has it now, is checked on every tick (12-08: the base drove
    to 42 cm, past the 34 cm the plan had checked, with the door half shut)."""
    calls = []

    def clear_at(door_, hand, dx):
        calls.append((hand.copy(), dx))
        return dx < 0.10

    monkeypatch.setattr(bc, "_chair_clear_at", clear_at)
    close, x = _push(100, 6.0, base_m=0.25, base_cap=0.40, door=door)
    assert close.base_done and close.base_stop.startswith("chair clearance")
    assert 0.03 < x < 0.10  # stopped short of where the check fails, the stop's look-ahead and lag included
    assert all(c[1] >= 0.0 for c in calls)
    assert close.trace[-1][12] == 0.0  # the base command is zero
    assert close.s_cmd > 0.25  # the hand went on along its line
    assert not close.why or not close.why.startswith("chair")


def test_without_a_door_nothing_is_checked(monkeypatch):
    monkeypatch.setattr(bc, "_chair_clear_at", lambda *a: pytest.fail("checked without a door"))
    close, x = _push(100, 2.0)
    assert close.base_stop is None and x > 0.05


def test_after_contact_the_hand_backs_off_the_door_in_the_room():
    """On contact the base stops and the hand backs BACK_OFF_M straight back along its line, in the room, while the
    base coasts (12-10: the hand held the door at 14-26 N while the base coasted on; once the back-off that followed
    was halted on unexpected contact)."""
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.25, 0.10, 12.0, hold_force=8.0)
    x = vb = 0.0
    s_at_contact, targets = None, []
    for tick in range(1500):
        force = [9.0, 0.0, 0.0] if close.hold is None and close.s_cmd > 0.20 else [0.0] * 3  # off the door once back
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, force)
        if close.hold and s_at_contact is None:
            s_at_contact = close.trace[-1][1]
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q = q + qd * bc.DT
        if close.hold:
            targets.append(close.trace[-1][2])
        if close.why:
            break
    assert close.why == close.hold and close.why.startswith("contact")
    assert close.backed_off
    assert close.trace[-1][1] == pytest.approx(s_at_contact - bc.BACK_OFF_M, abs=0.01)  # the hand, in the room
    assert np.all(np.diff(targets) <= 1e-12)  # the target only ever went back after contact


def test_the_push_is_planned_with_the_gripper_level(door):
    """The recorded touch held the tool 12.8 deg nose-down; the push now levels it, heading kept."""
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    recorded = (door["F"] @ bc.CONTACT_IN_DOOR)[:3, :3]
    pre = bc.plan_prepush(door, fk, q0, 0.60)
    assert pre is not None
    axis = pre["pre"][:3, 2]
    assert axis[2] == pytest.approx(0.0, abs=1e-6)  # the approach axis is horizontal
    heading = recorded[:2, 2] / np.linalg.norm(recorded[:2, 2])
    assert axis[:2] @ heading == pytest.approx(1.0, abs=1e-6)  # pointing the same way
    np.testing.assert_allclose(bc.R.from_quat(pre["quat"]).as_matrix(), pre["pre"][:3, :3], atol=1e-9)


class _Arm:
    """Records what the planner's world held around each planned move."""

    def __init__(self, reach_ok=True):
        self.events, self.reach_ok, self.speeds = [], reach_ok, {}

    def joint_states(self):
        return types.SimpleNamespace(position=np.zeros(7))

    def set_obstacles(self, boxes, **kwargs):
        self.events.append(("world", [b["name"] for b in boxes]))
        return True, ""

    def go_to_ee_poses(self, targets):
        self.events.append("reach")
        self.speeds["reach"] = [t.speed_scale for t in targets]
        return self.reach_ok

    def go_to_ee_pose(self, *args, **kwargs):
        self.events.append("back-off")
        self.speeds["back-off"] = kwargs.get("speed_scale")
        return True

    def go_to_preset(self, *args, **kwargs):
        self.events.append("home")
        self.speeds["home"] = kwargs.get("speed_scale")
        return True


def _run(monkeypatch, tmp_path, door, arm, backed_off=False):
    """bc.run executed on `door`, its look, planning checks and push replaced; the node's own PlannerWorld."""
    from fridge_hook import base_drive, motion
    from fridge_hook._door import common as dc
    from fridge_hook.world import PlannerWorld

    pre = np.eye(4)
    pre[:3, 3] = [0.6, 0.2, 0.6]
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    def push(arm_, base, close, paused):
        arm.events.append("push")
        close.trace.append((0.0,) * 22)
        close.backed_off = backed_off
        return "line end"

    monkeypatch.setattr(dc, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(base_drive, "check", lambda base, arm_: None)
    monkeypatch.setattr(motion, "_start_bag", lambda run_dir: None)
    monkeypatch.setattr(motion, "_stop_bag", lambda bag: None)
    monkeypatch.setattr(bc, "cloud", lambda frame: (np.zeros((1, 3)), np.zeros((1, 2))))
    monkeypatch.setattr(bc, "fit_planes", lambda points, cam: [])
    monkeypatch.setattr(bc, "find_door", lambda planes: door)
    monkeypatch.setattr(bc, "door_cut_off", lambda *args: [])
    monkeypatch.setattr(
        bc, "plan_prepush", lambda *args: {"pre": pre, "pre_q": np.zeros(7), "waypoint": pre[:3, 3], "quat": quat}
    )
    monkeypatch.setattr(bc, "chair_clear", lambda *args: True)
    monkeypatch.setattr(bc, "base_distance", lambda *args: 0.1)
    monkeypatch.setattr(bc, "reach", lambda *args: 1.0)
    monkeypatch.setattr(bc, "odom_pose", lambda msg: (0.0, 0.0, 0.0))
    monkeypatch.setattr(bc, "stream_close", push)
    node = types.SimpleNamespace(
        arm=arm,
        base=Mock(),
        cfg=dict(base_drive.PARAMS),
        _planner_world=lambda: PlannerWorld(arm),
        _contact_expected=lambda execute, action_id: contextlib.nullcontext(),
    )
    fk = types.SimpleNamespace(pose=lambda q: (pre[:3, 3].copy(), quat))
    camera = types.SimpleNamespace(grab=lambda: {"base_T_cam": np.eye(4), "depth_mm": np.zeros((4, 4))})
    return bc.run(node, Mock(), fk, camera, True, **bc.SETTINGS)


def test_the_planner_holds_the_door_for_the_reach_round_only(monkeypatch, tmp_path, door):
    arm = _Arm()
    _run(monkeypatch, tmp_path, door, arm)
    door_in, no_boxes = ("world", ["fridge_hook_door"]), ("world", [])
    assert arm.events == [door_in, "reach", no_boxes, "push", "back-off", "home", no_boxes]


def test_the_reach_round_is_slower_than_the_back_off_and_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    _run(monkeypatch, tmp_path, door, arm)
    assert arm.speeds == {"reach": [bc.REACH_SPEED] * 2, "back-off": 0.7, "home": 0.7}
    assert bc.REACH_SPEED == 0.6 < bc.SETTINGS["arm_speed"]


def test_a_push_that_backed_off_itself_goes_straight_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    door_in, no_boxes = ("world", ["fridge_hook_door"]), ("world", [])
    assert arm.events == [door_in, "reach", no_boxes, "push", "home", no_boxes]
    assert report["backed_off"]


def test_a_refused_reach_round_takes_the_door_out_of_the_planner(monkeypatch, tmp_path, door):
    from fridge_hook._door import common as dc

    arm = _Arm(reach_ok=False)
    with pytest.raises(dc.Refused, match="reach around the door"):
        _run(monkeypatch, tmp_path, door, arm)
    assert arm.events == [("world", ["fridge_hook_door"]), "reach", ("world", [])]


def test_close_base_refuses_with_the_nodes_refused():
    # the node catches fridge_hook._door's Refused; the shared door_common's is a different class and would escape it
    src = Path(bc.__file__).read_text()
    assert "from door_common import" not in src
    assert "from fridge_hook._door import common as dc" in src
