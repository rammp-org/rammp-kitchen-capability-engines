"""CPU tests for the plane geometry and coordinated close controller."""

import contextlib
import json
import math
import types
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from fridge_hook import base_close as bc
from fridge_hook.kinematics import Chain


@pytest.fixture
def low_handle(monkeypatch):
    """The handle 4 cm lower than the 12-09 door's: the flatbot test arm reaches the synthetic door (1 m out) at the
    push height the old bar constant gave (the container's bottom at 0.54 m), not at the 12-09 handle's (0.59 m)."""
    monkeypatch.setattr(bc, "HOLD_HANDLE_Z_M", (0.10, 0.50))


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


def test_a_push_that_backed_off_itself_backs_clear_of_the_handle_then_goes_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    door_in, no_boxes = ("world", ["fridge_hook_door"]), ("world", [])
    shut_in = ("world", ["fridge_hook_door_shut"])
    assert arm.events == [door_in, "reach", no_boxes, "push", "back-off", shut_in, "home", no_boxes]
    assert report["backed_off"] and "home" not in report
    assert json.loads(json.dumps(report)) == report  # the goal's result payload: plain JSON, or the engine fails it
    # straight out along the cabinet front's normal until the tool is HOME_CLEAR_M off the front, the hand's turn kept
    moved = np.asarray(arm.back_off_args[0]) - [0.6, 0.2, 0.6]
    np.testing.assert_allclose(moved, [-(bc.HOME_CLEAR_M - bc.HANDLE_OUT_M), 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(arm.back_off_args[1], [0.0, 0.0, 0.0, 1.0])


def test_the_shut_door_box_holds_the_handle_and_the_hand_backs_clear_of_it(door):
    from fridge_hook.world import HANDLE_PROTRUSION_M

    assert bc.HANDLE_OUT_M == pytest.approx(HANDLE_PROTRUSION_M + 0.01)
    assert bc.HOME_CLEAR_M - bc.HANDLE_OUT_M >= 0.041 + 0.02 + 0.02  # the fingertips, the planner's padding, 2 cm
    box = bc.shut_door_box(door)
    yaw = np.radians(box["rpy_deg"][2])
    along, out = np.array([np.cos(yaw), np.sin(yaw)]), np.asarray(door["front_n"][:2], float)
    out /= np.linalg.norm(out)
    c = np.asarray(box["position"][:2])
    hinge, front = np.asarray(door["hinge"], float), np.asarray(door["front_c"][:2], float)
    # along the front from the hinge to the free edge; from SHUT_BOX_IN_M behind the front plane to HANDLE_OUT_M out
    assert float((c - hinge) @ along) == pytest.approx(bc.DOOR_WIDTH_M / 2, abs=1e-6)
    assert float((c - front) @ out) + box["dims"][1] / 2 == pytest.approx(bc.HANDLE_OUT_M, abs=1e-6)
    assert float((c - front) @ out) - box["dims"][1] / 2 == pytest.approx(-bc.SHUT_BOX_IN_M, abs=1e-6)
    assert box["dims"][2] == pytest.approx(door["z"][1] - door["z"][0])


def test_the_shut_door_box_moves_with_the_base_during_the_push(door):
    """The look is in the mount where the push started; the box is placed in the mount where the base stopped."""
    still = bc.shut_door_box(door)
    start = np.array([1.0, 2.0, 0.502])
    turned = bc._rot_z(math.radians(10.0))
    for Rm, pm in ((np.eye(3), start + [0.13, 0.0, 0.0]), (turned, start + [0.10, 0.02, 0.0])):
        close = types.SimpleNamespace(R0=np.eye(3), p0=start, mount_pose=lambda Rm=Rm, pm=pm: (Rm, pm))
        moved = bc.shut_door_box(door, close)
        want = Rm.T @ (np.asarray(still["position"]) + start - pm)
        np.testing.assert_allclose(moved["position"], want, atol=1e-9)
        assert moved["rpy_deg"][2] == pytest.approx(still["rpy_deg"][2] - math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])))
    # a base that drove 13 cm straight ahead: the door 13 cm nearer the arm
    close = types.SimpleNamespace(R0=np.eye(3), p0=start, mount_pose=lambda: (np.eye(3), start + [0.13, 0.0, 0.0]))
    assert bc.shut_door_box(door, close)["position"][0] == pytest.approx(still["position"][0] - 0.13)


def test_a_hand_that_cant_back_clear_of_the_handle_still_goes_home(monkeypatch, tmp_path, door):
    # the planner, the shut door's box in its world, decides whether home is reachable from there
    arm = _Arm(back_off_ok=False)
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert arm.events[-3:] == [("world", ["fridge_hook_door_shut"]), "home", ("world", [])]
    assert "home" not in report and "arm_not_home" not in report


def test_a_hand_already_clear_of_the_box_goes_straight_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    _run(monkeypatch, tmp_path, door, arm, backed_off=True, off=bc.HOME_CLEAR_M - bc.HANDLE_OUT_M + 0.01)
    assert "back-off" not in arm.events and "home" in arm.events


def test_holding_the_first_touch_on_the_door_is_not_the_door_seating():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.05, 0.06, 12.0, hold_force=8.0, contact_within=0.15)
    x = vb = 0.0
    spike, t_spike = [37.7, 18.9, 8.2], None  # the container's first touch in the twin (005, 12-08)
    for tick in range(3000):
        if t_spike is None and close.s_cmd > 0.05:
            t_spike = tick
        f = spike[tick - t_spike] if t_spike is not None and tick - t_spike < 3 else 0.0
        if close.s_cmd > 0.22:  # the door seating
            f = 9.0
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, [f, 0.0, 0.0])
        if t_spike is not None and tick - t_spike == 3:
            assert close.hold is None and not close.why  # the touch rang 3 ticks over hold_force_n, far from the seat
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        if close.hold:
            break
    assert close.hold == "contact 9.0 N"  # the hold (then the back-off) came at the seat
    assert close.s_cmd > 0.22


def test_holding_the_line_ends_where_the_door_shuts_so_the_seat_is_inside_the_contact_window(door, low_handle):
    """With the container leading, the door shuts well before the tool reaches the fridge front: the line ends there,
    so the hand slows to V_SEAT for it and its contact counts (HOLD_CONTACT_WITHIN_M back from the line's end)."""
    from fridge_hook import close_door as cd

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    pre = next(p for p in bc.holding_prepushes(door, fk, q0, fk.pose(q0)[1]) if p["push_by"] == "container")
    start = fk.pose(pre["pre_q"])[0]
    goal, length, _ = bc.holding_line(door, start, pre["quat"])
    u = (goal - start) / length
    assert bc.body_angle_deg(door, cd.body_points(goal, pre["quat"], True)) <= 0.5  # shut at the line's end
    before = start + u * (length - bc.HOLD_STEP_M)
    assert bc.body_angle_deg(door, cd.body_points(before, pre["quat"], True)) > 0.5  # and not a step before
    close = bc.Close(fk, start, goal, pre["quat"], (0.0, 0.0, 0.0), 0.0, 0.05, 12.0, contact_within=0.15)
    assert close._near_seat(length) and close._near_seat(length - 0.10) and not close._near_seat(0.07)


@pytest.mark.parametrize("yaw", [0.0, 15.0, 45.0])
def test_holding_a_hand_pushing_turns_line_ends_within_a_step_of_the_seat(door, yaw):
    """The hand's face, not the container, meets the door: the 1 cm sweep doesn't step over the seat (7-13 cm past it
    before a point past the shut plane counted as shut). The pre-push poses holding_prepushes builds, IK not checked."""
    from scipy.spatial.transform import Rotation as R

    from fridge_hook import close_door as cd
    from fridge_hook import constants as F

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    quat = (R.from_euler("z", yaw, degrees=True) * R.from_quat(fk.pose(q0)[1])).as_quat()
    rot_d, n_hand = door["F"][:3, :3], len(cd.body_points(np.zeros(3), [0.0, 0.0, 0.0, 1.0], False))
    local = cd.body_points(np.zeros(3), quat, True) @ rot_d
    assert local[n_hand:, 1].min() >= local[:n_hand, 1].min() + F.CONTAINER_CLEARANCE_M  # the hand pushes
    near = local[local[:, 1] < local[:, 1].min() + 0.01]
    start = door["F"][:3, 3] + rot_d @ [bc.HOLD_CONTACT_IN_M - near[:, 0].mean(), bc.PRE_M - near[:, 1].min(), 0.0]
    goal, length, _ = bc.holding_line(door, start, quat)
    u = (goal - start) / length
    seat = next(
        s
        for s in np.arange(0.0, length + 1e-9, 0.001)
        if bc.body_angle_deg(door, cd.body_points(start + u * s, quat, True)) <= 0.5
    )
    assert 0.0 <= length - seat <= bc.HOLD_STEP_M


def test_holding_the_container_meets_the_door_mid_span_as_it_shuts(door, low_handle):
    """plan_line aims the tool at mid-span; holding, the container (out ahead of the tool) met the door 5-13 cm from
    the hinge in the twin, where the hinge's friction took over the force stop and the door ran ahead of the plan. The
    holding line is aimed so the point that meets the door at the seat is HOLD_SEAT_R_M out, as the empty hand's is."""
    from fridge_hook import close_door as cd

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    pre = next(p for p in bc.holding_prepushes(door, fk, q0, fk.pose(q0)[1]) if p["push_by"] == "container")
    start = fk.pose(pre["pre_q"])[0]
    goal, length, seat_r = bc.holding_line(door, start, pre["quat"])
    assert seat_r == pytest.approx(bc.HOLD_SEAT_R_M, abs=bc.HOLD_AIM_TOL_M + 0.01)
    alpha, r = bc._door_meets(door, cd.body_points(goal, pre["quat"], True))
    assert alpha <= 0.5 and r == pytest.approx(seat_r)
    # the tool aimed at mid-span (plan_line) would have the door met nearer the hinge, the container leading
    front, front_length = bc.plan_line(door, start)
    u = (front - start) / front_length
    s = next(
        s
        for s in np.arange(0.0, front_length + bc.EXT_M, 0.01)
        if bc.body_angle_deg(door, cd.body_points(start + u * s, pre["quat"], True)) <= 0.5
    )
    assert bc._door_meets(door, cd.body_points(start + u * s, pre["quat"], True))[1] < bc.HOLD_SEAT_R_M - 0.05


def test_holding_a_turn_whose_door_is_met_by_the_hinge_is_refused(door, monkeypatch):
    """A turn the line can't aim to meet the door HOLD_SEAT_MIN_R_M out (here the hand pushes and the container, 35 cm
    along, reaches the hinge corner) is refused before anything else is checked."""
    from scipy.spatial.transform import Rotation as R

    from fridge_hook import close_door as cd
    from fridge_hook._door import common as dc

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    quat = (R.from_euler("z", 0.0, degrees=True) * R.from_quat(fk.pose(q0)[1])).as_quat()
    rot_d = door["F"][:3, :3]
    local = cd.body_points(np.zeros(3), quat, True) @ rot_d
    near = local[local[:, 1] < local[:, 1].min() + 0.01]
    pre = np.eye(4)
    pre[:3, 3] = door["F"][:3, 3] + rot_d @ [bc.HOLD_CONTACT_IN_M - near[:, 0].mean(), bc.PRE_M - near[:, 1].min(), 0]
    turn = {"pre": pre, "pre_q": q0, "waypoint": pre[:3, 3], "quat": quat, "yaw": 0.0, "push_by": "hand"}
    monkeypatch.setattr(bc, "holding_prepushes", lambda *a, **k: iter([turn]))
    monkeypatch.setattr(fk, "pose", lambda q: (pre[:3, 3], quat))
    report = {}
    with pytest.raises(dc.Refused, match="from the hinge as it shuts"):
        bc._holding_plan(None, fk, door, q0, quat, 0.6, 0.4, 0.1, 0.7, Mock(), report)
    assert "+0" in report["holding_refusals"]


def test_holding_the_containers_gap_to_the_handle_counts_only_within_its_span(door):
    """The handle is fixed numbers (the look doesn't see it): HOLD_HANDLE_SPAN_M round the hinge axis, HOLD_HANDLE_Z_M
    high. Within the span the gap is how far the container is above (or below) the band; outside it, inf."""
    from fridge_hook import constants as F

    r = F.CONTAINER_M / 2
    out = door["H"] - door["hinge"]  # along the opened door, from the hinge axis
    out = out / np.linalg.norm(out)
    mid = np.mean(bc.HOLD_HANDLE_SPAN_M)
    top = bc.HOLD_HANDLE_Z_M[1]
    over = np.r_[door["hinge"] + out * mid, top + r + 0.04]
    assert bc.container_handle_gap(door, over) == pytest.approx(0.04)
    assert bc.container_handle_gap(door, over - [0.0, 0.0, 0.10]) < 0.0  # in the band: on the handle
    near_hinge = np.r_[door["hinge"] + out * (bc.HOLD_HANDLE_SPAN_M[0] - r - bc.HOLD_HANDLE_CLEAR_M - 0.01), top - 0.1]
    assert bc.container_handle_gap(door, near_hinge) == np.inf  # at the handle's height, but inside its span
    assert bc.container_handle_gap(door, [over, near_hinge]) == pytest.approx(0.04)


def test_holding_the_push_starts_with_the_container_over_the_handle(door, low_handle):
    """Every pre-push is raised so the container's bottom passes HOLD_HANDLE_CLEAR_M (and a centimetre) over the
    handle's top: 12-09, a container on the bar's side swung the door on the bar and came out of the hand."""
    from fridge_hook import close_door as cd
    from fridge_hook import constants as F

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    pres = list(bc.holding_prepushes(door, fk, q0, fk.pose(q0)[1]))
    assert pres
    for pre in pres:
        bottom = cd.container_centre(pre["pre"][:3, 3], pre["quat"])[2] - F.CONTAINER_M / 2
        assert bottom == pytest.approx(bc.HOLD_HANDLE_Z_M[1] + bc.HOLD_HANDLE_CLEAR_M + bc.HOLD_HANDLE_RAISE_M)


def test_stopped_with_the_base_still_the_hand_holds_still_on_the_arm():
    """After a stop the hand held its room position through the base estimate, which settles onto odometry once the
    base stops: the hand moved with it, on into the shut door (2 mm, 146 -> 382 N in the twin's stiff arm, 12-08).
    Once odometry shows the base still the hand is held still on the arm."""
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    close = bc.Close(fk, start, start + [0.0, 0.30, 0.0], quat, (0.0, 0.0, 0.0), 0.10, 0.10, 12.0)
    x = vb = 0.0
    for tick in range(3000):
        f = 20.0 if close.s_cmd > 0.12 else 0.0  # the door shut: the force stop
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, [f, 0.0, 0.0])
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q = q + qd * bc.DT
        if close.why and abs(vb) < 1e-6:
            break
    assert "force" in close.why  # the contact hold first, then the force stop
    close.est.x += 0.005  # the estimate 5 mm ahead of odometry as the base stops (the twin's lead, 12-08)
    moved = []
    for k in range(100):  # the base still: the estimate settles back onto odometry
        qd, _ = close.tick((tick + 1 + k) * bc.DT, (x, 0.0, 0.0), 0.0, q, [f, 0.0, 0.0])
        moved.append(np.any(qd))
        q = q + qd * bc.DT
    assert abs(close.est.x - x) < 0.001  # it settled
    assert not any(moved)  # and the hand didn't move with it


class _Arm:
    """Records what the planner's world held around each planned move."""

    def __init__(self, reach_ok=True, back_off_ok=True, home=True):
        self.events, self.reach_ok, self.back_off_ok, self.speeds = [], reach_ok, back_off_ok, {}
        self.home = home  # go_to_preset's answer, or an exception it raises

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
        self.back_off_args, self.back_off_kwargs = args, kwargs
        self.speeds.setdefault("back-off", []).append(kwargs.get("speed_scale"))
        return self.back_off_ok

    def execute_joint_trajectory(self, names, points, **kwargs):
        self.events.append("reach (as planned)")
        return types.SimpleNamespace(error_code=0 if self.reach_ok else -3, error_string="")

    def go_to_preset(self, *args, **kwargs):
        self.events.append("home")
        self.speeds["home"] = kwargs.get("speed_scale")
        if isinstance(self.home, Exception):
            raise self.home
        return self.home


def _run(
    monkeypatch,
    tmp_path,
    door,
    arm,
    container=False,
    backed_off=False,
    view=None,
    why="line end",
    gap=None,
    off=0.0,
    cut_offs=None,
    prepush=None,
):
    """bc.run executed on `door`, its look, planning checks and push replaced; the node's own PlannerWorld. The push
    ends on `why` with the hand `gap` m short of the seat (None: where it started), the tool point `off` m out from
    the shut door's box (its outer face along -x)."""
    from fridge_hook import base_drive, motion
    from fridge_hook._door import common as dc
    from fridge_hook.world import PlannerWorld

    pre = np.eye(4)
    pre[:3, 3] = [0.6, 0.2, 0.6]
    quat = np.array([0.0, 0.0, 0.0, 1.0])

    def push(arm_, base, close, paused):
        arm.events.append("push")
        s = 0.0 if gap is None else close.L_seat + bc.SEAT_M - gap
        close.trace.append((0.0, s) + (0.0,) * 20)
        close.backed_off = backed_off
        return why

    monkeypatch.setattr(dc, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(base_drive, "check", lambda base, arm_: None)
    monkeypatch.setattr(motion, "_start_bag", lambda run_dir: None)
    monkeypatch.setattr(motion, "_stop_bag", lambda bag: None)
    monkeypatch.setattr(bc, "cloud", lambda frame: (np.zeros((1, 3)), np.zeros((1, 2))))
    monkeypatch.setattr(bc, "fit_planes", lambda points, cam: [])
    monkeypatch.setattr(bc, "find_door", lambda planes: door)
    cuts = list(cut_offs or [])  # door_cut_off's answers, one per look (then none)
    monkeypatch.setattr(bc, "door_cut_off", lambda *args: cuts.pop(0) if cuts else [])
    planned = {"pre": pre, "pre_q": np.zeros(7), "waypoint": pre[:3, 3], "quat": quat}
    monkeypatch.setattr(bc, "plan_prepush", lambda d, *args: planned if prepush is None or prepush(d) else None)
    held = {"pre": pre, "pre_q": np.zeros(7), "waypoint": pre[:3, 3], "quat": quat, "yaw": 15.0, "push_by": "container"}
    route = types.SimpleNamespace(t=np.zeros(2), q=np.zeros((2, 7)), qd=np.zeros((2, 7)))
    monkeypatch.setattr(bc, "holding_prepushes", lambda *args: iter([held]))

    def holding_plan(arm_, fk, door_, q0, quat0, push_z, base_max, base_speed, arm_speed, ctx, report, view_=None):
        ctx.checkpoint()
        arm_.speeds["reach"] = arm_speed  # the speed_scale the level reach-round is planned at
        return held, pre[:3, 3], pre[:3, 3] + [0.3, 0.0, 0.0], 0.3, 0.1, 1.0, route

    monkeypatch.setattr(bc, "_holding_plan", holding_plan)
    monkeypatch.setattr(bc, "chair_clear", lambda *args: True)
    monkeypatch.setattr(bc, "base_distance", lambda *args: 0.1)
    monkeypatch.setattr(bc, "reach", lambda *args: 1.0)
    monkeypatch.setattr(bc, "odom_pose", lambda msg: (0.0, 0.0, 0.0))
    monkeypatch.setattr(bc, "stream_close", push)
    face = pre[:2, 3] + [off, 0.0]  # the box's outer face `off` m beyond the hand, facing -x (toward the chair)
    monkeypatch.setattr(bc, "shut_box_front", lambda d, c=None: (face, np.array([-1.0, 0.0])))
    node = types.SimpleNamespace(
        arm=arm,
        base=Mock(),
        cfg=dict(base_drive.PARAMS),
        _planner_world=lambda: PlannerWorld(arm),
        _contact_expected=lambda execute, action_id: contextlib.nullcontext(),
    )
    fk = types.SimpleNamespace(pose=lambda q: (pre[:3, 3].copy(), quat))
    camera = types.SimpleNamespace(grab=lambda: {"base_T_cam": np.eye(4), "depth_mm": np.zeros((4, 4))})
    _RUN_ARGS[:] = [(node, Mock(), fk, camera, True), dict(container=container, view=view, **bc.SETTINGS)]
    return bc.run(*_RUN_ARGS[0], **_RUN_ARGS[1])


_RUN_ARGS = []  # the last _run's bc.run arguments


def test_the_planner_holds_the_door_for_the_reach_round_only(monkeypatch, tmp_path, door):
    arm = _Arm()
    _run(monkeypatch, tmp_path, door, arm)
    door_in, no_boxes = ("world", ["fridge_hook_door"]), ("world", [])
    # the planned back-off (the push ended without its own), on clear of the handle, home round the shut door
    shut_in = ("world", ["fridge_hook_door_shut"])
    assert arm.events == [door_in, "reach", no_boxes, "push", "back-off", "back-off", shut_in, "home", no_boxes]


def test_the_reach_round_is_slower_than_the_back_off_and_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    _run(monkeypatch, tmp_path, door, arm)
    assert arm.speeds == {"reach": [bc.REACH_SPEED] * 2, "back-off": [0.7, 0.7], "home": 0.7}
    assert bc.REACH_SPEED == 0.6 < bc.SETTINGS["arm_speed"]


def test_a_refused_reach_round_takes_the_door_out_of_the_planner(monkeypatch, tmp_path, door):
    from fridge_hook._door import common as dc

    arm = _Arm(reach_ok=False)
    with pytest.raises(dc.Refused, match="reach around the door"):
        _run(monkeypatch, tmp_path, door, arm)
    assert arm.events == [("world", ["fridge_hook_door"]), "reach", "reach", ("world", [])]  # one retry: unmoved


def test_close_base_refuses_with_the_nodes_refused():
    # the node catches fridge_hook._door's Refused; the shared door_common's is a different class and would escape it
    src = Path(bc.__file__).read_text()
    assert "from door_common import" not in src
    assert "from fridge_hook._door import common as dc" in src


def test_holding_the_container_the_reach_round_runs_as_checked_and_the_arm_stays(monkeypatch, tmp_path, door):
    from capability_engine.arm_messages import HOLD_FIXED

    arm = _Arm()
    report = _run(monkeypatch, tmp_path, door, arm, container=True)
    door_in, no_boxes = ("world", ["fridge_hook_door"]), ("world", [])
    # the door in the planner for the level reach-round's plan, which runs as planned; no preset home after
    assert arm.events == [door_in, "reach (as planned)", no_boxes, "push", "back-off", no_boxes]
    assert arm.back_off_kwargs["orientation_hold"] == HOLD_FIXED  # the container stays upright
    assert report["container"] is True and "container is in the hand" in report["home"]
    assert json.loads(json.dumps(report)) == report  # the goal's result payload: plain JSON, or the engine fails it
    assert arm.speeds["reach"] == bc.REACH_SPEED  # planned no faster than the empty hand's reach-round


def test_the_holding_turns_are_about_vertical_smallest_first():
    from scipy.spatial.transform import Rotation as R

    quat0 = R.from_euler("y", 90 - 13.7, degrees=True).as_quat()  # tool z forward and 13.7 deg down, as at home
    up0 = R.from_quat(quat0).inv().apply([0.0, 0.0, 1.0])
    for yaw in bc.HOLD_YAWS_DEG:
        quat = (R.from_euler("z", yaw, degrees=True) * R.from_quat(quat0)).as_quat()
        assert R.from_quat(quat).inv().apply([0.0, 0.0, 1.0]) == pytest.approx(up0)  # the container's tilt kept
    assert bc.HOLD_YAWS_DEG[:3] == (0, 15, -15) and len(set(bc.HOLD_YAWS_DEG)) == 24


def test_the_container_check_leaves_the_cabinet_front_over_the_doors_span_to_the_door(door):
    from fridge_hook import constants as F

    r = F.CONTAINER_M / 2
    # 1 cm into the cabinet front's plane (front_n faces out), mid-span: the door is what is there, not the cabinet
    out = door["front_n"][:2] * (r - 0.01)
    mid = np.r_[door["H"] + door["shut"] * bc.DOOR_WIDTH_M / 2 + out, 0.35]
    assert bc.container_gap(door, 0.0, mid, with_door=False) == np.inf
    # the same beside the door's span, over the cabinet front the look saw: checked against its plane
    lo, hi = door["front_span"]
    beside = np.r_[door["H"] + door["shut"] * (bc.DOOR_WIDTH_M + 0.05) + out, 0.35]
    assert lo <= bc.DOOR_WIDTH_M + 0.05 <= hi
    assert bc.container_gap(door, 0.0, beside, with_door=False) == pytest.approx(-0.01, abs=0.002)


def test_the_door_meets_the_first_point_it_reaches(door):
    # a point on the hand's side, 30 cm out from the hinge, at 40 deg round from shut: the door stops there
    th = np.radians(40.0) * np.sign(door["open_deg"])
    c, s_ = np.cos(-th), np.sin(-th)
    d = np.array([[c, -s_], [s_, c]]) @ door["shut"]
    p40 = np.r_[door["hinge"] + 0.3 * d, 0.3]
    far = np.r_[door["hinge"] + 0.9 * d, 0.3]  # beyond the door's width: it never reaches it
    assert bc.body_angle_deg(door, np.array([p40, far])) == pytest.approx(40.0, abs=0.1)
    assert bc.body_angle_deg(door, far[None]) == pytest.approx(abs(door["open_deg"]))
    # a point just past the shut plane (a sweep's step went over it) has shut the door; one behind the hinge hasn't
    th = np.radians(-3.0) * np.sign(door["open_deg"])
    c, s_ = np.cos(-th), np.sin(-th)
    past = np.r_[door["hinge"] + 0.3 * (np.array([[c, -s_], [s_, c]]) @ door["shut"]), 0.3]
    behind = np.r_[door["hinge"] - 0.3 * door["shut"] + 0.01 * np.r_[door["n"][:2]], 0.3]
    assert bc.body_angle_deg(door, np.array([p40, past])) == 0.0
    assert bc.body_angle_deg(door, behind[None]) == pytest.approx(abs(door["open_deg"]))
    # nor one at the pin (inside the slab or the hinge corner: the clearance checks' business, not a seat)
    at_pin = np.r_[door["hinge"] + 0.03 * (np.array([[c, -s_], [s_, c]]) @ door["shut"]), 0.3]
    assert bc.body_angle_deg(door, at_pin[None]) == pytest.approx(abs(door["open_deg"]))


def test_ik_many_solves_each_pose_as_ik_does():
    from scipy.spatial.transform import Rotation as R

    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q0 = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])  # gen_1_5's home preset
    poses = []
    for k in range(4):
        pos, quat = fk.pose(q0 + np.random.default_rng(k).normal(0.0, 0.3, 7))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.from_quat(quat).as_matrix(), pos
        poses.append(T)
    far = np.eye(4)
    far[:3, 3] = [3.0, 0.0, 0.0]  # out of reach
    poses.append(far)
    for T, q in zip(poses, bc.ik_many(fk, poses, q0), strict=True):
        alone = bc.ik(fk, T, q0)
        assert (q is None) == (alone is None)
        if q is not None:
            np.testing.assert_allclose(q, alone, atol=1e-9)
    assert bc.ik_many(fk, poses, q0)[-1] is None


class _View:
    """A planning view that records what close_base hands it, in order."""

    def __init__(self, events):
        self.events = events

    def on_look(self, frame, tag, attempt, det, detector):
        self.events.append(("look", tuple(np.round(det["handle"], 3)), tuple(np.round(det["hinge"], 3))))

    def leg(self, points, ok):
        self.events.append(("route", len(points), ok))


def _said(monkeypatch, events):
    from fridge_hook._door import common as dc

    monkeypatch.setattr(dc, "_output", lambda line: events.append(line) if line.startswith("close_base") else None)


def test_the_planning_view_sees_the_look_the_route_and_each_step(monkeypatch, tmp_path, door):
    events = []
    _said(monkeypatch, events)
    _run(monkeypatch, tmp_path, door, _Arm(), view=_View(events))
    z = bc.SETTINGS["push_z_m"]
    assert events[4].startswith("close_base: plan: Close line ")  # the chosen route: the view turns it blue
    events[4] = "close_base: plan: ..."
    assert events == [
        "close_base: looking at the open door (scene camera)",
        f"close_base: planning round the door (open {door['open_deg']:.0f} deg)",
        ("look", tuple(np.round([*door["E"], z], 3)), tuple(np.round([*door["H"], z], 3))),
        ("route", 5, True),  # the tool, the waypoint, the pre-push, the push line's two ends
        "close_base: plan: ...",
        "close_base: reaching round the door",
        "close_base: pushing the door shut, the wheelchair driving forward",
        "close_base: moving the arm back home",
    ]


def test_holding_each_turn_of_the_hand_is_an_option_of_the_planning_view(monkeypatch, door):
    events, report = [], {}
    _said(monkeypatch, events)
    pre = np.eye(4)
    pre[:3, 3] = [0.6, 0.2, 0.6]
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    turns = [
        {"pre": pre, "pre_q": np.zeros(7), "waypoint": pre[:3, 3], "quat": quat, "yaw": y, "push_by": "container"}
        for y in (0.0, 15.0)
    ]
    route = types.SimpleNamespace(q=np.zeros((40, 7)))
    found = (pre[:3, 3], pre[:3, 3] + [0.3, 0, 0], 0.3, 0.1, 1.0, route, (0.06, 0.3, 0.05), 0.05, 0.04, 0.2)
    answers = iter([("the chair inside the door's clearance", None), (None, found)])
    monkeypatch.setattr(bc, "holding_prepushes", lambda *args: iter(turns))
    monkeypatch.setattr(bc, "_holding_try", lambda *args: next(answers))
    fk = types.SimpleNamespace(pose=lambda q: (pre[:3, 3].copy(), quat))
    out = bc._holding_plan(None, fk, door, np.zeros(7), quat, 0.6, 0.3, 0.1, 0.6, Mock(), report, _View(events))
    assert out[0] is turns[1] and out[-1] is route
    assert events[:3] == [
        ("route", 3, False),  # the tool, the waypoint, the pre-push: where the refused turn would have gone
        "close_base: option 1 declined (the hand turned +0 deg): the chair inside the door's clearance",
        ("route", 24 + 2, True),  # the planned reach-round's tool points, then the push line
    ]
    assert events[3].startswith("close_base holding the container: the hand turned +15 deg")


@pytest.mark.parametrize(
    "why, gap, want",
    [
        ("contact 9.1 N", 0.30, True),  # contact, anywhere (with the container only near the seat: Close)
        ("line end", -0.05, True),
        ("contact 9.1 N, then force 31.0 N", 0.0, True),
        ("force 31.0 N", 0.02, True),  # the shut door stopped the hand before contact counted
        ("no progress at 52.0 cm", 0.0, True),
        ("force 31.0 N", 0.05, False),  # 5 cm short: the door may still be open (twin: shut 5-16 cm short, empty)
        ("no progress at 40.0 cm", 0.15, False),
        ("force 31.0 N", 0.30, False),  # a knock well before the seat: the door is still open
        ("no progress at 12.0 cm", 0.30, False),
        ("tracking error 6.0 cm", 0.0, False),
        ("the base did not move in 6 s", 0.0, False),
        ("stale arm state", 0.0, False),
    ],
)
def test_seated_is_the_door_shut_where_the_push_ended(why, gap, want):
    assert bc.seated(why, gap) is want


def test_a_force_stop_at_the_seat_is_seated_and_goes_home(monkeypatch, tmp_path, door):
    arm = _Arm()
    report = _run(monkeypatch, tmp_path, door, arm, why="force 31.0 N", gap=0.01)
    assert report["seated"] and report["seat_gap_m"] == pytest.approx(0.01)
    assert "home" in arm.events and "home" not in report


@pytest.mark.parametrize("home", [False, "arm error"])
def test_a_seated_close_whose_arm_stops_on_the_way_home_is_still_done(monkeypatch, tmp_path, door, home):
    """12-10 robot: the door shut, the move home ended early, and the UI said the fridge wasn't closed."""
    from capability_engine.driver_state import Refused as ArmRefused

    arm = _Arm(home=ArmRefused("go_to_preset home ended ABORTED") if home == "arm error" else home)
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert report["seated"] and report["home"].startswith("stopped on the way home")
    assert report["arm_not_home"].startswith("the arm stopped on the way home")  # the node fails the goal on it
    assert json.loads(json.dumps(report)) == report


def test_a_close_that_did_not_seat_still_fails_when_the_arm_stops_on_the_way_home(monkeypatch, tmp_path, door):
    from fridge_hook._door import common as dc

    arm = _Arm(home=False)
    with pytest.raises(dc.Refused, match="on the way home"):
        _run(monkeypatch, tmp_path, door, arm, backed_off=True, why="no progress at 10.0 cm", gap=0.3)


def test_a_seated_close_whose_back_off_fails_stays_put_and_is_done(monkeypatch, tmp_path, door):
    arm = _Arm(back_off_ok=False)
    report = _run(monkeypatch, tmp_path, door, arm, why="force 31.0 N", gap=0.0)
    assert report["seated"] and "home" not in arm.events
    assert report["home"].startswith("not taken: the arm stopped backing off")
    assert report["arm_not_home"].startswith("the arm stopped backing off")


def test_the_seat_gap_is_the_hands_furthest_point_not_where_the_back_off_left_it(monkeypatch, tmp_path, door):
    """The trace ends after the in-stream back-off (BACK_OFF_M off the door): the gap is from the furthest point."""
    from fridge_hook import motion

    arm = _Arm()

    def push(arm_, base, close, paused):
        arm.events.append("push")
        seat = close.L_seat + bc.SEAT_M
        close.trace += [(0.0, seat - 0.30) + (0.0,) * 20, (0.1, seat - 0.01) + (0.0,) * 20]
        close.trace.append((0.2, seat - 0.01 - bc.BACK_OFF_M) + (0.0,) * 20)
        close.backed_off = True
        return "force 31.0 N"

    _run(monkeypatch, tmp_path, door, arm, backed_off=True)  # the harness, then the push replaced
    monkeypatch.setattr(bc, "stream_close", push)
    monkeypatch.setattr(motion, "_start_bag", lambda run_dir: None)
    report = bc.run(*_RUN_ARGS[0], **_RUN_ARGS[1])
    assert report["seat_gap_m"] == pytest.approx(0.01) and report["seated"]


class _ReachArm:
    """go_to_ee_poses answers from `answers` in turn (True/False, or an exception to raise); the joints move by
    `moves` (rad) on each failed try."""

    def __init__(self, answers, moves=0.0):
        self.answers, self.moves, self.calls, self.q = list(answers), moves, 0, np.zeros(7)

    def joint_states(self):
        return types.SimpleNamespace(position=self.q.copy())

    def go_to_ee_poses(self, targets):
        self.calls += 1
        answer = self.answers.pop(0)
        if answer is not True:
            self.q = self.q + self.moves
        if isinstance(answer, Exception):
            raise answer
        return answer


REJECTED = "RammpArm: go_to_ee_poses ended PLANNING_FAILED LIBRARY_VALIDATION_FAILED: plan rejected by post-validation"


@pytest.mark.parametrize("first", [False, "rejected"])
def test_reach_round_tries_once_more_when_refused_before_moving(first):
    from capability_engine import ArmError

    arm = _ReachArm([ArmError(REJECTED) if first == "rejected" else False, True])
    bc.reach_round(arm, [])
    assert arm.calls == 2


def test_reach_round_refuses_after_its_retry():
    from capability_engine import ArmError

    from fridge_hook._door import common as dc

    arm = _ReachArm([ArmError(REJECTED), ArmError(REJECTED), True])
    with pytest.raises(dc.Refused, match="didn't move"):
        bc.reach_round(arm, [])
    assert arm.calls == 2


def test_reach_round_no_retry_once_the_arm_moved_or_for_other_errors():
    from capability_engine import ArmError

    from fridge_hook._door import common as dc

    moved = _ReachArm([ArmError(REJECTED), True], moves=0.05)
    with pytest.raises(dc.Refused, match="stopped during"):
        bc.reach_round(moved, [])
    assert moved.calls == 1
    aborted = _ReachArm([ArmError("RammpArm: go_to_ee_poses ended ABORTED control lost"), True])
    with pytest.raises(dc.Refused):
        bc.reach_round(aborted, [])
    assert aborted.calls == 1


START_IN_SHUT = (
    "RammpArm: go_to_preset home ended PLANNING_FAILED MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start "
    "state collides with the world (or exceeds limits) -- check the world config against where the arm actually is. "
    "[start collides with fridge_hook_door_shut ({mm} mm)] [world: 24 boxes: scene 1 | config layers: seat 18]"
)


def test_start_inside_reads_the_planners_refusal():
    assert bc.start_inside_mm(START_IN_SHUT.format(mm=11), "door_shut") == 11.0
    assert bc.start_inside_mm(START_IN_SHUT.format(mm=11), "door") is None  # the box named exactly, at the end
    assert bc.start_inside_mm("go_to_preset home ended ABORTED", "door_shut") is None


class _HomeArm(_Arm):
    """go_to_preset answers from `answers` in turn (True/False, or an exception to raise)."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)

    def go_to_preset(self, *args, **kwargs):
        self.events.append("home")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _shut_boxes(arm):
    return [e for e in arm.events if isinstance(e, tuple) and e[1] == ["fridge_hook_door_shut"]]


def test_home_from_inside_the_shut_doors_box_slides_it_back_and_goes(monkeypatch, tmp_path, door):
    """12-10 10 pm robot: the door shut, then the home preset refused, the arm's start 11 mm inside the box."""
    from capability_engine.driver_state import Refused as ArmRefused

    arm = _HomeArm([ArmRefused(START_IN_SHUT.format(mm=11)), True])
    pushed = []
    monkeypatch.setattr(bc, "shut_door_box", lambda d, c=None, back_m=0.0: pushed.append(back_m) or _box(back_m))
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert report["seated"] and report.get("home") is None and "arm_not_home" not in report
    assert arm.events.count("home") == 2 and len(_shut_boxes(arm)) == 2
    assert pushed == [0.0, pytest.approx(0.011 + bc.SHUT_SLIDE_PAD_M)]


def test_home_from_deep_in_the_box_backs_further_off_and_goes(monkeypatch, tmp_path, door):
    from capability_engine.driver_state import Refused as ArmRefused

    arm = _HomeArm([ArmRefused(START_IN_SHUT.format(mm=55)), True])
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert arm.events.count("home") == 2 and arm.events.count("back-off") == 2  # clear, then HOME_BACK_STEP_M more
    moved = np.asarray(arm.back_off_args[0]) - [0.6, 0.2, 0.6]  # the fake hand never moves: the last step alone
    np.testing.assert_allclose(moved, [-bc.HOME_BACK_STEP_M, 0.0, 0.0], atol=1e-9)
    assert "arm_not_home" not in report


def test_home_always_inside_the_box_goes_without_it_at_last(monkeypatch, tmp_path, door):
    from capability_engine.driver_state import Refused as ArmRefused

    arm = _HomeArm([ArmRefused(START_IN_SHUT.format(mm=11))] * bc.HOME_TRIES + [True])
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert arm.events.count("home") == bc.HOME_TRIES + 1 and len(_shut_boxes(arm)) == bc.HOME_TRIES
    assert arm.events[-3:] == [("world", []), "home", ("world", [])]  # the last ask: no shut door's box
    assert "arm_not_home" not in report


def test_home_is_not_retried_for_other_refusals(monkeypatch, tmp_path, door):
    from capability_engine.driver_state import Refused as ArmRefused

    arm = _HomeArm([ArmRefused("go_to_preset home ended ABORTED"), True])
    report = _run(monkeypatch, tmp_path, door, arm, backed_off=True)
    assert arm.events.count("home") == 1 and report["arm_not_home"].startswith("the arm stopped on the way home")


def _box(back_m):
    return {
        "name": "door_shut",
        "position": [0.9, -0.1 - back_m, 0.5],
        "rpy_deg": [0.0, 0.0, 0.0],
        "dims": [0.5, 0.1, 0.8],
    }


def test_backed_up_to_see_the_door_and_out_of_reach_the_chair_drives_forward_again(monkeypatch, tmp_path, door):
    """From another review (12-11): the forward move was move_chair(+d), which backs the chair further away."""
    from fridge_hook import base_drive

    drives = []

    def move_chair(base, arm_, ctx, move, **kw):
        drives.append(move)
        return move  # it moves as asked (+ back)

    monkeypatch.setattr(base_drive, "move_chair", move_chair)
    seen = door["hinge"][0]
    arm = _Arm()
    # the first look cut the door off: back up one step; from there the push start is out of reach until the room
    # is 4 cm nearer again
    report = _run(
        monkeypatch,
        tmp_path,
        door,
        arm,
        backed_off=True,
        cut_offs=[[1]],
        prepush=lambda d: d["hinge"][0] <= seen - 0.04 + 1e-9,
    )
    assert drives[0] == pytest.approx(bc.LOOK_BACK_STEP_M) and drives[0] > 0  # backing up: + back
    assert drives[1] == pytest.approx(-0.04)  # then forward: - (toward the fridge)
    assert report["backed_m"] == pytest.approx(bc.LOOK_BACK_STEP_M - 0.04)
