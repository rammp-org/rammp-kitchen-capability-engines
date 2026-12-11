"""approach.py offline: the line, the chair's room, the corridor check and the follower in a closed
loop with a kinematic arm and a lagging chair. From the repo root:

uv run --no-project --with numpy --with scipy --with pytest python3 -m pytest -q \
    capabilities/fridge_peering_mode/test/test_approach.py
"""

import math

import numpy as np
import pytest
from fridge_peering_mode import approach as ap
from fridge_peering_mode import chair_fence as cf
from fridge_peering_mode.items import Item
from scipy.spatial.transform import Rotation

CFG = {
    "obstacle_body_depth_m": 0.3683,
    "obstacle_wall_m": 0.04,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    "door_open_deg": 95.0,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
}
# the fridge as measured on the chair (12-08): front at x 0.835, y 0.05, z 0.27 in arm_mount
ORIGIN = np.array([0.835, 0.05, 0.27])
T_BASE_S = np.eye(4)
T_BASE_S[:3, 3] = (0.6017, 0.2817, 0.502)  # gen_1_5 base_link -> arm_mount (base_close.py)
R_TOOL = Rotation.from_euler("y", 90, degrees=True).as_matrix()  # tool z along x: into the fridge


def front(normal=(1.0, 0.0, 0.0), origin=ORIGIN, width=0.45, height=0.84):
    n, up = np.asarray(normal, float), np.array([0.0, 0.0, 1.0])
    R = np.column_stack([np.cross(up, n) * -1.0, -up, n])
    return dict(origin=np.asarray(origin, float), R=R, normal=n, width=width, height=height)


def item(depth=0.2, lateral=0.0, height=-0.1):
    return Item(
        "can_1",
        "can",
        0.9,
        (0, 0, 0),
        (0.07, 0.07, 0.12),
        depth,
        lateral,
        height,
        height - 0.06,
        (0, 0, 1, 1),
        0,
    )


P = ap.ApproachParams()


def along_line(it, fr, R_tool, forward, p=P):
    """A line along the chair's forward axis through the item to its pre-grasp (the allocation's
    test line: the retreat's shape, approach.back_line, run forward)."""
    u = np.asarray(forward, dtype=float)
    grasp = np.asarray(
        ap.itm.from_front(fr, (float(it.depth), float(it.lateral), float(it.height))), dtype=float
    )
    n = ap.front_axes(fr)[0]
    dn = float(u @ n)
    d_grasp = float(ap.itm.to_front(fr, grasp)[0])
    t_end = (float(it.depth) - p.pregrasp - d_grasp) / dn
    t_out = (-p.start_out - d_grasp) / dn
    t_reach = ap._t_at_reach(grasp, u, p.reach_handoff - 0.02, t_out - 1.0, t_end)
    t0 = min(t_out, t_reach)
    p0 = grasp + t0 * u
    depth0 = float(ap.itm.to_front(fr, p0)[0])
    line = ap.Line(
        p0=p0,
        u=u,
        quat=Rotation.from_matrix(R_tool).as_quat(),
        s_end=float(t_end - t0),
        s_clear=float(max(0.0, (-p.clear - depth0) / dn)),
        depth0=depth0,
        dn=dn,
    )
    return line, ""


def test_intermediate_runs_from_the_look_at_toward_the_grasp_point():
    fr = front()
    look = np.array([0.30, 0.05, 0.45])  # the look-at: high and back, looking in
    grasp = np.array([0.835 + 0.2, 0.05, 0.17])
    line, why = ap.intermediate_line(look, R_TOOL, grasp, fr, P)
    assert why == ""
    np.testing.assert_allclose(line.p0, look)
    np.testing.assert_allclose(line.u, (grasp - look) / np.linalg.norm(grasp - look))
    end = line.at(line.s_end)
    # it stops start_out in front of the front (or at the hand-off reach, the nearer)
    depth_end = float(ap.itm.to_front(fr, end)[0])
    assert depth_end == pytest.approx(-P.start_out, abs=1e-6) or ap.reach(end) == pytest.approx(
        P.reach_handoff, abs=1e-3
    )
    assert depth_end <= -P.start_out + 1e-6 and ap.reach(end) <= P.reach_handoff + 1e-6
    np.testing.assert_allclose(line.quat, Rotation.from_matrix(R_TOOL).as_quat())
    # already out at the front: nothing for the arm to do (the chair does the rest)
    there, _ = ap.intermediate_line(end, R_TOOL, grasp, fr, P)
    assert there.s_end == pytest.approx(0.0, abs=1e-6)
    # an item behind the gripper: no line
    assert ap.intermediate_line(look, R_TOOL, look - [0.2, 0, 0], fr, P)[0] is None


def test_chair_turned_from_the_front():
    yaw = math.radians(25)
    assert "turned 25 deg" in ap.chair_yaw_ok(front(), (math.cos(yaw), math.sin(yaw), 0.0), P)
    assert ap.chair_yaw_ok(front(), (1.0, 0.0, 0.0), P) == ""


def test_chair_room_at_the_measured_fridge():
    room, why = ap.chair_room(front(), CFG, (1.0, 0.0, 0.0), ap.ApproachParams(base_max=0.4))
    assert room == pytest.approx(0.4) and why == "approach_base_max_m"
    room, why = ap.chair_room(front(), CFG, (1.0, 0.0, 0.0), P)
    # footrest at x 0.27 + 0.08 margin; the cabinet's face frame 0.0545 in front of 0.835
    assert room == pytest.approx(0.835 - 0.0545 - 0.27 - 0.08, abs=0.011)
    assert why.startswith("the cabinet")


def test_chair_room_stops_at_a_door_on_the_chairs_side():
    # hinge on the right: the open door stands out on the chair's side (the chair is at y < 0.06)
    cfg = dict(CFG, door_hinge_side="right")
    room, why = ap.chair_room(front(), cfg, (1.0, 0.0, 0.0), P)
    assert why.startswith("the open door") and room < 0.1


def test_chair_room_zero_when_already_too_close():
    room, why = ap.chair_room(front(origin=(0.40, 0.05, 0.27)), CFG, (1.0, 0.0, 0.0), P)
    assert room == 0.0 and "already" in why


def test_corridor_checks_every_arm_and_chair_split():
    line, _ = along_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    seen = []

    def ik(pt, quat):
        return None if ap.reach(pt) > 0.66 else np.zeros(7) + pt[0]

    def clearance(q, b):
        seen.append((round(float(q[0]), 3), round(b, 3)))
        return 0.05, "the wall"

    c = ap.corridor(line, 0.4, P, ik, clearance, 0.03)
    assert c.ok and c.a_max <= line.s_end
    a_hand = max(
        a for a in np.arange(0, line.s_end + 1e-9, 0.02) if ap.reach(line.at(a)) <= P.reach_handoff
    )
    assert c.b_max == pytest.approx(min(0.4, line.s_end - a_hand), abs=0.021)
    assert c.s_max == pytest.approx(line.s_end)
    assert c.checked == len(seen) > 10
    bad = ap.corridor(line, 0.4, P, ik, lambda q, b: (0.01 if b > 0.1 else 0.05, "door"), 0.03)
    assert not bad.ok and "door" in bad.why


def test_corridor_reports_how_far_the_tool_gets():
    line, _ = along_line(item(depth=0.3), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    ik = lambda pt, q: None if ap.reach(pt) > 0.66 else np.zeros(7)  # noqa: E731
    c = ap.corridor(line, 0.4, P, ik, lambda q, b: (1.0, ""), 0.03, b_max=0.05)
    assert c.ok and c.b_max == 0.05  # the grab's trim, not the line's need
    assert c.s_max == pytest.approx(c.a_max + 0.05) and c.s_max < line.s_end  # the grab: the rest


def test_stick_speed_and_side_hold():
    assert ap.stick_speed(0.0, 0.1, P) == 0.0
    assert ap.stick_speed(0.0, 1.0, P) == pytest.approx(P.speed)
    assert ap.stick_speed(0.0, -1.0, P) == pytest.approx(-P.speed)
    assert ap.stick_speed(0.6, 0.5, P) == 0.0  # more sideways than forward: nothing
    h = ap.SideHold(P)
    assert not h.update((0.9, 0.1), 0.0)
    assert h.countdown(0.75)[1] == pytest.approx(0.5)
    assert not h.update((0.9, 0.0), 1.0)
    assert h.update((0.9, 0.0), 1.6)
    assert not h.update(None, 1.7) and h.countdown(1.7) is None


# ------------------------------------------------------------------ the closed loop


class Rig:
    """A kinematic arm (the tool goes exactly where its twist says, in arm_mount) on a chair whose
    speed lags its command (start-up delay, first order), drifting in yaw while it drives;
    odometry is the chair's true pose, 20 ms old."""

    def __init__(self, line, s0=0.0, delay=0.4, drift=0.02, dt=0.01):
        self.dt, self.delay, self.drift = dt, delay, drift
        self.x = self.y = self.h = 0.0
        self.v = 0.0
        self.cmd_since = None
        self.p = line.at(s0).copy()
        self.R = Rotation.from_quat(line.quat).as_matrix()
        self.t = 0.0

    def step(self, tick):
        self.p = self.p + tick.lin * self.dt
        self.R = Rotation.from_rotvec(tick.ang * self.dt).as_matrix() @ self.R
        if tick.base != 0.0:
            self.cmd_since = self.t if self.cmd_since is None else self.cmd_since
        else:
            self.cmd_since = None
        want = (
            tick.base
            if self.cmd_since is not None and self.t - self.cmd_since >= self.delay
            else 0.0
        )
        self.v += (want - self.v) * self.dt / 0.25
        self.x += self.v * math.cos(self.h) * self.dt
        self.y += self.v * math.sin(self.h) * self.dt
        self.h += self.drift * abs(self.v) * self.dt / 0.1
        self.t += self.dt

    def tool_in_room(self):
        T = ap.odom_transform(self.x, self.y, self.h) @ T_BASE_S
        return T[:3, :3] @ self.p + T[:3, 3]


def run(f, rig, stick, seconds, until=None):
    ticks = []
    for _ in range(int(seconds / rig.dt)):
        y = stick(rig.t) if callable(stick) else stick
        t = f.tick(
            rig.dt,
            ap.stick_speed(0.0, y, P),
            (rig.x, rig.y, rig.h),
            0.02,
            rig.p,
            rig.R,
            (0.0, 0.0, 0.0),
        )
        assert not t.why, t.why
        rig.step(t)
        ticks.append(t)
        if until is not None and until(t):
            break
    return ticks


def follower(line, b_max=0.4):
    return ap.Follower(line, T_BASE_S, (0.0, 0.0, 0.0), P, s_max=line.s_end, b_max=b_max)


def off_line(line, rig):
    """The tool's distance from the line in the room (the line as made at odom 0)."""
    P0 = T_BASE_S[:3, :3] @ line.p0 + T_BASE_S[:3, 3]
    d = rig.tool_in_room() - P0
    return float(np.linalg.norm(d - (d @ line.u) * line.u))


def test_full_stick_reaches_the_pre_grasp_with_the_chair():
    line, _ = along_line(item(depth=0.25), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line), Rig(line)
    worst = 0.0
    ticks = []
    for _ in range(4000):
        t = f.tick(rig.dt, P.speed, (rig.x, rig.y, rig.h), 0.02, rig.p, rig.R, (0, 0, 0))
        assert not t.why, t.why
        assert ap.reach(rig.p) <= P.reach_max + 0.005
        rig.step(t)
        worst = max(worst, off_line(line, rig))
        ticks.append(t)
        if t.ready:
            break
    assert ticks[-1].ready
    assert ticks[0].lin[0] > 0.0  # R1: the first tick already moves the arm
    assert 0.0 < rig.x <= 0.4 + 0.005  # the chair drove, within its room
    assert any(t.chair == "forward" for t in ticks)
    assert worst < 0.01  # the gripper stays on the room-fixed line (chair lag and yaw drift)


def test_letting_go_stops_and_back_retreats_with_the_chair_home():
    line, _ = along_line(item(depth=0.25), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line), Rig(line)
    run(f, rig, 1.0, 40.0, until=lambda t: t.ready)
    b_in = rig.x
    stopped = run(f, rig, 0.0, 2.0)
    assert abs(stopped[-1].base) < 1e-9 and abs(rig.v) < 0.002
    s_hold = stopped[-1].s
    back = run(f, rig, -1.0, 60.0, until=lambda t: t.out)
    assert back[-1].out
    assert b_in > 0.05 and abs(rig.x) < 0.02  # the chair came back where it started
    # the arm backed out first: the chair reversed only once the tool was out of the front
    first_back = next(t for t in back if t.base < 0.0)
    assert first_back.s_cmd <= line.s_clear + 1e-3 < s_hold
    assert off_line(line, rig) < 0.01


def test_the_chair_stops_at_its_room():
    line, _ = along_line(item(depth=0.3), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line, b_max=0.1), Rig(line)
    f.s_max = min(line.s_end, 0.1 + 0.2)
    ticks = run(f, rig, 1.0, 30.0)
    assert rig.x <= 0.1 + 0.01
    assert max(t.a for t in ticks) <= P.reach_max + 0.002
    assert not ticks[-1].ready  # out of reach: no Grab


def test_at_015_mps_the_chair_stops_short_of_its_room_and_every_twist_could_be_its_last():
    """Alex's 0.15 m/s near the fridge: the fence (chair_fence) caps the chair's command so that it
    stops chair_fence.MARGIN_COLLISION_M short of its room even with no twist after this one; the
    rig (0.4 s start-up, first-order lag) stays inside the room."""
    from fridge_peering_mode import chair_fence as cf

    p15 = ap.ApproachParams(base_speed=0.15, base_accel=0.3)
    line, _ = along_line(item(depth=0.3), front(), R_TOOL, (1.0, 0.0, 0.0), p15)
    f = ap.Follower(line, T_BASE_S, (0.0, 0.0, 0.0), p15, s_max=line.s_end, b_max=0.15)
    rig = Rig(line)
    worst = -math.inf
    for _ in range(3000):
        t = f.tick(rig.dt, p15.speed, (rig.x, rig.y, rig.h), 0.02, rig.p, rig.R, (0, 0, 0))
        rig.step(t)
        if t.base > 0.0:
            in_flight = max(v for _, v in f.sent)
            worst = max(worst, cf.stopping_distance(t.base, 0.02, in_flight) - (0.15 - t.b))
    assert rig.x > 0.05  # it drove
    assert rig.x <= 0.15 - cf.MARGIN_COLLISION_M + 0.005
    assert worst <= -cf.MARGIN_COLLISION_M + 1e-6  # every twist sent could have been the last
    assert max(v for _, v in f.sent) <= 0.15 + 1e-9


def test_tracking_error_and_force_stop():
    line, _ = along_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line), Rig(line)
    t = f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p + [0, 0.05, 0], rig.R, (0, 0, 0))
    assert "off the line" in t.why and t.base == 0.0
    f = follower(line)
    f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p, rig.R, (0, 0, 0))
    t = f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p, rig.R, (0, 0, 20.0))
    assert "force" in t.why  # on the tick it is read
    assert t.base == 0.0  # follow() raises on it: nothing more is sent


def test_a_blocked_gripper_stops_within_a_fifth_of_a_second():
    """Twin cp2 / cp3: the arm met the shelf and held there, the tool no longer following its
    reference, no force over the stop and the tracking stop never firing (the reference is held
    within LEAD_M of the tool). The stall stop: within ~0.2 s of the reference sitting at its lead
    limit while the stick pushes."""
    line, _ = along_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line, b_max=0.0), Rig(line)  # the arm alone (the chair would move the room)
    run(f, rig, 1.0, 0.3)  # moving (well short of reach_max)
    p_stuck, t, why_at = rig.p.copy(), 0.0, None
    for _ in range(200):  # the tool stuck where it is, the stick still pushing
        tk = f.tick(0.01, P.speed, (rig.x, rig.y, rig.h), 0.02, p_stuck, rig.R, (0, 0, 0))
        t += 0.01
        if tk.why:
            why_at = t
            break
    assert why_at is not None and "blocked" in tk.why
    # LEAD_M at the line's speed to reach the lead limit, then STALL_S
    assert why_at <= ap.LEAD_M * 0.8 / (0.5 * P.speed) + ap.STALL_S + 0.05
    assert tk.base == 0.0


def test_flange_twist_moves_the_tool_point():
    R = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    tw = ap.flange_twist(np.zeros(3), np.array([0.0, 0.0, 0.1]), R, 0.12)
    # turning about z with the tool 0.12 m along x: the flange must move so the tool stays
    np.testing.assert_allclose(tw[:3], -np.cross([0, 0, 0.1], R @ [0, 0, 0.12]))


def test_params_problems():
    assert P.problems() == []
    assert ap.ApproachParams(speed=0.3).problems()
    assert ap.ApproachParams(reach_handoff=0.7, reach_max=0.68).problems()


# ------------------------------------------------------------------ the grab's reach window


def test_chair_window_from_the_grabs_reach():
    # the grab reaches the item with the chair between 6 and 14 cm forward
    def window(b):
        return 0.06 - 1e-9 <= b <= 0.14 + 1e-9, "too far" if b < 0.06 else "too near"

    need, most, why = ap.chair_window(window, 0.4, P)
    assert need == pytest.approx(0.06) and most == pytest.approx(min(0.14, P.base_max))
    # already in reach: no need to drive, but the chair may within the window
    need, most, _ = ap.chair_window(lambda b: (b <= 0.05 + 1e-9, ""), 0.4, P)
    assert need == 0.0 and most == pytest.approx(0.05)
    # never past the chair's room
    assert ap.chair_window(lambda b: (True, ""), 0.03, P)[1] == pytest.approx(0.03)
    # out of reach within the chair's room (or approach_base_max_m): refused, with the reason
    need, most, why = ap.chair_window(
        lambda b: (b >= 0.45, "1.30 m from the arm"), 0.5, ap.ApproachParams(base_max=0.4)
    )
    assert need is None and "1.30 m" in why
    # default base_max (1.20 m) allows driving 43+ cm in when physical room permits
    need, most, why = ap.chair_window(lambda b: (b >= 0.43, "1.30 m from the arm"), 0.6, P)
    assert need == pytest.approx(0.43) and most == pytest.approx(0.6) and why == ""
    need, _, why = ap.chair_window(window, 0.4, ap.ApproachParams(base_enabled=False))
    assert need is None and "may not follow" in why


def test_fold_check_holds_the_tool_in_the_room_as_the_chair_closes_in():
    seen = []

    def ik(pt, quat):
        seen.append(pt.copy())
        return None if pt[0] < 0.30 else np.zeros(7) + pt[0]

    p_end = np.array([0.60, 0.05, 0.3])
    c = ap.fold_check(
        p_end, (0, 0, 0, 1), (1.0, 0.0, 0.0), 0.15, ik, lambda q, b: (0.05, "w"), 0.02
    )
    assert c.ok and c.checked == len(seen) >= 8
    np.testing.assert_allclose(seen[-1], p_end - [0.15, 0, 0])  # folded back the chair's travel
    bad = ap.fold_check(
        p_end, (0, 0, 0, 1), (1.0, 0.0, 0.0), 0.4, ik, lambda q, b: (0.05, ""), 0.02
    )
    assert not bad.ok and "fold" in bad.why
    near = ap.fold_check(
        p_end, (0, 0, 0, 1), (1.0, 0.0, 0.0), 0.1, ik, lambda q, b: (0.05 - b, "door"), 0.02
    )
    assert not near.ok and "door" in near.why


def test_chair_phase_stick_drives_the_chair_and_the_gripper_holds_in_the_room():
    look = np.array([0.30, 0.05, 0.45])
    line, _ = ap.intermediate_line(look, R_TOOL, np.array([1.035, 0.05, 0.17]), front(), P)
    f = ap.Follower(
        line,
        T_BASE_S,
        (0.0, 0.0, 0.0),
        P,
        s_max=line.s_end,
        b_max=0.12,
        s_start=line.s_end,
        b_need=0.06,
        chair_only=True,
    )
    rig = Rig(line, s0=line.s_end)
    held = rig.tool_in_room().copy()
    first = f.tick(rig.dt, P.speed, (0, 0, 0), 0.02, rig.p, rig.R, (0, 0, 0))
    assert first.base > 0.0 and not first.ready and first.chair == "forward"
    rig.step(first)
    ticks = run(f, rig, 1.0, 30.0, until=lambda t: t.ready)
    assert ticks[-1].ready and rig.x >= 0.055
    assert np.linalg.norm(rig.tool_in_room() - held) < 0.01  # the gripper stayed in the room
    # held on: the chair stops at the window's end, the arm folded back by the chair's travel
    run(f, rig, 1.0, 10.0)
    assert rig.x <= 0.12 + 0.005
    assert np.linalg.norm(rig.tool_in_room() - held) < 0.01
    # let go: still; back all the way: the chair home and "out"
    run(f, rig, 0.0, 2.0)
    back = run(f, rig, -1.0, 30.0, until=lambda t: t.out)
    assert back[-1].out and abs(rig.x) < 0.02
    assert np.linalg.norm(rig.tool_in_room() - held) < 0.01


def test_at_the_lines_end_the_chair_closes_in_with_the_tool_still_in_the_room():
    line, _ = along_line(item(depth=0.15), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    s_max = 0.08  # the corridor's: the arm alone gets the tool this far
    f = ap.Follower(line, T_BASE_S, (0.0, 0.0, 0.0), P, s_max=s_max, b_max=0.1, b_need=0.06)
    rig = Rig(line)
    ticks = run(f, rig, 1.0, 30.0, until=lambda t: t.ready)
    assert ticks[-1].ready and 0.05 <= rig.x <= 0.1 + 0.005  # (the estimate leads odometry)
    assert off_line(line, rig) < 0.01
    # the tool never went past the corridor's end in the room
    P0 = T_BASE_S[:3, :3] @ line.p0 + T_BASE_S[:3, 3]
    assert (rig.tool_in_room() - P0) @ line.u <= s_max + 0.005


def test_retreat_after_the_grab_backs_out_then_the_chair_goes_home():
    f0 = front()
    line, _ = along_line(item(depth=0.2), f0, R_TOOL, (1.0, 0.0, 0.0), P)
    b_now = 0.08
    # the hand after the lift, the chair b_now forward: in arm_mount, 3 cm up from the line's end
    p_tool = line.at(line.s_end) - b_now * line.u + [0.0, 0.0, 0.03]
    line0 = ap.back_line(p_tool + b_now * line.u, R_TOOL, f0, line.u, P)
    assert line0.depth0 == pytest.approx(-P.start_out)
    a_now = line0.s_end - b_now
    np.testing.assert_allclose(line0.at(a_now), p_tool)
    seen = []
    c = ap.corridor_back(
        line0,
        b_now,
        a_now,
        P,
        lambda pt, q: np.zeros(7) + pt[0],
        lambda q, b: (seen.append((float(q[0]), b)) or 0.05, "wall"),
        0.02,
    )
    assert c.ok and max(q for q, _ in seen) == pytest.approx(p_tool[0])  # never past the hand
    line_now = ap.Line(
        line0.p0 - b_now * line.u,
        line0.u,
        line0.quat,
        line0.s_end,
        line0.s_clear,
        line0.depth0,
        line0.dn,
    )
    f = ap.Follower(
        line_now,
        T_BASE_S,
        (0.0, 0.0, 0.0),
        P,
        s_max=line0.s_end,
        b_max=b_now,
        s_start=line0.s_end,
        b0=b_now,
        offer_grab=False,
    )
    rig = Rig(line_now, s0=line0.s_end)
    ticks = run(f, rig, -1.0, 60.0, until=lambda t: t.out)
    assert ticks[-1].out and not any(t.ready for t in ticks)
    assert rig.x == pytest.approx(-b_now, abs=0.015)  # the chair backed up to where it started
    first_back = next(t for t in ticks if t.base < 0.0)
    assert first_back.s_cmd <= line0.s_clear + 1e-3


@pytest.mark.parametrize(
    "profile, x, y, want",
    [
        (0, 0.0, 1.0, (0.35, 0.0)),  # LOW forward
        (0, 0.0, -0.5, (-0.175, 0.0)),  # LOW reverse, half stick
        (1, 0.0, -1.0, (-0.4, 0.0)),  # NORMAL reverse max
        (2, 1.0, 0.0, (0.0, -3.14159)),  # HIGH, full right: turning clockwise
        (7, 0.0, 2.0, (0.35, 0.0)),  # unknown profile: LOW; the stick clamped
    ],
)
def test_the_carry_drives_the_chair_as_enabled_on_the_active_profile(profile, x, y, want):
    """The MIB in ENABLED: set_target(y, -x) on its profile's forward / reverse / turn maxima; in
    SHARED set_velocity divides by the same maxima: forwarding stick_twist is ENABLED, no cap."""
    assert ap.stick_twist(x, y, profile) == pytest.approx(want)


def test_the_held_item_or_the_gripper_whichever_reaches_further():
    front = {
        "origin": np.array([0.8, 0.0, 0.3]),
        "R": np.column_stack([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]]),
        "normal": np.array([1.0, 0, 0]),
        "width": 0.45,
        "height": 0.83,
    }
    can = Item("can_1", "can", 0.9, (0.9, 0, 0.3), (0.066, 0.066, 0.12), 0.1, 0.0, 0.0, -0.06,
               (0, 0, 1, 1), 0)  # fmt: skip
    tub = Item("food_1", "food container", 0.9, (0.9, 0, 0.3), (0.16, 0.12, 0.08), 0.1, 0.0, 0.0,
               -0.04, (0, 0, 1, 1), 0)  # fmt: skip
    p = np.array([0.85, 0.0, 0.3])  # the tool point 5 cm in
    assert ap.held_depth(front, p, can) == pytest.approx(0.05 + ap.FINGER_M)
    assert ap.held_depth(front, p, tub) == pytest.approx(0.05 + 0.08)


# ------------------------------------------------------------------ the drive-in (chair 12-08)


def drive(d, stick, seconds, profile=0, dt=0.05, delay_s=0.05, tau=0.25, x0=0.0):
    """ChairDrive on a lagging chair (its twist delay_s late, its speed lagged tau): rows of (t, b,
    v_cmd, v_chair, tick)."""
    x, v, queue, rows = x0, 0.0, [], []
    for k in range(int(round(seconds / dt))):
        t = k * dt
        tk = d.tick(dt, stick(t), profile, (x, 0.0, 0.0), 0.05)
        queue.append((t + delay_s, tk.v))
        want = next((c for ts, c in reversed(queue) if ts <= t), 0.0)
        v += (want - v) * dt / (tau + dt)
        x += v * dt
        rows.append((t, x, tk.v, v, tk))
    return rows


def test_drive_in_the_arm_rides_with_the_chair_to_the_pre_grasp_distance():
    # the chair run 12-08: front 0.97 m, the can's grasp point 1.048 m along x; the arm's joints
    # held at the line's end (the tool 0.15 m out), so the gripper moves with the chair
    fr = front(origin=(0.97, 0.0, 0.27))
    target = np.array([1.048, -0.065, 0.415])
    p_tool = np.array([0.82, -0.065, 0.415])  # in the chair's frame: fixed
    fwd = np.array([1.0, 0.0, 0.0])
    b_ready = ap.pregrasp_b(fr, p_tool, target, fwd, P.pregrasp)
    assert b_ready == pytest.approx(0.128, abs=1e-6)
    tol = P.grab_ready
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.40, b_ready, tol)  # the ride clear to 40 cm
    rows = drive(d, lambda t: (0.0, 1.0), 8.0)  # full stick forward all along
    # the gripper's distance to the pre-grasp point over time: down, never past it
    gap = [float(target[0] - P.pregrasp - (p_tool[0] + b)) for _, b, *_ in rows]
    assert gap[0] == pytest.approx(b_ready, abs=1e-6)
    assert all(g2 <= g1 + 1e-9 for g1, g2 in zip(gap, gap[1:], strict=False))
    assert min(gap) >= 0.0  # never past the pre-grasp distance
    assert min(gap) <= tol  # ... and within the ready tolerance of it
    assert max(abs(r[2]) for r in rows) <= ap.DRIVE_CAP_MPS + 1e-9
    ready = [r[0] for r in rows if r[4].ready]
    assert ready and all(r[4].ready for r in rows if r[0] >= ready[0])  # stays ready, stopped
    assert rows[-1][3] == pytest.approx(0.0, abs=1e-3)


def test_drive_in_stops_short_of_contact_even_at_full_stick():
    # the ride check stops it short (b_stop 6 cm) of the pre-grasp distance (10 cm): never past it,
    # the fence's margin kept; never ready when the grab reaches only from 8 cm (b_need)
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.06, 0.10, 0.03, b_need=0.08)
    rows = drive(d, lambda t: (0.0, 1.0), 6.0, profile=2)
    assert max(b for _, b, *_ in rows) <= 0.06 - ap.cf.MARGIN_COLLISION_M + 0.005
    assert rows[-1][4].at_fence and not any(r[4].ready for r in rows)
    # the grab reaching from 2 cm: stopped at the contact fence, Grab ready (twin 12-08)
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.06, 0.10, 0.03, b_need=0.02)
    rows = drive(d, lambda t: (0.0, 1.0), 6.0, profile=2)
    assert rows[-1][4].ready and not rows[-1][4].at_fence


@pytest.mark.parametrize(
    "profile, y, want",
    [
        (0, 0.3, 0.105),  # LOW: 0.35 m/s full stick, as ENABLED
        (1, 0.1, 0.075),  # MEDIUM
        (0, 1.0, 0.15),  # capped near the fridge
        (2, 0.5, 0.15),
        (0, -0.3, -0.105),  # back (the chair 1 m in: nothing to brake for yet)
    ],
)
def test_drive_in_maps_the_stick_as_enabled(profile, y, want):
    d = ap.ChairDrive((0.0, 0.0, 0.0), 5.0, 5.0, 0.03)
    d.tick(0.05, (0.0, 0.0), profile, (1.0, 0.0, 0.0), 0.0)  # settled 1 m in
    d.v_meas = 0.0
    tk = d.tick(0.05, (0.0, y), profile, (1.0, 0.0, 0.0), 0.0)
    assert tk.v == pytest.approx(want, abs=1e-9)
    assert tk.v == pytest.approx(
        math.copysign(min(abs(ap.stick_twist(0.0, y, profile)[0]), ap.DRIVE_CAP_MPS), y)
    )


def test_drive_in_back_brakes_to_where_it_started():
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.2, 0.2, 0.03)
    rows = drive(d, lambda t: (0.0, -1.0), 6.0, x0=0.12)
    assert min(b for _, b, *_ in rows) >= -0.01
    assert rows[-1][1] == pytest.approx(0.0, abs=0.01)
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.2, 0.2, 0.03)
    assert d.tick(0.05, (0.0, -1.0), 0, (0.0, 0.0, 0.0), 0.0).v == 0.0  # home: nothing


@pytest.mark.parametrize("profile, y", [(0, 1.0), (2, 1.0), (1, 0.4), (0, -1.0), (2, -0.6)])
def test_drive_in_without_limits_drives_exactly_as_enabled(profile, y):
    # approach_drive_limits false (snorlax 12-08 night): no cap, no fence, no braking home
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.06, 0.10, 0.03, b_need=0.02, limits=False)
    d.tick(0.05, (0.0, 0.0), profile, (0.05, 0.0, 0.0), 0.0)  # at the contact fence's margin
    d.v_meas = 0.0
    tk = d.tick(0.05, (0.0, y), profile, (0.05, 0.0, 0.0), 0.0)
    assert tk.v == pytest.approx(ap.stick_twist(0.0, y, profile)[0], abs=1e-12)
    assert not tk.at_fence and tk.closer == 0.0


def test_drive_in_without_limits_is_ready_once_still_where_the_grab_reaches():
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.40, 0.20, 0.03, b_need=0.08, limits=False)
    for b, ready in ((0.05, False), (0.09, True), (0.30, True)):  # short of b_need: never
        d.v_meas = 0.0
        tk = d.tick(0.05, (0.0, 0.0), 0, (b, 0.0, 0.0), 0.0)
        d.v_meas = 0.0
        tk = d.tick(0.05, (0.0, 0.0), 0, (b, 0.0, 0.0), 0.0)
        assert tk.ready is ready, b
    d.v_meas = 0.0
    assert not d.tick(0.05, (0.0, 1.0), 0, (0.30, 0.0, 0.0), 0.0).ready  # driving: not ready


def test_drive_in_auto_grab_holds_the_chair_in_the_window_and_grabs_once_still():
    # With limits=True (fenced), the chair driven into the window is held there and grabs
    d = ap.ChairDrive(
        (0.0, 0.0, 0.0),
        0.40,
        0.20,
        0.03,
        b_need=0.08,
        limits=True,
        auto_grab=True,
        grab_range=0.10,
    )
    assert d.grab_window() == pytest.approx((0.13, 0.23))
    rows = drive(d, lambda t: (0.0, 1.0), 8.0, profile=2)  # full stick all along
    grabs = [r for r in rows if r[4].grab_now]
    assert grabs, "never grabbed"
    b = grabs[0][1]
    assert 0.13 <= b <= 0.40 - ap.cf.MARGIN_COLLISION_M
    assert not any(r[4].ready for r in rows)  # no Grab button
    assert all(r[2] == 0.0 for r in rows if r[1] >= 0.13 and r[0] > grabs[0][0] - 1e-9)


def test_drive_in_auto_grab_without_limits_never_brakes_forward_and_grabs_on_release():
    # Alex 12-09: with limits=False, never brake forward driving; grab once user lets go in window
    d = ap.ChairDrive(
        (0.0, 0.0, 0.0),
        0.40,
        0.20,
        0.03,
        b_need=0.08,
        limits=False,
        auto_grab=True,
        grab_range=0.10,
    )
    # While pushing forward even inside the window (b=0.18), v matches stick_twist with zero braking
    tk = d.tick(0.05, (0.0, 0.6), 0, (0.18, 0.0, 0.0), 0.0)
    assert tk.v == pytest.approx(ap.stick_twist(0.0, 0.6, 0)[0], abs=1e-12)
    assert not d.holding and not tk.grab_now
    # Once user releases the stick and chair is still in window, grab_now fires
    d.v_meas = 0.0
    tk = d.tick(0.05, (0.0, 0.0), 0, (0.18, 0.0, 0.0), 0.0)
    assert d.holding and tk.grab_now


def test_drive_in_auto_grab_pulled_back_leaves_the_window_and_no_window_never_grabs():
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.40, 0.20, 0.03, b_need=0.08, limits=True, auto_grab=True)
    d.tick(0.05, (0.0, 0.5), 0, (0.20, 0.0, 0.0), 0.0)
    assert d.holding
    d.v_meas = 0.0
    tk = d.tick(0.05, (0.0, -1.0), 0, (0.20, 0.0, 0.0), 0.0)
    assert not d.holding and tk.v < 0.0 and not tk.grab_now
    # contact before the grab reaches: no window
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.06, 0.20, 0.03, b_need=0.08, limits=False, auto_grab=True)
    lo, hi = d.grab_window()
    assert lo > hi
    rows = drive(d, lambda t: (0.0, 1.0), 3.0, profile=0)
    assert not any(r[4].grab_now for r in rows)


def test_ride_check_finds_where_the_held_arm_meets_the_fridge():
    def clearance(q, b):
        return 0.10 - b, "the gripper vs the shelf"

    c = ap.ride_check(np.zeros(7), 0.4, clearance, 0.02)
    assert c.ok and c.b_max == pytest.approx(0.08) and "the shelf" in c.why
    assert c.min_clear == pytest.approx(0.02)
    c = ap.ride_check(np.zeros(7), 0.05, clearance, 0.02)  # clear all the way to the cap
    assert c.ok and c.b_max == pytest.approx(0.05) and c.why == ""
    c = ap.ride_check(np.zeros(7), 0.4, lambda q, b: (0.01, "the door"), 0.02)
    assert not c.ok and c.b_max == 0.0 and "already" in c.why


def drive_mib(d, stick, seconds, mib, profile=0, last_tick=None):
    """ChairDrive on test_chair_fence's MIB model (LOW: 0.5 m/s^2 up and down, 0.3 s wheel lag,
    the 300 ms twist timeout, 4.6 mm hall-step odometry arriving late): a twist every 50 ms, none
    after `last_tick` (the node died). Rows of (t, x, v_cmd, tick)."""
    from test_chair_fence import DT

    rows, tick = [], 0
    while mib.t < seconds:
        if round(mib.t / DT) % round(cf.TWIST_PERIOD_S / DT) == 0 and (
            last_tick is None or tick <= last_tick
        ):
            x, at = mib.odom
            tk = d.tick(cf.TWIST_PERIOD_S, stick(mib.t), profile, (x, 0.0, 0.0), mib.t - at)
            mib.twist(tk.v)
            rows.append((mib.t, mib.x, tk.v, tk))
            tick += 1
        mib.step()
    return rows


@pytest.mark.parametrize("b_ready", [0.05, 0.128, 0.30])
@pytest.mark.parametrize("profile", [0, 2])
def test_drive_in_never_overshoots_the_pre_grasp_distance_on_the_mib(b_ready, profile):
    # chair 12-08: the chair drove 21 cm against a 15 cm limit. On the MIB's LOW response (0.5
    # m/s^2, 0.3 s wheel lag, twist timeout) at full stick: never more than 2 cm past the
    # pre-grasp distance (in the model: not past it at all), whenever the node's twists stop, and
    # with it alive it closes in to "Grab ready" and stays there
    from test_chair_fence import Mib

    worst = -math.inf
    for last in [*range(0, 80, 3), None]:
        d = ap.ChairDrive((0.0, 0.0, 0.0), math.inf, b_ready, P.grab_ready)
        rows = drive_mib(d, lambda t: (0.0, 1.0), 8.0, Mib(), profile, last)
        worst = max(worst, max(r[1] for r in rows) - b_ready)
    assert worst <= 0.0, f"{worst * 1000:.1f} mm past"
    assert worst > -P.grab_ready  # alive: within Grab ready's tolerance
    ready = [r[0] for r in rows if r[3].ready]
    assert ready and all(r[3].ready for r in rows if r[0] >= ready[0])
    assert max(abs(r[2]) for r in rows) <= ap.DRIVE_CAP_MPS + 1e-9


def test_drive_in_contact_fence_on_the_mib():
    # contact 6 cm ahead, the pre-grasp distance past it: stops MARGIN_COLLISION_M short of contact
    # (the grab reaching only from 8 cm: never ready)
    from test_chair_fence import Mib

    for last in [*range(0, 60, 3), None]:
        d = ap.ChairDrive((0.0, 0.0, 0.0), 0.06, 0.10, P.grab_ready, b_need=0.08)
        rows = drive_mib(d, lambda t: (0.0, 1.0), 6.0, Mib(), 2, last)
        assert max(r[1] for r in rows) <= 0.06 - cf.MARGIN_COLLISION_M + 1e-9
    assert rows[-1][3].at_fence and not any(r[3].ready for r in rows)


# ------------------------------------------------------------------ the drive-in ramp (twin 12-08)
# The twin, 12-08 (rammp-demo-evidence 2026-12-08-shelf-view-twin/22-chair-e84d68c): contact 34
# cm, stop 31 cm, the grab reaching from 12 cm, full stick (0.15 m/s). The clamp alone held 0.15 m/s
# until the twists in flight left no speed that fits, then cut to 0 at 23.4 cm; the twin's chair
# stopped at 25.6, short of Grab ready's 28, the fence latched: "Can't get closer", never ready.

# the chair: a first-order lag on the MIB's twist, its decel capped, behind a dead time (the MIB's
# pipeline and the wheels' lag), the MIB's 300 ms twist timeout; odometry 20 ms old
BRIEF = {"tau": 0.25, "dead": 0.37, "decel": 0.4, "accel": 0.5}  # slower than chair_fence's model
TWIN = {"tau": 0.05, "dead": 0.10, "decel": 0.5, "accel": 0.5}  # quicker: braked 0.14 m/s in 2 cm
PLANT_DT = 0.002


def drive_plant(d, stick, seconds, plant, odom_lag=0.02, last_tick=None, stale=None):
    """ChairDrive on a first-order chair (`plant`), a twist every 50 ms, none after `last_tick`;
    odometry odom_lag s old, frozen over `stale` (t0, t1). Returns (rows of (t, x, v, tick),
    where the chair came to rest, the time it came to rest)."""
    t, x, v, k, tick = 0.0, 0.0, 0.0, 0, 0
    past, sent, rows, frozen = [(0.0, 0.0)], [], [], None
    per_tick = round(cf.TWIST_PERIOD_S / PLANT_DT)
    while t < seconds:
        if k % per_tick == 0 and (last_tick is None or tick <= last_tick):
            xo = next(xs for ts, xs in reversed(past) if ts <= t - odom_lag + 1e-9) if t else 0.0
            age = odom_lag
            if stale and stale[0] <= t < stale[1]:
                frozen = frozen or (xo, t - odom_lag)
                xo, age = frozen[0], t - frozen[1]
            tk = d.tick(cf.TWIST_PERIOD_S, stick(t), 0, (xo, 0.0, 0.0), age)
            sent.append((t, tk.v))
            rows.append((t, x, v, tk))
            tick += 1
        # the MIB's target: the last twist `dead` s ago, 0 once it is TWIST_TIMEOUT_S old
        u = next(
            (c if t - plant["dead"] - ts < cf.TWIST_TIMEOUT_S else 0.0
             for ts, c in reversed(sent) if ts <= t - plant["dead"]),
            0.0,
        )  # fmt: skip
        a = (u - v) / plant["tau"]
        cap = plant["decel"] if abs(u) < abs(v) else plant["accel"]
        v += max(-cap, min(cap, a)) * PLANT_DT
        x += v * PLANT_DT
        t += PLANT_DT
        k += 1
        past.append((t, x))
        if len(past) > 400:
            del past[:200]
    t_rest = max((r[0] for r in rows if abs(r[2]) >= 2e-3), default=0.0)
    return rows, x, t_rest


def fence_of(b_stop, b_ready):
    return min(b_ready - ap.READY_MARGIN_M, b_stop - cf.MARGIN_COLLISION_M)


@pytest.mark.parametrize("plant", [BRIEF, TWIN], ids=["brief", "twin"])
@pytest.mark.parametrize("b_stop", [0.34, math.inf], ids=["contact34", "nocontact"])
def test_drive_in_eases_into_its_stop_and_offers_grab(plant, b_stop):
    # one push from rest at full stick: at rest within about a centimetre of the nearer fence, never
    # past it, Grab ready (the twin: 5 cm short, never ready)
    d = ap.ChairDrive((0.0, 0.0, 0.0), b_stop, 0.31, P.grab_ready, b_need=0.12)
    rows, x, t_rest = drive_plant(d, lambda t: (0.0, 1.0), 8.0, plant)
    fence = fence_of(b_stop, 0.31)
    assert max(r[1] for r in rows) <= fence + 1e-3  # odometry's 20 ms: under a millimetre
    assert fence - x < 0.012, f"{(fence - x) * 1000:.1f} mm short"
    assert t_rest < 6.0
    last = rows[-1][3]
    assert last.ready and not last.at_fence and last.v == 0.0
    # the command comes down under the clamp: no step from cruise to 0
    cmds = [r[3].v for r in rows]
    top = cmds.index(max(cmds))
    falls = [a - b for a, b in zip(cmds[top:], cmds[top + 1 :], strict=False)]
    assert max(falls) < 0.02  # before: 0.066 (BRIEF), 0.044 (TWIN)


def test_drive_in_contact_before_the_grab_reaches_is_never_ready():
    # contact at 10 cm (fence 7 cm), the grab reaching only from 20 cm: stops at the fence, never
    # ready; held, then let go: the fence message, never "push to drive closer"
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.10, 0.31, P.grab_ready, b_need=0.20)
    rows, x, _ = drive_plant(d, lambda t: (0.0, 1.0) if t < 5.0 else None, 8.0, BRIEF)
    assert max(r[1] for r in rows) <= fence_of(0.10, 0.31) + 1e-3
    assert not any(r[3].ready for r in rows)
    held = [r[3] for r in rows if 4.0 < r[0] < 5.0]
    let_go = [r[3] for r in rows if r[0] > 5.5]
    assert all(tk.at_fence and tk.v == 0.0 for tk in held + let_go)


def test_drive_in_let_go_at_a_fence_stays_ready_and_a_new_push_creeps_on():
    # stopped at the contact fence 6 cm in (the grab reaching from 2 cm): ready held and let go;
    # pushed again it may creep on, each twist still safe as the last, and is ready again
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.34, 0.31, P.grab_ready, b_need=0.12)

    def stick(t):
        return (0.0, 1.0) if t < 6.0 or 7.0 <= t < 10.0 else None

    rows, x, _ = drive_plant(d, stick, 12.0, TWIN)
    for lo, hi in ((5.5, 6.0), (6.5, 7.0), (11.5, 12.0)):
        assert all(r[3].ready for r in rows if lo < r[0] < hi), (lo, hi)
    assert max(r[1] for r in rows) <= fence_of(0.34, 0.31) + 1e-3


@pytest.mark.parametrize("b_stop, b_ready", [(0.34, 0.31), (math.inf, 0.31), (0.10, 0.31)])
def test_drive_in_node_dies_at_the_worst_tick_with_stale_odometry(b_stop, b_ready):
    # the node's last twist at every tick, alone or after odometry froze for the loop's stale
    # limit: the chair may overrun its fence by less than the fence's margin (never past contact
    # or the pre-grasp distance). On BRIEF, slower than chair_fence's model: the ramp's lead
    # covers it
    fence = fence_of(b_stop, b_ready)
    hard = min(b_stop, b_ready)
    worst = -math.inf
    for last in range(10, 110, 2):
        d = ap.ChairDrive((0.0, 0.0, 0.0), b_stop, b_ready, P.grab_ready, b_need=0.0)
        _, x, _ = drive_plant(d, lambda t: (0.0, 1.0), 8.0, BRIEF, last_tick=last)
        worst = max(worst, x)
        t1 = last * cf.TWIST_PERIOD_S
        d = ap.ChairDrive((0.0, 0.0, 0.0), b_stop, b_ready, P.grab_ready, b_need=0.0)
        _, x, _ = drive_plant(
            d, lambda t: (0.0, 1.0), 8.0, BRIEF, last_tick=last, stale=(t1 - 0.24, t1 + 0.1)
        )
        worst = max(worst, x)
    assert worst < hard, f"{(worst - hard) * 1000:.1f} mm past {hard}"
    assert worst - fence < hard - fence


def test_unfold_follower_hall_sensor_low_speed_steps_and_smooth_stop():
    """Hall-sensor quantized steps (1.5 cm pulses at 0.04 m/s) produce smooth, bounded joint
    velocities that finish unfolding over the first 75% of a 47 cm drive, hold cleanly at rest,
    and rewind smoothly on reverse."""
    q0 = np.array([0.4, -2.0, 3.1, -2.2, 0.0, -1.1, 1.3])
    q1 = np.array([0.9, -1.1, 2.5, -1.5, -0.4, -0.5, 1.6])
    q_path = np.linspace(q0, q1, 30)
    b_goal = 0.47
    b_unfold = ap.UNFOLD_FRAC * b_goal  # 35.25 cm (first 75%)
    uf = ap.UnfoldFollower(q_path, b_unfold, (0.0, 0.0, 0.0))

    dt = 0.02
    q_sim = q0.copy()
    b_true = 0.0
    max_qd = 0.0
    max_qdd = 0.0
    prev_qd = np.zeros(7)

    # Phase 1: drive forward 47 cm at low speed (0.04 m/s) with coarse 1.5 cm Hall quantization
    for _ in range(int(13.0 / dt)):
        v_cmd = 0.04 if b_true < b_goal else 0.0
        b_true += v_cmd * dt
        b_hall = math.floor(b_true / 0.015) * 0.015
        tk = uf.tick(dt, (b_hall, 0.0, 0.0), v_cmd, q_sim)
        assert tk.why == ""
        max_qd = max(max_qd, float(np.max(np.abs(tk.qd))))
        max_qdd = max(max_qdd, float(np.max(np.abs(tk.qd - prev_qd))) / dt)
        prev_qd = tk.qd.copy()
        q_sim = q_sim + tk.qd * dt

    assert uf.u >= 0.99
    assert float(np.max(np.abs(q_sim - q1))) < 0.02
    assert max_qd <= ap.UNFOLD_JOINT_VEL_RAD_S + 1e-6
    # Hall pulses must never spike joint acceleration wildly past the slew cap
    assert max_qdd <= ap.UNFOLD_JOINT_ACC_RAD_S2 * 2.5

    # Phase 2: sit still at b_goal -> zero velocity output
    for _ in range(20):
        tk = uf.tick(dt, (b_hall, 0.0, 0.0), 0.0, q_sim)
        q_sim = q_sim + tk.qd * dt
    assert float(np.max(np.abs(tk.qd))) < 1e-3

    # Phase 3: reverse back to 0 -> arm rewinds smoothly back to stowed q0
    for _ in range(int(8.0 / dt)):
        v_cmd = -0.08 if b_true > 0.0 else 0.0
        b_true = max(0.0, b_true + v_cmd * dt)
        b_hall = math.floor(b_true / 0.015) * 0.015
        tk = uf.tick(dt, (b_hall, 0.0, 0.0), v_cmd, q_sim)
        assert tk.why == ""
        q_sim = q_sim + tk.qd * dt
    assert uf.u <= 0.02
    assert float(np.max(np.abs(q_sim - q0))) < 0.04


def test_unfold_follower_brisk_chair_drive_with_driver_lag_never_trips_tracking():
    """Replays the 2026-12-11 snorlax can drive-in (chair at 0.39 m/s over a 19 cm unfold span
    with 140 ms joint_velocity driver lag): capped reference velocity + 20% P-gain headroom keeps
    joint speed <= UNFOLD_JOINT_VEL_RAD_S and tracking error well below UNFOLD_STOP_ERR_RAD."""
    q0 = np.array([0.5257, -1.9629, -2.7810, -2.1771, -0.3172, -1.3061, 1.8762])
    q1 = np.array([0.5255, -0.3979, -3.5286, -1.9963, 0.0372, 0.3357, 1.3223])
    q_path = np.linspace(q0, q1, 60)
    uf = ap.UnfoldFollower(q_path, 0.19, (0.0, 0.0, 0.0))

    dt = 0.02
    lag_steps = 7  # 140 ms driver command-to-encoder lag
    qd_pipe = [np.zeros(7) for _ in range(lag_steps)]
    q_sim = q0.copy()
    b_true = 0.0
    max_qd = 0.0

    for _ in range(int(6.0 / dt)):
        v_cmd = 0.20 if b_true < 0.25 else 0.0
        v_real = 0.39 if b_true < 0.25 else 0.0
        b_true = min(0.28, b_true + v_real * dt)
        tk = uf.tick(dt, (b_true, 0.0, 0.0), v_cmd, q_sim)
        assert tk.why == "", f"unexpected unfold stop: {tk.why}"
        max_qd = max(max_qd, float(np.max(np.abs(tk.qd))))
        qd_pipe.append(tk.qd.copy())
        q_sim = q_sim + qd_pipe.pop(0) * dt

    assert max_qd <= ap.UNFOLD_JOINT_VEL_RAD_S + 1e-6
    assert uf.u >= 0.98
    assert float(np.max(np.abs(q_sim - q1))) < 0.03


def test_unfold_follower_heading_jitter_vs_real_veering():
    """Small Hall-sensor yaw jitter with no lateral drift is ignored; sustained heading veering
    with lateral drift stops the stream with zero velocity."""
    q_path = np.linspace(np.zeros(7), np.full(7, 0.6), 20)
    uf = ap.UnfoldFollower(q_path, 0.35, (0.0, 0.0, 0.0), max_yaw_deg=15.0)
    q_sim = np.zeros(7)
    dt = 0.02

    # ±4 deg Hall yaw oscillation with 0 lateral drift: never trips
    for k in range(50):
        yaw = math.radians(4.0 if k % 2 == 0 else -4.0)
        tk = uf.tick(dt, (0.004 * k, 0.0, yaw), 0.10, q_sim)
        assert tk.why == ""
        q_sim = q_sim + tk.qd * dt

    # Sustained 18 deg heading drift + 12 cm lateral shift: stops cleanly with zero qd
    stopped_tk = None
    for k in range(80):
        tk = uf.tick(dt, (0.20 + 0.002 * k, 0.12, math.radians(18.0)), 0.10, q_sim)
        q_sim = q_sim + tk.qd * dt
        if tk.why:
            stopped_tk = tk
            break
    assert stopped_tk is not None
    assert "heading drifted" in stopped_tk.why
    assert float(np.max(np.abs(stopped_tk.qd))) == 0.0


def test_coupled_unfold_check_checks_lag_band_and_final_25_percent():
    """coupled_unfold_check verifies (u ± lag_band) on [0, b_unfold] and u=1 on [b_unfold, b]."""
    q_path = np.linspace(np.zeros(7), np.ones(7), 21)

    # Clear everywhere
    ok = ap.coupled_unfold_check(q_path, 0.50, 0.375, lambda q, b: (0.08, "wall"), 0.02)
    assert ok.ok and ok.b_max == pytest.approx(0.50) and ok.why == ""

    # Collision inside the lag band during unfold (u=0.6 at b=0.20)
    bad_mid = ap.coupled_unfold_check(
        q_path,
        0.50,
        0.375,
        lambda q, b: (0.005, "door") if (b >= 0.19 and q[0] >= 0.58) else (0.10, "door"),
        0.02,
    )
    assert bad_mid.ok and bad_mid.b_max < 0.25 and "door" in bad_mid.why

    # Collision during final 25% glide while unfolded (u=1.0 at b=0.44)
    bad_end = ap.coupled_unfold_check(
        q_path,
        0.50,
        0.375,
        lambda q, b: (0.005, "shelf") if (b >= 0.44 and q[0] >= 0.99) else (0.10, "shelf"),
        0.02,
    )
    assert bad_end.ok and bad_end.b_max < 0.45 and "shelf" in bad_end.why
