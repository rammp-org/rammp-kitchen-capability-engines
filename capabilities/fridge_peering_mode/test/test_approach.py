"""approach.py offline: the line, the chair's room, the corridor check and the follower in a closed
loop with a kinematic arm and a lagging chair. From the repo root:

uv run --no-project --with numpy --with scipy --with pytest python3 -m pytest -q \
    capabilities/fridge_peering_mode/test/test_approach.py
"""

import math

import numpy as np
import pytest
from fridge_peering_mode import approach as ap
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


def test_line_runs_along_the_chair_to_the_pre_grasp():
    line, why = ap.make_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    assert why == ""
    np.testing.assert_allclose(line.u, (1, 0, 0))
    end = line.at(line.s_end)
    assert end[0] == pytest.approx(0.835 + 0.2 - P.pregrasp)
    assert end[1] == pytest.approx(0.05) and end[2] == pytest.approx(0.17)
    # it starts no further than the hand-off reach (and no closer than start_out to the front)
    assert ap.reach(line.at(0.0)) <= P.reach_handoff
    assert line.depth0 <= -P.start_out + 1e-9
    assert 0.0 < line.s_clear < line.s_end
    assert line.depth0 + line.s_clear * line.dn == pytest.approx(-P.clear)


def test_line_refused_when_the_chair_is_turned():
    yaw = math.radians(25)
    line, why = ap.make_line(item(), front(), R_TOOL, (math.cos(yaw), math.sin(yaw), 0.0), P)
    assert line is None and "turned 25 deg" in why


def test_chair_room_at_the_measured_fridge():
    room, why = ap.chair_room(front(), CFG, (1.0, 0.0, 0.0), P)
    assert room == pytest.approx(P.base_max) and why == "approach_base_max_m"
    room, why = ap.chair_room(front(), CFG, (1.0, 0.0, 0.0), ap.ApproachParams(base_max=0.6))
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
    line, _ = ap.make_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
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
    line, _ = ap.make_line(item(depth=0.3), front(), R_TOOL, (1.0, 0.0, 0.0), P)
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
    line, _ = ap.make_line(item(depth=0.25), front(), R_TOOL, (1.0, 0.0, 0.0), P)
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
    line, _ = ap.make_line(item(depth=0.25), front(), R_TOOL, (1.0, 0.0, 0.0), P)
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
    line, _ = ap.make_line(item(depth=0.3), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line, b_max=0.1), Rig(line)
    f.s_max = min(line.s_end, 0.1 + 0.2)
    ticks = run(f, rig, 1.0, 30.0)
    assert rig.x <= 0.1 + 0.01
    assert max(t.a for t in ticks) <= P.reach_max + 0.002
    assert not ticks[-1].ready  # out of reach: no Grab


def test_tracking_error_and_force_stop():
    line, _ = ap.make_line(item(), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    f, rig = follower(line), Rig(line)
    t = f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p + [0, 0.05, 0], rig.R, (0, 0, 0))
    assert "off the line" in t.why and t.base == 0.0
    f = follower(line)
    f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p, rig.R, (0, 0, 0))
    t = f.tick(0.01, 0.0, (0, 0, 0), 0.0, rig.p, rig.R, (0, 0, 20.0))
    assert "force" in t.why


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


def test_chair_trim_drives_only_when_the_grab_is_too_far():
    # the grab reaches the item with the chair between 6 and 14 cm forward
    def window(b):
        return 0.06 - 1e-9 <= b <= 0.14 + 1e-9, "too far" if b < 0.06 else "too near"

    need, most, why = ap.chair_trim(window, 0.4, P)
    assert need == pytest.approx(0.06) and most == pytest.approx(0.06 + P.trim_margin)
    # already in reach: the chair stays
    assert ap.chair_trim(lambda b: (True, ""), 0.4, P)[:2] == (0.0, 0.0)
    # a narrow window: never past where it still reaches
    need, most, _ = ap.chair_trim(lambda b: (0.05 <= b <= 0.06 + 1e-9, ""), 0.4, P)
    assert most == pytest.approx(0.06)
    # out of reach within the chair's room (or approach_base_max_m): refused, with the reason
    need, most, why = ap.chair_trim(lambda b: (b >= 0.3, "1.30 m from the arm"), 0.4, P)
    assert need is None and "1.30 m" in why
    need, _, why = ap.chair_trim(window, 0.4, ap.ApproachParams(base_enabled=False))
    assert need is None and "may not follow" in why


def test_at_the_lines_end_the_chair_closes_in_with_the_tool_still_in_the_room():
    line, _ = ap.make_line(item(depth=0.15), front(), R_TOOL, (1.0, 0.0, 0.0), P)
    s_max = 0.08  # the corridor's: the arm alone gets the tool this far
    f = ap.Follower(line, T_BASE_S, (0.0, 0.0, 0.0), P, s_max=s_max, b_max=0.1, b_need=0.06)
    rig = Rig(line)
    ticks = run(f, rig, 1.0, 30.0, until=lambda t: t.ready)
    assert ticks[-1].ready and 0.055 <= rig.x <= 0.1 + 0.005
    assert off_line(line, rig) < 0.01
    # the tool never went past the corridor's end in the room
    P0 = T_BASE_S[:3, :3] @ line.p0 + T_BASE_S[:3, 3]
    assert (rig.tool_in_room() - P0) @ line.u <= s_max + 0.005


def test_retreat_after_the_grab_backs_out_then_the_chair_goes_home():
    f0 = front()
    line, _ = ap.make_line(item(depth=0.2), f0, R_TOOL, (1.0, 0.0, 0.0), P)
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
