"""Approach and retreat (docs/shelf_view.md, "Approach and retreat"): the joystick moves the gripper
along one straight line to the selected item and back, and the chair follows when the arm runs out
of reach. Pure (numpy and scipy only): base_follow.py runs it (the line as the joints corridor()
checked, the drive-in by ChairDrive).

The line. Fixed in the room (odom) once the arm is at its start and still. It runs along the
CHAIR'S forward axis (level), through the item's grasp point, so the chair driving straight moves
the arm along the line and never across it: every arm-frame tool position the approach can need is
on the one line in arm_mount (S) where it started, and the corridor check (corridor()) needs one IK
per point. It starts where the tool is approach_start_out_m in front of the held front (sooner when
that is past approach_reach_handoff_m) and ends at the pre-grasp, approach_pregrasp_m in front of
the item's face. The tool's orientation is held fixed in the room: the camera level, looking along
the line.

    s  the tool's progress along the line in the room (0 at the start, s_end at the pre-grasp)
    b  the chair's progress along its forward axis since the line was fixed (odom)
    a  = s - b: where the tool is along the line in arm_mount (what the arm has to reach)

The allocation (Follower.tick), each 10 ms tick, from the stick's y (forward = toward the item):

    forward  the arm alone while the tool is under the hand-off reach (its level distance from the
             arm's base axis, approach_reach_handoff_m); in the last approach_blend_m before it the
             chair starts, and from the hand-off on the tool goes only as fast as the chair carries
             it (the arm holds in arm_mount). Once the chair has used its room (chair_room(): the
             chair's footprint kept approach_chair_margin_m off the cabinet and the open door, at
             most approach_base_max_m), the arm alone again, up to approach_reach_max_m.
    back     the arm alone until the tool is approach_clear_m out of the front; then the chair
             reverses (the arm holds) until it is back where it started; then the arm alone again,
             to the line's start.
    still    the stick under its dead zone, or pushed more sideways than forward: both stop
             (accelerations limited); held sideways approach_exit_hold_s it is an exit (SideHold).

The tool's reference is the line point at s in arm_mount NOW (the chair's pose from BaseEstimate,
odometry smoothed as fridge's base_close does it). The twist sent is its feed-forward (the line's
speed, minus the chair's speed seen from the arm) plus a P term on the measured error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from . import chair_fence as cf
from . import items as itm
from .obstacles import door_boxes, front_axes

# phases (the Screen's and progress()'s)
APPROACHING, RETREATING = "approaching", "retreating"

# The chair's outline in arm_mount (x forward, y left, z up; boxes x0, x1, y0, y1, z0, z1), gen_1_5:
# capabilities/fridge/fridge/base_close.py CHAIR_BOXES (the twin's casters, footrest, legs, lap and
# armrest). A parameter: per robot.
CHAIR_BOXES_GEN_1_5 = (
    (-0.97, 0.09, -0.64, 0.06, -0.51, 1.10),
    (0.09, 0.27, -0.64, -0.04, -0.51, -0.33),
    (0.09, 0.27, -0.64, -0.17, -0.52, 0.41),
)

# the loop's fixed numbers (as fridge's base_close and grab_container's stream.py)
KP, KR = 3.0, 2.0  # 1/s: P gains on the tool's position and orientation error
V_CAP, W_CAP = 0.15, 0.3  # m/s, rad/s: the twist's caps
LEAD_M = 0.02  # the reference never runs further than this ahead of the measured tool
MOVED_M = 0.005  # the chair has started once odometry shows this since its command started
# s: BaseEstimate's pull onto odometry and the chair's lag (base_close's, but its heading is pulled
# 5x faster: a heading 1.5 s late puts the gripper ~3 cm off the line 1.2 m ahead of base_link)
TAU_POS, TAU_YAW, TAU_PLANT = 0.25, 0.3, 0.25
STILL_MPS = 0.005
STALL_S = 0.2  # the reference held at its lead limit this long, the tool not following: blocked


@dataclass(frozen=True)
class ApproachParams:
    speed: float = 0.10  # m/s along the line at full stick
    accel: float = 0.3  # m/s^2
    deadzone: float = 0.15  # |y| under this: no motion (after the HMI's own 0.10)
    start_out: float = 0.15  # the line starts with the tool this far in front of the front
    pregrasp: float = 0.10  # ... and ends this far in front of the item's face
    height_offset: float = 0.0  # the line this far above the item's centre
    grab_ready: float = 0.03  # Grab is offered within this of the line's end, the chair still
    clear: float = 0.08  # the tool this far out of the front: the chair may reverse
    reach_handoff: float = (
        0.60  # the tool's level distance from the arm's base axis: chair takes over
    )
    reach_max: float = 0.68  # the arm never reaches further than this
    blend: float = 0.05  # the chair starts this far before the hand-off
    base_enabled: bool = True
    auto_grab: bool = True  # the drive-in grabs by itself in the grab's window (one Grab press)
    grab_range: float = 0.08  # m, the window's depth (ChairDrive.grab_window)
    # the drive-in's cap, slow-down and fences (False: the stick drives the chair as in normal
    # operation, the user stops it; snorlax 12-08 night, Alex: the limits spoil the drive)
    drive_limits: bool = False
    base_speed: float = 0.15  # m/s, the chair's at most (chair_fence caps it near a fence)
    base_accel: float = 0.08  # m/s^2, its commanded ramp
    base_max: float = 1.20  # m, the chair never drives further than this from where it started
    trim_margin: float = 0.03  # m, the chair this far past where the grab first reaches the item
    base_home_tol: float = 0.01  # m: the chair is back where it started
    chair_margin: float = 0.08
    chair_boxes: tuple = CHAIR_BOXES_GEN_1_5
    max_yaw_deg: float = 15.0  # the chair's forward axis at most this far off the front's normal
    track_stop: float = 0.03  # m: the tool this far off its reference stops everything
    force_stop: float = 12.0  # N: the tool's force this far off its value at the start
    exit_fire: float = 0.5  # sideways past this ...
    exit_hold_s: float = 1.5  # ... this long: exit
    exit_speed: float = 0.05  # m/s: the automatic retreat after an exit

    def problems(self) -> list[str]:
        out = []
        for name in (
            "speed",
            "accel",
            "deadzone",
            "pregrasp",
            "grab_ready",
            "clear",
            "base_speed",
            "base_accel",
            "track_stop",
            "force_stop",
            "exit_hold_s",
            "exit_speed",
        ):
            if not getattr(self, name) > 0.0:
                out.append(f"approach {name} must be > 0, got {getattr(self, name)}")
        if not 0.0 < self.speed <= 0.25:
            out.append(f"approach_speed_mps must be in (0, 0.25], got {self.speed}")
        if not 0.0 < self.base_speed <= 0.15:
            out.append(f"approach_base_speed_mps must be in (0, 0.15], got {self.base_speed}")
        if not 0.0 <= self.base_max <= 1.5:
            out.append(f"approach_base_max_m must be in [0, 1.5], got {self.base_max}")
        if not 0.0 <= self.trim_margin <= 0.1:
            out.append(f"approach_trim_margin_m must be in [0, 0.1], got {self.trim_margin}")
        if not 0.3 <= self.reach_handoff < self.reach_max <= 0.85:
            out.append("approach reach: 0.3 <= reach_handoff_m < reach_max_m <= 0.85")
        if not 0.0 <= self.blend < self.reach_handoff:
            out.append("approach_blend_m must be in [0, reach_handoff_m)")
        if not 0.0 < self.deadzone < self.exit_fire <= 1.0:
            out.append("approach: 0 < deadzone < exit_fire <= 1")
        if not self.chair_boxes or any(len(b) != 6 for b in self.chair_boxes):
            out.append("approach_chair_boxes_m: 6 numbers per box (x0, x1, y0, y1, z0, z1)")
        return out


def chair_boxes(flat) -> tuple:
    """A flat list of 6 numbers per box (the parameter) -> boxes."""
    v = [float(x) for x in flat]
    return tuple(tuple(v[k : k + 6]) for k in range(0, len(v) - len(v) % 6, 6))


# ------------------------------------------------------------------ the line


@dataclass(frozen=True)
class Line:
    """The line in arm_mount where it was made: tool position p0 + s * u, s in [0, s_end]."""

    p0: np.ndarray
    u: np.ndarray  # unit, level: the chair's forward axis
    quat: np.ndarray  # the tool's orientation (xyzw), held
    s_end: float  # the pre-grasp
    s_clear: float  # the tool approach_clear_m out of the front
    depth0: float  # the tool's depth (along n, + = inside the front) at s = 0
    dn: float  # depth per metre along the line (u . n)

    def at(self, s) -> np.ndarray:
        return self.p0 + float(s) * self.u


def reach(p) -> float:
    """The tool's level distance from the arm's base axis (arm_mount's z)."""
    return float(math.hypot(float(p[0]), float(p[1])))


def forward_in(R_S_base) -> np.ndarray:
    """The chair's forward axis (base_link x), level, in arm_mount."""
    f = np.asarray(R_S_base, dtype=float)[:, 0].copy()
    f[2] = 0.0
    n = np.linalg.norm(f)
    if n < 1e-6:
        raise ValueError("base_link's x is vertical in arm_mount")
    return f / n


def chair_yaw_ok(front, forward, p: ApproachParams) -> str:
    """'' when the chair's forward axis is within max_yaw_deg of the front's normal, else why."""
    n, _, _ = front_axes(front)
    dn = float(np.asarray(forward, dtype=float) @ n)
    yaw = math.degrees(math.acos(max(-1.0, min(1.0, dn))))
    if yaw > p.max_yaw_deg:
        return (
            f"the chair is turned {yaw:.0f} deg from the fridge's front (at most "
            f"{p.max_yaw_deg:g}): line it up square to the fridge"
        )
    return ""


def intermediate_line(p_tool, R_tool, target, front, p: ApproachParams):
    """(Line, '') from the tool where it is (the look-at) straight toward `target` (the grasp
    point), its orientation held, ending with the tool approach_start_out_m in front of the front
    and no further than approach_reach_handoff_m from the arm's base axis (room for the chair to
    close in), or (None, why not)."""
    p_tool = np.asarray(p_tool, dtype=float)
    d = np.asarray(target, dtype=float) - p_tool
    if np.linalg.norm(d) < 1e-6:
        return None, "the tool is at the item"
    u = d / np.linalg.norm(d)
    n, _, _ = front_axes(front)
    dn = float(u @ n)
    depth0 = float(itm.to_front(front, p_tool)[0])
    if dn <= 0.05:
        return None, "the item is not ahead of the gripper"
    t_out = (-p.start_out - depth0) / dn
    t_reach = _t_at_reach(p_tool, u, p.reach_handoff, 0.0, max(t_out, 0.0))
    t_end = min(t_out, t_reach if t_reach is not None else 0.0, float(np.linalg.norm(d)))
    if t_end < 0.0:
        t_end = 0.0  # already there: the chair does the rest
    line = Line(
        p0=p_tool,
        u=u,
        quat=Rotation.from_matrix(np.asarray(R_tool, dtype=float)).as_quat(),
        s_end=float(t_end),
        s_clear=0.0,  # the whole line is outside the front: the chair may always reverse
        depth0=depth0,
        dn=dn,
    )
    return line, ""


def back_line(p_tool, R_tool, front, forward, p: ApproachParams) -> Line:
    """The retreat's line: from where the tool is (its end) back along the chair's forward axis to
    approach_start_out_m in front of the front (at least 5 cm), the tool's orientation held."""
    n, _, _ = front_axes(front)
    u = np.asarray(forward, dtype=float)
    dn = float(u @ n)
    depth = float(itm.to_front(front, p_tool)[0])
    length = max((depth + p.start_out) / dn, 0.05)
    depth0 = depth - length * dn
    return Line(
        p0=np.asarray(p_tool, dtype=float) - length * u,
        u=u,
        quat=Rotation.from_matrix(np.asarray(R_tool, dtype=float)).as_quat(),
        s_end=float(length),
        s_clear=float(min(length, max(0.0, (-p.clear - depth0) / dn))),
        depth0=depth0,
        dn=dn,
    )


def _t_at_reach(origin, u, r_max, t_lo, t_hi):
    """The largest t in [t_lo, t_hi] with reach(origin + t u) <= r_max (reach grows with t on
    the way into the fridge), or None."""
    lo, hi = t_lo, t_hi
    if reach(origin + lo * u) > r_max:
        return None
    if reach(origin + hi * u) <= r_max:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if reach(origin + mid * u) <= r_max else (lo, mid)
    return lo


# ------------------------------------------------------------------ the chair's room


def _rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _overlap(P, Q) -> bool:
    """Two convex polygons (k x 2) overlap (separating axis test)."""
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-e[1], e[0]])
            a, b = P @ axis, Q @ axis
            if a.max() <= b.min() or b.max() <= a.min():
                return False
    return True


def fridge_footprints(front, cfg) -> list:
    """[(polygon (k x 2) in arm_mount xy, (z0, z1))]: the cabinet round the fridge body (its face
    frame forward to the body's back) and the open door, from obstacles.py's parameters."""
    n, a, up = front_axes(front)
    o = np.asarray(front["origin"], dtype=float)
    hw, hh = float(front["width"]) / 2.0, float(front["height"]) / 2.0
    out_a = hw + float(cfg["obstacle_cabinet_gap_m"]) + float(cfg["obstacle_cabinet_wall_m"])
    proud, depth = float(cfg["obstacle_cabinet_front_m"]), float(cfg["obstacle_body_depth_m"])
    corners = [
        o + n * dn_ + a * da
        for dn_, da in ((-proud, -out_a), (depth, -out_a), (depth, out_a), (-proud, out_a))
    ]
    cw = float(cfg["obstacle_cabinet_wall_m"])
    z = (o[2] - hh - cw, o[2] + hh + float(cfg["obstacle_cabinet_top_m"]) + cw)
    out = [(np.array([c[:2] for c in corners]), z)]
    for box in door_boxes(front, cfg):
        R = Rotation.from_euler("xyz", box["rpy_deg"], degrees=True).as_matrix()
        c, (dx, dy, dz) = np.asarray(box["position"]), box["dims"]
        pts = [
            c + R @ np.array([sx * dx, sy * dy, 0.0]) / 2.0
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        out.append((np.array([q[:2] for q in pts]), (c[2] - dz / 2.0, c[2] + dz / 2.0)))
    return out


def chair_clear(boxes, margin, forward, b, footprints) -> str:
    """'' when the chair, driven b along `forward` (arm_mount), keeps `margin` off every footprint;
    else what it would hit."""
    shift = np.asarray(forward, dtype=float)[:2] * float(b)
    names = ("the cabinet", "the open door")
    for x0, x1, y0, y1, z0, z1 in boxes:
        P = _rect(x0 - margin, x1 + margin, y0 - margin, y1 + margin) + shift
        for k, (Q, (q0, q1)) in enumerate(footprints):
            if z1 + margin > q0 and z0 - margin < q1 and _overlap(P, Q):
                return names[min(k, 1)]
    return ""


def chair_room(front, cfg, forward, p: ApproachParams, step=0.01):
    """(how far the chair may drive forward, what stops it): 0 when it already can't keep its
    margin; at most p.base_max."""
    fp = fridge_footprints(front, cfg)
    why = chair_clear(p.chair_boxes, p.chair_margin, forward, 0.0, fp)
    if why:
        return 0.0, f"the chair is already within {p.chair_margin * 100:.0f} cm of {why}"
    b = 0.0
    while b < p.base_max - 1e-9:
        nxt = min(b + step, p.base_max)
        why = chair_clear(p.chair_boxes, p.chair_margin, forward, nxt, fp)
        if why:
            return b, f"{why} ({p.chair_margin * 100:.0f} cm margin)"
        b = nxt
    return b, "approach_base_max_m"


# ------------------------------------------------------------------ the corridor


@dataclass
class Corridor:
    ok: bool
    why: str
    a_max: float  # the arm reaches along the line (from p0) at most this far (IK and reach_max)
    b_max: float  # the chair may drive this far: its room, at most what the line needs past the
    #   hand-off reach
    s_max: float  # so the tool can get this far along the line (<= s_end)
    min_clear: float = math.inf  # the smallest clearance found (m)
    where: str = ""  # where it was
    checked: int = 0  # (a, b) pairs checked
    joints: list = field(default_factory=list)  # corridor_back: (a, joints) in the order walked


def corridor(
    line: Line,
    b_room: float,
    p: ApproachParams,
    ik,
    clearance,
    min_clear: float,
    step: float = 0.02,
    b_max: float | None = None,
) -> Corridor:
    """Check every arm configuration the approach and the retreat can use, once, before anything
    streams. `ik(position, quat) -> joints or None` (seeded along the line, in order from p0);
    `clearance(joints, b) -> (metres, what)` with the fridge's boxes moved b toward the arm (the
    chair driven b). Every (a, b) with a the arm's part along the line, b the chair's, a + b within
    [0, s_end], is checked; the chair's room is cut to what the arm's reach leaves needed."""
    a_max, k = 0.0, 0
    joints = []
    a = 0.0
    while True:
        pt = line.at(a)
        if reach(pt) > p.reach_max:
            break
        q = ik(pt, line.quat)
        if q is None:
            break
        joints.append((a, q))
        a_max = a
        if a >= line.s_end - 1e-9:
            break
        a = min(a + step, line.s_end)
    if not joints:
        return Corridor(False, "the arm can't hold the tool at the line's start", 0.0, 0.0, 0.0)
    if b_max is None:
        # the chair takes over at the hand-off reach: it may be needed for all the line beyond it
        a_hand = max((a for a, _ in joints if reach(line.at(a)) <= p.reach_handoff), default=0.0)
        b_max = min(b_room, max(0.0, line.s_end - a_hand))
    b_max = b_max if p.base_enabled else 0.0
    best, where, k = _pairs(line, joints, b_max, clearance, step)
    s_max = min(line.s_end, a_max + b_max)
    ok = best >= min_clear
    why = "" if ok else f"{best * 100:.1f} cm from {where} (needs {min_clear * 100:.0f} cm)"
    return Corridor(ok, why, a_max, b_max, s_max, best, where, k, joints)


def _pairs(line, joints, b_max, clearance, step):
    """(least clearance, where, pairs checked) over every (a, b): a with joints, b in [0, b_max],
    a + b within the line."""
    best, where, k = math.inf, "", 0
    bs = list(np.arange(0.0, b_max + 1e-9, step))
    if bs and bs[-1] < b_max - 1e-9:
        bs.append(b_max)
    for a, q in joints:
        for b in bs:
            if a + b > line.s_end + step:
                continue
            k += 1
            c, what = clearance(q, b)
            if c < best:
                best, where = c, f"{what} at {a * 100:.0f} cm (arm) + {b * 100:.0f} cm (chair)"
    return best, where, k


def corridor_back(
    line0: Line,
    b_now: float,
    a_now: float,
    p: ApproachParams,
    ik,
    clearance,
    min_clear: float,
    step: float = 0.02,
) -> Corridor:
    """The retreat's check, after the grab: `line0` in arm_mount as it was with the chair where the
    approach started (the chair now b_now forward, the tool at line0.at(a_now), a_now + b_now =
    line0.s_end). IK walks back from a_now (ik seeded at the arm's joints) to the line's start;
    every (a, b) with b in [0, b_now] is checked as corridor() does. The tool holds the item: the
    sim checks the hand only."""
    joints, a = [], float(a_now)
    while True:
        q = ik(line0.at(a), line0.quat)
        if q is None:
            return Corridor(
                False, f"the arm can't back the tool out past {a * 100:.0f} cm", 0.0, 0.0, 0.0
            )
        joints.append((a, q))
        if a <= 1e-9:
            break
        a = max(a - step, 0.0)
    best, where, k = _pairs(line0, joints, b_now, clearance, step)
    ok = best >= min_clear
    why = "" if ok else f"{best * 100:.1f} cm from {where} (needs {min_clear * 100:.0f} cm)"
    return Corridor(ok, why, a_now, b_now, line0.s_end, best, where, k, joints)


def chair_window(ok_at, room: float, p: ApproachParams, step: float = 0.01):
    """(b_need, b_max, why): the grab's reach window along the chair's travel. `ok_at(b) -> (ok,
    why)` says whether the grab reaches the item with the chair b forward (shelf_grab.can_reach,
    its arm point moved). b_need: the least b in it (0: already in reach); b_max: the chair may
    drive no further than the last b in it (the near side: the grab needs room to fold), its room
    or approach_base_max_m. b_need None when no b up to there is in it (why: can_reach's)."""
    cap = min(room, p.base_max) if p.base_enabled else 0.0
    b, lo, hi, why = 0.0, None, None, ""
    while b <= cap + 1e-9:
        ok, w = ok_at(b)
        if ok:
            lo = b if lo is None else lo
            hi = b
        elif lo is not None:
            break
        else:
            why = w
        b += step
    if lo is None:
        return None, 0.0, why if p.base_enabled else f"{why} (the chair may not follow)"
    return lo, hi, ""


def fold_check(
    p_end, quat, forward, b_max: float, ik, clearance, min_clear: float, step: float = 0.02
) -> Corridor:
    """The chair phase's check: the tool held in the room at p_end (arm_mount, the chair where it
    starts) while the chair closes in up to b_max, so the arm folds back along -forward. IK (seeded
    at the intermediate's joints) every step of b, each against the fridge's boxes moved b toward
    the arm."""
    fwd = np.asarray(forward, dtype=float)
    best, where, k, b = math.inf, "", 0, 0.0
    while True:
        q = ik(np.asarray(p_end, dtype=float) - b * fwd, quat)
        if q is None:
            return Corridor(
                False,
                f"the arm can't fold back with the chair {b * 100:.0f} cm in",
                0.0,
                b,
                0.0,
                best,
                where,
                k,
            )
        k += 1
        c, what = clearance(q, b)
        if c < best:
            best, where = c, f"{what} with the chair {b * 100:.0f} cm in"
        if b >= b_max - 1e-9:
            break
        b = min(b + step, b_max)
    ok = best >= min_clear
    why = "" if ok else f"{best * 100:.1f} cm from {where} (needs {min_clear * 100:.0f} cm)"
    return Corridor(ok, why, 0.0, b_max, 0.0, best, where, k)


def ride_check(
    q, b_cap: float, clearance, min_clear: float, step: float = 0.01, checkpoint=lambda: None
) -> Corridor:
    """The drive-in's check (the arm rides with the chair, chair 12-08 decision B): the arm held at
    joints `q` while the chair drives up to b_cap, the fridge's boxes moved b toward the arm every
    `step`. b_max: the last b with `min_clear` (0 when even b = 0 has not); min_clear / where: the
    least clearance over [0, b_max] and where it was."""
    best, where, k, b, b_ok = math.inf, "", 0, 0.0, None
    stop = ""
    while True:
        checkpoint()
        c, what = clearance(q, b)
        k += 1
        if c < min_clear:
            stop = f"{what} {c * 100:.1f} cm with the chair {b * 100:.0f} cm in"
            break
        b_ok = b
        if c < best:
            best, where = c, f"{what} with the chair {b * 100:.0f} cm in"
        if b >= b_cap - 1e-9:
            break
        b = min(b + step, b_cap)
    if b_ok is None:
        return Corridor(False, f"already {stop}", 0.0, 0.0, 0.0, best, where, k)
    return Corridor(True, stop, 0.0, b_ok, 0.0, best, where, k)


UNFOLD_FRAC = 0.75  # finish unfolding over the first 75% of the drive-in (while in open space)
UNFOLD_MIN_SPAN_M = 0.12  # minimum chair travel span (m) mapped to full unfold
UNFOLD_LAG_BAND = 0.15  # safety band (±u) checked around nominal u(b) for filter lag/lead
UNFOLD_DRIVE_MAX_MPS = 0.12  # cap forward chair speed while unfolding so user can't outrun the arm
UNFOLD_JOINT_VEL_RAD_S = 0.45  # uniform joint speed ceiling during velocity-coupled unfold
UNFOLD_JOINT_ACC_RAD_S2 = 1.00  # smooth joint acceleration limit (shields arm from Hall pulses)
UNFOLD_REF_HEADROOM = 0.80  # cap reference phase rate below max_joint_vel so KP has catch-up margin
UNFOLD_KP = 3.0  # 1/s proportional tracking gain on joint error
UNFOLD_STOP_ERR_RAD = 0.21  # ~12 deg max tracking error before stopping stream (inside ±15% band)
UNFOLD_B_TAU_S = 0.14  # EMA time constant on Hall-sensor displacement b (s)
UNFOLD_V_WIN_S = 0.35  # sliding window (s) for Hall-sensor velocity estimate (avoids pulse spikes)
UNFOLD_V_TAU_S = 0.25  # EMA time constant on windowed velocity (s)
UNFOLD_YAW_TAU_S = 0.35  # EMA time constant on Hall-sensor heading delta (s)
UNFOLD_LAT_GUARD_M = 0.08  # lateral drift (m) required with yaw drift before heading stop


def _unfold_arc(q_path: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Parameterize unwrapped joint path `q_path` (N, 7) on u in [0, 1] by max-joint arc length."""
    q = np.asarray(q_path, dtype=float)
    if q.ndim != 2 or len(q) < 2:
        raise ValueError("unfold path needs at least 2 joint rows")
    # Unwrap sequentially so interpolation never jumps 2*pi across continuous joints.
    out = q.copy()
    for i in range(1, len(out)):
        dq = (out[i] - out[i - 1] + math.pi) % (2.0 * math.pi) - math.pi
        out[i] = out[i - 1] + dq
    steps = np.max(np.abs(np.diff(out, axis=0)), axis=1)
    s = np.r_[0.0, np.cumsum(steps)]
    total = float(s[-1])
    if total <= 1e-6:
        u = np.linspace(0.0, 1.0, len(out))
        return out, u, 1e-6
    keep = np.r_[True, steps > 1e-6]
    out = out[keep]
    s = s[keep]
    return out, s / float(s[-1]), float(s[-1])


def _sample_unfold(q_u: np.ndarray, u_grid: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray]:
    """(q, dq/du) along the piecewise-linear joint curve at u in [0, 1]."""
    u = min(max(float(u), 0.0), 1.0)
    idx = int(np.searchsorted(u_grid, u, side="right")) - 1
    idx = min(max(idx, 0), len(u_grid) - 2)
    du = float(u_grid[idx + 1] - u_grid[idx])
    if du <= 1e-9:
        return q_u[idx].copy(), np.zeros(q_u.shape[1], dtype=float)
    alpha = (u - float(u_grid[idx])) / du
    dq = q_u[idx + 1] - q_u[idx]
    return q_u[idx] + alpha * dq, dq / du


def coupled_unfold_check(
    q_path,
    b_goal: float,
    b_unfold: float,
    clearance,
    min_clear: float,
    lag_band: float = UNFOLD_LAG_BAND,
    step: float = 0.02,
    checkpoint=lambda: None,
) -> Corridor:
    """Collision-check the arm unfolding along `q_path` over b in [0, b_unfold] (including a
    `lag_band` safety envelope around u = b / b_unfold for filter lag/lead), and riding unfolded
    at q_path[-1] over b in [b_unfold, b_goal]. `clearance(q, b) -> (m, what)` checks the arm at
    joints `q` with the fridge shifted b toward the chair."""
    q_u, u_grid, _ = _unfold_arc(q_path)
    b_goal = max(float(b_goal), 0.0)
    b_unfold = max(float(b_unfold), 1e-3)
    best, where, k, b, b_ok = math.inf, "", 0, 0.0, None
    stop = ""
    while True:
        checkpoint()
        u_nom = min(max(b / b_unfold, 0.0), 1.0)
        if b < b_unfold:
            us = sorted({u_nom, max(0.0, u_nom - lag_band), min(1.0, u_nom + lag_band)})
        else:
            us = [1.0]
        failed = False
        for u in us:
            q_chk, _ = _sample_unfold(q_u, u_grid, u)
            c, what = clearance(q_chk, b)
            k += 1
            if c < min_clear:
                stop = f"{what} {c * 100:.1f} cm at unfold {u:.0%}, chair {b * 100:.0f} cm in"
                failed = True
                break
            if c < best:
                best, where = c, f"{what} at unfold {u:.0%}, chair {b * 100:.0f} cm in"
        if failed:
            break
        b_ok = b
        if b >= b_goal - 1e-9:
            break
        b = min(b + step, b_goal)
    if b_ok is None:
        return Corridor(False, f"already {stop}", 0.0, 0.0, 0.0, best, where, k)
    return Corridor(True, stop, 0.0, b_ok, 0.0, best, where, k)


@dataclass
class UnfoldTick:
    """One tick of the velocity-coupled unfold controller."""

    qd: np.ndarray  # commanded joint velocity (7, rad/s)
    u: float  # current unfold progress in [0, 1]
    u_target: float  # filtered chair-mapped target in [0, 1]
    u_dot: float  # current phase velocity (1/s)
    v_filt: float  # Hall-safe filtered chair speed (m/s)
    yaw_deg: float  # filtered heading drift since drive start (deg)
    why: str = ""  # non-empty: stop now


class UnfoldFollower:
    """Velocity-coupled arm unfold along a pre-checked joint curve `q_path` while the user drives
    in. Built for Hall-effect wheel odometry:
    - Uses fixed initial heading `odom0[2]` for forward projection `b` (never rotates the arm
      frame by noisy Hall yaw ticks).
    - Smooths quantized Hall steps via EMA on `b` + sliding-window velocity (0.35 s) blended with
      commanded base velocity `v_cmd`, then runs an acceleration-limited phase tracker on (u, u_dot)
      so Hall pulses cannot jerk the arm.
    - Guards against real heading veering via filtered yaw + lateral displacement."""

    def __init__(
        self,
        q_path,
        b_unfold: float,
        odom0: tuple,
        b0: float = 0.0,
        max_joint_vel: float = UNFOLD_JOINT_VEL_RAD_S,
        max_joint_acc: float = UNFOLD_JOINT_ACC_RAD_S2,
        max_yaw_deg: float = 15.0,
    ):
        self.q_u, self.u_grid, self.arc_rad = _unfold_arc(q_path)
        self.b_unfold = max(float(b_unfold), UNFOLD_MIN_SPAN_M)
        self.odom0 = tuple(float(v) for v in odom0)
        self.b0 = float(b0)
        self.fwd0 = np.array([math.cos(self.odom0[2]), math.sin(self.odom0[2])], dtype=float)
        self.left0 = np.array([-math.sin(self.odom0[2]), math.cos(self.odom0[2])], dtype=float)
        self.max_joint_vel = float(max_joint_vel)
        self.max_joint_acc = float(max_joint_acc)
        self.max_yaw_deg = float(max_yaw_deg)

        self.t = 0.0
        self.u = 0.0
        self.u_dot = 0.0
        self.b_filt = float(b0)
        self.v_filt = 0.0
        self.dh_filt = 0.0
        self._qd_prev = np.zeros(self.q_u.shape[1], dtype=float)
        self._hist: list[tuple[float, float]] = [(0.0, float(b0))]

    def sample(self, u: float) -> tuple[np.ndarray, np.ndarray]:
        return _sample_unfold(self.q_u, self.u_grid, u)

    def tick(self, dt: float, odom: tuple, v_cmd: float, q_meas) -> UnfoldTick:
        dt = min(max(float(dt), 1e-3), 0.2)
        self.t += dt
        dx = float(odom[0]) - self.odom0[0]
        dy = float(odom[1]) - self.odom0[1]
        dxy = np.array([dx, dy], dtype=float)
        b_raw = self.b0 + float(dxy @ self.fwd0)
        y_lat = float(dxy @ self.left0)

        # Low-pass heading delta (Hall yaw quantization is noisy by 2-4 deg at low speed).
        dh_raw = math.remainder(float(odom[2]) - self.odom0[2], 2.0 * math.pi)
        self.dh_filt += (dh_raw - self.dh_filt) * (dt / (UNFOLD_YAW_TAU_S + dt))
        yaw_deg = math.degrees(self.dh_filt)

        # Smooth Hall displacement steps and estimate velocity over a 0.35 s sliding window.
        self.b_filt += (b_raw - self.b_filt) * (dt / (UNFOLD_B_TAU_S + dt))
        self._hist.append((self.t, b_raw))
        cutoff = self.t - UNFOLD_V_WIN_S
        while len(self._hist) > 2 and self._hist[1][0] <= cutoff:
            self._hist.pop(0)
        span_t = self.t - self._hist[0][0]
        v_win = (b_raw - self._hist[0][1]) / span_t if span_t >= 0.08 else 0.0
        # At very low Hall speeds (< 1 pulse/window), suppress isolated quantization jumps by
        # clamping windowed speed near the commanded envelope when stick is pushed.
        if abs(v_cmd) > 0.01:
            v_cap = max(1.5 * abs(v_cmd), 0.05)
            v_win = max(-v_cap, min(v_cap, v_win))
        self.v_filt += (v_win - self.v_filt) * (dt / (UNFOLD_V_TAU_S + dt))

        # Heading safety check: ignore Hall yaw jitter when chair hasn't shifted laterally.
        why = ""
        if (abs(yaw_deg) > self.max_yaw_deg and abs(y_lat) > UNFOLD_LAT_GUARD_M) or (
            abs(yaw_deg) > self.max_yaw_deg + 8.0
        ):
            why = (
                f"chair heading drifted {yaw_deg:+.1f} deg "
                f"(lateral {y_lat * 100:+.0f} cm) while unfolding"
            )

        u_target = min(max((self.b_filt - self.b0) / self.b_unfold, 0.0), 1.0)
        moving = abs(float(v_cmd)) > 0.01 or abs(self.v_filt) > 0.015

        q_ref, dq_du = self.sample(self.u)
        q_prime_max = max(float(np.max(np.abs(dq_du))), 1e-3)
        u_vel_joint_cap = (UNFOLD_REF_HEADROOM * self.max_joint_vel) / q_prime_max
        u_acc_cap = (UNFOLD_REF_HEADROOM * self.max_joint_acc) / q_prime_max

        if why:
            u_dot_des = 0.0
        elif moving:
            u_dot_ff = self.v_filt / self.b_unfold
            u_dot_err = 1.8 * (u_target - self.u)
            v_env = max(abs(self.v_filt), 0.70 * abs(float(v_cmd)), 0.03)
            u_vel_chair_cap = 1.35 * v_env / self.b_unfold
            cap = min(u_vel_joint_cap, u_vel_chair_cap)
            u_dot_des = max(-cap, min(cap, u_dot_ff + u_dot_err))
        else:
            # Chair stopped: deadband tiny Hall residuals; gently settle larger lag, then stop.
            if abs(u_target - self.u) <= 0.015:
                u_dot_des = 0.0
            else:
                settle_cap = min(u_vel_joint_cap, 0.06 / self.b_unfold)
                u_dot_des = max(-settle_cap, min(settle_cap, 1.5 * (u_target - self.u)))

        # Smooth braking envelope approaching u=1 or u=0 so endpoint arrival has zero jolt.
        if u_dot_des > 0.0:
            u_brake = math.sqrt(2.0 * u_acc_cap * max(1.0 - self.u, 0.0))
            u_dot_des = min(u_dot_des, u_brake)
        elif u_dot_des < 0.0:
            u_brake = math.sqrt(2.0 * u_acc_cap * max(self.u, 0.0))
            u_dot_des = max(u_dot_des, -u_brake)

        self.u_dot = _toward(self.u_dot, u_dot_des, u_acc_cap * dt)
        u_next = min(max(self.u + self.u_dot * dt, 0.0), 1.0)
        if u_next in (0.0, 1.0) and (
            (u_next == 0.0 and self.u_dot < 0.0) or (u_next == 1.0 and self.u_dot > 0.0)
        ):
            self.u_dot = 0.0
        self.u = u_next

        q_ref, dq_du = self.sample(self.u)
        q_meas = np.asarray(q_meas, dtype=float)
        err = (q_ref - q_meas + math.pi) % (2.0 * math.pi) - math.pi
        max_err = float(np.max(np.abs(err)))
        if not why and max_err > UNFOLD_STOP_ERR_RAD:
            why = f"unfold joint tracking error {math.degrees(max_err):.1f} deg"

        if why:
            qd = np.zeros(len(q_meas), dtype=float)
            self._qd_prev = qd.copy()
        else:
            if not moving and abs(self.u_dot) < 1e-4 and max_err < 0.015:
                qd_raw = np.zeros(len(q_meas), dtype=float)
            else:
                qd_raw = np.clip(
                    dq_du * self.u_dot + UNFOLD_KP * err,
                    -self.max_joint_vel,
                    self.max_joint_vel,
                )
            # Slew-rate limit joint velocity output so neither Hall steps nor endpoint braking can
            # ever command a joint acceleration spike above max_joint_acc.
            max_step = self.max_joint_acc * dt
            qd = self._qd_prev + np.clip(qd_raw - self._qd_prev, -max_step, max_step)
            self._qd_prev = qd.copy()

        return UnfoldTick(
            qd=qd,
            u=self.u,
            u_target=u_target,
            u_dot=self.u_dot,
            v_filt=self.v_filt,
            yaw_deg=yaw_deg,
            why=why,
        )


def pregrasp_b(front, p_tool, target, forward, pregrasp: float) -> float:
    """How far the chair has to drive (along `forward`) to bring the tool point, held in the chair
    at p_tool (arm_mount), to the pre-grasp's depth: `pregrasp` in front of the target's (along the
    front's normal)."""
    n, _, _ = front_axes(front)
    dn = float(np.asarray(forward, dtype=float) @ n)
    if dn <= 0.05:
        return math.inf
    d_tool = float(itm.to_front(front, np.asarray(p_tool, dtype=float))[0])
    d_pre = float(itm.to_front(front, np.asarray(target, dtype=float))[0]) - float(pregrasp)
    return (d_pre - d_tool) / dn


# ------------------------------------------------------------------ the drive-in

DRIVE_CAP_MPS = 0.15  # the drive-in's speed cap near the fridge (chair_fence's clamp under it)
DRIVE_MIN_MPS = 0.01  # a command under this is none (too slow to start the chair)
READY_MARGIN_M = 0.005  # the drive-in's stop this far short of the pre-grasp distance (hall steps)
# auto_grab overshoot guard (snorlax 12-09: 0.103 m/s coasted ~4 cm; a 4.6 cm drive hit 11.1 cm):
SHORT_DRIVE_M = 0.10  # drives shorter than this cap forward speed at SHORT_DRIVE_CAP_MPS
SHORT_DRIVE_CAP_MPS = 0.08
AUTO_GRAB_DECEL_MPS2 = 0.125  # observed coast deceleration (~4 cm coast from 0.10 m/s)
AUTO_GRAB_CREEP_MPS = 0.02  # floor on the approach ramp so the chair reaches lo


@dataclass
class DriveTick:
    v: float  # the chair's forward speed to command (m/s)
    b: float  # the chair's progress (odometry)
    to_go: float  # how far the gripper still is from the pre-grasp distance (b_ready - b)
    ready: bool  # Grab may be offered
    at_fence: bool  # stopped by a fence, Grab not offered (short of b_need, or still settling)
    chair: str  # "", "forward", "back"
    closer: float = 0.0  # stopped (ready or at a fence): m closer a push may still get it
    grab_now: bool = False  # auto_grab: the chair stopped in the grab's window: grab
    lo: float = 0.0  # auto_grab: the grab's window, b from lo to hi (lo > hi: none)
    hi: float = 0.0
    holding: bool = False  # auto_grab: in the window, the chair held still for the grab
    overshot: bool = False  # auto_grab: stopped past hi, still short of contact


@dataclass
class ChairDrive:
    """The drive-in (chair 12-08 decisions A and B): the arm holds its joints (it rides with the
    chair: no stream, nothing compensated), so the gripper goes toward the item as the chair
    drives. The stick drives the chair as in ENABLED (stick_twist on the MIB's active profile,
    forward / back; its turn is not used: the corridor is checked straight ahead), capped at
    DRIVE_CAP_MPS and clamped by chair_fence.allowed_speed ahead of b_stop (contact: it stops
    MARGIN_COLLISION_M short of it) and of b_ready (the gripper at the pre-grasp distance, or as
    near as the grab's window allows: READY_MARGIN_M short of it), each a hard stop the chair
    can't pass even if this twist is its last (chair_fence.stopping_distance: odometry's age, the
    MIB's pipeline, the wheels' lag, its timeout and braking), with chair_fence.ramp_speed under
    the clamp so the chair slows down toward the nearer fence instead of being cut from full speed
    to 0 (the twin 12-08: it stopped 5 cm short). Stopped and still at a fence with the stick
    held, it stays stopped until the stick lets go; a new push may creep on (each twist is still
    safe as the last). Behind, braking to where it started. Grab ready, the chair still and its
    command 0, once b is within ready_tol of b_ready and at least b_need, or once it has stopped
    at a fence (contact's or b_ready's) anywhere from b_need on: the grab reaches from there by
    design. b_stop inf: no contact ahead short of b_ready. `odom0` the odometry pose b counts from;
    `b0` b there. Pure."""

    odom0: tuple
    b_stop: float
    b_ready: float
    ready_tol: float
    b0: float = 0.0
    trace: list = field(default_factory=list)  # (t, b, v_cmd, to_go)
    b_need: float = 0.0  # the grab reaches from here on: never ready before
    # auto_grab (Alex 12-09: Grab pressed once, in the menu): the chair driving forward into the
    # grab's window (grab_window) is held still there and the grab starts once it is
    auto_grab: bool = False
    grab_range: float = 0.08
    # False: the stick's speed as in ENABLED, both ways, no fence (ready once still from b_need on)
    limits: bool = True

    def __post_init__(self):
        self.fwd0 = np.array([math.cos(self.odom0[2]), math.sin(self.odom0[2])])
        self.b = float(self.b0)
        self.v_cmd = 0.0
        self.v_meas = 0.0
        self.t = 0.0
        self.sent = []  # (t, |v_cmd|): in flight over the last cf.in_flight_window
        self.fenced = False  # pushed forward and stopped by a fence: held until the stick lets go
        self.stopped_at_fence = False  # stopped by a fence: kept until the chair drives back
        self.holding = False  # auto_grab: in the grab's window, held still for the grab
        self.pushed = False  # auto_grab: the stick has driven forward this drive-in

    def chair_progress(self) -> float:
        return self.b

    def grab_window(self) -> tuple:
        """(lo, hi): the chair's b the grab starts from: up to the pre-grasp distance (ready_tol
        past it), short of contact by MARGIN_COLLISION_M, at most grab_range deep and never short
        of b_need (where the grab reaches). lo > hi: no such b."""
        hi = min(self.b_ready + self.ready_tol, self.b_stop - cf.MARGIN_COLLISION_M)
        return max(self.b_need, hi - self.grab_range), hi

    def _fence_speed(self, to_fence, margin, odom_age, in_flight) -> float:
        """The fastest command toward a fence `to_fence` ahead (margin short of it): the clamp
        (chair_fence.allowed_speed with the twists in flight: safe as the last twist), and under it
        chair_fence.ramp_speed, which brings the command down ahead of the clamp so the twists in
        flight stay near it and the clamp doesn't drop from full speed to 0 (the twin 12-08: it
        stopped 5 cm short)."""
        if not math.isfinite(to_fence):
            return DRIVE_CAP_MPS
        return min(
            cf.allowed_speed(to_fence, odom_age, in_flight, margin, DRIVE_CAP_MPS),
            max(cf.ramp_speed(to_fence, odom_age, margin, DRIVE_CAP_MPS), DRIVE_MIN_MPS),
        )

    def closer(self, odom_age=0.0) -> float:
        """m closer a push from rest would get the chair (0 when its first twist would be under
        DRIVE_MIN_MPS): to the nearer fence, the contact one or the pre-grasp distance's."""
        b = self.b
        gap = min(self.b_stop - cf.MARGIN_COLLISION_M, self.b_ready - READY_MARGIN_M) - b
        v = min(
            self._fence_speed(self.b_stop - b, cf.MARGIN_COLLISION_M, odom_age, 0.0),
            self._fence_speed(self.b_ready - b, READY_MARGIN_M, odom_age, 0.0),
        )
        return max(gap, 0.0) if v >= DRIVE_MIN_MPS else 0.0

    def tick(self, dt, stick, profile, odom, odom_age) -> DriveTick:
        """One tick: `stick` (x, y) or None, `profile` the MIB's active one, odometry (x, y, yaw)
        and its age (s)."""
        self.t += dt
        b = self.b0 + float(
            np.array([odom[0] - self.odom0[0], odom[1] - self.odom0[1]]) @ self.fwd0
        )
        self.v_meas += ((b - self.b) / max(dt, 1e-3) - self.v_meas) * 0.3
        self.b = b
        x, y = (0.0, 0.0) if stick is None else (float(stick[0]), float(stick[1]))
        want, _ = stick_twist(x, y, profile)  # ENABLED's linear speed for this stick
        # in flight: the twists that can still reach the wheels after odometry's measurement
        # (chair_fence.in_flight_window: its age, the MIB's pipeline, the wheels' lag), and the
        # chair's measured speed (the MIB's planner may still be braking from older ones)
        window = cf.in_flight_window(odom_age)
        self.sent = [(t, v) for t, v in self.sent if t >= self.t - max(window, cf.IN_FLIGHT_S)]
        in_flight = max([v for t, v in self.sent if t >= self.t - window] + [abs(self.v_meas)])
        fence = math.inf  # the fences' command (contact's and the pre-grasp distance's)
        if not self.limits:
            v = want  # normal operation: the user drives and stops the chair
        elif want > 0.0 and self.fenced:
            v = 0.0  # stopped at a fence: no creeping on (the stick let go and pushed again may)
        elif want > 0.0:
            # contact MARGIN_COLLISION_M short of b_stop, and the pre-grasp distance: a hard stop
            # too (chair 12-08: the chair drove 21 cm against a 15 cm limit), at or short of it
            # even if this twist is the last
            fence = min(
                self._fence_speed(self.b_stop - b, cf.MARGIN_COLLISION_M, odom_age, in_flight),
                self._fence_speed(self.b_ready - b, READY_MARGIN_M, odom_age, in_flight),
            )
            v = min(want, fence)
        elif want < 0.0:  # back toward where it started (nothing to hit there): braking to it
            ahead = b - abs(self.v_meas) * (TAU_PLANT + 0.05)
            v = -min(-want, DRIVE_CAP_MPS, math.sqrt(2.0 * cf.DECEL_MPS2 * max(ahead, 0.0)))
        else:
            v = 0.0
        lo, hi = self.grab_window()
        if self.auto_grab:
            if want < 0.0:
                self.holding = False  # pulled back: it may leave the window
            if want > 0.0:
                self.pushed = True
                if self.limits and lo <= hi:
                    if self.b_ready - self.b0 < SHORT_DRIVE_M:
                        v = min(v, SHORT_DRIVE_CAP_MPS)
                    b_aim = (
                        min(max(self.b_ready, lo + 0.01), hi - 0.01)
                        if hi - lo >= 0.02
                        else 0.5 * (lo + hi)
                    )
                    v_pos = max(self.v_meas, 0.0)
                    lag = TAU_PLANT + max(odom_age, 0.0)
                    coast = (v_pos * v_pos) / (2.0 * AUTO_GRAB_DECEL_MPS2) + v_pos * lag
                    if b + coast >= b_aim:
                        v = 0.0
                    else:
                        rem = max(b_aim - b - v_pos * lag, 0.0)
                        v_env = math.sqrt(2.0 * AUTO_GRAB_DECEL_MPS2 * rem)
                        v = min(v, max(v_env, AUTO_GRAB_CREEP_MPS))
            # With limits=True (fenced), hold the chair still in the window automatically.
            # With limits=False (Alex 12-09: "do NOT brake for me when driving forward to grab
            # something"), never brake or zero forward commands; hold/grab only once the user
            # releases the stick (want == 0.0) in the window or short of contact.
            if self.limits:
                if (
                    want >= 0.0
                    and lo <= hi
                    and b >= lo
                    and (self.pushed or self.b_ready - self.b0 <= 0.01)
                ):
                    self.holding = True
                if self.holding or (want > 0.0 and lo <= hi and b >= lo):
                    v = 0.0
            else:
                self.holding = (
                    want == 0.0
                    and lo <= hi
                    and b >= lo
                    and (self.pushed or self.b_ready - self.b0 <= 0.01)
                )
        if abs(v) < DRIVE_MIN_MPS:
            v = 0.0
        # held at a fence while the stick stays forward, once the chair is still (a 0 while it
        # still rolls is the clamp braking it: it may drive on once slower); stopped at one until
        # it drives back
        still = abs(self.v_meas) < STILL_MPS * 2
        self.fenced = want > 0.0 and (self.fenced or (v == 0.0 and fence < DRIVE_MIN_MPS and still))
        if v < 0.0:
            self.stopped_at_fence = False
        elif self.fenced:
            self.stopped_at_fence = True
        self.v_cmd = v
        self.sent.append((self.t, abs(v)))
        to_go = self.b_ready - b
        still = still and v == 0.0
        # Grab ready: at the pre-grasp distance, or stopped by a fence anywhere the grab reaches
        # (from b_need on: its planned move to the pre-grasp covers the rest)
        ready = still and (
            b >= max(self.b_ready - self.ready_tol, self.b_need)
            or ((self.stopped_at_fence or not self.limits) and b >= self.b_need)
        )
        at_fence = self.stopped_at_fence and v == 0.0 and not ready
        closer = self.closer(odom_age) if self.limits and v == 0.0 and (ready or at_fence) else 0.0
        chair = "forward" if v > 0 else ("back" if v < 0 else "")
        self.trace.append((self.t, b, v, to_go))
        grab_now = False
        overshot = False
        if self.auto_grab:
            in_window = lo <= hi and lo <= b <= hi
            grab_now = self.holding and still and in_window
            overshot = (
                self.holding
                and still
                and lo <= hi
                and hi < b <= self.b_stop - cf.MARGIN_COLLISION_M
            )
            if still and lo <= hi and b > self.b_stop - cf.MARGIN_COLLISION_M:
                self.holding = False  # past contact margin: must back up, never grab
            ready = False  # no Grab button: the grab starts by itself
        return DriveTick(
            v, b, to_go, ready, at_fence, chair, closer, grab_now, lo, hi, self.holding, overshot
        )


# ------------------------------------------------------------------ the stick


def stick_speed(x, y, p: ApproachParams) -> float:
    """The line speed (m/s, + toward the item) the stick asks for: y past the dead zone, rescaled
    so full stick is p.speed; 0 when pushed more sideways than forward or back."""
    if x is None or y is None or abs(y) < abs(x) or abs(y) <= p.deadzone:
        return 0.0
    m = (min(abs(y), 1.0) - p.deadzone) / (1.0 - p.deadzone)
    return math.copysign(m * p.speed, y)


class SideHold:
    """The exit gesture while approaching: the stick held sideways (past exit_fire, more sideways
    than forward) exit_hold_s. A dropped sample, letting go or forward / back cancels it."""

    def __init__(self, p: ApproachParams):
        self.p, self._since, self._dir = p, None, None

    def update(self, sample, t) -> bool:
        if sample is None:
            self._since = None
            return False
        x, y = sample
        d = (
            ("right" if x > 0 else "left")
            if abs(x) >= self.p.exit_fire and abs(x) > abs(y)
            else None
        )
        if d is None or d != self._dir:
            self._since, self._dir = (t if d else None), d
            return False
        return t - self._since >= self.p.exit_hold_s

    def countdown(self, t):
        """(direction, fraction) while held, else None (the feed's countdown)."""
        if self._since is None:
            return None
        return self._dir, min(1.0, (t - self._since) / self.p.exit_hold_s)


# ------------------------------------------------------------------ the chair's pose


class BaseEstimate:
    """The chair's 2D pose in odom, smooth: the commanded speed lagged TAU_PLANT and run forward,
    pulled onto latency-corrected odometry with TAU_POS / TAU_YAW. capabilities/fridge/fridge/
    base_close.py's, with dt passed in (it fixed DT = 0.01)."""

    def __init__(self, x, y, h):
        self.x, self.y, self.h, self.v = float(x), float(y), float(h), 0.0

    def step(self, v_model, odom, odom_age, dt):
        self.v += (v_model - self.v) * dt / (TAU_PLANT + dt)
        ox = odom[0] + self.v * math.cos(self.h) * odom_age
        oy = odom[1] + self.v * math.sin(self.h) * odom_age
        dx = self.v * math.cos(self.h) * dt + (ox - self.x) * dt / TAU_POS
        dy = self.v * math.sin(self.h) * dt + (oy - self.y) * dt / TAU_POS
        self.x, self.y = self.x + dx, self.y + dy
        self.h += math.remainder(odom[2] - self.h, 2 * math.pi) * dt / TAU_YAW
        return (dx * math.cos(self.h) + dy * math.sin(self.h)) / dt


def _rot_z(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def odom_transform(x, y, h) -> np.ndarray:
    """base_link in odom (4x4) from a 2D pose."""
    T = np.eye(4)
    T[:3, :3], T[:2, 3] = _rot_z(h), (x, y)
    return T


# ------------------------------------------------------------------ the follower


@dataclass
class Tick:
    """One tick's commands and state."""

    lin: np.ndarray  # the tool's linear velocity (m/s, arm_mount axes)
    ang: np.ndarray  # its angular velocity (rad/s)
    base: float  # the chair's forward speed to command (m/s)
    s: float  # the tool's measured progress along the line in the room
    s_cmd: float
    b: float  # the chair's progress
    a: float  # the tool's commanded reach (level distance from the arm's base axis)
    chair: str  # "", "forward", "back"
    ready: bool  # Grab may be offered
    out: bool  # back at the line's start with the chair home (the retreat is done)
    why: str = ""  # set: stop now


@dataclass
class Follower:
    """The allocation and the tool's reference, one tick at a time (tick()); no I/O. `line` in
    arm_mount at the odometry pose `odom0` (x, y, yaw); `T_base_S`: arm_mount in base_link
    (static); `s_max` and `b_max` from corridor(). base_close.Close's shape, with the stick in place
    of its schedule."""

    line: Line
    T_base_S: np.ndarray
    odom0: tuple
    p: ApproachParams
    s_max: float
    b_max: float
    s_start: float = 0.0  # where the tool is along the line when following starts
    b0: float = 0.0  # the chair's progress at odom0 (the retreat: since the approach started)
    b_need: float = 0.0  # the grab reaches the item only with the chair this far forward
    offer_grab: bool = True  # False: the retreat (Grab is never offered)
    chair_only: bool = False  # the chair phase: the stick drives the chair, the tool holds still
    v: float = 0.0
    vb_cmd: float = 0.0
    trace: list = field(default_factory=list)

    def __post_init__(self):
        self.est = BaseEstimate(*self.odom0)
        T_o_S0 = odom_transform(*self.odom0) @ np.asarray(self.T_base_S, dtype=float)
        R = T_o_S0[:3, :3]
        self.P0_o = R @ self.line.p0 + T_o_S0[:3, 3]
        self.u_o = R @ self.line.u
        self.R_tool_o = R @ Rotation.from_quat(self.line.quat).as_matrix()
        self.fwd0 = np.array([math.cos(self.odom0[2]), math.sin(self.odom0[2])])
        self.along = float(self.u_o[:2] @ self.fwd0)  # tool progress per metre of chair (~1)
        self.s_cmd = float(self.s_start)
        self.f0 = None
        self.wz = 0.0  # the chair's turn rate (rad/s), from the estimate
        self._started = None  # (when, odom) the chair's command went non-zero, until it moves
        self.moving = False
        self.stalled_s = 0.0  # how long the reference has sat at its lead limit
        self.t = 0.0  # s since following started (the ticks' dt summed)
        self.sent = []  # (t, |vb_cmd|) over the last chair_fence.IN_FLIGHT_S: the twists in flight

    def mount(self):
        """(R, p): arm_mount in odom now, from the estimate."""
        T = odom_transform(self.est.x, self.est.y, self.est.h) @ np.asarray(self.T_base_S, float)
        return T[:3, :3], T[:3, 3]

    def chair_progress(self) -> float:
        d = np.array([self.est.x - self.odom0[0], self.est.y - self.odom0[1]]) @ self.fwd0
        return float(self.b0 + d)

    def tick(self, dt, v_user, odom, odom_age, p_tool, R_tool, force) -> Tick:
        """One tick of dt s: `v_user` the stick's line speed (stick_speed), odom (x, y, yaw) and its
        age (s), the tool's measured position and rotation (3x3) in arm_mount, its force (3,)."""
        p = self.p
        # the chair: its command counts once odometry shows it moving (its start-up lag)
        if self.vb_cmd != 0.0 and self._started is None:
            self._started = odom
        if self._started is not None and not self.moving:
            moved = math.hypot(odom[0] - self._started[0], odom[1] - self._started[1])
            self.moving = moved > MOVED_M
        if self.vb_cmd == 0.0 and abs(self.est.v) < STILL_MPS:
            self._started, self.moving = None, False
        h_before = self.est.h
        vb = self.est.step(self.vb_cmd if self.moving else 0.0, odom, odom_age, dt)
        self.wz += (math.remainder(self.est.h - h_before, 2 * math.pi) / dt - self.wz) * 0.1
        Rm, pm = self.mount()
        b = self.chair_progress()
        p_tool = np.asarray(p_tool, dtype=float)
        s_meas = float((Rm @ p_tool + pm - self.P0_o) @ self.u_o)
        line_S = lambda s: Rm.T @ (self.P0_o + self.u_o * s - pm)  # noqa: E731
        a_cmd = reach(line_S(self.s_cmd))

        # the allocation
        v_t, vb_t, chair = 0.0, 0.0, ""
        if self.chair_only:  # the stick drives the chair (forward / back only), the tool holds
            vb_t = v_user / p.speed * p.base_speed
            if not p.base_enabled or (vb_t > 0.0 and b >= self.b_max) or (vb_t < 0.0 and b <= 0.0):
                vb_t = 0.0
            chair = "forward" if vb_t > 0 else ("back" if vb_t < 0 else "")
            v_user = 0.0
        room_fwd = p.base_enabled and b < self.b_max - 1e-3
        if v_user > 0.0:
            v_t = v_user
            if room_fwd and a_cmd >= p.reach_handoff - p.blend:
                f = (
                    1.0
                    if p.blend <= 0
                    else min(1.0, (a_cmd - (p.reach_handoff - p.blend)) / p.blend)
                )
                vb_t = min(f * v_user / max(self.along, 1e-3), p.base_speed)
                chair = "forward"
                if a_cmd >= p.reach_handoff:  # the arm holds: the tool goes as fast as the chair
                    v_t = min(v_user, max(vb * self.along, 0.0))
            elif a_cmd >= p.reach_max:
                v_t = 0.0
            if room_fwd and b < self.b_need and self.s_cmd >= self.s_max - 1e-3:
                # the line's end, the grab not in reach yet: the chair closes in, the tool holds
                vb_t = min(v_user / max(self.along, 1e-3), p.base_speed)
                v_t, chair = 0.0, "forward"
        elif v_user < 0.0:
            v_t = v_user
            if p.base_enabled and b > p.base_home_tol and self.s_cmd <= self.line.s_clear + 1e-3:
                vb_t = max(v_user / max(self.along, 1e-3), -p.base_speed)
                v_t = max(v_user, min(vb * self.along, 0.0))  # the arm holds
                chair = "back"
        # the chair's fence ahead (chair_fence: it stops short of its room or the reach window's
        # far end even if this is its last twist and the odometry is stale), a clamp on the
        # command, never a slower ramp down. Behind, where it started: no fence, only braking
        self.t += dt
        self.sent = [(t, v) for t, v in self.sent if t >= self.t - cf.IN_FLIGHT_S]
        in_flight = max([v for _, v in self.sent] + [abs(vb)])
        cap = 0.0
        if vb_t > 0.0 or self.vb_cmd > 0.0:
            cap = cf.allowed_speed(
                self.b_max - b, odom_age, in_flight, cf.MARGIN_COLLISION_M, p.base_speed
            )
        elif vb_t < 0.0 or self.vb_cmd < 0.0:  # no fence behind: home, braking at base_accel
            ahead = b - abs(vb) * (TAU_PLANT + 0.05)
            cap = min(p.base_speed, math.sqrt(2.0 * p.base_accel * max(ahead, 0.0)))
        vb_t = math.copysign(min(abs(vb_t), cap), vb_t)
        if abs(vb_t) < 0.01:  # too slow to start the chair: stop
            vb_t = 0.0
        self.v = _toward(self.v, v_t, p.accel * dt)
        self.vb_cmd = _toward(self.vb_cmd, vb_t, p.base_accel * dt)
        self.vb_cmd = math.copysign(min(abs(self.vb_cmd), cap), self.vb_cmd)
        if (self.vb_cmd > 0.0 and b >= self.b_max) or (self.vb_cmd < 0.0 and b <= 0.0):
            self.vb_cmd = 0.0
        # the reference, within LEAD_M of the measured tool and within reach_max
        s_new = min(max(self.s_cmd + self.v * dt, 0.0), self.s_max)
        s_new = min(max(s_new, s_meas - LEAD_M), s_meas + LEAD_M)
        if reach(line_S(s_new)) > p.reach_max and s_new > self.s_cmd:
            s_new, self.v = self.s_cmd, 0.0
        if s_new in (0.0, self.s_max):
            self.v = 0.0
        self.s_cmd = s_new

        # stops
        f = np.asarray(force, dtype=float)[:3]
        self.f0 = f.copy() if self.f0 is None else self.f0
        why = ""
        target = line_S(self.s_cmd)
        err = target - p_tool
        # blocked: the reference held LEAD_M ahead of the tool in the way it is sent, the tool
        # not following (the arm against something; the 3 cm tracking stop never sees it, the
        # reference being held at the tool)
        lead = (self.s_cmd - s_meas) * (1.0 if self.v >= 0.0 else -1.0)
        pushing = abs(self.v) > 0.005 or abs(v_t) > 0.005
        self.stalled_s = self.stalled_s + dt if pushing and lead > 0.8 * LEAD_M else 0.0
        if np.linalg.norm(err) > p.track_stop:
            why = f"the gripper is {np.linalg.norm(err) * 100:.1f} cm off the line"
        elif self.stalled_s >= STALL_S:
            why = f"the gripper is blocked ({lead * 100:.1f} cm behind its reference)"
        elif np.linalg.norm(f - self.f0) > p.force_stop:
            why = f"a force of {np.linalg.norm(f - self.f0):.0f} N on the gripper"
        if why:
            self.v = self.vb_cmd = 0.0

        # the tool's twist in arm_mount: the line's speed, minus the room's motion past the arm,
        # plus the P term; the orientation held in the room
        fwd_S = Rm.T @ np.array([math.cos(self.est.h), math.sin(self.est.h), 0.0])
        u_S = Rm.T @ self.u_o
        # the room's motion at the target, seen from the arm: the chair's speed and its turn about
        # base_link's origin (r: from there to the target, arm_mount axes)
        T_bS = np.asarray(self.T_base_S, dtype=float)
        r = T_bS[:3, :3].T @ T_bS[:3, 3] + target
        room = -(vb * fwd_S + np.cross(Rm.T @ np.array([0.0, 0.0, self.wz]), r))
        lin = self.v * u_S + room + KP * err
        nlin = np.linalg.norm(lin)
        if nlin > V_CAP:
            lin = lin * (V_CAP / nlin)
        R_ref = Rm.T @ self.R_tool_o
        ang = np.clip(
            KR * Rotation.from_matrix(R_ref @ np.asarray(R_tool).T).as_rotvec(), -W_CAP, W_CAP
        )
        ready = (
            self.offer_grab
            and s_meas >= self.s_max - p.grab_ready
            and b >= self.b_need - 0.005
            and abs(vb) < STILL_MPS
            and not why
        )
        out = (
            (self.chair_only or s_meas <= 0.01)
            and abs(b) <= p.base_home_tol + 0.01
            and abs(vb) < STILL_MPS
        )
        self.sent.append((self.t, abs(self.vb_cmd)))
        t = Tick(lin, ang, self.vb_cmd, s_meas, self.s_cmd, b, a_cmd, chair, ready, out, why)
        self.trace.append(
            (s_meas, self.s_cmd, b, vb, self.vb_cmd, v_user, float(np.linalg.norm(err)))
        )
        return t


def _toward(x, target, step):
    return min(x + step, target) if target > x else max(x - step, target)


def flange_twist(lin_tool, ang, R_flange, tool_z) -> np.ndarray:
    """The flange's twist (6: linear, angular, arm_mount axes) that gives the tool point (tool_z
    along the flange's z) `lin_tool`: v_flange = v_tool - w x r (grab_container's stream.py)."""
    r = np.asarray(R_flange, dtype=float) @ np.array([0.0, 0.0, float(tool_z)])
    return np.concatenate([np.asarray(lin_tool) - np.cross(ang, r), ang])


def shifted_front(front, delta_S) -> dict:
    """The held front moved by delta_S (arm_mount): where the fridge is seen from the arm once the
    chair has moved by -delta_S. The planned moves after a chair move push the boxes on it."""
    out = dict(front)
    out["origin"] = np.asarray(front["origin"], dtype=float) + np.asarray(delta_S, dtype=float)
    return out


# ------------------------------------------------------------------ the way back after the grab

GRAB_STILL_RAD_S = math.radians(1.0)  # the arm counts as still under this joint speed
GRAB_CLOSE_S = 0.3  # a still stretch at least this long before the raise: the gripper closing


def grab_return(t, q, p_tool, front, lift_m: float):
    """The grab's way back, arm only (approach_chair off), from its recording: `t` (N,), `q` (N x 7,
    unwrapped joints) and `p_tool` (N x 3, arm_mount) sampled while the grab ran (#142's planned
    move to the pre-grasp, its push, the close, its raise). The raise is the motion after the last
    still stretch of GRAB_CLOSE_S (the close). The way back, as a recording to reverse
    (base_follow.reversed_path): the raise down to `lift_m` over where the can was grasped (it
    stays off the shelf, held), then the push and the planned move as they went, every joint
    offset by what that lift is in joints (the tool about `lift_m` higher where it went), the
    offset fading to none between the fridge's front and where the grab started (the
    intermediate, outside), so it ends on the grab's first joints exactly.

    Returns ([(t, q)] in the order the arm went: reversed it runs from the arm's joints now back
    to the intermediate, info dict), or (None, why)."""
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    p_tool = np.asarray(p_tool, dtype=float)
    if len(t) < 3:
        return None, "the grab was not recorded"
    dt = np.maximum(np.diff(t), 1e-3)
    moving = np.max(np.abs(np.diff(q, axis=0)), axis=1) / dt > GRAB_STILL_RAD_S
    if not moving.any():
        return None, "the grab did not move the arm"
    i_first = int(np.argmax(moving))  # the sample the first move starts from
    i_last = int(len(moving) - 1 - np.argmax(moving[::-1])) + 1  # the sample after the last move
    # the close: the last still stretch of GRAB_CLOSE_S before the last move
    k_g, run_end = None, None
    for j in range(i_last - 1, i_first - 1, -1):
        if moving[j]:
            if run_end is not None and t[run_end + 1] - t[j + 1] >= GRAB_CLOSE_S:
                k_g = run_end + 1
                break
            run_end = None
        elif run_end is None:
            run_end = j
    fq = itm.to_front(front, p_tool)
    depth, height = fq[:, 0], fq[:, 2]
    close_found = k_g is not None
    if k_g is None:  # no pause seen: the raise starts at the lowest point after the first move
        k_g = i_first + int(np.argmin(height[i_first : i_last + 1]))
    raised = height[k_g : i_last + 1] - height[k_g]
    up = np.nonzero(raised >= lift_m)[0]
    k_l = k_g + int(up[0]) if len(up) else i_last
    delta = q[k_l] - q[k_g]
    d0 = depth[i_first]
    span = max(-d0, 0.05)
    out = []
    for i in range(i_first, k_g):
        w = min(max((depth[i] - d0) / span, 0.0), 1.0)
        out.append((float(t[i]), q[i] + w * delta))
    gap = float(t[k_l] - t[k_g])
    out += [(float(t[i] - gap), q[i].copy()) for i in range(k_l, i_last + 1)]
    info = {
        "raise_m": round(float(height[i_last] - height[k_g]), 3),
        "kept_m": round(float(height[k_l] - height[k_g]), 3),
        "offset_deg": round(float(np.degrees(np.max(np.abs(delta)))), 2),
        "close_found": close_found,
        "points": len(out),
        "s": round(float(out[-1][0] - out[0][0]), 2) if out else 0.0,
    }
    if len(out) < 2:
        return None, "the grab's recording has no way back"
    return out, info


# ------------------------------------------------------------------ the retreat with the chair

# RAMMP-mib-fw 53fe07b MIBconfig.hpp drive_profile_{low,normal,high}: (forward m/s, reverse m/s,
# turn rad/s) at full stick. In ENABLED the MIB drives set_target(y, -x) (mib_system.cpp
# apply_stick); in SHARED set_velocity(v, w) divides by these same maxima (the reverse one backing
# up when set) and drives the same planner, accelerations and limits: a twist of stick_twist() is
# the stick's ENABLED drive exactly
MIB_PROFILES = {0: (0.35, 0.35, 1.0), 1: (0.75, 0.4, 1.0), 2: (1.0, 1.0, 3.14159)}
# the gripper past the tool point (the held item's extent counts if larger): its true-size spheres
# reach 43 mm ahead (shelf_grab.GRIPPER_AHEAD_M, gen_1_5)
FINGER_M = 0.043


def stick_twist(x, y, profile) -> tuple:
    """(linear m/s, angular rad/s) for the stick (x right, y forward, each in [-1, 1]) as the MIB
    drives it in ENABLED on `profile` (MibStatus.active_profile; unknown: LOW)."""
    fwd, rev, turn = MIB_PROFILES.get(profile, MIB_PROFILES[0])
    x = min(max(float(x), -1.0), 1.0)
    y = min(max(float(y), -1.0), 1.0)
    return y * (fwd if y >= 0.0 else rev), -x * turn


def held_depth(front, p_tool, item) -> float:
    """How deep (m, + into the fridge past its front) the held item or the fingertips reach, the
    hand with its tool point at `p_tool` pointing into the fridge: the tool point's depth plus the
    larger of half the item's depth and FINGER_M."""
    reach = max(0.5 * float(item.size[0]), FINGER_M)
    return float(itm.to_front(front, p_tool)[0]) + reach
