"""Action `close`: push the microwave door shut, reaching over its top -- no grasp.

Where the door is comes from the door file the open saved (DOOR_FILE: the hinge, the closed door's face and normal, the
door's height, how far it is open). The motion, all in arm_mount:

1. Above: one cuRobo joint move (reach: the open door in cuRobo's world) to a point above the open door's outer
   side, the gripper closing on the way (a narrower hand), the hand pointing down (tipped so the wrist leans back
   toward the arm), its lowest point ABOVE_TOP_M over the door's top.
2. Down: a straight line down beside the door's outer face, PRE_M off it, between the hinge and the handle (the handle
   sticks out of that face, so the hand stays U_FROM_HANDLE_M inside it), to the push height.
3. Sweep: a straight line from there to SEAT_FROM_M short of the closed door's front at that distance from the
   hinge, the hand's orientation held; the door swings nearly shut ahead of the hand.
4. Seat: slowly straight into the closed door's face (along its normal), up to EXT_M past where the hand's side meets
   it, ending when the force rises past `push_force_n` (the door against its frame, the latch).
5. Back off straight out from the closed door (BACK_OFF_M).
   The four lines run one after another on one joint-velocity impedance stream at 100 Hz (as the fridge's close_base,
   without the base). Only the seat watches the force; a seat that ends without meeting the door is a failure. No
   force ceiling of our own: the driver's contact detection (the task's joint thresholds) stops the arm on a hit.
6. To the driver's 'home' preset (go_to_preset: cuRobo plans, the driver runs it), the shut door and the body in
   cuRobo's world -- where the open and the other tasks end.

Before anything moves, the whole plan is checked on the arm's own model (/arm/robot_description): the joint move's
way by local IK from where the arm is (it keeps its shape), the lines by running the stream's own resolved-rate law
over them (joints kept LIMIT_MARGIN_DEG inside their limits), and the arm kept ARM_CLEAR_M clear of the open door, its
handle and the microwave body (boxes from the door file) on the way down, and of the body and the door where the hand
has it during the sweep and the seat. The hand's tilt, the way it leans, the distance from the hinge and the push
height are searched in that order of preference; the first that passes is run.
The search runs in a forked process of its own (plan_apart), off the node's callbacks.
"""

import contextlib
import itertools
import json
import math
import multiprocessing
import re
import signal
import time
from pathlib import Path

import numpy as np
from capability_engine.arm import GripperTarget, JointTarget
from door_common import common as dc
from door_common.common import Refused, say
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import placement
from .constants import DOOR_PAST_HANDLE, DOOR_T, HINGE_BEHIND_FACE

# The goal's settings (the `close` action's schema) and their defaults.
CLOSE_DEFAULTS = {
    "push_force_n": 20.0,  # the push is done once the hand's force rises past this (the door against its frame)
    "push_z": None,  # arm_mount height of the push (m); None: searched (PUSH_ZS_FROM_MID_M)
    "door_deg": None,  # how far the door is open now (deg); None: the door file's door_open_deg
}

# -- the plan ---------------------------------------------------------------------------------------------------------
PUSH_ZS_FROM_MID_M = (0.0, 0.03, -0.03, 0.06)  # push heights tried, from the middle of the door's height
U_FROM_HANDLE_M = (0.12, 0.15, 0.09)  # the hand this far in from the handle toward the hinge (along the door)
U_MIN_M = 0.10  # ... but never nearer the hinge than this
# the hand pointing down, tipped this much: a hand straight down can't reach the closed door's front (its wrist would
# be right over it, ~0.9 m out)
TILTS_DEG = (30.0, 45.0, 15.0)
# ... so its wrist leans toward (deg round from the closed door's normal, toward the open door's outer side): back
# toward the arm brings the wrist nearer at the end of the push; turned away from the open door keeps it off the handle
# but is harder to reach above the door
TOWARD_DEG = (0.0, 45.0)
# The fingers close across the door's face (tool x along the open door's outward normal): the gripper's narrow side
# runs along the door, toward the handle, and the backs of the closed fingers push.
APPROACH_STEPS = 60  # the way above the door: local IK this many steps along it (the arm keeps its shape)
APPROACH_KNOTS = 3  # ... run as one blended cuRobo motion through this many of them
APPROACH_BLEND_M = 0.05
PLAN_BUDGET_S = 30.0
HAND_HALF_M = 0.05  # the hand's half width across the push (the gripper's base, the widest part)
PRE_M = 0.03  # the way down passes this far off the door's outer face (beyond HAND_HALF_M)
HANDLE_OUT_M = 0.05  # the handle sticks out this far from the door's face
ABOVE_TOP_M = 0.08  # the hand's lowest point this far over the door's top above it (12-08: at 0.05 cuRobo, the door in
#   its world padded DOOR_BOX_PAD_M, found the hand there 1 cm inside it and had no move there)
FINGER_BELOW_TOOL_M = 0.03  # the fingertips this far past the tool point
SEAT_FROM_M = 0.04  # the sweep ends this far out from the closed door's face (the door may meet its frame early)
EXT_M = 0.06  # the seat goes on this far into the face (the hand meets it within a few cm): it ends on the force
BACK_OFF_M = 0.12  # after the push, straight out from the closed door this far (12-09: at 0.08 cuRobo took the start
# of the move home, the tool 11 cm off the face, to be in the padded shut-door box)
BODY_DEPTH_M = 0.40  # the microwave's body behind the door's face
BODY_PAST_DOOR_M = 0.12  # ... and past the door's free edge (the control panel)
ARM_CLEAR_M = 0.01  # the arm's capsules this far clear of the door, handle and body boxes
ARM_RADIUS_M = 0.05  # the arm's links as capsules of this radius
LIMIT_MARGIN_DEG = 8.0  # every joint this far inside its limits all along both lines
LINE_STEP_M = 0.01

# -- the stream (as the fridge's close_base) --------------------------------------------------------------------------
KQ = [400.0, 400.0, 400.0, 400.0, 60.0, 60.0, 60.0]
GAINS = {"kq": KQ, "zeta": 1.0, "torque_limit": [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]}
DT = 0.01
SETTLE_S = 0.5  # zero joint velocities on the impedance (it takes the arm's weight) before the first line is anchored
V_LINE = 0.15  # m/s along a line in free air (down, back-off; the fridge close_base cap) ...
V_SWEEP = 0.10  # ... this fast on the sweep (pushing the door near its hinge takes the most force) ...
V_SEAT = 0.04  # ... and this slow on the seat
HAND_ACCEL = 0.6  # m/s^2, speeding up and slowing down
LEAD_M = 0.02  # the commanded point at most this far ahead of the tool: it bounds the push force (~ stiffness x lead)
KP, KR, QD_MAX, EMAX = 4.0, 1.5, 0.6, 0.04
NO_PROGRESS_S = 3.0


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def door_frame(door, door_deg=None):
    """The door file as the close uses it: hinge H (the pivot, x y), closed normal n (out, toward the arm) and e (along
    the closed door, hinge -> handle), the handle's distance from the hinge u_h, the door's width w, its front face's
    offset from the pivot along the normal `face`, its height z (bottom, top) and how far it is open (deg)."""
    H = np.asarray(door.get("hinge_pivot") or door["hinge"], float)[:2]
    n = _unit(np.asarray(door["closed_normal"], float)[:2])
    handle = np.asarray(door["closed_handle"], float)[:2]
    e = handle - H
    e = _unit(e - n * (e @ n))
    face = float((np.asarray(door["door_mid"], float)[:2] - H) @ n) if door.get("door_mid") else HINGE_BEHIND_FACE
    deg = door.get("door_open_deg") if door_deg is None else door_deg
    u_h = float((handle - H) @ e)
    return {
        "H": H,
        "n": n,
        "e": e,
        "u_h": u_h,
        "w": u_h + float(door.get("door_past_handle", DOOR_PAST_HANDLE)),
        "face": face,
        "z": tuple(float(v) for v in door["door_z"]),
        "deg": None if deg is None else float(deg),
    }


def along(df, deg):
    """The door's direction from the hinge (2D) when it is open `deg`: it swings its free edge out toward the arm."""
    t = math.radians(deg)
    return math.cos(t) * df["e"] + math.sin(t) * df["n"]


def outward(df, deg):
    """The door's front face normal (2D) when it is open `deg` (n when closed)."""
    t = math.radians(deg)
    return -math.sin(t) * df["e"] + math.cos(t) * df["n"]


def touch_deg(df, p):
    """How far open (deg) the door is when its front face meets the hand at tool point p: the face HAND_HALF_M off
    the tool point, clamped to [0, open]."""
    v = np.asarray(p[:2]) - df["H"]
    r = float(np.linalg.norm(v))
    c = df["face"] + HAND_HALF_M
    if r <= c:
        return 0.0
    beta = math.degrees(math.atan2(v @ df["n"], v @ df["e"]))
    return float(np.clip(beta - math.degrees(math.asin(c / r)), 0.0, df["deg"]))


def boxes(df, deg, body=True, door=True):
    """The obstacles as (centre (3,), half extents (3,), yaw rad): the door open `deg` and its handle, and the body."""
    z0, z1 = df["z"]
    zc, zh = (z0 + z1) / 2, (z1 - z0) / 2 + 0.01
    out = []
    if door:
        d, f = along(df, deg), outward(df, deg)
        yaw = math.atan2(d[1], d[0])
        c = df["H"] + d * df["w"] / 2 + f * (df["face"] - DOOR_T / 2)
        out.append((np.r_[c, zc], np.array([df["w"] / 2, DOOR_T / 2, zh]), yaw))
        c = df["H"] + d * df["u_h"] + f * (df["face"] + HANDLE_OUT_M / 2)
        out.append((np.r_[c, zc], np.array([0.02, HANDLE_OUT_M / 2, zh]), yaw))
    if body:
        e, n = df["e"], df["n"]
        u0, u1 = -0.03, df["w"] + BODY_PAST_DOOR_M
        v0, v1 = df["face"] - DOOR_T - BODY_DEPTH_M, df["face"] - DOOR_T
        c = df["H"] + e * (u0 + u1) / 2 + n * (v0 + v1) / 2
        out.append((np.r_[c, zc], np.array([(u1 - u0) / 2, (v1 - v0) / 2, zh]), math.atan2(e[1], e[0])))
    return out


def _capsule_points(fk, q, upto=None):
    """Points along the arm's links every ~3 cm, from joint 2 to the tool (or to joint `upto`)."""
    pts = fk.joint_points(q)[1 : None if upto is None else upto + 1]
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        k = max(1, int(np.linalg.norm(b - a) / 0.03))
        out.extend(a + (b - a) * (i / k) for i in range(1, k + 1))
    return np.array(out)


def clearance(points, obstacles):
    """Smallest distance (m) from any of `points` (N, 3) to the obstacle boxes, minus ARM_RADIUS_M (< 0: inside)."""
    best = np.inf
    for c, half, yaw in obstacles:
        cs, sn = math.cos(yaw), math.sin(yaw)
        local = points - c
        local = np.c_[cs * local[:, 0] + sn * local[:, 1], -sn * local[:, 0] + cs * local[:, 1], local[:, 2]]
        best = min(best, float(np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1).min()))
    return best - ARM_RADIUS_M


def hand_quat(df, tilt_deg, toward_deg):
    """The hand pointing down, tipped `tilt_deg` so its wrist leans toward `toward_deg` (round from the closed door's
    normal n toward the open door's outer side), the fingers closing across the open door's face."""
    t, a = math.radians(tilt_deg), math.radians(toward_deg)
    f = np.r_[outward(df, df["deg"]), 0.0]
    lean = np.r_[_unit(math.cos(a) * df["n"] + math.sin(a) * f[:2]), 0.0]
    z = _unit(-math.cos(t) * np.array([0.0, 0.0, 1.0]) - math.sin(t) * lean)
    x = _unit(f - (f @ z) * z)
    return R.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()


def follow(fk, q, start, goal, quat, step=LINE_STEP_M):
    """The joints the stream's resolved-rate law takes along the straight line start -> goal (tool held at `quat`),
    from joints q: (list, "") or (None, why) when it leaves the joint limits or the line."""
    q = np.asarray(q, float)
    k = max(1, int(math.ceil(float(np.linalg.norm(goal - start)) / step)))
    target = R.from_quat(quat)
    out = []
    lower, upper = fk.lower + math.radians(LIMIT_MARGIN_DEG), fk.upper - math.radians(LIMIT_MARGIN_DEG)
    for i in range(1, k + 1):
        p = start + (goal - start) * (i / k)
        for _ in range(8):
            pos, qt = fk.pose(q)
            err = np.r_[p - pos, (target * R.from_quat(qt).inv()).as_rotvec()]
            if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 5e-3:
                break
            J = fk.jacobian(q)
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        if np.linalg.norm(err[:3]) > 0.005 or np.linalg.norm(err[3:]) > 0.05:
            return None, f"the arm can't follow the line {100 * i / k:.0f}% along"
        bad = (q < lower) | (q > upper)
        if bad.any():
            j = int(np.argmax(bad))
            return None, f"J{j + 1} would come within {LIMIT_MARGIN_DEG:.0f} deg of its limit {100 * i / k:.0f}% along"
        out.append(q.copy())
    return out, ""


def reach_above(fk, q0, pos, quat, steps=APPROACH_STEPS):
    """The arm's way from joints q0 to the tool at (pos, quat): local IK (fk.ik, on q0's branch: the arm keeps its
    shape) along the straight line there, the hand turning evenly. (joints at each step, "") or (None, why)."""
    p0, quat0 = fk.pose(q0)
    turn = Slerp([0.0, 1.0], R.from_quat([quat0, quat]))
    q, out = np.asarray(q0, float), []
    lower, upper = fk.lower + math.radians(LIMIT_MARGIN_DEG), fk.upper - math.radians(LIMIT_MARGIN_DEG)
    for a in np.linspace(0.0, 1.0, steps + 1)[1:]:
        q, why = fk.ik(p0 + (pos - p0) * a, turn(a).as_quat(), q)
        if q is None:
            return None, f"{why} {100 * a:.0f}% of the way"
        if np.any(q < lower) or np.any(q > upper):
            return None, f"a joint within {LIMIT_MARGIN_DEG:.0f} deg of its limit {100 * a:.0f}% of the way"
        out.append(q)
    return out, ""


def points(df, u, z):
    """The motion's points for a push u from the hinge at height z: above the door, the push start beside it (pre),
    the sweep's end (SEAT_FROM_M out from the hand's side on the closed door's face) and the seat's end."""
    d, f = along(df, df["deg"]), outward(df, df["deg"])
    pre = np.r_[df["H"] + d * u + f * (df["face"] + HAND_HALF_M + PRE_M), z]
    above = np.r_[pre[:2], max(df["z"][1] + ABOVE_TOP_M + FINGER_BELOW_TOOL_M, z)]
    shut = np.r_[df["H"] + df["e"] * u + df["n"] * (df["face"] + HAND_HALF_M), z]  # the tool, the hand's side on it
    n = np.r_[df["n"], 0.0]
    return above, pre, shut + n * SEAT_FROM_M, shut - n * EXT_M


def plan_one(fk, df, q0, z, u, tilt, toward, approach=None):
    """One candidate: the push at height z, u from the hinge, the hand's tilt (toward). `approach`: reach_above's
    result for it, if known. Returns (plan dict, "") or (None, why)."""
    quat = hand_quat(df, tilt, toward)
    above, pre, near, end = points(df, u, z)
    approach, why = approach or reach_above(fk, q0, above, quat)
    if approach is None:
        return None, f"the way above the door: {why}"
    why = _check(fk, df, approach, above, pre, near, end, quat)
    if why:
        return None, why
    knots = [approach[round(k * (len(approach) - 1) / APPROACH_KNOTS)] for k in range(1, APPROACH_KNOTS + 1)]
    return {
        "z": z,
        "u": u,
        "tilt": tilt,
        "toward": toward,
        "quat": quat,
        "above": above,
        "pre": pre,
        "near": near,
        "end": end,
        "back_dir": np.r_[df["n"], 0.0],
        "knots": knots,
    }, ""


def _check(fk, df, approach, above, pre, near, end, quat):
    """Why the motion (the way above the door, down, then the sweep and the seat) can't run; "" when it can."""
    down, why = follow(fk, approach[-1], above, pre, quat)
    if down is None:
        return f"the way down: {why}"
    obstacles = boxes(df, df["deg"])
    for q in [*approach, *down]:
        gap = clearance(_capsule_points(fk, q), obstacles)
        if gap < ARM_CLEAR_M:
            return f"the way over and down passes {100 * gap:.1f} cm from the door, its handle or the body"
    sweep, why = follow(fk, down[-1], pre, near, quat)
    if sweep is None:
        return f"the sweep: {why}"
    seat, why = follow(fk, sweep[-1], near, end, quat)
    if seat is None:
        return f"the seat: {why}"
    body = boxes(df, df["deg"], door=False)
    for q in [*sweep, *seat]:
        # the arm up to the wrist clear of the door where the hand has it, and of the body: the hand pushes the door
        # and ends pressed on the closed door's face
        door = boxes(df, touch_deg(df, fk.pose(q)[0]), body=False)
        gap = clearance(_capsule_points(fk, q, upto=6), door + body)
        if gap < ARM_CLEAR_M:
            return f"the push brings the arm {100 * gap:.1f} cm from the door or the body"
    return ""


def plan(fk, df, q0, push_z=None):
    """The first candidate (in order of preference) that passes; Refused when none does (or after PLAN_BUDGET_S)."""
    z0, z1 = df["z"]
    mid = (z0 + z1) / 2
    zs = (
        [push_z]
        if push_z is not None
        else [mid + dz for dz in PUSH_ZS_FROM_MID_M if z0 + 0.04 <= mid + dz <= z1 - 0.04]
    )
    us = [df["u_h"] - du for du in U_FROM_HANDLE_M if df["u_h"] - du >= U_MIN_M]
    if not zs or not us:
        raise Refused(f"no plan passes every gate -- refusing, arm untouched (door too small: z {z0:.2f}-{z1:.2f})")
    whys, t0, ways = {}, time.monotonic(), {}
    for tilt, toward, u, z in itertools.product(TILTS_DEG, TOWARD_DEG, us, zs):
        if time.monotonic() - t0 > PLAN_BUDGET_S:
            whys["out of planning time"] = 1
            break
        key = (tilt, toward, u)  # the point above the door is the same for every push height
        if key not in ways:
            ways[key] = reach_above(fk, q0, points(df, u, z)[0], hand_quat(df, tilt, toward))
        p, why = plan_one(fk, df, q0, z, u, tilt, toward, ways[key])
        if p is not None:
            return p
        why = re.sub(r"-?[\d.]+ (cm|mm|deg)|\d+% (along|of the way)", "..", why)
        whys[why] = whys.get(why, 0) + 1
    worst = "; ".join(f"{w} ({k}x)" for w, k in sorted(whys.items(), key=lambda kv: -kv[1])[:3])
    raise Refused(f"no plan passes every gate -- refusing, arm untouched. Most common: {worst}")


def _worker_init():
    """A forked worker dies on SIGTERM, which is how the pool ends it: the node's own handler, inherited, only begins
    the node's stop."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def plan_apart(fk, df, q0, push_z=None):
    """plan() in a forked process of its own (as the open's plan search): in the node the search shares the
    interpreter with the callbacks of the arm's state. On snorlax (12-08) it ran 0.55 s alone, 0.89 s beside the
    arm's state and 1.36 s beside a wrist camera too; forked, 0.66 s beside either. Returns and raises what plan()
    does; Refused too when the process gives no answer."""
    with multiprocessing.get_context("fork").Pool(1, _worker_init) as pool:
        try:
            return pool.apply_async(plan, (fk, df, q0, push_z)).get(PLAN_BUDGET_S + 10.0)
        except multiprocessing.TimeoutError:
            raise Refused("the plan search stopped answering (its process lost?) -- nothing moved.") from None


# -- the stream -------------------------------------------------------------------------------------------------------
class Line:
    """Tool along a straight line, one tick at a time (tick()), orientation held; no I/O (stream_lines or a test feeds
    it). It ramps up at HAND_ACCEL to its speed and back down to stop at its end. Ends (self.why, self.done) on:
    - force past `force_done` (default: none, the force isn't watched) for 3 ticks: done when `seat` (the door
      against its frame), else not;
    - the line's end: done, except on a seat (it never met the door);
    - no progress, a tracking error: not done.
    The force is measured from `f0`: the line's first sample, or (carry_f0) the one the line before it started with --
    the seat starts with the hand already on the door. `offset`: the goal is this far from where the line starts."""

    def __init__(self, fk, goal, quat, force_done=math.inf, v=None, seat=False, offset=None, carry_f0=False):
        self.fk, self.goal, self.quat = fk, None if goal is None else np.asarray(goal, float), R.from_quat(quat)
        self.force_done, self.seat = force_done, seat
        self.v_max = (V_SEAT if seat else V_LINE) if v is None else v
        self.offset, self.carry_f0 = offset, carry_f0
        self.s_cmd = self.v = 0.0
        self.f0, self.touch, self.why, self.done = None, 0, None, False
        self.prog, self.peak = None, 0.0
        self.trace = []

    def anchor(self, start):
        """The line from `start` (the tool, where it really is) to the goal."""
        self.start = np.asarray(start, float)
        if self.offset is not None:
            self.goal = self.start + np.asarray(self.offset, float)
        self.L = float(np.linalg.norm(self.goal - self.start))
        self.u = (self.goal - self.start) / self.L

    def tick(self, now, q, force):
        """One DT: joints q, the measured force (3,). Returns joint velocities (7,)."""
        pos, quat = self.fk.pose(q)
        f = np.asarray(force, float)
        self.f0 = f.copy() if self.f0 is None else self.f0
        fmag = float(np.linalg.norm(f - self.f0))
        self.peak = max(self.peak, fmag)
        s = float((pos - self.start) @ self.u)
        self.prog = self.prog or (now, s)
        self.touch = self.touch + 1 if fmag > self.force_done else 0
        if self.touch >= 3:
            self.why, self.done = f"contact {fmag:.1f} N", self.seat
        elif s >= self.L - 0.003:
            self.why, self.done = ("line end, no contact", False) if self.seat else ("line end", True)
        elif s > self.prog[1] + 0.005:
            self.prog = (now, s)
        elif now - self.prog[0] > NO_PROGRESS_S:
            self.why = f"no progress at {100 * s:.1f} cm"
        if self.why:
            return np.zeros(7)
        brake = math.sqrt(2.0 * HAND_ACCEL * max(0.0, self.L - self.s_cmd))  # stop at the end, not past it
        self.v = min(self.v_max, self.v + HAND_ACCEL * DT, max(brake, 0.005))
        self.s_cmd = min(self.s_cmd + self.v * DT, s + LEAD_M, self.L)
        target = self.start + self.u * self.s_cmd
        err = target - pos
        if np.linalg.norm(err) > EMAX + LEAD_M:
            self.why = f"tracking error {100 * np.linalg.norm(err):.1f} cm"
            return np.zeros(7)
        lin = np.clip(self.v * self.u + KP * err, -0.25, 0.25)
        ang = np.clip(KR * (self.quat * R.from_quat(quat).inv()).as_rotvec(), -0.3, 0.3)
        J = self.fk.jacobian(q)
        qd = np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[lin, ang]), -QD_MAX, QD_MAX)
        self.trace.append((now, s, self.s_cmd, fmag, *pos, *target))
        return qd


def stream_lines(arm, lines, clock=time):
    """Run `lines` one after another on ONE joint_velocity_impedance stream, a tick every DT, each anchored where the
    tool is when it starts. Stops at the first line that ends not done: its last command is zeros, and leaving the
    stream holds the arm. A stale or non-finite arm state stops it the same way. Returns the lines run."""
    ran = []
    with arm.stream("joint_velocity_impedance", gains=GAINS, timeout_s=0.2) as stream:
        for _ in range(round(SETTLE_S / DT)):  # the impedance takes the arm's weight: then anchor
            stream.send(np.zeros(7))
            clock.sleep(DT)
        for line in lines:
            ran.append(line)
            if line.carry_f0 and len(ran) > 1:
                line.f0 = ran[-2].f0
            first = True
            while not line.why:
                now = clock.monotonic()
                js, ee = arm.joint_states(), arm.ee_state()
                q, force = np.asarray(js.position, float), np.asarray(ee.force[:3], float)
                if max(float(js.age_s), float(ee.age_s)) > 0.2 or not (
                    np.isfinite(q).all() and np.isfinite(force).all()
                ):
                    line.why = "stale or invalid arm state"
                    break
                if first:
                    line.anchor(line.fk.pose(q)[0])
                    first = False
                stream.send(line.tick(now, q, force))
                clock.sleep(max(0.0, DT - (clock.monotonic() - now)))
            if not line.done:
                stream.send(np.zeros(7))
                break
    return ran


# -- the action -------------------------------------------------------------------------------------------------------
PLAN_START_TOL_DEG = 1.0  # the arm is where the way above the door was planned from if every joint is this close


def _joint_off_deg(qa, qb):
    """Largest single-joint difference (deg), the short way round."""
    d = np.asarray(qa, float) - np.asarray(qb, float)
    return float(np.degrees(np.max(np.abs((d + np.pi) % (2 * np.pi) - np.pi))))


def reach(ai, fk, df, p, speed, start=None):
    """Above the door (plan `p`), the gripper closing on the way -- the narrowest hand, closed before the way down.
    ONE cuRobo joint move to the checked way's last joints, with the open door, its handle and the body in cuRobo's
    world so it plans round them, checked as a free move (dc.free_move_problem) and, on the arm's own model, for
    ARM_CLEAR_M from them at every sample, then run exactly as planned at the free moves' speed. 12-08 on the arm,
    through APPROACH_KNOTS points of the checked way instead -- three legs planned one by one at full speed, then
    joined: J3 and J7 turned ~70 deg each on the first, the hand going 17 cm at 0.17 m/s, then 34 cm at up to 0.47.
    Where cuRobo has no such move, or this arm interface can't ask for one, those points as before -- from `start`, the
    joints the way was planned from, if given: the arm goes there first (a checked cuRobo move, no door in its world,
    as close_view_step's). Returns whether the arm got there."""
    label = "close: above the door"
    if all(hasattr(ai, a) for a in ("set_obstacles", "plan_to_joints", "execute_joint_trajectory")):
        obstacles = boxes(df, df["deg"])
        named = [(name, *box) for name, box in zip(("door", "handle", "body"), obstacles, strict=True)]
        with dc.door_in_curobo(ai, named, label) as inside:
            pl, why = None, "" if inside else "the door is not in cuRobo's world"
            if not why:
                here = np.asarray(ai.joint_states().position, float)
                pl, why = dc.free_move_problem(ai, here, p["knots"][-1], keep_shape=False)
            if not why:
                gap = min(clearance(_capsule_points(fk, q), obstacles) for q in np.asarray(pl.q, float))
                if gap < ARM_CLEAR_M:
                    why = f"cuRobo's path passes {100 * gap:.1f} cm from the door, its handle or the body"
            if not why:
                closed = dc.gripper_on_the_move(ai, 1.0, label)
                try:
                    ok = dc.run_checked_plan(ai, pl, label, dc.rammp_arm.GO_TO_SPEED_SCALE * speed)
                except BaseException:
                    with contextlib.suppress(BaseException):  # never left running; the move's error is the one raised
                        closed()
                    raise
                closed()
                return ok
        say(f"  {label}: not as one move ({why}) -- through {APPROACH_KNOTS} points of the checked way")
    if start is not None and _joint_off_deg(ai.joint_states().position, start) > PLAN_START_TOL_DEG:
        to = "close: to where the checked way starts"
        if not dc.checked_curobo_move(ai, start, to, keep_shape=False, from_under_floor=True):
            return False
    over = [JointTarget(q, blend_radius=APPROACH_BLEND_M, speed_scale=speed) for q in p["knots"][:-1]]
    over.append(JointTarget(p["knots"][-1], speed_scale=speed))
    # the gripper closes as the arm starts to move: the move returns once the arm is there and the fingers have stopped
    return ai.go_to_joint_configs(over, label, gripper=GripperTarget(1.0, speed=dc.GRIPPER_ON_THE_MOVE_SPEED))


def return_home(ai, df):
    """After the back-off: to the driver's HOME_PRESET (go_to_preset), the shut door, its handle and the body in
    cuRobo's world (the driver runs the plan unseen; without them the arm stays). Returns whether it got there."""
    from .open_door import HOME_PRESET  # (pybullet behind it: imported where it is used)

    label = f"close: to '{HOME_PRESET}'"
    named = [(name, *box) for name, box in zip(("door", "handle", "body"), boxes(df, 0.0), strict=True)]
    with dc.door_in_curobo(ai, named, label) as inside:
        home = bool(inside and ai.go_to_preset(HOME_PRESET))
    if not home:
        why = getattr(ai, "last_error", "") if inside else "the door is not in cuRobo's world"
        say(f"{label}: did not get there ({why}) -- the door is shut, the arm holds")
    return home


OPEN_FROM_DEG = 30.0  # a door open less than this has nothing to push from


def door_for_close(door_file, default_door="", door_deg=None):
    """The door the close plans from, and where it came from: `door_file`'s (the open's) when it holds a door open
    OPEN_FROM_DEG or more, or `door_deg` says how far it is open; else `default_door`'s (a file kept from an open with
    the chair at the line-up's spot), where one is set and holds an open door. `door_file` has no open door when
    no open has run since it was cleared, when the door was opened by hand, and after a close (which writes it shut).
    Raises Refused where neither has one."""

    def read(path):
        try:
            door = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None
        return door if isinstance(door, dict) else None

    def is_open(door):
        deg = door.get("door_open_deg") if door_deg is None else door_deg
        return isinstance(deg, float | int) and not isinstance(deg, bool) and deg >= OPEN_FROM_DEG

    live = read(door_file)
    if live is not None and is_open(live):
        return live, str(door_file)
    kept = read(default_door) if default_door else None
    if kept is not None and is_open(kept):
        return kept, str(default_door)
    if live is None:
        raise Refused(f"need {door_file} -- refusing.")
    if live.get("door_open_deg") is None and door_deg is None:
        raise Refused("door file has no door_open_deg/open_sign (the pull and push-open write them) -- refusing.")
    deg = live.get("door_open_deg") if door_deg is None else door_deg
    raise Refused(f"the door file says the door is open only {float(deg):.0f} deg -- nothing to push from.")


def run(
    ai,
    fk,
    execute,
    speed=1.0,
    log_args=None,
    mock=False,
    pushing=contextlib.nullcontext,
    plan_from=None,
    default_door="",
    **settings,
):
    """The close as the node runs it (CLOSE_DEFAULTS' settings), logged to RUNS_DIR/<time>_close (RunLog). `speed`
    scales the free moves (cuRobo's). `plan_from`: the joints the way above the door is planned from (default: where
    the arm is); the reach goes there from where the arm is (reach). `pushing()`: a context entered for the streamed
    lines, the close's contact with the door. Returns True when the door was pushed shut (or the dry run planned),
    False when a motion stopped short (the arm holds). Raises Refused when it can't plan (nothing moved)."""
    s = {**CLOSE_DEFAULTS, **settings}
    log = dc.RunLog("close", log_args or {"execute": execute, **s}, ai)
    ok, error, door = False, None, None
    try:
        log.frame("close_start")
        if not s["push_force_n"] > 0.0:
            raise Refused(f"need push_force_n > 0, not {s['push_force_n']}")
        door, source = door_for_close(dc.DOOR_FILE, default_door, s["door_deg"])
        if source != str(dc.DOOR_FILE):
            say(f"close: {dc.DOOR_FILE} has no open door -- planning from the kept door file {source}")
        try:
            df = door_frame(door, s["door_deg"])
        except (KeyError, TypeError, ValueError) as e:
            raise Refused(f"door file incomplete ({e!r}) -- refusing.") from e
        start = np.asarray(ai.joint_states().position if plan_from is None else plan_from, float)
        p = plan_apart(fk, df, start, s["push_z"])
        say(
            f"close: door open {df['deg']:.0f} deg, hinge {np.round(df['H'], 3)}, handle {100 * df['u_h']:.0f} cm out;"
            f" push {100 * p['u']:.0f} cm from the hinge at z {p['z']:.3f}, hand tilted {p['tilt']:.0f} deg (toward"
            f" {p['toward']:.0f}); above {np.round(p['above'], 3)} -> down to"
            f" {np.round(p['pre'], 3)} -> sweep to {np.round(p['near'], 3)} -> seat to {np.round(p['end'], 3)}"
        )
        log.event("plan", **p)
        if not execute:
            say("\nDRY RUN (close) -- planned, nothing commanded.")
            ok = True
            return ok
        if not reach(ai, fk, df, p, speed, None if plan_from is None else start):
            say("close: did not reach the point above the door -- stopping.")
            return False
        log.event("gripper", cmd=1.0, force=None, measured=float(ai.get_state()["gripper_pos"]))
        if mock:  # the mock driver doesn't move under a stream: the lines are planned, not run
            ok = True
            return ok
        q = p["quat"]
        legs = {
            "down": Line(fk, p["pre"], q),
            "sweep": Line(fk, p["near"], q, v=V_SWEEP),
            "seat": Line(fk, p["end"], q, s["push_force_n"], seat=True, carry_f0=True),
            # off the door: its peak force logged from the seat's (the hand still pressed on it)
            "back-off": Line(fk, None, q, offset=p["back_dir"] * BACK_OFF_M, carry_f0=True),
        }
        with pushing():
            ran = stream_lines(ai, list(legs.values()))
        for name, line in zip(legs, ran, strict=False):
            say(f"close: {name} ended: {line.why} (peak force {line.peak:.1f} N)")
            log.event(name, why=line.why, peak_n=line.peak, trace=[[float(v) for v in t] for t in line.trace[::10]])
        if legs["seat"].done:  # the door is shut, whatever the back-off does
            dc.save_door_geometry(door_open_deg=0.0)
        last = ran[-1]
        if not last.done:
            name = list(legs)[len(ran) - 1]
            shut = " -- the door is shut" if legs["seat"].done else ""
            say(f"close: the {name} stopped ({last.why}){shut}; the arm holds where it is.")
            return False
        if not return_home(ai, df):
            return False
        ok = True
        return ok
    except BaseException as e:
        error = e
        log.event("stopped", error=repr(e))
        raise
    finally:
        if door is not None and door.get("closed_handle") and door.get("closed_normal"):
            # where the chair stood: the door file's, as the open that wrote it detected it (the close doesn't look)
            placement.record(
                log, "close", door["closed_handle"], door["closed_normal"], f"door file ({door.get('updated')})", ok,
                error, door_open_deg=door.get("door_open_deg"),
            )  # fmt: skip
        log.event("close", ok=ok)
        log.frame("close_end")
        log.close(ok)
