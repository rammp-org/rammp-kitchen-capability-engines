"""Streamed tool moves on the driver's ee_twist / joint_velocity controllers. Copied unchanged from
grab_container/stream.py (dev), except MAX_PATH_M: microwave_place streams its checked straight lines
(side shift, line in, back-out) on joint_velocity with stream_move(..., checked=...) when stream_lines is on.

Grab's notes on it follow.

Streamed tool moves on the driver's ee_twist controller, for grab's `streamed` route.

A move is a path of the TOOL point: one line, or two lines with the corner between them rounded by
a circular fillet (FilletPath). One min-jerk profile times the whole arc length, so the move starts
and ends at rest and never stops at the corner. The gripper turns from its start orientation to the
goal's over the path up to the end of the fillet (a smooth step in arc length), and holds the
goal's on the last line: the approach comes in straight and square.

Each tick reads /ee_state (the flange; the tool point is TOOL_Z along its z, the same rotation) and
sends the flange's twist: the reference's velocity plus a P term on its position and orientation
error, the linear part moved from the tool point to the flange (v_flange = v_tool - w x r). The
driver resolves the twist at arm_end_effector_link, LOCAL_WORLD_ALIGNED (kinova-gen3-driver
dynamics.cpp), integrating it into a stiff held reference.

Planned moves can't do the approach on gen_1_5: with the counter in cuRobo's world the open fingers
are inside its padding at the grasp, so cuRobo refuses the grasp pose and a raise that starts there;
without it, cuRobo's path into the grasp swings up to 9 cm off the approach line and hit the
container (2026-12-02).

Every stop closes the session (leaving `arm.stream`'s block): the driver holds at the measured q.
"""

import time

import numpy as np
import rammp_arm
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

TWIST_CONTROLLER = "ee_twist"
JOINT_CONTROLLER = "joint_velocity"
JOINT_GAIN = 3.0  # 1/s, on the measured joint error
STOP_JOINT_DEG = 4.0
RATE_HZ = 100.0  # setpoint rate (10x self.arm's stream timeout, 0.1 s)
ROT_SPEED_RADPS = 0.15  # average turning rate: a move with a big turn takes longer than its length asks
MIN_MOVE_S = 1.0
GAIN = 3.0  # 1/s, on the position error
ROT_GAIN = 3.0  # 1/s, on the orientation error
START_CHECK_M = 0.01  # the tool must be this close to the path's start, or no session opens
MAX_PATH_M = 0.60  # no streamed move is longer (the line into the oven: up to ~0.5 m; grab's limit was 0.35)
END_TOL_M = 0.001  # done when its time is up and the tool is this close ...
END_TOL_DEG = 0.5  # ... and turned this close
SETTLE_S = 1.5  # after its time, a move has this long to get there
# Stops. The driver's own contact detection only observes (gen_1_5), so the move watches /ee_state.
STOP_FORCE_N = 12.0  # the tool's force this far off its value at the start (a held tupperware: ~7 N)
STOP_TRACK_M = 0.015  # the tool this far from the reference ...
STOP_TRACK_DEG = 10.0  # ... or turned this far from it. The arm lags the reference ~0.15 s: 4 deg in a
#   52 deg turn at ~23 deg/s (gen_1_5 2026-12-02); the turn ends before the last straight stretch, where
#   the gripper converges (END_TOL_DEG at the end)


class Abort(Exception):
    """A streamed move refused or stopped: the session is closed and the driver holds."""


def min_jerk(x):
    """(s, ds/dx) of the min-jerk profile 10x^3 - 15x^4 + 6x^5, x clamped to [0, 1]."""
    x = min(max(float(x), 0.0), 1.0)
    return 10 * x**3 - 15 * x**4 + 6 * x**5, 30 * x**2 - 60 * x**3 + 30 * x**4


class FilletPath:
    """p0 -> p1 in a line (corner None), or p0 -> corner -> p1 with the corner rounded by a circular
    arc of `radius` tangent to both lines. The radius shrinks to fit: the first line keeps none of
    its length at worst, the last keeps `min_last` (the straight approach). `turn_end`: the arc
    length where the arc ends (where the gripper must have finished turning)."""

    def __init__(self, p0, corner, p1, radius=0.0, min_last=0.0):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.arc = None
        if corner is None:
            self.length = float(np.linalg.norm(self.p1 - self.p0))
            self.u2 = (self.p1 - self.p0) / self.length
            self.l1 = self.turn_end = 0.0
            self.radius = 0.0
            return
        corner = np.asarray(corner, float)
        l1, l2 = np.linalg.norm(corner - self.p0), np.linalg.norm(self.p1 - corner)
        u1, u2 = (corner - self.p0) / l1, (self.p1 - corner) / l2
        theta = float(np.arccos(np.clip(u1 @ u2, -1.0, 1.0)))  # the turn at the corner
        half = np.tan(theta / 2)
        r = 0.0 if half < 1e-9 else min(radius, l1 / half, max(l2 - min_last, 0.0) / half)
        d = r * half  # the fillet's tangent points' distance from the corner
        self.radius, self.u1, self.u2 = r, u1, u2
        self.l1 = l1 - d  # the first line, up to the arc
        self.a = r * theta  # the arc
        self.length = self.l1 + self.a + l2 - d
        self.turn_end = self.l1 + self.a
        if r > 0:
            n = u2 - (u2 @ u1) * u1
            n /= np.linalg.norm(n)
            self.arc = (corner - d * u1 + r * n, n, theta)  # centre, inward normal at the arc's start
        self.q1, self.q2 = corner - d * u1, corner + d * u2

    def at(self, s):
        """(position, unit tangent) at arc length s, clamped to the path."""
        s = min(max(float(s), 0.0), self.length)
        if self.arc is None and self.l1 == 0.0:  # a line
            return self.p0 + s * self.u2, self.u2
        if s <= self.l1:
            return self.p0 + s * self.u1, self.u1
        if self.arc is not None and s <= self.turn_end:
            c, n, theta = self.arc
            phi = (s - self.l1) / self.radius
            p = c - self.radius * (np.cos(phi) * n - np.sin(phi) * self.u1)
            return p, np.cos(phi) * self.u1 + np.sin(phi) * n
        return self.q2 + (s - self.turn_end) * self.u2, self.u2


def tool_state(arm):
    """(tool position, rotation, force) from /ee_state: the flange, the tool TOOL_Z along its z."""
    ee = arm.ee_state()
    R = Rotation.from_quat(ee.orientation)
    return np.asarray(ee.position) + R.apply([0.0, 0.0, rammp_arm.TOOL_Z]), R, np.asarray(ee.force)


class JointReference:
    """Sample the accepted joint path with its min-jerk clock scaled to the move duration."""

    def __init__(self, checked):
        self.duration = checked.t[-1] - checked.t[0]
        self.path = CubicHermiteSpline(checked.t - checked.t[0], checked.q, checked.qd)
        self.derivative = self.path.derivative()
        self.maximum = np.zeros(7)

    def velocity(self, elapsed, move_duration, joints):
        fraction = min(elapsed / move_duration, 1.0)
        path_time = fraction * self.duration
        expected = self.path(path_time)
        error = (expected - joints + np.pi) % (2 * np.pi) - np.pi
        self.maximum = np.maximum(self.maximum, np.abs(error))
        feedforward = self.derivative(path_time) * (self.duration / move_duration)
        return (feedforward if elapsed < move_duration else 0.0) + JOINT_GAIN * error

    def log(self, write, label, worst_m, worst_deg, goal_error_m):
        degrees = np.degrees(self.maximum)
        write(
            f"{label} joint deviation max {degrees.max():.2f}°; J1–J7 maxima {degrees.round(2).tolist()}°; "
            f"tool max {worst_m * 1000:.2f} mm / {worst_deg:.2f}°; goal error {goal_error_m * 1000:.2f} mm"
        )


def move_duration(length, angle, speed, rot_speed=ROT_SPEED_RADPS):
    """A streamed move's duration (s): `length` (m) at `speed` m/s on average, the turn `angle` (rad) at `rot_speed`,
    at least MIN_MOVE_S. stream_move times its min-jerk profile by it; route_check validates its joint paths at it."""
    return max(length / speed, angle / rot_speed, MIN_MOVE_S)


def stream_move(arm, path, quat_goal, speed, label, log, rot_speed=ROT_SPEED_RADPS, *, checked=None):
    """Move the tool along `path` (FilletPath) at `speed` m/s on average (turning at `rot_speed` rad/s
    at most, on average), turning to `quat_goal`
    (xyzw) by the path's turn_end. Checked moves follow the accepted joints on joint_velocity.
    Other moves use ee_twist. Raises Abort (session closed,
    the driver holding) when the arm is not at the path's start, the path is too long, or a stop
    trips. Returns the move's numbers."""
    arm.get_state()  # reads rammp_arm.TOOL_Z from the driver's model (once per process)
    p, R0, f0 = tool_state(arm)
    off = np.linalg.norm(p - path.p0)
    if off > START_CHECK_M:
        raise Abort(f"{label}: the tool is {off * 1000:.0f} mm from the path's start -- not streaming")
    if path.length > MAX_PATH_M:
        raise Abort(f"{label}: path {path.length * 100:.0f} cm > {MAX_PATH_M * 100:.0f} cm -- not streaming")
    R1 = Rotation.from_quat(quat_goal)
    turn = R1 * R0.inv()  # world-frame turn, start -> goal
    turn_v = turn.as_rotvec()
    angle = float(np.linalg.norm(turn_v))
    s_turn = path.turn_end if path.turn_end > 0 else path.length
    T = move_duration(path.length, angle, speed, rot_speed)
    tool_r = np.array([0.0, 0.0, rammp_arm.TOOL_Z])
    worst_m = worst_deg = peak_f = 0.0
    err_end = np.linalg.norm(path.p1 - p)
    reference = JointReference(checked) if checked is not None else None
    controller = JOINT_CONTROLLER if reference is not None else TWIST_CONTROLLER
    try:
        with arm.stream(controller) as s:
            t0 = time.monotonic()
            while True:
                t = time.monotonic() - t0
                p, R, f = tool_state(arm)
                u, du = min_jerk(t / T)
                if reference is not None:
                    qd_ref = reference.velocity(t, T, arm.raw_joints())
                sp, sdot = u * path.length, du / T * path.length
                p_ref, tangent = path.at(sp)
                sig, dsig = min_jerk(sp / s_turn)
                dsig = dsig / s_turn * sdot if sp < s_turn else 0.0
                R_ref = Rotation.from_rotvec(sig * turn_v) * R0
                err_end = np.linalg.norm(path.p1 - p)
                e_p = p_ref - p
                e_r = (R_ref * R.inv()).as_rotvec()
                worst_m = max(worst_m, float(np.linalg.norm(e_p)))
                worst_deg = max(worst_deg, float(np.degrees(np.linalg.norm(e_r))))
                peak_f = max(peak_f, float(np.linalg.norm(f - f0)))
                where = f"at {sp / path.length:.0%} of {path.length * 100:.0f} cm"
                if peak_f > STOP_FORCE_N:
                    raise Abort(f"{label}: force {peak_f:.1f} N off its start {where} -- stopped, HOLDING HERE")
                if worst_m > STOP_TRACK_M or worst_deg > STOP_TRACK_DEG:
                    raise Abort(
                        f"{label}: {worst_m * 1000:.0f} mm / {worst_deg:.1f} deg off the path {where} -- stopped, "
                        "HOLDING HERE"
                    )
                if reference is not None and np.degrees(reference.maximum.max()) > STOP_JOINT_DEG:
                    raise Abort(
                        f"{label}: joint error {np.degrees(reference.maximum.max()):.1f}° {where}"
                        " -- stopped, HOLDING HERE"
                    )
                if t >= T:
                    if err_end < END_TOL_M and np.degrees(np.linalg.norm((R1 * R.inv()).as_rotvec())) < END_TOL_DEG:
                        break
                    if t > T + SETTLE_S:
                        raise Abort(f"{label}: {err_end * 1000:.1f} mm short after {t:.1f} s -- stopped, HOLDING HERE")
                if reference is not None:
                    s.send(qd_ref)
                else:
                    w = dsig * turn_v + ROT_GAIN * e_r
                    v = sdot * tangent + GAIN * e_p - np.cross(w, R.apply(tool_r))
                    s.send(np.concatenate([v, w]))
                time.sleep(1.0 / RATE_HZ)
    finally:
        if reference is not None:
            reference.log(log, label, worst_m, worst_deg, err_end)
    out = {
        "length_m": path.length,
        "radius_m": path.radius,
        "turn_deg": float(np.degrees(angle)),
        "time_s": t,
        "worst_track_m": worst_m,
        "worst_track_deg": worst_deg,
        "peak_force_n": peak_f,
        **({"end_error_m": float(err_end), "duration_s": T} if reference is not None else {}),
    }
    log(
        f"{label:16s} streamed {path.length * 100:.1f} cm (fillet r {path.radius * 100:.1f} cm, turn "
        f"{np.degrees(angle):.0f} deg) in {t:.1f} s; worst {worst_m * 1000:.1f} mm / {worst_deg:.1f} deg off, "
        f"force {peak_f:.1f} N"
    )
    return out
