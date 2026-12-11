"""Approach and retreat on the robot (docs/shelf_view.md, "Approach and retreat"): the views wrapper
that turns the panel's Grab into an approach, its moves, the chair's link and the corridor check on
the shared sim. The allocation and the line are approach.py's (pure).

    ApproachViews  wraps a shelf view's Views (approach_enabled): grab(item) runs one approach
                   session instead of the planned move in front of the item. Everything else is
                   the wrapped Views'.
    session        1 the intermediate (approach.intermediate_line): from the look-at straight toward
                     the grasp point (shelf_grab's), the look-at's orientation held, ending
                     approach_start_out_m in front of the fridge's front
                   2 the chair's window (approach.chair_window): where shelf_grab.can_reach holds
                     with the arm's base moved b along the chair's forward axis, within its room
                     (approach.chair_room: the cabinet and the door)
                   3 checked on the sim (SimCorridor) before anything moves: the line
                     (approach.corridor), then the arm riding with the chair, its joints held, as
                     the chair drives in (approach.ride_check): where it must stop. Refused
                     (nothing moved, the user chooses again) when that is short of the pre-grasp
                     distance (approach.pregrasp_b) or the grab needs the chair past it
                   4 _run_in: the arm to the intermediate by itself, as ONE joint trajectory: the
                     line's joints the corridor checked (line_joint_path), or the planned move;
                     Exit or held sideways stops it where it is and it backs out along the same
                     joints (back_along)
                   5 drive_in (approach.ChairDrive): the arm holds its joints (no stream) and rides
                     with the chair; the stick drives the chair as in ENABLED (its turn ignored),
                     capped at 0.15 m/s and stopping by itself short of contact; "Drive forward"
                     until the gripper is approach_pregrasp_m from the grasp point, "Grab ready"
                     there. Grab: the item and the front moved -b, a small local-IK aim (or none),
                     the wrapped Views' refine_item (the last look), then its grab from here, then
                     the retreat (as the approach's, holding the item) and shelf view's exit.
                     Refused, Exit or held sideways: the chair backs home on the stick, then the
                     arm back along the line to the look-at (choosing again, or shelf view's exit)
                   Every arm move of the shelf view session, from the look-at on, is body-checked
                   and logged first (move_guard.GuardedArm, swapped in when the views are
                   wrapped): 10 cm from the user, never cuRobo's own IK, home by a checked plan.
                   No Cartesian stream: what the guard checked is what the arm runs (the grab's
                   own push and raise aside: #142's, checked as predicted).
    BaseLink       /base/odom and the chair's TwistSetpoint (/base/setpoint/twist) for this action
                   only, the twist carrying the token base_shared.SharedBase holds (the MIB drives
                   on the token holder's twists in SHARED; the joystick drives nothing there).
"""

from __future__ import annotations

import inspect
import math
import threading
import time
from dataclasses import dataclass, replace

import numpy as np
import rammp_arm
from scipy.spatial.transform import Rotation

from capability_engine import EngineError

from . import approach as ap
from . import arm_views as av
from . import body_layers, routes
from . import chair_fence as cf
from .move_guard import MoveRefused
from .obstacles import fridge_boxes
from .safe_cb import safe_callback

# 2026-12-09 Jetson load: /ee_state jitter hit 0.11 s and aborted a healthy move-out at 0.10 s
EE_STALE_S = 0.3
ODOM_STALE_S = 0.25
ODOM_WAIT_S = 2.0
STILL_S = 0.3  # the arm still this long at the line's start before the line is fixed
STOP_REPEATS = 5  # zero twists to the chair on every way out
REPLAY_TOL_RAD = math.radians(5.0)  # the arm this close to where a recording ends to replay it
REPLAY_EVERY = 5  # recorded ticks per replayed point (20 Hz)
RELIEF_S = 0.5  # after a force or stall stop: this much of the way it came, reversed
RECORD_HZ = 50.0  # the grab's joints sampled this often (its way back is their reverse)
GRAB_LIFT_M = 0.015  # the way back keeps the can this far over where it was grasped (grab_raise_m)
CARRY_TILT_DEG = 10.0  # the carry's joint line: the held item tilts at most this off where it was
# the carry's level path (level_carry): turns of the tool about the vertical tried, least first
CARRY_YAWS_DEG = tuple(sorted(range(-180, 180, 15), key=lambda y: (abs(y), y)))
CARRY_KNOT_M, CARRY_KNOT_DEG = 0.005, 1.0  # a knot at least every 5 mm and 1 deg of turn
CARRY_KNOT_JUMP_DEG = 5.0  # a joint turning more than this between knots: not this path
CARRY_SPEED_MPS = 0.20  # the level path's tool speed (matches carry_speed_mps)
CARRY_JOINT_SPEED_RAD_S = 0.65  # the carry's joint line: consistent with pickup pace
CARRY_JOINT_ACCEL_RAD_S2 = 1.50  # max joint accel across carry corners / reversals (no jolts)
REVERSE_HOME_JOINT_RAD = math.radians(45.0)  # reversed route must start near home on J1-J4
REVERSE_HOME_TOOL_M = 0.25  # ... and within this of home's tool point
# Cans and food containers (closed) carry home slightly brisker; cups stay gentler.
CARRY_JOINT_SPEED_CLOSED_RAD_S = 0.75
CARRY_YAW_TRIES = 5  # each of the carry's level searches tries this many turns, nearest first
CARRY_CENTRED_S = (
    0.25  # the stick centred this long, the arm at its carry pose: driving handed back
)
BACK_RATE_HZ = 20.0  # the wheels-first back-out's and the carry's loop
UNFOLD_RATE_HZ = 50.0  # 50 Hz loop when velocity-coupled arm streaming runs during drive-in
DEEPER_LOOKAT_M = (
    0.01  # a tied look-at is gone back to when the chair goes this much deeper from it
)
PROGRESS_S = 5.0  # a loop that waits on the stick sends progress at least this often (R6)
REFINE_HEIGHT_MIN = 0.7  # the last look's height under this x the scan's: the scan's kept
# the grab pipeline's move out is routes.py's (DIRECT_PATH_Q, Alex's guided route of 12-09)
DIRECT_IN_SPEED_MPS = 0.15  # the straight way out without the chair (consistent with move-out)
GRIP_HOLDING = 0.15  # the gripper closed past this (0 open .. 1): it holds the item
AIM_TOL_DEG = 2.0  # the camera this close to the item's direction already: no aim move
AIM_MAX_DEG = 10.0  # the aim is a small local turn only: an item further off is looked at as it is
AIM_MAX_JOINT_DEG = 12.0  # ... turning no joint further than this
AIM_JOINT_SPEED_RAD_S = 0.6  # the aim's fastest joint, on average
AIM_MIN_S = 0.6
TWIST_TOPIC = "/base/setpoint/twist"
GRAB, EXIT = "grab", "exit"
EXIT_BACK = "exit_back"  # back out by itself, then choosing again


WALL_KEYS = ("obstacle_body_depth_m", "back_wall_measured_m", "back_wall_model_depth_m")


class _PhaseCtx:
    """The views' ctx for the grab: progress also tells `on_phase(phase, message)`."""

    def __init__(self, ctx, on_phase):
        self._ctx, self._on_phase = ctx, on_phase

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, pct, message="", *args, **kw):
        try:
            self._on_phase(phase, message)
        except Exception:  # noqa: BLE001, S110 -- the panel's text must not stop the grab
            pass
        return self._ctx.progress(phase, pct, message, *args, **kw)


def move_joints_text(q) -> str:
    return "[" + ", ".join(f"{float(v):.4f}" for v in np.asarray(q, dtype=float)) + "]"


class _Beat:
    """Progress from a loop that waits on the stick: on the first call, when `key` changes and then
    at least every PROGRESS_S. R6: the orchestrator cancels a run that is silent for 120 s, and the
    user may hold the stick far longer than that (driving the chair to the table with the can)."""

    def __init__(self, io, every: float = PROGRESS_S):
        self._io, self._every, self._at, self._key = io, every, None, None

    def __call__(self, phase, pct, message, key=None) -> None:
        now = time.monotonic()
        if self._at is None or key != self._key or now - self._at >= self._every:
            self._at, self._key = now, key
            self._io.progress(phase, pct, message)


@dataclass
class JointPath:
    """A joint trajectory as arm.plan_* returns one (what _execute, same_turn and reverse_plan
    read)."""

    success: bool
    message: str
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray


def reversed_path(rec, slow: float = 1.0, last_s: float | None = None):
    """`rec` ((t, joints) ticks as the arm went) reversed as a JointPath: every REPLAY_EVERY-th
    tick (and the ends), timed `slow` x as long as it took, still at both ends; `last_s`: only the
    last that many seconds of it. None when it has fewer than 2 points."""
    if len(rec) < 2:
        return None
    t = np.array([r[0] for r in rec], dtype=float)
    q = np.array([r[1] for r in rec], dtype=float)
    if last_s is not None:
        keep = t >= t[-1] - last_s
        t, q = t[keep], q[keep]
    idx = sorted(set(range(0, len(t), REPLAY_EVERY)) | {len(t) - 1})
    t, q = t[idx], q[idx]
    if len(t) < 2:
        return None
    tr = (t[-1] - t[::-1]) * max(slow, 1e-3)
    qr = q[::-1].copy()
    # strictly increasing times (a held stretch adds nothing): at least 10 ms apart
    tr = np.maximum.accumulate(tr + np.arange(len(tr)) * 1e-3)
    # Smooth on a uniform grid if long enough, eliminating step-velocity corners on relief/back-out
    if len(tr) >= 5 and tr[-1] > 0.15:
        tu = np.linspace(0.0, float(tr[-1]), max(5, int(math.ceil(tr[-1] / LINE_DT_S))) + 1)
        qu = np.column_stack([np.interp(tu, tr, qr[:, j]) for j in range(qr.shape[1])])
        qu = _smooth_joints(qu, tu, qr[0], qr[-1])
        qu[0], qu[-1] = qr[0], qr[-1]
        tr, qr = tu, qu
    qd = np.gradient(qr, tr, axis=0)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", tr, qr, qd)


def replay_paced(rec, lv, T_cam_G):
    """reversed_path's joints (every REPLAY_EVERY-th tick reversed) paced by paced_joint_path:
    the tool (the chain's FK, `lv`'s camera with T_cam_G from the tool) at most
    routes.NEAR_ITEM_MPS, every joint at most LINE_JOINT_RAD_S, trapezoidal. None without a chain
    or with fewer than 2 points."""
    if lv is None or T_cam_G is None or len(rec) < 2:
        return None
    q = np.array([r[1] for r in rec], dtype=float)
    idx = sorted(set(range(0, len(q), REPLAY_EVERY)) | {len(q) - 1})
    q = q[idx][::-1]
    p = (lv.cameras(q) @ np.asarray(T_cam_G, dtype=float))[:, :3, 3]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    # a joint turning where the tool stands still still takes its time (paced by its joints)
    s = s + np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(q, axis=0)), axis=1))] * 1e-6
    return paced_joint_path(list(zip(s, q, strict=True)), q[0], routes.NEAR_ITEM_MPS,
                            LINE_JOINT_RAD_S)  # fmt: skip


def joint_line(qs, dt_step: float):
    """Joints `qs` (every ~2 cm of a line, in order) as a JointPath, dt_step s apart, the first
    and the last step twice as long (gentle ends), still at both ends."""
    if len(qs) < 2:
        return None
    q = np.asarray(qs, dtype=float)
    steps = np.full(len(q) - 1, float(dt_step))
    steps[0] *= 2.0
    steps[-1] *= 2.0
    t = np.concatenate([[0.0], np.cumsum(steps)])
    qd = np.gradient(q, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", t, q, qd)


MOVED_TOL_RAD = math.radians(0.5)


def _wrapped(dq):
    """A joint step with the continuous joints' wrapped to (-pi, pi]."""
    dq = np.array(dq, dtype=float)
    c = rammp_arm.CONTINUOUS
    dq[c] = (dq[c] + math.pi) % (2 * math.pi) - math.pi
    return dq


def _moved(rec, tol=MOVED_TOL_RAD) -> bool:
    if len(rec) < 2:
        return False
    q = np.array([r[1] for r in rec], dtype=float)
    return float(np.max(np.abs(q - q[0]))) > tol


JOINT_PATH_SPEED_RAD_S = 0.8  # joint_paths: the largest joint's pace (each leg at least 1 s)
# joint_paths' two-leg orders: these joints first (0-based), then the rest. Measured on gen_1_5
# from the twin's look-at (12-08 chair repro) to its intermediate: the line passed 2.4 cm over the
# user's forearm, a joint line 3.7; the shoulder and the wrist's pitch first (J2, J6) keep 5.2 (as
# at the look-at), the lap 10.5 cm and the seat 4.0 off; J2 alone drops the hand to 7.4 cm over the
# legs
FIRST_JOINTS = ((1, 5), (1, 3, 5), (1,), (0, 1), (0, 1, 2, 3), (4, 5, 6))


def joint_paths(q0, q1, speed: float = JOINT_PATH_SPEED_RAD_S) -> list:
    """[(name, JointPath)] from q0 to q1 (its free-spinning joints the short way from q0): one
    min-jerk joint line, then two legs each, FIRST_JOINTS moved first (the rest held), then the
    rest. Each leg at rest at both ends, at most `speed` on its largest joint."""
    from . import twitch as tw

    q0 = np.asarray(q0, dtype=float)
    q1 = q0 + _wrapped(np.asarray(q1, dtype=float) - q0)

    def legs(*qs):
        t, q, qd, t0 = [], [], [], 0.0
        for a, b in zip(qs[:-1], qs[1:], strict=True):
            dur = max(1.0, float(np.max(np.abs(b - a))) / speed)
            pts = tw.min_jerk(a, b, dur)
            for k, (tt, qq, dd) in enumerate(pts):
                if k == 0 and t:
                    continue
                t.append(t0 + tt)
                q.append(qq)
                qd.append(dd)
            t0 += dur
        return JointPath(True, "", np.array(t), np.array(q), np.array(qd))

    out = [("a joint line", legs(q0, q1))]
    for first in FIRST_JOINTS:
        via = q0.copy()
        via[list(first)] = q1[list(first)]
        if np.allclose(via, q0) or np.allclose(via, q1):
            continue
        names = ", ".join(f"J{j + 1}" for j in first)
        out.append((f"{names} first, then the rest", legs(q0, via, q1)))
    return out


def nearest_point(q, q_now) -> int:
    """The index of the point of joint path `q` nearest q_now (largest joint, wrapped)."""
    d = np.asarray(q, dtype=float) - np.asarray(q_now, dtype=float)
    return int(np.argmin(np.max(np.abs(_wrapped(d.T).T), axis=1)))


def relief_path(path, q_now, last_s: float = RELIEF_S):
    """After `path` stopped part way (the arm at q_now): the last_s s of it before the point
    nearest q_now, reversed, starting at q_now. None when it had not gone anywhere."""
    q = np.asarray(path.q, dtype=float)
    t = np.asarray(path.t, dtype=float)
    k = nearest_point(q, q_now)
    if k == 0:
        return None
    j = int(np.searchsorted(t, t[k] - last_s))
    j = min(j, k - 1)
    q_at = q[k] + _wrapped(np.asarray(q_now, dtype=float) - q[k])  # q_now on the path's turns
    qs = np.vstack([q_at, q[j:k][::-1]])
    ts = np.concatenate([[0.0], t[k] - t[j:k][::-1]])
    ts = np.maximum.accumulate(ts + np.arange(len(ts)) * 1e-3)
    qd = np.gradient(qs, ts, axis=0) if len(ts) > 1 else np.zeros_like(qs)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", ts, qs, qd)


LINE_DT_S = 0.02  # a joint path built here has a point this often (cuRobo's interpolation_dt)
LINE_JOINT_RAD_S = 0.5  # ... and no joint faster than this (the line, the way back along a path)


PACE_RAMP_S = 1.0  # paced_path: from rest to its limits (and back) over this, min-jerk shaped
PACE_SMOOTH_S = 0.10  # zero-phase Gaussian smoothing sigma (s): kills knot-corner accel/jerk
FORCE_HOLD_TICKS = (
    3  # consecutive ticks above force_stop before halting (ignores 1-tick wrench jitter)
)


def _smooth_joints(q: np.ndarray, t: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Zero-phase Gaussian smoothing of joint samples `q` on uniform grid `t` with exact endpoints.
    Eliminates piecewise-linear knot-corner acceleration/jerk spikes without exceeding peak."""
    if PACE_SMOOTH_S <= 0.0 or len(q) < 5:
        return q
    T_total = float(t[-1] - t[0])
    sigma = min(PACE_SMOOTH_S, 0.15 * T_total)
    if sigma < 1e-3:
        return q
    dt_eff = float(t[1] - t[0])
    rad = max(1, int(round(3.0 * sigma / max(dt_eff, 1e-4))))
    k = np.arange(-rad, rad + 1, dtype=float)
    w = np.exp(-0.5 * (k * dt_eff / sigma) ** 2)
    w /= w.sum()
    pad = np.vstack([np.repeat(q[:1], rad, axis=0), q, np.repeat(q[-1:], rad, axis=0)])
    q_sm = np.column_stack([np.convolve(pad[:, j], w, mode="valid") for j in range(q.shape[1])])
    e0, e1 = q0 - q_sm[0], q1 - q_sm[-1]
    z = np.linspace(0.0, 1.0, len(q))
    return (
        q_sm
        + np.outer((1.0 - z) ** 3 * (1.0 + 3.0 * z + 6.0 * z * z), e0)
        + np.outer(z**3 * (1.0 + 3.0 * (1.0 - z) + 6.0 * (1.0 - z) ** 2), e1)
    )


def timed_path(qs, u, duration: float, dt: float = LINE_DT_S):
    """Joints `qs` at path parameter `u` (non-decreasing; repeats dropped) as one JointPath of
    `duration` s, at rest at both ends: u(t) min-jerk, each joint linear in u between two points
    (the path body_layers.densify checks), a point every dt. None when it goes nowhere."""
    qs, u = np.asarray(qs, dtype=float), np.asarray(u, dtype=float)
    keep = np.r_[True, np.diff(u) > 1e-9]
    qs, u = qs[keep], u[keep]
    if len(u) < 2:
        return None
    T = float(duration)
    t = np.linspace(0.0, T, max(2, int(math.ceil(T / dt))) + 1)
    tau = t / T
    s = u[0] + (u[-1] - u[0]) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    q = np.column_stack([np.interp(s, u, qs[:, j]) for j in range(qs.shape[1])])
    q = _smooth_joints(q, t, qs[0], qs[-1])
    q[0], q[-1] = qs[0], qs[-1]
    qd = np.gradient(q, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", t, q, qd)


def paced_path(qs, u, ramp_s: float = PACE_RAMP_S, dt: float = LINE_DT_S):
    """timed_path's joints, but trapezoidal in u: `u` is each point's time at its own limits (the
    route's and the carry's knots, each stretch the time its slower limit needs), so u's rate 1
    puts every stretch at its limit and never past it. The rate rises 0 -> 1 over ramp_s
    (min-jerk shaped: no step in acceleration), holds 1, falls back to 0 over ramp_s: u[-1] +
    ramp_s s in all, where timed_path's min-jerk at the same peak takes 1.875 x u[-1] (12-09
    reviewer: the guided route's 15.5 s became 9.3). Shorter than 2 ramps: timed_path's min-jerk
    at the same peak. None when it goes nowhere."""
    qs, u = np.asarray(qs, dtype=float), np.asarray(u, dtype=float)
    keep = np.r_[True, np.diff(u) > 1e-9]
    qs, u = qs[keep], u[keep]
    if len(u) < 2:
        return None
    U, tr = float(u[-1] - u[0]), float(ramp_s)
    if U < 2.0 * tr:
        return timed_path(qs, u, max(1.0, 1.875 * U), dt)
    T = U + tr
    t = np.linspace(0.0, T, max(2, int(math.ceil(T / dt))) + 1)

    def ramp(x):  # u travelled after x of the ramp (rate 10x^3 - 15x^4 + 6x^5, integrated)
        return tr * (2.5 * x**4 - 3.0 * x**5 + x**6)

    x_up = np.clip(t / tr, 0.0, 1.0)
    x_dn = np.clip((T - t) / tr, 0.0, 1.0)
    s = np.where(
        t <= tr,
        ramp(x_up),
        np.where(t >= T - tr, U - ramp(x_dn), 0.5 * tr + (t - tr)),
    )
    s = u[0] + s
    q = np.column_stack([np.interp(s, u, qs[:, j]) for j in range(qs.shape[1])])
    q = _smooth_joints(q, t, qs[0], qs[-1])
    q[0], q[-1] = qs[0], qs[-1]
    qd = np.gradient(q, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", t, q, qd)


def level_carry(lv, T_cam_G, q_now, T_now, p_goal, yaw_deg: float):
    """The carry's level path: the tool (T_now, the arm at q_now) on a straight line to p_goal,
    turning yaw_deg about the vertical evenly, its tilt as at T_now on every knot (the held item
    level), each knot's joints the chain's local IK (level.Level.goal) from the last knot's.
    ([(s, joints)] knots for line_joint_path, '', the end's joints) or (None, why, the end's
    joints or None): no IK at a knot, or a joint jumping CARRY_KNOT_JUMP_DEG between knots."""
    from . import geometry as geo

    T_G_cam = geo.invert_transform(np.asarray(T_cam_G, dtype=float))
    R_now, p_now = np.asarray(T_now)[:3, :3], np.asarray(T_now)[:3, 3]
    p_goal = np.asarray(p_goal, dtype=float)
    yaw = math.radians(yaw_deg)

    def pose(f):
        Rz = Rotation.from_euler("z", yaw * f).as_matrix()
        return geo.make_transform(Rz @ R_now, p_now + f * (p_goal - p_now)) @ T_G_cam

    q_end, _ = lv.goal(pose(1.0), q_now)
    if q_end is not None:
        q_end = q_now + _wrapped(np.asarray(q_end, dtype=float) - q_now)
    dist = float(np.linalg.norm(p_goal - p_now))
    n = max(2, math.ceil(dist / CARRY_KNOT_M), math.ceil(abs(yaw_deg) / CARRY_KNOT_DEG))
    span = dist + 0.1 * abs(yaw)  # the knots' parameter: 0.1 m per rad of turn
    knots, q = [(0.0, np.asarray(q_now, dtype=float))], np.asarray(q_now, dtype=float)
    for k in range(1, n + 1):
        f = k / n
        got, why = lv.goal(pose(f), q)
        if got is None:
            return None, f"no local IK {f:.0%} of the way ({why})", q_end
        got = q + _wrapped(np.asarray(got, dtype=float) - q)
        jump = np.abs(got - q)
        if math.degrees(float(jump.max())) > CARRY_KNOT_JUMP_DEG:
            return (
                None,
                (
                    f"J{int(jump.argmax()) + 1} jumps {math.degrees(float(jump.max())):.0f} deg "
                    f"{f:.0%} of the way"
                ),
                q_end,
            )
        knots.append((f * span, got))
        q = got
    return knots, "", q


WRIST_ITERS, WRIST_TOL_RAD, WRIST_DAMP = 50, 1e-4, 0.02  # level_home's wrist solve
HOME_KNOT_DEG = 1.0  # level_home: a knot at least every 1 deg of the big joints' travel (at 2 the
# wrist, near J6 = 0, turned J5 or J7 over CARRY_KNOT_JUMP_DEG a knot for 18 of 24 turns)


def wrist_level(lv, q, R_cam):
    """(joints, '') with q's J1-J4 kept and J5-J7 turned until the camera frame's rotation is
    R_cam (damped least squares on the wrist's angular Jacobian; the spherical wrist reaches any
    orientation away from J6 = 0), or (None, why)."""
    from . import kin

    q = np.asarray(q, dtype=float).copy()
    for _ in range(WRIST_ITERS):
        T = lv.chain.fk(q)[0] @ lv.T_ee_cam
        e = kin.rotvec(np.asarray(R_cam) @ T[:3, :3].T)
        if float(np.linalg.norm(e)) < WRIST_TOL_RAD:
            break
        J = lv.chain.jacobian(q, lv.T_ee_cam)[3:, 4:7]
        dq = J.T @ np.linalg.solve(J @ J.T + WRIST_DAMP**2 * np.eye(3), e)
        q[4:7] += np.clip(dq, -0.1, 0.1)
    else:
        return None, "the wrist's solve did not converge"
    lo, hi = lv.chain.lower[5], lv.chain.upper[5]
    if not lo + kin.LIMIT_MARGIN_RAD < q[5] < hi - kin.LIMIT_MARGIN_RAD:
        return None, f"J6 at {math.degrees(q[5]):.0f} deg, near its limit"
    return q, ""


def level_reverse_route(lv, T_cam_G, q_now, route_path):
    """Reverse the exact move-out trajectory (`route_path.q`) back to its start along the same
    smooth J1-J4 corridor, keeping the wrist (J5-J7) level-ish so the held item stays upright and
    the arm retraces the familiar, collision-free path it came out on."""
    q_now = np.asarray(q_now, dtype=float)
    q_fwd = np.asarray(getattr(route_path, "q", None), dtype=float)
    if q_fwd.ndim != 2 or len(q_fwd) < 2:
        return None, "no move-out path to reverse"
    # Reverse and subsample to ~36 knots along the exact move-out corridor
    q_rev = body_layers.unwrap(q_fwd[::-1].copy())
    idx = np.unique(np.round(np.linspace(0, len(q_rev) - 1, min(36, len(q_rev)))).astype(int))
    q_rev = q_rev[idx]
    # Unwrap q_rev relative to q_now so continuous joints take the short way
    shift0 = _wrapped(q_rev[0] - q_now) - (q_rev[0] - q_now)
    q_rev = q_rev + shift0
    # Smooth 6-knot lead-in from q_now (post-push+lift) back onto q_rev[0]
    lead_u = np.linspace(0.0, 1.0, 7)[1:]
    q_lead = q_now[None] + np.outer(lead_u, q_rev[0] - q_now)
    q_base = np.vstack([q_now[None], q_lead, q_rev[1:]])

    R0 = (lv.cameras(q_now[None])[0])[:3, :3]
    q, qs = q_now.copy(), [q_now.copy()]
    cur_yaw = 0.0
    for k in range(1, len(q_base)):
        g = q.copy()
        g[:4] = q_base[k, :4]
        solved = None
        # Allow small vertical-axis yaw turns so the wrist stays strictly level across J6 ~ 0
        for dy in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0):
            Rz = Rotation.from_euler("z", math.radians(cur_yaw + dy)).as_matrix()
            got, _why = wrist_level(lv, g, Rz @ R0)
            if got is not None:
                got = q + _wrapped(got - q)
                if math.degrees(float(np.max(np.abs(got[4:] - q[4:])))) <= 20.0:
                    solved = (got, cur_yaw + dy)
                    break
        if solved is not None:
            q, cur_yaw = solved
            qs.append(q)
            continue
        # Wrist near singularity on this knot: keep big joints on the exact reversed corridor and
        # smoothly hold wrist level-ish instead of aborting (caller rejects if max tilt > 20 deg)
        g[4:] = q[4:] + 0.15 * _wrapped(q_base[k] - q)[4:]
        qs.append(g)
        q = g
    qs = np.array(qs)
    pts = (lv.cameras(qs) @ np.asarray(T_cam_G, dtype=float))[:, :3, 3]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return [(float(s[i]), qs[i]) for i in range(len(qs))], ""


def level_home(lv, T_cam_G, q_now, home, yaw_deg: float):
    """The carry's level way home (snorlax 12-09 runs 17 and 24: level_carry's straight tool line
    to home's tool point met J4's limit at 41-48% of the way for every turn under 45 deg, and the
    rest passed the user's lap; offline, from the 12-09 scan's can, the same six J4 failures):
    the big joints (J1-J4) on the joint line from q_now to home's (the shape of the home move the
    robot made, unlevelled, in those runs), the wrist (J5-J7) re-solved at every knot so the held
    item keeps its tilt, turned yaw_deg about the vertical by the end (wrist_level). J4 stays
    between where it is and home's. ([(s, joints)] knots for line_joint_path, '') or (None,
    why)."""
    q_now = np.asarray(q_now, dtype=float)
    d = _wrapped(np.asarray(home, dtype=float) - q_now)
    R0 = (lv.cameras(q_now[None])[0])[:3, :3]
    n = max(
        2,
        math.ceil(math.degrees(float(np.max(np.abs(d[:4])))) / HOME_KNOT_DEG),
        math.ceil(abs(yaw_deg) / CARRY_KNOT_DEG),
    )
    q, qs = q_now.copy(), [q_now.copy()]
    for k in range(1, n + 1):
        f = k / n
        g = q.copy()
        g[:4] = q_now[:4] + f * d[:4]
        Rz = Rotation.from_euler("z", math.radians(yaw_deg) * f).as_matrix()
        got, why = wrist_level(lv, g, Rz @ R0)
        if got is None:
            return None, f"{why} {f:.0%} of the way"
        got = q + _wrapped(got - q)
        jump = np.abs(got - q)
        if math.degrees(float(jump.max())) > CARRY_KNOT_JUMP_DEG:
            return None, (
                f"J{int(jump.argmax()) + 1} jumps {math.degrees(float(jump.max())):.0f} deg "
                f"{f:.0%} of the way"
            )
        qs.append(got)
        q = got
    qs = np.array(qs)
    p = (lv.cameras(qs) @ np.asarray(T_cam_G, dtype=float))[:, :3, 3]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    # a knot that moves the tool nowhere still turns joints: the knots' parameter grows anyway
    s = s + np.arange(len(s)) * 1e-4
    return list(zip(s.tolist(), qs, strict=True)), ""


def yaw_order(R_now, R_home, step: int = 15) -> list:
    """The turns about the vertical (deg, multiples of `step`) to try, the one that brings the
    tool nearest home's own orientation first (its wrist nearest home's, which the robot has
    taken past the user), then outward from it."""

    def off(y):
        Rz = Rotation.from_euler("z", math.radians(y)).as_matrix()
        return Rotation.from_matrix(np.asarray(R_home).T @ Rz @ np.asarray(R_now)).magnitude()

    best = min(range(-180, 180, 5), key=off)
    best = int(round(best / step)) * step
    ys = range(-180, 180, step)
    return sorted(ys, key=lambda y: (min(abs(y - best) % 360, 360 - abs(y - best) % 360), y))


def line_joint_path(knots, q_start, speed: float, joint_speed: float = LINE_JOINT_RAD_S):
    """The line's checked joints as the joint trajectory the arm runs (chair 12-08, a5edf33: the
    line streamed as a Cartesian twist took the elbow its own way, half_arm_2 2.5 cm from the
    user's forearm where the check had seen 5.2 cm, and ended 26 deg off in J5 and J7).
    `knots`: approach.corridor's [(s, joints)], every ~2 cm along the line from the look-at,
    `q_start` (the arm's joints) for the first. The tool at most `speed` (m/s) along the line and
    no joint past joint_speed; min-jerk in s. None for fewer than 2."""
    a = np.array([k[0] for k in knots], dtype=float)
    if len(a) < 2 or a[-1] - a[0] <= 0.0:
        return None
    q = np.array([k[1] for k in knots], dtype=float)
    q[0] = np.asarray(q_start, dtype=float)
    q = body_layers.unwrap(q)
    T = max(1.0, 1.875 * float(a[-1] - a[0]) / max(speed, 1e-3))  # min-jerk's peak: 1.875 x mean
    path = timed_path(q, a, T)
    # every speed scales as 1/T: stretched until the fastest joint is at joint_speed at most
    peak = float(np.max(np.abs(np.diff(path.q, axis=0)) / np.diff(path.t)[:, None]))
    return path if peak <= joint_speed else timed_path(q, a, T * peak / joint_speed)


def paced_joint_path(knots, q_start, speed: float, joint_speed: float):
    """line_joint_path's knots paced knot by knot (each stretch the time its slower limit needs:
    the tool at most `speed` along the knots' s, no joint past joint_speed), trapezoidal
    (paced_path). None for fewer than 2."""
    a = np.array([k[0] for k in knots], dtype=float)
    if len(a) < 2 or a[-1] - a[0] <= 0.0:
        return None
    q = np.array([k[1] for k in knots], dtype=float)
    q[0] = np.asarray(q_start, dtype=float)
    q = body_layers.unwrap(q)
    dt = np.maximum(
        np.diff(a) / max(speed, 1e-3),
        np.max(np.abs(np.diff(q, axis=0)), axis=1) / max(joint_speed, 1e-3),
    )
    return paced_path(q, np.r_[0.0, np.cumsum(dt)])


def carry_path(knots, q_start, speed: float, joint_speed: float, accel: float):
    """(JointPath, binds) for line_joint_path's knots ((s, q): s the tool's distance along them):
    each stretch at most `speed` for the tool and `joint_speed` for every joint, the tool's speed
    changing by at most `accel` (m/s^2: from rest, to rest, and wherever the binding limit changes;
    trapezoidal, a forward and a backward pass over the knots). `binds`: the share of the path's
    time each limit set: "tool", "joints", "accel" (below both, ramping), and the seconds. None,
    {} for fewer than 2 knots."""
    s = np.array([k[0] for k in knots], dtype=float)
    if len(s) < 2 or s[-1] - s[0] <= 0.0:
        return None, {}
    q = np.array([k[1] for k in knots], dtype=float)
    q[0] = np.asarray(q_start, dtype=float)
    q = body_layers.unwrap(q)
    dq = np.diff(q, axis=0)
    ds = np.diff(s)
    dt_tool = ds / max(speed, 1e-3)
    dt_joint = np.max(np.abs(dq), axis=1) / max(joint_speed, 1e-3)
    dt_lim = np.maximum(dt_tool, dt_joint)
    v_lim = np.where(dt_lim > 0.0, ds / np.maximum(dt_lim, 1e-9), speed)  # each stretch's own
    n = len(s)
    v = np.empty(n)
    v[1:-1] = np.minimum(v_lim[:-1], v_lim[1:])
    v[0] = v[-1] = 0.0
    # Smoothly slow down at joint-space corners and come to rest before direction reversals
    # (prevents velocity-reversal jolts where lead-in meets reversed route or wrist re-solves).
    dq_norm = np.linalg.norm(dq, axis=1)
    for i in range(1, n - 1):
        n0, n1 = float(dq_norm[i - 1]), float(dq_norm[i])
        if n0 <= 1e-9 or n1 <= 1e-9:
            continue
        cos_a = float(np.clip(np.dot(dq[i - 1], dq[i]) / (n0 * n1), -1.0, 1.0))
        if cos_a <= 0.0:
            v[i] = 0.0
        elif cos_a < 0.985:
            g0 = dq[i - 1] / max(float(ds[i - 1]), 1e-9)
            g1 = dq[i] / max(float(ds[i]), 1e-9)
            dg = float(np.max(np.abs(g1 - g0)))
            if dg > 1e-9:
                ds_mid = 0.5 * (float(ds[i - 1]) + float(ds[i]))
                v_corner = math.sqrt(CARRY_JOINT_ACCEL_RAD_S2 * max(ds_mid, 1e-6) / dg)
                v[i] = min(v[i], v_corner)
            v[i] = min(v[i], v[i] * (cos_a**2))
    a = max(accel, 1e-3)
    for i in range(1, n):  # from rest, at most `accel`
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * a * ds[i - 1]))
    for i in range(n - 2, -1, -1):  # to rest
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * a * ds[i]))
    vs = v[:-1] + v[1:]
    ramp = 2.0 * np.sqrt(ds / a)
    dt = np.maximum(dt_lim, np.where(vs > 1e-9, 2.0 * ds / np.maximum(vs, 1e-9), ramp))
    tk = np.r_[0.0, np.cumsum(dt)]
    T = float(tk[-1])
    t = np.linspace(0.0, T, max(2, int(math.ceil(T / LINE_DT_S))) + 1)
    # within a stretch the tool at a constant acceleration from v[i], covering it in dt[i]
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, n - 2)
    tau = t - tk[i]
    acc = 2.0 * (ds[i] - v[i] * dt[i]) / np.maximum(dt[i], 1e-9) ** 2
    frac = np.clip((v[i] * tau + 0.5 * acc * tau**2) / np.maximum(ds[i], 1e-12), 0.0, 1.0)
    x = i + frac  # the knot index, fractional
    k = np.arange(n, dtype=float)
    qs = np.column_stack([np.interp(x, k, q[:, j]) for j in range(q.shape[1])])
    qs[0], qs[-1] = q[0], q[-1]
    qd = np.gradient(qs, t, axis=0)
    qd[0] = qd[-1] = 0.0
    slow = dt > dt_lim * 1.02
    tool = ~slow & (dt_tool >= dt_joint)
    binds = {
        "tool": float(np.sum(dt[tool]) / T),
        "joints": float(np.sum(dt[~slow & ~tool]) / T),
        "accel": float(np.sum(dt[slow]) / T),
        "seconds": T,
    }
    return JointPath(True, "", t, qs, qd), binds


def binds_text(binds, speed, joint_speed, accel) -> str:
    """carry_path's binds, one phrase for the log."""
    return (
        f"the tool at most {speed:.2f} m/s binds {binds['tool']:.0%} of its {binds['seconds']:.1f}"
        f" s, the joints' {joint_speed:.2f} rad/s {binds['joints']:.0%}, the {accel:.2f} m/s^2 "
        f"ramps {binds['accel']:.0%}"
    )


def back_along(path, q_now, slow: float = 1.0, joint_speed: float = LINE_JOINT_RAD_S):
    """From q_now back to the start of `path` (a JointPath it ran, all or part of) along its own
    joints: the point nearest q_now, then every point before it, reversed; min-jerk over the
    largest joint's travel, `slow` x as long as that part took going, no joint past joint_speed.
    Starts at q_now (on the path's turns: same_turn it before sending). None when it had not gone
    anywhere. Trapezoidal (paced_path) unless `slow` makes it longer."""
    q, t = np.asarray(path.q, dtype=float), np.asarray(path.t, dtype=float)
    k = nearest_point(q, q_now)
    if k == 0:
        return None
    q_at = q[k] + _wrapped(np.asarray(q_now, dtype=float) - q[k])
    qs = np.vstack([q_at, q[:k][::-1]])
    u = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(qs, axis=0)), axis=1))]
    if u[-1] < 1e-6:
        return None
    T_going = float(t[k] - t[0]) * slow
    paced = paced_path(qs, u / joint_speed)  # every joint at most joint_speed, trapezoidal
    if paced is not None and paced.t[-1] >= T_going:
        return paced
    return timed_path(qs, u, max(1.0, T_going, 1.875 * float(u[-1]) / joint_speed))


def at_pace(plan, speed_scale: float):
    """A cuRobo plan timed to run at speed_scale 1 as it would at `speed_scale`."""
    k = max(float(speed_scale), 1e-3)
    return JointPath(
        True,
        getattr(plan, "message", ""),
        np.asarray(plan.t, dtype=float) / k,
        np.asarray(plan.q, dtype=float),
        np.asarray(plan.qd, dtype=float) * k,
    )


class JointRecorder:
    """The arm's joints (unwrapped from the first: summed wrapped steps) and the tool point, every
    1 / RECORD_HZ s in a thread while its `with` block runs (the grab, which #142's code moves).
    `rec`: [(monotonic, joints, tool point)]; `error`: why sampling stopped, '' if it did not."""

    def __init__(self, arm, log, hz: float = RECORD_HZ):
        self._arm, self._log, self._dt = arm, log, 1.0 / hz
        self.rec, self.error = [], ""
        self._stop = None
        self._thread = None

    def _sample(self, q0, turned, q_prev):
        q = np.asarray(self._arm.raw_joints(), dtype=float)
        step = q - q_prev
        step[rammp_arm.CONTINUOUS] = (step[rammp_arm.CONTINUOUS] + math.pi) % (
            2 * math.pi
        ) - math.pi
        turned += step
        ee = self._arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        self.rec.append((time.monotonic(), q0 + turned, p))
        return q

    def _run(self):
        try:
            q0 = np.asarray(self._arm.raw_joints(), dtype=float)
            turned, q_prev = np.zeros(len(q0)), q0.copy()
            while True:
                q_prev = self._sample(q0, turned, q_prev)
                if self._stop.wait(self._dt):
                    q_prev = self._sample(q0, turned, q_prev)  # where it ended
                    return
        except Exception as exc:  # noqa: BLE001 -- reported through .error
            self.error = repr(exc)

    def __enter__(self):
        import threading

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="grab_record", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1.0)
        return False


def params_from(cfg) -> ap.ApproachParams:
    return ap.ApproachParams(
        speed=float(cfg["approach_speed_mps"]),
        accel=float(cfg["approach_accel_mps2"]),
        deadzone=float(cfg["approach_deadzone"]),
        start_out=float(cfg["approach_start_out_m"]),
        pregrasp=float(cfg["approach_pregrasp_m"]),
        height_offset=float(cfg["approach_height_offset_m"]),
        grab_ready=float(cfg["approach_grab_ready_m"]),
        clear=float(cfg["approach_clear_m"]),
        reach_handoff=float(cfg["approach_reach_handoff_m"]),
        reach_max=float(cfg["approach_reach_max_m"]),
        blend=float(cfg["approach_blend_m"]),
        base_enabled=bool(cfg["approach_chair"]),
        drive_limits=bool(cfg["approach_drive_limits"]),
        auto_grab=bool(cfg["approach_auto_grab"]),
        grab_range=float(cfg["approach_grab_range_m"]),
        base_speed=float(cfg["approach_base_speed_mps"]),
        base_accel=float(cfg["approach_base_accel_mps2"]),
        base_max=float(cfg["approach_base_max_m"]),
        trim_margin=float(cfg["approach_trim_margin_m"]),
        chair_margin=float(cfg["approach_chair_margin_m"]),
        chair_boxes=ap.chair_boxes(cfg["approach_chair_boxes_m"]),
        max_yaw_deg=float(cfg["approach_max_yaw_deg"]),
        track_stop=float(cfg["approach_track_stop_m"]),
        force_stop=float(cfg["approach_force_stop_n"]),
        exit_fire=float(cfg["flick_fire"]),
        exit_hold_s=float(cfg["exit_hold_s"]),
        exit_speed=float(cfg["approach_exit_speed_mps"]),
    )


def stopped(why: str) -> EngineError:
    return EngineError(
        "approach_stopped", f"{why} -- the arm holds, the chair is stopped", recoverable=True
    )


# ------------------------------------------------------------------ the chair


class BaseLink:
    """The chair for one action: its odometry and its twist, with SharedBase's token. Make it inside
    execute(); every entity is the action's."""

    def __init__(self, engine, shared, odom_topic: str):
        from nav_msgs.msg import Odometry
        from rammp_base_interfaces.msg import TwistSetpoint
        from rclpy.qos import qos_profile_sensor_data

        from capability_engine.arm import SETPOINT_QOS

        self._shared = shared
        self._Twist = TwistSetpoint
        self._odom = None  # (x, y, yaw, monotonic received)
        engine.create_action_subscription(
            Odometry,
            odom_topic,
            safe_callback(self._on_odom, engine.get_logger(), "base_link.odom"),
            qos_profile_sensor_data,
        )
        self._pub = engine.create_action_publisher(TwistSetpoint, TWIST_TOPIC, SETPOINT_QOS)
        self.sent = False

    def _on_odom(self, msg) -> None:  # on the executor: never blocks
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))
        self._odom = (float(p.x), float(p.y), yaw, time.monotonic())

    def odometry(self):
        """((x, y, yaw), age s) of the latest odometry, or None before the first."""
        o = self._odom
        return None if o is None else (o[:3], time.monotonic() - o[3])

    def wait(self, ctx, timeout_s=ODOM_WAIT_S):
        deadline = time.monotonic() + timeout_s
        while self._odom is None:
            if time.monotonic() > deadline:
                return False
            ctx.checkpoint()
            time.sleep(0.02)
        return True

    def profile(self):
        """The MIB's active drive profile (MibStatus.active_profile), None before its status."""
        return getattr(self._shared, "active_profile", None)

    def drive(self, vx: float, wz: float = 0.0) -> None:
        m = self._Twist()
        m.twist.linear.x = float(vx)
        m.twist.angular.z = float(wz)
        token = getattr(self._shared, "token", None)
        if token is not None:
            m.token = list(token)
        self._pub.publish(m)
        self.sent = True

    def stop(self) -> None:
        """Zero twists, STOP_REPEATS times (best effort topic). Never raises."""
        for k in range(STOP_REPEATS):
            try:
                self.drive(0.0)
            except Exception:  # noqa: BLE001 -- the way out must not fail
                return
            if k:
                time.sleep(0.01)


# ------------------------------------------------------------------ the corridor on the sim


def _users_forearm(why: str) -> bool:
    """The body check's reason is the user's forearm (body_layers: "the user's forearm", its
    boxes forearm/N), not the arm's own forearm link (arm_forearm_link vs a fridge box)."""
    return "the user's forearm" in why or "forearm/" in why


def refusal_note(why: str) -> str:
    """The panel's note for a refusal's reason: a staging hint first ("move the cup 4 cm to the
    right", "turn the cup ..."), then the user's forearm, the person or the seat, then the fridge's
    door; '' for shelf view's own. Twin 12-08: a door collision of the arm's forearm link read
    "Can't reach without passing over your arm"."""
    import re

    m = re.search(r"(move|turn) the cup [^:;]*", why)
    if m:
        hint = m.group(0).strip()
        return hint[0].upper() + hint[1:]
    if _users_forearm(why):
        return "Can't reach without passing over your arm"
    if "person/" in why or "seat/" in why:
        return "Can't reach without coming too close to you"
    if "door" in why:
        # Alex 12-09: "the door was in the way of something ... so opaque": what, and by how much
        m = re.search(
            r"(-?\d+(?:\.\d+)?) cm\)? ?(?:from |\()?arm_(\w+?)_link vs fridge_peering_door", why
        )
        if m is None:
            m = re.search(
                r"min clearance (-?\d+(?:\.\d+)?) cm \(arm_(\w+?)_link vs fridge_peering_door", why
            )
        if m is None:
            return "Can't reach past the fridge's door. Open the door wider or drive a little right"
        cm, link = float(m.group(1)), m.group(2)
        part = "gripper" if "robotiq" in link else link.replace("_", " ")
        gap = f"{-cm:.0f} cm into the door" if cm < 0 else f"within {cm:.0f} cm of the door"
        return (
            f"The fridge's door is in the way: the {part} would pass {gap}. Open the door wider "
            f"or drive a little right"
        )
    return ""


class SimCorridor:
    """approach.corridor's ik and clearance on the process's one sim (capability_engine.sim), the
    fridge's boxes (obstacles.fridge_boxes on the held front) as bodies moved b toward the arm, and
    the chair's seat (padded, as cuRobo keeps it) and its user (as written; both move with the arm):
    a link body_layers.SEAT_CLEAR_M from the seat, PERSON_CLEAR_M from the person or
    body_layers.forearm_need from the user's forearm (`forearm`, forearm_boxes; `forearm_goal_m`,
    or the seed's distance less 5 mm when that is nearer) counts as `min_clear` from the fridge
    (the corridor's one number). `lv` a level.Level: the line's IK is its chain's
    (Level.line_ik: the elbow held toward the seed's branch) instead of the sim's."""

    def __init__(
        self, front, cfg, u, seed, min_clear=0.0, forearm=(), lv=None, forearm_goal_m=None
    ):
        import pybullet as pb

        from capability_engine import sim

        self.sim, self.pb = sim, pb
        self.scene, self.rb = sim.make_sim()
        self.u = np.asarray(u, dtype=float)
        self.seed = np.asarray(seed, dtype=float)
        self.start = self.seed.copy()
        self.lv = lv if hasattr(lv, "line_ik") else None
        if self.lv is not None:  # the sim's tool frame on the chain's tip, as the sim has it
            pos, quat = sim.tool_pose(self.scene, self.rb, self.seed)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(quat).as_matrix()
            T[:3, 3] = pos
            self.T_ee_tool = np.linalg.inv(self.lv.chain.fk(self.seed)[0]) @ T
        self.bodies, self.poses = [], []
        cid, base = self.rb.physics_client_id, self.scene.robot_base_pose
        for b in fridge_boxes(front, cfg):
            shape = pb.createCollisionShape(
                pb.GEOM_BOX, halfExtents=[d / 2 for d in b["dims"]], physicsClientId=cid
            )
            quat = Rotation.from_euler("xyz", b["rpy_deg"], degrees=True).as_quat()
            body = pb.createMultiBody(0, shape, physicsClientId=cid)
            self.bodies.append((body, b["name"]))
            self.poses.append((np.asarray(b["position"], dtype=float), list(quat)))
        self._base = (list(base.position), list(base.orientation))
        self._at = None
        self.min_clear = float(min_clear)
        self.body_boxes = body_layers.seat_and_person()  # raises when missing: never no check
        self.forearm = tuple(forearm)
        self.forearm_goal_m = (
            body_layers.FOREARM_GOAL_MIN_M if forearm_goal_m is None else float(forearm_goal_m)
        )
        self.forearm_need = 0.0
        if self.forearm:  # from the seed (where the path starts): never closer than that
            d0 = body_layers.clear_of_body([self.seed], (self.scene, self.rb), 0.0, self.forearm)[1]
            self.forearm_need = body_layers.forearm_need(d0, self.forearm_goal_m)

    def ik(self, pos, quat):
        """Joints for the tool at (pos, quat), continued from the last (the seed): the free-spinning
        joints the short way from it, as the driver turns them (the sim's IK wraps them to
        (-pi, pi]: twin 12-08, c904d3b, J3 at +3.0149 for -3.2683). With a Level, its chain's IK
        with the elbow pulled toward the line's start (Level.line_ik)."""
        if self.lv is not None:
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(quat).as_matrix()
            T[:3, 3] = pos
            q, _ = self.lv.line_ik(T, self.seed, self.T_ee_tool, self.start)
            if q is None:
                return None
        else:
            q, err = self.sim.solve_ik(self.scene, self.rb, pos, quat, self.seed)
            if err > 0.005:
                return None
        q = self.seed + self.sim.short_delta(self.seed, q)
        step = np.abs(q - self.seed)
        if np.degrees(step.max()) > self.sim.MAX_STEP_JUMP_DEG:
            return None  # a jump: not the path a resolved-rate twist follows
        if float(np.max(np.abs(q - self.start))) > math.pi:
            return None  # half a turn from where it started: not this line's
        self.seed = np.asarray(q, dtype=float)
        return self.seed

    def tool_pose(self, q):
        """The tool frame's (position, rotation matrix) at joints q, on the sim (its FK)."""
        pos, quat = self.sim.tool_pose(self.scene, self.rb, np.asarray(q, dtype=float))
        return np.asarray(pos, dtype=float), Rotation.from_quat(quat).as_matrix()

    def clearance(self, q, b):
        if self._at != b:
            for (body, _), (pos, quat) in zip(self.bodies, self.poses, strict=True):
                p, o = self.pb.multiplyTransforms(
                    *self._base,
                    list(pos - b * self.u),
                    quat,
                    physicsClientId=self.rb.physics_client_id,
                )
                self.pb.resetBasePositionAndOrientation(
                    body, p, o, physicsClientId=self.rb.physics_client_id
                )
            self._at = b
        d, where = self.sim.clearance(self.rb, q, self.bodies)
        seat, person = self.body_boxes
        for boxes, need, how in (
            (seat, body_layers.SEAT_CLEAR_M, "padded"),
            (person, body_layers.PERSON_CLEAR_M, "the person"),
            (self.forearm, self.forearm_need, "the user's forearm"),
        ):
            if not boxes:
                continue
            _, d_body, link, box = body_layers.clear_of_body(
                [q], (self.scene, self.rb), need, boxes
            )
            as_fridge = d_body - need + self.min_clear
            if as_fridge < d:
                d = as_fridge
                where = f"{link} {d_body * 100:.1f} cm from {box} ({how}, needs {need * 100:.0f})"
        return d, where

    def close(self):
        for body, _ in self.bodies:
            try:
                self.pb.removeBody(body, physicsClientId=self.rb.physics_client_id)
            except Exception:  # noqa: BLE001
                pass
        self.bodies = []


# ------------------------------------------------------------------ the views wrapper


def gauge(frac: float, n: int = 12) -> str:
    """An ASCII bar, `frac` of it full (the feed's font has no block glyphs)."""
    k = int(round(min(max(frac, 0.0), 1.0) * n))
    return "[" + "=" * k + "-" * (n - k) + "]"


def _auto_grab_text(item, tk, b0) -> tuple:
    """(banner, panel, bar) for the drive-in with auto_grab: how far forward to the grab's window
    and how far at most, a live gauge (in the banner and the panel's progress bar, 0-1: full at
    the window), then the grab."""
    lo, hi, b = tk.lo, tk.hi, tk.b
    if lo > hi:
        return ("Out of reach", "Back up", None)
    if b > hi:
        back = max(1, round((b - hi) * 100))
        return (f"Back up {back} cm", f"Back up {back} cm", 1.0)
    if tk.holding:
        return "Grabbing…", "Grabbing…", 1.0
    if lo <= b <= hi:
        return "Stop", "Release joystick", 1.0
    go = max(lo - b, 0.0)
    frac = min(max((b - b0) / (lo - b0), 0.0), 1.0) if lo > b0 else 1.0
    return (
        "",
        f"Drive +{go * 100:.0f} cm",
        frac,
    )


class ApproachViews:
    """A shelf view's Views with grab() replaced by an approach session. `views` an _ArmMoves (its
    arm, ctx, front, world, moves); `io` shelf_view's Io; `base` a BaseLink or None (arm only)."""

    def __init__(self, views, io, cfg, base, shared_lost, log):
        self._v, self._io, self._own_cfg, self._base = views, io, cfg, base
        self._lost = shared_lost  # '' while the chair is ours in SHARED
        self._log = log
        self.p = params_from(cfg)
        if base is None and self.p.base_enabled:
            self.p = replace(self.p, base_enabled=False)
        self.max_turn = math.radians(float(cfg["approach_max_joint_turn_deg"]))
        self.min_clear = float(cfg["approach_corridor_clear_m"])
        self.base_frame = cfg["approach_base_frame"]
        self.forearm = body_layers.forearm_boxes(cfg["approach_forearm_box_m"])
        self.grab_note = ""  # shelf view's note for a refusal ("" its own)
        self.last = None  # the last session's numbers (the result's "approach")
        self.aimed = None  # the aim move before the last look (reversed on the way back)
        # every arm move from here on (the look-at, its twitches, the approach, the grab, home)
        # through one guard (move_guard): checked against the chair and its user, and logged
        from .move_guard import GuardedArm, session_guard

        self.guard = session_guard(cfg, log)
        if not isinstance(views._arm, GuardedArm):
            speed = float(cfg.get("curobo_speed_scale", rammp_arm.GO_TO_SPEED_SCALE))
            urdf_fn = getattr(getattr(views, "_engine", None), "fpm_robot_description", None)
            views._arm = GuardedArm(views._arm, self.guard, speed_scale=speed, urdf_fn=urdf_fn)
        # every trajectory's seconds as it is sent: the feed's grab ETA (grab_progress.py)
        self.guard.on_move = lambda s, label, kind: self._ui("grab_move", s, label)

    def __getattr__(self, name):
        return getattr(self._v, name)

    def view(self, row, selected):
        """The views' view; the highlighted item's move out planned next (RouteCache.prefer)."""
        p = self.__dict__.get("_pipeline")
        if p is not None:
            p.cache.prefer(selected)
        return self._v.view(row, selected)

    # -------------------------------------------------------------- the session

    def grab(self, item):
        """One approach session (the module's docstring), every arm move through the GuardedArm:
        checked against the chair and its user before it is sent, and logged (move_guard). None
        when refused, nothing moved: grab_why the reason, grab_note the panel's."""
        self.grab_note = ""
        self._v.grab_why = ""
        self._relooked = False
        if self._cfg.get("approach_direct"):  # the grab pipeline, for items with a strategy
            strat = self.pipeline.strategy(item)
            if strat is not None:
                return self.pipeline.run(item, strat)
        return self._session(item)

    def _finish_unfold(self, unfold_path: JointPath, q_now: np.ndarray) -> bool:
        """Smoothly finish any remaining tail of `unfold_path` from `q_now` to its end."""
        q_end = np.asarray(unfold_path.q[-1], dtype=float)
        rem_rad = float(np.max(np.abs(_wrapped(q_end - q_now))))
        if rem_rad <= math.radians(2.0):
            return True
        idx = nearest_point(unfold_path.q, q_now)
        tail = np.asarray(unfold_path.q[idx:], dtype=float).copy()
        if len(tail) < 2:
            tail = np.vstack([q_now, q_end])
        else:
            tail[0] = q_now
            tail[-1] = q_end
        tail = body_layers.unwrap(tail)
        step_dt = np.maximum(
            np.max(np.abs(np.diff(tail, axis=0)), axis=1) / ap.UNFOLD_JOINT_VEL_RAD_S,
            1e-3,
        )
        path = paced_path(tail, np.r_[0.0, np.cumsum(step_dt)])
        if path is None:
            return False
        with self._labelled("line", "drive-in: finish unfold"):
            self._v._execute(path, "drive-in: finish unfold", speed_scale=1.0)
        return True

    def _rewind_unfold(self, unfold_path: JointPath, why: str) -> None:
        """Rewind a partially unfolded arm back to the look-at pose along `unfold_path`."""
        q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
        q_start = np.asarray(unfold_path.q[0], dtype=float)
        if float(np.max(np.abs(_wrapped(q_now - q_start)))) <= math.radians(2.0):
            return
        rev = back_along(unfold_path, q_now, joint_speed=ap.UNFOLD_JOINT_VEL_RAD_S)
        if rev is not None:
            with self._labelled("line", why):
                self._v._execute(rev, why, speed_scale=1.0)

    def _direct_drive(self, item, fwd, q0, need, goal=None, unfold_path=None):
        """(the drive-in's ChairDrive, how it ended) for the direct route: the chair in by `need`
        (+ routes.DIRECT_DRIVE_EXTRA_M). When `unfold_path` is provided and passes the coupled
        (arm, chair) collision check, the arm smoothly unfolds along it tied to filtered chair
        driving velocity over the first 75% of the drive-in; otherwise the arm holds q0 and rides
        with the chair. (None, why) when the chair can't go far enough, nothing moved."""
        v, log = self._v, self._log
        self._unfold_done = False
        self._last_unfold_u = 0.0
        v._ctx.checkpoint()
        room, room_why = ap.chair_room(v._front, self._cfg, fwd, self.p)
        b_goal = need + routes.DIRECT_DRIVE_EXTRA_M if goal is None else float(goal)
        b_unfold = max(ap.UNFOLD_MIN_SPAN_M, ap.UNFOLD_FRAC * b_goal)
        use_unfold = unfold_path is not None and hasattr(v._arm, "stream")
        check = SimCorridor(
            v._front, self._cfg, fwd, q0, self.min_clear, self.forearm,
            forearm_goal_m=self.guard.forearm_goal_m,
        )  # fmt: skip
        try:
            ride = None
            if use_unfold:
                body_ok = self.guard.measure(unfold_path.q, checkpoint=v._ctx.checkpoint)
                if not body_ok.ok:
                    log.info(
                        f"direct: velocity-coupled unfold skipped (body check: {body_ok.why}); "
                        "holding look-at during drive-in"
                    )
                    use_unfold = False
                else:
                    ride = ap.coupled_unfold_check(
                        unfold_path.q,
                        b_goal + cf.MARGIN_COLLISION_M,
                        b_unfold,
                        check.clearance,
                        self.min_clear,
                        checkpoint=v._ctx.checkpoint,
                    )
                    if not ride.ok or ride.b_max < need + cf.MARGIN_COLLISION_M:
                        log.info(
                            f"direct: velocity-coupled unfold clear only to "
                            f"{ride.b_max * 100:.0f} cm ({ride.why}); holding look-at during "
                            "drive-in"
                        )
                        use_unfold = False
                        ride = None
            if ride is None:
                ride = ap.ride_check(
                    q0,
                    b_goal + cf.MARGIN_COLLISION_M,
                    check.clearance,
                    self.min_clear,
                    checkpoint=v._ctx.checkpoint,
                )
        finally:
            check.close()
        v._ctx.checkpoint()
        b_contact = ride.b_max if ride.why else math.inf
        stop = min(b_goal, room, b_contact - cf.MARGIN_COLLISION_M)
        b_unfold = max(ap.UNFOLD_MIN_SPAN_M, ap.UNFOLD_FRAC * stop)
        log.info(
            f"direct: the {item.cls} is {need * 100:.0f} cm past the guided route's reach: the "
            f"chair drives in, stopping at {stop * 100:.0f} cm (room {room * 100:.0f} cm"
            f"{': ' + room_why if room_why else ''}; "
            f"{'unfolding over first ' + f'{b_unfold * 100:.0f} cm, ' if use_unfold else ''}"
            f"arm clear to {ride.b_max * 100:.0f} cm{': ' + ride.why if ride.why else ''})"
        )
        if stop < need:
            why = room_why if stop == room else (ride.why or "the grab window")
            return None, (
                f"direct: the {item.cls} is {need * 100:.0f} cm past the guided reach and "
                f"the chair can drive only {max(stop, 0.0) * 100:.0f} cm in ({why})"
            )
        d = ap.ChairDrive(
            self._odom_now()[0], b_contact, stop, self.p.grab_ready, b_need=need,
            limits=self.p.drive_limits, auto_grab=self.p.auto_grab, grab_range=self.p.grab_range,
        )  # fmt: skip
        active_unfold = unfold_path if use_unfold else None
        out = self.drive_in(
            d,
            item,
            allow_overshoot=(goal is None),
            unfold_path=active_unfold,
            b_unfold=b_unfold if use_unfold else None,
        )
        if active_unfold is not None:
            if out in (GRAB, "overshot"):
                q_now = np.asarray(v._arm.raw_joints(), dtype=float)
                if self._last_unfold_u >= 0.995 or self._finish_unfold(active_unfold, q_now):
                    self._unfold_done = True
            else:
                self._rewind_unfold(active_unfold, "drive-in: rewind unfold")
        return d, out

    def _straight_out(self, item) -> None:
        """Without the chair (the grab pipeline): straight back along the arm's x to where the
        guided route's end is, the item as held (level_carry's line, body-checked), so the carry
        starts outside the fridge; no line: #142's way back is not known here, the arm holds and
        the carry starts from where it is (12-09's direct reach did the same)."""
        v, log, arm = self._v, self._log, self._v._arm
        lv, T_cam_G = v._level, np.asarray(v._T_cam_G, dtype=float)
        q = np.asarray(arm.raw_joints(), dtype=float)
        T_now = lv.cameras(q[None])[0] @ T_cam_G
        x_out = float((lv.cameras(np.asarray(routes.DIRECT_PATH_Q[-1:]))[0] @ T_cam_G)[0, 3])
        x_out = min(x_out, float(T_now[0, 3]))
        p_out = np.array([x_out, T_now[1, 3], T_now[2, 3]])
        knots, why, _ = level_carry(lv, T_cam_G, q, T_now, p_out, 0.0)
        if knots is None or not self.guard.measure(np.array([k[1] for k in knots])).ok:
            log.warning(f"pipeline: no straight way out ({why or 'the body check'}): the carry "
                        "from here")  # fmt: skip
            return
        path = line_joint_path(knots, q, DIRECT_IN_SPEED_MPS, CARRY_JOINT_SPEED_RAD_S)
        if path is not None:
            with self._labelled("line", "pipeline: straight out"):
                v._execute(path, "pipeline: straight out", speed_scale=1.0)

    def recorder(self):
        """A JointRecorder of the arm (the grab's way back if it stops after moving)."""
        return JointRecorder(self._v._arm, self._log)

    @staticmethod
    def moved(grec) -> bool:
        return _moved([(r[0], r[1]) for r in grec.rec])

    def _ui(self, name, *args, **kw) -> None:
        """The UI's chair guide `name` (shelf_io.RosIo's show_drive(target_m, now_m),
        show_backoff(remaining_m, fridge_m), clear_guide(); drive_guide.py), when the io has it;
        nothing otherwise. Our own screens keep the panel (panel=False: the guide is drawn on the
        feed only). A failure is logged, never raised: the panel must not stop the arm."""
        fn = getattr(self._io, name, None)
        if not callable(fn):
            return
        try:
            fn(*args, **kw)
        except TypeError:  # an io without the panel keyword
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001
                self._log.warning(f"ui: {name} failed ({exc!r})")
        except Exception as exc:  # noqa: BLE001
            self._log.warning(f"ui: {name} failed ({exc!r})")

    def _front_m(self, front=None):
        """base_link's distance (m) from the fridge front (`front`, else the one the arm sees now),
        along the front's normal: the chair guides' frame (drive_guide.py: the chair assumed square
        to the fridge). None when TF has no base_link."""
        front = getattr(self._v, "_front", None) if front is None else front
        if front is None:
            return None
        try:
            T_base_S = np.asarray(self._v._lookup(self.base_frame, rammp_arm.FRAME), dtype=float)
        except Exception:  # noqa: BLE001
            return None
        R = T_base_S[:3, :3]
        p_base_S = -R.T @ T_base_S[:3, 3]  # base_link's origin in arm_mount
        n = np.asarray(front["normal"], dtype=float).copy()
        n[2] = 0.0
        n /= max(float(np.linalg.norm(n)), 1e-9)
        return float((np.asarray(front["origin"], dtype=float) - p_base_S)[:2] @ n[:2])

    # -------------------------------------------------------------- the grab pipeline

    @property
    def pipeline(self):
        p = self.__dict__.get("_pipeline")
        if p is None:
            from .pipeline import Pipeline

            p = self.__dict__["_pipeline"] = Pipeline(self)
        return p

    def prepare(self, rows, order) -> dict:
        """The views' prepare, then (approach_direct) every item's move out planned in a thread
        (pipeline.Pipeline.prepare)."""
        why = self._v.prepare(rows, order)
        if self._cfg.get("approach_direct"):
            items = [i for r in rows if not why.get(r.row_id) for i in r.items]
            self.pipeline.prepare(items)
        return why

    def close(self) -> None:
        """The run's end: the route cache stopped, then the views' close."""
        p = self.__dict__.get("_pipeline")
        if p is not None:
            p.cache.stop()
        self._v.close()

    def _tied_lookats(self) -> list:
        """[(k, Goal)]: the best-ranked goal of each other look-at candidate no more shifted than
        the chosen one (arm_views' ranking, level.shift_rank: ties included), in rank order; a goal
        of the same candidate left out (the line holds the camera's orientation, which the
        candidate sets)."""
        from . import level as lvl

        v = self._v
        cur = getattr(v, "lookat_chosen", None)
        if cur is None:
            return []
        ranked = getattr(v, "lookat_ranked", [])
        k_cur = next((k for g, k, *_ in ranked if g is cur), None)
        out, seen = [], {k_cur}
        for g, k, *_ in ranked:
            if g is cur or k in seen or lvl.shift_rank(g.shift) > lvl.shift_rank(cur.shift):
                continue
            seen.add(k)
            out.append((k, g))
        return out

    def _to_lookat(self, g, why: str) -> bool:
        """To look-at goal g by a checked joint plan (level.plan_lookat, the guard's); True if it
        moved (lookat_chosen is g then)."""
        from . import level as lvl
        from .obstacles import fridge_boxes

        v, log = self._v, self._log
        plan = lvl.plan_lookat(
            v._arm, v._level, None, None, v._arm.raw_joints(), fridge_boxes(v._front, self._cfg),
            v._lookat_speed_scale(), log, free_ik=False, goals=[g], curobo_ik=False,
        )  # fmt: skip
        if not plan.success:
            log.info(f"approach: no checked move back to {lvl.goal_text(g)}: {plan.message}")
            return False
        label = f"approach: back to another look-at, {lvl.goal_text(g)}"
        log.info(f"{label}: {why}")
        with self._labelled("plan", label):
            v._execute(plan, label, v._lookat_speed_scale())
        v.lookat_chosen = g
        return True

    def _relook(self, why: str) -> bool:
        """Once per grab, when the way to the intermediate or the ride with the chair is refused
        for the fridge's boxes: back to another look-at camera pose no more shifted than this one
        (_tied_lookats: the least camera shift, then its rank), by a checked joint plan, for the
        line from there. Twin a11a104: from the look-at shifted 10 cm to the hinge side the line
        passed 1.0 cm from the door; twin run 28 (185af02): candidate 4 tied candidate 6 on 0.05 m
        and ranked first, and the ride from its line had the bracelet 23 mm off the door in
        cuRobo's spheres; candidate 6's line works (run 26). True if it moved."""
        from . import level as lvl

        if getattr(self, "_relooked", True) or "fridge_peering_" not in why:
            return False
        others = self._tied_lookats()
        if not others:
            return False
        self._relooked = True
        _, g = min(others, key=lambda kg: lvl.shift_rank(kg[1].shift))  # stable: rank order
        return self._to_lookat(g, f"the way to the intermediate was refused ({why})")

    def _ride_depth(self, item, q, fwd, target, b_max, ride_clear) -> tuple[float, str]:
        """(b, how): how far in the chair would stop (as _session works it out: the gripper at the
        pre-grasp distance, the grab's window, MARGIN_COLLISION_M short of where the arm riding
        with the chair meets the fridge) if the approach started from look-at joints q, by the
        straight line; -inf when that line can't be followed. Checked on the sim, nothing moved."""
        v = self._v
        check = SimCorridor(
            v._front, self._cfg, fwd, q, self.min_clear, self.forearm,
            getattr(v, "_level", None), self.guard.forearm_goal_m,
        )  # fmt: skip
        try:
            p_tool, R_tool = check.tool_pose(q)
            line, why = ap.intermediate_line(p_tool, R_tool, target, v._front, self.p)
            if line is None:
                return -math.inf, f"no line ({why})"
            c = ap.corridor(line, 0.0, self.p, check.ik, check.clearance, self.min_clear, b_max=0.0)
            if not (c.ok and c.s_max >= line.s_end - 0.005):
                return -math.inf, f"the line can't be followed ({c.why or 'IK lost along it'})"
            ride = ap.ride_check(
                c.joints[-1][1], b_max + cf.MARGIN_COLLISION_M, ride_clear(check.clearance),
                self.min_clear,
            )  # fmt: skip
        finally:
            check.close()
        b_ready = max(
            0.0, ap.pregrasp_b(v._front, line.at(line.s_end), target, fwd, self.p.pregrasp)
        )
        b_contact = ride.b_max if ride.why else math.inf
        b = min(b_ready, b_max, b_contact - cf.MARGIN_COLLISION_M)
        return b, f"the chair stops {b * 100:.1f} cm in" + (
            f" ({ride.why})" if b == b_contact - cf.MARGIN_COLLISION_M else ""
        )

    def _deeper_lookat(self, item, fwd, target, above, b_max) -> bool:
        """At Grab, before anything moves, with the chair driving in: the line and the ride from
        this look-at and from each tied one (_tied_lookats), checked on the sim (_ride_depth); back
        to the one the chair goes deepest from (by DEEPER_LOOKAT_M; else this one, then the rank),
        once per grab. The look-at is chosen at the scan, before any item is known; how deep the
        chair can go decides how far the pre-grasp move reaches back toward the lap (twin run 33,
        6e92832: candidate 4's ride stopped at 16.1 cm for the bracelet at the door, every
        pre-grasp 9.5-9.8 cm from the lap; run 31, candidate 6 at the same park: 28.1 cm). True
        if it moved."""
        from . import level as lvl

        v, log = self._v, self._log
        cur = getattr(v, "lookat_chosen", None)
        if getattr(self, "_relooked", True) or cur is None or not self.p.base_enabled:
            return False
        others = self._tied_lookats()
        if not others:
            return False
        ride_clear = self._with_grab_start(item, fwd, above)
        q_cur = np.asarray(v._arm.raw_joints(), dtype=float)
        tries = [(None, cur, q_cur)] + [(k, g, np.asarray(g.q, dtype=float)) for k, g in others]
        depths = []
        for k, g, q in tries:
            if hasattr(v, "_ctx"):
                v._ctx.checkpoint()
            b, how = self._ride_depth(item, q, fwd, target, b_max, ride_clear)
            depths.append(b)
            log.info(
                "approach: from "
                + ("this look-at" if k is None else f"look-at candidate {k}")
                + f", {lvl.goal_text(g)}: {how}"
            )
        best = max(range(len(tries)), key=lambda i: (depths[i], -i))
        if best == 0 or depths[best] < depths[0] + DEEPER_LOOKAT_M:
            return False
        self._relooked = True
        _, g, _ = tries[best]
        return self._to_lookat(
            g,
            f"the chair goes {depths[best] * 100:.1f} cm in from it, "
            + (
                f"{depths[0] * 100:.1f} from this one"
                if math.isfinite(depths[0])
                else "this one's line can't be followed"
            ),
        )

    def home(self) -> None:
        """Shelf view's home (the views' own: the look-at reversed, or a planned move to
        home_joints_rad; every leg through the guard). Holding an item the carry did not bring
        level to home's tool point (no carry, or none passed): said plainly first, with how far
        the item will be tilted at home (twin park sweep 7e6f540: 86 deg, the can still in the
        pads at home)."""
        held, self._held = getattr(self, "_held", None), None
        if held is not None:
            self._log.warning(
                f"home: the arm goes home holding the {held.cls}, not carried level: every leg is "
                f"body-checked, none is levelled; at home the {held.cls} is tilted "
                f"{self._home_tilt()} from now"
            )
        if self._base is None:
            return self._v.home()
        return self._home_driving()

    def _home_driving(self) -> None:
        """Alex 12-09: "as soon as I exit let me drive". The views' home in a thread while the
        stick drives the chair as in ENABLED (forwarded in SHARED, as the carry does); returns once
        the arm is home and the stick has been centred CARRY_CENTRED_S (shelf view's hand-back
        then follows at once). The home's own error is raised after the chair has stopped."""
        import threading

        from .shelf_view import EXITING

        v, io, base = self._v, self._io, self._base
        err = {}

        cancel_ev = threading.Event()

        def move():
            try:
                try:
                    v.home(monitor=cancel_ev.is_set)
                except TypeError:
                    v.home()
            except BaseException as exc:  # noqa: BLE001 -- raised below, the chair stopped first
                err["exc"] = exc

        th = threading.Thread(target=move, name="home", daemon=True)
        th.start()
        dt, centred_since = 1.0 / BACK_RATE_HZ, None
        centred_max = float(self._cfg["centred_max"])
        try:
            while True:
                v._ctx.checkpoint()
                why = self._lost()
                if why:
                    raise stopped(why)
                sample, now = io.stick(), time.monotonic()
                sx, sy = (0.0, 0.0) if sample is None else (float(sample[0]), float(sample[1]))
                lin, ang = ap.stick_twist(sx, sy, base.profile())
                base.drive(lin, ang)
                if math.hypot(sx, sy) <= centred_max:
                    centred_since = now if centred_since is None else centred_since
                else:
                    centred_since = None
                arm_done = not th.is_alive()
                if arm_done and (
                    "exc" in err
                    or (centred_since is not None and now - centred_since >= CARRY_CENTRED_S)
                ):
                    break
                io.show(
                    self._plain(
                        EXITING,
                        "Going home: drive now",
                        "Driving" if not arm_done else "Let go of the joystick",
                        "Drive now. The arm is going home."
                        if not arm_done
                        else "Let go to finish.",
                    )
                )
                time.sleep(dt)
        finally:
            cancel_ev.set()
            base.stop()
            if th.is_alive():
                th.join(timeout=5.0)
        if "exc" in err:
            raise err["exc"]

    def _home_tilt(self) -> str:
        lv, home = getattr(self._v, "_level", None), getattr(self._v, "home_joints", None)
        if lv is None or home is None:
            return "an unknown angle (no arm chain or no home_joints_rad)"
        q = np.asarray([self._v._arm.raw_joints(), home], dtype=float)
        ups = lv.cameras(q)[:, 2, :3]  # the vertical in each camera frame: its z row
        c = float(np.clip(ups[0] @ ups[1], -1.0, 1.0))
        return f"{math.degrees(math.acos(c)):.0f} deg"

    def _refused(self, why: str, note: str = "") -> None:
        """A refusal for shelf view: `why` logged and its grab_why; the panel's note `note`, else
        refusal_note's for its reason, else shelf view's own ("Can't reach the ...")."""
        self.grab_note = note or refusal_note(why)
        self._v.grab_why = why

    def _labelled(self, kind, label):
        from contextlib import nullcontext

        lab = getattr(self._v._arm, "labelled", None)
        return nullcontext() if lab is None else lab(kind, label)

    def _session(self, item):
        v, io, log = self._v, self._io, self._log
        arm = v._arm
        self.aimed = None
        centre = getattr(v, "_twitch_centre", None)
        if centre is not None:  # a pan twitch held at the selection: back to the look-at's end
            centre()
        T_base_S = v._lookup(self.base_frame, rammp_arm.FRAME)
        fwd = ap.forward_in(T_base_S[:3, :3].T)
        ee = arm.ee_state()
        R_tool = Rotation.from_quat(ee.orientation).as_matrix()
        p_tool = np.asarray(ee.position) + R_tool @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        # 1 the intermediate: straight from the look-at toward the grasp point, the look-at's
        # orientation held, ending in front of the fridge's front
        target, above = self._target(item)
        line, why = ap.intermediate_line(p_tool, R_tool, target, v._front, self.p)
        if line is None:
            log.warning(f"approach: no line to {item.item_id}: {why}")
            self._refused(f"no line to it: {why}")
            return None
        # 2 the chair's window: where the grab reaches the item (can_reach), within its room
        room, room_why = ap.chair_room(v._front, self._cfg, fwd, self.p)
        yaw_why = ap.chair_yaw_ok(v._front, fwd, self.p)
        if not self.p.base_enabled:
            room, room_why = 0.0, "approach_chair off"
        elif yaw_why:
            room, room_why = 0.0, yaw_why
        b_need, b_max, why = self._window(item, fwd, room, above)
        if b_need is None:
            log.warning(f"approach: the grab can't reach {item.item_id}: {why}; {room_why}")
            if self._cfg.get("grab_mode") == "grasp":
                from . import shelf_grab

                log.info(f"approach: {shelf_grab.above_note(item, v._front, self._cfg, above)}")
            self._refused(f"the grab can't reach it: {why}; {room_why}")
            return None
        # a tied look-at the chair goes deeper from: there first, and the approach from there
        if self._deeper_lookat(item, fwd, target, above, b_max):
            return self._session(item)
        # 3 checked on the sim before anything moves: the line, then the arm riding with the
        # chair (its joints held at the line's end) as the chair drives in to b_max
        q_back = np.asarray(arm.raw_joints(), dtype=float)  # the look-at: where back returns
        b_ride = b_max + cf.MARGIN_COLLISION_M  # past where it stops: a chair's overrun checked too
        # the ride also stops where the grab's planner would refuse to start from (its spheres in
        # the grab's own world, shelves included): the grab starts from the joints the ride holds
        ride_clear = self._with_grab_start(item, fwd, above)
        check = SimCorridor(
            v._front,
            self._cfg,
            fwd,
            q_back,
            self.min_clear,
            self.forearm,
            getattr(v, "_level", None),
            self.guard.forearm_goal_m,
        )
        ride = None
        try:
            t0 = time.monotonic()
            c = ap.corridor(line, 0.0, self.p, check.ik, check.clearance, self.min_clear, b_max=0.0)
            line_ok = c.ok and c.s_max >= line.s_end - 0.005
            if line_ok:
                ride = ap.ride_check(
                    c.joints[-1][1], b_ride, ride_clear(check.clearance), self.min_clear
                )
        finally:
            check.close()
        log.info(
            f"approach: intermediate {line.s_end * 100:.0f} cm toward {item.item_id}; chair room "
            f"{room * 100:.0f} cm ({room_why}), the grab reaches with it {b_need * 100:.0f}-"
            f"{b_max * 100:.0f} cm in; line {'clear' if line_ok else 'NOT FOLLOWABLE'} to "
            f"{c.s_max * 100:.0f} cm, min clearance {c.min_clear * 100:.1f} cm ({c.where}); "
            f"{time.monotonic() - t0:.2f} s"
        )
        planned, kind = None, "line"
        if line_ok:  # the checked joints, run as they are (line_joint_path)
            planned = line_joint_path(c.joints, q_back, self.p.speed)
            if planned is None:
                log.warning("approach: refused, nothing moved: the line has no length")
                self._refused("the line has no length")
                return None
        else:
            # a low item (the straight tool line out of the look-at folds the elbow to its limit),
            # or the line passes over the user's forearm (twin 12-08 chair repro: the elbow 2.5 cm
            # over it): ONE move to the same intermediate pose instead, to the joints of a local
            # IK goal on the look-at's branch (never cuRobo's own IK), by cuRobo's plan_to_joints
            # or a joint path that keeps the elbow up, whichever clears everything
            log.info(
                f"approach: the straight line to the intermediate can't be followed "
                f"({c.why or 'IK lost along it'}): one planned move to it instead"
            )
            planned, why, kind = self._plan_intermediate(line, q_back, fwd)
            if planned is None and self._relook(f"{c.why}; {why}"):
                return self._session(item)  # the line and the intermediate from there
            if planned is None:
                log.warning(f"approach: refused: no planned move to the intermediate: {why}")
                self._refused(
                    f"no move to the intermediate: {why}",
                    "Can't reach without passing over your arm"
                    if _users_forearm(why) or _users_forearm(c.why or "")
                    else "",
                )
                return None
            check = SimCorridor(
                v._front,
                self._cfg,
                fwd,
                planned.q[-1],
                self.min_clear,
                self.forearm,
                forearm_goal_m=self.guard.forearm_goal_m,
            )
            try:
                ride = ap.ride_check(
                    planned.q[-1], b_ride, ride_clear(check.clearance), self.min_clear
                )
            finally:
                check.close()
        # where the chair stops: the gripper at the pre-grasp distance, or as near it as the
        # grab's window and the chair's room allow (both already short of contact: the window's
        # near side is the grab's reach, the room keeps approach_chair_margin_m), and the fence
        # MARGIN_COLLISION_M short of where the held arm meets the fridge (the ride check)
        p_end = line.at(line.s_end)
        b_ready = max(0.0, ap.pregrasp_b(v._front, p_end, target, fwd, self.p.pregrasp))
        tol = self.p.grab_ready  # "Grab ready" this close to where it stops
        b_contact = ride.b_max if ride.why else math.inf
        b_goal = min(b_ready, b_max, b_contact - cf.MARGIN_COLLISION_M)
        short = b_ready - b_goal
        path = "the straight line" if kind == "line" else "ONE PLANNED MOVE"
        log.info(
            f"approach: to the intermediate by {path}; riding with the chair: clear to "
            f"{ride.b_max * 100:.0f} cm ({ride.why or 'all of it'}; min clearance "
            f"{ride.min_clear * 100:.1f} cm, {ride.where}); the gripper at the pre-grasp "
            f"distance with the chair {b_ready * 100:.0f} cm in; it stops at {b_goal * 100:.0f} "
            f"cm"
            + (
                f", {short * 100:.0f} cm short of the pre-grasp distance "
                f"({ride.why if b_goal == b_contact - cf.MARGIN_COLLISION_M else 'the grab window'}"
                f"): #142's planned move to the pre-grasp covers the rest"
                if self.p.base_enabled and short > tol
                else ""
            )
        )
        if self.p.base_enabled and b_goal < b_need:
            if b_ready >= b_need and self._relook(ride.why):
                return self._session(item)  # the line and the ride from the other look-at
            why = (
                f"the grab reaches {item.item_id} only with the chair {b_need * 100:.0f} cm in, "
                f"past the pre-grasp distance ({b_ready * 100:.0f} cm)"
                if b_ready < b_need
                else f"the arm, riding with the chair, meets the fridge before the grab reaches "
                f"{item.item_id} ({ride.why})"
            )
            log.warning(f"approach: refused, nothing moved: {why}")
            self._refused(why)
            return None
        # 4 to the intermediate, by itself, as ONE joint trajectory: the joints just checked are
        # the joints sent (the guard checks them again, logged); Exit or held sideways stops it
        # and it backs out along them
        turn = av.path_turn(planned.q)
        if turn > self.max_turn:
            log.warning(
                f"approach: refused, nothing moved: a joint turns {math.degrees(turn):.0f} deg "
                f"to the intermediate (approach_max_joint_turn_deg "
                f"{math.degrees(self.max_turn):.0f})"
            )
            self._refused(f"a joint turns {math.degrees(turn):.0f} deg to the intermediate")
            return None
        self.guard.last_refused = ""
        try:
            out = self._run_in(planned, item, f"approach: to the intermediate ({kind})", kind)
        except EngineError:
            if not self.guard.last_refused:  # not the guard's refusal: it moved; it goes up
                raise
            log.warning(f"approach: refused, nothing moved: {self.guard.last_refused}")
            self._refused(self.guard.last_refused)
            return None
        if out == "arrived":
            self._settle()
        f2 = None
        if out == "arrived":
            if self.p.base_enabled:
                # 5 the drive-in: the arm holds its joints and rides with the chair; the stick
                # drives the chair as in ENABLED, up to the pre-grasp distance
                f2 = ap.ChairDrive(
                    self._odom_now()[0],
                    b_contact,
                    b_goal,
                    tol,
                    b_need=b_need,
                    limits=self.p.drive_limits,
                    auto_grab=self.p.auto_grab,
                    grab_range=self.p.grab_range,
                )
                out = self.drive_in(f2, item)
                b = f2.chair_progress()
            else:  # approach_chair off: the grab reaches from here (_window): straight to it
                out, b = GRAB, 0.0
            self.last = {
                "line_m": round(line.s_end, 3),
                "chair_m": round(b, 3),
                "ended": out,
                "line_min_clear_m": round(c.min_clear, 3),
                "ride_min_clear_m": round(ride.min_clear, 3),
                "ride_clear_to_m": round(ride.b_max, 3),
                "pregrasp_chair_m": round(b_ready, 3),
                "stop_chair_m": round(b_goal, 3),
            }
            if out == GRAB:
                grec = JointRecorder(arm, self._log)  # the grab's joints: its way back
                try:
                    got = self._grab_here(item, fwd, b, grec)
                except EngineError as exc:
                    if getattr(exc, "error_code", "") != "grab_failed" or not _moved(
                        [(r[0], r[1]) for r in grec.rec]
                    ):
                        raise
                    self._grab_stopped(item, grec, exc)
                    if f2 is not None and abs(f2.chair_progress()) > self.p.base_home_tol:
                        self._wheels_back(
                            f2, item, lambda b, _: b <= self.p.base_home_tol, home=True
                        )
                    self._back_to_look(planned)
                    io.warn(f"approach: the grab of {item.item_id} stopped: backed out to the look")
                    return {"ended": "exit", "why": "grab_failed"}
                if got is not None:
                    got = dict(got)
                    got.update(approach=self.last, chair_moved_m=round(b, 3))
                    if got.get("executed") is not False:
                        if f2 is not None:
                            self.retreat(item, fwd, b, got, f2)
                        else:
                            self._retreat_arm(item, got, grec, planned)
                        got["home_after"] = True  # shelf_view: home (unless carried), hand back
                        self._held = None if got.get("carried") else item
                    return got
                io.warn(f"approach: the grab of {item.item_id} was refused: backing out")
                self._refused(getattr(v, "grab_why", "") or "the grab was refused")
                v._front = ap.shifted_front(v._front, b * fwd)  # where it was, the chair at 0
                out = EXIT_BACK
        # the way back, every leg a joint path the arm has just been on, reversed (a Cartesian
        # stream back lets the 7-DoF arm drift in its null space: twin cp3, the upper arm on the
        # seat): the aim reversed, the chair home with the arm held still, the line reversed
        self._unaim()
        if f2 is not None and abs(f2.chair_progress()) > self.p.base_home_tol:
            io.info("approach: the chair backs out on the stick, the arm still")
            self._wheels_back(f2, item, lambda b, _: b <= self.p.base_home_tol, home=True)
        io.info("approach: back to the look-at")
        self._back_to_look(planned)
        # shelf_view: "exit" goes on to its exit (home, hand-back); "back" to choosing again
        return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}

    def _aim(self, item):
        """The camera turned from where it is toward the item's centre for the last look: ONLY a
        small turn by the arm chain's local IK (level.Level.goals: J1 held first, then the plain
        local IK; the first that turns no joint too far and passes the guard), at most
        AIM_MAX_DEG of camera and AIM_MAX_JOINT_DEG of any joint, sent as one short min-jerk
        joint move (body-checked by the guard). Never a cuRobo plan or its own IK
        (chair 12-08: the aim from a folded arm, "no local IK goal (J4 at -142 deg)", planned by
        cuRobo's IK, came close to the user). None: already within AIM_TOL_DEG, too far, no local
        goal or refused (logged; the last look runs from here)."""
        from . import geometry as geo
        from . import items as itm
        from . import poses
        from . import twitch as tw

        v, log, arm = self._v, self._log, self._v._arm
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        T_S_G = geo.make_transform(R, np.asarray(ee.position) + R @ [0.0, 0.0, rammp_arm.TOOL_Z])
        T_S_cam = T_S_G @ geo.invert_transform(v._T_cam_G)
        up = itm.front_basis(v._front)[1][:, 2]
        try:
            R_cam = poses.look_at(T_S_cam[:3, 3], np.asarray(item.center, dtype=float), up)
        except ValueError as exc:
            log.warning(f"approach: no aim at {item.item_id}: {exc}")
            return None
        turn = float(np.degrees(Rotation.from_matrix(R_cam @ T_S_cam[:3, :3].T).magnitude()))
        if turn < AIM_TOL_DEG:
            log.info(f"approach: the camera already looks at {item.item_id} ({turn:.1f} deg)")
            return None
        if turn > AIM_MAX_DEG:
            log.info(
                f"approach: no aim: {item.item_id} is {turn:.0f} deg off the camera's axis (a "
                f"local turn is at most {AIM_MAX_DEG:g}); the last look from here"
            )
            return None
        lv = getattr(v, "_level", None)
        if lv is None:
            log.info("approach: no aim: no arm chain for a local IK; the last look from here")
            return None
        q_now = np.asarray(arm.raw_joints(), dtype=float)
        T_aim = geo.make_transform(R_cam, T_S_cam[:3, 3])
        goals = lv.goals(T_aim, q_now) if hasattr(lv, "goals") else []
        if not goals:  # (a Level without goals(): its one goal)
            q_goal, why = lv.goal(T_aim, q_now)
            if q_goal is None:
                log.info(f"approach: no aim: no local IK goal ({why}); the last look from here")
                return None
            goals = [("the local IK", np.asarray(q_goal, dtype=float))]
        whys = []
        for name, q_goal in goals:  # J1 held first: the arm's branch (level.Level.goals)
            change = float(np.degrees(np.max(np.abs(np.asarray(q_goal) - q_now))))
            if change > AIM_MAX_JOINT_DEG:
                whys.append(
                    f"{name} turns a joint {change:.0f} deg (at most {AIM_MAX_JOINT_DEG:g})"
                )
                continue
            dur = max(AIM_MIN_S, math.radians(change) / AIM_JOINT_SPEED_RAD_S)
            pts = tw.min_jerk(q_now, q_goal, dur)
            plan = JointPath(True, "", *(np.array([p[k] for p in pts]) for k in range(3)))
            try:
                self._run(plan, f"approach: the aim ({name})", "aim")
            except EngineError as exc:
                if "refused:" not in str(exc):
                    raise
                whys.append(f"{name}: {exc}")
                continue
            break
        else:
            log.warning(f"approach: no aim ({'; '.join(whys)}); the last look from here")
            return None
        log.info(
            f"approach: the camera turned {turn:.1f} deg to look at {item.item_id} (local IK, "
            f"joints at most {change:.1f} deg)"
        )
        self._settle()
        return plan

    def _unaim(self):
        """The aim move reversed (back to the line's end), if there was one."""
        aimed, self.aimed = self.aimed, None
        if aimed is not None:
            q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
            self._run(
                av.same_turn(av.reverse_plan(aimed), q_now), "approach: the aim, reversed", "aim"
            )

    def _back_to_look(self, planned):
        """Back to the look-at along the joint path the arm went out by (the line's or the planned
        move's), from the point of it nearest where the arm is (all of it from the intermediate,
        less after an Exit part way): back_along, at approach_exit_speed_mps /
        approach_speed_mps of its pace."""
        q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
        back = back_along(planned, q_now, self.p.speed / max(self.p.exit_speed, 1e-3))
        if back is None:
            return
        self._run(av.same_turn(back, q_now), "approach: back to the look-at", "back-out")

    def _retreat_arm(self, item, got, grec, planned):
        """After the grab's lift, the arm alone (approach_chair off), every leg a joint trajectory
        through joints the arm has just been on (no Cartesian stream: twin cp3): the grab's own
        recording reversed (approach.grab_return: the raise down to GRAB_LIFT_M over the grasp,
        holding the item, then the push and the planned move to the pre-grasp reversed with that
        lift kept inside the fridge), then the intermediate back to the look-at (the line or the
        planned move, reversed). Shelf view's exit then goes home (the look-at reversed). A stop
        on any leg: its relief, then the arm holds (EngineError)."""
        v, log = self._v, self._log
        if grec.error:
            raise stopped(f"retreat: the grab's joints were not recorded ({grec.error})")
        rec, info = ap.grab_return(
            [r[0] for r in grec.rec],
            [r[1] for r in grec.rec],
            [r[2] for r in grec.rec],
            v._front,
            self._lift(),
        )
        if rec is None:
            raise stopped(f"retreat: no way back with the {item.cls}: {info}")
        log.info(
            f"retreat: the grab's own path reversed: its raise of {info['raise_m'] * 100:.1f} cm "
            f"down to {info['kept_m'] * 100:.1f} cm, then the push and the move to the pre-grasp "
            f"with that lift ({info['offset_deg']:.1f} deg of joints, fading out past the front); "
            f"close seen: {info['close_found']}"
        )
        self._io.info(f"approach: bringing the {item.cls} out")
        self._show_phase(item, "return")
        self._replay(rec, "retreat: the grab, reversed")
        self._unaim()
        self._back_to_look(planned)
        got["retreat"] = info

    def _run(self, path, label, kind="back-out", monitor=None, gripper=None):
        """_execute (the 180-degree guard; the guard's body check, logged as `kind`) at the path's
        own pace; `monitor` as _execute's; `gripper` moves the fingers in parallel (self.arm PR
        #126). A stop part way (the driver aborts, the arm holding where it stopped): RELIEF_S of
        the path back the way it came, then the stop goes up."""
        extra = {} if monitor is None else {"monitor": monitor}
        if gripper is not None:
            params = inspect.signature(self._v._execute).parameters
            if "gripper" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                extra["gripper"] = gripper
        try:
            with self._labelled(kind, label):
                self._v._execute(path, label, speed_scale=1.0, **extra)
        except EngineError as exc:
            if "refused:" in str(exc):  # the guard's: nothing was sent
                raise
            self._relief(path, label)
            raise

    def _relief(self, path, label):
        """RELIEF_S of `path` before where the arm stopped on it, reversed (relief_path); a
        failure here leaves the arm holding (logged)."""
        back = relief_path(path, np.asarray(self._v._arm.raw_joints(), dtype=float))
        if back is None:
            return
        try:
            self._log.warning(f"{label}: stopped; backing {RELIEF_S:g} s the way it came")
            with self._labelled("relief", f"{label}: relief"):
                self._v._execute(back, f"{label}: relief", speed_scale=1.0)
        except Exception as exc:  # noqa: BLE001 -- the stop's own error goes up
            self._log.error(f"{label}: no relief move ({exc!r}): the arm holds")

    def _replay(self, rec, label, paced=False):
        """Send `rec` ((t, joints) as the arm went, joints unwrapped) reversed as one joint
        trajectory at approach_exit_speed_mps / approach_speed_mps of its own pace, shifted by
        whole turns to the driver's wrapped joints (same_turn), through _execute (the
        180-degree guard). Refused (raises, nothing sent) when the arm is more than REPLAY_TOL_RAD
        from where the recording ends. `paced` (the gripper empty): the same joints paced
        trapezoidally at the way back's limits instead (replay_paced: the tool at most
        routes.NEAR_ITEM_MPS, the move out's onto the item, every joint at most LINE_JOINT_RAD_S,
        every way back's)."""
        path = None
        if paced:
            path = replay_paced(rec, getattr(self._v, "_level", None),
                                getattr(self._v, "_T_cam_G", None))  # fmt: skip
        if path is None:
            path = reversed_path(rec, self.p.speed / max(self.p.exit_speed, 1e-3))
        if path is None:
            return
        q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
        path = av.same_turn(path, q_now)
        off = float(np.max(np.abs(np.asarray(path.q[0]) - q_now)))
        if off > REPLAY_TOL_RAD:
            raise stopped(
                f"{label}: the arm is {math.degrees(off):.1f} deg from where it went -- not moving"
            )
        self._log.info(
            f"{label}: {len(path.t)} points over {path.t[-1]:.1f} s, the joints it went by"
        )
        self._run(path, label, "back-out")

    def _wheels_back(
        self,
        f,
        item,
        done,
        home=False,
        front=None,
        remaining=None,
        b_start=None,
        stop_on_done: bool = True,
    ):
        """The chair backs while the stick is pulled back (y past -approach_deadzone), at
        |y| x approach_base_speed_mps at most, and stops when it is let go; the stick's turn and
        forward are not used (or full stick_twist when drive_limits is False). The arm is held
        still: no stream (the driver holds its joints). Returns b (the chair's progress from f's
        anchor, odometry) once done(b, d) is true, d how far it has backed. `home`: braking to stop
        at f's anchor (b = 0). `stop_on_done`: False hands directly into _carry without braking.
        Stale odometry, losing SHARED or a cancel stop the chair (raises). `remaining(b, d)`: how
        far (m) it still has to back, shown on the panel and on the UI's back-off guide."""
        base, p, io, v = self._base, self.p, self._io, self._v
        if base is None or not p.base_enabled:
            return f.chair_progress()
        x0, y0, h0 = f.odom0
        fwd0 = np.array([math.cos(h0), math.sin(h0)])
        dt, v_cmd = 1.0 / BACK_RATE_HZ, 0.0
        name = item.cls.capitalize()
        beat = _Beat(io)
        d_front = self._front_m(front) if remaining is not None else None  # at b_start
        finished = False
        try:
            while True:
                v._ctx.checkpoint()
                got = base.odometry()
                if got is None or got[1] > ODOM_STALE_S:
                    raise stopped("the chair's odometry stopped")
                (x, y, _), _ = got
                b = f.b0 + float(np.array([x - x0, y - y0]) @ fwd0)
                b_start = b if b_start is None else b_start
                if done(b, b_start - b):
                    finished = True
                    return b
                beat(
                    ap.RETREATING,
                    0.0,
                    f"{item.item_id}: backing out, {(b_start - b) * 100:.0f} cm backed",
                )
                why = self._lost()
                if why:
                    raise stopped(why)
                sample = io.stick()
                if not p.drive_limits:
                    # as in normal operation: the stick's twist (forward, back, turn), no cap and
                    # no braking (Alex 12-09: the user goes where they want)
                    sx, sy = (0.0, 0.0) if sample is None else (float(sample[0]), float(sample[1]))
                    v_cmd, w_cmd = ap.stick_twist(sx, sy, base.profile())
                    base.drive(v_cmd, w_cmd)
                else:
                    sy = 0.0 if sample is None else float(sample[1])
                    want = sy * p.base_speed if sy < -p.deadzone else 0.0
                    if home and want < 0.0:
                        want = max(want, -math.sqrt(2.0 * p.base_accel * max(b, 0.0)))
                    # up at base_accel, at once to zero when let go (the MIB brakes on its profile)
                    v_cmd = 0.0 if want == 0.0 else max(want, v_cmd - p.base_accel * dt)
                    base.drive(v_cmd)
                msg = "Backing up" if v_cmd < 0.0 else "Pull back"
                if remaining is not None:
                    left = max(0.0, float(remaining(b, b_start - b)))
                    fridge = None if d_front is None else d_front + (b_start - b)
                    self._ui("show_backoff", left, fridge, panel=False)
                    msg = f"Back {max(1, round(left * 100))} cm"
                panel = msg
                io.show(self._plain(ap.RETREATING, name, msg, panel))
                time.sleep(dt)
        finally:
            if not (finished and not stop_on_done):
                base.stop()
            if remaining is not None:
                self._ui("clear_guide")

    def _plain(self, phase, title, message, panel, buttons=()):
        from .shelf_view import Screen

        return Screen(phase, title=title, hints=(), message=message, buttons=buttons, panel=panel)

    def retreat(self, item, fwd, b_grab, got, f2):
        """After the grab's lift, with the chair (approach_chair): wheels first. The arm is held
        still (no stream, no compensation); pulling the stick back reverses the chair
        (approach_base_speed_mps at most, stopping when let go) until odometry puts the held item
        and the fingertips approach_retreat_clear_m outside the fridge's front. From that tick,
        without stopping, the carry: the stick drives the chair as in ENABLED (stick_twist on the
        MIB's active profile: turning, no extra cap), forwarded in SHARED, while the arm goes to
        home's tool point holding the item's tilt (_carry_move: a local IK goal, checked on the
        body), the fridge's and the door's boxes dropped from cuRobo's world (its seat and user
        layers stay). Done once the
        arm is there and the stick has been centred CARRY_CENTRED_S: shelf view then hands
        driving back (ENABLED). A cancel stops the chair (and the arm's move)."""
        v, log, arm = self._v, self._log, self._v._arm
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p_tool = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        fwd = np.asarray(fwd, dtype=float)
        front_grab = v._front  # as the arm saw it at the grab (the chair b_grab in)
        clear = float(self._cfg["approach_retreat_clear_m"])

        def out_far(depth):
            return depth <= -clear

        def done(b, d):
            return out_far(ap.held_depth(ap.shifted_front(front_grab, d * fwd), p_tool, item))

        d0 = ap.held_depth(front_grab, p_tool, item)
        log.info(
            f"retreat: wheels first: the {item.cls} and the fingertips reach {d0 * 100:.0f} cm "
            f"into the fridge; the chair backs on the stick until they are {clear * 100:.0f} cm out"
        )
        b_out = self._wheels_back(f2, item, done, front=front_grab, stop_on_done=False)
        backed = b_grab - b_out
        v._front = ap.shifted_front(front_grab, backed * fwd)  # where the arm sees it now
        log.info(f"retreat: the {item.cls} is out ({backed * 100:.0f} cm backed): the carry")
        carried = self._carry(item)
        got["retreat"] = {
            "wheels_m": round(backed, 3),
            "clear_m": clear,
            "carried": carried,
        }
        got["carried"] = carried

    def _carry(self, item, planned=None) -> bool:
        """The carry (retreat): the arm to home's tool point, the item's tilt held (_carry_move), in
        a thread; meanwhile the stick drives the chair as in ENABLED, forwarded in SHARED at
        BACK_RATE_HZ. Returns once the arm's move has ended and the stick has been centred
        CARRY_CENTRED_S: True if the arm reached the carry pose. Exit does not stop the driver's
        move (no stop short of a cancel): the arm finishes it; the chair keeps following the stick.
        A cancel stops the chair; losing SHARED stops it (raises). `planned`: () -> _carry_plan's
        answer, found already (the grab pipeline looks for it while the user backs out)."""
        import threading

        v, io, base, log = self._v, self._io, self._base, self._log
        world = getattr(v, "_world", None)
        result = {}
        cancel_ev = threading.Event()

        def move():
            try:
                if cancel_ev.is_set():
                    result["ok"], result["why"] = False, "cancelled"
                    return
                if world is not None:
                    world.push([], "the carry: the fridge's boxes dropped")
                else:
                    v._arm.set_obstacles([])
                if cancel_ev.is_set():
                    result["ok"], result["why"] = False, "cancelled"
                    return
                if planned is None:
                    result["ok"], result["why"] = self._carry_move(item)
                else:  # found while the user backed out (the grab pipeline): run it
                    plan = planned()
                    if cancel_ev.is_set():
                        result["ok"], result["why"] = False, "cancelled"
                        return
                    result["ok"], result["why"] = self._carry_run(
                        item, plan, monitor=cancel_ev.is_set
                    )
            except Exception as exc:  # noqa: BLE001 -- reported; the chair loop goes on
                result["ok"], result["why"] = False, repr(exc)

        th = threading.Thread(target=move, name="carry", daemon=True)
        th.start()
        dt, centred_since = 1.0 / BACK_RATE_HZ, None
        centred_max = float(self._cfg["centred_max"])
        name = item.cls.capitalize()
        beat = _Beat(io)
        try:
            while True:
                v._ctx.checkpoint()
                why = self._lost()
                if why:
                    raise stopped(why)
                sample, now = io.stick(), time.monotonic()
                sx, sy = (0.0, 0.0) if sample is None else (float(sample[0]), float(sample[1]))
                lin, ang = ap.stick_twist(sx, sy, base.profile())
                base.drive(lin, ang)
                if math.hypot(sx, sy) <= centred_max:
                    centred_since = now if centred_since is None else centred_since
                else:
                    centred_since = None
                if io.button() == EXIT:
                    log.warning("carry: Exit: the arm's move to its carry pose can't be cut short")
                arm_done = not th.is_alive()
                if (
                    arm_done
                    and centred_since is not None
                    and now - centred_since >= CARRY_CENTRED_S
                ):
                    break
                beat(
                    ap.RETREATING,
                    100.0 if arm_done else 50.0,
                    f"{item.item_id}: carrying, "
                    + (
                        "the arm home, waiting for the stick to be centred"
                        if arm_done
                        else "the arm moving to its carry pose"
                    ),
                    key=arm_done,
                )
                msg = "Driving" if not arm_done else "Let go of the joystick"
                io.show(
                    self._plain(
                        ap.RETREATING,
                        f"{name}: carrying",
                        msg,
                        f"Drive with the {item.cls}. Let go to finish.",
                    )
                )
                time.sleep(dt)
        finally:
            cancel_ev.set()
            base.stop()
            if th.is_alive():
                th.join(timeout=5.0)
        if result.get("ok"):
            log.info(f"carry: the arm holds the {item.cls} at home's tool point, level")
        else:
            log.warning(f"carry: the arm did not reach its carry pose: {result.get('why', '')}")
            proposed = getattr(self, "_uncertain_carry", None)
            self._uncertain_carry = None
            if proposed is not None and self._confirm_carry(item, proposed):
                path_p, label_p, tilt_p, got_p = proposed
                self.guard.approve_confirmed(path_p.q, got_p, "carry confirmed by user")
                ok, why_c = self._carry_run(item, (path_p, label_p, tilt_p, ""))
                result["ok"], result["why"] = ok, why_c
                if ok:
                    log.info(f"carry: user-confirmed carry finished for {item.cls}")
                else:
                    log.warning(f"carry: user-confirmed carry did not finish: {why_c}")
        return bool(result.get("ok"))

    def _confirm_carry(self, item, proposed) -> bool:
        """Propose an uncertain-clearance carry plan on the UI and ask the user if it is safe to
        continue. Returns True if the user presses Carry home / Retry / Grab, False on Back out /
        Exit / side-hold."""
        from .shelf_view import BACK_OUT, CARRY, EXIT, GRAB, RETRY, Screen

        path, label, _tilt, got = proposed
        v, io, log = self._v, self._io, self._log
        name = item.cls.capitalize()
        # Project proposed carry tool points onto the live wrist feed when arm chain is available
        lv = getattr(v, "_level", None)
        if lv is not None and getattr(v, "_T_cam_G", None) is not None:
            try:
                pts = (
                    lv.cameras(np.asarray(path.q, dtype=float))
                    @ np.asarray(v._T_cam_G, dtype=float)
                )[:, :3, 3]
                self._ui("grab_preview", pts, "trying", "carry", 0, 1, got.why)
            except Exception:  # noqa: BLE001 -- preview is best-effort
                pass
        why_short = got.why or "tight clearance"
        log.warning(f"carry: proposing uncertain plan for user confirmation: {label} ({why_short})")
        hold = ap.SideHold(self.p)
        k = 0
        while True:
            v._ctx.checkpoint()
            lost = self._lost()
            if lost:
                raise stopped(lost)
            now = io.now()
            if k % 10 == 0:
                io.show(
                    Screen(
                        "held",
                        title=name,
                        hints=(),
                        message=f"Check clearance ({why_short})",
                        countdown=hold.countdown(now),
                        buttons=(CARRY, BACK_OUT),
                        panel=f"Check clearance ({why_short})",
                    )
                )
            b = io.button()
            if b in (CARRY, RETRY, GRAB):
                log.info(f"carry: user confirmed safe to continue ({label})")
                return True
            if b in (BACK_OUT, EXIT):
                log.info("carry: user cancelled uncertain carry; arm holds")
                return False
            sample = io.stick()
            if hold.update(sample, now):
                log.info("carry: user held stick sideways to cancel uncertain carry; arm holds")
                return False
            k += 1
            io.sleep(0.05)

    def _carry_move(self, item) -> tuple[bool, str]:
        """The carry's arm move (in _carry's thread): _carry_plan, then the path it found, through
        the guard. (True, '') there; (False, why) with the arm holding the item where it is
        (nothing found or refused: nothing sent)."""
        return self._carry_run(item, self._carry_plan(item))

    def _carry_plan(self, item, stop=lambda: False, route_path=None):
        """(JointPath, label, tilt_deg, '') or (None, '', 0, why): the carry's level way home from
        where the arm is, checked by the guard (measure, remembered: the same path is not checked
        again when it is sent), nothing moved. Tried in order, the first that passes:

          1 level_home: the big joints on their joint line to home's, the wrist holding the
            item's tilt, for each turn about the vertical (yaw_order: the one nearest home's
            own wrist first). Its J4 stays between where it is and home's: never at its limit.
          2 level_carry (as before 12-10): the tool on a straight line to home's tool point, its
            tilt held, each turn in CARRY_YAWS_DEG whose end has a local IK goal.
          3 the joint line to one of those goals, tilting the item at most CARRY_TILT_DEG.

        Each search tries CARRY_YAW_TRIES turns, nearest first; each path paced knot by knot
        (paced_joint_path: the tool at CARRY_SPEED_MPS, a can or a food container's joints at
        CARRY_JOINT_SPEED_CLOSED_RAD_S, a cup's at CARRY_JOINT_SPEED_RAD_S).
        `stop()` true: stops looking (the run is over). Twin park sweep 7e6f540 and run 33
        (6e92832): kept pointing into the fridge at home's tool point the wrist sits by the user;
        turned 15 to 90 deg toward the arm's side it clears. Snorlax 12-09 runs 17 and 24: every
        level_carry turn failed (J4 at -142 deg for the first six, 15 s), then an unlevelled
        home. cuRobo's plan_to_joints is not used: it holds no tilt."""
        from . import twitch as tw

        v, log, arm = self._v, self._log, self._v._arm
        lv, home = getattr(v, "_level", None), getattr(v, "home_joints", None)
        if lv is None or home is None:
            return (
                None,
                "",
                0.0,
                ("no local IK to home (no arm chain or no home_joints_rad): the arm holds"),
            )
        t0 = time.monotonic()
        T_cam_G = np.asarray(v._T_cam_G, dtype=float)
        q_now = np.asarray(arm.raw_joints(), dtype=float)
        T_now = lv.cameras(q_now[None])[0] @ T_cam_G
        T_home = lv.cameras(np.asarray([home], dtype=float))[0] @ T_cam_G
        p_home = T_home[:3, 3]
        up_now = T_now[:3, :3].T @ np.array([0.0, 0.0, 1.0])

        def tilt_deg(qs):
            R = (lv.cameras(np.asarray(qs, dtype=float)) @ T_cam_G)[:, :3, :3]
            ups = np.einsum("nji,j->ni", R, np.array([0.0, 0.0, 1.0]))
            return float(np.degrees(np.max(np.arccos(np.clip(ups @ up_now, -1.0, 1.0)))))

        def found(path, label):
            how = (
                binds_text(lim["binds"], speed, joint_speed, accel)
                if lim.get("binds")
                else f"the tool at most {speed:.2f} m/s, the joints {joint_speed:.2f} rad/s"
            )
            log.info(f"{label}: found in {time.monotonic() - t0:.1f} s; carry: {how}")
            return path, label, tilt_deg(path.q), ""

        self._uncertain_carry = None
        best_uncertain = None  # (clearance_score, path, label, tilt, got)

        def note_uncertain(path, label, got):
            nonlocal best_uncertain
            p_m = float(getattr(got, "person_m", math.inf))
            s_m = float(getattr(got, "seat_m", math.inf))
            f_m = float(getattr(got, "forearm_m", math.inf))
            if p_m <= 0.0 or s_m <= 0.0 or f_m <= 0.0:
                return  # never propose an actual collision (dist <= 0)
            score = min(f_m, p_m - 0.05, s_m)
            if best_uncertain is None or score > best_uncertain[0]:
                best_uncertain = (score, path, label, tilt_deg(path.q), got)

        whys = []
        closed = "cup" not in str(item.cls)  # a cup may hold a drink: its pace as before
        joint_speed = CARRY_JOINT_SPEED_CLOSED_RAD_S if closed else CARRY_JOINT_SPEED_RAD_S
        cfg = self._cfg
        speed = float(cfg.get("carry_speed_mps" if closed else "carry_speed_cup_mps",
                              CARRY_SPEED_MPS))  # fmt: skip
        accel = float(cfg.get("carry_accel_mps2", 0.0))
        lim = {}

        def paced(knots):
            if accel <= 0.0:
                return paced_joint_path(knots, q_now, speed, joint_speed)
            path, lim["binds"] = carry_path(knots, q_now, speed, joint_speed, accel)
            return path

        n_try, k_try = 2 * CARRY_YAW_TRIES, iter(range(2 * CARRY_YAW_TRIES))

        def chip(state, k, why=""):  # the turns tried, as chips in the feed's pill (read-only)
            self._ui("grab_preview", None, state, "carry", k, n_try, why)

        # First choice (Alex 12-09): retrace the exact move-out trajectory in reverse with a
        # level wrist — fast (<0.1 s), familiar, and guaranteed clear of the user/chair.
        # Only use route_path when its start is actually near home (e.g., an overshoot trim that
        # started from an already-unfolded pose must never stop mid-air claiming to be home).
        # Reject if the held item tilts more than 20 deg (prevents dumping containers/cups;
        # falls through to level_home which strictly enforces level wrist at every knot).
        use_rev = False
        if route_path is not None and not stop():
            q_r = np.asarray(getattr(route_path, "q", None), dtype=float)
            if q_r.ndim == 2 and len(q_r) >= 2:
                q_r0 = q_r[0]
                j_off = float(np.max(np.abs(_wrapped(q_r0 - np.asarray(home, dtype=float))[:4])))
                p_r0 = (lv.cameras(q_r0[None])[0] @ T_cam_G)[:3, 3]
                t_off = float(np.linalg.norm(p_r0 - p_home))
                if j_off <= REVERSE_HOME_JOINT_RAD and t_off <= REVERSE_HOME_TOOL_M:
                    use_rev = True
                else:
                    msg = (
                        f"reversed move-out skipped: route start is {math.degrees(j_off):.0f} deg"
                        f" / {t_off * 100:.0f} cm from home"
                    )
                    log.info(f"carry: {msg}; falling through to level_home")
                    whys.append(msg)
        if use_rev:
            knots_rev, why_rev = level_reverse_route(lv, T_cam_G, q_now, route_path)
            if knots_rev is not None:
                path_rev = paced(knots_rev)
                if path_rev is not None:
                    is_cup = str(item.cls).lower() == "cup" or bool(getattr(item, "handle", False))
                    max_rev_tilt = CARRY_TILT_DEG if is_cup else 20.0
                    rev_tilt = tilt_deg(path_rev.q)
                    if rev_tilt > max_rev_tilt:
                        whys.append(
                            f"reversed move-out: tilts {rev_tilt:.0f} deg (> {max_rev_tilt:.0f})"
                        )
                    else:
                        got_rev = self.guard.measure(path_rev.q, remember=True)
                        p_m = float(getattr(got_rev, "person_m", math.inf))
                        s_m = float(getattr(got_rev, "seat_m", math.inf))
                        f_m = float(getattr(got_rev, "forearm_m", math.inf))
                        if got_rev.ok:
                            return found(
                                path_rev, f"carry: reversed move-out, the {item.cls} level"
                            )
                        if p_m >= 0.08 and s_m >= 0.005 and f_m >= 0.020:
                            try:
                                self.guard.approve_confirmed(
                                    path_rev.q, got_rev, "reversed move-out carry (>=2 cm clear)"
                                )
                                return found(
                                    path_rev, f"carry: reversed move-out, the {item.cls} level"
                                )
                            except Exception:  # noqa: BLE001 -- fall through to level_home
                                pass
                        note_uncertain(
                            path_rev, f"carry: reversed move-out, the {item.cls} level", got_rev
                        )
                        whys.append(f"reversed move-out: {got_rev.why}")
            else:
                whys.append(f"reversed move-out: {why_rev}")

        for yaw in yaw_order(T_now[:3, :3], T_home[:3, :3])[:CARRY_YAW_TRIES]:
            if stop():
                return None, "", 0.0, "stopped"
            k = next(k_try)
            chip("trying", k)
            knots, why = level_home(lv, T_cam_G, q_now, home, yaw)
            if knots is None:
                whys.append(f"home's joints, {yaw:+d} deg: {why}")
                chip("rejected", k, why)
                continue
            path = paced(knots)
            got = self.guard.measure(path.q, remember=True)
            p_m = float(getattr(got, "person_m", math.inf))
            s_m = float(getattr(got, "seat_m", math.inf))
            f_m = float(getattr(got, "forearm_m", math.inf))
            if got.ok:
                chip("accepted", k)
                return found(
                    path, f"carry: home's joints, the {item.cls} level, turned {yaw:+d} deg"
                )
            # Fast safe carry (Alex 12-09): after user backed 20 cm out of fridge, a level_home
            # path with >= 2.0 cm forearm, >= 8.0 cm lap, >= 0.5 cm seat is clearly safe — accept
            # it immediately instead of burning 9+ s rejecting 3.1 cm forearm clearance.
            if p_m >= 0.08 and s_m >= 0.005 and f_m >= 0.020:
                try:
                    self.guard.approve_confirmed(
                        path.q, got, "fast level_home carry (>=2 cm clear)"
                    )
                    chip("accepted", k)
                    return found(
                        path, f"carry: home's joints, the {item.cls} level, turned {yaw:+d} deg"
                    )
                except MoveRefused as exc:
                    whys.append(f"home's joints, {yaw:+d} deg: {exc}")
                    chip("rejected", k, str(exc))
                    continue
            note_uncertain(
                path, f"carry: home's joints, the {item.cls} level, turned {yaw:+d} deg", got
            )
            whys.append(f"home's joints, {yaw:+d} deg: {got.why}")
            chip("rejected", k, got.why)
        goals = []
        for yaw in CARRY_YAWS_DEG[:CARRY_YAW_TRIES]:
            if stop():
                return None, "", 0.0, "stopped"
            k = next(k_try)
            chip("trying", k)
            knots, why, q_goal = level_carry(lv, T_cam_G, q_now, T_now, p_home, yaw)
            if q_goal is not None:
                goals.append((yaw, q_goal))
            if knots is None:
                whys.append(f"{yaw:+d} deg: {why}")
                chip("rejected", k, why)
                continue
            path = paced(knots)
            got = self.guard.measure(path.q, remember=True)
            if got.ok:
                chip("accepted", k)
                return found(path, f"carry: to home's tool point, level, turned {yaw:+d} deg")
            note_uncertain(path, f"carry: to home's tool point, level, turned {yaw:+d} deg", got)
            whys.append(f"{yaw:+d} deg: {got.why}")
            chip("rejected", k, got.why)
        log.info(
            f"carry: no level path passes ({time.monotonic() - t0:.1f} s): " + "; ".join(whys[:6])
        )
        for yaw, q_goal in goals:  # the joint line, tilting at most CARRY_TILT_DEG
            if stop():
                return None, "", 0.0, "stopped"
            change = float(np.max(np.abs(q_goal - q_now)))
            pts = tw.min_jerk(q_now, q_goal, max(1.0, change / CARRY_JOINT_SPEED_RAD_S))
            line = JointPath(True, "", *(np.array([pt[k] for pt in pts]) for k in range(3)))
            if tilt_deg(line.q) > CARRY_TILT_DEG:
                continue
            got = self.guard.measure(line.q, True)
            if not got.ok:
                note_uncertain(
                    line, f"carry: to home's tool point (joint line), turned {yaw:+d} deg", got
                )
                continue
            return found(line, f"carry: to home's tool point (joint line), turned {yaw:+d} deg")
        if best_uncertain is not None:
            self._uncertain_carry = best_uncertain[1:]
            log.info(
                f"carry: keeping best collision-free candidate for user confirmation: "
                f"{best_uncertain[2]} ({best_uncertain[4].why})"
            )
        return (
            None,
            "",
            0.0,
            (
                f"no level way home passes the body check ({len(whys)} tried; "
                + "; ".join(whys[:3])
                + "): the arm holds"
            ),
        )

    def _carry_run(self, item, planned, monitor=None) -> tuple[bool, str]:
        """Run _carry_plan's path (timed by its own limits, CARRY_SPEED_MPS and
        CARRY_JOINT_SPEED_RAD_S, so at speed scale 1.0: snorlax 12-09, at go_to_speed_scale 0.3 a
        15.7 s carry took 52 s). (True, '') there, (False, why) when there was none or the guard
        refused it (nothing sent); a stop part way goes up."""
        path, label, tilt, why = planned
        if path is None:
            return False, why
        q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
        off = float(np.max(np.abs(_wrapped(q_now - np.asarray(path.q[0], dtype=float)))))
        if off > routes.START_TOL_RAD:  # searched from the close: the raise moved the arm since
            blended = routes.blended(path, q_now)
            if blended is None:
                return False, f"the carry was found {math.degrees(off):.1f} deg from here"
            self._log.info(f"{label}: blended in from {math.degrees(off):.1f} deg off its start")
            path = blended
        try:
            with self._labelled("line", label):
                self._v._execute(path, label, speed_scale=1.0, monitor=monitor)
        except EngineError as exc:
            if "refused:" not in str(exc):
                raise
            return False, str(exc)
        self._log.info(f"{label}: the {item.cls} tilted at most {tilt:.1f} deg")
        return True, ""

    def _plan_intermediate(self, line, q_now, fwd):
        """(path, '', kind) to the line's end pose, the tool as at the look-at, or (None, why, ''):
        to the joints of a local IK goal from q_now (level.Level.goal: the look-at's branch; never
        cuRobo's own IK), by the first of these that clears everything on the sim (SimCorridor:
        the fridge's boxes, the seat, the person, the user's forearm, every 2 deg): cuRobo's
        plan_to_joints (levelled; cuRobo has the fridge's boxes but not the forearm), else the
        clearest of joint_paths (a joint line, or the arm's big joints first so the elbow stays up
        and out, then the rest). Not run."""
        from . import geometry as geo
        from . import level as lvl
        from .obstacles import fridge_boxes

        v, log = self._v, self._log
        R = Rotation.from_quat(line.quat).as_matrix()
        T_S_G = geo.make_transform(R, line.at(line.s_end))
        T_S_cam = T_S_G @ geo.invert_transform(v._T_cam_G)
        v._push_world("approach: the intermediate (planned)")
        lv = getattr(v, "_level", None)  # its local IK: never cuRobo's own (chair 12-08)
        if lv is None:
            return None, "no local IK (no arm chain); no cuRobo free IK here", ""
        q_goal, why = lv.goal(T_S_cam, q_now)
        if q_goal is None:
            return None, f"no local IK goal ({why}); no cuRobo free IK here", ""
        q_goal = q_now + _wrapped(np.asarray(q_goal, dtype=float) - q_now)  # the short way
        cands = []
        plan = v._arm.plan_to_joints(q_goal, q_now)
        if getattr(plan, "success", False):
            speed = float(self._cfg.get("curobo_speed_scale", rammp_arm.GO_TO_SPEED_SCALE))
            out = lv.level(plan, fridge_boxes(v._front, self._cfg), speed)
            log.info(f"look-at: {lvl.describe(out)}")
            # run at speed scale 1 by _run: timed now at the go-to pace it was levelled for
            cands.append(("plan", "cuRobo's plan_to_joints", at_pace(out.plan, speed)))
        else:
            log.info(f"approach: no cuRobo joint plan ({getattr(plan, 'message', '')})")
        cands += [("joint path", name, path) for name, path in joint_paths(q_now, q_goal)]
        check = SimCorridor(
            v._front,
            self._cfg,
            fwd,
            q_now,
            self.min_clear,
            self.forearm,
            forearm_goal_m=self.guard.forearm_goal_m,
        )
        scored = []
        try:
            for kind, name, path in cands:
                v._ctx.checkpoint()
                worst, where = math.inf, ""
                for q in body_layers.densify(path.q):
                    c, at = check.clearance(q, 0.0)
                    if c < worst:
                        worst, where = c, at
                    if c < self.min_clear:
                        break
                ok = worst >= self.min_clear
                log.info(
                    f"approach: to the intermediate by {name}: "
                    + ("clear" if ok else "NOT clear")
                    + f", min clearance {worst * 100:.1f} cm ({where})"
                )
                scored.append((ok, worst, where, kind, name, path))
        finally:
            check.close()
        good = [x for x in scored if x[0]]
        if not good:
            worst = max(scored, key=lambda x: x[1]) if scored else None
            return (
                None,
                (
                    "no move clears everything"
                    + (f": the best, {worst[4]}, {worst[2]}" if worst else "")
                ),
                "",
            )
        pick = good[0] if good[0][3] == "plan" else max(good, key=lambda x: x[1])
        log.info(f"approach: to the intermediate by {pick[4]}")
        return pick[5], "", pick[3]

    def _target(self, item):
        """(the grasp point, the shelf above): shelf_grab's (grab_mode "grasp"), else the item's
        centre."""
        if self._cfg.get("grab_mode") != "grasp":
            return np.asarray(item.center, dtype=float), None
        from . import shelf_grab

        above = None if not self._cfg.get("model_shelves", True) else shelf_grab.shelf_above(
            item, getattr(self._v, "_rows", []), float(self._cfg["row_gap_m"]),
            float(self._cfg["grab_shelf_thickness_m"]),
        )  # fmt: skip
        g = shelf_grab.grasp_point(item, self._v._front, self._cfg)
        return (np.asarray(item.center, dtype=float) if g is None else g), above

    def _window(self, item, fwd, room, above):
        """approach.chair_window on shelf_grab.can_reach (grab_mode "grasp"), the arm's base moved
        b along the chair's forward axis; else anywhere in the chair's room."""
        if self._cfg.get("grab_mode") != "grasp":
            return 0.0, min(room, self.p.base_max) if self.p.base_enabled else 0.0, ""
        from . import shelf_grab

        def ok_at(b):
            return shelf_grab.can_reach(
                item, self._v._front, self._cfg, above, arm_point=tuple(b * np.asarray(fwd))
            )

        b_need, b_max, why = ap.chair_window(ok_at, room, self.p)
        if b_need is not None and shelf_grab.route_of(item) == shelf_grab.CUP:
            b, why = self._cup_stop(item, fwd, above, b_need, b_max)
            return (b_need, b, "") if b is not None else (None, 0.0, why)
        return b_need, b_max, why

    def _cup_stop(self, item, fwd, above, b_need, b_max):
        """cup_grab.chair_stop: the window narrowed to where the cup's grab finds a way into its
        handle (twin 12-08, f316e0a: at the ride's 31 cm every shape was in the door); (b_max, '')
        unchanged when that check can't run (logged: the grab still checks)."""
        from . import cup_grab

        t0 = time.monotonic()
        try:
            try:
                urdf = self._v._arm.robot_description()
            except Exception:  # noqa: BLE001 -- the true-size checks run without cuRobo's test
                urdf = None
            b, why = cup_grab.chair_stop(
                item, self._v._front, self._cfg, above, fwd, b_need, b_max, urdf,
                log=self._log.info, checkpoint=self._v._ctx.checkpoint,
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            if "Cancel" in type(exc).__name__:
                raise
            self._log.warning(f"approach: the cup's way in not checked before the drive ({exc!r})")
            return b_max, ""
        self._log.info(
            f"approach: the cup's way in checked in {time.monotonic() - t0:.1f} s: "
            + (f"the chair to {b * 100:.0f} cm" if b is not None else why)
        )
        return b, why

    def _with_grab_start(self, item, fwd, above):
        """clearance(q, b) -> the ride check's clearance(q, b): the true-size one (SimCorridor's),
        or less where the grab's planner would refuse to start from q with the chair b in:
        shelf_grab.start_check (cuRobo's spheres in the world the grab gives it, the shelves under
        and over the item included), counted as the corridor's min_clear when it just passes. The
        two disagree by up to the spheres' reach past the gripper's hull (twin 12-08, 336f671:
        the hull 49 mm over the shelf, the spheres 15 mm into it, cuRobo refused the start).
        Without a grab (grab_mode "view", an item it has no grab for) or a robot model: the
        true-size one alone (the grab's planner still refuses a start in collision)."""
        if self._cfg.get("grab_mode") != "grasp":
            return lambda clearance: clearance
        from . import shelf_grab

        if shelf_grab.route_of(item) is None:
            return lambda clearance: clearance
        try:
            start = shelf_grab.start_check(
                item, self._v._front, self._cfg, above, self._v._arm.robot_description(), fwd
            )
        except Exception as exc:  # noqa: BLE001 -- the true-size check still runs
            self._log.warning(
                f"approach: the ride check can't model the grab's start in cuRobo's spheres "
                f"({exc!r}): true size only"
            )
            return lambda clearance: clearance

        def wrap(clearance):
            def both(q, b):
                d, where = clearance(q, b)
                g, why = start(q, b)
                if g + self.min_clear < d:
                    return g + self.min_clear, why
                return d, where

            return both

        return wrap

    def _grab_here(self, item, fwd, b, recorder=None, refine_ok=True):
        """The last look (the wrapped Views' refine_item, when it has one), then its grab
        (shelf_grab with grab_mode "grasp") from where the arm is, the chair b forward: the held
        front and the item moved -b along the chair's forward axis, as the arm sees them now. The
        front stays moved (cuRobo's boxes, the retreat)."""
        v = self._v
        if abs(b) > 0.001:
            d = -b * np.asarray(fwd, dtype=float)
            v._front = ap.shifted_front(v._front, d)
            item = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
        # run 12: from the direct route's end the last look saw the can cut by the image's edge,
        # 7.9 cm off the scan's (consistent run to run): the direct route grabs on the scan's
        refine = getattr(v, "refine_item", None) if refine_ok else None
        if refine is not None:
            self.aimed = self._aim(item)  # the last look with the item in the middle of the frame
        if refine is None:
            self._log.warning("approach: no refine_item: grabbing on the moved estimate")
        else:
            got = refine(item)
            if got is None:
                return None
            got = self._keep_scan_height(item, got)
            # the shelf boxes from the lower bottom of the two (twin cp3: the last look read the
            # can 2.5 cm high, and a shelf box built from it sat 3.7 cm over the real shelf)
            item = replace(got, bottom=min(float(got.bottom), float(item.bottom)))
        ctx = getattr(v, "_ctx", None)
        if (
            ctx is not None
        ):  # the panel follows #142's phases (twin 12-08: "moving to it" all along)
            v._ctx = _PhaseCtx(ctx, lambda phase, msg: self._grab_phase(item, phase, msg))
        try:
            if recorder is None:
                return v.grab(item)
            with recorder:  # the grab's own moves only (not the aim: it is reversed by itself)
                return v.grab(item)
        finally:
            if ctx is not None:
                v._ctx = ctx

    @property
    def _cfg(self) -> dict:
        """The node's cfg with the back wall the views measured at the look-at (apply_back_wall)."""
        vc = getattr(self._v, "_cfg", None) or {}
        return {**self._own_cfg, **{k: vc[k] for k in WALL_KEYS if k in vc}}

    def _lift(self) -> float:
        """How far over where it was grasped the way back keeps the item: the grab's raise."""
        return float(self._cfg.get("grab_raise_m", GRAB_LIFT_M))

    def _grab_phase(self, item, phase, message):
        self._ui("grab_step", "grasp", item)  # the feed's Grasp (grab_progress.py)
        if phase == "approach":
            self._show_phase(item, "reach")
        elif phase == "grasp" and "clos" in str(message):
            self._show_phase(item, "close")
        elif phase == "raise":
            self._show_phase(item, "lift")

    def _show_phase(self, item, what):
        """The panel and the feed's title for a step of the grab or its way back."""
        from .shelf_view import Screen

        name = item.cls.capitalize()
        panel = {
            "reach": "Reaching…",
            "close": "Grasping…",
            "lift": "Lifting…",
            "return": "Retreating…",
            "back": "Backing out…",
        }[what]
        try:
            phase = ap.RETREATING if what in ("return", "back") else ap.APPROACHING
            self._io.show(Screen(phase, title=name, message="", panel=panel))
        except Exception as exc:  # noqa: BLE001 -- the panel's text must not stop the arm
            self._log.warning(f"approach: panel not updated ({exc!r})")

    def _keep_scan_height(self, item, got):
        """The last look's item with the scan's height, bottom and centre height when it read the
        item less than REFINE_HEIGHT_MIN of the scan's height (a partial mask at close range:
        chair 12-08, a 12.2 cm can read 6.2 cm tall and 2.5 cm high), else as it is."""
        from . import items as itm

        if float(got.size[2]) >= REFINE_HEIGHT_MIN * float(item.size[2]):
            return got
        up = itm.front_basis(self._v._front)[1][:, 2]
        self._log.warning(
            f"grab: the last look read {item.item_id} {got.size[2] * 100:.1f} cm tall, the scan "
            f"{item.size[2] * 100:.1f} cm: the scan's height and bottom kept (a partial mask)"
        )
        return replace(
            got,
            center=tuple(
                np.asarray(got.center, float) + (float(item.height) - float(got.height)) * up
            ),
            size=(float(got.size[0]), float(got.size[1]), float(item.size[2])),
            height=float(item.height),
            bottom=float(item.bottom),
        )

    def _grab_stopped(self, item, grec, exc):
        """The grab stopped after it moved (grab_container's push force stop, a stall: the driver
        holds, pressed on what it met): back out instead of holding in the fridge. The gripper
        open: the grab's recording reversed as it went (its first RELIEF_S the relief), as after a
        take-out's miss (shelf_grab.MISSED: reopened to the opening it reached in with); closed on
        the item: approach.grab_return's way back (the lift kept). Then the aim reversed; the
        caller then takes the line back to the look-at. A failure here leaves the arm holding."""
        log = self._log
        rec = [(t, q) for t, q, _ in grec.rec]
        log.warning(f"approach: the grab stopped ({exc}): backing out the way it went")
        self._show_phase(item, "back")
        from .shelf_grab import MISSED

        holding = False
        try:
            holding = float(self._v._arm.gripper_state().position) >= GRIP_HOLDING
        except Exception as e:  # noqa: BLE001 -- unknown: as open (the recording reversed)
            log.warning(f"approach: no gripper state ({e!r}): taken as open")
        if holding and MISSED in str(exc):  # a take-out's miss: reopened, nothing in the fingers
            holding = False
        if holding:
            way, info = ap.grab_return(
                [r[0] for r in grec.rec],
                [r[1] for r in grec.rec],
                [r[2] for r in grec.rec],
                self._v._front,
                self._lift(),
            )
            if way is None:
                raise stopped(f"retreat: no way back with the {item.cls}: {info}") from exc
            self._replay(way, "approach: the stopped grab, reversed (holding)")
        else:  # nothing in the fingers: at the way back's pace (reviewer 12-09: 8 cm in 9.7 s)
            self._replay(rec, "approach: the stopped grab, reversed", paced=True)
        self._unaim()

    def _settle(self, dwell: float | None = None):
        """Until the tool has moved under 5 mm/s for `dwell` (STILL_S by default; 0: the first
        still reading), at most 3 s."""
        arm, t_still = self._v._arm, None
        dwell = STILL_S if dwell is None else float(dwell)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ee = arm.ee_state()
            if float(np.linalg.norm(ee.linear)) < 0.005:
                t_still = t_still or time.monotonic()
                if time.monotonic() - t_still >= dwell:
                    return
            else:
                t_still = None
            self._v._ctx.checkpoint()
            time.sleep(0.02)

    def _odom_now(self):
        if not self._base.wait(self._v._ctx):
            raise stopped("no odometry from the chair")
        got = self._base.odometry()
        if got[1] > ODOM_STALE_S:
            raise stopped(f"the chair's odometry is {got[1]:.2f} s old")
        return got

    # -------------------------------------------------------------- the loop

    def _run_in(self, path, item, label, kind, gripper=None) -> str:
        """`path` (a JointPath from where the arm is) run by _run, logged as `kind`; while it runs
        (the driver's monitor, ~100 Hz) the panel shows the move with Exit, and it stops where it
        is on Exit or the stick held sideways (EXIT: the caller backs out along it); "arrived" at
        its end. Stops (the arm holds, EngineError): losing SHARED, stale /ee_state, a force on
        the gripper past approach_force_stop_n (then RELIEF_S of the path back first), a cancel,
        the driver's own abort (_run's relief)."""
        io, arm, log = self._io, self._v._arm, self._log
        self._ui("grab_step", "reach", item)  # the feed's Reach (grab_progress.py)
        hold = ap.SideHold(self.p)
        beat = _Beat(io)
        f0 = np.asarray(arm.ee_state().force, dtype=float)[:3]
        stop, k, force_hits = {}, [0], [0]
        t0, T = time.monotonic(), float(path.t[-1])
        log.info(
            f"{label}: {len(path.t)} points over {T:.1f} s, from {move_joints_text(path.q[0])} to "
            f"{move_joints_text(path.q[-1])} rad"
        )

        def monitor():
            now = time.monotonic()
            why = self._lost()
            ee = arm.ee_state()
            df = float(np.linalg.norm(np.asarray(ee.force, dtype=float)[:3] - f0))
            if not why and ee.age_s > EE_STALE_S:
                why = f"/ee_state is {ee.age_s:.2f} s old"
            if df > self.p.force_stop:
                force_hits[0] += 1
            else:
                force_hits[0] = 0
            if not why and (df > 2.0 * self.p.force_stop or force_hits[0] >= FORCE_HOLD_TICKS):
                why, stop["relief"] = f"a force of {df:.0f} N on the gripper", True
            if why:
                stop["why"] = why
                return True
            sample = io.stick()
            if io.button() == EXIT or hold.update(sample, now):
                stop["exit"] = now - t0
                return True
            done = min(1.0, (now - t0) / max(T, 1e-3))
            beat(
                ap.APPROACHING,
                0.0,
                f"{ap.APPROACHING} {item.item_id}: the gripper on its way to it, {done * 100:.0f}%"
                + (", exit countdown" if hold.countdown(now) is not None else ""),
            )
            if k[0] % 10 == 0:
                io.show(self._move_screen(item, hold, now))
            k[0] += 1
            return False

        self._run(path, label, kind, monitor=monitor, gripper=gripper)
        if "why" in stop:
            if stop.get("relief"):
                self._relief(path, label)
            raise stopped(stop["why"])
        if "exit" in stop:
            log.info(f"{label}: Exit after {stop['exit']:.1f} s: the arm stopped; backing out")
            return EXIT
        return "arrived"

    def _move_screen(self, item, hold, now):
        from .shelf_view import Screen

        return Screen(
            ap.APPROACHING,
            title=item.cls.capitalize(),
            hints=(),
            message="",
            countdown=hold.countdown(now),
            buttons=(EXIT,),
            panel="Reaching…",
        )

    def drive_in(
        self,
        d: ap.ChairDrive,
        item,
        allow_overshoot: bool = False,
        unfold_path: JointPath | None = None,
        b_unfold: float | None = None,
    ) -> str:
        """The drive-in (`d`, approach.ChairDrive): by default at BACK_RATE_HZ with the arm holding
        its joints and riding with the chair. When `unfold_path` is provided, runs at
        UNFOLD_RATE_HZ on `joint_velocity` streaming so the arm smoothly unfolds out of stowed
        over the first `b_unfold` m tied to filtered Hall-sensor chair velocity. GRAB (Grab
        pressed, ready), EXIT (Exit, or held sideways) or "out" (pulled back with the chair home).
        Stops (the chair zeroed, EngineError): stale odometry, losing SHARED, a force on the gripper
        past approach_force_stop_n, heading/tracking guard, or a cancel."""
        from contextlib import nullcontext

        v, io, base, log = self._v, self._io, self._base, self._log
        arm = v._arm
        hold = ap.SideHold(self.p)
        unfolding = unfold_path is not None
        rate_hz = UNFOLD_RATE_HZ if unfolding else BACK_RATE_HZ
        dt = 1.0 / rate_hz
        ui_every = 5 if unfolding else 2
        log_every = 25 if unfolding else 10
        beat = _Beat(io)
        q0 = np.asarray(arm.raw_joints(), dtype=float)
        f0 = np.asarray(arm.ee_state().force, dtype=float)[:3]
        unfold = None
        if unfolding:
            span = (
                float(b_unfold)
                if b_unfold is not None
                else max(ap.UNFOLD_MIN_SPAN_M, ap.UNFOLD_FRAC * max(d.b_ready - d.b0, 0.1))
            )
            unfold = ap.UnfoldFollower(
                unfold_path.q,
                span,
                d.odom0,
                b0=d.b0,
                max_yaw_deg=self.p.max_yaw_deg,
            )
            self.guard.check(unfold_path.q, "drive-in: velocity-coupled unfold", "stream")
            log.info(
                f"approach: the drive-in (velocity-coupled unfold over first {span * 100:.0f} cm): "
                f"starting at {move_joints_text(q0)} rad, target chair {d.b_ready * 100:.0f} cm in"
            )
        else:
            log.info(
                f"approach: the drive-in: the arm holds {move_joints_text(q0)} rad and rides with "
                + (
                    f"the chair; it stops by itself with the chair {d.b_ready * 100:.0f} cm in"
                    + (f", and short of {d.b_stop * 100:.0f} cm" if math.isfinite(d.b_stop) else "")
                    if d.limits
                    else (
                        "the chair; the user drives and stops the chair "
                        f"(no braking, target {d.b_ready * 100:.0f} cm in)"
                    )
                )
            )
        last, k = time.monotonic(), 0
        self._drive_b0 = d.chair_progress()
        self._last_unfold_u = 0.0
        d_front = self._front_m()  # base_link from the fridge front at d.b0 (the guide's frame)
        if self.p.auto_grab:
            lo, hi = d.grab_window()
            log.info(
                f"approach: the drive-in: the grab starts by itself with the chair stopped "
                f"{lo * 100:.0f}-{hi * 100:.0f} cm in"
            )
        stream_ctx = (
            self._labelled("stream", "drive-in: velocity-coupled unfold")
            if unfolding
            else nullcontext()
        )
        # During velocity-coupled unfold, arm.stream("joint_velocity") has a 100 ms watchdog:
        # offload synchronous UI/DDS calls (io.show + show_drive) to a coalescing worker thread so
        # a slow UI bridge tick can never stall arm_stream.send() and trigger StreamClosed.
        ui_stop = threading.Event() if unfolding else None
        ui_pending: list = [None]
        ui_lock = threading.Lock()
        ui_th = None
        if unfolding:

            def _ui_worker():
                while not ui_stop.is_set():
                    with ui_lock:
                        job = ui_pending[0]
                        ui_pending[0] = None
                    if job is not None:
                        screen_obj, drive_args = job
                        try:
                            io.show(screen_obj)
                            if drive_args is not None:
                                self._ui("show_drive", *drive_args, panel=False)
                        except Exception:  # noqa: BLE001 -- UI must never stall/break unfold
                            pass
                    ui_stop.wait(0.08)

            ui_th = threading.Thread(target=_ui_worker, name="unfold_ui", daemon=True)
            ui_th.start()
        try:
            with stream_ctx:
                with arm.stream("joint_velocity") if unfolding else nullcontext() as arm_stream:
                    while True:
                        v._ctx.checkpoint()
                        now = time.monotonic()
                        step_dt = min(max(now - last, 1e-3), 0.2)
                        got = base.odometry()
                        if got is None or got[1] > ODOM_STALE_S:
                            raise stopped("the chair's odometry stopped")
                        why = self._lost()
                        if why:
                            raise stopped(why)
                        ee = arm.ee_state()
                        df = float(np.linalg.norm(np.asarray(ee.force, dtype=float)[:3] - f0))
                        if df > self.p.force_stop:
                            raise stopped(
                                f"a force of {df:.0f} N on the gripper as the chair drove in"
                            )
                        q = np.asarray(arm.raw_joints(), dtype=float)
                        if (
                            not unfolding
                            and float(np.max(np.abs(_wrapped(q - q0)))) > MOVED_TOL_RAD
                        ):
                            raise stopped("the arm moved while it should hold")
                        sample = io.stick()
                        tk = d.tick(step_dt, sample, base.profile(), *got)
                        last = now
                        v_cmd = tk.v
                        if unfolding and v_cmd > 0.0:
                            v_cmd = min(v_cmd, ap.UNFOLD_DRIVE_MAX_MPS)
                        base.drive(v_cmd)
                        utk = None
                        if unfold is not None and arm_stream is not None:
                            utk = unfold.tick(step_dt, got[0], v_cmd, q)
                            self._last_unfold_u = utk.u
                            if utk.why:
                                arm_stream.send(np.zeros(len(q), dtype=float))
                                raise stopped(utk.why)
                            arm_stream.send(utk.qd)
                        button = io.button()
                        if button == GRAB and tk.ready:
                            v._ctx.checkpoint()
                            return GRAB
                        if tk.grab_now:
                            v._ctx.checkpoint()
                            log.info(
                                f"approach: the chair stopped {tk.b * 100:.1f} cm in, in the "
                                f"grab's window ({tk.lo * 100:.1f}-{tk.hi * 100:.1f} cm)"
                                + (f" (unfold {utk.u:.0%})" if utk is not None else "")
                                + ": grabbing"
                            )
                            return GRAB
                        if tk.overshot and allow_overshoot:
                            v._ctx.checkpoint()
                            log.warning(
                                f"approach: the chair overshot the grab's window "
                                f"({tk.lo * 100:.1f}-{tk.hi * 100:.1f} cm), stopping "
                                f"{tk.b * 100:.1f} cm in: re-checking from here"
                            )
                            return "overshot"
                        if button == EXIT or hold.update(sample, now):
                            v._ctx.checkpoint()
                            return EXIT
                        sy = 0.0 if sample is None else float(sample[1])
                        if sy < -self.p.deadzone and tk.b <= self.p.base_home_tol and tk.v == 0.0:
                            v._ctx.checkpoint()
                            return "out"  # pulled back with the chair home: choosing again
                        beat(
                            ap.APPROACHING,
                            0.0,
                            f"{ap.APPROACHING} {item.item_id}: the chair {tk.b * 100:.0f} cm in, "
                            f"the gripper {max(tk.to_go, 0.0) * 100:.0f} cm from the pre-grasp "
                            "distance"
                            + (f", unfold {utk.u:.0%}" if utk is not None else "")
                            + (", grab ready" if tk.ready else "")
                            + (", exit countdown" if hold.countdown(now) is not None else ""),
                        )
                        if k % ui_every == 0:
                            scr = self._drive_screen(item, tk, hold, now)
                            drv_args = (
                                (d_front - (d.b_ready - d.b0), d_front - (tk.b - d.b0))
                                if d_front is not None
                                else None
                            )
                            if ui_th is not None:
                                with ui_lock:
                                    ui_pending[0] = (scr, drv_args)
                            else:
                                io.show(scr)
                                if drv_args is not None:
                                    self._ui("show_drive", *drv_args, panel=False)
                        if k % log_every == 0 and (
                            tk.v != 0.0
                            or abs(d.v_meas) > ap.STILL_MPS
                            or (utk is not None and abs(utk.u_dot) > 1e-3)
                        ):
                            unfold_msg = (
                                f", unfold {utk.u:.0%} (tgt {utk.u_target:.0%}, "
                                f"v_filt {utk.v_filt:.3f} m/s, yaw {utk.yaw_deg:+.1f} deg)"
                                if utk is not None
                                else ""
                            )
                            log.info(
                                f"approach: the drive-in: chair {tk.b * 100:.1f} cm in (stop "
                                f"{d.b_ready * 100:.1f}), commanded {v_cmd:.3f} m/s, measured "
                                f"{d.v_meas:.3f} m/s, odometry {got[1] * 1000:.0f} ms old"
                                f"{unfold_msg}"
                            )
                        k += 1
                        time.sleep(max(0.0, dt - (time.monotonic() - now)))
        finally:
            if ui_stop is not None:
                ui_stop.set()
            if ui_th is not None:
                ui_th.join(timeout=0.5)
            base.stop()
            self._ui("clear_guide")
            log.info(
                f"approach: the drive-in ended with the chair {d.chair_progress() * 100:.1f} cm in "
                f"(at most {max((r[1] for r in d.trace), default=0.0) * 100:.1f}; the stop "
                f"{d.b_ready * 100:.1f})"
                + (f", unfold {self._last_unfold_u:.0%}" if unfolding else "")
                + f" ({len(d.trace)} ticks)"
            )

    def _drive_screen(self, item, tk, hold, now):
        from .shelf_view import Screen

        name = item.cls.capitalize()
        if self.p.auto_grab:
            msg, panel, bar = _auto_grab_text(item, tk, self._drive_b0)
            return Screen(
                ap.APPROACHING,
                title=name,
                hints=(),
                message=msg,
                countdown=hold.countdown(now),
                buttons=(EXIT,),
                panel=panel,
                progress=bar,
            )
        cm = max(1, round(tk.closer * 100)) if tk.closer >= 0.005 else 0
        if tk.ready:
            msg, panel = "Ready", "Ready"
        elif tk.at_fence:
            if cm:
                msg, panel = f"+{cm} cm left", f"Push again (+{cm} cm)"
            else:
                msg, panel = "Stop", "Stop"
        elif tk.to_go > 0.0:
            msg = f"Drive +{tk.to_go * 100:.0f} cm"
            panel = msg
        else:
            msg, panel = "", "Hold"
        return Screen(
            ap.APPROACHING,
            title=name,
            hints=(),
            message=msg,
            countdown=hold.countdown(now),
            buttons=(GRAB, EXIT) if tk.ready else (EXIT,),
            panel=panel,
        )
