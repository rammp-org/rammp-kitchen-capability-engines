"""Approach and retreat on the robot (docs/shelf_view.md, "Approach and retreat"): the views wrapper
that turns the panel's Grab into an approach, the 100 Hz loop that streams it, the chair's link and
the corridor check on the shared sim. The allocation and the line are approach.py's (pure).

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
                   4 follow(auto=+1): the arm streams to the intermediate by itself (Exit or held
                     sideways stops it and backs out)
                   5 drive_in (approach.ChairDrive): the arm holds its joints (no stream) and rides
                     with the chair; the stick drives the chair as in ENABLED (its turn ignored),
                     capped at 0.15 m/s and stopping by itself short of contact; "Drive forward"
                     until the gripper is approach_pregrasp_m from the grasp point, "Grab ready"
                     there. Grab: the item and the front moved -b, a small local-IK aim (or none),
                     the wrapped Views' refine_item (the last look), then its grab from here, then
                     the retreat (as the approach's, holding the item) and shelf view's exit.
                     Refused, Exit or held sideways: the chair backs home on the stick, then the
                     arm back along the line to the look-at (choosing again, or shelf view's exit)
                   Every arm move is body-checked and logged first (move_guard.GuardedArm, swapped
                   in for the session): 10 cm from the user, never cuRobo's own IK.
    follow         one ee_twist stream session (the driver closes it 0.2 s after the last
                   setpoint and holds), a tick every 10 ms: /ee_state (the flange; the tool point
                   arm.tool_z along its z), odometry, the stick -> Follower.tick -> the flange's
                   twist. The chair's twist every 5th tick (20 Hz; the MIB stops it 300 ms after
                   the last). Stops (the arm holds, the chair gets zero twists, the run ends with
                   EngineError): the Follower's (tracking, force), stale /ee_state or odometry,
                   losing SHARED, any joint more than approach_max_joint_turn_deg from where the
                   stream started (summed wrapped steps: a wrapped reading never counts as a turn).
                   A cancel raises out of send(); every way out zeroes the chair first.
    BaseLink       /base/odom and the chair's TwistSetpoint (/base/setpoint/twist) for this action
                   only, the twist carrying the token base_shared.SharedBase holds (the MIB drives
                   on the token holder's twists in SHARED; the joystick drives nothing there).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import rammp_arm
from scipy.spatial.transform import Rotation

from capability_engine import EngineError

from . import approach as ap
from . import arm_views as av
from . import body_layers
from . import chair_fence as cf
from .obstacles import fridge_boxes

RATE_HZ = 100.0
BASE_EVERY = 5  # ticks between the chair's twists (20 Hz)
SHOW_EVERY = 3  # ticks between screens (~33 Hz)
STREAM_TIMEOUT_S = 0.2
EE_STALE_S = 0.1
ODOM_STALE_S = 0.25
ODOM_WAIT_S = 2.0
STILL_S = 0.3  # the arm still this long at the line's start before the line is fixed
STOP_REPEATS = 5  # zero twists to the chair on every way out
ARRIVED_M = 0.005  # the tool this close to the intermediate's end: arrived
CONTROLLER = "ee_twist"
REPLAY_TOL_RAD = math.radians(5.0)  # the arm this close to where a recording ends to replay it
REPLAY_EVERY = 5  # recorded ticks per replayed point (20 Hz)
RELIEF_S = 0.5  # after a force or stall stop: this much of the way it came, reversed
RECORD_HZ = 50.0  # the grab's joints sampled this often (its way back is their reverse)
GRAB_LIFT_M = 0.015  # the way back keeps the can this far over where it was grasped (grab_raise_m)
CARRY_TILT_DEG = 10.0  # the carry's move: the held item tilts at most this off where it was
CARRY_JOINT_SPEED_RAD_S = 0.4  # the carry's joint line (no cuRobo plan): its largest joint's pace
CARRY_CENTRED_S = 0.5  # the stick centred this long, the arm at its carry pose: driving handed back
BACK_RATE_HZ = 20.0  # the wheels-first back-out's and the carry's loop
PROGRESS_S = 5.0  # a loop that waits on the stick sends progress at least this often (R6)
REFINE_HEIGHT_MIN = 0.7  # the last look's height under this x the scan's: the scan's kept
GRIP_HOLDING = 0.15  # the gripper closed past this (0 open .. 1): it holds the item
AIM_TOL_DEG = 2.0  # the camera this close to the item's direction already: no aim move
AIM_MAX_DEG = 10.0  # the aim is a small local turn only: an item further off is looked at as it is
AIM_MAX_JOINT_DEG = 12.0  # ... turning no joint further than this
AIM_JOINT_SPEED_RAD_S = 0.3  # the aim's fastest joint, on average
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
    qd = np.gradient(qr, tr, axis=0)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", tr, qr, qd)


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


JOINT_PATH_SPEED_RAD_S = 0.4  # joint_paths: the largest joint's pace (each leg at least 1 s)
# joint_paths' two-leg orders: these joints first (0-based), then the rest. Measured on gen_1_5
# from the twin's look-at (12-08 chair repro) to its intermediate: the line passed 2.4 cm over the
# user's forearm, a joint line 3.7; the shoulder and the wrist's pitch first (J2, J6) keep 5.2 (as
# at the look-at), the lap 10.5 cm and the seat 4.0 off; J2 alone drops the hand to 7.4 cm over the
# legs
FIRST_JOINTS = ((1, 5), (1, 3, 5), (1,), (0, 1), (0, 1, 2, 3), (4, 5, 6))


def joint_paths(q0, q1, speed: float = JOINT_PATH_SPEED_RAD_S) -> list:
    """[(name, JointPath)] from q0 to q1 (unwrapped: q1 as given): one min-jerk joint line, then
    two legs each, FIRST_JOINTS moved first (the rest held), then the rest. Each leg at rest at
    both ends, at most `speed` on its largest joint."""
    from . import twitch as tw

    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)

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


def relief_path(path, q_now, last_s: float = RELIEF_S):
    """After `path` stopped part way (the arm at q_now): the last_s s of it before the point
    nearest q_now, reversed, starting at q_now. None when it had not gone anywhere."""
    q = np.asarray(path.q, dtype=float)
    t = np.asarray(path.t, dtype=float)
    k = int(np.argmin(np.max(np.abs(q - q_now), axis=1)))
    if k == 0:
        return None
    j = int(np.searchsorted(t, t[k] - last_s))
    j = min(j, k - 1)
    qs = np.vstack([q_now, q[j:k][::-1]])
    ts = np.concatenate([[0.0], t[k] - t[j:k][::-1]])
    ts = np.maximum.accumulate(ts + np.arange(len(ts)) * 1e-3)
    qd = np.gradient(qs, ts, axis=0) if len(ts) > 1 else np.zeros_like(qs)
    qd[0] = qd[-1] = 0.0
    return JointPath(True, "", ts, qs, qd)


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
            Odometry, odom_topic, self._on_odom, qos_profile_sensor_data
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


class SimCorridor:
    """approach.corridor's ik and clearance on the process's one sim (capability_engine.sim), the
    fridge's boxes (obstacles.fridge_boxes on the held front) as bodies moved b toward the arm, and
    the chair's seat (padded, as cuRobo keeps it) and its user (as written; both move with the arm):
    a link body_layers.SEAT_CLEAR_M from the seat, PERSON_CLEAR_M from the person or
    body_layers.forearm_need from the user's forearm (`forearm`, forearm_boxes; its need from the
    seed's distance) counts as `min_clear` from the fridge (the corridor's one number)."""

    def __init__(self, front, cfg, u, seed, min_clear=0.0, forearm=()):
        import pybullet as pb

        from capability_engine import sim

        self.sim, self.pb = sim, pb
        self.scene, self.rb = sim.make_sim()
        self.u = np.asarray(u, dtype=float)
        self.seed = np.asarray(seed, dtype=float)
        self.start = self.seed.copy()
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
        self.forearm_need = 0.0
        if self.forearm:  # from the seed (where the path starts): never closer than that
            d0 = body_layers.clear_of_body([self.seed], (self.scene, self.rb), 0.0, self.forearm)[1]
            self.forearm_need = body_layers.forearm_need(d0, math.inf)

    def ik(self, pos, quat):
        q, err = self.sim.solve_ik(self.scene, self.rb, pos, quat, self.seed)
        if err > 0.005:
            return None
        step = np.abs(self.sim.short_delta(self.seed, q))
        if np.degrees(step.max()) > self.sim.MAX_STEP_JUMP_DEG:
            return None  # a jump: not the path a resolved-rate twist follows
        if float(np.max(np.abs(self.sim.short_delta(self.start, q)))) > math.pi:
            return None
        self.seed = np.asarray(q, dtype=float)
        return self.seed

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
        self.last_rec = []  # the last follow's (t, joints) ticks
        self.aimed = None  # the aim move before the last look (reversed on the way back)

    def __getattr__(self, name):
        return getattr(self._v, name)

    # -------------------------------------------------------------- the session

    def grab(self, item):
        """One approach session (the module's docstring), every arm move through a GuardedArm:
        checked against the chair and its user before it is sent, and logged (move_guard)."""
        from .move_guard import GuardedArm, MoveGuard

        v = self._v
        raw = v._arm
        self.guard = MoveGuard(self._log, forearm=self.forearm)
        self.grab_note = ""
        v._arm = GuardedArm(raw, self.guard)
        try:
            return self._session(item)
        finally:
            v._arm = raw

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
            return None
        # 3 checked on the sim before anything moves: the line, then the arm riding with the
        # chair (its joints held at the line's end) as the chair drives in to b_max
        q_back = np.asarray(arm.raw_joints(), dtype=float)  # the look-at: where back returns
        b_ride = b_max + cf.MARGIN_COLLISION_M  # past where it stops: a chair's overrun checked too
        check = SimCorridor(v._front, self._cfg, fwd, q_back, self.min_clear, self.forearm)
        ride = None
        try:
            t0 = time.monotonic()
            c = ap.corridor(line, 0.0, self.p, check.ik, check.clearance, self.min_clear, b_max=0.0)
            line_ok = c.ok and c.s_max >= line.s_end - 0.005
            if line_ok:
                ride = ap.ride_check(c.joints[-1][1], b_ride, check.clearance, self.min_clear)
        finally:
            check.close()
        log.info(
            f"approach: intermediate {line.s_end * 100:.0f} cm toward {item.item_id}; chair room "
            f"{room * 100:.0f} cm ({room_why}), the grab reaches with it {b_need * 100:.0f}-"
            f"{b_max * 100:.0f} cm in; line {'clear' if line_ok else 'NOT FOLLOWABLE'} to "
            f"{c.s_max * 100:.0f} cm, min clearance {c.min_clear * 100:.1f} cm ({c.where}); "
            f"{time.monotonic() - t0:.2f} s"
        )
        planned = None
        if not line_ok:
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
            if planned is None:
                log.warning(f"approach: refused: no planned move to the intermediate: {why}")
                if "forearm" in why or "forearm" in (c.why or ""):
                    self.grab_note = "Can't reach without passing over your arm"
                    v.grab_why = f"{self.grab_note}: {why}"
                return None
            check = SimCorridor(
                v._front, self._cfg, fwd, planned.q[-1], self.min_clear, self.forearm
            )
            try:
                ride = ap.ride_check(planned.q[-1], b_ride, check.clearance, self.min_clear)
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
        path = "ONE PLANNED MOVE" if planned is not None else "the straight line"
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
            why = (
                f"the grab reaches {item.item_id} only with the chair {b_need * 100:.0f} cm in, "
                f"past the pre-grasp distance ({b_ready * 100:.0f} cm)"
                if b_ready < b_need
                else f"the arm, riding with the chair, meets the fridge before the grab reaches "
                f"{item.item_id} ({ride.why})"
            )
            log.warning(f"approach: refused, nothing moved: {why}")
            return None
        # 4 to the intermediate, by itself (Exit stops it and backs out); the line's joints
        # predicted by the corridor check are the stream's
        if planned is not None:
            self._run(planned, f"approach: to the intermediate ({kind})", kind)
            self._settle()
            out = "arrived"
        else:
            from .move_guard import MoveRefused

            try:
                self.guard.check(
                    [q for _, q in c.joints], "approach: the line to the intermediate", "stream"
                )
            except MoveRefused as e:
                log.warning(f"approach: refused, nothing moved: {e}")
                return None
            v._push_world("approach: the intermediate")
            odom = self._odom_now()[0] if self.p.base_enabled else (0.0, 0.0, 0.0)
            f1 = ap.Follower(
                line, T_base_S, odom, self.p, s_max=line.s_end, b_max=0.0, offer_grab=False
            )
            with self._labelled("stream", "approach: the line to the intermediate"):
                out = self.follow(f1, item, auto=1.0)
        rec1 = self.last_rec  # the line's joints as the arm went: the way back is their reverse
        f2 = None
        if out == "arrived":
            if self.p.base_enabled:
                # 5 the drive-in: the arm holds its joints and rides with the chair; the stick
                # drives the chair as in ENABLED, up to the pre-grasp distance
                f2 = ap.ChairDrive(self._odom_now()[0], b_contact, b_goal, tol, b_need=b_need)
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
                    self._back_to_look(rec1, planned)
                    io.warn(f"approach: the grab of {item.item_id} stopped: backed out to the look")
                    return {"ended": "exit", "why": "grab_failed"}
                if got is not None:
                    got = dict(got)
                    got.update(approach=self.last, chair_moved_m=round(b, 3))
                    if got.get("executed") is not False:
                        if f2 is not None:
                            self.retreat(item, fwd, b, got, f2)
                        else:
                            self._retreat_arm(item, got, grec, rec1, planned)
                        got["home_after"] = True  # shelf_view: home (unless carried), hand back
                    return got
                io.warn(f"approach: the grab of {item.item_id} was refused: backing out")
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
        self._back_to_look(rec1, planned)
        # shelf_view: "exit" goes on to its exit (home, hand-back); "back" to choosing again
        return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}

    def _aim(self, item):
        """The camera turned from where it is toward the item's centre for the last look: ONLY a
        small turn by the arm chain's local IK (level.Level.goal: the same branch, the smallest
        change), at most AIM_MAX_DEG of camera and AIM_MAX_JOINT_DEG of any joint, sent as one
        short min-jerk joint move (body-checked by the guard). Never a cuRobo plan or its own IK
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
        q_goal, why = lv.goal(geo.make_transform(R_cam, T_S_cam[:3, 3]), q_now)
        if q_goal is None:
            log.info(f"approach: no aim: no local IK goal ({why}); the last look from here")
            return None
        change = float(np.degrees(np.max(np.abs(np.asarray(q_goal) - q_now))))
        if change > AIM_MAX_JOINT_DEG:
            log.info(
                f"approach: no aim: its local IK turns a joint {change:.0f} deg (at most "
                f"{AIM_MAX_JOINT_DEG:g}); the last look from here"
            )
            return None
        dur = max(AIM_MIN_S, math.radians(change) / AIM_JOINT_SPEED_RAD_S)
        pts = tw.min_jerk(q_now, q_goal, dur)
        plan = JointPath(
            True,
            "",
            np.array([p[0] for p in pts]),
            np.array([p[1] for p in pts]),
            np.array([p[2] for p in pts]),
        )
        try:
            self._run(plan, "approach: the aim", "aim")
        except EngineError as exc:
            if "refused:" not in str(exc):
                raise
            log.warning(f"approach: no aim ({exc}); the last look from here")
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

    def _back_to_look(self, rec1, planned):
        """From the intermediate back to the look-at: the planned move or the line, reversed."""
        if planned is not None:
            q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
            self._run(
                av.same_turn(av.reverse_plan(planned), q_now),
                "approach: the planned move, reversed",
            )
        else:
            self._replay(rec1, "approach: the line, reversed")

    def _retreat_arm(self, item, got, grec, rec1, planned):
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
        self._back_to_look(rec1, planned)
        got["retreat"] = info

    def _run(self, path, label, kind="back-out"):
        """_execute (the 180-degree guard; the guard's body check, logged as `kind`) at the path's
        own pace. A stop part way (the driver aborts, the arm holding where it stopped): RELIEF_S
        of the path back the way it came, then the stop goes up."""
        try:
            with self._labelled(kind, label):
                self._v._execute(path, label, speed_scale=1.0)
        except EngineError as exc:
            if "refused:" in str(exc):  # the guard's: nothing was sent
                raise
            back = relief_path(path, np.asarray(self._v._arm.raw_joints(), dtype=float))
            if back is not None:
                try:
                    self._log.warning(f"{label}: stopped; backing {RELIEF_S:g} s the way it came")
                    with self._labelled("relief", f"{label}: relief"):
                        self._v._execute(back, f"{label}: relief", speed_scale=1.0)
                except Exception as exc:  # noqa: BLE001 -- the stop's own error goes up
                    self._log.error(f"{label}: no relief move ({exc!r}): the arm holds")
            raise

    def _replay(self, rec, label):
        """Send `rec` ((t, joints) as the arm went, joints unwrapped) reversed as one joint
        trajectory at approach_exit_speed_mps / approach_speed_mps of its own pace, shifted by
        whole turns to the driver's wrapped joints (same_turn), through _execute (the
        180-degree guard). Refused (raises, nothing sent) when the arm is more than REPLAY_TOL_RAD
        from where the recording ends."""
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

    def _wheels_back(self, f, item, done, home=False, front=None):
        """The chair backs while the stick is pulled back (y past -approach_deadzone), at
        |y| x approach_base_speed_mps at most, and stops when it is let go; the stick's turn and
        forward are not used. The arm is held still: no stream (the driver holds its joints).
        Returns b (the chair's progress from f's anchor, odometry) once done(b, d) is true, d how
        far it has backed. `home`: braking to stop at f's anchor (b = 0). Stale odometry, losing
        SHARED or a cancel stop the chair (raises)."""
        base, p, io, v = self._base, self.p, self._io, self._v
        if base is None or not p.base_enabled:
            return f.chair_progress()
        x0, y0, h0 = f.odom0
        fwd0 = np.array([math.cos(h0), math.sin(h0)])
        dt, v_cmd, b_start = 1.0 / BACK_RATE_HZ, 0.0, None
        name = item.cls.capitalize()
        beat = _Beat(io)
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
                sy = 0.0 if sample is None else float(sample[1])
                want = sy * p.base_speed if sy < -p.deadzone else 0.0
                if home and want < 0.0:
                    want = max(want, -math.sqrt(2.0 * p.base_accel * max(b, 0.0)))
                # up at base_accel, at once to zero when let go (the MIB brakes on its profile)
                v_cmd = 0.0 if want == 0.0 else max(want, v_cmd - p.base_accel * dt)
                base.drive(v_cmd)
                msg = "Chair backing up" if v_cmd < 0.0 else "Pull the joystick back"
                panel = (
                    f"Pull the joystick back to back the chair out with the {item.cls}."
                    if front is not None
                    else "Pull the joystick back to back the chair out."
                )
                io.show(self._plain(ap.RETREATING, f"{name}: backing out", msg, panel))
                time.sleep(dt)
        finally:
            base.stop()

    def _plain(self, phase, title, message, panel, buttons=()):
        from .shelf_view import Screen

        return Screen(
            phase, title=title, hints=("v back",), message=message, buttons=buttons, panel=panel
        )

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
        b_out = self._wheels_back(f2, item, done, front=front_grab)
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

    def _carry(self, item) -> bool:
        """The carry (retreat): the arm to home's tool point, the item's tilt held (_carry_move), in
        a thread; meanwhile the stick drives the chair as in ENABLED, forwarded in SHARED at
        BACK_RATE_HZ. Returns once the arm's move has ended and the stick has been centred
        CARRY_CENTRED_S: True if the arm reached the carry pose. Exit does not stop the driver's
        move (no stop short of a cancel): the arm finishes it; the chair keeps following the stick.
        A cancel stops the chair; losing SHARED stops it (raises)."""
        import threading

        v, io, base, log = self._v, self._io, self._base, self._log
        world = getattr(v, "_world", None)
        result = {}

        def move():
            try:
                if world is not None:
                    world.push([], "the carry: the fridge's boxes dropped")
                else:
                    v._arm.set_obstacles([])
                result["ok"], result["why"] = self._carry_move(item)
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
            base.stop()
        if result.get("ok"):
            log.info(f"carry: the arm holds the {item.cls} at home's tool point, level")
        else:
            log.warning(f"carry: the arm did not reach its carry pose: {result.get('why', '')}")
        return bool(result.get("ok"))

    def _carry_move(self, item) -> tuple[bool, str]:
        """The carry's arm move (in _carry's thread): the tool to home's tool point (FK of
        home_joints_rad) at its present orientation (the item's tilt kept), by the arm chain's
        local IK from here (level.Level.goal: the same branch; never cuRobo's own IK), then
        cuRobo's plan_to_joints to those joints, else a min-jerk joint line, the first whose tool
        tilts at most CARRY_TILT_DEG off the present on every waypoint; sent through the guard
        (the body check). (True, '') there; (False, why) with the arm holding the item where it
        is (no move found, or refused: nothing sent). Replaces go_to_preset(HOLD_LEVEL), which the
        driver plans unseen (no body check)."""
        from . import geometry as geo
        from . import twitch as tw

        v, log, arm = self._v, self._log, self._v._arm
        lv, home = getattr(v, "_level", None), getattr(v, "home_joints", None)
        if lv is None or home is None:
            return False, "no local IK to home (no arm chain or no home_joints_rad): the arm holds"
        q_now = np.asarray(arm.raw_joints(), dtype=float)
        ee = arm.ee_state()
        R_now = Rotation.from_quat(ee.orientation).as_matrix()
        T_cam_G = np.asarray(v._T_cam_G, dtype=float)
        p_home = (lv.cameras(np.asarray([home], dtype=float))[0] @ T_cam_G)[:3, 3]
        T_S_cam = geo.make_transform(R_now, p_home) @ geo.invert_transform(T_cam_G)
        q_goal, why = lv.goal(T_S_cam, q_now)
        if q_goal is None:
            return False, f"no local IK goal at home's tool point ({why}): the arm holds"
        q_goal = np.asarray(q_goal, dtype=float)
        up_now = R_now.T @ np.array([0.0, 0.0, 1.0])

        def tilt_deg(qs):
            R = (lv.cameras(np.asarray(qs, dtype=float)) @ T_cam_G)[:, :3, :3]
            ups = np.einsum("nji,j->ni", R, np.array([0.0, 0.0, 1.0]))
            return float(np.degrees(np.max(np.arccos(np.clip(ups @ up_now, -1.0, 1.0)))))

        tries = []
        plan = arm.plan_to_joints(q_goal, q_now)
        if getattr(plan, "success", False):
            tries.append(("plan", "carry: to home's tool point (cuRobo plan_to_joints)", plan))
        else:
            log.info(f"carry: no cuRobo joint plan ({getattr(plan, 'message', '')})")
        change = float(np.max(np.abs(_wrapped(q_goal - q_now))))
        pts = tw.min_jerk(q_now, q_goal, max(1.0, change / CARRY_JOINT_SPEED_RAD_S))
        line = JointPath(True, "", *(np.array([pt[k] for pt in pts]) for k in range(3)))
        tries.append(("line", "carry: to home's tool point (joint line)", line))
        whys = []
        for kind, label, path in tries:
            tilt = tilt_deg(path.q)
            if tilt > CARRY_TILT_DEG:
                whys.append(f"{kind}: the {item.cls} tilts {tilt:.0f} deg")
                log.info(f"{label}: the {item.cls} would tilt {tilt:.1f} deg: not sent")
                continue
            try:
                with self._labelled(kind, label):
                    v._execute(path, label)
            except EngineError as exc:
                if "refused:" not in str(exc):
                    raise
                whys.append(f"{kind}: {exc}")
                continue
            log.info(f"{label}: the {item.cls} tilted at most {tilt:.1f} deg")
            return True, ""
        return False, "; ".join(whys) + ": the arm holds"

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
        q_goal = np.asarray(q_goal, dtype=float)
        cands = []
        plan = v._arm.plan_to_joints(q_goal, q_now)
        if getattr(plan, "success", False):
            out = lv.level(plan, fridge_boxes(v._front, self._cfg), rammp_arm.GO_TO_SPEED_SCALE)
            log.info(f"look-at: {lvl.describe(out)}")
            cands.append(("plan", "cuRobo's plan_to_joints", out.plan))
        else:
            log.info(f"approach: no cuRobo joint plan ({getattr(plan, 'message', '')})")
        cands += [("joint path", name, path) for name, path in joint_paths(q_now, q_goal)]
        check = SimCorridor(v._front, self._cfg, fwd, q_now, self.min_clear, self.forearm)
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

        above = shelf_grab.shelf_above(
            item, getattr(self._v, "_rows", []), float(self._cfg["row_gap_m"])
        )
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

        return ap.chair_window(ok_at, room, self.p)

    def _grab_here(self, item, fwd, b, recorder=None):
        """The last look (the wrapped Views' refine_item, when it has one), then its grab
        (shelf_grab with grab_mode "grasp") from where the arm is, the chair b forward: the held
        front and the item moved -b along the chair's forward axis, as the arm sees them now. The
        front stays moved (cuRobo's boxes, the retreat)."""
        v = self._v
        if abs(b) > 0.001:
            d = -b * np.asarray(fwd, dtype=float)
            v._front = ap.shifted_front(v._front, d)
            item = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
        refine = getattr(v, "refine_item", None)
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
        if phase == "approach":
            self._show_phase(item, "reach")
        elif phase == "grasp" and "clos" in str(message):
            self._show_phase(item, "close")
        elif phase == "raise":
            self._show_phase(item, "lift")

    def _show_phase(self, item, what):
        """The panel and the feed's title for a step of the grab or its way back."""
        from .shelf_view import Screen

        name, cls = item.cls.capitalize(), item.cls
        title, panel = {
            "reach": ("reaching in", f"Reaching in for the {cls}."),
            "close": ("closing on it", f"Closing the gripper on the {cls}."),
            "lift": ("lifting it", f"Lifting the {cls} off the shelf."),
            "return": ("bringing it out", f"Bringing the {cls} out of the fridge."),
            "back": ("backing out", f"The grab stopped: backing out from the {cls}."),
        }[what]
        try:
            phase = ap.RETREATING if what in ("return", "back") else ap.APPROACHING
            self._io.show(Screen(phase, title=f"{name}: {title}", message=title.capitalize(),
                                 panel=panel))  # fmt: skip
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
        open: the grab's recording reversed as it went (its first RELIEF_S the relief); closed on
        the item: approach.grab_return's way back (the lift kept). Then the aim reversed; the
        caller then takes the line back to the look-at. A failure here leaves the arm holding."""
        log = self._log
        rec = [(t, q) for t, q, _ in grec.rec]
        log.warning(f"approach: the grab stopped ({exc}): backing out the way it went")
        self._show_phase(item, "back")
        holding = False
        try:
            holding = float(self._v._arm.gripper_state().position) >= GRIP_HOLDING
        except Exception as e:  # noqa: BLE001 -- unknown: as open (the recording reversed)
            log.warning(f"approach: no gripper state ({e!r}): taken as open")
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
        else:
            self._replay(rec, "approach: the stopped grab, reversed")
        self._unaim()

    def _settle(self):
        arm, t_still = self._v._arm, None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ee = arm.ee_state()
            if float(np.linalg.norm(ee.linear)) < 0.005:
                t_still = t_still or time.monotonic()
                if time.monotonic() - t_still >= STILL_S:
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

    def follow(self, f: ap.Follower, item, auto: float | None = None, retreat=False) -> str:
        """Stream until Grab (ready), exit, out (back at the start, chair home) or a stop. `auto`:
        a fixed stick (the retreat after an exit), the stick and the buttons then unused."""
        v, io, base = self._v, self._io, self._base
        arm = v._arm
        hold = ap.SideHold(self.p)
        dt = 1.0 / RATE_HZ
        q_prev = np.asarray(arm.raw_joints(), dtype=float)
        turned = np.zeros(len(q_prev))
        k, last = 0, time.monotonic()
        q0 = q_prev.copy()
        rec = self.last_rec = [(time.monotonic(), q0.copy())]  # unwrapped: q0 + summed steps
        relief = False
        phase = ap.RETREATING if ((auto is not None and auto < 0) or retreat) else ap.APPROACHING
        beat = _Beat(io)
        beat(phase, 0.0, f"{phase} {item.item_id}: the stick moves the gripper")
        try:
            with arm.stream(CONTROLLER, timeout_s=STREAM_TIMEOUT_S) as s:
                while True:
                    now = time.monotonic()
                    ee = arm.ee_state()
                    if ee.age_s > EE_STALE_S:
                        raise stopped(f"/ee_state is {ee.age_s:.2f} s old")
                    R = Rotation.from_quat(ee.orientation).as_matrix()
                    p_tool = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
                    q = np.asarray(arm.raw_joints(), dtype=float)
                    step = q - q_prev
                    step[rammp_arm.CONTINUOUS] = (step[rammp_arm.CONTINUOUS] + math.pi) % (
                        2 * math.pi
                    ) - math.pi
                    turned += step
                    q_prev = q
                    rec.append((now, q0 + turned))
                    if float(np.max(np.abs(turned))) > self.max_turn:
                        raise stopped(
                            f"a joint turned {math.degrees(np.max(np.abs(turned))):.0f}"
                            f" deg in the approach"
                        )
                    if base is not None and self.p.base_enabled:
                        got = base.odometry()
                        if got is None or got[1] > ODOM_STALE_S:
                            raise stopped("the chair's odometry stopped")
                        odom, age = got
                    else:
                        odom, age = f.odom0, 0.0
                    sample = io.stick() if auto is None or auto > 0 else None
                    y = auto if auto is not None else (None if sample is None else sample[1])
                    x = 0.0 if auto is not None else (None if sample is None else sample[0])
                    tk = f.tick(
                        min(max(now - last, 1e-3), 0.05),
                        ap.stick_speed(x, y, self.p),
                        odom,
                        age,
                        p_tool,
                        R,
                        ee.force,
                    )
                    last = now
                    if tk.why:
                        relief = "force" in tk.why or "blocked" in tk.why
                        raise stopped(tk.why)
                    s.send(ap.flange_twist(tk.lin, tk.ang, R, rammp_arm.TOOL_Z))
                    if k % BASE_EVERY == 0:
                        why = self._lost()
                        if why:
                            raise stopped(why)
                        if base is not None and self.p.base_enabled:
                            base.drive(tk.base)
                    if auto is None or auto > 0:  # Exit (or held sideways) also stops the move in
                        button = io.button()
                        if button == GRAB and tk.ready and auto is None:
                            return GRAB
                        if button == EXIT or hold.update(sample, now):
                            return EXIT
                    if auto is not None and auto > 0:
                        if tk.s_cmd >= f.s_max - 1e-6 and tk.s >= f.s_max - ARRIVED_M:
                            return "arrived"
                    elif tk.out and (auto is not None or (y is not None and y < -self.p.deadzone)):
                        return "out"
                    beat(phase, 0.0, self._progress_text(phase, item, tk, hold, now))
                    if k % SHOW_EVERY == 0:
                        io.show(self._screen(item, f, tk, hold, now, auto, retreat))
                    k += 1
                    time.sleep(max(0.0, dt - (time.monotonic() - now)))
        except EngineError:
            if relief:  # not left pressing on what it met: back the way it just came
                self._relieve(rec)
            raise
        finally:
            if base is not None:
                base.stop()

    @staticmethod
    def _progress_text(phase, item, tk, hold, now) -> str:
        text = f"{phase} {item.item_id}: the gripper {max(0.0, tk.s) * 100:.0f} cm along"
        if tk.b:
            text += f", the chair {tk.b * 100:.0f} cm in"
        if tk.ready:
            text += ", grab ready"
        if hold.countdown(now) is not None:
            text += ", exit countdown"
        return text

    def drive_in(self, d: ap.ChairDrive, item) -> str:
        """The drive-in (`d`, approach.ChairDrive), at BACK_RATE_HZ: the arm holds its joints (no
        stream: the driver holds them) and rides with the chair; the stick drives the chair as in
        ENABLED up to the pre-grasp distance, stopping short of contact by itself. GRAB (Grab
        pressed, ready), EXIT (Exit, or held sideways) or "out" (pulled back with the chair home).
        Stops (the chair zeroed, EngineError): stale odometry, losing SHARED, a force on the gripper
        past approach_force_stop_n (it met something), a joint moving (the arm must hold), a
        cancel."""
        v, io, base, log = self._v, self._io, self._base, self._log
        arm = v._arm
        hold = ap.SideHold(self.p)
        dt = 1.0 / BACK_RATE_HZ
        beat = _Beat(io)
        q0 = np.asarray(arm.raw_joints(), dtype=float)
        f0 = np.asarray(arm.ee_state().force, dtype=float)[:3]
        log.info(
            f"approach: the drive-in: the arm holds {move_joints_text(q0)} rad and rides with the "
            f"chair; it stops by itself with the chair {d.b_ready * 100:.0f} cm in"
            + (f", and short of {d.b_stop * 100:.0f} cm" if math.isfinite(d.b_stop) else "")
        )
        last, k = time.monotonic(), 0
        try:
            while True:
                v._ctx.checkpoint()
                now = time.monotonic()
                got = base.odometry()
                if got is None or got[1] > ODOM_STALE_S:
                    raise stopped("the chair's odometry stopped")
                why = self._lost()
                if why:
                    raise stopped(why)
                ee = arm.ee_state()
                df = float(np.linalg.norm(np.asarray(ee.force, dtype=float)[:3] - f0))
                if df > self.p.force_stop:
                    raise stopped(f"a force of {df:.0f} N on the gripper as the chair drove in")
                q = np.asarray(arm.raw_joints(), dtype=float)
                if float(np.max(np.abs(_wrapped(q - q0)))) > MOVED_TOL_RAD:
                    raise stopped("the arm moved while it should hold")
                sample = io.stick()
                tk = d.tick(min(max(now - last, 1e-3), 0.2), sample, base.profile(), *got)
                last = now
                base.drive(tk.v)
                button = io.button()
                if button == GRAB and tk.ready:
                    return GRAB
                if button == EXIT or hold.update(sample, now):
                    return EXIT
                sy = 0.0 if sample is None else float(sample[1])
                if sy < -self.p.deadzone and tk.b <= self.p.base_home_tol and tk.v == 0.0:
                    return "out"  # pulled back with the chair home: choosing again
                beat(
                    ap.APPROACHING,
                    0.0,
                    f"{ap.APPROACHING} {item.item_id}: the chair {tk.b * 100:.0f} cm in, the "
                    f"gripper {max(tk.to_go, 0.0) * 100:.0f} cm from the pre-grasp distance"
                    + (", grab ready" if tk.ready else "")
                    + (", exit countdown" if hold.countdown(now) is not None else ""),
                )
                if k % 2 == 0:
                    io.show(self._drive_screen(item, tk, hold, now))
                if k % 10 == 0 and (tk.v != 0.0 or abs(d.v_meas) > ap.STILL_MPS):
                    # the chair's own record (chair 12-08: 21 cm driven against a 15 cm limit, and
                    # no trace to say why): odometry's b, the command, the measured speed, age
                    log.info(
                        f"approach: the drive-in: chair {tk.b * 100:.1f} cm in (stop "
                        f"{d.b_ready * 100:.1f}), commanded {tk.v:.3f} m/s, measured "
                        f"{d.v_meas:.3f} m/s, odometry {got[1] * 1000:.0f} ms old"
                    )
                k += 1
                time.sleep(max(0.0, dt - (time.monotonic() - now)))
        finally:
            base.stop()
            log.info(
                f"approach: the drive-in ended with the chair {d.chair_progress() * 100:.1f} cm in "
                f"(at most {max((r[1] for r in d.trace), default=0.0) * 100:.1f}; the stop "
                f"{d.b_ready * 100:.1f}) "
                f"({len(d.trace)} ticks)"
            )

    def _drive_screen(self, item, tk, hold, now):
        from .shelf_view import Screen

        name = item.cls.capitalize()
        if tk.ready:
            msg, panel = "Grab ready", f"Grab ready: press Grab to pick up the {item.cls}."
        elif tk.at_fence:
            msg, panel = f"Can't get closer to the {item.cls}", "Stop here."
        elif tk.to_go > 0.0:
            msg = f"Drive forward: {tk.to_go * 100:.0f} cm"
            panel = f"Push the joystick to drive closer to the {item.cls}."
        else:
            msg, panel = "", "Hold still."
        return Screen(
            ap.APPROACHING,
            title=f"{name}: drive up to it",
            hints=("^ drive forward", "v back", "hold < or > to exit"),
            message=msg,
            countdown=hold.countdown(now),
            buttons=(GRAB, EXIT) if tk.ready else (EXIT,),
            panel=panel,
        )

    def _relieve(self, rec):
        """After a force or stall stop (the stream closed, the arm holding where it met
        something): RELIEF_S of the joints it just came by, reversed, at their own pace. Logged;
        a failure here leaves it holding."""
        path = reversed_path(rec, 1.0, RELIEF_S)
        if path is None or not _moved([(t, q) for t, q in zip(path.t, path.q, strict=True)]):
            return
        try:
            path = av.same_turn(path, np.asarray(self._v._arm.raw_joints(), dtype=float))
            self._log.warning(
                f"approach: backing {RELIEF_S:g} s along the joints it came by, off what it met"
            )
            with self._labelled("relief", "approach: relief"):
                self._v._execute(path, "approach: relief", speed_scale=1.0)
        except Exception as exc:  # noqa: BLE001 -- the stop's own error goes up
            self._log.error(f"approach: no relief move ({exc!r}): the arm holds")

    def _screen(self, item, f, tk, hold, now, auto, retreat=False):
        from .shelf_view import Screen

        name = item.cls.capitalize()
        exit_hint = "hold < or > to exit"
        if auto is not None and auto > 0:
            title = f"{name}: moving to it"
            msg, hints, panel = "", (exit_hint,), f"Moving the gripper toward the {item.cls}."
        elif auto is not None:
            title, msg, hints, panel = f"{name}: backing out", "Backing out", (), "Backing out."
        elif retreat:
            title = f"{name}: {max(0.0, tk.s) * 100:.0f} cm to bring out"
            msg = "Chair backing up" if tk.chair == "back" else ""
            hints = ("v bring it out", exit_hint)
            panel = f"Pull the joystick to bring the {item.cls} out."
        else:  # the chair phase
            title = f"{name}: drive up to it"
            hints = ("^ drive forward", "v back", exit_hint)
            if tk.ready:
                msg, panel = "Grab ready", f"Grab ready: press Grab to pick up the {item.cls}."
            elif tk.b < f.b_need - 0.005:
                msg = "Drive forward"
                panel = f"Push the joystick to drive closer to the {item.cls}."
            elif tk.b >= f.b_max - 0.005:
                msg, panel = f"Can't get closer to the {item.cls}", "Stop here."
            else:
                msg, panel = "", "Hold still."
        buttons = (
            (GRAB, EXIT)
            if tk.ready and auto is None and not retreat
            else (() if auto is not None and auto < 0 else (EXIT,))
        )
        phase = ap.RETREATING if (auto is not None and auto < 0) or retreat else ap.APPROACHING
        return Screen(
            phase,
            title=title,
            hints=hints,
            message=msg,
            countdown=None if auto is not None and auto < 0 else hold.countdown(now),
            buttons=buttons,
            panel=panel,
        )
