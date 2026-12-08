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
                     (approach.corridor), then the arm folding back as the chair closes in to the
                     window's far end (approach.fold_check). Refused: nothing moved, the user
                     chooses again
                   4 follow(auto=+1): the arm streams to the intermediate by itself (Exit or held
                     sideways stops it and backs out)
                   5 follow (the chair phase, Follower.chair_only): the stick drives the chair
                     forward / back (its turn ignored) while the gripper is held in the room (the
                     arm folds back); "Drive forward" until can_reach, "Grab ready" there. Grab:
                     the item and the front moved -b, the wrapped Views' refine_item (the last
                     look), then its grab from here, then the retreat (as the approach's, holding
                     the item) and shelf view's exit. Refused, Exit or held sideways: the chair
                     backs home by itself, then the arm back along the line to the look-at
                     (choosing again, or shelf view's exit)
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
REFINE_HEIGHT_MIN = 0.7  # the last look's height under this x the scan's: the scan's kept
GRIP_HOLDING = 0.15  # the gripper closed past this (0 open .. 1): it holds the item
AIM_TOL_DEG = 2.0  # the camera this close to the item's direction already: no aim move
TWIST_TOPIC = "/base/setpoint/twist"
GRAB, EXIT = "grab", "exit"
EXIT_BACK = "exit_back"  # back out by itself, then choosing again


WALL_KEYS = ("obstacle_body_depth_m", "back_wall_measured_m")  # the views' measured back wall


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


def _moved(rec, tol=MOVED_TOL_RAD) -> bool:
    if len(rec) < 2:
        return False
    q = np.array([r[1] for r in rec], dtype=float)
    return float(np.max(np.abs(q - q[0]))) > tol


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

    def drive(self, vx: float) -> None:
        m = self._Twist()
        m.twist.linear.x = float(vx)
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
    fridge's boxes (obstacles.fridge_boxes on the held front) as bodies moved b toward the arm."""

    def __init__(self, front, cfg, u, seed):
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
        return self.sim.clearance(self.rb, q, self.bodies)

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
        self.last = None  # the last session's numbers (the result's "approach")
        self.last_rec = []  # the last follow's (t, joints) ticks
        self.aimed = None  # the aim move before the last look (reversed on the way back)

    def __getattr__(self, name):
        return getattr(self._v, name)

    # -------------------------------------------------------------- the session

    def grab(self, item):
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
        # 3 checked on the sim before anything moves: the line, then the arm folding back as the
        # chair closes in to b_max (the tool held in the room)
        q_back = np.asarray(arm.raw_joints(), dtype=float)  # the look-at: where back returns
        check = SimCorridor(v._front, self._cfg, fwd, q_back)
        try:
            t0 = time.monotonic()
            c = ap.corridor(line, 0.0, self.p, check.ik, check.clearance, self.min_clear, b_max=0.0)
            line_ok = c.ok and c.s_max >= line.s_end - 0.005
            fold = None
            if line_ok:
                fold = ap.fold_check(
                    line.at(line.s_end),
                    line.quat,
                    fwd,
                    b_max,
                    check.ik,
                    check.clearance,
                    self.min_clear,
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
        planned = None
        if not line_ok:
            # a low item: the straight tool line out of the look-at folds the elbow to its limit.
            # ONE planned move to the same intermediate pose instead (level.py's pattern: local
            # IK goal, plan_to_joints, J7 turned per waypoint against the camera's roll)
            log.info(
                f"approach: the straight line to the intermediate can't be followed "
                f"({c.why or 'IK lost along it'}): one planned move to it instead"
            )
            planned, why = self._plan_intermediate(line, q_back)
            if planned is None:
                log.warning(f"approach: refused: no planned move to the intermediate: {why}")
                return None
            check = SimCorridor(v._front, self._cfg, fwd, planned.q[-1])
            try:
                fold = ap.fold_check(
                    line.at(line.s_end),
                    line.quat,
                    fwd,
                    b_max,
                    check.ik,
                    check.clearance,
                    self.min_clear,
                )
            finally:
                check.close()
        path = "ONE PLANNED MOVE" if planned is not None else "the straight line"
        log.info(
            f"approach: to the intermediate by {path}; fold "
            f"{'clear' if fold.ok else 'REFUSED: ' + fold.why} (min clearance "
            f"{fold.min_clear * 100:.1f} cm)"
        )
        if not fold.ok:
            log.warning(f"approach: refused: {fold.why}")
            return None
        # 4 to the intermediate, by itself (Exit stops it and backs out)
        if planned is not None:
            v._execute(planned, "approach: to the intermediate (planned)")  # the 180-deg guard
            self._settle()
            out = "arrived"
        else:
            v._push_world("approach: the intermediate")
            odom = self._odom_now()[0] if self.p.base_enabled else (0.0, 0.0, 0.0)
            f1 = ap.Follower(
                line, T_base_S, odom, self.p, s_max=line.s_end, b_max=0.0, offer_grab=False
            )
            out = self.follow(f1, item, auto=1.0)
        rec1 = self.last_rec  # the line's joints as the arm went: the way back is their reverse
        rec2, f2 = [], None
        if out == "arrived":
            if self.p.base_enabled:
                # 5 the chair: the stick drives it forward / back, the gripper held in the room
                odom = self._odom_now()[0]
                f2 = ap.Follower(
                    line,
                    T_base_S,
                    odom,
                    self.p,
                    s_max=line.s_end,
                    b_max=b_max,
                    s_start=line.s_end,
                    b_need=b_need,
                    chair_only=True,
                )
                out = self.follow(f2, item)
                rec2 = self.last_rec  # the fold as the chair closed in
                b = f2.chair_progress()
            else:  # approach_chair off: the grab reaches from here (_window): straight to it
                out, b = GRAB, 0.0
            self.last = {
                "line_m": round(line.s_end, 3),
                "chair_m": round(b, 3),
                "ended": out,
                "line_min_clear_m": round(c.min_clear, 3),
                "fold_min_clear_m": round(fold.min_clear, 3),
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
                        self._chair_home(f2)
                    if f2 is not None and _moved(rec2):
                        self._replay(rec2, "approach: the fold, reversed")
                    self._back_to_look(rec1, planned)
                    io.warn(f"approach: the grab of {item.item_id} stopped: backed out to the look")
                    return {"ended": "exit", "why": "grab_failed"}
                if got is not None:
                    got = dict(got)
                    got.update(approach=self.last, chair_moved_m=round(b, 3))
                    if got.get("executed") is not False:
                        if f2 is not None:
                            self.retreat(item, T_base_S, fwd, b, got, f2)
                        else:
                            self._retreat_arm(item, got, grec, rec1, planned)
                        got["home_after"] = True  # shelf_view: home, then driving handed back
                    return got
                io.warn(f"approach: the grab of {item.item_id} was refused: backing out")
                v._front = ap.shifted_front(v._front, b * fwd)  # where it was, the chair at 0
                out = EXIT_BACK
        # the way back, every leg a joint path the arm has just been on, reversed (a Cartesian
        # stream back lets the 7-DoF arm drift in its null space: twin cp3, the upper arm on the
        # seat): the aim reversed, the chair home with the arm held still, the fold reversed, the
        # line reversed
        self._unaim()
        if f2 is not None and abs(f2.chair_progress()) > self.p.base_home_tol:
            io.info("approach: the chair backing out")
            self._chair_home(f2)
        if f2 is not None and _moved(rec2):
            io.info("approach: the arm unfolding as it folded")
            self._replay(rec2, "approach: the fold, reversed")
        io.info("approach: back to the look-at")
        self._back_to_look(rec1, planned)
        # shelf_view: "exit" goes on to its exit (home, hand-back); "back" to choosing again
        return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}

    def _aim(self, item):
        """The camera turned from where it is to look at the item's centre, upright
        (poses.look_at: image x level), by ONE planned move (level.plan_lookat's pattern, the
        fridge's boxes in cuRobo's world): the line ends looking where the look-at did, which can
        put an item near the fridge's edge out of the frame at this range (chair 12-08: cup_2, top
        left, "no cup seen"). Returns the plan run (reversed on the way back), or None: already
        within AIM_TOL_DEG, or no plan (logged; the last look runs from here)."""
        from . import geometry as geo
        from . import items as itm
        from . import level as lvl
        from . import poses
        from .obstacles import fridge_boxes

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
        T_S_cam_new = geo.make_transform(R_cam, T_S_cam[:3, 3])
        T_S_G_new = T_S_cam_new @ v._T_cam_G
        v._push_world("approach: the aim")
        lv = getattr(v, "_level", None) if getattr(v, "lookat_level", False) else None
        boxes = fridge_boxes(v._front, self._cfg) if lv is not None else ()
        q_now = np.asarray(arm.raw_joints(), dtype=float)
        plan = lvl.plan_lookat(
            arm, lv, T_S_cam_new, T_S_G_new, q_now, boxes, rammp_arm.GO_TO_SPEED_SCALE, log
        )
        if not plan.success:
            log.warning(
                f"approach: no plan to aim the camera at {item.item_id} ({turn:.0f} deg): "
                f"{str(plan.message).strip()}; the last look from here"
            )
            return None
        log.info(f"approach: the camera turned {turn:.0f} deg to look at {item.item_id}")
        self._run(plan, "approach: the aim")
        self._settle()
        return plan

    def _unaim(self):
        """The aim move reversed (back to the line's end), if there was one."""
        aimed, self.aimed = self.aimed, None
        if aimed is not None:
            q_now = np.asarray(self._v._arm.raw_joints(), dtype=float)
            self._run(av.same_turn(av.reverse_plan(aimed), q_now), "approach: the aim, reversed")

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

    def _run(self, path, label):
        """_execute (the 180-degree guard) at the path's own pace. A stop part way (the driver
        aborts, the arm holding where it stopped): RELIEF_S of the path back the way it came, then
        the stop goes up."""
        try:
            self._v._execute(path, label, speed_scale=1.0)
        except EngineError:
            back = relief_path(path, np.asarray(self._v._arm.raw_joints(), dtype=float))
            if back is not None:
                try:
                    self._log.warning(f"{label}: stopped; backing {RELIEF_S:g} s the way it came")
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
        self._run(path, label)

    def _chair_home(self, f):
        """The chair back to where its phase started (f's odometry anchor), the arm held still (no
        stream: the driver holds the joints), braking in time; the twist with SharedBase's token."""
        base, p = self._base, self.p
        if base is None or not p.base_enabled:
            return
        x0, y0, h0 = f.odom0
        fwd0 = np.array([math.cos(h0), math.sin(h0)])
        dt, v_cmd = 1.0 / 20.0, 0.0
        t_end = time.monotonic() + abs(f.chair_progress()) / max(p.base_speed, 1e-3) * 3.0 + 5.0
        try:
            while True:
                got = base.odometry()
                if got is None or got[1] > ODOM_STALE_S:
                    raise stopped("the chair's odometry stopped")
                (x, y, _), _ = got
                b = f.b0 + float(np.array([x - x0, y - y0]) @ fwd0)
                if b <= p.base_home_tol:
                    return
                if time.monotonic() > t_end:
                    raise stopped(f"the chair is still {b * 100:.0f} cm out after its time")
                why = self._lost()
                if why:
                    raise stopped(why)
                want = -min(p.base_speed, math.sqrt(2.0 * p.base_accel * max(b, 0.0)))
                v_cmd = max(want, v_cmd - p.base_accel * dt)
                base.drive(v_cmd)
                self._v._ctx.checkpoint()
                time.sleep(dt)
        finally:
            base.stop()

    def _plan_intermediate(self, line, q_now):
        """(plan, '') to the line's end pose, the tool as at the look-at, or (None, why): the level
        look-at's pattern (level.plan_lookat: a local IK goal from q_now, plan_to_joints, J7 turned
        per waypoint against the camera's roll; cuRobo's own IK only without a local goal). Not
        run; cuRobo has the fridge's boxes."""
        from . import geometry as geo
        from . import level as lvl
        from .obstacles import fridge_boxes

        v = self._v
        R = Rotation.from_quat(line.quat).as_matrix()
        T_S_G = geo.make_transform(R, line.at(line.s_end))
        T_S_cam = T_S_G @ geo.invert_transform(v._T_cam_G)
        v._push_world("approach: the intermediate (planned)")
        lv = getattr(v, "_level", None) if getattr(v, "lookat_level", False) else None
        boxes = fridge_boxes(v._front, self._cfg) if lv is not None else ()
        plan = lvl.plan_lookat(
            v._arm, lv, T_S_cam, T_S_G, q_now, boxes, rammp_arm.GO_TO_SPEED_SCALE, self._log
        )
        if not plan.success:
            return None, str(plan.message).strip() or "no plan"
        return plan, ""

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

    def retreat(self, item, T_base_S, fwd, b_now, got, f2=None):
        """After the grab's lift, holding the item: back out along the chair's forward axis from
        where the hand is to approach_start_out_m in front of the front, by itself at
        approach_exit_speed_mps, as ONE joint trajectory: the joints corridor_back solved and
        checked every 2 cm (no Cartesian stream: twin cp3). Then the chair home (f2's anchor),
        the arm held still."""
        v, log, arm = self._v, self._log, self._v._arm
        fwd = np.asarray(fwd, dtype=float)
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p_tool = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        front0 = ap.shifted_front(v._front, b_now * fwd)  # the front with the chair at 0
        line0 = ap.back_line(p_tool + b_now * fwd, R, front0, fwd, self.p)
        a_now = line0.s_end - b_now
        q_now = np.asarray(arm.raw_joints(), dtype=float)
        check = SimCorridor(front0, self._cfg, fwd, q_now)
        try:
            c = ap.corridor_back(
                line0, b_now, a_now, self.p, check.ik, check.clearance, self.min_clear
            )
        finally:
            check.close()
        log.info(
            f"retreat: {a_now * 100:.0f} cm back out by the arm, then the chair "
            f"{b_now * 100:.0f} cm home; corridor {'clear' if c.ok else 'REFUSED'}, min clearance "
            f"{c.min_clear * 100:.1f} cm ({c.where})"
        )
        if not c.ok:
            raise stopped(f"no checked way back out with the {item.cls}: {c.why}")
        path = joint_line([q for _, q in c.joints], 0.02 / max(self.p.exit_speed, 1e-3))
        if path is not None:
            path = av.same_turn(path, np.asarray(arm.raw_joints(), dtype=float))
            off = float(np.max(np.abs(np.asarray(path.q[0]) - arm.raw_joints())))
            if off > REPLAY_TOL_RAD:
                raise stopped(f"retreat: the checked path starts {math.degrees(off):.1f} deg off")
            self._io.info(f"approach: bringing the {item.cls} out")
            v._execute(path, "retreat: out of the fridge (checked joints)", speed_scale=1.0)
        if f2 is not None and abs(f2.chair_progress()) > self.p.base_home_tol:
            self._chair_home(f2)
        b = f2.chair_progress() if f2 is not None else 0.0
        v._front = ap.shifted_front(front0, -b * fwd) if abs(b) > 0.005 else front0
        got["retreat"] = {
            "line_m": round(line0.s_end, 3),
            "chair_end_m": round(b, 3),
            "corridor_min_clear_m": round(c.min_clear, 3),
        }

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
        io.progress(phase, 0.0, f"{phase} {item.item_id}: the stick moves the gripper")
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
