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
from dataclasses import replace

import numpy as np
import rammp_arm
from scipy.spatial.transform import Rotation

from capability_engine import EngineError

from . import approach as ap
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
TWIST_TOPIC = "/base/setpoint/twist"
GRAB, EXIT = "grab", "exit"
EXIT_BACK = "exit_back"  # back out by itself, then choosing again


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
        base_enabled=bool(cfg["approach_base_follow"]),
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
        self._v, self._io, self._cfg, self._base = views, io, cfg, base
        self._lost = shared_lost  # '' while the chair is ours in SHARED
        self._log = log
        self.p = params_from(cfg)
        if base is None and self.p.base_enabled:
            self.p = replace(self.p, base_enabled=False)
        self.max_turn = math.radians(float(cfg["approach_max_joint_turn_deg"]))
        self.min_clear = float(cfg["approach_corridor_clear_m"])
        self.base_frame = cfg["approach_base_frame"]
        self.last = None  # the last session's numbers (the result's "approach")

    def __getattr__(self, name):
        return getattr(self._v, name)

    # -------------------------------------------------------------- the session

    def grab(self, item):
        v, io, log = self._v, self._io, self._log
        arm = v._arm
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
            room, room_why = 0.0, "approach_base_follow off"
        elif yaw_why:
            room, room_why = 0.0, yaw_why
        b_need, b_max, why = self._window(item, fwd, room, above)
        if b_need is None:
            log.warning(f"approach: the grab can't reach {item.item_id}: {why}; {room_why}")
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
        if out == "arrived":
            # 5 the chair: the stick drives it forward / back, the gripper held in the room
            odom = self._odom_now()[0] if self.p.base_enabled else (0.0, 0.0, 0.0)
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
            b = f2.chair_progress()
            self.last = {
                "line_m": round(line.s_end, 3),
                "chair_m": round(b, 3),
                "ended": out,
                "line_min_clear_m": round(c.min_clear, 3),
                "fold_min_clear_m": round(fold.min_clear, 3),
            }
            if out == GRAB:
                got = self._grab_here(item, fwd, b)
                if got is not None:
                    got = dict(got)
                    got.update(approach=self.last, chair_moved_m=round(b, 3))
                    if got.get("executed") is not False:
                        self.retreat(item, T_base_S, fwd, b, got)
                        got["home_after"] = True  # shelf_view: home, then driving handed back
                    return got
                io.warn(f"approach: the grab of {item.item_id} was refused: backing out")
                v._front = ap.shifted_front(v._front, b * fwd)  # where it was, the chair at 0
                out = EXIT_BACK
            if out in (EXIT, EXIT_BACK) and abs(f2.chair_progress()) > self.p.base_home_tol:
                io.info("approach: the chair backing out")
                self.follow(f2, item, auto=-1.0)
            b = f2.chair_progress()
            if abs(b) > 0.005:
                self._log.info(f"approach: the chair ended {b * 100:.1f} cm from its start")
        # back to the look-at (the arm alone), then the exit or choosing again
        io.info("approach: back to the look-at")
        if planned is not None:
            self._plan_back(q_back)
            return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p_now = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        s_now = float((p_now - line.p0) @ line.u)
        odom = self._odom_now()[0] if self.p.base_enabled else (0.0, 0.0, 0.0)
        back = replace(self.p, speed=self.p.exit_speed)
        f3 = ap.Follower(
            line,
            T_base_S,
            odom,
            back,
            s_max=line.s_end,
            b_max=0.0,
            s_start=max(0.0, min(s_now, line.s_end)),
            offer_grab=False,
        )
        self.follow(f3, item, auto=-1.0)
        # shelf_view: "exit" goes on to its exit (home, hand-back); "back" to choosing again
        return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}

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

    def _plan_back(self, q_back):
        """The planned move back to the look-at's joints (after a planned intermediate), levelled
        as the look-at is; the 180-degree guard."""
        from . import level as lvl
        from .obstacles import fridge_boxes

        v = self._v
        v._push_world("approach: back to the look-at")
        plan = v._arm.plan_to_joints(q_back, v._arm.raw_joints())
        if not plan.success:
            raise stopped(f"no plan back to the look-at: {plan.message}")
        lv = getattr(v, "_level", None) if getattr(v, "lookat_level", False) else None
        if lv is not None:
            out = lv.level(plan, fridge_boxes(v._front, self._cfg), rammp_arm.GO_TO_SPEED_SCALE)
            self._log.info(f"approach back: {lvl.describe(out)}")
            plan = out.plan
        v._execute(plan, "approach: back to the look-at")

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

    def _grab_here(self, item, fwd, b):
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
        if refine is None:
            self._log.warning("approach: no refine_item: grabbing on the moved estimate")
        else:
            item = refine(item)
            if item is None:
                return None
        return v.grab(item)

    def retreat(self, item, T_base_S, fwd, b_now, got):
        """After the grab's lift, holding the item: the stick backs it out along the chair's
        forward axis from where the hand is, the chair reversing home once the tool is out of the
        front (the approach's allocation). Checked first as the approach is (corridor_back)."""
        v, log, arm = self._v, self._log, self._v._arm
        fwd = np.asarray(fwd, dtype=float)
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p_tool = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        front0 = ap.shifted_front(v._front, b_now * fwd)  # the front with the chair at 0
        line0 = ap.back_line(p_tool + b_now * fwd, R, front0, fwd, self.p)
        a_now = line0.s_end - b_now
        check = SimCorridor(front0, self._cfg, fwd, arm.raw_joints())
        try:
            c = ap.corridor_back(
                line0, b_now, a_now, self.p, check.ik, check.clearance, self.min_clear
            )
        finally:
            check.close()
        log.info(
            f"retreat: {line0.s_end * 100:.0f} cm back out, the chair {b_now * 100:.0f} cm "
            f"home; corridor {'clear' if c.ok else 'REFUSED'}, min clearance "
            f"{c.min_clear * 100:.1f} cm ({c.where})"
        )
        if not c.ok:
            raise stopped(f"no checked way back out with the {item.cls}: {c.why}")
        odom = self._odom_now() if self.p.base_enabled else ((0.0, 0.0, 0.0), 0.0)
        # the line where the arm sees it now (the chair b_now forward), the follower's b from 0
        line_now = replace(line0, p0=line0.p0 - b_now * fwd)
        f = ap.Follower(
            line_now,
            T_base_S,
            odom[0],
            self.p,
            s_max=line0.s_end,
            b_max=b_now,
            s_start=line0.s_end,
            b0=b_now,
            offer_grab=False,
        )
        out = self.follow(f, item, retreat=True)
        if out == EXIT:
            f.p = replace(f.p, speed=f.p.exit_speed)
            self.follow(f, item, auto=-1.0, retreat=True)
        b = f.chair_progress()
        if abs(b) > 0.005:
            v._front = ap.shifted_front(front0, -b * fwd)
        else:
            v._front = front0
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
        finally:
            if base is not None:
                base.stop()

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
