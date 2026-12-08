"""Approach and retreat on the robot (docs/shelf_view.md, "Approach and retreat"): the views wrapper
that turns the panel's Grab into an approach, the 100 Hz loop that streams it, the chair's link and
the corridor check on the shared sim. The allocation and the line are approach.py's (pure).

    ApproachViews  wraps a shelf view's Views (approach_enabled): grab(item) runs one approach
                   session instead of the planned move in front of the item. Everything else is
                   the wrapped Views'.
    session        1 the line (approach.make_line) along the chair's forward axis (TF base_frame ->
                     arm.frame) through the item; the chair's room (approach.chair_room)
                   2 a cuRobo plan to the line's start (the fridge boxes in its world), NOT run yet
                   3 the corridor (approach.corridor) on the sim, seeded at that plan's end: every
                     arm / chair split of the line against the fridge's boxes. Refused: nothing
                     moved, "Can't reach the cup", the user chooses again
                   4 the plan run (_execute: the 180-degree guard); the line fixed in odom
                   5 the loop (follow): the stick moves the gripper; Grab once ready ends the run
                     there, holding (the grab routine takes over); pulled all the way back ("out"),
                     the arm returns to the look-at's end by a planned move and the user chooses
                     again; held sideways or Exit: the automatic retreat (exit_speed), back to the
                     look-at's end, then shelf view's exit (home, hand-back)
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
        T_base_S = v._lookup(self.base_frame, rammp_arm.FRAME)
        fwd = ap.forward_in(T_base_S[:3, :3].T)
        R_tool = Rotation.from_quat(v.tool_goal((0.0, 0.0, 0.0))[1]).as_matrix()
        line, why = ap.make_line(item, v._front, R_tool, fwd, self.p)
        if line is None:
            log.warning(f"approach: no line to {item.item_id}: {why}")
            return None
        room, room_why = ap.chair_room(v._front, self._cfg, fwd, self.p)
        if not self.p.base_enabled:
            room, room_why = 0.0, "approach_base_follow off"
        b_need, b_max, why = self._trim(item, fwd, room)
        if b_need is None:
            log.warning(f"approach: the grab can't reach {item.item_id}: {why}")
            return None
        v._push_world("approach: to the line's start")
        q_back = np.asarray(arm.raw_joints(), dtype=float)  # the look-at's end: where back returns
        plan = arm.plan_to_pose(line.at(0.0), line.quat, q_back)
        if not plan.success:
            log.warning(f"approach: no plan to the line's start: {plan.message}")
            return None
        check = SimCorridor(v._front, self._cfg, line.u, plan.q[-1])
        try:
            t0 = time.monotonic()
            c = ap.corridor(
                line, room, self.p, check.ik, check.clearance, self.min_clear, b_max=b_max
            )
        finally:
            check.close()
        log.info(
            f"approach: line {line.s_end * 100:.0f} cm along the chair's forward axis to "
            f"{item.item_id}'s pre-grasp; chair room {room * 100:.0f} cm ({room_why}), the grab "
            f"needs it {b_need * 100:.0f} cm closer, at most {b_max * 100:.0f}; corridor "
            f"{'clear' if c.ok else 'REFUSED'}: arm {c.a_max * 100:.0f} cm, chair "
            f"{c.b_max * 100:.0f} cm, min clearance {c.min_clear * 100:.1f} cm ({c.where}), "
            f"{c.checked} checks in {time.monotonic() - t0:.2f} s"
        )
        if not c.ok:
            log.warning(f"approach: refused: {c.why}")
            return None
        v._execute(plan, "approach: to the line's start")
        self._settle()
        odom0 = self._odom_now() if self.p.base_enabled else ((0.0, 0.0, 0.0), 0.0)
        f = ap.Follower(
            line, T_base_S, odom0[0], self.p, s_max=c.s_max, b_max=c.b_max, b_need=b_need
        )
        out = self.follow(f, item)
        b = f.chair_progress()
        self.last = {
            "line_m": round(line.s_end, 3),
            "chair_m": round(b, 3),
            "ended": out,
            "corridor_min_clear_m": round(c.min_clear, 3),
        }
        if out == GRAB:
            got = self._grab_here(item, line, b)
            if got is not None:
                got = dict(got)
                got.update(approach=self.last, chair_moved_m=round(b, 3))
                if got.get("executed") is not False:
                    self.retreat(item, T_base_S, line, b, got)
                    got["home_after"] = True  # shelf_view: home, then driving handed back
                return got
            io.warn(f"approach: the grab of {item.item_id} was refused: backing out")
            out = EXIT_BACK
        if out in (EXIT, EXIT_BACK):  # back out by itself, then the exit or choosing again
            io.info("approach: backing out along the line")
            f.p = replace(f.p, speed=f.p.exit_speed)
            self.follow(f, item, auto=-1.0)
        self._back_to(q_back, f, line)
        # shelf_view: "exit" goes on to its exit (home, hand-back); "back" to choosing again
        return {"ended": "exit", "why": "approach_exit"} if out == EXIT else {"ended": "back"}

    def _trim(self, item, fwd, room):
        """approach.chair_trim on shelf_grab.can_reach (grab_mode "grasp"), the arm's base moved
        b along the chair's forward axis; else the chair as far as the line needs."""
        if self._cfg.get("grab_mode") != "grasp":
            return 0.0, None, ""
        from . import shelf_grab

        above = shelf_grab.shelf_above(
            item, getattr(self._v, "_rows", []), float(self._cfg["row_gap_m"])
        )

        def ok_at(b):
            return shelf_grab.can_reach(
                item, self._v._front, self._cfg, above, arm_point=tuple(b * np.asarray(fwd))
            )

        return ap.chair_trim(ok_at, room, self.p)

    def _grab_here(self, item, line, b):
        """The wrapped Views' grab (shelf_grab with grab_mode "grasp") with the chair b forward:
        the held front and the item moved -b along the line, as the arm sees them now. The front
        stays moved (cuRobo's boxes, the retreat)."""
        v = self._v
        if abs(b) > 0.001:
            d = -b * line.u
            v._front = ap.shifted_front(v._front, d)
            item = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
        return v.grab(item)

    def retreat(self, item, T_base_S, line, b_now, got):
        """After the grab's lift, holding the item: the stick backs it out along the chair's
        forward axis from where the hand is, the chair reversing home once the tool is out of the
        front (the approach's allocation). Checked first as the approach is (corridor_back)."""
        v, log, arm = self._v, self._log, self._v._arm
        ee = arm.ee_state()
        R = Rotation.from_quat(ee.orientation).as_matrix()
        p_tool = np.asarray(ee.position) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        front0 = ap.shifted_front(v._front, b_now * line.u)  # the front with the chair at 0
        line0 = ap.back_line(p_tool + b_now * line.u, R, front0, line.u, self.p)
        a_now = line0.s_end - b_now
        check = SimCorridor(front0, self._cfg, line.u, arm.raw_joints())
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
        odom = self._odom_now() if self.p.base_enabled and b_now > 0.0 else ((0.0, 0.0, 0.0), 0.0)
        # the line where the arm sees it now (the chair b_now forward), the follower's b from 0
        line_now = replace(line0, p0=line0.p0 - b_now * line.u)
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
            v._front = ap.shifted_front(front0, -b * line.u)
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

    def _back_to(self, q_back, f, line):
        """The planned move back to the look-at's end; the fridge's boxes where the chair now has
        them (it is back within base_home_tol of its start, or the run stopped before)."""
        v = self._v
        b = f.chair_progress()
        if abs(b) > 0.005:
            v._front = ap.shifted_front(v._front, -b * line.u)
            self._log.info(
                f"approach: the chair ended {b * 100:.1f} cm from its start: the fridge's "
                f"boxes moved to match"
            )
        v._push_world("approach: back to the look-at")
        plan = v._arm.plan_to_joints(q_back, v._arm.raw_joints())
        if not plan.success:
            raise stopped(f"no plan back from the line's start: {plan.message}")
        v._execute(plan, "approach: back to the look-at")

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
        phase = ap.RETREATING if (auto is not None or retreat) else ap.APPROACHING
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
                    sample = None if auto is not None else io.stick()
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
                    if auto is None:
                        button = io.button()
                        if button == GRAB and tk.ready:
                            return GRAB
                        if button == EXIT or hold.update(sample, now):
                            return EXIT
                    if tk.out and (auto is not None or y is None or y < 0):
                        return "out"
                    if k % SHOW_EVERY == 0:
                        io.show(self._screen(item, f, tk, hold, now, auto is not None, retreat))
                    k += 1
                    time.sleep(max(0.0, dt - (time.monotonic() - now)))
        finally:
            if base is not None:
                base.stop()

    def _screen(self, item, f, tk, hold, now, auto, retreat=False):
        from .shelf_view import Screen

        if retreat:
            title = f"{item.cls.capitalize()}: {max(0.0, tk.s) * 100:.0f} cm to bring out"
        else:
            title = f"{item.cls.capitalize()}: {max(0.0, f.line.s_end - tk.s) * 100:.0f} cm to go"
        if auto:
            msg = "Backing out"
        elif tk.ready:
            msg = "Grab ready"
        elif tk.chair == "forward":
            msg = "Chair moving forward"
        elif tk.chair == "back":
            msg = "Chair backing up"
        elif not retreat and tk.s >= f.s_max - 0.01 and tk.b < f.b_need - 0.005:
            msg = f"Can't get closer to the {item.cls}"
        else:
            msg = ""
        hints = (
            ()
            if auto
            else (
                ("v bring it out", "hold < or > to exit")
                if retreat
                else ("^ closer", "v back", "hold < or > to exit")
            )
        )
        buttons = () if auto else ((GRAB, EXIT) if tk.ready else (EXIT,))
        if auto:
            panel = "Backing out."
        elif retreat:
            panel = f"Pull the joystick to bring the {item.cls} out."
        elif tk.ready:
            panel = f"Grab ready: press Grab to pick up the {item.cls}."
        else:
            panel = f"Push the joystick to move to the {item.cls}, pull it to back out."
        phase = ap.RETREATING if auto or retreat or tk.s_cmd < tk.s - 0.002 else ap.APPROACHING
        return Screen(
            phase,
            title=title,
            hints=hints,
            message=msg,
            countdown=None if auto else hold.countdown(now),
            buttons=buttons,
            panel=panel,
        )
