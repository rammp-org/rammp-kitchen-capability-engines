"""The look-at with the wrist camera's horizon level: no roll on the way (Alex, 12-08: "keep the
gripper level so the view doesn't get this sickening wobble as we turn then re-level").

Why not cuRobo's holds: HOLD_LEVEL keeps the tool's whole tilt (roll and pitch about arm_mount's
x and y) at the goal's, and refuses a start whose tilt differs; HOLD_FIXED keeps all of it. The
look-at must pitch and yaw the camera, and its weights are per arm_mount axis (a diagonal
hold_vec_weight, project_to_goal_frame false), so neither can hold only the camera's roll about
its own axis. (That would be a small rammp-curobo change: hold rz in the goal frame.)

So, two steps, both cheap:

  goal   the look-at's joints by a local IK from where the arm is (kin.Chain.ik: the same
         branch, the smallest change), planned with plan_to_joints, so cuRobo's path stays near
         the straight joint line from a level-ish start to a level goal; plan_to_pose (cuRobo's
         own IK, any branch within lookat_max_joint_deg) when it fails.
  level  then each waypoint's J7 turned to cancel the camera's horizon roll (the camera looks
         along the tool: its axis is ~3 deg off J7's, so the roll is solved by FK, not assumed
         equal). The start and the end keep their joints; the roll goes smoothly from the
         start's to the goal's (0). Turning J7 only spins what is past it about its own axis, so
         the path is still clear of the fridge when the cylinder that sweeps (TOOL_RADIUS_M round
         J7's axis, from the bracelet past the fingertips) is: checked against the fridge's boxes
         when the turn moves anything more than SKIP_CHECK_M. Refused (the plan kept as cuRobo
         made it, logged) when not, or when J7 would need more than J7_SPEED_FRAC of its speed.

The camera's horizon roll: the angle of the image's x axis out of the horizontal plane (0 when
image-down is world-down), signed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kin

UP = np.array([0.0, 0.0, 1.0])
J7 = 6
J7_SPEED_RAD_S = 1.2218  # the URDF's limit
J7_SPEED_FRAC = 0.8
TOOL_RADIUS_M = 0.11  # the gripper, open, and the wrist camera, round J7's axis
TOOL_BACK_M, TOOL_FRONT_M = 0.06, 0.22  # the cylinder along the axis from arm_end_effector_link
CLEAR_M = 0.02  # past TOOL_RADIUS_M, from every fridge box
SKIP_CHECK_M = 0.005  # a J7 turn moving nothing more than this needs no check (cuRobo pads more)
NEWTON_ITERS = 4


def horizon_roll(R) -> np.ndarray:
    """(N,) signed roll (rad) of camera rotations R (N, 3, 3) (optical: x right, y down)."""
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    return np.arctan2(R[:, :, 0] @ UP, -(R[:, :, 1] @ UP))


def roll_stats(rolls) -> tuple[float, float]:
    """(max |roll|, RMS roll), degrees."""
    r = np.degrees(np.asarray(rolls, dtype=float))
    return (float(np.max(np.abs(r))), float(np.sqrt(np.mean(r**2)))) if r.size else (0.0, 0.0)


def ease(s) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Levelled:
    plan: object  # the plan to execute (levelled, or as it came)
    before: tuple[float, float]  # roll (max, RMS) deg of the path as planned
    after: tuple[float, float]  # ... of the plan returned
    why: str = ""  # why it was not levelled ("" when it was)
    j7_max_deg: float = 0.0  # the largest J7 turn added


class Level:
    """The wrist camera on the arm's chain: its roll along paths, level goals and levelled
    paths. `T_ee_cam`: the camera's optical frame in arm_end_effector_link (TF)."""

    def __init__(self, urdf_xml: str, T_ee_cam):
        self.chain = kin.Chain(urdf_xml)
        self.T_ee_cam = np.array(T_ee_cam, dtype=float)
        U, _, Vt = np.linalg.svd(self.T_ee_cam[:3, :3])  # a rotation, exactly
        self.T_ee_cam[:3, :3] = U @ Vt

    def cameras(self, qs) -> np.ndarray:
        return self.chain.fk(qs) @ self.T_ee_cam

    def rolls(self, qs) -> np.ndarray:
        return horizon_roll(self.cameras(qs)[:, :3, :3])

    def goal(self, T_S_cam, q_seed):
        """(joints putting the camera at T_S_cam, from q_seed's branch, '') or (None, why)."""
        return self.chain.ik(np.asarray(T_S_cam, dtype=float), q_seed, self.T_ee_cam)

    def level(self, plan, boxes=(), speed_scale=1.0) -> Levelled:
        """`plan` with J7 turned at each waypoint so the camera's roll eases from the start's to
        the end's (see the module note), to be run at `speed_scale`. The input is not
        modified."""
        q = np.asarray(plan.q, dtype=float)
        t = np.asarray(plan.t, dtype=float)
        r0 = self.rolls(q)
        before = roll_stats(r0)
        if len(q) < 3:
            return Levelled(plan, before, before, "too few waypoints")
        s = ease((t - t[0]) / max(t[-1] - t[0], 1e-9))
        target = r0[0] + (r0[-1] - r0[0]) * s
        q2 = q.copy()
        for _ in range(NEWTON_ITERS):  # roll(J7) is ~1:1; the slope found by a small step
            r = self.rolls(q2)
            dq = q2.copy()
            dq[:, J7] += 1e-4
            slope = (self.rolls(dq) - r) / 1e-4
            err = (r - target + np.pi) % (2 * np.pi) - np.pi
            ok = np.abs(slope) > 0.2
            q2[ok, J7] -= err[ok] / slope[ok]
        q2[0], q2[-1] = q[0], q[-1]
        delta = q2[:, J7] - q[:, J7]
        after_r = self.rolls(q2)
        after = roll_stats(after_r)
        j7_max = float(np.degrees(np.max(np.abs(delta))))
        qd = np.asarray(plan.qd, dtype=float).copy()
        qd[:, J7] += np.gradient(delta, t)
        qd[0, J7], qd[-1, J7] = plan.qd[0][J7], plan.qd[-1][J7]
        if float(np.max(np.abs(qd[:, J7]))) * speed_scale > J7_SPEED_FRAC * J7_SPEED_RAD_S:
            return Levelled(plan, before, before, "J7 would turn too fast", j7_max)
        if after[0] > before[0]:
            return Levelled(plan, before, before, "no better than as planned", j7_max)
        if np.max(np.abs(delta)) * TOOL_RADIUS_M > SKIP_CHECK_M:
            hit = self.blocked(q2, boxes)
            if hit:
                return Levelled(plan, before, before, f"the turned tool reaches {hit}", j7_max)
        out = type(plan)(success=plan.success, message=plan.message, t=t, q=q2, qd=qd)
        return Levelled(out, before, after, "", j7_max)

    def blocked(self, qs, boxes) -> str:
        """The name of the first fridge box the tool's cylinder (round J7's axis) comes within
        CLEAR_M of at any of joints `qs`, or ''."""
        T = self.chain.fk(qs)
        along = np.linspace(-TOOL_BACK_M, TOOL_FRONT_M, 15)
        pts = T[:, None, :3, 3] + along[None, :, None] * T[:, None, :3, 2]  # (N, 15, 3)
        pts = pts.reshape(-1, 3)
        reach = TOOL_RADIUS_M + CLEAR_M + 0.5 * (along[1] - along[0])
        for box in boxes:
            c = np.asarray(box["position"], dtype=float)
            R = kin.rot_xyz(np.radians(box["rpy_deg"]))
            half = 0.5 * np.asarray(box["dims"], dtype=float)
            local = (pts - c) @ R  # into the box's axes
            d = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)
            if float(np.min(d)) < reach:
                return str(box.get("name", "a fridge box"))
        return ""


def describe(lv: Levelled) -> str:
    """One log line for a levelled (or not) look-at."""
    b, a = lv.before, lv.after
    if lv.why:
        return f"horizon roll {b[0]:.1f} deg max, {b[1]:.1f} RMS as planned; not levelled: {lv.why}"
    return (
        f"horizon roll {b[0]:.1f} deg max, {b[1]:.1f} RMS as planned -> {a[0]:.2f} max, "
        f"{a[1]:.2f} RMS levelled (J7 turned up to {lv.j7_max_deg:.1f} deg)"
    )


def make(arm, T_cam_G, tool_z: float, log):
    """A Level on the driver's model (arm.robot_description()), or None (logged) without one."""
    try:
        return Level(arm.robot_description(), camera_in_ee(T_cam_G, tool_z))
    except Exception as exc:  # noqa: BLE001 -- no model: the look-at as cuRobo plans it
        log.warning(f"look-at: no arm model for levelling the camera ({exc!r})")
        return None


def plan_lookat(arm, lv, T_S_cam, T_S_G, start, boxes, speed_scale, log, free_ik=True):
    """The look-at's plan to the camera at T_S_cam (the tool at T_S_G), from `start`. With a Level
    `lv`: to the joints of a local IK from start (plan_to_joints), else plan_to_pose; then
    levelled (logged). Without one: plan_to_pose, as it was. `free_ik` False (the approach's
    guarded session, move_guard): never plan_to_pose (cuRobo's own IK, which can pick another
    branch: chair 12-08, from J4 at -142 deg "close to Chris's space", and a5edf33's 37 deg
    look-at after "no joint plan (GRAPH_FAIL)"): to the local goal by the levelled plan_to_joints,
    else by a joint path (base_follow.joint_paths: a joint line, or some joints first) clear of
    the fridge's `boxes` (blocked); each body-checked before it is chosen (arm.check_path, kind
    "preview": 10 cm from the user). None of them: a failed plan."""
    from types import SimpleNamespace

    from . import geometry as geo

    def by_pose():
        return arm.plan_to_pose(T_S_G[:3, 3], geo.matrix_to_quat(T_S_G[:3, :3]), start)

    def failed(why):
        log.info(f"look-at: {why}: refused (no cuRobo free IK here)")
        return SimpleNamespace(success=False, message=f"{why} (no cuRobo free IK here)")

    if lv is None:
        return by_pose() if free_ik else failed("no local IK (no arm chain)")
    q_goal, why = lv.goal(T_S_cam, start)
    plan = arm.plan_to_joints(q_goal, start) if q_goal is not None else None
    if free_ik:
        if plan is None or not plan.success:
            text = (
                f"no local IK goal ({why})" if q_goal is None else f"no joint plan ({plan.message})"
            )
            log.info(f"look-at: {text}: cuRobo's own IK")
            plan = by_pose()
        if not plan.success:
            return plan
        out = lv.level(plan, boxes, speed_scale)
        log.info(f"look-at: {describe(out)}")
        return out.plan
    if q_goal is None:
        return failed(f"no local IK goal ({why})")
    return _guarded(arm, lv, plan, start, q_goal, boxes, speed_scale, log, failed)


def _guarded(arm, lv, plan, start, q_goal, boxes, speed_scale, log, failed):
    """plan_lookat's choice with free_ik False: the first of the levelled plan_to_joints and the
    joint paths to q_goal that passes the body check (and, a joint path, the fridge's boxes)."""
    from .base_follow import JOINT_PATH_SPEED_RAD_S, joint_paths
    from .body_layers import densify
    from .move_guard import MoveRefused

    check = getattr(arm, "check_path", None)
    cands = []
    if plan is not None and plan.success:
        out = lv.level(plan, boxes, speed_scale)
        log.info(f"look-at: {describe(out)}")
        cands.append(("cuRobo's plan_to_joints", out.plan))
    else:
        log.info(f"look-at: no joint plan ({getattr(plan, 'message', '')}): joint paths instead")
    # timed so that, run at speed_scale, the largest joint goes at JOINT_PATH_SPEED_RAD_S
    speed = JOINT_PATH_SPEED_RAD_S / max(float(speed_scale), 1e-3)
    cands += list(joint_paths(start, q_goal, speed))
    whys = []
    for name, path in cands:
        if name != "cuRobo's plan_to_joints":
            hit = lv.blocked(densify(path.q), boxes)
            if hit:
                whys.append(f"{name}: the tool reaches {hit}")
                continue
        if check is not None:
            try:
                check(np.asarray(path.q, dtype=float), f"look-at: by {name}", "preview")
            except MoveRefused as e:
                whys.append(str(e))
                continue
        log.info(f"look-at: by {name}")
        return path
    return failed("no move to the look-at clears the user and the fridge: " + "; ".join(whys))


def camera_in_ee(T_cam_G, tool_z: float) -> np.ndarray:
    """The camera's optical frame in arm_end_effector_link, from arm_views' T_cam_G (the tool
    frame G in the camera's) and the tool's offset along the ee's z."""
    T_ee_G = np.eye(4)
    T_ee_G[2, 3] = float(tool_z)
    T_G_cam = np.linalg.inv(np.asarray(T_cam_G, dtype=float))
    return T_ee_G @ T_G_cam
