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

import math
from dataclasses import dataclass

import numpy as np

from . import kin

UP = np.array([0.0, 0.0, 1.0])
CONTINUOUS = [0, 2, 4, 6]  # J1/J3/J5/J7 spin freely
J7 = 6
J7_SPEED_RAD_S = 1.2218  # the URDF's limit
J7_SPEED_FRAC = 0.8
TOOL_RADIUS_M = 0.11  # the gripper, open, and the wrist camera, round J7's axis
TOOL_BACK_M, TOOL_FRONT_M = 0.06, 0.22  # the cylinder along the axis from arm_end_effector_link
CLEAR_M = 0.02  # past TOOL_RADIUS_M, from every fridge box
SKIP_CHECK_M = 0.005  # a J7 turn moving nothing more than this needs no check (cuRobo pads more)
NEWTON_ITERS = 4
# goals on the start's branch (twin 12-08, 64df8af): the plain local IK turned the shoulder (J1
# from home's 27 deg to 10) to look at the fridge, half_arm_2 39 mm into the armrest bracket on all
# 13 look-at candidates; with J1 held the elbow turns (J3 +20 deg) instead and 11 of them clear it
# by 47-91 mm (a5edf33's look-at, J1 30: 80 mm). J1's motion costs BRANCH_J1_WEIGHT x the others'
# (a weighted damped least squares), and the spare elbow swivel is pulled toward the start's J1
BRANCH_J1_WEIGHT = 1000.0
BRANCH_J1_PULL = 0.1
BRANCH_ITERS = 200
# the approach's straight tool line (base_follow.SimCorridor): each step's local IK pulls every
# joint toward the look-at's (in the null space): the elbow kept on the look-at's branch. Twin
# c904d3b's line (38.7 cm): the sim's IK ended J5 -52 / J7 135 deg, this J5 -26 / J7 108, as the
# chair run's driven end; both clear the user (person 10.5, forearm 5.2, seat 4.0 cm)
LINE_PULL = 0.2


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

    def held_goal(self, T_S_cam, q_seed):
        """goal() with J1 held where q_seed has it (BRANCH_*): the camera turned by the elbow and
        the wrist, not by swinging the shoulder round (toward the armrest, the user's side)."""
        w = np.ones(len(q_seed))
        w[0] = BRANCH_J1_WEIGHT
        pull = np.zeros(len(q_seed))
        pull[0] = BRANCH_J1_PULL
        return self.chain.ik(
            np.asarray(T_S_cam, dtype=float), q_seed, self.T_ee_cam, BRANCH_ITERS, w, q_seed, pull
        )

    def line_ik(self, T_S_tool, q_seed, T_ee_tool, q_rest):
        """Joints for the tool frame T_ee_tool (in arm_end_effector_link) at T_S_tool, continued
        from q_seed, the elbow pulled toward q_rest (LINE_PULL): (q, '') or (None, why)."""
        return self.chain.ik(
            np.asarray(T_S_tool, dtype=float), q_seed, T_ee_tool, q_rest=q_rest, rest_gain=LINE_PULL
        )

    def goals(self, T_S_cam, q_start, seeds=()) -> list:
        """[(name, joints)] for the camera at T_S_cam, in order of preference, each continued the
        short way from q_start, near-repeats dropped: J1 held from q_start, J1 held from each of
        `seeds` ([(name, joints)]: home, a known-good look-at), then the plain local IK from
        q_start. Which one clears the user is the caller's (move_guard)."""
        q_start = np.asarray(q_start, dtype=float)
        tries = [("J1 held", lambda: self.held_goal(T_S_cam, q_start))]
        tries += [
            (f"J1 held from {n}", lambda s=s: self.held_goal(T_S_cam, np.asarray(s, dtype=float)))
            for n, s in seeds
            if s is not None and len(s) == len(q_start)
        ]
        tries.append(("the local IK", lambda: self.goal(T_S_cam, q_start)))
        out = []
        for name, solve in tries:
            q, _ = solve()
            if q is None:
                continue
            d = q - q_start
            d[CONTINUOUS] = (d[CONTINUOUS] + np.pi) % (2 * np.pi) - np.pi
            q = q_start + d
            if all(np.max(np.abs(q - g)) > np.radians(1.0) for _, g in out):
                out.append((name, q))
        return out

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

    def clearance(self, qs, boxes) -> tuple[float, str]:
        """(the least distance (m) of the tool's cylinder (blocked's) from any of `boxes` at any of
        joints `qs`, that box's name); (inf, '') with no boxes. blocked() is this under CLEAR_M."""
        T = self.chain.fk(np.atleast_2d(np.asarray(qs, dtype=float)))
        along = np.linspace(-TOOL_BACK_M, TOOL_FRONT_M, 15)
        pts = T[:, None, :3, 3] + along[None, :, None] * T[:, None, :3, 2]
        pts = pts.reshape(-1, 3)
        reach = TOOL_RADIUS_M + 0.5 * (along[1] - along[0])
        best, name = math.inf, ""
        for box in boxes:
            c = np.asarray(box["position"], dtype=float)
            R = kin.rot_xyz(np.radians(box["rpy_deg"]))
            half = 0.5 * np.asarray(box["dims"], dtype=float)
            d = np.linalg.norm(np.maximum(np.abs((pts - c) @ R) - half, 0.0), axis=1)
            m = float(np.min(d)) - reach
            if m < best:
                best, name = m, str(box.get("name", "a fridge box"))
        return best, name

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


def plan_lookat(
    arm, lv, T_S_cam, T_S_G, start, boxes, speed_scale, log, free_ik=True, seeds=(), goals=None,
    curobo_ik=True,
):  # fmt: skip
    """The look-at's plan to the camera at T_S_cam (the tool at T_S_G), from `start`. With a Level
    `lv`: to the joints of a local IK from start (plan_to_joints), else plan_to_pose; then
    levelled (logged). Without one: plan_to_pose, as it was. `free_ik` False (the approach's
    guarded session, move_guard): nothing moves unchecked (_guarded): goals on the start's branch
    (Level.goals, `seeds` too; or `goals`, ranked already: rank_goals), cuRobo's own IK only as
    one more goal (`curobo_ik`), every trajectory checked whole against the user before it is
    chosen, and run as checked."""
    from types import SimpleNamespace

    from . import geometry as geo

    def by_pose():
        return arm.plan_to_pose(T_S_G[:3, 3], geo.matrix_to_quat(T_S_G[:3, :3]), start)

    def failed(why):
        log.info(f"look-at: {why}: refused")
        return SimpleNamespace(success=False, message=why)

    if lv is None:
        return by_pose() if free_ik else failed("no local IK (no arm chain)")
    if not free_ik:
        if goals is None:
            goals, whys = rank_goals(arm, lv, T_S_cam, start, seeds)
        else:
            whys = []
        return _guarded(
            arm, lv, start, boxes, speed_scale, log, failed, by_pose if curobo_ik else None,
            goals, whys,
        )  # fmt: skip
    q_goal, why = lv.goal(T_S_cam, start)
    plan = arm.plan_to_joints(q_goal, start) if q_goal is not None else None
    if plan is None or not plan.success:
        text = f"no local IK goal ({why})" if q_goal is None else f"no joint plan ({plan.message})"
        log.info(f"look-at: {text}: cuRobo's own IK")
        plan = by_pose()
    if not plan.success:
        return plan
    out = lv.level(plan, boxes, speed_scale)
    log.info(f"look-at: {describe(out)}")
    return out.plan


CUROBO_IK = "cuRobo's IK goal, checked"
# a look-at goal this far past the forearm's floor (approach_forearm_goal_min_m) ranks by its camera
# shift and joint travel alone; one nearer ranks after them (twin a11a104: the furthest from the
# forearm, 8.2 cm, was the camera shifted 10 cm to the hinge side, and the line from it to the can
# passed 1.0 cm from the door)
FOREARM_RANK_MARGIN_M = 0.01
# camera shifts this close rank as one (Goal.key): the candidates sit 0, max_shift / 2 or max_shift
# from where the scan ended, and that start differs by fractions of a mm from run to run (twin runs
# 31 and 33 at the same park: candidate 6 first, then candidate 4, both "0.05 m")
SHIFT_TIE_M = 0.01


def shift_rank(shift: float) -> float:
    """The camera shift as ranked: rounded to SHIFT_TIE_M."""
    return round(float(shift) / SHIFT_TIE_M) * SHIFT_TIE_M


@dataclass
class Goal:
    name: str
    q: np.ndarray
    forearm_m: float  # the goal's distance to the user's forearm (inf: none given)
    travel: float  # its largest joint change from the start (rad)
    shift: float = 0.0  # its camera's shift from the look-at's first candidate (m)
    roomy: bool = True  # forearm_m at least FOREARM_RANK_MARGIN_M past the floor

    def key(self):
        if self.roomy:
            return (0, shift_rank(self.shift), self.travel)
        return (1, -self.forearm_m, shift_rank(self.shift), self.travel)


def rank_goals(arm, lv, T_S_cam, start, seeds=(), shift=0.0) -> tuple[list, list]:
    """([Goal], [why]): the look-at goals (Level.goals, or a stand-in Level's one goal) the guard
    lets be chosen (goal_check: clear of the user there, approach_forearm_goal_min_m off the
    forearm), best first (Goal.key): those FOREARM_RANK_MARGIN_M past that floor by the least
    camera `shift`, then the least joint travel; the rest after them, the furthest from the forearm
    first; why each other one was dropped."""
    start = np.asarray(start, dtype=float)
    whys = []
    if hasattr(lv, "goals"):
        found = lv.goals(T_S_cam, start, seeds)
    else:  # a Level with one goal (a stand-in)
        q, why = lv.goal(T_S_cam, start)
        found = [] if q is None else [("local IK", np.asarray(q, dtype=float))]
        if q is None:
            whys.append(f"no local IK goal ({why})")
    check = getattr(arm, "goal_check", None)
    floor = getattr(getattr(arm, "guard", None), "forearm_goal_m", 0.0)
    out = []
    for name, q in found:
        fa = math.inf
        if check is not None:
            got, why = check(q)
            if why:
                whys.append(f"{name} goal: {why}")
                continue
            fa = float(getattr(got, "forearm_m", math.inf))
        travel = float(np.max(np.abs(q - start)))
        roomy = fa >= floor + FOREARM_RANK_MARGIN_M
        out.append(Goal(name, np.asarray(q, dtype=float), fa, travel, float(shift), roomy))
    out.sort(key=Goal.key)
    return out, whys


def goal_text(g: Goal) -> str:
    fa = "no forearm given" if not math.isfinite(g.forearm_m) else f"{g.forearm_m * 100:.1f} cm"
    return (
        f"the {g.name} goal (forearm {fa}, camera shift {g.shift:.2f} m, largest joint turn "
        f"{math.degrees(g.travel):.0f} deg)"
    )


def _guarded(arm, lv, start, boxes, speed_scale, log, failed, by_pose, goals, whys):
    """plan_lookat with free_ik False. For each of `goals` (rank_goals: best first), the first
    trajectory whose whole path passes the body check (arm.check_path, "preview": unwrapped,
    densified; logged): cuRobo's plan_to_joints to it, levelled, else a joint path to it
    (base_follow.joint_paths) clear of the fridge's `boxes` (blocked). Then (`by_pose` not None)
    cuRobo's own IK's plan (plan_to_pose, levelled: its goal from cuRobo, its path checked like
    any other, the forearm rule's goal minimum with it; twin c904d3b's look-at came from it). The
    chosen goal's distance to the user's forearm is logged. None: a failed plan, every reason in
    its message."""
    from .base_follow import JOINT_PATH_SPEED_RAD_S, joint_paths
    from .body_layers import densify
    from .move_guard import MoveRefused

    check = getattr(arm, "check_path", None)
    whys = list(whys)

    def passes(path, label):
        if check is None:
            return True
        try:
            got = check(np.asarray(path.q, dtype=float), label, "preview")
        except MoveRefused as e:
            whys.append(str(e))
            return False
        fa = getattr(got, "forearm_end_m", math.inf)
        if math.isfinite(fa):
            log.info(f"look-at: the chosen goal is {fa * 100:.1f} cm from the user's forearm")
        return True

    # timed so that, run at speed_scale, the largest joint goes at JOINT_PATH_SPEED_RAD_S
    speed = JOINT_PATH_SPEED_RAD_S / max(float(speed_scale), 1e-3)
    for g in goals:
        plan = arm.plan_to_joints(g.q, start)
        if plan.success:
            out = lv.level(plan, boxes, speed_scale)
            log.info(f"look-at: {describe(out)}")
            if passes(out.plan, f"look-at: to {goal_text(g)} by cuRobo's plan_to_joints"):
                return out.plan
        else:
            whys.append(f"{g.name} goal: no joint plan ({plan.message})")
        for pname, path in joint_paths(start, g.q, speed):
            hit = lv.blocked(densify(path.q), boxes)
            if hit:
                whys.append(f"{g.name} goal by {pname}: the tool reaches {hit}")
                continue
            if passes(path, f"look-at: to {goal_text(g)} by {pname}"):
                return path
    plan = by_pose() if by_pose is not None and check is not None else None
    if plan is None:
        pass
    elif plan.success:
        out = lv.level(plan, boxes, speed_scale)
        log.info(f"look-at: {describe(out)}")
        if passes(out.plan, f"look-at: by {CUROBO_IK}"):
            return out.plan
    else:
        whys.append(f"cuRobo's IK: {plan.message}")
    return failed(
        "no move to the look-at clears the user and the fridge: "
        + ("; ".join(whys) or "no local IK goal")
    )


def camera_in_ee(T_cam_G, tool_z: float) -> np.ndarray:
    """The camera's optical frame in arm_end_effector_link, from arm_views' T_cam_G (the tool
    frame G in the camera's) and the tool's offset along the ee's z."""
    T_ee_G = np.eye(4)
    T_ee_G[2, 3] = float(tool_z)
    T_G_cam = np.linalg.inv(np.asarray(T_cam_G, dtype=float))
    return T_ee_G @ T_G_cam
