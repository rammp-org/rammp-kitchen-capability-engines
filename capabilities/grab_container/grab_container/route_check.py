"""Opt-in preflight for the streamed grab, using the planner's current world."""

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from capability_engine.arm import HOLD_LEVEL, Plan
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import grasp, scene, stream

# The Gen3 driver's elbow-up rest posture, used here as a preference during
# checked approach IK. The accepted joint trajectory carries the resulting swivel.
ELBOW_UP = np.array([0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57])
APPROACH_POSTURE_PULL = 0.45

POSITION_STEP_M = 0.0025
ANGLE_STEP_RAD = 0.025
PREFERRED_WRIST_DEG = 20.0
LIMIT_MARGIN_RAD = np.deg2rad(2.0)
ROUTE_BUDGET_S = 90.0  # the whole route search: one deadline for every planner call (under the orchestrator's 120 s
#   execute timeout, which each candidate's progress report resets)
WRIST_LIMIT_DEG = {3: 144, 5: 115}


@dataclass
class Candidate:
    around: float
    yaw: float
    position: np.ndarray
    view: Plan
    wrist_deg: float


@dataclass
class CheckedStream:
    approach: Plan
    raise_plan: Plan
    wrist_deg: float


class Rejected(ValueError):
    """One candidate failed a planning or continuation check."""


class ToolModel:
    """Serial arm_mount-to-tool chain from the driver's robot description."""

    def __init__(self, description):
        joints = {j.find("child").get("link"): j for j in ET.fromstring(description).findall("joint")}
        self.chain = []
        self.lower = np.full(7, -np.inf)
        self.upper = np.full(7, np.inf)
        child = "arm_tool_frame"
        indices = set()
        while child != "arm_mount":
            joint = joints[child]
            child = joint.find("parent").get("link")
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            index, axis = None, None
            if joint.get("type") != "fixed":
                index = int(joint.get("name").removeprefix("arm_joint_")) - 1
                indices.add(index)
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                if joint.get("type") == "revolute":
                    limit = joint.find("limit")
                    self.lower[index] = float(limit.get("lower")) + LIMIT_MARGIN_RAD
                    self.upper[index] = float(limit.get("upper")) - LIMIT_MARGIN_RAD
            self.chain.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix(), index, axis))
        self.chain.reverse()
        if indices != set(range(7)):
            raise Rejected("driver tool frame does not have the expected seven arm joints")
        for i, limit in WRIST_LIMIT_DEG.items():
            self.lower[i] = max(self.lower[i], -np.deg2rad(limit) + LIMIT_MARGIN_RAD)
            self.upper[i] = min(self.upper[i], np.deg2rad(limit) - LIMIT_MARGIN_RAD)

    def fk(self, q):
        position = np.zeros(3)
        rotation = np.eye(3)
        origins = np.empty((7, 3))
        axes = np.empty((7, 3))
        for xyz, fixed, index, axis in self.chain:
            position += rotation @ xyz
            rotation = rotation @ fixed
            if index is not None:
                origins[index] = position
                axes[index] = rotation @ axis
                rotation = rotation @ Rotation.from_rotvec(axis * q[index]).as_matrix()
        return position, Rotation.from_matrix(rotation), np.cross(axes, position - origins).T, axes.T

    def fk_many(self, q):
        """fk for many joint vectors at once: q (n, 7) -> tool positions (n, 3), tool rotation matrices (n, 3, 3),
        and the linear and angular Jacobians (n, 3, 7) each. The same chain as fk, one numpy pass per joint."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        n = len(q)
        position = np.zeros((n, 3))
        rotation = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        origins = np.empty((n, 7, 3))
        axes = np.empty((n, 7, 3))
        for xyz, fixed, index, axis in self.chain:
            position = position + rotation @ xyz
            rotation = rotation @ fixed
            if index is not None:
                origins[:, index] = position
                axes[:, index] = rotation @ axis
                rotation = rotation @ _axis_rotations(axis, q[:, index])
        linear = np.cross(axes, position[:, None, :] - origins)
        return position, rotation, linear.transpose(0, 2, 1), axes.transpose(0, 2, 1)

    def follow(self, start, path, goal_rotation, checkpoint, *, posture_pull=0.0, speed=None, rot_speed=None):
        """The joint path following `path` from `start` with the local IK, timed as the stream will run it
        (stream.move_duration at `speed` / `rot_speed`; None: grasp's approach speeds), so the planner's velocity
        and acceleration check sees the stream's own timing."""
        q = np.asarray(start).copy()
        _, R0, _, _ = self.fk(q)
        if not self.within_limits(q):
            raise Rejected("stream start is inside a joint-limit margin")
        turn = (goal_rotation * R0.inv()).as_rotvec()
        turn_end = path.turn_end or path.length
        count = max(1, int(np.ceil(max(path.length / POSITION_STEP_M, np.linalg.norm(turn) / ANGLE_STEP_RAD))))
        samples = [q]
        for fraction in np.linspace(0, 1, count + 1)[1:]:
            checkpoint()
            distance = fraction * path.length
            position = path.at(distance)[0]
            rotation = Rotation.from_rotvec(stream.min_jerk(distance / turn_end)[0] * turn) * R0

            preferred = q
            if posture_pull:
                delta = (ELBOW_UP - q + np.pi) % (2 * np.pi) - np.pi
                preferred = q + posture_pull / count * delta
            args = (position, rotation.inv(), preferred)
            fit = least_squares(
                self._residual, q, jac=self._jacobian, bounds=(self.lower, self.upper), max_nfev=20, args=args
            )
            error = self._residual(fit.x, *args)
            if (
                np.linalg.norm(error[:3]) > 0.0015
                or np.linalg.norm(error[3:6]) > 0.003
                or np.max(abs(fit.x - q)) > 0.20
            ):
                raise Rejected(f"local IK lost the view branch at {fraction:.0%}")
            q = fit.x
            samples.append(q)
        values = np.asarray(samples)
        spline = CubicSpline(np.linspace(0.0, 1.0, len(values)), values)
        # The stream's own time law and duration (stream_move's T): validated at 1 cm/s before, the plan undercounted
        # the stream's 2-5 cm/s. Blend is used as a planner-side validator, with one leg and no joins.
        k = grasp.STREAM_SPEED_SCALE
        speed = k * grasp.STREAM_APPROACH_SPEED_MPS if speed is None else speed
        rot_speed = k * stream.ROT_SPEED_RADPS if rot_speed is None else rot_speed
        duration = stream.move_duration(path.length, float(np.linalg.norm(turn)), speed, rot_speed)
        t = np.linspace(0.0, duration, int(np.ceil(duration / 0.025)) + 1)
        profile = np.asarray([stream.min_jerk(sec / duration) for sec in t])
        return Plan(True, "", t, spline(profile[:, 0]), spline(profile[:, 0], 1) * profile[:, 1, None] / duration)

    def _residual(self, joints, target_position, inverse_rotation, seed):
        position, rotation, _, _ = self.fk(joints)
        return np.r_[
            position - target_position,
            0.15 * (rotation * inverse_rotation).as_rotvec(),
            0.001 * (joints - seed),
        ]

    def _jacobian(self, joints, *_):
        _, _, linear, angular = self.fk(joints)
        return np.vstack((linear, 0.15 * angular, 0.001 * np.eye(7)))

    def within_limits(self, q):
        return bool(np.all(q >= self.lower) and np.all(q <= self.upper))


def _axis_rotations(axis, angles):
    """Rotation matrices (n, 3, 3) about the unit `axis` by each of `angles` (Rodrigues' formula)."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _left(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise Rejected("the route search's time ran out")
    return deadline


def _require(model, phase, plan):
    if not plan.success or len(plan.q) < 2:
        raise Rejected(f"{phase}: {plan.message or 'planner returned no trajectory'}")
    if not model.within_limits(plan.q):
        raise Rejected(f"{phase}: joint-limit margin")
    return plan


def check_stream(
    arm,
    model,
    start,
    home_position,
    view_position,
    pre,
    target,
    lifted,
    rotation,
    radius,
    checkpoint,
    *,
    posture_pull=APPROACH_POSTURE_PULL,
    deadline=None,
):
    """The approach and raise as joint paths (local IK, timed as streamed) validated by cuRobo, and the level-hold
    return planned from the raise's end. `deadline` (time.monotonic()): every planner call's, and checked between
    them. Rejected on any failure."""
    path = grasp.approach_path(view_position, pre, target, radius)
    lift = stream.FilletPath(target, None, lifted)
    if max(path.length, lift.length) > stream.MAX_PATH_M:
        raise Rejected("stream path exceeds the length limit")
    q_approach = model.follow(start, path, rotation, checkpoint, posture_pull=posture_pull)
    approach = _require(model, "approach", arm.blend([q_approach], [], deadline=_left(deadline)))
    q_raise = model.follow(
        approach.q[-1],
        lift,
        rotation,
        checkpoint,
        speed=grasp.STREAM_SPEED_SCALE * grasp.STREAM_RAISE_SPEED_MPS,  # as _grab_streamed streams the raise
        rot_speed=stream.ROT_SPEED_RADPS,
    )
    raise_plan = _require(model, "raise", arm.blend([q_raise], [], deadline=_left(deadline)))
    level_return(arm, model, home_position, rotation.as_quat(), raise_plan.q[-1], deadline)
    wrist = float(np.degrees(min(abs(approach.q[:, 5]).min(), abs(raise_plan.q[:, 5]).min())))
    return CheckedStream(approach, raise_plan, wrist)


def level_return(arm, model, home_position, quaternion, start, deadline=None):
    plan = arm.plan_to_pose(home_position, quaternion, start, HOLD_LEVEL, deadline=_left(deadline))
    return _require(model, "level return", plan)


def edge_estimate(point, yaw):
    axis = grasp.grasp_orientation(yaw)[:2, 2].copy()
    axis /= np.linalg.norm(axis)
    return np.asarray(point) - grasp.RING_RADIUS_M * np.r_[axis, 0.0]


def candidate_angles(preferred):
    side = sorted(range(-75, 0, 15), key=lambda angle: (abs(angle - preferred), angle))
    return [preferred, *(angle for angle in (*side, *range(0, 91, 15)) if angle != preferred)]


def select(
    arm,
    model,
    point,
    tool_camera,
    home,
    preferred,
    radius,
    checkpoint,
    log,
    candidates=None,
    progress=lambda message: None,
    budget_s=ROUTE_BUDGET_S,
):
    """Prefer the first valid route with wrist clearance, keeping a valid fallback. `candidates`: the angles to try,
    in order (the free ones, largest first: free_space.free_angles); None: candidate_angles(preferred).
    `progress(message)` is called before each candidate (the node reports it as the "route" step, which also keeps
    the orchestrator's execute timeout from running out); every planner call shares one deadline, `budget_s` from
    now, and the search stops at it with what it has."""
    home_position = model.fk(home)[0]
    fallback = None
    reasons = []
    started = time.monotonic()
    deadline = started + budget_s
    angles = candidate_angles(preferred) if candidates is None else list(candidates)
    for k, around in enumerate(angles):
        checkpoint()
        if time.monotonic() >= deadline:
            reasons.append(f"the search's {budget_s:.0f} s ran out after {k} of {len(angles)} headings")
            log(f"route check: {budget_s:.0f} s budget spent after {k} of {len(angles)} candidates")
            break
        progress(f"Checking a way in at {around:+g}° round the brim ({k + 1} of {len(angles)}).")
        attempt = time.monotonic()
        yaw = grasp.approach_yaw(point, around)
        view_position, view_quat = scene.view_pose(point, grasp.grasp_orientation(yaw), tool_camera)
        _, coarse, _, R = grasp.grasp_targets(point, yaw)
        rotation = Rotation.from_matrix(R)
        try:
            probe = _require(
                model,
                "scene-point grasp IK",
                arm.plan_to_pose(coarse, rotation.as_quat(), home, deadline=_left(deadline)),
            )
            reverse = _require(
                model,
                "grasp to view",
                arm.plan_to_pose(view_position, view_quat, probe.q[-1], deadline=_left(deadline)),
            )
            view = _require(model, "home to view", arm.plan_to_joints(reverse.q[-1], home, deadline=_left(deadline)))
            if np.max(np.abs((view.q[-1] - reverse.q[-1] + np.pi) % (2 * np.pi) - np.pi)) > 0.01:
                raise Rejected("view joint plan switched IK branches")
            pre, target, lifted, _ = grasp.grasp_targets(edge_estimate(point, yaw), yaw)
            # Rank from the scene-based estimate. Apply the elbow-up preference after
            # wrist detection gives the actual approach height.
            checked = check_stream(
                arm,
                model,
                view.q[-1],
                home_position,
                view_position,
                pre,
                target,
                lifted,
                rotation,
                radius,
                checkpoint,
                posture_pull=0.0,
                deadline=deadline,
            )
        except Rejected as failure:
            reasons.append(f"{around:+g}° {failure}")
            log(f"route candidate {around:+g}° rejected in {time.monotonic() - attempt:.3f} s: {failure}")
            continue
        wrist = checked.wrist_deg
        log(
            f"route candidate {around:+g}° passed in {time.monotonic() - attempt:.3f} s; stream min abs J6 {wrist:.2f}°"
        )
        candidate = Candidate(around, yaw, view_position, view, wrist)
        if wrist >= PREFERRED_WRIST_DEG:
            fallback = candidate
            break
        if fallback is None:
            fallback = candidate
    elapsed = time.monotonic() - started
    distance = float(np.linalg.norm(point[:2]))
    if fallback is None:
        log(f"route check refused in {elapsed:.3f} s")
        # no advice here: whether it is too close, too far, or blocked is in the reasons, not the distance
        raise grasp.Abort(
            f"No clear grab route at {distance:.2f} m from the arm mount. Details: {'; '.join(reasons[:3])}"
        )
    log(f"route check chose {fallback.around:+g}° in {elapsed:.3f} s; stream min abs J6 {fallback.wrist_deg:.2f}°")
    return fallback, elapsed
