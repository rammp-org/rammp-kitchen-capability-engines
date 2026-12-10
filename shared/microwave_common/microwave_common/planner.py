"""Shared planning, never path reversal.

The caller supplies FK/IK and collision checks through its motion module. Direction,
carrying state and pitch are request data; contact actions remain in each capability.
"""

import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def stand_offs(configured, fallbacks=(0.25, 0.20, 0.15)):
    """Configured reach first, then shorter reaches, as in take_out PR 146."""
    if not np.isfinite(configured) or configured <= 0:
        raise ValueError("stand-off must be positive and finite")
    return [configured, *(s for s in fallbacks if s < configured - 1e-6)]


def line(motion, model, q_start, delta, name, step, pitch_deg=0.0):
    """Fresh straight IK in either direction; pitch is a relative change, never assumed."""
    T = model.fk(q_start)
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isfinite(pitch_deg) or step <= 0:
        raise motion.Refused(f"{name}: invalid straight-line request")
    length = float(np.linalg.norm(delta))
    n = max(1, int(np.ceil(length / step)), int(np.ceil(abs(pitch_deg))))
    h = T[:3, 2].copy()
    h[2] = 0.0
    if np.linalg.norm(h) < 1e-6:
        if pitch_deg:
            raise motion.Refused(f"{name}: hand has no level heading")
        h = np.array([1.0, 0.0, 0.0])
    h /= np.linalg.norm(h)
    left = np.cross([0.0, 0.0, 1.0], h)
    qs, seed = [np.asarray(q_start, dtype=float)], np.asarray(q_start, dtype=float)
    for k in range(1, n + 1):
        R = Rotation.from_rotvec(np.radians(pitch_deg * k / n) * left).as_matrix() @ T[:3, :3]
        q = model.ik(T[:3, 3] + k / n * delta, Rotation.from_matrix(R).as_quat(), seed, restarts=0, stay=0.01)
        if q is None or np.max(np.abs(motion.wrap_deg(q - seed))) > max(3.0 * step / motion.PATH_STEP, 3.0):
            raise motion.Refused(
                f"{name}: the arm can't go straight {k / n * length * 100:.0f} cm of {length * 100:.0f}"
            )
        qs.append(q)
        seed = q
    return qs


def straight_plan(motion, model, qs):
    """PR 146 timing: unwrap before differentiating, minimum jerk, zero endpoint velocities."""
    import rammp_arm

    qs = np.asarray(rammp_arm._unwrap_from(qs[0], qs), dtype=float)
    distances = np.asarray(motion.pose_lengths(model, qs))
    length = float(np.sum(distances))
    if not np.isfinite(length) or length < 1e-6:
        raise motion.Refused("straight path has zero or invalid length")
    fractions = np.r_[0.0, np.cumsum(distances)] / length
    duration = 1.875 * length / 0.16
    times = np.array([motion.minjerk_time(float(f)) for f in fractions]) * duration
    times[0], times[-1] = 0.0, duration
    if np.any(np.diff(times) <= 0):
        raise motion.Refused("straight path has repeated time samples")
    velocities = np.gradient(qs, times, axis=0)
    velocities[0] = velocities[-1] = 0.0
    return SimpleNamespace(success=True, q=qs, t=times, qd=velocities)


def cavity_leg(motion, model, q_start, target, *, direction, carrying, pitch_deg, check, label):
    """Reach/back-out or loaded insertion/withdrawal, solved from this start configuration."""
    if direction not in ("in", "out") or not isinstance(carrying, bool):
        raise motion.Refused("cavity leg requires direction in/out and a carrying flag")
    actual_pitch = float(np.degrees(np.arcsin(np.clip(-model.fk(q_start)[2, 2], -1.0, 1.0))))
    if not np.isfinite(pitch_deg) or abs(actual_pitch - pitch_deg) > motion.END_TOL_DEG:
        raise motion.Refused(f"{label}: hand pitch differs from the requested pitch")
    start = model.fk(q_start)[:3, 3]
    qs = line(motion, model, q_start, np.asarray(target) - start, label, motion.LINE_STEP)
    motion.check_line(model, motion.dense(qs, motion.LINE_STEP_DEG), start, target, None, label)
    check(label, qs, carrying)
    return qs


def execute(motion, arm, model, plan, *, speed, max_scale=1.0, label, checkpoint=lambda: None, gains=None):
    """Send exactly the checked samples through the driver, preserving planner timing."""
    import rammp_arm

    checkpoint()
    qs, times, velocities = np.asarray(plan.q), np.asarray(plan.t), np.asarray(plan.qd)
    if (
        qs.ndim != 2
        or len(qs) < 2
        or times.shape != (len(qs),)
        or velocities.shape != qs.shape
        or not all(np.isfinite(a).all() for a in (qs, times, velocities))
        or np.any(np.diff(times) <= 0)
    ):
        raise motion.Refused(f"{label}: invalid trajectory samples or timing")
    q = np.asarray(arm.raw_joints(), dtype=float)
    if np.max(np.abs(motion.wrap_deg(q - qs[0]))) > motion.START_TOL_DEG:
        raise motion.Refused(f"{label}: measured joints differ from the checked trajectory start")
    peak = float(np.max(np.asarray(motion.pose_lengths(model, qs)) / np.diff(times)))
    scale = min(float(max_scale), float(speed) / max(peak, 1e-6))
    if not np.isfinite(scale) or not 0.01 <= scale <= 1.0:
        raise motion.Refused(f"{label}: required speed scale is outside the driver range")
    mode = {} if gains is None else dict(control_mode=motion.IMPEDANCE, gains=gains, preemption=motion.LATEST_WINS)
    result = arm.execute_joint_trajectory(
        rammp_arm.JOINTS, zip(times, qs, velocities, strict=True), speed_scale=scale, **mode
    )
    if result.error_code != motion.SUCCESSFUL:
        raise motion.Refused(f"{label}: {result.error_string}")
    time.sleep(motion.SETTLE_AFTER_S)
    checkpoint()
    measured = np.asarray(arm.raw_joints(), dtype=float)
    if gains is None and np.max(np.abs(motion.wrap_deg(measured - qs[-1]))) > motion.START_TOL_DEG:
        raise motion.Refused(f"{label}: measured joints miss the checked endpoint")


def _clearance_each(motion, model, held, name, samples, fingers, bodies, clear_min, checkpoint):
    """check_route's smallest clearance of one leg, each box by itself: a joint step dq moves no point of the arm, the
    gripper or the held container more than |dq| @ joint_radii, so a box with clearance d at one sample is at least
    clear_min away at every later one until those bounds add up to d - clear_min, and is not computed there. The first
    and last sample compute every box; the far boxes cost little else."""
    Q = np.asarray(samples, dtype=float)
    radii = motion.joint_radii_each(model, Q)
    step = np.sum(np.abs(motion.wrap(np.diff(Q, axis=0))) * np.maximum(radii[:-1], radii[1:]), axis=1)
    way = np.r_[0.0, np.cumsum(step)]  # the most any point can have moved by each sample
    good_to = np.full(len(bodies), -1.0)  # per box: no need to look until `way` passes this
    best = (9.0, "")
    for k, q in enumerate(Q):
        due = range(len(bodies)) if k in (0, len(Q) - 1) else np.nonzero(way[k] > good_to)[0]
        if len(due) == 0:
            continue
        checkpoint()
        these = [bodies[i] for i in due]
        near = motion.finger_distances(model.rb, q, these, fingers)
        if held is not None:
            near = [min(pair) for pair in zip(near, held.distances(model.fk(q), these), strict=True)]
        for i, here in zip(due, near, strict=True):
            if not np.isfinite(here[0]):
                raise motion.Refused(f"{name}: non-finite clearance")
            best = min(best, here)
            good_to[i] = way[k] + here[0] - clear_min
        if best[0] < clear_min:
            break  # refused already
    return best


def _clearance(motion, model, held, name, samples, fingers, bodies, checkpoint):
    """check_route's smallest clearance of one leg, every box at every sample."""
    best = (9.0, "")
    for q in samples:
        checkpoint()
        d = motion.finger_clearance(model.rb, q, bodies, fingers)
        if not np.isfinite(d[0]):
            raise motion.Refused(f"{name}: non-finite arm clearance")
        best = min(best, d)
        if held is not None:
            d = held.clearance(model.fk(q), bodies)
            if not np.isfinite(d[0]):
                raise motion.Refused(f"{name}: non-finite payload clearance")
            best = min(best, d)
    return best


def check_route(motion, model, checker, held, legs, clear_min, checkpoint=lambda: None):
    """True-size checks shared by both directions. Only contact legs may omit floor boxes."""
    if not np.isfinite(clear_min) or clear_min < 0:
        raise motion.Refused("clear_min must be finite and nonnegative")
    floor = ("microwave_glass", "microwave_bottom")
    hard = [b for b in checker.bodies if b[1] not in floor]
    worst = {}
    for name, qs, fingers, carrying, on_floor in legs:
        bodies = hard if on_floor else checker.bodies
        if carrying and held is None:
            raise motion.Refused(f"{name}: held-container model missing")
        samples = motion.dense(qs, motion.LINE_STEP_DEG)
        payload = held if carrying else None
        if hasattr(motion, "joint_radii_each") and (payload is None or hasattr(payload, "distances")):
            best = _clearance_each(motion, model, payload, name, samples, fingers, bodies, clear_min, checkpoint)
        else:
            best = _clearance(motion, model, payload, name, samples, fingers, bodies, checkpoint)
        worst[name] = [float(best[0]), best[1]]
        if best[0] < clear_min:
            raise motion.StageFailed(
                "route", f"{name} clearance {best[0] * 100:.1f} cm < {clear_min * 100:.1f} ({best[1]})"
            )
    return worst


def transit(motion, arm, start, target, quat, *, carrying, check, label):
    """Plan either outside leg afresh; carrying transits keep the measured pitch with HOLD_LEVEL."""
    kwargs = {}
    if carrying:
        from capability_engine.arm import HOLD_LEVEL

        kwargs["hold"] = HOLD_LEVEL
    plan = arm.plan_to_pose(target, quat, start, **kwargs)
    if not plan.success:
        raise motion.Refused(f"{label}: cuRobo refused: {plan.message}")
    if len(plan.q) < 2:
        raise motion.Refused(f"{label}: cuRobo returned no executable trajectory")
    check(label, plan.q, carrying)
    return plan
