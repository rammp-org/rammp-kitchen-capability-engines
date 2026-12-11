"""Taking the container out of the microwave, from the take-out start pose (the wrist camera looking at it, the
gripper open).

  1. detect (rim_detection): the averaged nearest filtered points in the container mask, in arm_mount;
  2. reach: cuRobo plans to the pre-grasp with the hand turned 90 deg about its own axis (the fingers then
     above and below the brim), `reach_in` back from the grasp along the hand's level heading;
     then the straight level line in along that heading to the grasp: the tool frame `grasp_depth` along the heading
     from the detected container point and `grasp_up` above it. Position control, timed by pose_lengths:
     the wrist turns no faster than the hand travels), from pre-grasp up to `impedance_in` short of the grasp; there a
     short stop, and the rest of the line in in the driver's joint impedance (take_gains, at impedance_speed);
  3. impedance off (the position setpoint on the current joints), then the gripper closed on the brim (grab_container's
     force), checked: the fingers stopped and closed sufficiently;
  4. lift `take_lift`, pitching nose-up with a fitted cavity to raise the far side of the holder;
  5. local fixed-heading level withdrawal at lifted height, past the mouth for a fitted cavity.
Steps 3-5 use position control. HOME and approach use cuRobo collision checking;
local insertion, lift and withdrawal retain IK and are gated against the microwave
shell/door in PyBullet when the collision scene is supplied. The held container is not modelled.
"""

import inspect
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rammp_arm
from capability_engine.arm import HOLD_FIXED
from scipy.spatial.transform import Rotation

from . import place_motion as pm

GRIP_CLOSE, GRIP_FORCE, GRIP_SPEED = 1.0, 0.5, 1.0  # grab_container's close (grasp.py)
GRIP_WAIT_S = 4.0  # the close streams until the fingers stop, at most this long
STILL_CHECK_S, STILL_TOL = 0.3, 0.005  # before lifting: the fingers unmoved (within this) over this long ...
CLOSED_MIN = 0.6  # ... and closed at least this far (on the brim, not stuck open)
SET_TOL = 0.05  # the gripper may end at most this much more closed than asked ...
OPEN_EXTRA = 0.15  # ... and at most this much more open
LIFT_SPEED = (
    0.10  # m/s peak, the straight lift off the glass (its nose-up turn timed with it: 2.4 cm and 22 deg, ~2.4 s)
)
IMP_END_TOL = 0.03  # m: in impedance the hand lags its setpoint; this far off the grasp at most, or it does not close
CAVITY_STAND_OFFS = (0.25, 0.20, 0.15)  # m, tried only below the configured reach_in
MOUTH_STAND_OFF_M = 0.05  # m: the deep pre-grasp's tool this far in front of the microwave's front face
CAVITY_WITHDRAWAL_LIMIT = 0.30  # m, retain the original range even with a shorter approach
CAVITY_MIN_LIFT_M = 0.010  # preserve a rise even when the measured grasp started above the target
VIEW_SHIFT_LIMIT_M = 0.15
VIEW_JOINT_MARGIN_RAD = 0.10  # cuRobo goal margin for the fixture, in radians
# rad: where the withdrawal ends, every limited joint this far inside its limit. The carry home is planned from there,
# and cuRobo refuses a start within 0.1 rad of a limit (12-10: J4 0.011 rad off, the chair 0.864 m from the mouth)
CARRY_START_MARGIN = 0.12
# Seeded cavity planning (reused from fridge_peering_mode): pre-validate in-cavity local legs from local pre-grasp IK
# before calling cuRobo, then warm-start cuRobo's trajopt with a continuous joint seed and preferred_joints.
SEED_STEPS = 16
SEED_IK_RESTARTS = 3
SEED_IK_STAY = 0.0  # stay > 0 pulls a 90-deg wrist roll off pos; Model.ik already picks min joint travel
CEILING_LIFT_SHIFT_M = 0.006  # m: extra downward shift (within fingertip slack) if lift grazes microwave_top
MIN_WRIST_DEG = 10.0  # deg: Kinova Gen3 wrist singularity guard (|J6| near 0 swings J5/J7 on straight lines)
DEFAULT_BRIM_RADIUS_M = 0.0838  # m: BasicRAMMPContainerHolder.STL brim outer radius (BRIM_DIAMETER / 2)


def _accepts_kwarg(fn, name):
    """Whether `fn` explicitly declares keyword parameter `name` (False for plain Mock(*args, **kwargs) or older
    ArmInterface builds that predate rammp_curobo v2.2.0's seed_traj / preferred_joints)."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def plan_to_joints_seeded(arm, q_goal, start_joints, *, seed_traj=None):
    """arm.plan_to_joints with optional `seed_traj` forwarded only when supported by the installed arm interface."""
    fn = arm.plan_to_joints
    kw = {}
    if seed_traj is not None and _accepts_kwarg(fn, "seed_traj"):
        kw["seed_traj"] = seed_traj
    return fn(q_goal, start_joints, **kw)


def plan_to_pose_seeded(arm, pos, quat, start_joints, hold=None, *, preferred_joints=None, seed_traj=None):
    """arm.plan_to_pose with optional `preferred_joints` and `seed_traj` forwarded only when supported."""
    fn = arm.plan_to_pose
    kw = {}
    if hold is not None:
        kw["hold"] = hold
    if preferred_joints is not None and _accepts_kwarg(fn, "preferred_joints"):
        kw["preferred_joints"] = preferred_joints
    if seed_traj is not None and _accepts_kwarg(fn, "seed_traj"):
        kw["seed_traj"] = seed_traj
    return fn(pos, quat, start_joints, **kw)


def min_wrist_angle_deg(*paths):
    """Minimum |J6| (deg) across all 7-DOF waypoints in `paths` (90 deg when no 7-DOF waypoints are present)."""
    worst = 90.0
    for path in paths:
        if path is None:
            continue
        arr = np.asarray(path, dtype=float)
        if arr.ndim == 2 and len(arr) > 0 and arr.shape[1] >= 6:
            j6 = np.abs((arr[:, 5] + np.pi) % (2.0 * np.pi) - np.pi)
            worst = min(worst, float(np.degrees(np.min(j6))))
    return worst


def rotated_brim_candidate(model, q0, cand, dyaw_deg, grasp_depth, pitch_deg=0.0, brim_radius=DEFAULT_BRIM_RADIUS_M):
    """Rotate a brim grasp candidate by `dyaw_deg` about the circular brim's vertical center axis.

    Preserves the grasp height, nose-down pitch, and depth along the approach heading while letting the wrist and
    forearm swing away from the microwave's open left door, side walls, or J4/J6 joint limits.
    """
    dyaw = float(dyaw_deg)
    if abs(dyaw) < 1e-6:
        return dict(cand)
    h0 = np.asarray(cand["heading"], dtype=float)
    h0 = np.array([h0[0], h0[1], 0.0], dtype=float)
    h0 /= max(float(np.linalg.norm(h0)), 1e-9)
    target0 = np.asarray(cand["target"], dtype=float)
    reach_in = float(np.linalg.norm(target0 - np.asarray(cand["pre"], dtype=float)))
    p_front = target0 - float(grasp_depth) * h0
    p_centre = p_front + float(brim_radius) * h0
    heading = Rotation.from_rotvec([0.0, 0.0, np.radians(dyaw)]).apply(h0)
    heading = np.array([heading[0], heading[1], 0.0], dtype=float)
    heading /= max(float(np.linalg.norm(heading)), 1e-9)
    p_edge = p_centre - float(brim_radius) * heading
    rotated = grasp_pose(
        model,
        q0,
        p_edge,
        reach_in,
        float(grasp_depth),
        0.0,
        pitch_deg=float(pitch_deg),
        heading=heading,
    )
    rotated["yaw_offset_deg"] = dyaw
    if "ceiling_z_slack_m" in cand:
        rotated["ceiling_z_slack_m"] = cand["ceiling_z_slack_m"]
    return rotated


def follow_view(model, home, reference_dock, mouth_xy, collision_check, log):
    """Select a nearby viewing goal with the reference orientation and height."""
    if reference_dock is None:
        return home
    reference = np.asarray(reference_dock, dtype=float)
    if reference.size == 0:
        return home
    if reference.shape != (2,) or not np.isfinite(reference).all():
        log("take-out view: expected two finite dock coordinates, using the reference view")
        return home
    offset = np.asarray(mouth_xy) - reference
    distance = np.linalg.norm(offset)
    if distance < 1e-6:
        return home
    if not np.isfinite(distance) or distance > VIEW_SHIFT_LIMIT_M:
        log(
            f"take-out view: mouth offset {distance:.3f} m is outside the {VIEW_SHIFT_LIMIT_M:.2f} m bound, "
            "using the reference view"
        )
        return home
    seed = np.asarray(home, dtype=float)
    if seed.shape != (7,) or not np.isfinite(seed).all():
        return home  # prepare_home reports the invalid reference configuration
    try:
        target = pm.plan_line(model, seed, np.r_[offset, 0.0], "wrist view shift", step=pm.LINE_STEP)[-1]
        for joint, (value, (lo, hi)) in enumerate(zip(target, model.limits, strict=True), start=1):
            if lo < hi and min(value - lo, hi - value) < VIEW_JOINT_MARGIN_RAD:
                raise pm.Refused(f"J{joint} is within {VIEW_JOINT_MARGIN_RAD:.2f} rad of its limit")
        collision_check("shifted wrist view", [target])
    except (pm.Refused, ValueError) as error:
        log(f"take-out view: {error}, using the reference view")
        return home
    log(f"take-out view: following the mouth by ({offset[0]:+.3f}, {offset[1]:+.3f}) m in arm_mount")
    return target


def prepare_home(arm, home_joints, execute, speed_scale, ctx, log, *, before_command=lambda: None):
    """Reach the configured viewing configuration before acquiring wrist images.

    A dry run cannot observe the future home camera view, so refuses off-home.
    The gripper is unchanged here; normal take-out opens it after planning.
    """
    home = np.asarray(home_joints, dtype=float)
    if home.shape != (7,) or not np.isfinite(home).all():
        raise pm.Refused("take_home_joints must contain seven finite joint angles in radians")
    ctx.checkpoint()
    q = np.asarray(arm.raw_joints(), dtype=float)
    off = float(np.max(np.abs(pm.wrap_deg(q - home))))
    if off <= pm.START_TOL_DEG:
        log(f"take-out home: already within {off:.2f} deg of configured viewing pose")
        return q
    if not execute:
        raise pm.Refused(f"dry run: arm is {off:.1f} deg from take_home_joints; move home before detecting")
    ctx.progress("home", 0.0)
    log("-> cuRobo to configured take-out home, gripper unchanged")
    plan = arm.plan_to_joints(home, q)
    if not plan.success:
        raise pm.Refused(f"take-out home failed: {plan.message}")
    if len(plan.q) < 2:
        raise pm.Refused("take-out home failed: the planner returned no trajectory")
    ctx.checkpoint()
    current = np.asarray(arm.raw_joints(), dtype=float)
    if np.max(np.abs(pm.wrap_deg(current - plan.q[0]))) > pm.START_TOL_DEG:
        raise pm.Refused("take-out home failed: measured joints differ from the planned start")
    before_command()
    result = arm.execute_joint_trajectory(
        rammp_arm.JOINTS, zip(plan.t, plan.q, plan.qd, strict=True), speed_scale=speed_scale
    )
    if result.error_code != pm.SUCCESSFUL:
        raise pm.Refused(f"take-out home failed: {result.error_string}")
    ctx.checkpoint()
    q = np.asarray(arm.raw_joints(), dtype=float)
    off = float(np.max(np.abs(pm.wrap_deg(q - home))))
    if off > pm.START_TOL_DEG:
        raise pm.Refused(f"take-out home ended {off:.1f} deg off target -- not detecting")
    return q


def grasp_pose(model, q0, point, reach_in, grasp_depth, grasp_up, pitch_deg=0.0, heading=None):
    """The grasp from the start q0 and the rim point: dict(heading (level, the hand's at q0 unless given: the line in
    runs along it), quat (q0's hand turned 90 deg about its own axis, the way that points the fingers' line, tool x,
    up, levelled, then pitched `pitch_deg` nose-down), target (`grasp_depth` along the heading and `grasp_up` above the
    rim point), pre (reach_in back along it: the line in stays level whatever the pitch))."""
    T = model.fk(np.asarray(q0, dtype=float))
    if heading is not None:
        # q0's hand turned about the vertical so that its level heading is `heading` (the oven's axis)
        h = np.asarray(heading, dtype=float).copy()
        z = T[:3, 2]
        yaw = np.arctan2(h[1], h[0]) - np.arctan2(z[1], z[0])
        T = T.copy()
        T[:3, :3] = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix() @ T[:3, :3]
    cand = _grasp_from(T, point, reach_in, grasp_depth, grasp_up)
    if pitch_deg:
        h = cand["heading"]
        R = Rotation.from_rotvec(np.radians(pitch_deg) * np.cross([0.0, 0.0, 1.0], h)).as_matrix()
        cand["quat"] = (Rotation.from_matrix(R) * Rotation.from_quat(cand["quat"])).as_quat()
    return cand


def _grasp_from(T, point, reach_in, grasp_depth, grasp_up):
    h = np.array([T[0, 2], T[1, 2], 0.0])
    h /= np.linalg.norm(h)
    turns = [T[:3, :3] @ Rotation.from_euler("z", s * 90, degrees=True).as_matrix() for s in (1, -1)]
    # the line between the fingers is the tool's x axis: it points straight up where the place held the brim, so
    # the turn that points it up
    R = max(turns, key=lambda Rg: Rg[2, 0])
    # then levelled: the start's own small pitch taken out about the hand's level left axis
    pitch = float(np.arcsin(np.clip(-R[2, 2], -1.0, 1.0)))
    R = Rotation.from_rotvec(-pitch * np.cross([0.0, 0.0, 1.0], h)).as_matrix() @ R
    target = np.asarray(point, dtype=float) + grasp_depth * h + np.array([0.0, 0.0, grasp_up])
    return dict(heading=h, quat=Rotation.from_matrix(R).as_quat(), target=target, pre=target - reach_in * h)


INSERT_ORIENTATION_TOL_DEG = 2.0  # microwave_grab insertion transit only


def straight_plan(model, qs):
    """Driver trajectory for a Cartesian path; nominal peak 0.16 m/s before speed scaling."""
    from types import SimpleNamespace

    # IK wraps continuous joints to ±pi. Differentiate the short joint path
    # so the driver receives velocities consistent with the checked geometry.
    qs = np.asarray(rammp_arm._unwrap_from(qs[0], qs), dtype=float)
    distances = np.asarray(pm.pose_lengths(model, qs))
    length = float(np.sum(distances))
    if length < 1e-6:
        raise pm.Refused("straight path has zero length")
    fractions = np.r_[0.0, np.cumsum(distances)] / length
    duration = 1.875 * length / 0.16
    times = np.array([pm.minjerk_time(float(f)) for f in fractions]) * duration
    times[0], times[-1] = 0.0, duration
    if np.any(np.diff(times) <= 0):
        raise pm.Refused("straight path has repeated time samples")
    velocities = np.gradient(qs, times, axis=0)
    velocities[0] = velocities[-1] = 0.0
    return SimpleNamespace(success=True, q=qs, t=times, qd=velocities)


def plan_from_pregrasp(model, q_pre, cand, cfg, arm=None):
    """cuRobo insertion in two checked segments, followed by the existing local lift.

    Insertion may follow a curved cuRobo path within the orientation and collision bounds.
    No local IK fallback is allowed if cuRobo cannot plan it. With `straight_insertion` both
    segments are local straight lines instead, under the same checks: cuRobo's held plan for
    these short moves is often rejected (acceleration limit, hold bent past 2 deg).
    """
    T = model.fk(np.asarray(q_pre, dtype=float))
    distance = float(np.linalg.norm(T[:3, 3] - cand["pre"]))
    angle = float(np.degrees((Rotation.from_matrix(T[:3, :3]).inv() * Rotation.from_quat(cand["quat"])).magnitude()))
    if distance > pm.END_TOL or angle > pm.END_TOL_DEG:
        raise pm.Refused(f"pre-grasp is {distance * 100:.1f} cm / {angle:.1f} deg off target -- not inserting")
    if arm is None:
        raise pm.Refused("Insertion requires a cuRobo planning client; no local IK fallback")
    start = np.asarray(q_pre, dtype=float)
    target = np.asarray(cand["target"], dtype=float)
    split = target - float(cfg["impedance_in"]) * np.asarray(cand["heading"])
    plans = []
    goals = (("position insertion", split), ("impedance insertion", target))
    if not cfg["impedance_in"]:
        goals = (("insertion", target),)  # one line, all of it in position control
    if cfg.get("stop_after_first_insertion", False):
        goals = goals[:1]
    for label, goal in goals:
        if cfg.get("straight_insertion", False):
            begin = model.fk(start)[:3, 3]
            qs_line = pm.plan_line(model, start, goal - begin, label, step=pm.LINE_STEP)
            pm.check_line(model, qs_line, begin, goal, None, label)
            pl = straight_plan(model, qs_line)
        else:
            pl = arm.plan_to_pose(goal, cand["quat"], start, HOLD_FIXED)
        if not pl.success or len(pl.q) < 2:
            raise pm.Refused(f"{label}: cuRobo refused: {pl.message}")
        qs = np.asarray(pl.q, dtype=float)
        # No per-request hold tolerance exists in the planner API. Keep its
        # default unchanged and enforce the insertion transit bound locally.
        reference = Rotation.from_quat(cand["quat"])
        for i, q in enumerate(pm.dense(qs, pm.LINE_STEP_DEG)):
            actual = Rotation.from_matrix(model.fk(q)[:3, :3])
            deviation = float(np.degrees((reference.inv() * actual).magnitude()))
            if deviation > INSERT_ORIENTATION_TOL_DEG:
                raise pm.Refused(
                    f"{label}: orientation deviates {deviation:.2f} deg at sample {i} "
                    f"(limit {INSERT_ORIENTATION_TOL_DEG:.2f})"
                )
        check_local(cfg, label, qs)
        plans.append(pl)
        start = qs[-1]
    if cfg.get("stop_after_first_insertion", False):
        endpoint = model.fk(np.asarray(plans[0].q[-1]))[:3, 3]
        if np.linalg.norm(endpoint - split) > pm.END_TOL:
            raise pm.Refused("first insertion endpoint misses its target")
        return dict(line=np.asarray(plans[0].q), insertion_plans=plans)
    line = np.vstack([np.asarray(plans[0].q), *(np.asarray(plan.q)[1:] for plan in plans[1:])])
    end = pm.end_pose_error(model, line[-1], cand["target"], cand["heading"])
    if end[0] > pm.END_TOL or end[1] > pm.END_TOL_DEG:
        raise pm.Refused(f"the line in ends {end[0] * 100:.1f} cm / {end[1]:.1f} deg off the grasp")
    lift = _plan_lift(model, line[-1], cfg, cand["target"])
    check_local(cfg, "lift", lift)  # the line in: checked above, a segment at a time
    return dict(line=line, lift=lift, end=end, insertion_plans=plans)


def _plan_lift(model, q_grasp, cfg, grasp_target=None):
    rise = cfg["take_lift"]
    pitch = cfg.get("lift_pitch_deg", 0.0)
    if not pitch:
        return pm.plan_line(model, q_grasp, np.r_[0.0, 0.0, rise], "lift", step=pm.LINE_STEP)
    if not np.isfinite(rise) or rise <= 0:
        raise pm.Refused("cavity lift must be finite and positive")
    start = model.fk(q_grasp)[:3, 3]
    if grasp_target is not None:
        lower = min(rise, CAVITY_MIN_LIFT_M)
        rise = float(np.clip(grasp_target[2] + rise - start[2], lower, rise))
    delta = np.r_[0.0, 0.0, rise]
    lift = pm.plan_line(model, q_grasp, delta, "lift", step=pm.LINE_STEP, pitch_deg=pitch)
    pm.check_line(model, lift, start, start + delta, None, "lift")
    return lift


def plan_exit(arm, model, q_start, pre, cfg):
    """cuRobo withdrawal to pre-grasp x/y at the lifted height, orientation fixed.

    A path leaving the existing 1 cm straight corridor is refused: the planner
    knows the chair/person/floor, not the microwave interior or held container.
    Never fall back to the old unchecked local-IK retreat.
    """
    speed = float(cfg["take_exit_speed_scale"])
    if not np.isfinite(speed) or not 0.0 < speed <= 1.0:
        raise pm.Refused("take_exit_speed_scale must be finite and in (0, 1]")
    T = model.fk(np.asarray(q_start, dtype=float))
    a = T[:3, 3].copy()
    target = np.r_[np.asarray(pre, dtype=float)[:2], a[2]]
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    plan = arm.plan_to_pose(target, quat, q_start, hold=HOLD_FIXED)
    if not plan.success:
        raise pm.Refused(f"take-out exit: cuRobo refused: {plan.message}")
    if len(plan.q) < 2:
        raise pm.Refused("take-out exit: cuRobo returned no executable trajectory")
    if np.max(np.abs(pm.wrap_deg(np.asarray(plan.q[0]) - q_start))) > pm.START_TOL_DEG:
        raise pm.Refused("take-out exit: trajectory does not start at the requested joints")
    # Include the measured start and densely check the path between returned samples.
    qs = [np.asarray(q_start, dtype=float), *np.asarray(plan.q, dtype=float)]
    samples = pm.dense(qs, pm.LINE_STEP_DEG)
    pm.check_line(model, samples, a, target, None, "cuRobo exit")
    for q in samples:
        R = model.fk(q)[:3, :3]
        angle = float(np.degrees(Rotation.from_matrix(T[:3, :3].T @ R).magnitude()))
        if angle > pm.END_TOL_DEG:
            raise pm.Refused(f"cuRobo exit turns the held container {angle:.1f} deg -- refusing")
    if np.linalg.norm(model.fk(plan.q[-1])[:3, 3] - target) > pm.END_TOL:
        raise pm.Refused("cuRobo exit does not reach the retreat endpoint")
    # Preserve planner timing/velocities; slow down rather than reinterpolate its path.
    dt = np.diff(np.asarray(plan.t, dtype=float))
    if len(dt) != len(plan.q) - 1 or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise pm.Refused("cuRobo exit returned invalid sample timing")
    peak = float(np.max(np.asarray(pm.pose_lengths(model, plan.q)) / dt))
    speed = min(speed, float(cfg["insert_speed"]) / max(peak, 1e-9))
    if not 0.01 <= speed <= 1.0:
        raise pm.Refused("cuRobo exit needs a speed scale below the driver minimum -- refusing")
    return dict(out=plan.q, out_t=plan.t, out_qd=plan.qd, out_speed_scale=speed, out_target=target)


def execute_exit(arm, model, pre, cfg, ctx, log):
    """Replan from actual lifted joints and send only the validated cuRobo samples."""
    ctx.checkpoint()
    q = np.asarray(arm.raw_joints(), dtype=float)
    exit_plan = plan_exit(arm, model, q, pre, cfg)
    return _execute_checked_exit(arm, model, q, exit_plan, ctx, log)


def _execute_checked_exit(arm, model, q, exit_plan, ctx, log):
    """Send the checked samples only if their measured start is still current."""
    ctx.checkpoint()
    now = np.asarray(arm.raw_joints(), dtype=float)
    if np.max(np.abs(pm.wrap_deg(now - q))) > pm.START_TOL_DEG:
        raise pm.Refused("arm moved while planning the exit -- nothing sent")
    log("-> cuRobo exit: fixed orientation, checked level withdrawal to above pre-grasp")
    result = arm.execute_joint_trajectory(
        rammp_arm.JOINTS,
        zip(exit_plan["out_t"], exit_plan["out"], exit_plan["out_qd"], strict=True),
        speed_scale=exit_plan["out_speed_scale"],
    )
    if result.error_code != pm.SUCCESSFUL:
        raise pm.Refused(f"STOPPED holding the container: cuRobo exit failed ({result.error_string})")
    time.sleep(pm.SETTLE_AFTER_S)
    q_end = np.asarray(arm.raw_joints(), dtype=float)
    T_end, T_start = model.fk(q_end), model.fk(q)
    distance = float(np.linalg.norm(T_end[:3, 3] - exit_plan["out_target"]))
    angle = float(np.degrees(Rotation.from_matrix(T_start[:3, :3].T @ T_end[:3, :3]).magnitude()))
    if distance > pm.END_TOL or angle > pm.END_TOL_DEG:
        raise pm.Refused(
            f"STOPPED holding the container: exit ended {distance * 100:.1f} cm / {angle:.1f} deg off target"
        )
    return exit_plan


REUSE_TOL_DEG = 0.1  # the arm stops within 0.02 deg of a position move's end in 0.2 s (gen_1_5, 2026-12-07)


def arrived(arm, q, timeout_s=None):
    """(whether, deg off): the arm, just sent to joints q, within REUSE_TOL_DEG of them inside timeout_s (default
    pm.SETTLE_AFTER_S, the fixed settle this replaces: it returns as soon as the arm is there)."""
    timeout_s = pm.SETTLE_AFTER_S if timeout_s is None else timeout_s
    t0 = time.monotonic()
    while True:
        off = float(np.max(np.abs(pm.wrap_deg(np.asarray(arm.raw_joints(), dtype=float) - q))))
        if off <= REUSE_TOL_DEG:
            return True, off
        if time.monotonic() - t0 >= timeout_s:
            return False, off
        time.sleep(0.02)


def stopped_at(arm, q, what, log):
    """Whether the arm, just sent to joints q, is within REUSE_TOL_DEG of them inside pm.SETTLE_AFTER_S. The path
    already planned and checked from q (`what`) then runs as it is, and nothing is planned again from the measured
    joints (two lines in, a lift and a withdrawal, about 5 s on the chair, for a start under 0.1 deg away)."""
    there, off = arrived(arm, q)
    if not there:
        log(f"the arm is {off:.2f} deg from where the planned {what} starts: planning it again from here")
    return there


def plan_withdrawal(arm, model, q_start, pre, cfg):
    """Local straight withdrawal, gated against microwave boxes when configured."""
    start = model.fk(np.asarray(q_start, dtype=float))[:3, 3]
    target = np.r_[np.asarray(pre)[:2], start[2]]
    qs = pm.plan_line(model, q_start, target - start, "local withdrawal", step=pm.LINE_STEP)
    pm.check_line(model, qs, start, target, None, "local withdrawal")
    check_local(cfg, "withdrawal", qs)
    duration = sum(pm.pose_lengths(model, qs)) / cfg["insert_speed"]
    empty = dict(out_t=[0.0], out_speed_scale=1.0, out_target=start)
    return dict(out=qs, out_t=[0.0, duration], out_speed_scale=1.0, out_target=target, pullback=empty)


def execute_withdrawal(arm, model, pre, cfg, ctx, log, route=None):
    """Preserve fixed-heading local retreat to the checked target, then stop. `route`: the plan_withdrawal checked
    from where the arm was sent; it runs if the arm stopped there, else one is planned from where the arm is."""
    ctx.checkpoint()
    if route is None or not stopped_at(arm, route["out"][0], "withdrawal", log):
        q = np.asarray(arm.raw_joints(), dtype=float)
        route = plan_withdrawal(arm, model, q, pre, cfg)
    ctx.progress("retract", 0.85)
    log("-> local straight retreat at lifted height (no cuRobo collision check)")
    move_timed(
        arm,
        model,
        route["out"],
        "local withdrawal",
        cfg["insert_speed"],
        "holding the container",
        max_scale=cfg.get("motion_speed_scale"),
        settle_s=0.0,  # waited for below: until the arm is at the withdrawal's end, at most the settle it had
    )
    arrived(arm, np.asarray(route["out"][-1], dtype=float))
    actual = model.fk(np.asarray(arm.raw_joints(), dtype=float))[:3, 3]
    if np.linalg.norm(actual - route["out_target"]) > pm.END_TOL:
        raise pm.Refused("STOPPED holding container: local retreat endpoint tracking error")
    return route


def _withdrawal_goal(model, q_grasp, cand):
    if "minimum_withdrawal_m" not in cand:
        return cand["pre"]
    grasp = model.fk(np.asarray(q_grasp, dtype=float))[:3, 3]
    heading = cand["heading"]
    to_pre = float(np.dot(grasp - cand["pre"], heading))
    return grasp - max(to_pre, cand["minimum_withdrawal_m"]) * heading


def check_carry_start(model, qs):
    """Refused when the withdrawal `qs` ends with a limited joint within CARRY_START_MARGIN of its limit: the carry
    home could not be planned from there. When the withdrawal itself brought the joint there (it folds the elbow
    toward the chair), the message starts "Move the chair back, about N cm": the withdrawal always ends about the same
    distance in front of the mouth (the holder's far edge just out), so a dock N cm further back ends it N cm further
    out, N from what the withdrawal costs that joint per cm."""
    first, last = np.asarray(qs[0], dtype=float), np.asarray(qs[-1], dtype=float)
    worst = None
    for joint, (lo, hi) in enumerate(model.limits):
        if lo < hi:
            margin = min(last[joint] - lo, hi - last[joint])
            if margin < CARRY_START_MARGIN and (worst is None or margin < worst[1]):
                worst = (joint, margin, min(first[joint] - lo, hi - first[joint]))
    if worst is None:
        return
    joint, margin, before = worst
    detail = (
        f"the withdrawal ends with J{joint + 1} {margin:.3f} rad from its limit, where the carry home can't start "
        f"(needs {CARRY_START_MARGIN:.2f})"
    )
    length = float(np.linalg.norm(model.fk(last)[:3, 3] - model.fk(first)[:3, 3]))
    if before - margin <= 0 or length <= 0:
        raise pm.Refused(detail)
    cm = int(np.ceil((CARRY_START_MARGIN - margin) / ((before - margin) / length) * 100))
    raise pm.Refused(f"Move the chair back, about {cm} cm: {detail}")


def plan_cavity_take_out(
    arm,
    model,
    q0,
    cand,
    cfg,
    minimum_withdrawal_m,
    checkpoint,
    log,
    first_reach=None,
    mouth_reach=None,
    *,
    yaw_offsets_deg=(0.0,),
    for_yaw=None,
):
    """Choose a stand-off (and optional approach yaw around the circular brim) with a complete checked plan before
    commanding any motion. Straight-on (`0 deg`) is tried first with `mouth_reach` (pre-grasp just outside the
    opening), then `first_reach` (the fixed one that worked last time), then the fixed stand-offs longest first. If
    `0 deg` fails or passes near the wrist singularity (`|J6| < cavity_min_wrist_deg`), additional angles in
    `yaw_offsets_deg` are tried via `for_yaw(dyaw_deg) -> (cand, minimum_withdrawal_m, mouth_reach)`. The chosen
    stand-off is returned as the candidate's "reach_m"."""
    configured = float(cfg["reach_in"])
    impedance = float(cfg["impedance_in"])
    if not np.isfinite([configured, impedance]).all() or not 0.0 <= impedance < configured:
        raise pm.Refused("take-out requires 0 <= impedance_in < reach_in")
    limit = max(configured, CAVITY_WITHDRAWAL_LIMIT)
    if not cfg.get("stop_after_first_insertion", False):
        if minimum_withdrawal_m > limit:
            raise pm.Refused(
                f"the holder needs {minimum_withdrawal_m * 100:.1f} cm to clear the mouth "
                f"(withdrawal limit {limit * 100:.1f} cm)"
            )
        cand = {**cand, "minimum_withdrawal_m": minimum_withdrawal_m}
    base_reaches = (configured, *(reach for reach in CAVITY_STAND_OFFS if impedance < reach < configured))
    yaws = tuple(float(y) for y in yaw_offsets_deg) or (0.0,)
    min_wrist_deg = float(cfg.get("cavity_min_wrist_deg", 0.0))
    failures, chair, best_singular = [], None, None
    with _apart(model, cfg, checkpoint) as apart:
        for dyaw in yaws:
            is_straight = abs(dyaw) < 1e-6
            if is_straight:
                yaw_cand, yaw_min_w, yaw_mouth = cand, minimum_withdrawal_m, mouth_reach
            else:
                if for_yaw is None:
                    continue
                try:
                    yaw_cand, yaw_min_w, yaw_mouth = for_yaw(dyaw)
                except (pm.Refused, ValueError) as error:
                    failure = f"{dyaw:+g} deg yaw: {error}"
                    log(failure)
                    failures.append(failure)
                    continue
                if not cfg.get("stop_after_first_insertion", False):
                    if yaw_min_w > limit:
                        failure = (
                            f"{dyaw:+g} deg yaw: holder needs {yaw_min_w * 100:.1f} cm to clear the mouth "
                            f"(withdrawal limit {limit * 100:.1f} cm)"
                        )
                        log(failure)
                        failures.append(failure)
                        continue
                    yaw_cand = {**yaw_cand, "minimum_withdrawal_m": yaw_min_w}
            reaches = base_reaches
            if is_straight and first_reach in reaches:
                reaches = (first_reach, *(reach for reach in reaches if reach != first_reach))
            if yaw_mouth is not None and np.isfinite(yaw_mouth) and impedance < yaw_mouth < configured:
                reaches = (float(yaw_mouth), *reaches)
            for reach in reaches:
                checkpoint()
                candidate = {**yaw_cand, "pre": yaw_cand["target"] - reach * yaw_cand["heading"], "reach_m": reach}
                if not is_straight:
                    candidate["yaw_offset_deg"] = dyaw
                tag = f"{reach * 100:g} cm stand-off" + ("" if is_straight else f" ({dyaw:+g} deg)")
                try:
                    legs = plan_take_out(arm, model, q0, candidate, cfg, **({} if apart is None else {"local": apart}))
                except pm.Refused as error:
                    ceiling_slack = float(candidate.get("ceiling_z_slack_m", 0.0))
                    if ceiling_slack > 1e-4 and "microwave_top" in str(error):
                        dz = min(ceiling_slack, CEILING_LIFT_SHIFT_M)
                        lowered = {
                            **candidate,
                            "target": np.asarray(candidate["target"], dtype=float) - np.array([0.0, 0.0, dz]),
                            "pre": np.asarray(candidate["pre"], dtype=float) - np.array([0.0, 0.0, dz]),
                            "ceiling_shift_m": -dz,
                        }
                        try:
                            legs = plan_take_out(
                                arm, model, q0, lowered, cfg, **({} if apart is None else {"local": apart})
                            )
                        except pm.Refused as lowered_error:
                            error = lowered_error
                        else:
                            log(f"{tag}: lowered tool {dz * 1000:.1f} mm within fingertip slack to clear microwave_top")
                            candidate = lowered
                            error = None
                    if error is not None:
                        failure = f"{tag}: {error}"
                        log(failure)
                        failures.append(failure)
                        if chair is None and str(error).startswith("Move the chair "):
                            chair = str(error).split(":")[0]
                        continue
                j6_deg = min_wrist_angle_deg(legs.get("line"), legs.get("lift"), legs.get("out"))
                if min_wrist_deg <= 0.0 or j6_deg >= min_wrist_deg:
                    note = f" (min |J6| {j6_deg:.1f} deg)" if min_wrist_deg > 0.0 else ""
                    log(f"cavity take-out: {tag}{note}")
                    return candidate, legs
                log(
                    f"{tag}: near wrist singularity (min |J6| {j6_deg:.1f} deg < {min_wrist_deg:g} deg); "
                    "checking other candidates"
                )
                if best_singular is None or j6_deg > best_singular[0]:
                    best_singular = (j6_deg, candidate, legs, tag)
    if best_singular is not None:
        j6_deg, candidate, legs, tag = best_singular
        log(f"cavity take-out: {tag} (best available min |J6| {j6_deg:.1f} deg)")
        return candidate, legs
    routes = "no checked cavity take-out route. " + " | ".join(failures)
    if chair:  # a route that failed only where the carry home starts: the chair's place is what to change
        log(routes)
        raise pm.Refused(f"{chair}: the arm would end the take-out too near a joint limit to carry the container home")
    raise pm.Refused(routes)


def _call_pregrasp_ik(model, pos, quat, q0):
    fn = model.ik
    kw = {}
    if _accepts_kwarg(fn, "restarts"):
        kw["restarts"] = SEED_IK_RESTARTS
    if _accepts_kwarg(fn, "stay"):
        kw["stay"] = SEED_IK_STAY
    return fn(pos, quat, q0, **kw)


def _seed_and_check_cavity(model, q0, cand, cfg, arm):
    """Fast local pre-grasp IK + full in-cavity pre-validation (insertion, lift, withdrawal, carry start) before
    calling cuRobo. Returns (q_pre, seed_q, pre_legs), or (None, None, None) if local IK did not converge."""
    q0 = np.asarray(q0, dtype=float)
    q_pre = _call_pregrasp_ik(model, cand["pre"], cand["quat"], q0)
    if q_pre is None:
        return None, None, None
    q_pre = np.asarray(rammp_arm._unwrap_from(q0, [q0, np.asarray(q_pre, dtype=float)])[-1], dtype=float)
    pre_legs = local_cavity_legs(model, q_pre, cand, cfg, arm)
    seed_q = np.linspace(q0, q_pre, SEED_STEPS)
    if hasattr(model, "limit_violations") and any(model.limit_violations(q) for q in seed_q):
        seed_q = None
    return q_pre, seed_q, pre_legs


def _plan_seeded_cavity_take_out(arm, model, q0, cand, cfg, local=None):
    """Pre-validate in-cavity legs from local pre-grasp IK before asking cuRobo, then plan cuRobo to that verified
    joint branch using `seed_traj` + `preferred_joints`. Never falls back to unchecked local IK if cuRobo refuses."""
    if local is not None and hasattr(local, "seed_and_check"):
        q_pre, seed_q, pre_legs = local.seed_and_check(q0, cand)
    else:
        q_pre, seed_q, pre_legs = _seed_and_check_cavity(model, q0, cand, cfg, arm)
    if q_pre is None:
        return None  # local IK did not converge: let standard unseeded plan_to_pose try

    def check_approach(qs):
        if local is not None and hasattr(local, "check_approach"):
            local.check_approach(qs)
        else:
            check_local(cfg, "approach", qs)

    def finish_from_approach(approach):
        q_end = np.asarray(approach.q[-1], dtype=float)
        if float(np.max(np.abs(pm.wrap_deg(q_end - q_pre)))) <= REUSE_TOL_DEG:
            check_approach(approach.q)
            legs = pre_legs
        elif local is None:
            legs = local_legs(model, approach.q, cand, cfg, arm)
        else:
            legs = local(approach.q, cand)
        return dict(approach=approach.q, approach_t=approach.t, approach_qd=approach.qd, **legs)

    last_error = None
    # 1. Preferred path: plan_to_joints to the already-verified q_pre with continuous seed_traj warm-start.
    if callable(getattr(arm, "plan_to_joints", None)):
        approach = plan_to_joints_seeded(arm, q_pre, q0, seed_traj=seed_q)
        if getattr(approach, "success", False) and len(getattr(approach, "q", ())) >= 2:
            try:
                return finish_from_approach(approach)
            except pm.Refused as error:
                last_error = str(error)
        else:
            last_error = str(getattr(approach, "message", "no executable trajectory"))

    # 2. Fallback: cuRobo plan_to_pose biased to q_pre (without a colliding seed_traj if homotopy tripped),
    #    allowing cuRobo to pick an obstacle-clearing detour or alternate collision-free branch for cand["pre"].
    homotopy_tripped = last_error is not None and "homotopy" in last_error.lower()
    pose_seed = None if homotopy_tripped else seed_q
    approach = plan_to_pose_seeded(arm, cand["pre"], cand["quat"], q0, preferred_joints=q_pre, seed_traj=pose_seed)
    if (
        (not getattr(approach, "success", False) or len(getattr(approach, "q", ())) < 2)
        and pose_seed is not None
        and "homotopy" in str(getattr(approach, "message", "")).lower()
    ):
        approach = plan_to_pose_seeded(arm, cand["pre"], cand["quat"], q0, preferred_joints=q_pre)
    if not getattr(approach, "success", False):
        raise pm.Refused(f"take-out approach: cuRobo refused: {getattr(approach, 'message', last_error)}")
    if len(getattr(approach, "q", ())) < 2:
        raise pm.Refused("take-out approach: cuRobo returned no executable trajectory")
    return finish_from_approach(approach)


def plan_take_out(arm, model, q0, cand, cfg, local=None):
    """Plan cuRobo approach and local insertion/lift/withdrawal before motion. `local`: what plans the local legs
    from the approach's joints (local_legs' arguments but the arm; default local_legs here, in this process)."""
    exit_speed = cfg["take_exit_speed_scale"]
    if not np.isfinite(exit_speed) or not 0.0 < exit_speed <= 1.0:
        raise pm.Refused("take_exit_speed_scale must be finite and in (0, 1]")
    speed = cfg["take_approach_speed_scale"]
    if not np.isfinite(speed) or not 0.0 < speed <= 1.0:
        raise pm.Refused("take_approach_speed_scale must be finite and in (0, 1]")
    if cfg.get("seed_cavity_approach") and cfg.get("straight_insertion"):
        seeded = _plan_seeded_cavity_take_out(arm, model, q0, cand, cfg, local=local)
        if seeded is not None:
            return seeded
    approach = arm.plan_to_pose(cand["pre"], cand["quat"], q0)
    if not approach.success:
        raise pm.Refused(f"take-out approach: cuRobo refused: {approach.message}")
    if len(approach.q) < 2:
        raise pm.Refused("take-out approach: cuRobo returned no executable trajectory")
    if local is None:
        legs = local_legs(model, approach.q, cand, cfg, arm)
    else:
        legs = local(approach.q, cand)
    return dict(approach=approach.q, approach_t=approach.t, approach_qd=approach.qd, **legs)


def local_cavity_legs(model, q_pre, cand, cfg, arm):
    """The in-cavity local legs from pre-grasp joints `q_pre`: lines in, lift, withdrawal, and carry-home start."""
    legs = plan_from_pregrasp(model, q_pre, cand, cfg, arm=arm)
    if cfg.get("stop_after_first_insertion", False):
        return legs
    withdrawal = _withdrawal_goal(model, legs["lift"][0], cand)
    exit_plan = plan_withdrawal(arm, model, legs["lift"][-1], withdrawal, cfg)
    if cfg.get("carry_home"):
        check_carry_start(model, exit_plan["out"])
    return {**legs, **exit_plan}


def local_legs(model, approach_q, cand, cfg, arm):
    """plan_take_out's legs after cuRobo's approach (joints approach_q): its clearance check, the lines in and the
    lift (plan_from_pregrasp) and the withdrawal, checked, and the carry home's start."""
    check_local(cfg, "approach", approach_q)
    return local_cavity_legs(model, approach_q[-1], cand, cfg, arm)


# -- the local legs in a forked process ---------------------------------------------------------------------------
# In the node the local legs' IK and clearance checks share the interpreter with the callbacks of every subscription
# (arm state, the wrist camera, the grasp view): only one thread runs Python at a time, and the callbacks slow the
# search down (rammp-deployments#261; the microwave's searches run forked since #148/#165). With cfg "plan_apart"
# (the cavity take-out), plan_cavity_take_out forks one worker for its stand-offs: the parent asks cuRobo for each
# approach, the worker plans and checks the legs from it on its copy of the arm model (the obstacle bodies included)
# and returns them, or the refusal, with the clearance records its checks made; the parent logs those
# (cfg["clearance_report"]). The same code on the same model: the same legs as in this process.
APART_BUDGET_S = 60.0  # s: a worker that answers no stand-off in this long is taken as lost: refused, nothing moved
_APART = {}


class _NoPlanner:
    """The worker's arm: the local legs only check that there is one (straight_insertion asks no planner)."""

    def plan_to_pose(self, *args, **kwargs):
        raise pm.Refused("the forked take-out search has no planner")


def _apart_init(model, cfg):
    """In the forked worker: its legs' clearance records collected, not logged (the parent logs them), and no
    checkpoint (the parent's ctx is not the worker's; the parent stops the worker on a cancel). SIGTERM ends it (the
    pool ends it so; the node's handler, inherited, would only begin the node's stop)."""
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    records = []
    check = cfg["collision_check"]
    cfg = {
        **cfg,
        "collision_check": lambda phase, qs: check(phase, qs, report=records.append, checkpoint=lambda: None),
    }
    _APART.update(model=model, cfg=cfg, records=records)


def _apart_legs(approach_q, cand):
    """In the forked worker: ("legs", local_legs) or ("refused", its message), and the clearance records."""
    records = _APART["records"]
    records.clear()
    try:
        legs = local_legs(_APART["model"], np.asarray(approach_q, dtype=float), cand, _APART["cfg"], _NoPlanner())
        return "legs", legs, list(records)
    except pm.Refused as error:
        return "refused", str(error), list(records)


def _apart_seed_and_check(q0, cand):
    """In the forked worker: local pre-grasp IK + in-cavity local legs pre-validation off the ROS callback GIL."""
    records = _APART["records"]
    records.clear()
    try:
        seeded = _seed_and_check_cavity(_APART["model"], np.asarray(q0, dtype=float), cand, _APART["cfg"], _NoPlanner())
        return "ok", seeded, list(records)
    except pm.Refused as error:
        return "refused", str(error), list(records)


def _apart_check_approach(approach_q):
    """In the forked worker: clearance check for cuRobo's approach path alone."""
    records = _APART["records"]
    records.clear()
    try:
        check_local(_APART["cfg"], "approach", np.asarray(approach_q, dtype=float))
        return "ok", None, list(records)
    except pm.Refused as error:
        return "refused", str(error), list(records)


class _apart:
    """with _apart(model, cfg, checkpoint) as local: a forked worker for plan_take_out's `local` (None: plan in this
    process: no cfg "plan_apart", or no fork)."""

    def __init__(self, model, cfg, checkpoint):
        self.model, self.cfg, self.checkpoint, self.pool = model, cfg, checkpoint, None

    def __enter__(self):
        if not self.cfg.get("plan_apart") or not self.cfg.get("straight_insertion"):
            return None
        import multiprocessing

        try:
            self.pool = multiprocessing.get_context("fork").Pool(1, _apart_init, (self.model, self.cfg))
        except OSError:  # no fork (out of memory, process limit): the search in this process, as before
            return None
        return self

    def _run(self, fn, args):
        asked = self.pool.apply_async(fn, args)
        t0 = time.monotonic()
        while not asked.ready():
            self.checkpoint()  # a cancel leaves the with block, which ends the worker
            if time.monotonic() - t0 > APART_BUDGET_S:
                raise pm.Refused("the take-out search stopped answering (its process lost?) -- nothing moved")
            asked.wait(0.05)
        status, value, records = asked.get()
        for record in records:  # as the checks in this process would have, in their order
            self.cfg["clearance_report"](record)
        if status == "refused":
            raise pm.Refused(value)
        return value

    def __call__(self, approach_q, cand):
        return self.legs(approach_q, cand)

    def legs(self, approach_q, cand):
        return self._run(_apart_legs, (np.asarray(approach_q, dtype=float), cand))

    def seed_and_check(self, q0, cand):
        return self._run(_apart_seed_and_check, (np.asarray(q0, dtype=float), cand))

    def check_approach(self, approach_q):
        return self._run(_apart_check_approach, (np.asarray(approach_q, dtype=float),))

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
        return False


def set_gripper(arm, position, log, what):
    """Open the gripper to `position` (0 open .. 1 closed) and wait for it: Refused unless it ends at least as open
    as asked and at most OPEN_EXTRA more open (this 2F-85 reports ~0.21 for a 0.30 command), fingers still. Returns
    the position it reports."""
    arm.gripper(position)  # streams until the fingers stop
    return gripper_at(arm, position, log, what)


def gripper_at(arm, position, log, what, where="before moving"):
    """set_gripper's wait and check, for a gripper already sent to `position`."""
    t0, pos = time.monotonic(), float(arm.gripper_state().position)
    while time.monotonic() - t0 < pm.OPEN_WAIT_S:
        time.sleep(STILL_CHECK_S)
        nxt = float(arm.gripper_state().position)
        if abs(nxt - pos) <= STILL_TOL:
            break
        pos = nxt
    log(f"gripper {what}: {pos:.2f} (asked {position:.2f})")
    if not position - OPEN_EXTRA <= pos <= position + SET_TOL:
        raise pm.Refused(
            f"STOPPED {where}: the gripper is at {pos:.2f} for {position:.2f} asked "
            f"(allowed {position - OPEN_EXTRA:.2f}..{position + SET_TOL:.2f})"
        )
    return pos


def run_insertion_plan(arm, model, plan, speed, max_scale, label, gains=None, settle_s=None):
    """Execute the checked cuRobo samples and velocities without local retiming, then wait settle_s (default
    pm.SETTLE_AFTER_S) before the arm's joints are read back; 0 where the caller waits for the arm itself."""
    q = np.asarray(arm.raw_joints(), dtype=float)
    if np.max(np.abs(pm.wrap_deg(q - np.asarray(plan.q)[0]))) > pm.START_TOL_DEG:
        raise pm.Refused(f"{label}: measured joints differ from the checked cuRobo start")
    times = np.asarray(plan.t, dtype=float)
    travel = np.asarray(pm.pose_lengths(model, plan.q), dtype=float)
    peak = float(np.max(travel / np.maximum(np.diff(times), 1e-6)))
    scale = min(float(max_scale), float(speed) / max(peak, 1e-6))
    if scale < 0.01:
        raise pm.Refused(f"{label}: required speed scale is below the driver minimum")
    mode = {} if gains is None else dict(control_mode=pm.IMPEDANCE, gains=gains, preemption=pm.LATEST_WINS)
    res = arm.execute_joint_trajectory(
        rammp_arm.JOINTS, zip(plan.t, plan.q, plan.qd, strict=True), speed_scale=scale, **mode
    )
    if res.error_code != pm.SUCCESSFUL:
        raise pm.Refused(f"{label}: {res.error_string}")
    time.sleep(pm.SETTLE_AFTER_S if settle_s is None else settle_s)


def move_timed(arm, model, qs, what, speed, state, impedance=None, max_scale=None, settle_s=None):
    """move_joints through qs[1:], timed like the approach (pose_lengths: no joint, and no turn of the hand, faster
    than `speed` / ROT_LENGTH), not by the tool's travel alone: near the wrist singularity a straight line swings J5
    and J7 a long way for little tool travel. `impedance`: move_joints' impedance dict (None: position control).
    Refused if it fails. `settle_s`: as run_insertion_plan's."""
    if max_scale is not None:
        plan = straight_plan(model, qs)
        run_insertion_plan(arm, model, plan, speed, max_scale, what, gains=impedance, settle_s=settle_s)
        return
    ok = arm.move_joints(
        qs[1:],
        cart_lengths=pm.pose_lengths(model, qs),
        speed_scale=speed / rammp_arm.CART_SPEED,
        **({} if impedance is None else {"impedance": impedance}),
    )
    if not ok:
        raise pm.Refused(f"STOPPED, {state}: {what} did not complete ({arm.last_error})")
    time.sleep(pm.SETTLE_AFTER_S if settle_s is None else settle_s)


def close_on_brim(arm, log):
    """Close the gripper (grab_container's force) and check it: the fingers stopped, closed past CLOSED_MIN and not
    sufficiently. Fully closed readings do not reject the grasp. Returns its position."""
    arm.gripper(GRIP_CLOSE, timeout_s=GRIP_WAIT_S, force=GRIP_FORCE, speed=GRIP_SPEED)  # blocks: fingers stopped
    pos = float(arm.gripper_state().position)
    time.sleep(STILL_CHECK_S)
    pos2 = float(arm.gripper_state().position)
    log(f"gripper closed to {pos2:.3f} (1.0 = fully closed; does not establish grasp success)")
    if abs(pos2 - pos) > STILL_TOL:
        raise pm.Refused(f"STOPPED in the oven: the fingers are still moving ({pos:.3f} -> {pos2:.3f}) -- not lifting")
    if pos2 < CLOSED_MIN:
        raise pm.Refused(f"STOPPED in the oven: the gripper only closed to {pos2:.3f} -- not lifting")
    return pos2


def run_take_out(arm, model, q0, cand, legs, cfg, ctx, log):
    """The planned take-out on the arm: position control, except the last `impedance_in` of the line in, in the
    driver's joint impedance (cfg take_gains; a short stop at the switch). The arm leaves impedance (exit_impedance:
    the position setpoint on the current joints) before the gripper closes, whatever happened; the close, the raise
    and the retract are in position control."""
    c = cfg
    pm.ready(arm)
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    off = float(np.max(np.abs(pm.wrap_deg(q_now - q0))))
    if off > pm.START_TOL_DEG:
        raise pm.Refused(f"the arm is {off:.1f} deg from where the plan starts (max {pm.START_TOL_DEG:g}): re-plan")

    ctx.progress("gripper", 0.15)
    asked = c["grip_open"]

    def measured(pos, keys, where):
        # the paths were checked at the asked opening; the gripper may have stopped more open (set_gripper's
        # OPEN_EXTRA): the planned ones checked again at the opening it reports, and every later check uses it
        if "grip_measured" not in c:
            return
        c["grip_measured"](pos)
        try:
            for key in keys:
                if key in legs:
                    check_local(c, f"{key}, gripper at {pos:.2f}", legs[key])
        except pm.Refused as error:
            raise pm.Refused(
                f"STOPPED {where}: the gripper stopped at {pos:.2f} for {asked:.2f} asked, and the planned reach in "
                f"fails its clearance check there ({error}); if it stops more open than asked, raise cavity_grip_open"
            ) from error

    # The gripper opens while the arm approaches (about 1.7 s that the arm used to wait at the view), if the
    # approach clears with the fingers as wide as they can be on the way: where they are now, or the most the
    # gripper may stop past the opening asked. Its opening is measured at the pre-grasp, before the line in.
    widest = max(0.0, min(float(arm.gripper_state().position), asked - OPEN_EXTRA))
    on_the_way = True
    if "grip_measured" in c:
        c["grip_measured"](widest)
        try:
            check_local(c, f"approach, gripper at {widest:.2f}", legs["approach"])
        except pm.Refused as error:
            log(f"the approach does not clear with the gripper at {widest:.2f} ({error}): opening it first")
            on_the_way = False
    ctx.checkpoint()
    if not on_the_way:
        c.get("before_command", lambda: None)()
        pos = set_gripper(arm, asked, log, "opened for the brim")
        measured(pos, ("approach", "line", "lift", "out"), "before the approach")

    # Execute the exact collision-checked samples, preserving cuRobo's timing and velocities.
    ctx.checkpoint()
    ctx.progress("approach", 0.2)
    log("-> cuRobo approach to pre-grasp (position control, stops at pre-grasp)")
    if on_the_way:
        c.get("before_command", lambda: None)()
    # c["during_approach"]: work for the arm model while the approach runs (nothing else uses it then: PyBullet is not
    # thread-safe), done before anything after the approach does
    with ThreadPoolExecutor(1) as pool:
        side = pool.submit(c["during_approach"]) if "during_approach" in c else None
        result = arm.execute_joint_trajectory(
            rammp_arm.JOINTS,
            zip(legs["approach_t"], legs["approach"], legs["approach_qd"], strict=True),
            speed_scale=c["take_approach_speed_scale"],
            # Stream with the accepted arm goal and wait for the fingers to stop. A clearance threshold alone
            # can already be satisfied at the initial aperture (e.g. fully open when asking for 0.50).
            gripper=asked if on_the_way else None,
        )
        if side is not None:
            side.result()
    if result.error_code != pm.SUCCESSFUL:
        raise pm.Refused(f"STOPPED before insertion: cuRobo approach failed ({result.error_string})")
    if on_the_way:
        ctx.checkpoint()
        pos = gripper_at(arm, asked, log, "opened for the brim", where="at the pre-grasp")
        measured(pos, ("line", "lift", "out"), "at the pre-grasp")
    insertion_aperture = pos

    # The lines in, the lift and the withdrawal were planned and checked from the approach's last joints: they run
    # as they are when the arm stopped there. Otherwise re-seed from the measured endpoint rather than bridging
    # into a path from assumed joints.
    ctx.checkpoint()
    as_planned = "insertion_plans" in legs and stopped_at(
        arm, np.asarray(legs["insertion_plans"][0].q[0]), "line in", log
    )
    if as_planned:
        insertion = legs
    else:
        q_pre = np.asarray(arm.raw_joints(), dtype=float)
        insertion = plan_from_pregrasp(model, q_pre, cand, c, arm=arm)
    save_back_out = c.get("save_back_out")
    if c.get("stop_after_first_insertion", False):
        ctx.checkpoint()
        if save_back_out is not None:
            save_back_out(insertion["insertion_plans"][0].q, insertion_aperture)
        ctx.progress("reach", 0.4)
        run_insertion_plan(
            arm,
            model,
            insertion["insertion_plans"][0],
            c["insert_speed"],
            c["take_approach_speed_scale"],
            "position insertion",
        )
        log("STOPPED as requested: first position insertion complete; gripper open, no impedance insertion")
        ctx.progress("first_insertion_complete", 1.0)
        return {
            "executed": True,
            "stopped_at": "first_insertion",
            "gripper_open": True,
            "joints": np.asarray(arm.raw_joints(), dtype=float).tolist(),
        }

    if not as_planned:
        # Refuse before insertion if the new local lift endpoint has no valid exit.
        ctx.checkpoint()
        withdrawal = _withdrawal_goal(model, insertion["lift"][0], cand)
        plan_withdrawal(arm, model, insertion["lift"][-1], withdrawal, c)
    line = [np.asarray(q, dtype=float) for q in insertion["line"]]
    position_plan, *impedance_plan = insertion["insertion_plans"]  # impedance_in 0: the one line, to the grasp
    if save_back_out is not None:
        save_back_out(line, insertion_aperture)
    ctx.progress("reach", 0.4)
    log(
        f"-> straight line in to {c['impedance_in'] * 100:.0f} cm short of the grasp (position control)"
        if impedance_plan
        else "-> straight line in to the grasp (position control)"
    )
    run_insertion_plan(  # no wait after it: the impedance line in starts from the plan's joints, not measured ones
        arm, model, position_plan, c["insert_speed"], c["take_approach_speed_scale"], "position insertion", settle_s=0.0
    )

    if c.get("stop_after_first_insertion", False):
        log("STOPPED as requested: first position insertion complete; gripper open, no impedance insertion")
        ctx.progress("first_insertion_complete", 1.0)
        return {
            "executed": True,
            "stopped_at": "first_insertion",
            "gripper_open": True,
            "joints": np.asarray(arm.raw_joints(), dtype=float).tolist(),
        }

    if not impedance_plan:
        stopped_at(arm, line[-1], "close", log)  # waits for the arm at the line's end
    else:
        # 2b. joint impedance for the last `impedance_in` of the line in only (cfg take_gains); it ends before the
        # close. The goal itself switches the arm into impedance, with no hold first: at the driver's stiffest gains
        # the switch moved no joint more than 0.24 deg (gen_1_5, 2026-12-07), inside the line's slow first half second
        ctx.checkpoint()
        gains = c["take_gains"]
        try:
            ctx.progress("reach", 0.5)
            log(
                f"-> line in the last {c['impedance_in'] * 100:.0f} cm (impedance, kq "
                f"{gains['kq'][0]:g}/{gains['kq'][4]:g}, {c['impedance_speed'] * 100:.0f} cm/s peak)"
            )
            run_insertion_plan(
                arm,
                model,
                impedance_plan[0],
                c["impedance_speed"],
                c["take_approach_speed_scale"],
                "impedance insertion",
                gains=gains,
                settle_s=0.0,  # exit_impedance waits until the arm is still
            )
        finally:
            in_position = pm.exit_impedance(arm, log)  # position control before anything else, whatever happened
        if not in_position:
            raise pm.Refused(
                "STOPPED in the oven, gripper open: the arm did not return to position control -- not closing"
            )
    q_in = np.asarray(arm.raw_joints(), dtype=float)
    d, turn = pm.end_pose_error(model, q_in, cand["target"], cand["heading"])
    log(f"at the grasp: {d * 100:.1f} cm, {turn:.1f} deg from it")
    if d > (IMP_END_TOL if impedance_plan else pm.END_TOL):
        raise pm.Refused(f"STOPPED in the oven, gripper open: {d * 100:.1f} cm off the grasp -- not closing")

    # 3. close on the brim, 4. raise, 5. the level retract: position control
    ctx.checkpoint()
    ctx.progress("close", 0.6)

    def way_out(q):
        lift = _plan_lift(model, q, c, cand["target"])
        check_local(c, "measured-start lift", lift)
        # Account for impedance tracking error before committing to the lift.
        ctx.checkpoint()
        withdrawal = _withdrawal_goal(model, q, cand)
        return lift, withdrawal, plan_withdrawal(arm, model, lift[-1], withdrawal, c)

    # The way out is planned from here while the fingers close (the arm holds q_in in position control and the close
    # uses no sim), checked with the fingers at the reach in's opening and closed: either side of where they stop.
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(way_out, q_in)
        try:
            pos = close_on_brim(arm, log)
        except Exception:
            if save_back_out is not None:
                try:
                    save_back_out(
                        line,
                        insertion_aperture,
                        before_close=q_in,
                        after_close=np.asarray(arm.raw_joints(), dtype=float),
                        closure=float(arm.gripper_state().position),
                    )
                except Exception as error:
                    log(f"Could not measure stopped close for recovery: {error}; operator assistance required")
            raise
    if save_back_out is not None:
        save_back_out(
            line,
            insertion_aperture,
            before_close=q_in,
            after_close=np.asarray(arm.raw_joints(), dtype=float),
            closure=pos,
        )
    try:
        planned = ahead.result()
    except pm.Refused as error:
        log(f"the way out planned during the close was refused ({error}): planning it again with the fingers closed")
        planned = None
    if "grip_measured" in c:
        c["grip_measured"](pos)
    ctx.checkpoint()
    ctx.progress("lift", 0.7)
    log("-> lift from measured grasp (position control)")
    q = np.asarray(arm.raw_joints(), dtype=float)
    try:
        if planned is None or not stopped_at(arm, planned[0][0], "lift", log):
            planned = way_out(q)
        lift, withdrawal, route = planned
    except pm.Refused:
        if save_back_out is not None:
            ctx.checkpoint()
            save_back_out(line, insertion_aperture, before_close=q_in, after_close=q, closure=pos)
        raise
    ctx.checkpoint()
    if save_back_out is not None:
        save_back_out()
    if "before_lift" in c:  # e.g. the carry home asked from the withdrawal's end while the arm lifts and withdraws
        # where the arm will stand: the end joints continued from the measured ones along the lift and withdrawal, as
        # move_joints unwraps its knots (the continuous joints as the arm will report them, not wrapped)
        c["before_lift"](rammp_arm._unwrap_from(arm.raw_joints(), [*lift, *route["out"]])[-1])
    move_timed(
        arm,
        model,
        lift,
        "the raise",
        c.get("take_lift_speed", LIFT_SPEED),
        "holding the container in the oven",
        max_scale=c.get("motion_speed_scale"),
        settle_s=0.0,  # execute_withdrawal waits for the arm at the lift's end
    )
    ctx.checkpoint()
    ctx.progress("retract", 0.85)
    exit_plan = execute_withdrawal(arm, model, withdrawal, c, ctx, log, route)
    T = model.fk(np.asarray(arm.raw_joints(), dtype=float))
    log(f"Done: holding the container outside the oven, tool at {np.round(T[:3, 3], 3).tolist()}")
    return {
        "executed": True,
        "gripper": pos,
        "exit_collision_checked": "collision_check" in c,
        "held_container_collision_checked": False,
        "exit_speed_scale": exit_plan["out_speed_scale"],
        "exit_target": exit_plan["out_target"].tolist(),
        "pullback_target": exit_plan["pullback"]["out_target"].tolist(),
    }


RETURN_LIMIT_MARGIN = 0.15  # rad inside the wrist's joint limits (the planner keeps 0.1)


def near_home(model, q, shape):
    """Where a level carry can end near `shape` (seven joints, e.g. the driver's home preset): the arm in shape's
    joints 1-4 and the wrist turned so the hand keeps the tilt it has at q. A level hold keeps the hand's tilt, so
    a pose with another tilt (home's own) cannot be its goal; this one can. Of the wrists that give the tilt, the
    one whose hand points most nearly where shape's does. Seven joints, or None when no wrist within its limits
    gives the tilt."""
    from scipy.optimize import least_squares

    shape = np.asarray(shape, dtype=float)
    up = model.fk(np.asarray(q, dtype=float))[2, :3]  # the vertical seen from the hand: its tilt
    ahead = model.fk(shape)[:2, 2]  # where shape's hand points, seen from above
    m = RETURN_LIMIT_MARGIN
    lo, hi = np.array([(a + m, b - m) if a < b else (-2 * np.pi, 2 * np.pi) for a, b in model.limits[4:]]).T

    def off(wrist):
        T = model.fk(np.r_[shape[:4], wrist])
        return np.r_[T[2, :3] - up, 0.01 * (T[:2, 2] - ahead)]  # the tilt, then the heading as far as it allows

    found = []
    for d5 in (0.0, np.pi / 2, -np.pi / 2, np.pi):
        for flip in (1.0, -1.0):
            seed = np.clip(shape[4:] * [1.0, flip, 1.0] + [d5, 0.0, 0.0], lo, hi)
            res = least_squares(off, seed, bounds=(lo, hi), diff_step=1e-4)  # PyBullet FK: no finer step
            if np.abs(res.fun[:3]).max() < 2e-3:
                # equal headings: the wrist that turns least from shape's
                found.append((round(res.cost, 9), float(np.abs(pm.wrap_deg(res.x - shape[4:])).sum()), res.x))
    if not found:
        return None
    return np.r_[shape[:4], min(found, key=lambda f: f[:2])[2]]


def check_local(cfg, phase, samples):
    """Optional microwave-shell gate; legacy/fridge routes retain their existing behavior."""
    if "collision_check" in cfg:
        try:
            cfg["collision_check"](phase, samples)
        except ValueError as error:
            raise pm.Refused(str(error)) from error
