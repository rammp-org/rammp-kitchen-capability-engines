"""Find the fixture-A dock using stationary camera looks and differential-drive twists."""

import math
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from itertools import accumulate

import numpy as np
import yaml
from capability_engine import BaseError, StateTimeout
from capability_engine.sim import SimModelError

from fridge_hook._door import timing
from fridge_hook._door.common import Refused

from . import arrival, base_drive
from .door_sweep import DoorSweep
from .parked_arm import ParkedArm

# H and inward normal relative to arm_mount at the WS11-E floor mark.
TARGET_HANDLE = np.array([0.825, -0.235])
TARGET_YAW = math.radians(-14)
POSITION_TOLERANCE = 0.025
YAW_TOLERANCE = math.radians(2)
MAX_YAW_TRAVEL = math.radians(180)
MAX_YAW_SPEED = 0.12
MAX_TIME = 75.0
MAX_LOOKS = 4
LINEAR_SETTLED = 0.005
ANGULAR_SETTLED = 0.01
TRANSLATION_TOL = 0.008
TURN_TOL = math.radians(0.7)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def correction(handle, normal, axle_to_mount, target_handle=TARGET_HANDLE, target_yaw=TARGET_YAW):
    """Return desired axle displacement and yaw in the current chair frame."""
    yaw = wrap(math.atan2(-normal[1], -normal[0]) - target_yaw)
    axle = np.asarray(axle_to_mount)
    return handle[:2] + axle - rotation(yaw) @ (target_handle + axle), yaw


def legs(displacement, yaw, *, other_direction=False):
    """Shortest initial turn, signed straight travel, and terminal turn."""
    advance = float(np.linalg.norm(displacement))
    if advance <= POSITION_TOLERANCE / 2:
        return ((0.0, yaw),)
    heading = math.atan2(displacement[1], displacement[0])
    reverse = wrap(heading + math.pi)
    prefer_reverse = abs(reverse) + abs(wrap(yaw - reverse)) < abs(heading) + abs(wrap(yaw - heading))
    if prefer_reverse != other_direction:
        heading, advance = reverse, -advance
    return ((0.0, heading), (advance, 0.0), (0.0, wrap(yaw - heading)))


def route_options(delta, yaw):
    yield legs(delta, yaw)
    if np.linalg.norm(delta) <= POSITION_TOLERANCE / 2:
        return
    yield legs(delta, yaw, other_direction=True)
    # A short retreat can swing the footrest and parked arm clear before turning.
    for retreat in (0.08, 0.15):
        remaining = delta + np.array([retreat, 0])
        for other_direction in (False, True):
            yield ((-retreat, 0.0), *legs(remaining, yaw, other_direction=other_direction))


@timing.timed("route_selection")
def checked_route(delta, yaw, remaining_d, remaining_yaw, geom, guard, *, detour=False, max_leg=math.inf):
    blocked = None
    for route in guided_routes(delta, yaw, detour=detour):
        travel = sum(abs(d) + TRANSLATION_TOL for d, _ in route if abs(d) > TRANSLATION_TOL)
        turning = sum(abs(a) + TURN_TOL for _, a in route if abs(a) > TURN_TOL)
        if travel > remaining_d or turning > remaining_yaw or any(abs(d) > max_leg for d, _ in route):
            continue
        try:
            with timing.span("route_guard"):
                guard(geom, route)
        except Refused as error:
            blocked = blocked or error
        else:
            return route, travel, turning
    if blocked is not None:
        raise blocked
    raise Refused("Docking correction exceeds the remaining distance or heading budget. Repark the chair.")


def relative_axle(start, end, odom_to_axle):
    """Convert odometric base_link poses to displacement of the axle about which MIB turns."""
    yaw = wrap(end[2] - start[2])
    d = rotation(-start[2]) @ (np.asarray(end[:2]) - start[:2])
    return d + (rotation(yaw) - np.eye(2)) @ odom_to_axle, yaw


def _sample(base):
    odom = base.odometry()
    twist = odom.twist.twist
    pose = base_drive._pose(odom)
    if not np.isfinite([*pose, twist.linear.x, twist.angular.z]).all():
        raise BaseError("Nonfinite docking odometry")
    return pose, abs(twist.linear.x), abs(twist.angular.z)


@timing.timed("base_leg")
def _drive_leg(base, arm, ctx, distance, angle, speed, yaw_speed, odom_to_axle, deadline, clock, sleep, step=None):
    turning = angle != 0.0
    goal = angle if turning else distance
    tolerance = TURN_TOL if turning else TRANSLATION_TOL
    if abs(goal) <= tolerance:
        return
    start, v, w = _sample(base)
    if v > LINEAR_SETTLED or w > ANGULAR_SETTLED:
        raise BaseError("The wheelchair was moving at the start of a docking segment")
    sign = math.copysign(1, goal)
    top_speed = yaw_speed if turning else speed
    deadline = min(deadline, clock() + abs(goal) / top_speed + 5.0)

    def sample():
        if ctx.paused():
            raise BaseError("Docking paused during a move")
        if arm.control_status().estopped:
            raise BaseError("Arm e-stop during docking")
        if clock() >= deadline:
            raise BaseError("Docking exceeded its motion deadline")
        pose, v, w = _sample(base)
        d, yaw = relative_axle(start, pose, odom_to_axle)
        progress = sign * (yaw if turning else d[0])
        if (
            (turning and np.linalg.norm(d) > 0.02)
            or (not turning and (abs(d[1]) > 0.02 or abs(yaw) > math.radians(2)))
            or progress < -tolerance
            or progress > abs(goal) + tolerance
        ):
            raise BaseError("Wheelchair departed the checked docking segment")
        return progress, v, w

    sent_at = clock()
    try:
        while True:
            progress, _, _ = sample()
            now = clock()
            if now - sent_at > 0.25:
                raise BaseError("Docking twist refresh was delayed")
            sent_at = now
            remaining = abs(goal) - progress
            if remaining <= tolerance / 2:
                break
            command = sign * min(top_speed, max(top_speed / 4, 2 * remaining))
            vx, wz = (0.0, command) if turning else (command, 0.0)
            if step is not None:
                step()
            base.send_twist(vx, wz)
            sleep(base_drive.PERIOD_S)
    finally:
        base.stop()
    until = clock() + base_drive.SETTLE_S
    while True:
        if step is None:
            ctx.checkpoint()
        progress, v, w = sample()
        if clock() >= until and v <= LINEAR_SETTLED and w <= ANGULAR_SETTLED:
            break
        base.stop()
        if step is not None:
            step()
        sleep(base_drive.PERIOD_S)
    if abs(progress - abs(goal)) > tolerance:
        raise BaseError("Wheelchair settled outside the checked segment endpoint")


@timing.timed("stationary_look")
def stationary_look(base, arm, look, odom_to_axle, *, mode_entered):
    before, v, w = _sample(base)
    if v > LINEAR_SETTLED or w > ANGULAR_SETTLED:
        raise BaseError("The wheelchair must be stopped for a docking look")
    if arm.control_status().estopped:
        raise BaseError("Arm e-stop before docking look")

    def verify_stationary():
        after, v, w = _sample(base)
        delta, turn = relative_axle(before, after, odom_to_axle)
        if v > LINEAR_SETTLED or w > ANGULAR_SETTLED or np.linalg.norm(delta) > 0.01 or abs(turn) > TURN_TOL:
            raise BaseError("The wheelchair moved during a docking look")
        if arm.control_status().estopped:
            raise BaseError("Arm e-stop during docking look")

    try:
        try:
            measured = look()
        except Refused:
            verify_stationary()
            raise
        verify_stationary()
        return measured
    finally:
        if mode_entered:
            base.stop()


@timing.timed("wrist_confirmation")
def confirm_wrist(base, arm, scene, look, odom_to_axle, *, mode_entered):
    """Read a stationary wrist pose and check its agreement with the scene dock."""
    wrist = stationary_look(base, arm, look, odom_to_axle, mode_entered=mode_entered)
    scene_geom, wrist_geom = scene[0], wrist[0]
    if np.linalg.norm(scene_geom["h_raw"] - wrist_geom["h_raw"]) > 0.03 or np.dot(
        scene_geom["n"], wrist_geom["n"]
    ) < np.cos(np.radians(3)):
        raise Refused("Scene and wrist disagree at the dock. Check the fridge pose before opening.")
    return wrist


@timing.timed("dock")
def dock(
    base,
    arm,
    ctx,
    look,
    guard,
    *,
    speed,
    cfg,
    axle_to_mount,
    odom_to_axle,
    on_motion,
    on_route=None,
    confirm=None,
    arrival_check=None,
    arrival_relook=None,
    target_handle=TARGET_HANDLE,
    target_yaw=TARGET_YAW,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Return the last camera observation and number of corrections executed."""
    deadline = clock() + MAX_TIME
    remaining_d = base_drive.MAX_DISTANCE_M
    linear_limit = cfg.get("docking_max_linear_speed", 0.05)
    yaw_speed = cfg.get("docking_max_yaw_speed", MAX_YAW_SPEED)
    if not 0 < linear_limit <= 0.15 or not 0 < yaw_speed <= 0.30:
        raise Refused("Docking speed limits must be in (0, 0.15] m/s and (0, 0.30] rad/s")
    if not math.isfinite(speed) or not speed > 0:
        raise Refused("Docking requires a positive drive speed")
    speed = min(linear_limit, speed, cfg["base_max_speed"])
    remaining_yaw = MAX_YAW_TRAVEL
    entered = False
    ready = None

    @timing.timed("ready_arm_park")
    def park_ready():
        nonlocal ready
        parked_at, _, _ = _sample(base)

        def stationary():
            pose, v, w = _sample(base)
            shift, turn = relative_axle(parked_at, pose, odom_to_axle)
            if (
                v > LINEAR_SETTLED
                or w > ANGULAR_SETTLED
                or np.linalg.norm(shift) > TRANSLATION_TOL
                or abs(turn) > TURN_TOL
            ):
                raise BaseError("Wheelchair moved while parking the arm")

        ready.park(ctx, clock, sleep, stationary)
        ready = None

    def observe():
        return stationary_look(base, arm, look, odom_to_axle, mode_entered=entered)

    back = 0.0
    if arrival_check is not None:
        ctx.checkpoint()
        parked = np.asarray(arm.joint_states().position, float)
        with timing.span("arrival_depth_guard"):
            back = stationary_look(base, arm, arrival_check, odom_to_axle, mode_entered=False)
        if back:
            if not math.isfinite(back) or not 0 < back <= min(arrival.MAX_REVERSE_M, base_drive.MAX_DISTANCE_M):
                raise Refused(arrival.REPARK)

            def hold_arm():
                joints = np.asarray(arm.joint_states().position, float)
                if not np.isfinite(joints).all() or np.max(np.abs(joints - parked)) > math.radians(0.5):
                    raise BaseError("The arm moved during arrival recovery")

            hold_arm()
            on_motion()
            base.request_mode("autonomous", profile=cfg["base_profile"])
            entered = True
            _drive_leg(base, arm, ctx, -back, 0.0, speed, yaw_speed, odom_to_axle, deadline, clock, sleep, hold_arm)
            hold_arm()
            # Recovery is separately capped. Allow at most 25 cm of additional
            # checked correction travel for this one recovered arrival.
            remaining_d += 0.25

    for index in range(MAX_LOOKS):
        ctx.checkpoint()
        try:
            geom, q = observe()
        except Refused:
            if index == 0 and back and arrival_relook is not None:
                geom, q = stationary_look(base, arm, arrival_relook, odom_to_axle, mode_entered=entered)
            elif ready is not None:
                park_ready()
                geom, q = observe()
            else:
                raise
        if clock() >= deadline:
            raise Refused("Docking timed out waiting for a stationary camera observation")
        handle, normal = geom["h_raw"], geom["n"]
        if not np.isfinite([*handle, *normal]).all() or np.linalg.norm(normal[:2]) < 0.9:
            raise Refused("Docking requires a measured fixture heading and finite handle position")
        delta, yaw = correction(handle, normal, axle_to_mount, target_handle, target_yaw)
        if np.linalg.norm(handle[:2] - target_handle) <= POSITION_TOLERANCE and abs(yaw) <= YAW_TOLERANCE:
            if confirm is None:
                return (geom, q), index
            try:
                return confirm((geom, q)), index
            except Refused:
                if ready is None:
                    raise
                park_ready()
                return confirm((geom, q)), index
        if index == MAX_LOOKS - 1:
            break
        if ready is not None:
            park_ready()
            q = np.asarray(arm.joint_states().position, float)
        try:
            route, distance, rotation_travel = checked_route(
                delta,
                yaw,
                remaining_d,
                remaining_yaw,
                geom,
                guard,
                detour=arrival_check is not None,
                max_leg=base_drive.MAX_DISTANCE_M,
            )
        except Refused as error:
            if arrival_check is None:
                raise
            raise Refused(f"{error} {arrival.REPARK}") from error
        if not entered:
            on_motion()
            base.request_mode("autonomous", profile=cfg["base_profile"])
            entered = True
        # Ignore the same negligible legs the driver would skip when identifying the terminal leg.
        route = tuple((d, a) for d, a in route if abs(d) > TRANSLATION_TOL or abs(a) > TURN_TOL)
        route_start = _sample(base)[0]
        prepare = None if on_route is None else on_route(geom, q, delta, yaw, axle_to_mount, route)
        for leg_index, (d, a) in enumerate(route):
            # Only check pause while stopped. Motor commands contain their own cancel check.
            ctx.checkpoint()
            if clock() >= deadline:
                raise BaseError("Docking exceeded its motion deadline")
            if prepare is not None and leg_index == len(route) - 1:
                candidate = prepare()
                if candidate is not None:
                    expected_xy, expected_yaw = candidate.route_at
                    actual_xy, actual_yaw = relative_axle(route_start, _sample(base)[0], odom_to_axle)
                    if (
                        np.linalg.norm(actual_xy - expected_xy) <= 0.02
                        and abs(wrap(actual_yaw - expected_yaw)) <= TURN_TOL
                    ):
                        ready = candidate
            with (
                timing.span("ready_arm_base_overlap") if ready is not None else nullcontext(),
                ready.follow(clock) if ready is not None else nullcontext() as step,
            ):
                _drive_leg(base, arm, ctx, d, a, speed, yaw_speed, odom_to_axle, deadline, clock, sleep, step)
        remaining_d -= distance
        remaining_yaw -= rotation_travel
    hint = arrival.REPARK if arrival_check is not None else "Repark the chair."
    raise Refused(f"Docking did not converge within three corrections. {hint}")


GUIDED_STEP_M = 0.10
GUIDED_TURN = math.radians(15)
GUIDED_LOOK_HEADING = math.radians(28)
GUIDED_POSITION_MARGIN = 0.025
GUIDED_YAW_MARGIN = math.radians(4)
GUIDED_SETTLE_S = 1.0
GUIDED_MAX_TIME = 150.0
GUIDED_MAX_STEPS = 24


def guidance_text(distance, turn):
    if distance:
        movement = f"Drive {'forward' if distance > 0 else 'back'} about {round(abs(distance) * 100)} cm"
    else:
        movement = f"Turn {'left' if turn > 0 else 'right'} about {round(math.degrees(abs(turn)))}°"
    return f"{movement}, then stop. Keep the route clear. Wait here while I check again."


def guided_routes(delta, yaw, *, detour=False):
    yield from route_options(delta, yaw)
    if detour:
        # Turn to the target heading farther out, then approach the dock
        # straight so the arm and footrest do not sweep across its front.
        forward = rotation(yaw)[:, 0]
        for advance in (0.12, 0.20):
            for reverse in (False, True):
                yield (*legs(delta - advance * forward, yaw, other_direction=reverse), (advance, 0.0))
        for retreat in (0.22, 0.30):
            remaining = delta + np.array([retreat, 0])
            for reverse in (False, True):
                yield ((-retreat, 0.0), *legs(remaining, yaw, other_direction=reverse))
        # Resolve the translation along the initial and final headings.
        # Backing before turning keeps the parked arm clear on close arrivals.
        forward = rotation(yaw)[:, 0]
        if abs(forward[1]) > 0.1:
            advance = delta[1] / forward[1]
            retreat = delta[0] - advance * forward[0]
            if retreat < -TRANSLATION_TOL:
                yield ((retreat, 0.0), (0.0, yaw), (advance, 0.0))
    # A shallow diagonal followed by a straight correction can make a
    # lateral move without turning the handle out of the cameras.
    along, across = rotation(-yaw) @ delta
    if abs(across) <= TRANSLATION_TOL:
        return
    first_direction = 1 if along > 0 else -1
    for direction in (first_direction, -first_direction):
        diagonal = math.copysign(GUIDED_LOOK_HEADING, across * direction)
        travel = across / math.sin(diagonal)
        return_straight = along - travel * math.cos(diagonal)
        yield (
            (0.0, wrap(yaw + diagonal)),
            (travel, 0.0),
            (0.0, -diagonal),
            (return_straight, 0.0),
        )


@timing.timed("guided_route_selection")
def guided_step(delta, yaw, geom, guard):
    """Ask for only one short segment, with an allowance for human overshoot."""

    def view_excursion(route):
        # Prefer a retreat for a near-sideways correction. Facing far away
        # from the dock can put the handle outside both cameras at a re-look.
        headings = accumulate((turn for _, turn in route), initial=-yaw)
        return max(0.0, max(abs(wrap(angle)) for angle in headings) - GUIDED_LOOK_HEADING)

    blocked = None
    for route in sorted(guided_routes(delta, yaw), key=view_excursion):
        for distance, turn in route:
            if abs(distance) > TRANSLATION_TOL or abs(turn) > TURN_TOL:
                break
        else:
            continue
        distance = math.copysign(min(abs(distance), GUIDED_STEP_M), distance) if distance else 0.0
        turn = math.copysign(min(abs(turn), GUIDED_TURN), turn) if turn else 0.0
        far_distance = distance + math.copysign(GUIDED_POSITION_MARGIN, distance) if distance else 0.0
        far_turn = turn + math.copysign(GUIDED_YAW_MARGIN, turn) if turn else 0.0
        try:
            with timing.span("route_guard"):
                guard(geom, ((far_distance, far_turn),))
        except Refused as error:
            blocked = blocked or error
        else:
            return distance, turn
    raise Refused("No checked small wheelchair move is available. Stop and repark the chair.") from blocked


@timing.timed("user_drive_wait")
def _await_guided_step(base, arm, ctx, start, step, odom_to_axle, deadline, clock, sleep, on_tick=None):
    distance, turn = step
    stopped_since = None
    while clock() < deadline:
        ctx.checkpoint()
        if arm.control_status().estopped:
            raise BaseError("Arm e-stop during guided docking")
        pose, v, w = _sample(base)
        if on_tick is not None:
            on_tick(pose)
        (x, y), yaw = relative_axle(start, pose, odom_to_axle)
        if distance:
            progress = math.copysign(1, distance) * x
            target, margin = abs(distance), GUIDED_POSITION_MARGIN
            departed = abs(y) > margin or abs(yaw) > GUIDED_YAW_MARGIN
        else:
            progress = math.copysign(1, turn) * yaw
            target, margin = abs(turn), GUIDED_YAW_MARGIN
            departed = math.hypot(x, y) > GUIDED_POSITION_MARGIN
        if departed or not -margin <= progress <= target + margin:
            raise Refused("Stop the wheelchair. It moved outside the checked step.")
        moved = progress >= target * 0.5
        if moved and v <= LINEAR_SETTLED and w <= ANGULAR_SETTLED:
            stopped_since = clock() if stopped_since is None else stopped_since
            if clock() - stopped_since >= GUIDED_SETTLE_S:
                return
        else:
            stopped_since = None
        sleep(base_drive.PERIOD_S)
    raise Refused("Stop the wheelchair. Guided docking timed out.")


def carry(handle, normal, moved, turn, axle_to_mount):
    """A handle (arm_mount x, y, z) and door normal measured before the chair's axle moved `moved` (m, in the chair's
    frame then) and turned `turn` (rad): where they are in the chair's frame now."""
    axle = np.asarray(axle_to_mount, float)[:2]
    back = rotation(-turn)
    xy = back @ (np.asarray(handle[:2], float) + axle - np.asarray(moved, float)) - axle
    n = np.r_[back @ np.asarray(normal[:2], float), float(normal[2])]
    return np.r_[xy, float(handle[2])], n


@timing.timed("guided_dock")
def guide(
    base,
    arm,
    ctx,
    look,
    guard,
    *,
    axle_to_mount,
    odom_to_axle,
    show,
    coarse=False,
    target_handle=TARGET_HANDLE,
    target_yaw=TARGET_YAW,
    estimate=None,
    geometry=None,
    ready=None,
    on_wait=None,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Guide a manual driver between bounded steps. Each step starts from a fresh look; or, with `geometry` (handle,
    normal -> detect()'s geometry dict), from the last look carried along by the chair's odometry, a look only when
    that says the chair is parked: the look that ends the guidance is then the only one where it is parked, and the
    open plans from it. `estimate`: () -> (geom, q) or None, the handle before any look (the orchestrator's detection
    of the fridge). `ready`: (handle, normal) -> bool, the parked test, or None for no verdict (then, as without
    `ready`: within POSITION_TOLERANCE and YAW_TOLERANCE of the target). `on_wait`: (handle, normal) -> None, called
    while the driver drives (the camera overlay). Returns ((geom, q) of the last look, number of steps)."""
    deadline = clock() + GUIDED_MAX_TIME
    current = estimate() if estimate is not None and geometry is not None else None  # (geom, q), from no look
    for count in range(GUIDED_MAX_STEPS + 1):
        ctx.checkpoint()
        looked = current is None
        geom, q = stationary_look(base, arm, look, odom_to_axle, mode_entered=False) if looked else current
        handle, normal = geom["h_raw"], geom["n"]
        if not np.isfinite([*handle, *normal]).all() or np.linalg.norm(normal[:2]) < 0.9:
            raise Refused("Guidance requires a measured fixture heading and finite handle position")
        delta, yaw = correction(handle, normal, axle_to_mount, target_handle, target_yaw)
        verdict = None if coarse or ready is None else ready(handle, normal)
        if coarse:
            parked = np.linalg.norm(delta) <= 0.08 and abs(yaw) <= math.radians(6)
        elif verdict is not None:
            parked = bool(verdict)
        else:
            parked = np.linalg.norm(handle[:2] - target_handle) <= POSITION_TOLERANCE and abs(yaw) <= YAW_TOLERANCE
        if clock() >= deadline or (count == GUIDED_MAX_STEPS and not parked):
            break
        if parked and looked:
            return (geom, q), count
        if parked:  # the estimate says parked: look to be sure (and to plan from)
            current = None
            continue
        step = guided_step(delta, yaw, geom, guard)
        start, v, w = _sample(base)
        if v > LINEAR_SETTLED or w > ANGULAR_SETTLED:
            raise Refused("Stop the wheelchair before continuing guided docking.")
        show(*step)
        tick = None
        if on_wait is not None:

            def tick(pose, handle=handle, normal=normal, start=start):
                on_wait(*carry(handle, normal, *relative_axle(start, pose, odom_to_axle), axle_to_mount))

        _await_guided_step(
            base, arm, ctx, start, step, odom_to_axle, min(deadline, clock() + 18), clock, sleep, on_tick=tick
        )
        current = None
        if geometry is not None:
            end, _, _ = _sample(base)
            moved, turn = relative_axle(start, end, odom_to_axle)
            try:
                current = (geometry(*carry(handle, normal, moved, turn, axle_to_mount)), q)
            except Refused:
                current = None  # the carried handle gives no door model: look
    raise Refused("Stop the wheelchair. Guided docking did not converge.")


# Drive-wheel midpoint and floor from the Gen1.5 generated platform/floor layers.
AXLE_TO_MOUNT = (0.11595, 0.284325, 0.50190)
# The moving Nov 16 bag's base_link odometry turns about its own origin, at the axle.
ODOM_TO_AXLE = (0.0, 0.0)


ROUTE_SAMPLE_M = 0.01
ROUTE_SAMPLE_RAD = math.radians(2)


def route_samples(route):
    """Sample the axle trajectory including segment joins and both endpoints."""
    axle, heading = np.zeros(2), 0.0
    yield axle, heading
    for distance, turn in route:
        steps = max(1, math.ceil(abs(distance) / ROUTE_SAMPLE_M), math.ceil(abs(turn) / ROUTE_SAMPLE_RAD))
        delta = rotation(heading) @ np.array([distance, 0.0])
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            yield axle + fraction * delta, heading + fraction * turn
        axle, heading = axle + delta, heading + turn


def check_route(
    model, boxes, padding, route, axle_to_mount, *, door_angle=0.0, tracking_margin=0.08, appliance_padding=None
):
    """Sweep the moving chair boxes against the fitted, stationary appliance."""
    if not boxes:
        raise Refused("Docking requires the measured chair and occupant layers")
    mount = np.asarray(axle_to_mount)
    swept = []
    for axle, heading in route_samples(route):
        transform = rotation(heading)
        for box in boxes:
            xy = axle - mount + transform @ (np.asarray(box["position"][:2]) + mount)
            swept.append(
                {
                    **box,
                    "position": [*xy, box["position"][2]],
                    "rpy_deg": [
                        *box.get("rpy_deg", (0, 0, 0))[:2],
                        box.get("rpy_deg", (0, 0, 0))[2] + math.degrees(heading),
                    ],
                }
            )
    # Allow for between-sample travel, pose fit, tracking error and axle calibration.
    obstacle = DoorSweep(
        model,
        swept,
        door_angle,
        door_angle,
        padding + tracking_margin,
        appliance=True,
        appliance_padding=appliance_padding,
    ).obstacle()
    if obstacle is not None:
        raise Refused(f"Docking route blocked by {obstacle}. Repark the chair.")


def check_raw_route(model, chair, arm_boxes, padding, route, axle_to_mount):
    """Keep occupant padding and account for planar tracking error at the parked arm."""
    check_route(model, chair, padding, route, axle_to_mount)
    # The arm envelopes are measured against the physical appliance. Apply
    # planner padding and the tracking allowance once to each separation.
    check_route(model, arm_boxes, padding, route, axle_to_mount, tracking_margin=0.035, appliance_padding=0.0)


# WS11-H corrected-axle trace maxima: 6.01 mm and 1.24°. WS11-X's H-model
# runs reach 1.26°. Round up and add the controller's 20 mm / 2° departure
# allowances plus one command delay at X's 0.15 m/s and 0.30 rad/s.
ARM_TRACK_XY = 0.034
ARM_TRACK_YAW = math.radians(4.0)
# Full repeated-look spreads from G2 and V's Nov 16 real-frame replays.
FIT_XY = 0.020
FIT_Z = 0.052
FIT_YAW_DEG = 10.1
FIT_YAW_STEPS = 12


def _sphere_box_hit(positions, radii, half, centre, frame):
    local = (positions - centre) @ frame.T
    gap = np.maximum(np.abs(local) - half, 0)
    return np.any(np.sum(gap**2, axis=-1) <= radii**2)


def check_sphere_route(model, spheres, route, axle_to_mount):
    """Sweep parked collision spheres against the fitted door, handle, body and support."""
    spheres = np.asarray(spheres, float)
    mount = np.asarray(axle_to_mount, float)
    route = tuple(route)
    if (
        spheres.ndim != 2
        or spheres.shape[1] != 4
        or not len(spheres)
        or not np.isfinite(spheres).all()
        or np.any(spheres[:, 3] <= 0)
        or mount.shape != (2,)
        or not np.isfinite(mount).all()
        or not np.isfinite(route).all()
    ):
        raise ValueError("invalid parked arm sweep geometry")

    # route_samples uses <=10 mm and <=2° steps. Inflate by the maximum
    # travel to the nearest sample and by the tracking envelope at each sphere.
    axle_centres = spheres[:, :2] + mount
    reach = np.linalg.norm(axle_centres, axis=1)
    clearance = (
        spheres[:, 3] + ARM_TRACK_XY + FIT_XY + ROUTE_SAMPLE_M / 2 + reach * (ARM_TRACK_YAW + ROUTE_SAMPLE_RAD / 2)
    )
    samples = list(route_samples(route))
    swept = np.broadcast_to(spheres[:, :3], (len(samples), len(spheres), 3)).copy()
    for sample, (axle, heading) in zip(swept, samples, strict=True):
        sample[:, :2] = axle + axle_centres @ rotation(heading).T - mount

    boxes = model.full(0.0)
    half, centres, axes = DoorSweep._boxes(boxes)
    pivot = np.asarray(model.door["closed_handle"], float)[:2]
    if pivot.shape != (2,) or not np.isfinite(pivot).all():
        raise ValueError("invalid fitted fridge pivot")

    # The cabinet has a measured floor and height. Other parts can move
    # with the fitted Z. Move the arm through each inverse fit perturbation.
    fit_step = (np.linalg.norm(centres[:, :2] - pivot, axis=1) + np.linalg.norm(half[:, :2], axis=1)) * math.radians(
        FIT_YAW_DEG / FIT_YAW_STEPS
    )
    for dims, box in zip(half, boxes, strict=True):
        if box["name"] != model.prefix + "support_cabinet":
            dims[2] += FIT_Z
    for yaw in np.linspace(-FIT_YAW_DEG, FIT_YAW_DEG, FIT_YAW_STEPS + 1):
        posed = swept.copy()
        posed[..., :2] = (swept[..., :2] - pivot) @ rotation(math.radians(yaw)) + pivot
        for box, dims, centre, frame, uncertainty in zip(boxes, half, centres, axes, fit_step, strict=True):
            if _sphere_box_hit(posed, clearance + uncertainty, dims, centre, frame):
                raise Refused(f"Docking route blocked by parked arm near {box['name']}. Repark the chair.")


class ParkedRouteGuard:
    """Use deployed collision spheres when available, with the previous guard as a fail-safe."""

    def __init__(self, planner_config, robot_description, fk, mount, raw_arrival, warn):
        self.planner_config = planner_config
        self.robot_description = robot_description
        self.fk = fk
        self.mount = mount
        self.raw_arrival = raw_arrival
        self.warn = warn
        self.arm = None
        self.unavailable = False

    def check(self, model, q, chair, padding, route):
        if not self.unavailable:
            try:
                if self.arm is None:
                    self.arm = ParkedArm(self.planner_config, self.robot_description())
                spheres = self.arm.spheres(q)
                # The arm and chair share a rigid frame during the route.
                # Check their relative clearance once with the layer padding.
                if chair:
                    half, centres, axes = DoorSweep._boxes(chair)
                    for box, dims, centre, frame in zip(chair, half, centres, axes, strict=True):
                        if _sphere_box_hit(spheres[:, :3], spheres[:, 3], dims + padding, centre, frame):
                            raise Refused(f"Docking route blocked by parked arm near {box['name']}. Repark the chair.")
                check_sphere_route(model, spheres, route, self.mount)
            except (
                StateTimeout,
                SimModelError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ET.ParseError,
                yaml.YAMLError,
            ) as error:
                self.warn(f"Parked-arm spheres unavailable. Using the legacy guard. {error}")
                self.unavailable = True
            else:
                check_route(model, chair, padding, route, self.mount)
                return

        if self.raw_arrival:
            check_raw_route(model, chair, arrival.arm_envelopes(self.fk, q), padding, route, self.mount)
            return
        points = np.vstack((np.zeros(3), self.fk.joint_points(q)))
        links = [
            dict(name=f"arm link {index}", position=(a + b) / 2, dims=np.abs(b - a) + 0.16)
            for index, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True))
        ]
        check_route(model, [*chair, *links], padding, route, self.mount)
