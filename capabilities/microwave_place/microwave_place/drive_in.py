"""The place the driver drives in: no camera, no model of the microwave.

  get_ready   cuRobo takes the held container out to drive_in_joints: in front of the chair, at the height it goes into
              the microwave at. The driver drives it in and stops.
  set_down    from there, straight down until the container stands on something, and let go. Once the driver reverses
              clear on the joystick (watched read-only on /base/odom), the arm retracts to "home" automatically.

Nothing is seen, so set_down lowers from the ready pose only, at most drive_in_lower_m, and lets go only of a container
that stands: the tool's upward force rises on the way down, and is still up once the arm is still.
"""

import time

import numpy as np
from capability_engine.driver_state import ArmError
from rammp_arm import _unwrap_from

from . import place_motion as pm
from . import stream

READY_TOL_DEG = 4.0  # set_down: every joint this close to the ready pose
THERE_TOL_DEG = 2.0  # get_ready: there
LOWER_MAX_MPS = 0.03  # the container meets the turntable's glass at drive_in_lower_speed: faster is refused
LOWER_MAX_M = 0.15
TOUCH_UP_N = 3.5  # N, the upward force over what it is with the container hanging: it touches
STANDS_UP_N = 2.5  # ... and still this much over it once the arm is still: it stands (on gen_1_5, 2026-12-10: +7.6)
STILL_S, MEASURE_S = 0.2, 0.4  # s: the arm still, then its force averaged this long
TRIES = 3  # touches that turn out not to be the bottom
RAMP_S = 0.4  # s, the lowering eases in and out over this
SAMPLE_HZ = 50.0
UNDER_XY_M = 0.04  # get_ready: the hand this near under the ready pose, maybe in the microwave, comes straight up first
RISE_MPS = 0.04
RETRACT_MAX_M = 1.0  # maximum reverse clearance before auto-retract (m)
HOME_PRESET = "home"  # the driver's home preset (go_to_preset)
ODOM_WAIT_S = 2.0  # s: wait for live /base/odom after letting go before skipping auto-retract
ODOM_STALE_S = 0.5  # s: odometry older than this stops waiting (never retract without confirmed clearance)
BACK_RATE_HZ = 20.0  # Hz: reverse-odometry poll rate while waiting for clearance
OPEN_PCT, RETRACT_PCT = 0.5, 0.9  # the bar as the hand lets go, and as the arm sets off home
OPENING = 0.02  # of the gripper's travel: it has begun to open
PROGRESS_S = 5.0  # s: progress heartbeat so the orchestrator never cancels a slow back-out (120 s limit)


def ready_joints(cfg):
    """drive_in_joints, or Refused."""
    try:
        joints = np.asarray(cfg["drive_in_joints"], dtype=float)
    except (TypeError, ValueError):
        joints = np.zeros(0)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise pm.Refused("drive_in_joints must be seven joint angles in radians -- nothing moved")
    return joints


def off_deg(q, joints):
    return float(np.max(np.abs(pm.wrap_deg(np.asarray(q, dtype=float) - joints))))


def steady(model, qs, speed):
    """(t, q, qd): the tool along the joint waypoints `qs` at a steady `speed` (m/s), easing in and out over RAMP_S."""
    from scipy.interpolate import CubicSpline

    qs = np.asarray(_unwrap_from(qs[0], qs), dtype=float)
    p = np.array([model.fk(q)[:3, 3] for q in qs])
    at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    far = float(at[-1])
    ramp = min(RAMP_S, far / speed)
    T = far / speed + ramp
    t = np.linspace(0.0, T, max(3, int(np.ceil(T * SAMPLE_HZ)) + 1))

    def eased(x):  # a half-cosine's speed: half as far as the steady speed would go
        return speed * (x / 2 - ramp / (2 * np.pi) * np.sin(np.pi * x / ramp))

    d = np.where(t < ramp, eased(t), np.where(t > T - ramp, far - eased(T - t), speed * (t - ramp / 2)))
    q = CubicSpline(at, qs, axis=0)(np.clip(d, 0.0, far))
    qd = np.gradient(q, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return t, q, qd


def upward(arm):
    """The tool's vertical force (N, + up), the arm still. Refused when it isn't known."""
    time.sleep(STILL_S)
    end, seen = time.monotonic() + MEASURE_S, []
    while time.monotonic() < end:
        seen.append(float(stream.tool_state(arm)[1][2]))
        time.sleep(0.02)
    if not np.isfinite(seen).all():
        raise pm.Refused("STOPPED holding the container: the arm's force is not a number (a fault?)")
    return float(np.mean(seen))


def get_ready(arm, model, cfg, execute, ctx, log):
    joints = ready_joints(cfg)
    pm.ready(arm)
    off = off_deg(arm.raw_joints(), joints)
    if not execute:
        return {"executed": False, "off_deg": round(off, 1)}
    ctx.progress("ready", 0.0, pausable=False)
    if off > THERE_TOL_DEG:
        _rise(arm, model, joints, log)
        ctx.checkpoint()
        if not arm.go_to_joint_config(joints, "microwave ready pose", speed_scale=cfg["take_approach_speed_scale"]):
            raise pm.Refused(f"STOPPED on the way to the microwave ready pose, holding the container: {arm.last_error}")
        off = off_deg(arm.raw_joints(), joints)
        if off > THERE_TOL_DEG:
            raise pm.Refused(f"STOPPED {off:.1f} deg from the microwave ready pose, holding the container")
    log(f"at the microwave ready pose, {off:.1f} deg off at most, holding")
    return {"executed": True, "off_deg": round(off, 1)}


def _rise(arm, model, joints, log):
    """From under the ready pose (a set_down that felt no bottom), straight up to its height."""
    q = np.asarray(arm.raw_joints(), dtype=float)
    to = model.fk(joints)[:3, 3] - model.fk(q)[:3, 3]
    if np.linalg.norm(to[:2]) > UNDER_XY_M or not 0.005 < to[2] <= LOWER_MAX_M:
        return
    line = pm.plan_line(model, q, np.array([0.0, 0.0, to[2]]), "straight up")
    log(f"straight up {to[2] * 100:.1f} cm first")
    try:
        stream.stream_joints(arm, model.fk, steady(model, line, RISE_MPS), "straight up", log)
    except (stream.Abort, ArmError) as e:
        raise pm.Refused(f"STOPPED on the way straight up, holding the container: {e}") from e


def backed_out_m(anchor, pose):
    """Distance (m) the chair has reversed along its anchor heading; `anchor` and `pose` are `(x, y, yaw)`."""
    x0, y0, h0 = anchor
    x, y, _ = pose
    return -float((x - x0) * np.cos(h0) + (y - y0) * np.sin(h0))


def _fresh_pose(odom):
    """Latest `(x, y, yaw)` from `odom()` when fresh (within ODOM_STALE_S) and finite, else None."""
    if odom is None:
        return None
    sample = odom()
    if sample is None:
        return None
    x, y, yaw, recv_t = sample
    if time.monotonic() - recv_t > ODOM_STALE_S or not np.isfinite([x, y, yaw]).all():
        return None
    return (float(x), float(y), float(yaw))


def set_down(arm, model, cfg, execute, ctx, log, *, odom=None, say=None):
    joints = ready_joints(cfg)
    speed, depth = float(cfg["drive_in_lower_speed"]), float(cfg["drive_in_lower_m"])
    retract_m = float(cfg.get("drive_in_retract_m", 0.0))
    retract_timeout_s = float(cfg.get("drive_in_retract_timeout_s", 120.0))
    if not np.isfinite(speed) or not 0.0 < speed <= LOWER_MAX_MPS:
        raise pm.Refused(f"drive_in_lower_speed must be in (0, {LOWER_MAX_MPS:g}] m/s -- nothing moved")
    if not np.isfinite(depth) or not 0.0 < depth <= LOWER_MAX_M:
        raise pm.Refused(f"drive_in_lower_m must be in (0, {LOWER_MAX_M:g}] m -- nothing moved")
    if not np.isfinite(retract_m) or not 0.0 <= retract_m <= RETRACT_MAX_M:
        raise pm.Refused(f"drive_in_retract_m must be in [0, {RETRACT_MAX_M:g}] m -- nothing moved")
    if retract_m > 0.0 and (not np.isfinite(retract_timeout_s) or retract_timeout_s <= 0.0):
        raise pm.Refused("drive_in_retract_timeout_s must be positive -- nothing moved")
    pm.ready(arm)
    q = np.asarray(arm.raw_joints(), dtype=float)
    off = off_deg(q, joints)
    if off > READY_TOL_DEG:
        raise pm.Refused(
            f"the arm is {off:.0f} deg from the microwave ready pose: run Manual Place in Microwave again -- nothing "
            "moved"
        )
    top = float(model.fk(q)[2, 3])
    down = pm.plan_descent(model, q, top - depth, log=log)[1]
    if not execute:
        return {"executed": False, "lowers_cm": round((top - float(model.fk(down[-1])[2, 3])) * 100, 1)}

    ctx.progress("lower", 0.0, pausable=False)
    hanging = upward(arm)
    for _ in range(TRIES):
        ctx.checkpoint()
        try:
            stream.stream_joints(
                arm, model.fk, steady(model, down, speed), "lowering", log, touch_up=hanging + TOUCH_UP_N
            )
        except stream.Touched as e:
            log(f"touched: {e}")
        except (stream.Abort, ArmError) as e:
            raise pm.Refused(f"STOPPED holding the container: {e}") from e
        q = np.asarray(arm.raw_joints(), dtype=float)
        z, up = float(model.fk(q)[2, 3]), upward(arm) - hanging
        log(f"{(top - z) * 100:.1f} cm down, tool z {z:.3f}: {up:+.1f} N up from hanging (it stands: {STANDS_UP_N:g})")
        if up >= STANDS_UP_N:
            # Capture odometry anchor before opening so reverse motion started during open still counts.
            anchor = _fresh_pose(odom)
            result = _let_go(arm, ctx, log, z)
            if retract_m > 0.0 and odom is not None:
                result.update(
                    _auto_retract_on_reverse(arm, cfg, ctx, log, odom, anchor, retract_m, retract_timeout_s, say)
                )
            else:
                result["retracted"] = False
            return result
        left = z - (top - depth)
        if left < 0.01:
            break
        try:
            down = pm.plan_descent(model, q, z - left, log=log)[1]
        except pm.Refused as e:
            raise pm.Refused(f"STOPPED holding the container: {e}") from e
    raise pm.Refused(
        f"STOPPED holding the container, not let go: lowered {(top - z) * 100:.0f} cm without it standing on anything: "
        "is it in the microwave?"
    )


def _let_go(arm, ctx, log, z):
    ctx.progress("open", OPEN_PCT, pausable=False)
    shut = float(arm.gripper_state().position)
    try:
        pm.open_to(arm, pm.Recorder(), log, pm.RELEASE_OPEN, ctx.checkpoint)
    except (pm.Refused, ArmError):
        raise
    except Exception:  # Cancelled: the driver holds the last gripper command, so an opening under way finishes
        if float(arm.gripper_state().position) < shut - OPENING:
            ctx.write_world_state(gripper={"holding": None})
        raise
    if not ctx.write_world_state(gripper={"holding": None}):
        log("the world state's gripper.holding could not be cleared")
    log("Done: container placed, the hand where it let go")
    return {"executed": True, "tool_z": round(z, 3)}


def _remaining_cm(remaining_m, retract_m):
    """Display distance (cm) quantized to 5 cm steps (1 cm if retract_m < 5 cm) to avoid panel flicker."""
    step = 5.0 if retract_m >= 0.05 else 1.0
    return max(int(step), int(np.ceil(remaining_m * 100.0 / step)) * int(step))


def _auto_retract_on_reverse(arm, cfg, ctx, log, odom, anchor, retract_m, timeout_s, say):
    """Watch read-only /base/odom until the driver reverses `retract_m` clear, then retract the empty arm to home.
    Never commands the base and never retracts without confirmed odometry clearance."""
    if anchor is None:
        wait_end = time.monotonic() + ODOM_WAIT_S
        while anchor is None:
            ctx.checkpoint()
            anchor = _fresh_pose(odom)
            if anchor is not None or time.monotonic() >= wait_end:
                break
            time.sleep(0.02)
        if anchor is None:
            log("auto-retract skipped: no fresh /base/odom -- drive straight back, slowly")
            return {"retracted": False, "retract_skipped": "no /base/odom"}

    dt = 1.0 / BACK_RATE_HZ
    deadline = time.monotonic() + timeout_s
    last_beat = None
    last_cm = None
    last_shown = None

    def show(message):
        nonlocal last_shown
        if say is not None and message != last_shown:
            last_shown = message
            say(message)

    log(f"waiting for chair to reverse {retract_m * 100:.0f} cm before auto-retract to '{HOME_PRESET}'")
    backed = furthest = 0.0
    while True:
        ctx.checkpoint()
        pose = _fresh_pose(odom)
        if pose is None:
            log("auto-retract skipped: /base/odom stopped -- drive straight back, slowly")
            return {"retracted": False, "retract_skipped": "odometry stopped", "backed_m": round(backed, 3)}
        backed = backed_out_m(anchor, pose)
        remaining = max(0.0, retract_m - backed)
        if remaining <= 0.0:
            log(f"backed {backed * 100:.1f} cm clear of microwave; retracting arm to '{HOME_PRESET}'")
            break
        now = time.monotonic()
        if now >= deadline:
            log(f"auto-retract timed out after {timeout_s:g} s ({backed * 100:.1f} cm backed)")
            return {"retracted": False, "retract_skipped": "timeout", "backed_m": round(backed, 3)}
        cm = _remaining_cm(remaining, retract_m)
        show(f"The container is down. Drive straight back, slowly: {cm} cm to go. Then the arm goes home by itself.")
        if last_beat is None or cm != last_cm or now - last_beat >= PROGRESS_S:
            last_beat, last_cm = now, cm
            furthest = max(furthest, float(np.clip(backed / retract_m, 0.0, 1.0)))
            ctx.progress(
                "back_out",
                OPEN_PCT + (RETRACT_PCT - OPEN_PCT) * furthest,
                f"backing out: {max(0.0, backed) * 100:.0f} / {retract_m * 100:.0f} cm",
                pausable=False,
            )
        time.sleep(dt)

    ctx.checkpoint()
    ctx.progress("retract", RETRACT_PCT, f"retracting arm to '{HOME_PRESET}'", pausable=False)
    show("Clear of the microwave. The arm is going home.")
    speed = float(cfg.get("take_exit_speed_scale", cfg["take_approach_speed_scale"]))
    if not arm.go_to_preset(HOME_PRESET, speed_scale=speed):
        why = getattr(arm, "last_error", "") or f"go_to_preset '{HOME_PRESET}' failed"
        raise pm.Refused(f"STOPPED on the way home, the container placed: {why}")
    ctx.progress("retract", 1.0, f"arm retracted to '{HOME_PRESET}'", pausable=False)
    log(f"auto-retract complete: arm at '{HOME_PRESET}' after backing {backed * 100:.1f} cm")
    return {"backed_m": round(backed, 3), "retracted": True}
