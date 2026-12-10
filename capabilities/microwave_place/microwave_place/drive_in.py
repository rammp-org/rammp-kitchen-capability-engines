"""The place the driver drives in: no camera, no model of the microwave.

  get_ready   cuRobo takes the held container out to drive_in_joints: in front of the chair, at the height it goes into
              the microwave at. The driver drives it in and stops.
  set_down    from there, straight down until the container stands on something, and let go. The arm stays where it let
              go; the driver backs out.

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


def set_down(arm, model, cfg, execute, ctx, log):
    joints = ready_joints(cfg)
    speed, depth = float(cfg["drive_in_lower_speed"]), float(cfg["drive_in_lower_m"])
    if not 0.0 < speed <= LOWER_MAX_MPS:
        raise pm.Refused(f"drive_in_lower_speed must be in (0, {LOWER_MAX_MPS:g}] m/s -- nothing moved")
    if not 0.0 < depth <= LOWER_MAX_M:
        raise pm.Refused(f"drive_in_lower_m must be in (0, {LOWER_MAX_M:g}] m -- nothing moved")
    pm.ready(arm)
    q = np.asarray(arm.raw_joints(), dtype=float)
    off = off_deg(q, joints)
    if off > READY_TOL_DEG:
        raise pm.Refused(
            f"the arm is {off:.0f} deg from the microwave ready pose: press Get Ready for Microwave, drive the "
            "container into the microwave, then place -- nothing moved"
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
            return _let_go(arm, ctx, log, z)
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
    ctx.progress("open", 0.0, pausable=False)
    pm.open_to(arm, pm.Recorder(), log, pm.RELEASE_OPEN, ctx.checkpoint)
    if not ctx.write_world_state(gripper={"holding": None}):
        log("the world state's gripper.holding could not be cleared")
    log("Done: container placed, the hand where it let go")
    return {"executed": True, "tool_z": round(z, 3)}
