"""The pick the driver lines up: no camera, no model of the microwave.

  pick_ready   the gripper opens (grip_open), then cuRobo takes the arm to manual_pick_joints: the open hand out in
               front of the chair, at the height of the container's brim in the microwave. The driver drives the chair
               until the brim is between the fingers, and stops.
  pick_close   from there, the gripper closes on the brim (take_out.close_on_brim: grab_container's force), then the
               hand rises manual_pick_lift_m turning nose-up manual_pick_lift_pitch_deg on the way, as the cavity
               take-out's lift does (take_out._plan_lift: the far side of the container comes up off the turntable
               with the brim). The arm stays there, holding it; the driver backs out.
  pick_stow    once the driver has backed out: the take-out's own level carry to near home (the node's _return_home,
               take_return_joints), the container held as it is, ready to put on the table.

Nothing is seen: pick_close closes only at the ready pose (the driver moved the chair, not the arm), and lifts only
a gripper that stopped closed past take_out.CLOSED_MIN.
"""

import numpy as np

from . import place_motion as pm
from . import take_out

READY_TOL_DEG = 4.0  # pick_close: every joint this close to the ready pose
THERE_TOL_DEG = 2.0  # pick_ready: there
LIFT_MAX_M = 0.05  # the microwave's cavity is ~19 cm tall: more is refused


def ready_joints(cfg):
    """manual_pick_joints, or Refused."""
    try:
        joints = np.asarray(cfg["manual_pick_joints"], dtype=float)
    except (TypeError, ValueError):
        joints = np.zeros(0)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise pm.Refused("manual_pick_joints must be seven joint angles in radians -- nothing moved")
    return joints


def off_deg(q, joints):
    return float(np.max(np.abs(pm.wrap_deg(np.asarray(q, dtype=float) - joints))))


def pick_ready(arm, cfg, execute, ctx, log):
    """Open the gripper, then cuRobo to manual_pick_joints. Refused (nothing moved) before the move; "STOPPED ..."
    after it started."""
    joints = ready_joints(cfg)
    pm.ready(arm)
    off = off_deg(arm.raw_joints(), joints)
    if not execute:
        return {"executed": False, "off_deg": round(off, 1)}
    ctx.progress("reach", 0.0, pausable=False)
    take_out.set_gripper(arm, float(cfg["grip_open"]), log, "opened for the pick")
    ctx.checkpoint()
    if off > THERE_TOL_DEG:
        speed = float(cfg["manual_pick_speed_scale"])
        if not arm.go_to_joint_config(joints, "microwave pick pose", speed_scale=speed):
            raise pm.Refused(f"STOPPED on the way to the microwave pick pose: {arm.last_error}")
        off = off_deg(arm.raw_joints(), joints)
        if off > THERE_TOL_DEG:
            raise pm.Refused(f"STOPPED {off:.1f} deg from the microwave pick pose")
    log(f"at the microwave pick pose, {off:.1f} deg off at most, the gripper open")
    return {"executed": True, "off_deg": round(off, 1)}


def pick_close(arm, model, cfg, execute, ctx, log):
    """At the pick pose: close on the brim, then straight up manual_pick_lift_m. Refused (nothing moved) off the
    pose or with a bad lift; "STOPPED ..." once the gripper was told to close."""
    joints = ready_joints(cfg)
    lift = float(cfg["manual_pick_lift_m"])
    if not 0.0 <= lift <= LIFT_MAX_M:
        raise pm.Refused(f"manual_pick_lift_m must be 0..{LIFT_MAX_M} m, not {lift} -- nothing moved")
    pm.ready(arm)
    q = np.asarray(arm.raw_joints(), dtype=float)
    off = off_deg(q, joints)
    if off > READY_TOL_DEG:
        raise pm.Refused(
            f"the arm is {off:.0f} deg from the microwave pick pose (at most {READY_TOL_DEG:.0f}): run Pick up from "
            "microwave again -- nothing moved"
        )
    pitch = float(cfg["manual_pick_lift_pitch_deg"])
    line = take_out._plan_lift(model, q, {"take_lift": lift, "lift_pitch_deg": pitch}) if lift > 0 else None
    if not execute:
        return {"executed": False, "off_deg": round(off, 1)}
    ctx.progress("close", 0.3, pausable=False)
    pos = take_out.close_on_brim(arm, log)
    getattr(ctx, "hand_closed", lambda: None)()  # the node's ctx tells the world state the hand holds it (_HandCtx)
    ctx.checkpoint()
    if line is not None:
        ctx.progress("lift", 0.7, pausable=False)
        take_out.move_timed(arm, model, line, "the lift", take_out.LIFT_SPEED, "holding the container in the microwave")
    T = model.fk(np.asarray(arm.raw_joints(), dtype=float))
    log(
        f"holding the container, lifted {lift * 100:.1f} cm turning {pitch:+.0f} deg, tool at "
        f"{np.round(T[:3, 3], 3).tolist()}"
    )
    return {"executed": True, "gripper": round(pos, 3), "lift_m": lift, "lift_pitch_deg": pitch}
