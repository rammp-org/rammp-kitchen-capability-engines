"""Shelf view's Grab: the selected item grabbed by the code that grabs it elsewhere, run as a
library.

    can, cup        grab_container's grab_can (PR #142): grasp.grab(target="can",
                    route="hybrid"). cuRobo to the pre-grasp as a joint goal (the IK solution
                    nearest the arm's joints), a streamed straight push with its 12 N stop, the
                    fingers rolled for a side grip, a gentle bounded close, a streamed raise
                    straight up. Its node's "then home" is not called: the grab ends holding
                    after the raise.
    food container  microwave_grab's take-out (PR #146): take_out.grasp_pose /
                    plan_cavity_take_out / run_take_out, the fridge's shelf standing in for the
                    oven's glass as in its cavity take-out: the tool brim_height_m over the shelf,
                    the hand pitched nose-down, the fingers half closed over and under the brim,
                    the line in along the fridge's normal (position control, the last
                    impedance_in in joint impedance), the close, the take_lift raise; the longest
                    pre-grasp stand-off that plans whole. Its withdrawal is planned and checked
                    but not run (stop_after_lift): the grab ends holding after the lift.

Both end with the arm holding the item where it was lifted, in the fridge, for the joystick retreat
that follows.

Our item is not the input either PR was tuned on, so the mapping is ours (docs/shelf_view.md,
"Grab"):

    can       #142's grasp point is odom3d's box centre (the side the scene camera sees, near
              the can's front) plus CAN_DEPTH_M 0.061 along the approach and CAN_LATERAL_M
              -0.021 to its left. Our item's centre is already about on the can's axis
              (items.py: the face plus half the width behind it), so grab_can_depth_m (0.04)
              and grab_can_lateral_m (0.0) are ours, set on grasp.py's constants for the call
              as grab_container's node sets them (CAN_PARAMS). The approach is #142's 80 deg
              tilt along the fridge's normal, straight in through the opening (not #142's 45 deg
              round the brim). The raise: #142's 0.15 m, or less to stay under the shelf over it.
    container the take-out's rim point is the nearest masked depth (the brim's front edge).
              Ours: the item's face (items.py: the 10th percentile along the normal) at its
              lateral centre, grab_brim_height_m over its shelf (the item's bottom), as the
              cavity take-out puts it over the glass.

The planner's world: the fridge's carcass, cabinet and door (obstacles.py) plus the shelf under the
item and the one over it (shelf_boxes), each shelf in cuRobo's world lowered / raised by
curobo_shelf_clear_m (cuRobo's gripper spheres reach past the hull, as collision_world's sphere
compensation says). The take-out's in-fridge lines (in, lift, the planned withdrawal) are also
checked in PyBullet against the true-size boxes (collision_world .check_local_path, its own gate).
#142's push and raise are streamed: not collision-checked, the force stop is the check.

can_reach(): the "Grab ready" check (geometry only, no arm): the class has a grab, the grasp point
is at most reach_max_m from the arm's base and it (the take-out: its nearest pre-grasp, 0.15 m back)
at least reach_min_m (#142's "about 0.70 m is needed": nearer, the elbow cannot fold for a level
grasp), and there is room over it to lift it. grab_selected(): the grab. GrabRefused means nothing
moved (the user may choose again); GrabFailed, or any other failure, leaves the arm holding where it
is and the gripper as it was (their code's own contract); a cancel stops the motion in flight.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from .items import from_front
from .obstacles import _box, front_axes

CAN, TAKE_OUT = "can", "take_out"
ROUTES = {"can": CAN, "cup": CAN, "food container": TAKE_OUT}
MOVED_RAD = 0.01  # a joint further than this from where the grab started: the arm moved
CAN_TILT_DEG = 80.0  # grab_container grasp.APPROACH_TILT_DEG (the can's approach, 10 deg nose-down)
CAN_RAISE_MAX_M = 0.15  # grab_container grasp.HYBRID_RAISE_M
CAN_STANDOFF_M = 0.08  # grab_container grasp.HYBRID_STANDOFF_M: the streamed push
TAKE_OUT_MIN_STANDOFF_M = (
    0.15  # microwave_grab take_out.CAVITY_STAND_OFFS' shortest pre-grasp stand-off
)

# ROS parameter -> default (node.py's PARAMS repeats them literally: the fragment test reads that
# dict)
PARAMS = {
    "grab_mode": "grasp",
    "grab_reach_min_m": 0.70,
    "grab_reach_max_m": 1.15,
    "grab_can_depth_m": 0.04,
    "grab_can_lateral_m": 0.0,
    "grab_min_raise_m": 0.03,
    "grab_headroom_margin_m": 0.03,
    "grab_shelf_thickness_m": 0.02,
    "grab_curobo_shelf_clear_m": 0.02,
    "grab_brim_height_m": 0.059,
    "grab_brim_tol_m": 0.04,
    "grab_container_depth_m": -0.015,
    "grab_container_pitch_deg": 20.0,
    "grab_container_grip_open": 0.5,
    "grab_container_reach_in_m": 0.30,
    "grab_container_lift_m": 0.02,
    "grab_container_clear_min_m": 0.005,
}
GRAB_MODES = ("grasp", "view")


class GrabRefused(Exception):
    """The grab did not start: nothing moved. str() says why, for the user."""


class GrabFailed(Exception):
    """The grab failed after the arm moved: it holds where it is, the gripper as it was."""


def problems(cfg) -> list:
    out = []
    if cfg["grab_mode"] not in GRAB_MODES:
        out.append(f"grab_mode must be one of {GRAB_MODES}, got {cfg['grab_mode']!r}")
    if not 0.0 < cfg["grab_reach_min_m"] < cfg["grab_reach_max_m"]:
        out.append("grab_reach_min_m and grab_reach_max_m must be 0 < min < max")
    for name in (
        "grab_min_raise_m",
        "grab_shelf_thickness_m",
        "grab_brim_height_m",
        "grab_container_reach_in_m",
        "grab_container_lift_m",
    ):
        if not cfg[name] > 0.0:
            out.append(f"{name} must be > 0, got {cfg[name]}")
    for name in ("grab_headroom_margin_m", "grab_curobo_shelf_clear_m", "grab_brim_tol_m"):
        if cfg[name] < 0.0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if not 0.0 <= cfg["grab_container_grip_open"] <= 1.0:
        out.append("grab_container_grip_open must be in [0, 1]")
    if abs(cfg["grab_can_lateral_m"]) > 0.05 or not -0.05 <= cfg["grab_can_depth_m"] <= 0.10:
        out.append(
            "grab_can_depth_m must be in [-0.05, 0.10] and grab_can_lateral_m in [-0.05, 0.05] "
            "(#142's bounds)"
        )
    return out


# ------------------------------------------------------------------ geometry (pure)


def route_of(item) -> str | None:
    return ROUTES.get(item.cls)


def heading(front) -> np.ndarray:
    """The line in: level, along the fridge's normal (into it)."""
    return front_axes(front)[0]


def shelf_above(item, rows, gap_m: float):
    """The bottom (front height, m) of the nearest row over the item's, or None."""
    over = [r.bottom for r in rows if r.bottom > item.bottom + gap_m]
    return min(over) if over else None


def headroom(item, front, cfg, above=None) -> float:
    """Room (m) between the item's top and what is over it: the next row's bottom (front height
    `above`, the shelf it stands on, less its thickness) or the fridge's ceiling."""
    top = item.bottom + float(item.size[2])
    if above is not None:
        return float(above) - float(cfg["grab_shelf_thickness_m"]) - top
    return float(front["height"]) / 2.0 - float(cfg["obstacle_wall_m"]) - top


def can_point(item, front, cfg) -> np.ndarray:
    """Where #142's grab puts the tool for a can: our centre plus grab_can_depth_m along its
    approach (CAN_TILT_DEG from vertical along the fridge's normal) and grab_can_lateral_m to its
    left."""
    n, a, up = front_axes(front)
    tilt = math.radians(CAN_TILT_DEG)
    approach = math.sin(tilt) * n - math.cos(tilt) * up
    return (
        np.asarray(item.center, dtype=float)
        + float(cfg["grab_can_depth_m"]) * approach
        + float(cfg["grab_can_lateral_m"]) * a
    )


def container_point(item, front, cfg) -> np.ndarray:
    """The take-out's rim point: the item's face at its lateral centre, brim_height_m over its
    shelf."""
    return from_front(
        front, (item.depth, item.lateral, item.bottom + float(cfg["grab_brim_height_m"]))
    )


def grasp_point(item, front, cfg) -> np.ndarray | None:
    r = route_of(item)
    if r == CAN:
        return can_point(item, front, cfg)
    if r == TAKE_OUT:
        return container_point(item, front, cfg) + float(cfg["grab_container_depth_m"]) * heading(
            front
        )
    return None


def reach_distance(item, front, cfg, arm_point=(0.0, 0.0, 0.0)) -> float | None:
    """The grasp point's level distance (m) from the arm's base; None for an item with no grab."""
    p = grasp_point(item, front, cfg)
    if p is None:
        return None
    return float(np.hypot(*(p - np.asarray(arm_point, dtype=float))[:2]))


def can_raise(item, front, cfg, above=None) -> float:
    """#142's raise, cut to the room over the can."""
    return min(
        CAN_RAISE_MAX_M, headroom(item, front, cfg, above) - float(cfg["grab_headroom_margin_m"])
    )


def can_reach(item, front, cfg, above=None, arm_point=(0.0, 0.0, 0.0)):
    """(ok, why): the "Grab ready" check, geometry only. why says what is wrong, '' when ok."""
    r = route_of(item)
    if r is None:
        return False, f"no grab for a {item.cls}"
    d = reach_distance(item, front, cfg, arm_point)
    lo, hi = float(cfg["grab_reach_min_m"]), float(cfg["grab_reach_max_m"])
    if d > hi:
        return (
            False,
            f"the {item.cls} is {d:.2f} m from the arm; the grab reaches {hi:.2f} m "
            f"({d - hi:.2f} m closer)",
        )
    if (
        r == TAKE_OUT
    ):  # its pre-grasp, at least TAKE_OUT_MIN_STANDOFF_M back along the line in, is the nearer
        pre = grasp_point(item, front, cfg) - TAKE_OUT_MIN_STANDOFF_M * heading(front)
        d = float(np.hypot(*(pre - np.asarray(arm_point, dtype=float))[:2]))
    if d < lo:
        return (
            False,
            f"the {item.cls} is {d:.2f} m from the arm; the grab needs {lo:.2f} m "
            f"({lo - d:.2f} m further)",
        )
    room = headroom(item, front, cfg, above)
    if r == CAN:
        lift = can_raise(item, front, cfg, above)
        if lift < float(cfg["grab_min_raise_m"]):
            return False, f"only {room * 100:.0f} cm over the {item.cls} to lift it"
    else:
        top = item.bottom + float(item.size[2])
        brim = item.bottom + float(cfg["grab_brim_height_m"])
        if top < brim - float(cfg["grab_brim_tol_m"]):
            return False, (
                f"the {item.cls} is {item.size[2] * 100:.0f} cm tall: no brim at "
                f"{cfg['grab_brim_height_m'] * 100:.1f} cm to pinch"
            )
        if room < float(cfg["grab_container_lift_m"]) + float(cfg["grab_headroom_margin_m"]):
            return False, f"only {room * 100:.0f} cm over the {item.cls} to lift it"
    return True, ""


def shelf_boxes(item, front, cfg, above=None, clear=0.0) -> list:
    """The shelf the item stands on and the one over it (when `above` is given) as set_obstacles
    boxes across the body's inside, from its front to its back wall; `clear` (m) lowers the one
    under and raises the one over."""
    n, a, up = front_axes(front)
    o = np.asarray(front["origin"], dtype=float)
    wall, depth = float(cfg["obstacle_wall_m"]), float(cfg["obstacle_body_depth_m"])
    hw, t = float(front["width"]) / 2.0 - wall, float(cfg["grab_shelf_thickness_m"])
    B = np.column_stack([n, a, up])

    def slab(name, z0, z1):
        centre = o + n * (depth - wall) / 2.0 + up * (z0 + z1) / 2.0
        return _box(name, centre, B, (depth - wall, 2.0 * hw, z1 - z0))

    out = [slab("shelf_under", item.bottom - t - clear, item.bottom - clear)]
    if above is not None:
        out.append(slab("shelf_over", float(above) - t + clear, float(above) + clear))
    return out


# ------------------------------------------------------------------ the grab (their code)


@contextmanager
def constants(module, **values):
    """Set `module`'s constants for one call and put them back, as grab_container's node sets
    grasp.py's (CAN_PARAMS)."""
    old = {k: getattr(module, k) for k in values}
    try:
        for k, v in values.items():
            setattr(module, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


class _Lifted(Exception):
    def __init__(self, route):
        super().__init__("lifted")
        self.route = route


@contextmanager
def stop_after_lift(take_out):
    """run_take_out ends at the lift: its withdrawal (execute_withdrawal) is replaced for the call
    by a stop that raises _Lifted, carrying the withdrawal it had planned and checked (not run)."""

    def stop(arm, model, pre, cfg, ctx, log, route=None):
        raise _Lifted(route)

    with constants(take_out, execute_withdrawal=stop):
        yield


def _libs():
    from grab_container import grasp
    from microwave_grab import collision_world, place_motion, take_out

    return grasp, take_out, place_motion, collision_world


def grab_selected(
    item,
    *,
    front,
    cfg,
    arm,
    ctx,
    log,
    world=None,
    execute=False,
    above=None,
    base_ok=lambda: None,
    libs=None,
) -> dict:
    """Grab `item` by its route. `world`: obstacles.PlannerWorld (None: cuRobo gets no fridge
    boxes). `above`: the next row's bottom (front height) or None (the ceiling). `execute` False:
    plan only, nothing moves. Raises GrabRefused when nothing moved, GrabFailed when their code
    refused after the arm moved (it holds there); a cancel (Cancelled) and the arm's own errors
    propagate as they are."""
    from .obstacles import fridge_boxes

    ok, why = can_reach(item, front, cfg, above)
    if not ok:
        raise GrabRefused(why)
    grasp, take_out, place_motion, collision_world = libs or _libs()
    route = route_of(item)
    clear = float(cfg["grab_curobo_shelf_clear_m"])
    if world is not None and not world.push(
        fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above, clear), "grab"
    ):
        raise GrabRefused("cuRobo did not take the fridge's and the shelves' boxes")
    base_ok()
    ctx.checkpoint()
    q_start = np.asarray(arm.raw_joints(), dtype=float)
    try:
        if route == CAN:
            out = _grab_can(item, front, cfg, arm, ctx, log, execute, above, grasp)
        else:
            out = _take_out(
                item,
                front,
                cfg,
                arm,
                ctx,
                log,
                execute,
                above,
                take_out,
                place_motion,
                collision_world,
            )
    except (grasp.Abort, place_motion.Refused, collision_world.InvalidGeometry) as e:
        if _moved(arm, q_start):
            raise GrabFailed(str(e)) from e
        raise GrabRefused(str(e)) from e
    # their own "route" (grab_container's "hybrid") kept as motion_route
    return {**out, "motion_route": out.get("route"), "route": route, "item_id": item.item_id}


def _moved(arm, q_start) -> bool:
    d = np.asarray(arm.raw_joints(), dtype=float) - q_start
    return bool(np.max(np.abs((d + math.pi) % (2.0 * math.pi) - math.pi)) > MOVED_RAD)


def _grab_can(item, front, cfg, arm, ctx, log, execute, above, grasp) -> dict:
    n = heading(front)
    yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
    lift = can_raise(item, front, cfg, above)
    pos = np.asarray(
        arm.get_state()["ee_pos"][:3], dtype=float
    )  # the view: unused by the can's hybrid route
    log(
        f"grab: {item.item_id} by grab_container's grab_can (hybrid): centre "
        f"{np.round(item.center, 3).tolist()}, "
        f"yaw {yaw:.0f} deg, raise {lift * 100:.0f} cm" + ("" if execute else " -- planned only")
    )
    with constants(
        grasp,
        CAN_DEPTH_M=float(cfg["grab_can_depth_m"]),
        CAN_LATERAL_M=float(cfg["grab_can_lateral_m"]),
        HYBRID_RAISE_M=float(lift),
    ):
        return grasp.grab(
            arm,
            None,
            None,
            bool(execute),
            log,
            ctx.progress,
            pos,
            route="hybrid",
            yaw_deg=yaw,
            container=np.asarray(item.center, dtype=float),
            checkpoint=ctx.checkpoint,
            target="can",
        )


def take_out_cfg(cfg, check=None) -> dict:
    """take_out's settings for the fridge: microwave_grab's defaults and its cavity values (the
    shelf as the glass)."""
    import rammp_arm

    c = {
        "reach_in": float(cfg["grab_container_reach_in_m"]),
        "impedance_in": 0.10,
        "grip_open": float(cfg["grab_container_grip_open"]),
        "take_approach_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
        "take_exit_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
        "motion_speed_scale": 1.0,
        "insert_speed": 0.16,
        "impedance_speed": 0.08,
        "take_gains": {
            "kq": [400.0] * 7,
            "zeta": 0.7,
            "torque_limit": [float(v) for v in rammp_arm.IMPEDANCE["torque_limit"]],
        },
        "take_lift": float(cfg["grab_container_lift_m"]),
        "take_lift_speed": 0.05,
        "straight_insertion": True,
        "stop_after_first_insertion": False,
    }
    if check is not None:
        c["collision_check"] = check
    return c


def _take_out(
    item, front, cfg, arm, ctx, log, execute, above, take_out, place_motion, collision_world
) -> dict:
    from .obstacles import fridge_boxes

    model = place_motion.Model()
    q0 = np.asarray(arm.raw_joints(), dtype=float)
    point = container_point(item, front, cfg)
    n = heading(front)
    cand = take_out.grasp_pose(
        model,
        q0,
        point,
        float(cfg["grab_container_reach_in_m"]),
        float(cfg["grab_container_depth_m"]),
        0.0,
        float(cfg["grab_container_pitch_deg"]),
        n,
    )
    boxes = fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above)
    checker = place_motion.Checker(model, boxes, within=place_motion.CHECK_WITHIN)
    try:

        def check(phase, qs):
            collision_world.check_local_path(
                checker,
                qs,
                place_motion.dense,
                place_motion.LINE_STEP_DEG,
                float(cfg["grab_container_clear_min_m"]),
                ctx.checkpoint,
                phase,
            )

        c = take_out_cfg(cfg, check)
        log(
            f"grab: {item.item_id} by microwave_grab's take-out: brim "
            f"{np.round(point, 3).tolist()}, grasp "
            f"{np.round(cand['target'], 3).tolist()}, pre-grasp {np.round(cand['pre'], 3).tolist()}"
            + ("" if execute else " -- planned only")
        )
        ctx.progress("plan", 0.0, "planning the take-out")
        # the cavity take-out's planner: the longest pre-grasp stand-off (reach_in, then 0.25 / 0.20
        # / 0.15 m) with a whole checked plan. No minimum withdrawal: the joystick backs the item
        # out, not the take-out
        cand, legs = take_out.plan_cavity_take_out(
            arm, model, q0, cand, c, 0.0, ctx.checkpoint, log
        )
        out = {
            "executed": bool(execute),
            "grasp_point": np.asarray(cand["target"]).tolist(),
            "pre_grasp": np.asarray(cand["pre"]).tolist(),
            "approach": np.asarray(cand["heading"]).tolist(),
            "approach_s": round(float(legs["approach_t"][-1]), 2),
        }
        if not execute:
            return out
        try:
            with stop_after_lift(take_out):
                take_out.run_take_out(arm, model, q0, cand, legs, c, ctx, log)
        except _Lifted as lifted:
            out["withdrawal_planned_to"] = (
                None if lifted.route is None else np.asarray(lifted.route["out_target"]).tolist()
            )
        out["lifted"] = True
        out["gripper"] = float(arm.gripper_state().position)
        log(f"grab: holding the {item.cls}, lifted {c['take_lift'] * 100:.0f} cm in the fridge")
        return out
    finally:
        checker.close()
