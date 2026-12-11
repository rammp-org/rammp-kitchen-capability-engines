"""Shelf view's Grab: the selected item grabbed by the code that grabs it elsewhere, run as a
library.

    cup             the RAMMP drinking task's handle grasp (rammp_drinking, run as a library:
                    cup_grab.py): its handle finder at the last look, its grasp poses, the
                    fingers opened in the handle's window, a short lift.
    can             grab_container's grab_can (PR #142): grasp.grab(target="can",
                    route="hybrid"). cuRobo to the pre-grasp as a joint goal (the IK solution
                    nearest the arm's joints), a streamed straight push with its 12 N stop, the
                    fingers rolled for a side grip, a gentle bounded close, a streamed raise
                    straight up. Its node's "then home" is not called: the grab ends holding
                    after the raise.
    food container  microwave_grab's take-out (PR #146): take_out.grasp_pose /
                    plan_cavity_take_out / run_take_out, the fridge's shelf standing in for the
                    oven's glass as in its cavity take-out: the tool brim_height_m over the shelf,
                    the hand pitched nose-down, the fingers half closed over and under the brim,
                    the line in along the fridge's normal (all of it in position control: #146
                    552bebc's validated impedance_in 0, the gripper set on the way to the
                    pre-grasp), the close, the take_lift raise; the longest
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
compensation says; curobo_boxes). The take-out's in-fridge lines (in, lift, the planned
withdrawal) are also checked in PyBullet against the true-size boxes (collision_world
.check_local_path, its own gate), with the fingers at the opening they reach in with and closed, as
#146's cavity take-out checks them (not fully open: open, the lower fingertip reads 5.7 mm into the
shelf at the brim). #142's push and raise are streamed: checked as predicted at true size.

start_check(): cuRobo's start-state test for the grab, on joints the arm will hold when the grab
starts: the drive-in's ride check stops the chair where it passes, so the grab's planner never
starts in collision with the world the grab gives it (twin 12-08, 336f671: the chair stopped 39 cm
in, the gripper's hull 49 mm over the shelf, and cuRobo refused the start, its gripper spheres
15 mm into the padded shelf under the can).

can_reach(): the "Grab ready" check (geometry only, no arm): the class has a grab, the grasp point
is at most reach_max_m from the arm's base and it (the take-out: its nearest pre-grasp, 0.15 m back)
at least reach_min_m (#142's "about 0.70 m is needed": nearer, the elbow cannot fold for a level
grasp), and there is room over it to lift it. grab_selected(): the grab. GrabRefused means nothing
moved (the user may choose again); GrabFailed, or any other failure, leaves the arm holding where it
is and the gripper as it was (their code's own contract); a cancel stops the motion in flight.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from .items import from_front
from .obstacles import _box, front_axes

CAN, TAKE_OUT = "can", "take_out"
CUP = "cup_handle"  # the drinking task's cup, by its handle (cup_grab.py)
ROUTES = {"can": CAN, "cup": CUP, "food container": TAKE_OUT}
MOVED_RAD = 0.01  # a joint further than this from where the grab started: the arm moved
CAN_TILT_DEG = 80.0  # grab_container grasp.APPROACH_TILT_DEG (the can's approach, 10 deg nose-down)
CAN_RAISE_FLOOR_M = 0.005  # the can's raise at least this, however little room is measured over it
CAN_RAISE_MAX_M = 0.02  # grab_raise_m's cap (Alex 12-08: "a cm or so to leave the fridge")
# the can's push is guarded (grab_stream): over grab_palm_contact_n within GUARD_LAST_M of its end
# is the palm on the can, arrived (stop, close); #142's 12 N stop is a failure only before that
GUARD_LAST_M = 0.025
# the streamed push and raise checked against the gripper's true size (pre_grasp.TRUE_SIZE: its
# meshes' hulls) with this margin; PRE_CLEAR_M is for the cuRobo-planned move only
PATH_CLEAR_M = 0.01
CAN_HEIGHT_FRAC_MAX = 0.7  # height_fracs
CAN_HEIGHT_FRAC_STEP = 0.05
CAN_HEIGHT_FIT_STEP = 0.01  # gripper_fit's grid: no IK, 1 % of the can's height a step
CAN_STANDOFF_M = 0.08  # grab_container grasp.HYBRID_STANDOFF_M: the streamed push
# The can's pre-grasp as cuRobo takes a goal (pre_grasp.py): its spheres at least PRE_CLEAR_M off
# its boxes, up to PRE_KEEP candidates per stand-off, at most PRE_PLANS cuRobo plans tried before
# the grab gives up. cuRobo's own goal test is its start test (the constraint rollout, activation
# distance 0: CUROBO_PADDING_M, 20 mm); PRE_CLEAR_M keeps 10 mm over it, so a pre-grasp is never on
# cuRobo's threshold (twin 12-08, 185af02: 60 % up, the stand-offs' spheres 27, 24, 20 mm off the
# lowered shelf; the same for every IK solution of a stand-off: the gripper's spheres, fixed on the
# tool pose, are the nearest)
PRE_CLEAR_M = 0.03
# PRE_KEEP: enough candidates that the body check (pick_pre) has a choice of elbow: twin run 27
# (229d2a3), the nearest three of 65 % all leaned half_arm_1 within 9.7-9.9 cm of the lap, the
# 4th-10th (J1 near the aim's) 11 cm off it; 10 found in 2.4 s offline, 3 in 0.9 s
PRE_KEEP = 4
PRE_PLANS = 3
# the open gripper's cuRobo spheres reach this far along the jaw axis from the tool axis
# (pre_grasp.SPHERES on gen_1_5: the finger links, 0.052 + 0.035); the fingers open across the
# fridge (#142's can roll), so a can's grasp axis must be this plus PRE_CLEAR_M from a side wall
CAN_OPEN_REACH_M = 0.087
TAKE_OUT_MIN_STANDOFF_M = (
    0.15  # microwave_grab take_out.CAVITY_STAND_OFFS' shortest pre-grasp stand-off
)

# ROS parameter -> default (node.py's PARAMS repeats them literally: the fragment test reads that
# dict)
PARAMS = {
    "grab_mode": "grasp",
    "grab_reach_min_m": 0.70,
    "grab_reach_max_m": 1.15,
    "grab_can_depth_m": 0.025,
    "grab_can_lateral_m": 0.0,
    "grab_can_direct_stream": True,
    "grab_min_raise_m": 0.01,
    "grab_raise_m": 0.01,
    "grab_palm_contact_n": 7.5,
    "grab_headroom_margin_m": 0.01,
    "grab_shelf_thickness_m": 0.02,
    "grab_curobo_shelf_clear_m": 0.02,
    "grab_brim_height_m": 0.060,
    "grab_brim_tol_m": 0.04,
    "grab_container_depth_m": -0.025,
    "grab_container_pitch_deg": 20.0,
    "grab_container_grip_open": 0.5,
    "grab_container_reach_in_m": 0.30,
    "grab_container_lift_m": 0.02,
    "grab_container_clear_min_m": 0.005,
    "grab_container_empty_grip": 0.995,
    "grab_pre_j2_max_deg": 20.0,
    "grab_ik_timeout_s": 30.0,  # its first solve after a restart took over 10 (12-09 run 23)
    "grab_refine_tol_m": 0.05,
    "grab_min_wrist_deg": 10.0,
    "grab_wrist_swing_max_deg": 30.0,
    "grab_min_elbow_deg": 20.0,
    "grab_can_height_frac": 0.6,
    "grab_cup_lift_m": 0.02,
    "grab_cup_turn_ok_deg": [-5.0, 35.0],
    "grab_cup_reach_min_m": 0.60,
    "grab_cup_reach_max_m": 1.10,
    "grab_cup_handle_above_bottom_m": 0.058,
    "grab_cup_height_m": 0.170,
    "grab_cup_scene_offset_m": [0.008, -0.011, -0.005],  # jog4, 12-09 (node.py)
    "grab_cup_look_back_m": 0.10,
    "grab_cup_as_can_extra_m": 0.01,
}
GRAB_MODES = ("grasp", "view")
# cuRobo's start-state test (MotionGen.check_start_state: the constraint rollout, activation
# distance 0; RAMMP-CuRobo planner._colliding_boxes makes the same test on the CPU): a start is
# refused when one of its spheres (pre_grasp.SPHERES, their collision_sphere_buffer included)
# reaches into a box grown by the planner's world_padding (RAMMP-CuRobo's default; gen_1_5's
# planner.yaml keeps it, its layers say padding_assumed_m 0.02). collision_activation_distance
# (0.03) is only a cost: it does not refuse a start. start_check makes this test and no stricter:
# the chair stops chair_fence.MARGIN_COLLISION_M of travel short of where it fails
CUROBO_PADDING_M = 0.02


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
    if not 0.6 < cfg["grab_container_empty_grip"] <= 1.0:
        out.append(
            "grab_container_empty_grip must be in (0.6, 1] (microwave_grab's CLOSED_MIN .. fully "
            f"closed), got {cfg['grab_container_empty_grip']}"
        )
    if not -120.0 <= cfg["grab_pre_j2_max_deg"] <= 120.0:
        out.append("grab_pre_j2_max_deg must be in [-120, 120] (J2's limit)")
    if not 0.0 <= cfg["grab_min_wrist_deg"] < 90.0 or not cfg["grab_wrist_swing_max_deg"] > 0.0:
        out.append("grab_min_wrist_deg must be in [0, 90) and grab_wrist_swing_max_deg > 0")
    if not cfg["grab_min_raise_m"] <= cfg["grab_raise_m"] <= CAN_RAISE_MAX_M:
        out.append(
            f"grab_raise_m must be in [grab_min_raise_m, {CAN_RAISE_MAX_M}], got "
            f"{cfg['grab_raise_m']}"
        )
    if not 0.0 < cfg["grab_palm_contact_n"] < 12.0:
        out.append("grab_palm_contact_n must be in (0, 12) (#142's stop is 12 N)")
    if not 0.3 <= cfg["grab_can_height_frac"] <= 0.9:
        out.append("grab_can_height_frac must be in [0.3, 0.9]")
    if not 0.0 <= cfg["grab_min_elbow_deg"] < 90.0:
        out.append("grab_min_elbow_deg must be in [0, 90)")
    if not cfg["grab_ik_timeout_s"] > 0.0 or not cfg["grab_refine_tol_m"] > 0.0:
        out.append("grab_ik_timeout_s and grab_refine_tol_m must be > 0")
    for name in ("grab_headroom_margin_m", "grab_curobo_shelf_clear_m", "grab_brim_tol_m"):
        if cfg[name] < 0.0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if not 0.0 <= cfg["grab_container_grip_open"] <= 1.0:
        out.append("grab_container_grip_open must be in [0, 1]")
    lo, hi = (float(v) for v in cfg["grab_cup_turn_ok_deg"])
    if not -60.0 <= lo <= hi <= 60.0:
        out.append("grab_cup_turn_ok_deg must be [lo, hi] within -60..60 (drinking's face sweep)")
    if not cfg["grab_raise_m"] <= cfg["grab_cup_lift_m"] <= 0.05:
        out.append(
            "grab_cup_lift_m must be in [grab_raise_m, 0.05] (the way back keeps grab_raise_m)"
        )
    if not 0.0 < cfg["grab_cup_reach_min_m"] < cfg["grab_cup_reach_max_m"]:
        out.append("grab_cup_reach_min_m and grab_cup_reach_max_m must be 0 < min < max")
    if not 0.0 < cfg["grab_cup_handle_above_bottom_m"] < cfg["grab_cup_height_m"] <= 0.5:
        out.append(
            "grab_cup_handle_above_bottom_m and grab_cup_height_m must be "
            "0 < handle < height <= 0.5"
        )
    off = cfg["grab_cup_scene_offset_m"]
    if len(off) != 3 or max(abs(float(v)) for v in off) > 0.10:
        out.append("grab_cup_scene_offset_m must be [up, left, out] (m), each within 0.10")
    if not 0.0 <= cfg["grab_cup_look_back_m"] <= 0.40:
        out.append("grab_cup_look_back_m must be in [0, 0.40]")
    if not 0.0 <= cfg["grab_cup_as_can_extra_m"] <= GRIPPER_OPEN_M - CAN_WIDTH_M:
        out.append(
            f"grab_cup_as_can_extra_m must be in [0, {GRIPPER_OPEN_M - CAN_WIDTH_M:.3f}] "
            "(the can's width plus it within the gripper's opening)"
        )
    if abs(cfg["grab_can_lateral_m"]) > 0.05 or not -0.05 <= cfg["grab_can_depth_m"] <= 0.10:
        out.append(
            "grab_can_depth_m must be in [-0.05, 0.10] and grab_can_lateral_m in [-0.05, 0.05] "
            "(#142's bounds)"
        )
    return out


# ------------------------------------------------------------------ geometry (pure)


# A plain cup (no blue handle) is grabbed as a can when it fits between the fingers as a can does
# (Alex 12-09): its width across the fridge (the fingers close across it, #142's can roll) at most
# CAN_WIDTH_M plus grab_cup_as_can_extra_m. CAN_WIDTH_M: the 12 oz can #142's grab is used on
# (6.6 cm); no width check of the can's own exists to take it from. The 2F-85 opens 8.5 cm.
CAN_WIDTH_M = 0.066
GRIPPER_OPEN_M = 0.085
# grab_cup_as_can_extra_m, set from the node's parameters at its start (set_cup_as_can_extra) so
# the label, the Grab button and the pipeline all route the same cup the same way
CUP_AS_CAN_EXTRA_M = PARAMS["grab_cup_as_can_extra_m"]


def set_cup_as_can_extra(extra_m: float) -> None:
    global CUP_AS_CAN_EXTRA_M
    CUP_AS_CAN_EXTRA_M = float(extra_m)


def cup_as_can_why(item) -> str:
    """'' when `item` is not a plain cup or fits the can's grab; else why it gets no grab."""
    if ROUTES.get(item.cls) != CUP or getattr(item, "handle", False):
        return ""
    width, most = float(item.size[1]), CAN_WIDTH_M + CUP_AS_CAN_EXTRA_M
    if width <= most:
        return ""
    return (
        f"a plain cup {width * 100:.1f} cm wide: over the can grab's {most * 100:.1f} cm "
        "(grab_cup_as_can_extra_m)"
    )


def route_of(item) -> str | None:
    """The grab `item` gets, None for none. A cup gets the handle grab only when the scan saw the
    blue handle beside it (Item.handle, handle_label.py); a plain cup gets the can's grab when it
    fits between the fingers as a can (cup_as_can_why), none when wider."""
    r = ROUTES.get(item.cls)
    if r == CUP and not getattr(item, "handle", False):
        return None if cup_as_can_why(item) else CAN
    return r


# what the user sees on an item's box: the grab it gets, not only its class (Alex 12-09: "it just
# says cup and idk if its doing blue handle pickup or cup pickup until it goes for it"), and only
# the real drinking cup (a blue handle seen beside it in the scan image: handle_label.py) says
# so; any other cup or mug is "cup"
SHOWN = {CUP: "cup: blue handle"}


def shown_name(item) -> str:
    """The box's label: "cup: blue handle" for the drinking cup, the class otherwise (a plain cup
    grabbed as a can reads "cup")."""
    return SHOWN.get(route_of(item), item.cls)


def heading(front) -> np.ndarray:
    """The line in: level, along the fridge's normal (into it)."""
    return front_axes(front)[0]


ROW_INSIDE_SLACK_M = 0.01  # a row over the item whose shelf cuts its top by more: mis-measured


def shelf_above(item, rows, gap_m: float, shelf_t: float = 0.0):
    """The bottom (front height, m) of the nearest row over the item's, or None. A row whose shelf
    (`shelf_t` thick) would pass through the item's top is skipped: the item stands there, so that
    row is mis-measured (snorlax 12-09: a row at 8.3 cm over a can's 7.1 cm top refused every
    grasp the user's guided route had reached)."""
    top = item.bottom + float(item.size[2])
    over = [
        r.bottom
        for r in rows
        if r.bottom > item.bottom + gap_m and r.bottom - shelf_t >= top - ROW_INSIDE_SLACK_M
    ]
    return min(over) if over else None


def headroom(item, front, cfg, above=None) -> float:
    """Room (m) between the item's top and what is over it: the next row's bottom (front height
    `above`, the shelf it stands on, less its thickness) or the fridge's ceiling."""
    top = item.bottom + float(item.size[2])
    if above is not None:
        return float(above) - float(cfg["grab_shelf_thickness_m"]) - top
    return float(front["height"]) / 2.0 - float(cfg["obstacle_wall_m"]) - top


BACK_WALL_MARGIN_M = 0.005  # an item's far side this close to the back wall's inner face: move it
BACK_WALL_GAP_M = 0.01  # the moved back wall's inner face this far behind the item's far side
BACK_WALL_MOVE_MAX_M = 0.08  # further than this: the item reads into the wall, refused
# a can near the back wall: its grasp pulled back (grab_can_depth_m less) until the open gripper at
# the push's end is PATH_CLEAR_M + CAN_WALL_SLACK_M off the wall's face (the slack: off the push
# check's own threshold), at most to CAN_DEPTH_MIN_M, the pads on the can's axis (59059b8: twin
# can-pick grabbed and brought home); nearer than that, refused
CAN_WALL_SLACK_M = 0.005
CAN_DEPTH_MIN_M = -0.01
# how far the gripper at true size (pre_grasp.TRUE_SIZE: its meshes' hulls) reaches past the tool
# point along the fridge's normal at the can's push end, when it can't be measured (gripper_ahead:
# no robot model); gen_1_5 measured: 30.4 mm (the open fingertips, the approach tilted 10 deg)
GRIPPER_AHEAD_M = 0.031


def gripper_ahead(grasp, arm, item, front, cfg) -> tuple:
    """(m, how): how far the gripper (pre_grasp.Gripper: its meshes' hulls, open) reaches past
    the tool point along the fridge's normal, the tool turned as #142 grasps this can; or
    GRIPPER_AHEAD_M and why not, when there is no robot model or #142 to ask."""
    try:
        _ensure_can_grasp(grasp)
        n = heading(front)
        yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
        _, _, _, R = grasp.can_targets(can_centre(item, front, cfg), yaw)
        return _gripper(arm.robot_description()).ahead(R, n), "measured at the push's end"
    except Exception as exc:  # noqa: BLE001 -- the constant stands in
        return GRIPPER_AHEAD_M, f"GRIPPER_AHEAD_M ({exc!r})"


@lru_cache(maxsize=2)
def tool_model(urdf: str):
    """#142's route_check.ToolModel of the arm (its IK and FK), built once per model (the grab
    pipeline's can warms it while the arm moves out: presolve_here's push and raise use it)."""
    from grab_container import route_check

    return route_check.ToolModel(urdf)


@lru_cache(maxsize=2)
def _gripper(urdf: str):
    from .pre_grasp import Gripper

    return Gripper(urdf, tool_model(urdf).fk)


def back_wall_fit(item, front, cfg, ahead=GRIPPER_AHEAD_M):
    """(cfg, note): the back wall in use (the model's, or the one measured at the scan:
    arm_views.apply_back_wall) can't be in front of the item: the item is there. When its inner
    face is in front of the item's back + BACK_WALL_GAP_M (its depth plus its box's depth along
    n; chair 12-08: can_1 3.3 cm past the model's wall), obstacle_body_depth_m is moved back to
    it. GrabRefused when that puts it more than BACK_WALL_MOVE_MAX_M behind the model's wall
    (back_wall_model_depth_m when the measured one is in use).

    The wall is not moved for the gripper: nothing says it is further back than that. A can's
    grasp is pulled back instead (grab_can_depth_m less, along the approach) when the gripper's
    reach at the push's end (`ahead`: gripper_ahead) is nearer the face than PATH_CLEAR_M +
    CAN_WALL_SLACK_M; GrabRefused when that takes it past CAN_DEPTH_MIN_M (twin 12-08, 185af02:
    the open fingertips at 0.327 m, the wall's face 0.328; moving the wall to reach + PATH_CLEAR_M
    put every push on the check's threshold, "10 mm (needs 10)"). note '' when nothing changed."""
    from .items import to_front

    if cfg.get("_confirm_walls"):
        return cfg, "back wall check bypassed (user confirmed)"
    depth, wall = float(cfg["obstacle_body_depth_m"]), float(cfg["obstacle_wall_m"])
    model = float(cfg.get("back_wall_model_depth_m", depth))
    inner = depth - wall
    centre_depth = float(to_front(front, np.asarray(item.center, dtype=float))[0])
    far = max(float(item.depth) + float(item.size[0]), centre_depth + 0.5 * float(item.size[0]))
    need = far + BACK_WALL_GAP_M
    which = "measured" if cfg.get("back_wall_measured_m") is not None else "model's"
    notes = []
    if need > inner:
        if need + wall - model > BACK_WALL_MOVE_MAX_M:
            raise GrabRefused(
                f"the {item.cls} reads {(far - inner) * 100:.1f} cm into the back wall (its far "
                f"side {far:.3f} m in, the wall's face {inner:.3f} m, the model's "
                f"{model - wall:.3f} m)"
            )
        notes.append(
            f"the back wall moved {(need - inner) * 100:.1f} cm back for {item.item_id}: the "
            f"{which} face {inner:.3f} m in was in front of the {item.cls}'s back {far:.3f} m; "
            f"now {need:.3f} m ({(need + wall - model) * 100:+.1f} cm from the model's)"
        )
        cfg, inner = {**cfg, "obstacle_body_depth_m": need + wall}, need
    if route_of(item) == CAN:
        reach = float(to_front(front, can_point(item, front, cfg))[0]) + float(ahead)
        keep = PATH_CLEAR_M + CAN_WALL_SLACK_M
        if reach > inner - keep:
            d0 = float(cfg["grab_can_depth_m"])
            # the grasp moves along the approach, CAN_TILT_DEG from vertical: sin of it along n
            d1 = d0 - (reach - (inner - keep)) / math.sin(math.radians(CAN_TILT_DEG))
            if d1 < CAN_DEPTH_MIN_M - 1e-9:
                raise GrabRefused(
                    f"the {item.cls} is too near the back wall for the open gripper: at the push's "
                    f"end it reaches {reach:.3f} m in, the wall's face {inner:.3f} m, and "
                    f"{keep * 1000:.0f} mm off it needs the grasp {(d0 - d1) * 100:.1f} cm back "
                    f"(grab_can_depth_m {d1:+.3f}, at least {CAN_DEPTH_MIN_M:+.3f})"
                )
            notes.append(
                f"the grasp pulled {(d0 - d1) * 100:.1f} cm back for {item.item_id} "
                f"(grab_can_depth_m {d0:+.3f} -> {d1:+.3f}): the open gripper reached "
                f"{reach:.3f} m in at the push's end, the {which} wall's face {inner:.3f} m; now "
                f"{keep * 1000:.0f} mm off it"
            )
            cfg = {**cfg, "grab_can_depth_m": d1}
    return cfg, "; ".join(notes)


def above_note(item, front, cfg, above) -> str:
    """What the room over the item was taken from, for the log."""
    cfg = {**PARAMS, **cfg}
    top = item.bottom + float(item.size[2])
    room = headroom(item, front, cfg, above)
    src = (
        f"the next row's bottom at {above:.3f} less a {cfg['grab_shelf_thickness_m'] * 100:.0f} cm "
        f"shelf"
        if above is not None
        else "the fridge's ceiling (no row over it)"
    )
    return (
        f"{item.item_id}: top {top:.3f} (front height), {room * 100:.1f} cm of room over it to "
        f"{src}; the raise is grab_raise_m {cfg['grab_raise_m'] * 100:.1f} cm, refused with less "
        f"than that plus {cfg['grab_headroom_margin_m'] * 100:.0f} cm of room"
    )


def scene_offset(item, front, cfg):
    """None, or the move (arm frame, m) of what the camera saw for a can's grab: cfg
    grab_can_scene_offset_m (in, left, up of the fridge's front). Alex floated the gripper to where
    the grasp should have been (snorlax 12-09 run 16: 2.3 cm right, 2.1 cm down); moving the grasp
    alone moved it 2.3 cm nearer the right wall in the model, which the camera saw shifted with the
    can (run 22: the finger 14 mm off it, refused). The can and the fridge's model move together."""
    off = cfg.get("grab_can_scene_offset_m")
    if route_of(item) != CAN or not off or not any(float(v) for v in off):
        return None
    n, a, up = front_axes(front)
    return float(off[0]) * n + float(off[1]) * a + float(off[2]) * up


def can_centre(item, front, cfg) -> np.ndarray:
    """The centre #142's grab is given for a can: the item's centre moved up to
    grab_can_height_frac of its height above its bottom (the shelf; Alex, 12-08: cans flex there
    but aren't too bendy). Grasping at mid-height put the open, nose-down gripper's lower edge
    into the shelf box (twin cp4: 1 cm, the grasp point 6 cm over the shelf)."""
    _, _, up = front_axes(front)
    rise = float(item.bottom) + float(cfg["grab_can_height_frac"]) * float(item.size[2])
    return np.asarray(item.center, dtype=float) + (rise - float(item.height)) * up


def gripper_fit(grasp, arm, item, front, cfg, yaw, lift, fracs, scene, log) -> list:
    """The heights the pre-grasp search tries, lowest first: from the lowest, on a
    CAN_HEIGHT_FIT_STEP grid between fracs[0] and CAN_HEIGHT_FRAC_MAX, at which the gripper, fixed
    on the tool (no IK), clears both checks the search makes on it: its true size (pre_grasp.
    TRUE_SIZE) PATH_CLEAR_M off the true boxes along the push and raise, and its cuRobo spheres
    PRE_CLEAR_M off cuRobo's boxes at one of #142's pre-grasp stand-offs; then `fracs` above it.
    The search is never run at a height whose gripper can't pass (twin 12-08, run 27 on 229d2a3:
    60 % up, every candidate's gripper spheres 29.6 mm off the lowered shelf, "needs 30"; 61 %
    clears it). All of `fracs` when none does (the search says why)."""
    try:
        from grab_container import route_check

        from .pre_grasp import SPHERE_BUFFER_M, SPHERES, Gripper

        urdf = arm.robot_description()
        fk = route_check.ToolModel(urdf).fk
        g = Gripper(urdf, fk)
        gs = Gripper(urdf, fk, buffer=SPHERE_BUFFER_M, spheres=SPHERES)
    except Exception as exc:  # noqa: BLE001 -- the search checks it all anyway
        log(f"grab: no gripper check before the pre-grasp search ({exc!r})")
        return fracs
    worst = []
    n = int(round((CAN_HEIGHT_FRAC_MAX - fracs[0]) / CAN_HEIGHT_FIT_STEP))
    grid = [round(fracs[0] + k * CAN_HEIGHT_FIT_STEP, 3) for k in range(n + 1)]
    for k, frac in enumerate(grid):
        centre = can_centre(item, front, {**cfg, "grab_can_height_frac": frac})
        _, p_grasp, _, R = grasp.can_targets(centre, yaw)
        pre = p_grasp - max(grasp.HYBRID_STANDOFFS_M) * R[:, 2]
        ps = [pre + (p_grasp - pre) * s for s in np.linspace(0.0, 1.0, 9)]
        ps.append(p_grasp + np.array([0.0, 0.0, float(lift)]))
        d, where = min((g.clearance(p, R, scene["path_boxes"]) for p in ps), key=lambda c: c[0])
        goal = max(
            (gs.clearance(p_grasp - s * R[:, 2], R, scene["goal_boxes"])
             for s in grasp.HYBRID_STANDOFFS_M),
            key=lambda c: c[0],
        )  # fmt: skip
        if d >= PATH_CLEAR_M and goal[0] >= PRE_CLEAR_M:
            if k:
                log(
                    f"grab: {'; '.join(worst[-2:])}: under the gripper's checks (its true size "
                    f"{PATH_CLEAR_M * 1000:.0f} mm on the push, its cuRobo spheres "
                    f"{PRE_CLEAR_M * 1000:.0f} mm at a pre-grasp); {frac:.0%} up clears them "
                    f"({d * 1000:.0f} mm, {goal[0] * 1000:.1f} mm)"
                )
            return [frac] + [f for f in fracs if f > frac + 1e-6]
        worst.append(
            f"{frac:.0%} up: {where} {d * 1000:.0f} mm on the push, {goal[1]} "
            f"{goal[0] * 1000:.1f} mm at the best pre-grasp"
        )
    log(f"grab: no height clears the gripper ({'; '.join(worst[::5])})")
    return fracs


def height_fracs(frac: float) -> list:
    """The heights up the can tried for its grasp, lowest first: grab_can_height_frac, then in
    CAN_HEIGHT_FRAC_STEP steps up to CAN_HEIGHT_FRAC_MAX (the twin's proven 70 %). At true size
    (pre_grasp.TRUE_SIZE) 60 % with the pads 1.5 cm past the axis keeps the gripper 45 mm off the
    shelf under twin cp4's can; cuRobo's goal check on the pre-grasp (its spheres) may still pass
    it over for a higher one."""
    out = [frac]
    while out[-1] + CAN_HEIGHT_FRAC_STEP <= CAN_HEIGHT_FRAC_MAX + 1e-9:
        out.append(round(out[-1] + CAN_HEIGHT_FRAC_STEP, 3))
    return out


def can_point(item, front, cfg) -> np.ndarray:
    """Where #142's grab puts the tool for a can: can_centre plus grab_can_depth_m along its
    approach (CAN_TILT_DEG from vertical along the fridge's normal) and grab_can_lateral_m to its
    left."""
    n, a, up = front_axes(front)
    tilt = math.radians(CAN_TILT_DEG)
    approach = math.sin(tilt) * n - math.cos(tilt) * up
    return (
        can_centre(item, front, cfg)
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
    if r == CUP:  # the fingers in its handle's window, the handle pointing left (not yet seen)
        from . import cup_grab

        return cup_grab.grasp_point(item, front, cfg)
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
    """The can's raise: grab_raise_m (Alex 12-08: a cm or so leaves the fridge; the 15 cm raise
    cut to the can's headroom put the wrist on the fridge's top panel, twin 12-08), or less when
    the room over the can (less grab_headroom_margin_m) is less: can_reach refuses that under
    grab_min_raise_m."""
    # snorlax 12-09 run 2: -0.6 cm measured over a can with room over it (the row above's bottom
    # and the shelf's thickness are guesses): never refused, at least CAN_RAISE_FLOOR_M (a can
    # slides out nearly flat)
    if cfg.get("_confirm_ceiling"):
        return min(float(cfg["grab_raise_m"]), CAN_RAISE_FLOOR_M)
    return max(
        CAN_RAISE_FLOOR_M,
        min(
            float(cfg["grab_raise_m"]),
            headroom(item, front, cfg, above) - float(cfg["grab_headroom_margin_m"]),
        ),
    )


def can_reach(item, front, cfg, above=None, arm_point=(0.0, 0.0, 0.0)):
    """(ok, why): the "Grab ready" check, geometry only. why says what is wrong, '' when ok."""
    r = route_of(item)
    if r is None:
        if ROUTES.get(item.cls) == CUP:
            return False, f"no grab for {cup_as_can_why(item)}"
        return False, f"no grab for a {item.cls}"
    d = reach_distance(item, front, cfg, arm_point)
    if r == CUP:
        return cup_reach(item, front, cfg, above, d)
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
        why = wall_room(item, front, cfg)
        if why:
            return False, why
    else:
        top = item.bottom + float(item.size[2])
        brim = item.bottom + float(cfg["grab_brim_height_m"])
        if top < brim - float(cfg["grab_brim_tol_m"]):
            return False, (
                f"the {item.cls} is {item.size[2] * 100:.0f} cm tall: no brim at "
                f"{cfg['grab_brim_height_m'] * 100:.1f} cm to pinch"
            )
        if not cfg.get("_confirm_ceiling") and room < float(cfg["grab_container_lift_m"]) + float(
            cfg["grab_headroom_margin_m"]
        ):
            return False, f"only {room * 100:.0f} cm over the {item.cls} to lift it"
    return True, ""


def cup_reach(item, front, cfg, above, d) -> tuple:
    """can_reach for the cup (cup_grab.py): its grasp point (the fingers in the window, where the
    scan's cup puts the handle) grab_cup_reach_min_m .. grab_cup_reach_max_m from the arm's base,
    the gripper beside the handle clear of the walls and the open door's bins, and room over the
    cup's straw lifted grab_cup_lift_m (cup_grab.headroom_need) under the shelf over it."""
    from . import cup_grab

    cfg = {**PARAMS, **cfg}
    lo, hi = float(cfg["grab_cup_reach_min_m"]), float(cfg["grab_cup_reach_max_m"])
    if d > hi:
        return False, (
            f"the cup is {d:.2f} m from the arm; the grab reaches {hi:.2f} m "
            f"({d - hi:.2f} m closer)"
        )
    if d < lo:
        return False, (
            f"the cup is {d:.2f} m from the arm; the grab needs {lo:.2f} m ({lo - d:.2f} m further)"
        )
    why = cup_grab.wall_room(item, front, cfg)
    if why:
        return False, why
    room = headroom(item, front, cfg, above) + float(item.size[2])  # the gap over its bottom
    need = cup_grab.headroom_need(cfg)
    if not cfg.get("_confirm_ceiling") and room < need:
        return False, (
            f"no room over the cup on this shelf: {room * 100:.0f} cm to the shelf over it, "
            f"the cup lifted needs {need * 100:.0f} cm"
        )
    return True, ""


def wall_room(item, front, cfg) -> str:
    """'' or why the open fingers don't fit between a can and the fridge's side wall: its grasp
    axis (can_point) must be CAN_OPEN_REACH_M + PRE_CLEAR_M from the wall's inside face, or
    cuRobo refuses every pre-grasp (twin cp2: 4.2 cm, right_wall 65 mm in)."""
    if cfg.get("_confirm_walls"):
        return ""
    _, a, _ = front_axes(front)
    # the can as measured, without grab_can_lateral_m: that offset corrects the camera's error,
    # which the wall measured by the same camera shares (snorlax 12-09 run 20: the 2.3 cm offset
    # alone took a can 12.5 cm from the right wall to 10.2, refused)
    p = can_point(item, front, {**cfg, "grab_can_lateral_m": 0.0})
    lateral = float((p - np.asarray(front["origin"], dtype=float)) @ a)
    inside = float(front["width"]) / 2.0 - float(cfg["obstacle_wall_m"])
    need = CAN_OPEN_REACH_M + PRE_CLEAR_M
    for side, room in (("left", inside - lateral), ("right", inside + lateral)):
        if room < need:
            return (
                f"the {item.cls} is {room * 100:.1f} cm from the fridge's {side} wall; the open "
                f"fingers need {need * 100:.1f} cm"
            )
    return ""


# names SAM 3 or a prompt may give one item class (chair 12-08: the last look of cup_2 saw "no
# cup"); the scan's own prompts map to classes by item_prompt_classes first
SYNONYMS = {
    "cup": {"cup", "mug", "coffee cup", "drink cup"},
    "can": {"can", "soda can", "drink can"},
}


def same_class(a: str, b: str) -> bool:
    a, b = str(a).strip().lower(), str(b).strip().lower()
    return a == b or any(a in names and b in names for names in SYNONYMS.values())


def match_refined(item, found, tol_m: float):
    """(the detection in `found` that is `item` again, with its item_id and class; '') or (None,
    why): the nearest of its class (or a SYNONYMS name for it), its centre within `tol_m` of the
    item's."""
    from dataclasses import replace

    same = [f for f in found if same_class(f.cls, item.cls)]
    if not same:
        seen = ", ".join(sorted({f.cls for f in found})) or "nothing"
        return None, f"no {item.cls} seen (saw {seen})"
    c = np.asarray(item.center, dtype=float)
    best = min(same, key=lambda f: float(np.linalg.norm(np.asarray(f.center) - c)))
    d = float(np.linalg.norm(np.asarray(best.center) - c))
    if d > tol_m:
        return None, (
            f"the nearest {item.cls} is {d * 100:.1f} cm from where it was expected "
            f"(grab_refine_tol_m {tol_m * 100:.0f} cm)"
        )
    return replace(best, item_id=item.item_id, cls=item.cls), ""


def shelf_boxes(item, front, cfg, above=None, clear=0.0) -> list:
    """The shelf the item stands on and the one over it (when `above` is given) as set_obstacles
    boxes across the body's inside, from its front to its back wall; `clear` (m) lowers the one
    under and raises the one over. None with cfg model_shelves False."""
    if not cfg.get("model_shelves", True):
        return []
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


FLOOR_BOX_NAMES = (
    "fridge_peering_bottom",
    "fridge_peering_cabinet_floor",
)
CEILING_BOX_NAMES = (
    "fridge_peering_top",
    "fridge_peering_cabinet_top",
    "fridge_peering_shelf_over",
    "fridge_peering_shelf_above",
)
WALL_BOX_NAMES = (
    "fridge_peering_left_wall",
    "fridge_peering_right_wall",
    "fridge_peering_back",
    "fridge_peering_door",
    "fridge_peering_cabinet_left",
    "fridge_peering_cabinet_right",
)


def clamp_floor_to_item(boxes, item, front, clear_m: float = 0.015) -> list:
    """An object detected inside the fridge sits ON a shelf/floor, never embedded inside it.
    Lower any fridge/cabinet floor slab whose top face rises above `item.bottom - clear_m` so
    fridge-model Z error never creates an impossible floor collision with the target object."""
    if item is None or front is None:
        return list(boxes)
    _, _, up = front_axes(front)
    o = np.asarray(front["origin"], dtype=float)
    floor_top_max = float(item.bottom) - float(clear_m)
    out = []
    for b in boxes:
        if b.get("name") in FLOOR_BOX_NAMES:
            pos = np.asarray(b["position"], dtype=float)
            hz = float(b["dims"][2]) / 2.0
            cz = float((pos - o) @ up)
            if cz + hz > floor_top_max:
                shift_z = (floor_top_max - hz) - cz
                new_pos = pos + shift_z * up
                b = {**b, "position": [round(float(x), 5) for x in new_pos]}
        out.append(b)
    return out


def filter_confirmed_boxes(boxes, cfg) -> list:
    """Drop ceiling or wall boxes the user explicitly confirmed safe to continue past."""
    out = list(boxes)
    if cfg.get("_confirm_ceiling"):
        out = [b for b in out if b.get("name") not in CEILING_BOX_NAMES]
    walls = cfg.get("_confirm_walls")
    if walls:
        skip = WALL_BOX_NAMES if walls is True else tuple(walls)
        out = [b for b in out if b.get("name") not in skip]
    return out


def path_boxes(item, front, cfg, above=None) -> list:
    """True-size boxes for streamed push/raise checks: floor clamped under `item.bottom` and a
    1.5 cm depth-noise margin under `shelf_under` so sitting on a shelf never false-flags."""
    from .obstacles import fridge_boxes

    boxes = fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above, 0.015)
    boxes = clamp_floor_to_item(boxes, item, front, clear_m=0.020)
    return filter_confirmed_boxes(boxes, cfg)


def curobo_boxes(item, front, cfg, above=None) -> list:
    """The boxes the grab gives cuRobo (unpadded: the planner pads them): the fridge's and the
    shelves', with the floor clamped below `item.bottom` and each shelf moved
    `grab_curobo_shelf_clear_m` away from the item."""
    from .obstacles import fridge_boxes

    clear = float(cfg["grab_curobo_shelf_clear_m"])
    boxes = fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above, clear)
    boxes = clamp_floor_to_item(boxes, item, front, clear_m=clear + 0.015)
    return filter_confirmed_boxes(boxes, cfg)


@lru_cache(maxsize=2)
def _spheres(urdf: str):
    from .pre_grasp import Spheres

    return Spheres(urdf)


def start_check(item, front, cfg, above, urdf: str, forward):
    """check(q, b) -> (m, where): how far cuRobo's spheres (pre_grasp.SPHERES, the gripper locked
    open, with their buffer) at joints q are past what its start-state test for this grab needs:
    CUROBO_PADDING_M off the grab's boxes (curobo_boxes, as grab_selected pushes them), the
    boxes moved b along `forward` toward the arm (the chair driven b). Negative:
    cuRobo would refuse the grab's first plan from q, INVALID_START_STATE_WORLD_COLLISION. The
    spheres reach well past the gripper's hull (pre_grasp.TRUE_SIZE: the base link's ring 45 mm out
    across the jaw), so this is not the true-size clearance; it is the planner's verdict."""
    from .pre_grasp import box_distance

    sph = _spheres(urdf)
    boxes = curobo_boxes(item, front, cfg, above)
    u = np.asarray(forward, dtype=float)
    need = CUROBO_PADDING_M
    held = {}

    def check(q, b):
        key = tuple(np.round(np.asarray(q, dtype=float), 9))
        if key not in held:
            held.clear()  # the ride check holds one q
            held[key] = sph.centres(q)
        c = held[key]
        best, where = math.inf, ""
        for box in boxes:
            moved = {**box, "position": (np.asarray(box["position"], float) - b * u).tolist()}
            d = box_distance(moved, c) - sph.radii
            i = int(np.argmin(d))
            if d[i] < best:
                best, where = float(d[i]), f"{sph.links[i]} vs {box['name']}"
        return best - need, (
            f"{where} {best * 1000:.0f} mm in cuRobo's spheres (the grab's start needs "
            f"{need * 1000:.0f}: world_padding)"
        )

    return check


# ------------------------------------------------------------------ the grab (their code)


# constants() holds it: the route cache's can_pre_pose and the can's warm (presolve_ahead) set
# grasp.py's constants from their own threads; interleaved, one would put back the other's
_CONSTANTS = threading.RLock()


@contextmanager
def constants(module, **values):
    """Set `module`'s constants for one call and put them back, as grab_container's node sets
    grasp.py's (CAN_PARAMS). One thread at a time (_CONSTANTS)."""
    with _CONSTANTS:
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


MISSED = "nothing between the fingers"  # in a take-out's miss (GrabFailed): the gripper reopened


@contextmanager
def miss_check(take_out, place_motion, empty_grip, grip_open, log):
    """run_take_out's close (close_on_brim) for one call, then a miss check: the gripper closed
    to `empty_grip` or more (0 open .. 1 closed) is a miss, not a grip on the brim. The gripper
    then goes back to `grip_open`, the opening it reached in with (set_gripper: what the line in
    was checked at) and the take-out stops before the lift (place_motion.Refused, with MISSED):
    the caller backs out the way it went and reports grab_failed. #146's close_on_brim takes any
    reading past its CLOSED_MIN (0.6), fully closed included (twin park sweep 7e6f540: 0.983 with
    the pads in front of the lid, logged "holding")."""
    close = take_out.close_on_brim

    def checked(arm, log_):
        pos = close(arm, log_)
        if pos < empty_grip:
            return pos
        why = (
            f"the gripper closed to {pos:.3f} (grab_container_empty_grip {empty_grip:g}): "
            f"{MISSED}, not lifting"
        )
        log(f"grab: {why}: opening it again")
        try:
            opened = take_out.set_gripper(arm, grip_open, log_, "reopened after a miss")
            why += f"; reopened to {opened:.2f}"
        except place_motion.Refused as exc:
            why += f"; reopening it failed ({exc})"
        raise place_motion.Refused(why)

    with constants(take_out, close_on_brim=checked):
        yield


# PR #142 can-grasp constants/helpers when running against dev's grab_container.grasp (which only
# defines brim grasp constants). Applied lazily by _ensure_can_grasp() and no-ops when PR #142 is
# present.
_CAN_GRASP_DEFAULTS = {
    "CAN_DEPTH_M": 0.061,
    "CAN_LATERAL_M": -0.021,
    "CAN_FINGER_ROLL_DEG": 0.0,
    "CAN_GRIP_OPEN": 0.0,
    "CAN_GRIP_CLOSE": 0.3,
    "CAN_GRIP_FORCE": 0.0,
    "CAN_GRIP_SPEED": 0.2,
}


def _can_orientation(grasp, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Side-pinch orientation along `yaw_deg` rolled `roll_deg` about the approach axis."""
    tilt_deg = float(getattr(grasp, "APPROACH_TILT_DEG", CAN_TILT_DEG))
    yaw, tilt, roll = np.radians([yaw_deg, tilt_deg, roll_deg])
    a = np.array(
        [np.sin(tilt) * np.cos(yaw), np.sin(tilt) * np.sin(yaw), -np.cos(tilt)],
        dtype=float,
    )
    a /= np.linalg.norm(a)
    up = np.array([0.0, 0.0, 1.0])
    s0 = up - np.dot(up, a) * a
    if np.linalg.norm(s0) < 1e-6:
        s0 = np.array([1.0, 0.0, 0.0])
    s0 /= np.linalg.norm(s0)
    s = np.cos(roll) * s0 + np.sin(roll) * np.cross(a, s0)
    s /= np.linalg.norm(s)
    t = np.cross(s, a)
    return np.column_stack([t, s, a])


def _ensure_can_grasp(grasp):
    """Ensure `grasp` exposes PR #142's can constants and `can_targets` (dev's grab_container.grasp
    omits them, which crashed can pre-look route caching with AttributeError). No-op if present."""
    for name, value in _CAN_GRASP_DEFAULTS.items():
        if not hasattr(grasp, name):
            setattr(grasp, name, value)
    if not hasattr(grasp, "can_targets"):

        def can_targets(centre, yaw_deg):
            R = _can_orientation(grasp, yaw_deg, float(grasp.CAN_FINGER_ROLL_DEG))
            a_h = np.array([R[0, 2], R[1, 2], 0.0]) / np.linalg.norm(R[:2, 2])
            left = np.array([-a_h[1], a_h[0], 0.0])
            p = (
                np.asarray(centre, dtype=float)
                + float(grasp.CAN_DEPTH_M) * R[:, 2]
                + float(grasp.CAN_LATERAL_M) * left
            )
            standoff = float(getattr(grasp, "STANDOFF_M", 0.10))
            raise_m = float(getattr(grasp, "RAISE_M", 0.06))
            return p - standoff * R[:, 2], p, p + np.array([0.0, 0.0, raise_m]), R

        grasp.can_targets = can_targets
    return grasp


def _libs():
    from grab_container import grasp
    from microwave_grab import collision_world, place_motion, take_out

    return _ensure_can_grasp(grasp), take_out, place_motion, collision_world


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
    presolve=None,
    look=None,
    cup_libs=None,
    held=None,
    planned=None,
) -> dict:
    """Grab `item` by its route. `world`: obstacles.PlannerWorld (None: cuRobo gets no fridge
    boxes). `above`: the next row's bottom (front height) or None (the ceiling). `execute` False:
    plan only, nothing moves. Raises GrabRefused when nothing moved, GrabFailed when their code
    refused after the arm moved (it holds there); a cancel (Cancelled) and the arm's own errors
    propagate as they are. `presolve`: the can's pre-grasp IK (presolve_pres, in its own process,
    by default with the real libraries; None with injected `libs`: theirs, in this one). `look`:
    the cup's last look for its handle (arm_views.Scanner.segment); `cup_libs`: cup_grab's
    stand-ins; `held`: the can's check right after #142 closes (grasp.grab's `held`), before its
    raise (strategies/can.py: a miss); `planned`: the take-out planned ahead (take_out_ahead),
    used when the arm stands where it was planned from, else closed and planned again."""
    item, front = _offset_scene(item, front, cfg, log)
    ok, why = can_reach(item, front, cfg, above)
    if not ok:
        raise GrabRefused(why)
    if libs is None and presolve is None:
        presolve = presolve_pres
    grasp, take_out, place_motion, collision_world = libs or _libs()
    ahead = GRIPPER_AHEAD_M
    if route_of(item) == CAN:
        ahead, how = gripper_ahead(grasp, arm, item, front, cfg)
        log(f"grab: the gripper reaches {ahead * 1000:.0f} mm past the tool point into the fridge "
            f"({how})")  # fmt: skip
    cfg, moved = back_wall_fit(item, front, cfg, ahead)
    if moved:
        log(f"grab: {moved}")
    from .obstacles import curobo_guard_boxes

    route = route_of(item)
    if world is not None and not world.push(
        curobo_boxes(item, front, cfg, above) + curobo_guard_boxes(front, cfg), "grab"
    ):
        raise GrabRefused("cuRobo did not take the fridge's and the shelves' boxes")
    base_ok()
    ctx.checkpoint()
    q_start = np.asarray(arm.raw_joints(), dtype=float)
    stream_mod = getattr(grasp, "stream", None)
    stream_abort = getattr(stream_mod, "Abort", grasp.Abort)
    try:
        if route == CUP:
            from . import cup_grab

            out = cup_grab.grab_cup(
                item, front, cfg, arm, ctx, log, execute, above, look, world=world, libs=cup_libs
            )
        elif route == CAN:
            out = _grab_can(item, front, cfg, arm, ctx, log, execute, above, grasp, presolve,
                            held=held)  # fmt: skip
        else:
            out = _take_out(item, front, cfg, arm, ctx, log, execute, above, take_out,
                            place_motion, collision_world, planned=planned)  # fmt: skip
    except (grasp.Abort, stream_abort, place_motion.Refused, collision_world.InvalidGeometry) as e:
        if _moved(arm, q_start):
            raise GrabFailed(str(e)) from e
        raise GrabRefused(str(e)) from e
    # their own "route" (grab_container's "hybrid") kept as motion_route
    return {**out, "motion_route": out.get("route"), "route": route, "item_id": item.item_id}


def _moved(arm, q_start) -> bool:
    d = np.asarray(arm.raw_joints(), dtype=float) - q_start
    return bool(np.max(np.abs((d + math.pi) % (2.0 * math.pi) - math.pi)) > MOVED_RAD)


def _predict_can_stream_segment(urdf_xml, q_start, p0, R0, p1, R1, n_steps: int = 12):
    """Predict joint path along linear tool motion (p0, R0) -> (p1, R1) in arm_mount via
    local damped-least-squares IK so MoveGuard checks body/forearm clearance before streaming."""
    from scipy.spatial.transform import Rotation

    from . import pre_grasp as pg
    from .strategies._backoff import _wrapped

    chain, T_tip = pg._cached_tool_chain(urdf_xml)
    rot_vec = (Rotation.from_matrix(R1) * Rotation.from_matrix(R0).inv()).as_rotvec()
    q = np.asarray(q_start, dtype=float).copy()
    qs = [q.copy()]
    for i in range(1, n_steps + 1):
        u = i / float(n_steps)
        T_k = np.eye(4)
        T_k[:3, :3] = (Rotation.from_rotvec(u * rot_vec) * Rotation.from_matrix(R0)).as_matrix()
        T_k[:3, 3] = (1.0 - u) * p0 + u * p1
        got, why = chain.ik(T_k, q, T_tip, q_rest=q_start, rest_gain=0.05)
        if got is None:
            raise GrabRefused(f"can stream IK failed at {u:.0%}: {why}")
        got = q + _wrapped(np.asarray(got, dtype=float) - q)
        if math.degrees(float(np.max(np.abs(got - q)))) > 25.0:
            raise GrabRefused("can stream IK jumped >25 deg in one step")
        qs.append(got)
        q = got
    return np.asarray(qs, dtype=float)


DIRECT_YAW_OFFSETS_DEG = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0)


def _fridge_wall_clearance(front, cfg, p_level, p_grasp, half_w: float = 0.055) -> float:
    """Minimum lateral clearance (m) from the fridge's inner side walls along the portion of
    p_level -> p_grasp near or inside the fridge mouth (depth > -0.05 m). Negative means a side
    wall collision; returns +inf when front is None or no sample is inside the mouth."""
    if front is None:
        return math.inf
    from .items import to_front

    width = float(front.get("width", cfg.get("fridge_width_m", 0.4477)))
    wall = float(cfg.get("obstacle_wall_m", 0.04))
    inner_half = max(0.05, 0.5 * width - wall)
    p0 = np.asarray(p_level, dtype=float)
    p1 = np.asarray(p_grasp, dtype=float)
    best = math.inf
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        d, lat, _ = to_front(front, (1.0 - u) * p0 + u * p1)
        if d > -0.05:
            best = min(best, inner_half - abs(float(lat)) - half_w)
    return best


def _min_j6_deg(*q_segs) -> float:
    """Minimum |J6| (wrist pitch, deg) across predicted segments (near 0 = wrist singularity)."""
    vals = []
    for seg in q_segs:
        if seg is not None and len(seg):
            vals.append(float(np.min(np.abs(np.asarray(seg, dtype=float)[:, 5]))))
    return math.degrees(min(vals)) if vals else 90.0


def _measure_segments(arm, q_segs) -> tuple[bool, float, str]:
    """Measure person/forearm/seat clearance across predicted joint segments via arm.guard.measure
    (remember=True so the winning path's check_path is a free cache hit)."""
    guard = getattr(arm, "guard", None)
    if guard is None or not hasattr(guard, "measure"):
        return True, math.inf, ""
    worst = math.inf
    for seg in q_segs:
        if seg is None:
            continue
        got = guard.measure(seg, remember=True)
        if not got.ok:
            return False, -1.0, str(getattr(got, "why", "guard refused"))
        for attr in ("person_m", "forearm_m", "seat_m"):
            v = getattr(got, attr, math.inf)
            if v is not None and math.isfinite(float(v)):
                worst = min(worst, float(v))
    return True, worst, ""


# Open-air level-out move before straight-in push (can, plain cup, container brim).
# At 0.09 m/s and 0.35 rad/s, Kinova's ee_twist lags the min-jerk peak by ~0.10 s: the 0.16 m
# flange-to-tool lever arm turns ~5 deg of wrist pitch/yaw lag into >=15 mm tool-tip error,
# tripping stream.py's 15 mm STOP_TRACK_M (8/8 failures on snorlax 2026-12-11). Slow the
# simultaneous drop+turn and relax ONLY the mid-path tracking stop for this open-air pre-align;
# endpoint convergence (1 mm / 0.5 deg), force stop (12 N), and push-in tracking (15 mm) stay
# unchanged.
LEVEL_STREAM_SPEED_MPS = 0.06
LEVEL_STREAM_ROT_SPEED_RADPS = 0.20
LEVEL_STOP_TRACK_M = 0.030
LEVEL_STOP_TRACK_DEG = 15.0


def level_track_overrides(stream) -> dict:
    """Mid-path tracking overrides for the open-air level-out stream (keys `stream` defines)."""
    return {
        k: v
        for k, v in (
            ("STOP_TRACK_M", LEVEL_STOP_TRACK_M),
            ("STOP_TRACK_DEG", LEVEL_STOP_TRACK_DEG),
        )
        if hasattr(stream, k)
    }


def _direct_can_stream(
    item, cfg, arm, ctx, log, execute, grasp, stream, centre, yaw, lift, held, front=None
):
    """Flip-free, jolt-free can / plain-cup grasp from the pre-look photo pose (Alex 12-10):
    1. Search approach angles (0, ±10, ±20, ±30 deg around fridge normal) for IK feasibility,
       wrist singularity avoidance (|J6| >= grab_min_wrist_deg), fridge side-wall clearance,
       and MoveGuard body/forearm clearance.
    2. Open gripper wide (CAN_GRIP_OPEN = 0.0) in free space.
    3. Stream straight down/laterally to p_level (exact grasp height, >= 12 cm standoff).
    4. Stream a straight horizontal velocity line IN to p_grasp (with palm-contact early stop).
    5. Close gripper, verify hold (held()), lift straight up `lift` m, then resume retreat."""
    from scipy.spatial.transform import Rotation

    from .move_guard import MoveRefused

    p_now, R_now_rot, _ = stream.tool_state(arm)
    p_now = np.asarray(p_now, dtype=float)
    R_now = R_now_rot.as_matrix()
    max_seg = float(getattr(stream, "MAX_PATH_M", 0.35)) - 0.01
    min_wrist_deg = float(cfg.get("grab_min_wrist_deg", 10.0))

    body = getattr(arm, "check_path", None) if execute else None
    urdf_xml = arm.robot_description() if body is not None else None
    q_start = np.asarray(arm.raw_joints(), dtype=float) if body is not None else None

    cands = []
    rejects = []
    for dyaw in DIRECT_YAW_OFFSETS_DEG:
        cand_yaw = float(yaw) + float(dyaw)
        _, p_grasp, _, R_grasp = grasp.can_targets(centre, cand_yaw)
        p_grasp = np.asarray(p_grasp, dtype=float)
        R_grasp = np.asarray(R_grasp, dtype=float)
        u_in = np.array([R_grasp[0, 2], R_grasp[1, 2], 0.0], dtype=float)
        u_in /= max(float(np.linalg.norm(u_in)), 1e-6)
        d_in = float((p_grasp - p_now) @ u_in)
        standoff = max(0.12, min(d_in, 0.28))
        p_level = p_grasp - standoff * u_in
        p_raise = p_grasp + np.array([0.0, 0.0, float(lift)], dtype=float)
        len_level = float(np.linalg.norm(p_level - p_now))
        len_push = float(np.linalg.norm(p_grasp - p_level))
        if len_level > max_seg:
            rejects.append(f"{dyaw:+.0f}°: level {len_level * 100:.0f} cm > {max_seg * 100:.0f} cm")
            continue
        if len_push > max_seg:
            rejects.append(f"{dyaw:+.0f}°: push {len_push * 100:.0f} cm > {max_seg * 100:.0f} cm")
            continue
        wall_m = _fridge_wall_clearance(front, cfg, p_level, p_grasp, half_w=0.055)
        if wall_m < -0.12:
            rejects.append(f"{dyaw:+.0f}°: fridge wall ({wall_m * 100:+.1f} cm)")
            continue
        do_level = len_level >= 0.005
        q_lvl = q_push = q_lift = None
        j6_deg = 90.0
        body_m = math.inf
        if body is not None:
            q_cur = q_start
            try:
                if do_level:
                    q_lvl = _predict_can_stream_segment(
                        urdf_xml, q_cur, p_now, R_now, p_level, R_grasp
                    )
                    q_cur = q_lvl[-1]
                q_push = _predict_can_stream_segment(
                    urdf_xml,
                    q_cur,
                    p_level if do_level else p_now,
                    R_grasp if do_level else R_now,
                    p_grasp,
                    R_grasp,
                )
                q_lift = _predict_can_stream_segment(
                    urdf_xml, q_push[-1], p_grasp, R_grasp, p_raise, R_grasp, n_steps=6
                )
            except GrabRefused as e:
                rejects.append(f"{dyaw:+.0f}°: {e}")
                continue
            j6_deg = _min_j6_deg(q_lvl, q_push, q_lift)
            ok_g, body_m, why_g = _measure_segments(arm, (q_lvl, q_push, q_lift))
            if not ok_g:
                rejects.append(f"{dyaw:+.0f}°: {why_g}")
                continue
        clear_m = min(wall_m, body_m)
        cands.append(
            {
                "dyaw": float(dyaw),
                "yaw": cand_yaw,
                "p_grasp": p_grasp,
                "p_level": p_level,
                "p_raise": p_raise,
                "R_grasp": R_grasp,
                "standoff": standoff,
                "len_level": len_level,
                "len_push": len_push,
                "do_level": do_level,
                "q_lvl": q_lvl,
                "q_push": q_push,
                "q_lift": q_lift,
                "j6_deg": j6_deg,
                "wall_m": wall_m,
                "body_m": body_m,
                "clear_m": clear_m,
            }
        )
        # Early exit: stop as soon as we find a clean, non-singular, wall-clear, MoveGuard-approved
        # angle (MoveGuard already enforces person >= 10 cm, forearm >= 4.5 cm, seat >= 1 cm).
        # Avoids spending ~7 s evaluating all 7 angles through PyBullet once a good one is found.
        if (body is None and dyaw == 0.0) or (
            body is not None and j6_deg >= min_wrist_deg and wall_m >= 0.0
        ):
            break

    if not cands:
        raise GrabRefused(
            f"no clear {item.cls} approach in 0/±10/±20/±30° ({'; '.join(rejects[:4])}): "
            "Adjust closer"
        )

    # Prefer non-singular wrist (|J6| >= min_wrist_deg), clear of fridge side walls (wall_m >= 0),
    # higher combined clearance (capped at 25 cm), healthier |J6| margin, then smaller angle.
    def _rank(c):
        return (
            c["j6_deg"] >= min_wrist_deg,
            c["wall_m"] >= 0.0,
            round(min(c["clear_m"], 0.25), 2),
            round(min(c["j6_deg"], 25.0), 0),
            -abs(c["dyaw"]),
        )

    best = max(cands, key=_rank)
    dyaw = best["dyaw"]
    p_grasp, p_level, R_grasp = best["p_grasp"], best["p_level"], best["R_grasp"]
    standoff, len_level, len_push, do_level = (
        best["standoff"],
        best["len_level"],
        best["len_push"],
        best["do_level"],
    )
    quat_grasp = Rotation.from_matrix(R_grasp).as_quat()

    rej_note = f"; rejected: {', '.join(rejects[:4])}" if rejects else ""
    log(
        f"grab: {item.item_id} direct {item.cls} stream (yaw {dyaw:+.0f}°, |J6| >= "
        f"{best['j6_deg']:.1f}°, clear {min(best['clear_m'], 0.99) * 100:.1f} cm{rej_note}): "
        f"down {len_level * 100:.1f} cm to level {np.round(p_level, 3).tolist()} "
        f"({standoff * 100:.0f} cm back), straight in {len_push * 100:.1f} cm to "
        f"{np.round(p_grasp, 3).tolist()}, raise {lift * 100:.1f} cm"
        + ("" if execute else " -- planned only")
    )
    show_target = getattr(ctx, "target", None)
    if show_target is not None:
        show_target(p_grasp, p_level, f"GRASP {item.cls} {dyaw:+.0f}deg")
    out = {
        "executed": bool(execute),
        "route": "direct_stream",
        "approach_dyaw_deg": dyaw,
        "min_j6_deg": round(best["j6_deg"], 1),
        "grasp_point": p_grasp.tolist(),
        "level_point": p_level.tolist(),
        "approach": R_grasp[:, 2].tolist(),
    }
    if not execute:
        return out

    # Grant MoveGuard stream permits on the winning candidate (cache hit from measure)
    if body is not None:
        try:
            if do_level:
                body(best["q_lvl"], f"grab: {item.cls} level (predicted joints)", "stream")
            body(best["q_push"], f"grab: {item.cls} push in (predicted joints)", "stream")
            body(best["q_lift"], f"grab: {item.cls} raise (predicted joints)", "stream")
        except MoveRefused as e:
            raise GrabRefused(str(e)) from e

    cls = str(item.cls).capitalize()
    grip_open = float(getattr(grasp, "CAN_GRIP_OPEN", 0.0))
    ctx.checkpoint()
    arm.gripper(
        grip_open,
        timeout_s=grasp.GRIP_SETTLE_S,
        force=grasp.GRIP_FORCE,
        speed=grasp.GRIP_SPEED,
    )
    if do_level:
        ctx.checkpoint()
        ctx.progress("approach", 30.0, f"{cls}: moving level with {item.cls}")
        with constants(stream, **level_track_overrides(stream)):
            out["level"] = stream.stream_move(
                arm,
                stream.FilletPath(p_now, None, p_level),
                quat_grasp,
                LEVEL_STREAM_SPEED_MPS,
                "level",
                log,
                rot_speed=LEVEL_STREAM_ROT_SPEED_RADPS,
            )
    ctx.checkpoint()
    p_cur, _, _ = stream.tool_state(arm)
    p_cur = np.asarray(p_cur, dtype=float)
    guard = {}
    guarded_move = grab_stream(stream, {}, float(cfg["grab_palm_contact_n"]), log, guard)
    ctx.progress("approach", 55.0, f"{cls}: streaming straight onto {item.cls}")
    out["push"] = guarded_move(
        arm,
        stream.FilletPath(p_cur, None, p_grasp),
        quat_grasp,
        0.055,
        "push",
        log,
        rot_speed=0.30,
    )
    if guard:
        out["push_end"] = dict(guard)
    ctx.checkpoint()
    ctx.progress("grasp", 75.0, f"{cls}: closing on {item.cls}")
    is_can = str(item.cls).lower() == "can"
    close_pos = 0.35 if is_can else grasp.GRIP_CLOSE
    close_force = float(getattr(grasp, "CAN_GRIP_FORCE", 0.0))
    close_speed = float(getattr(grasp, "CAN_GRIP_SPEED", 0.2))
    arm.gripper(
        close_pos,
        timeout_s=grasp.GRIP_SETTLE_S,
        force=close_force,
        speed=close_speed,
    )
    if held is not None:
        held()
    ctx.checkpoint()
    p_cur, _, _ = stream.tool_state(arm)
    p_cur = np.asarray(p_cur, dtype=float)
    ctx.progress("raise", 90.0, f"{cls}: lifting")
    raise_force = float(getattr(grasp, "HYBRID_RAISE_STOP_FORCE_N", 20.0))
    with constants(stream, STOP_FORCE_N=raise_force):
        out["raise"] = stream.stream_move(
            arm,
            stream.FilletPath(p_cur, None, p_cur + np.array([0.0, 0.0, float(lift)])),
            quat_grasp,
            0.06,
            "raise",
            log,
            rot_speed=0.30,
        )
    return out


def _grab_can(item, front, cfg, arm, ctx, log, execute, above, grasp, presolve=None,
              held=None) -> dict:  # fmt: skip
    _ensure_can_grasp(grasp)
    n = heading(front)
    yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
    lift = can_raise(item, front, cfg, above)
    pos = np.asarray(
        arm.get_state()["ee_pos"][:3], dtype=float
    )  # the view: unused by the can's hybrid route
    centre = can_centre(item, front, cfg)
    log(
        f"grab: the {item.cls} grasped {cfg['grab_can_height_frac']:.0%} up its "
        f"{item.size[2] * 100:.1f} cm (centre z {centre[2]:.3f}, its bottom "
        f"{item.center[2] - (item.height - item.bottom):.3f})"
    )
    # 1.66x keeps HYBRID_RAISE_SPEED_MPS (0.03) <= STREAM_MAX_MPS (0.05 m/s) so gen_1_5 does not
    # trip the 15 mm tracking stop mid-raise while holding the can.
    extra = {"STREAM_SPEED_SCALE": 1.66} if hasattr(grasp, "STREAM_SPEED_SCALE") else {}
    with constants(
        grasp,
        CAN_DEPTH_M=float(cfg["grab_can_depth_m"]),
        CAN_LATERAL_M=float(cfg["grab_can_lateral_m"]),
        HYBRID_RAISE_M=float(lift),
        PRE_J2_MAX_DEG=float(cfg["grab_pre_j2_max_deg"]),
        **extra,
    ):
        stream = getattr(grasp, "stream", None)
        if (
            cfg.get("grab_can_direct_stream", True)
            and stream is not None
            and hasattr(stream, "stream_move")
            and hasattr(stream, "tool_state")
            and hasattr(stream, "FilletPath")
            and hasattr(grasp, "can_targets")
        ):
            return _direct_can_stream(
                item,
                cfg,
                arm,
                ctx,
                log,
                execute,
                grasp,
                stream,
                centre,
                yaw,
                lift,
                held,
                front=front,
            )
        log(
            f"grab: {item.item_id} by grab_container's grab_can (hybrid): centre "
            f"{np.round(item.center, 3).tolist()}, "
            f"yaw {yaw:.0f} deg, raise {lift * 100:.0f} cm"
            + ("" if execute else " -- planned only")
        )
        swap, checked, guard = {}, None, {}
        if execute and presolve is not None:
            q_now = np.asarray(arm.raw_joints(), dtype=float)
            consts = {k: getattr(grasp, k) for k in PRE_CONSTANTS if hasattr(grasp, k)}
            scene = pre_scene(item, front, cfg, above)
            fracs = height_fracs(float(cfg["grab_can_height_frac"]))
            if getattr(presolve, "here", False):  # the arm stands at the pre-grasp: this height
                fracs = fracs[:1]
            else:
                fracs = gripper_fit(grasp, arm, item, front, cfg, yaw, lift, fracs, scene, log)
            for k, frac in enumerate(fracs):
                centre = can_centre(item, front, {**cfg, "grab_can_height_frac": frac})
                _, p_grasp, _, R = grasp.can_targets(centre, yaw)
                targets = pre_targets(grasp, p_grasp, R)
                found, dt = presolve(
                    arm.robot_description(),
                    targets,
                    q_now,
                    consts,
                    ctx.checkpoint,
                    float(cfg["grab_ik_timeout_s"]),
                    p_grasp,
                    float(lift),
                    float(cfg["grab_min_elbow_deg"]),
                    scene,
                )
                log(
                    f"grab: pre-grasp IK {frac:.0%} up the {item.cls} from the arm's joints in "
                    f"{dt:.1f} s (its own process)"
                )
                try:
                    solved = pick_pre(arm, found, targets, q_now, log)
                    break
                except GrabRefused as e:
                    if k == len(fracs) - 1:
                        raise
                    log(
                        f"grab: {frac:.0%} up the {item.cls}: {e}; trying {fracs[k + 1]:.0%} "
                        f"(the gripper's lower edge nearer the shelf than the checks allow)"
                    )
            if abs(frac - float(cfg["grab_can_height_frac"])) > 1e-6:
                log(
                    f"grab: the can grasped {frac:.0%} up (centre z {centre[2]:.3f}): "
                    f"{cfg['grab_can_height_frac']:.0%} had no clear pre-grasp and push"
                )
            swap["nearest_pre"] = solved_pre(grasp, targets, q_now, solved)
            checked, raise_ok = wrist_policy(solved, cfg, log)
            body_check_streams(arm, solved)
            if raise_ok is not None and raise_ok < lift - 1e-6:
                if raise_ok < float(cfg["grab_min_raise_m"]):
                    raise GrabRefused(
                        f"the {item.cls} can be raised only {raise_ok * 100:.0f} cm before the "
                        f"arm stretches straight"
                    )
                log(
                    f"grab: the raise cut from {lift * 100:.0f} to {raise_ok * 100:.0f} cm (J4 at "
                    f"least {cfg['grab_min_elbow_deg']:g} deg from straight)"
                )
                grasp.HYBRID_RAISE_M = float(raise_ok)  # put back with the block's constants
        stream = getattr(grasp, "stream", None)
        stream_swap = {}
        if stream is not None and hasattr(stream, "tool_state"):
            stream_swap = {
                "stream_move": grab_stream(
                    stream, checked or {}, float(cfg["grab_palm_contact_n"]), log, guard
                )
            }
        progress = can_progress(ctx.progress, item.cls)
        with constants(grasp, **swap), constants(stream, **stream_swap):
            out = grasp.grab(
                arm,
                None,
                None,
                bool(execute),
                log,
                progress,
                pos,
                route="hybrid",
                yaw_deg=yaw,
                container=centre,
                checkpoint=ctx.checkpoint,
                target="can",
                **({} if held is None else {"held": held}),
            )
        if guard:
            out = {**out, "push_end": dict(guard)}
        return out


# ------------------------------------------------------------------ the pre-grasp IK, off the GIL

# grasp.py's settings nearest_pre reads, sent to the child as they are set for the call
PRE_CONSTANTS = (
    "PRE_SEEDS",
    "PRE_MAX_CHANGE_DEG",
    "PRE_LIMIT_DEG",
    "PRE_J2_MAX_DEG",
    "STREAM_SPEED_SCALE",
)
# the child: pre_grasp.solve on the pickled arguments (pre_grasp.main)
_CHILD = "from fridge_peering_mode.pre_grasp import main; main()"
_FAST_WORKER_CMD = "from fridge_peering_mode.pre_grasp import worker_main; worker_main()"
_FAST_WORKER_LOCK = threading.Lock()
_FAST_WORKER = None


class _FastIKWorker:
    """Persistent warm child process running pre_grasp.solve_fast_local in its own GIL (~0.3 s
    instead of 36 s under ROS executor GIL contention or 9 s cold subprocess spawn)."""

    def __init__(self, log=lambda s: None):
        self._log = log
        self._lock = threading.Lock()
        self._proc = None
        self._ready = False

    def start(self) -> None:
        with self._lock:
            self._ensure_locked()

    def close(self) -> None:
        with self._lock:
            self._kill_locked()

    def _ensure_locked(self, checkpoint=None, timeout_s: float = 20.0) -> bool:
        import os
        import select
        import struct
        import subprocess
        import sys

        if self._proc is not None and self._proc.poll() is None and self._ready:
            return True
        self._kill_locked()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        t0 = time.monotonic()
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _FAST_WORKER_CMD],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + float(timeout_s)
        buf = bytearray()
        try:
            while len(buf) < 4:
                if checkpoint is not None:
                    checkpoint()
                rem = deadline - time.monotonic()
                if rem <= 0 or self._proc.poll() is not None:
                    self._log_stderr_locked("fast IK worker failed to start")
                    self._kill_locked()
                    return False
                r, _, _ = select.select([fd], [], [], min(0.05, rem))
                if r:
                    chunk = os.read(fd, 4 - len(buf))
                    if not chunk:
                        self._log_stderr_locked("fast IK worker closed stdout")
                        self._kill_locked()
                        return False
                    buf.extend(chunk)
        except BaseException:
            self._kill_locked()
            raise
        if struct.unpack(">I", bytes(buf))[0] != 0:
            self._kill_locked()
            return False
        self._ready = True
        self._log(f"fast IK worker: warm in {time.monotonic() - t0:.2f} s")
        return True

    def _log_stderr_locked(self, prefix: str) -> None:
        p = self._proc
        if p is None or p.stderr is None:
            return
        try:
            import os
            import select

            fd = p.stderr.fileno()
            if select.select([fd], [], [], 0.05)[0]:
                msg = os.read(fd, 1024).decode("utf-8", errors="replace").strip()
                if msg:
                    self._log(f"{prefix}: {msg}")
        except Exception:  # noqa: BLE001
            pass

    def _kill_locked(self) -> None:
        self._ready = False
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.kill()
                p.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass

    def call(self, payload: bytes, checkpoint, timeout_s: float):
        import os
        import pickle
        import select
        import struct

        deadline = time.monotonic() + float(timeout_s)
        while not self._lock.acquire(timeout=0.05):
            checkpoint()
            if time.monotonic() >= deadline:
                return None
        try:
            rem_start = max(0.2, deadline - time.monotonic())
            if not self._ensure_locked(checkpoint=checkpoint, timeout_s=rem_start):
                return None
            p = self._proc
            try:
                p.stdin.write(struct.pack(">I", len(payload)) + payload)
                p.stdin.flush()
            except Exception:  # noqa: BLE001
                self._kill_locked()
                return None
            fd = p.stdout.fileno()

            def read_n(n: int) -> bytes | None:
                buf = bytearray()
                while len(buf) < n:
                    checkpoint()
                    rem = deadline - time.monotonic()
                    if rem <= 0 or p.poll() is not None:
                        return None
                    r, _, _ = select.select([fd], [], [], min(0.05, rem))
                    if r:
                        chunk = os.read(fd, n - len(buf))
                        if not chunk:
                            return None
                        buf.extend(chunk)
                return bytes(buf)

            try:
                hdr = read_n(4)
                if hdr is None:
                    self._kill_locked()
                    return None
                (size,) = struct.unpack(">I", hdr)
                raw = read_n(size)
                if raw is None:
                    self._kill_locked()
                    return None
                status, val = pickle.loads(raw)
                return val if status == "ok" else None
            except BaseException:
                self._kill_locked()
                raise
        finally:
            self._lock.release()


def stop_fast_ik_worker() -> None:
    """Terminate the persistent fast IK worker subprocess cleanly on node shutdown."""
    global _FAST_WORKER
    with _FAST_WORKER_LOCK:
        worker = _FAST_WORKER
    if worker is not None:
        worker.close()


def start_fast_ik_worker(log=lambda s: None) -> None:
    """Spawn and warm the persistent fast IK worker in a background daemon thread at startup."""
    import atexit

    global _FAST_WORKER
    with _FAST_WORKER_LOCK:
        if _FAST_WORKER is None:
            _FAST_WORKER = _FastIKWorker(log=log)
            atexit.register(stop_fast_ik_worker)
        worker = _FAST_WORKER
    threading.Thread(target=worker.start, name="fast_ik_warm", daemon=True).start()


def _fast_ik_worker():
    global _FAST_WORKER
    with _FAST_WORKER_LOCK:
        if _FAST_WORKER is None:
            _FAST_WORKER = _FastIKWorker()
        return _FAST_WORKER


def pre_targets(grasp, p_grasp, R) -> list:
    """(pre-grasp, quat) at each of #142's HYBRID_STANDOFFS_M, as its _grab_hybrid makes them."""
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_matrix(R).as_quat()
    p_grasp = np.asarray(p_grasp, dtype=float)
    return [(p_grasp - s * R[:, 2], quat) for s in grasp.HYBRID_STANDOFFS_M]


def can_pre_pose(item, front, cfg):
    """(pre-grasp position, tool rotation) in arm.frame where #142's can grab starts its push:
    its first (longest) stand-off from the grasp point at grab_can_height_frac, the scene moved
    by grab_can_scene_offset_m as grab_selected moves it. The direct route ends here."""
    grasp = _ensure_can_grasp(_libs()[0])
    d = scene_offset(item, front, cfg)
    if d is not None:
        from dataclasses import replace as _replace

        item = _replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
        front = {**front, "origin": np.asarray(front["origin"], dtype=float) + d}
    n = heading(front)
    yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
    with constants(
        grasp,
        CAN_DEPTH_M=float(cfg["grab_can_depth_m"]),
        CAN_LATERAL_M=float(cfg["grab_can_lateral_m"]),
    ):
        _, p_grasp, _, R = grasp.can_targets(can_centre(item, front, cfg), yaw)
    pre, _quat = pre_targets(grasp, p_grasp, R)[0]
    return np.asarray(pre, dtype=float), np.asarray(R, dtype=float)


# presolve_here's push and raise follows, solved ahead (presolve_ahead, the can's warm) or by an
# earlier grasp from the same place (Retry): (joints, the call's other inputs, follow), newest last
_HERE = []
HERE_KEEP = 8
HERE_TOL_RAD = 0.002  # the arm this near (every joint) the joints a follow was solved from: it
_HERE_LOCK = threading.Lock()


def _here_inputs(targets, p_grasp, raise_m, min_elbow) -> tuple:
    pre, quat = targets[0]
    return tuple(np.round(np.r_[pre, quat, np.asarray(p_grasp, dtype=float)], 5)) + (
        round(float(raise_m), 5),
        round(float(min_elbow), 3),
    )


def _here_solved(q_now, inputs):
    q_now = np.asarray(q_now, dtype=float)
    with _HERE_LOCK:
        for q, key, w in reversed(_HERE):
            if key == inputs and float(np.max(np.abs(q - q_now))) <= HERE_TOL_RAD:
                return w
    return None


def presolve_here():
    """A presolve (presolve_pres' signature) for an arm already standing at #142's first
    stand-off (the direct route ends on it, can_pre_pose): no IK search and no child process
    (Alex 12-09: "why does the IK take so long?": 2 s idle, over 10 s on snorlax at load 20). The
    arm's own joints are the pre-grasp; the push and raise are followed from them here
    (pre_grasp.wrist) for the wrist policy and the body check, or taken as solved ahead from
    within HERE_TOL_RAD of them for the same targets (presolve_ahead; a Retry from where the last
    grasp started)."""

    def run(urdf, targets, q_now, consts, checkpoint, timeout_s, p_grasp=None, raise_m=0.0,
            min_elbow=0.0, scene=None):  # fmt: skip
        import time as _time

        t0 = _time.monotonic()
        inputs = _here_inputs(targets, p_grasp, raise_m, min_elbow)
        w = _here_solved(q_now, inputs)
        if w is None:
            from grab_container import grasp, route_check, stream

            from . import pre_grasp

            model = tool_model(urdf)
            pre, quat = targets[0]
            w = pre_grasp.wrist(grasp, route_check, stream, model, np.asarray(q_now, dtype=float),
                                pre, quat, np.asarray(p_grasp, dtype=float), float(raise_m),
                                float(min_elbow), lambda qs: "")  # fmt: skip
            with _HERE_LOCK:
                _HERE.append((np.asarray(q_now, dtype=float).copy(), inputs, w))
                del _HERE[:-HERE_KEEP]
        first = ([float(v) for v in q_now], 0.0, w)
        return [first] + ["not needed"] * (len(targets) - 1), _time.monotonic() - t0

    run.here = True
    return run


class _Ahead(Exception):
    """presolve_ahead's stop: the follow is solved, nothing else is wanted."""


def presolve_ahead(item, front, cfg, q_pre, urdf, above=None, libs=None, measure=None) -> str:
    """The can's grasp as grab_selected will start it from joints q_pre (the move out's end, the
    arm still on its way there), up to its presolve_here: the push and raise followed from q_pre
    and kept for that grasp (_HERE). grab_selected itself runs, on a stand-in arm reading q_pre
    (no world, nothing sent), so its inputs are the grasp's own (`libs`: grab_selected's). '' when
    solved, else why not (the grasp then solves it itself, as before). `measure`: the move guard's
    measure(q, remember=True): the push's and the raise's predicted joints are body-checked here
    too, so body_check_streams' checks of the same joints take this result (reviewer 12-09: 0.55 s
    after the arm arrived, with warm done 3.7 s before); a path that fails is checked (and refused)
    again there, as before."""
    q_pre = np.asarray(q_pre, dtype=float)
    here = presolve_here()
    got = {}

    def ahead(*a, **k):
        got["found"] = here(*a, **k)[0]
        raise _Ahead()

    ahead.here = True
    arm = _PreArm(q_pre, urdf)
    ctx = type("Ctx", (), {"checkpoint": staticmethod(lambda: None),
                           "progress": staticmethod(lambda *a, **k: None)})()  # fmt: skip
    try:
        grab_selected(item, front=front, cfg=cfg, arm=arm, ctx=ctx, log=lambda s: None,
                      execute=True, above=above, libs=libs, presolve=ahead)  # fmt: skip
    except _Ahead:
        w = got["found"][0][2] if measure is not None else {}
        for k in ("push", "raise"):
            path = (w or {}).get(k)
            if path and len(path) >= 2 and len(path[1]):
                measure(np.asarray(path[1], dtype=float), remember=True)
        return ""
    except Exception as exc:  # noqa: BLE001 -- the grasp meets it again and says so
        return repr(exc)
    return "the grasp did not reach its presolve"


class _PreArm:
    """The arm as presolve_ahead's grab_selected reads it: standing at q_pre, moving nothing."""

    def __init__(self, q, urdf):
        self._q, self._urdf = q, urdf

    def raw_joints(self):
        return self._q.copy()

    def robot_description(self):
        return self._urdf

    def get_state(self):
        return {"ee_pos": [0.0, 0.0, 0.0]}  # the view: unused by the can's hybrid route

    def __getattr__(self, name):  # anything that would move or plan: not here
        raise AttributeError(f"presolve_ahead's arm has no {name}")


def presolve_pres(
    urdf,
    targets,
    q_now,
    consts,
    checkpoint,
    timeout_s,
    p_grasp=None,
    raise_m=0.0,
    min_elbow=0.0,
    scene=None,
):
    """(#142's nearest_pre for each target: (joints, change) or the Abort's text; seconds), solved
    in a child Python. In the node, #142's least_squares IK shares the GIL with the executor's
    threads and gives it up at every LAPACK call: the 3 x 24 seeds took 44-47 s on the chair
    (0.6 s alone; 46 s offline beside one busy Python thread, docs/shelf_view.md "Grab"). The
    child has a GIL of its own. `checkpoint` is polled while it runs (a cancel kills it); over
    `timeout_s`: GrabRefused. `scene` (pre_scene): the search keeps only pre-grasps cuRobo would
    take (pre_grasp.solve), up to PRE_KEEP per target, nearest first, or says why none."""
    import os
    import pickle
    import subprocess
    import sys
    import time

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    data = pickle.dumps(
        (
            urdf,
            [([float(v) for v in p], [float(v) for v in q]) for p, q in targets],
            [float(v) for v in q_now],
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in consts.items()},
            [float(v) for v in (p_grasp if p_grasp is not None else (0.0, 0.0, 0.0))],
            float(raise_m),
            float(min_elbow),
            scene,
        )
    )
    t0 = time.monotonic()
    fast = _fast_ik_worker().call(data, checkpoint, timeout_s=min(float(timeout_s), 6.0))
    if fast is not None:
        return fast, time.monotonic() - t0

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        send = data
        while True:
            try:
                out, err = proc.communicate(send, timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                send = None
                checkpoint()
                if time.monotonic() - t0 > timeout_s:
                    raise GrabRefused(
                        f"the pre-grasp IK took over {timeout_s:g} s (grab_ik_timeout_s)"
                    ) from None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    if proc.returncode != 0 or not out:
        tail = err.decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
        raise GrabRefused(f"the pre-grasp IK failed: {tail[0]}")
    return pickle.loads(out), time.monotonic() - t0


def pre_scene(item, front, cfg, above) -> dict:
    """pre_grasp.solve's scene: cuRobo's boxes for the goal (as pushed for the grab: floor clamped
    below the item, shelves moved grab_curobo_shelf_clear_m), true-size boxes for push and raise."""
    return {
        "goal_boxes": curobo_boxes(item, front, cfg, above),
        "path_boxes": path_boxes(item, front, cfg, above),
        "path_clear_m": PATH_CLEAR_M,
        "clear_m": PRE_CLEAR_M,
        "keep": PRE_KEEP,
    }


def line_body_check(arm, q, w):
    """(PathCheck, why) of the arm at pre-grasp joints q and #142's push and raise that follow
    (w: pre_grasp.wrist's, their predicted joints) against the user, the seat and the forearm, as
    the move guard checks every move (the guard's measure; nothing logged, no permit); the way
    back runs the same joints reversed. (None, '') without a guard on the arm."""
    guard = getattr(arm, "guard", None)
    measure = getattr(guard, "measure", None)
    if measure is None:
        return None, ""
    goal, why = guard.goal(q)
    if why:
        return goal, f"the pre-grasp: {why}"
    paths = [np.atleast_2d(np.asarray(q, dtype=float))]
    for k in ("push", "raise"):
        path = (w or {}).get(k)
        if path and len(path) >= 2 and len(path[1]):
            paths.append(np.asarray(path[1], dtype=float))
    got = measure(np.vstack(paths))
    return got, ("" if got.ok else f"the pre-grasp and its push and raise: {got.why}")


def pick_pre(arm, found, targets, q_now, log) -> list:
    """`found` (presolve_pres') as solved_pre and wrist_policy read it: per target (joints, change,
    wrist) or why not. With a body check on the arm (move_guard.GuardedArm: the approach), each
    stand-off's candidates are scored by the body clearance of the whole line that follows the
    pre-grasp (line_body_check: the pre-grasp, the push, the raise; the way back reverses them):
    those that break the move guard's rules are dropped before any plan, the rest tried from the
    most clearance (whole cm), nearest first within a cm. The first candidate, in stand-off order,
    that cuRobo plans to from q_now (arm.plan_to_joints, at most PRE_PLANS tried) with a plan the
    body check passes is the one #142 gets; the stand-offs before it answer why they were passed
    over. GrabRefused, nothing moved, when none is."""
    out, why, tried, chosen = [], [], 0, False
    from .move_guard import MoveRefused

    plan_to = getattr(arm, "plan_to_joints", None)
    body = getattr(arm, "check_path", None)  # move_guard.GuardedArm's (the approach)
    for _target, got in zip(targets, found, strict=True):
        if chosen:
            out.append("not needed")
            continue
        if isinstance(got, str):
            out.append(got)
            why.append(got)
            continue
        if isinstance(got, tuple):  # one answer, no scene: as #142 would take it
            out.append(got)
            chosen = True
            continue
        passed, scored = [], []
        for k, (q, change, w, c) in enumerate(got):
            pc, bad = line_body_check(arm, q, w)
            if bad:
                passed.append(f"the body check: {bad}")
                continue
            d = math.inf if pc is None else float(pc.person_m)
            scored.append(
                (-math.floor(d * 100.0) if math.isfinite(d) else 0, k, q, change, w, c, d)
            )
        scored.sort(key=lambda r: r[:2])
        for _, _, q, change, w, (c, where), d in scored:
            if plan_to is not None:
                if tried >= PRE_PLANS:
                    passed.append(f"no more cuRobo plans tried ({PRE_PLANS})")
                    break
                tried += 1
                plan = plan_to(q, q_now)
                busy_waits = 0
                while not plan.success and "busy" in str(plan.message).lower() and busy_waits < 6:
                    busy_waits += 1
                    time.sleep(0.35)
                    plan = plan_to(q, q_now)
                if not plan.success:
                    passed.append(f"cuRobo: {plan.message}")
                    continue
                if body is not None:
                    try:
                        body(
                            plan.q, "grab: view -> pre-grasp (cuRobo's plan, previewed)", "preview"
                        )
                    except MoveRefused as e:
                        passed.append(f"the body check: {e}")
                        continue
            log(
                f"grab: pre-grasp {np.degrees(change):.0f} deg from the arm's joints, "
                f"{c * 100:.1f} cm clear ({where})"
                + (
                    f", the line after it {d * 100:.1f} cm from the person"
                    if math.isfinite(d)
                    else ""
                )
                + (", cuRobo plans to it" if plan_to else "")
            )
            out.append((q, change, w))
            chosen = True
            break
        if not chosen:
            text = "; ".join(dict.fromkeys(passed)) or "no candidate"
            out.append(f"approach: no planned pre-grasp ({text}) -- HOLDING HERE")
            why.append(text)
    if not chosen:
        raise GrabRefused("no usable pre-grasp: " + " | ".join(why))
    return out


def body_check_streams(arm, solved) -> None:
    """With a body check on the arm (move_guard.GuardedArm: the approach), #142's push and raise
    (streams: their joints known only as predicted, pre_grasp's joint paths from the chosen
    pre-grasp) checked against the user and the seat before anything moves; each passing check
    lets one stream open. GrabRefused, nothing moved, when a prediction is missing or too near."""
    from .move_guard import MoveRefused

    body = getattr(arm, "check_path", None)
    if body is None:
        return
    got = next((g for g in solved if not isinstance(g, str)), None)
    w = got[2] if got is not None and len(got) >= 3 else {}
    for k in ("push", "raise"):
        path = w.get(k)
        if not path or len(path) < 2 or len(path[1]) == 0:
            raise GrabRefused(f"the {k}: no predicted joints to check against the user")
        try:
            body(np.asarray(path[1], dtype=float), f"grab: the {k} (predicted joints)", "stream")
        except MoveRefused as e:
            raise GrabRefused(str(e)) from e


def solved_pre(grasp, targets, q_now, solved):
    """A stand-in for grasp.nearest_pre answering from `solved` (presolve_pres') for the same
    target from the same joints; anything else goes to the real one."""
    real = grasp.nearest_pre

    def nearest_pre(model, pre, quat, q, *args, **kw):
        for (p, _), got in zip(targets, solved, strict=True):
            same = np.allclose(p, pre, atol=1e-6) and np.allclose(q_now, q, atol=MOVED_RAD)
            if same and isinstance(got, str):
                raise grasp.Abort(got)
            if same:
                return [float(v) for v in got[0]], float(got[1])
        return real(model, pre, quat, q, *args, **kw)

    return nearest_pre


def wrist_policy(solved, cfg, log):
    """The wrist singularity on the can's push (#142's streamed push and raise run on the driver's
    ee_twist, Kinova's Cartesian controller, which J6 = 0 puts on its wrist singularity). For the
    pre-grasp #142 will take (the first stand-off that solved), from the child's joint paths:
    None when |J6| stays >= grab_min_wrist_deg (the push on ee_twist, as #142 runs it); the push
    and raise joint paths (Plans) when it doesn't but J5 and J7 swing at most
    grab_wrist_swing_max_deg (the push and raise then follow those joints on joint_velocity,
    #142's checked mode, where the singularity is only a point on the path); else GrabRefused.
    Nothing has moved yet."""
    from types import SimpleNamespace

    got = next((g for g in solved if not isinstance(g, str)), None)
    if got is None or len(got) < 3:
        return None, None  # no pre-grasp: #142's own refusal follows
    w = got[2]
    if "error" in w:
        raise GrabRefused(f"the can's push can't be followed from its pre-grasp: {w['error']}")
    raise_ok = w.get("raise_m")
    lo, hi = w["j6"]
    s5, s7 = w["swing_j5_j7"]
    log(
        f"grab: push and raise J6 {lo:.1f}..{hi:.1f} deg (min |J6| {w['min_abs_j6']:.1f}), J5 / J7 "
        f"swing {s5:.1f} / {s7:.1f} deg, manipulability >= {w['manip_min']:.4f}, min |J4| "
        f"{w.get('min_abs_j4', float('nan')):.0f} deg, raise {w.get('raise_m', 0) * 100:.0f} cm"
    )
    if w["min_abs_j6"] >= float(cfg["grab_min_wrist_deg"]):
        return None, raise_ok
    if max(s5, s7) > float(cfg["grab_wrist_swing_max_deg"]):
        raise GrabRefused(
            f"the can's push passes the wrist singularity (J6 {lo:.0f}..{hi:.0f} deg) with J5 / J7 "
            f"swinging {s5:.0f} / {s7:.0f} deg"
        )
    log(
        f"grab: J6 within {cfg['grab_min_wrist_deg']:g} deg of 0 on the push: the push and raise "
        f"follow their checked joint paths (joint_velocity), not ee_twist"
    )
    # what #142's JointReference reads of a Plan: t, q, qd
    return {
        k: SimpleNamespace(
            **dict(zip(("t", "q", "qd"), (np.asarray(v, float) for v in w[k]), strict=False))
        )
        for k in ("push", "raise")
    }, raise_ok


def joint_push(stream, checked):
    """#142's stream_move with `checked` (label -> joint Plan) passed for the push and the raise:
    they follow those joints on joint_velocity (its checked mode). Anything else as it was."""
    real = stream.stream_move

    def stream_move(arm, path, quat, speed, label, log, *args, **kw):
        if label in checked and kw.get("checked") is None:
            kw["checked"] = checked[label]
        return real(arm, path, quat, speed, label, log, *args, **kw)

    return stream_move


class _Arrived(Exception):
    """The guarded push met the can within GUARD_LAST_M of its end (grab_stream)."""

    def __init__(self, left_m, force_n):
        super().__init__(f"arrived {left_m:.3f} m short at {force_n:.1f} N")
        self.left_m, self.force_n = float(left_m), float(force_n)


def grab_stream(stream, checked, contact_n, log, state, last_m=GUARD_LAST_M):
    """#142's stream_move for the can's grab: `checked` (label -> joint Plan) as joint_push; the
    push GUARDED: the tool's force over `contact_n` off its start (stream_move's own measure)
    within `last_m` of the push's end is the palm on the can: the stream stops there (its session
    closed, the driver holding, as on any stop) and the grab goes on to the close as if it had
    arrived. #142's STOP_FORCE_N before that is still a failure. The raise after an early
    arrival starts where the push stopped (its checked joints shifted by the difference: a 1-2 cm
    raise). `state` gets the push's end: {"arrived_early", "left_m", "force_n"}."""
    real = stream.stream_move

    def stream_move(arm, path, quat, speed, label, log_, *args, **kw):
        if label in checked and kw.get("checked") is None:
            kw["checked"] = checked[label]
        if label == "raise" and state.get("arrived_early"):
            p_now = np.asarray(stream.tool_state(arm)[0], dtype=float)
            path = stream.FilletPath(p_now, None, p_now + (np.asarray(path.p1) - path.p0))
            plan = kw.get("checked")
            if plan is not None:
                dq = np.asarray(arm.raw_joints(), dtype=float) - np.asarray(plan.q)[0]
                kw["checked"] = type(plan)(**{**vars(plan), "q": np.asarray(plan.q) + dq})
        if label != "push":
            return real(arm, path, quat, speed, label, log_, *args, **kw)
        real_state, f0 = stream.tool_state, []
        p1 = np.asarray(path.p1, dtype=float)

        def tool_state(a):
            p, R, f = real_state(a)
            f = np.asarray(f, dtype=float)
            if not f0:
                f0.append(f.copy())
            df = float(np.linalg.norm(f - f0[0]))
            left = float(np.linalg.norm(p1 - np.asarray(p, dtype=float)))
            if left <= last_m and df >= contact_n:
                raise _Arrived(left, df)
            return p, R, f

        stream.tool_state = tool_state
        try:
            got = real(arm, path, quat, speed, label, log_, *args, **kw)
        except _Arrived as e:
            state.update(arrived_early=True, left_m=e.left_m, force_n=e.force_n)
            log(
                f"grab: the push met the can {e.force_n:.1f} N (over {contact_n:g}) with "
                f"{e.left_m * 100:.1f} cm of its {path.length * 100:.1f} cm to go: the palm on the "
                f"can, arrived; closing"
            )
            return {"length_m": path.length, "arrived_early": True, "left_m": e.left_m,
                    "peak_force_n": e.force_n}  # fmt: skip
        finally:
            stream.tool_state = real_state
        state.update(arrived_early=False, left_m=0.0, force_n=float(got.get("peak_force_n", 0.0)))
        log(
            f"grab: the push reached its end ({path.length * 100:.1f} cm), peak force "
            f"{state['force_n']:.1f} N: no palm contact over {contact_n:g} N"
        )
        return got

    return stream_move


# #142's progress phases for a can -> what the panel says (twin 12-08: "Can: moving to it" all
# through the raise)
CAN_PHASES = {
    "grasp": "{Cls}: closing on it",
    "raise": "{Cls}: lifting it",
}


def can_progress(progress, cls):
    """ctx.progress for #142's grab with its close and raise named for the user."""

    def call(phase, pct, message="", *args, **kw):
        text = CAN_PHASES.get(phase)
        if text and phase == "grasp" and "clos" not in str(message):
            text = None  # "opening": still on the way
        if text:
            message = text.format(Cls=str(cls).capitalize())
        return progress(phase, pct, message, *args, **kw)

    return call


def take_out_cfg(cfg, check=None) -> dict:
    """take_out's settings for the fridge: microwave_grab's defaults and its cavity values (the
    shelf as the glass)."""
    import rammp_arm

    c = {
        "reach_in": float(cfg["grab_container_reach_in_m"]),
        # #146 552bebc's validated Gen 1.5 retrieval: the whole line in under position control
        "impedance_in": 0.0,
        "grip_open": float(cfg["grab_container_grip_open"]),
        "take_approach_speed_scale": float(
            cfg.get("curobo_speed_scale", rammp_arm.GO_TO_SPEED_SCALE)
        ),
        "take_exit_speed_scale": float(cfg.get("curobo_speed_scale", rammp_arm.GO_TO_SPEED_SCALE)),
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


def clear_note(worst) -> str:
    """check_local_path's worst record per phase (its `report`), for the log: the least clearance
    on each checked path, not only on a refused one."""
    out = []
    for phase, r in worst.items():
        if not r.get("pair"):
            out.append(f"{phase} nothing near")
            continue
        fingers = r["gripper_closed"]
        how = (
            "closed"
            if fingers is True
            else "open"
            if fingers is False
            else f"knuckle {float(fingers):.2f} rad"
        )
        out.append(f"{phase} {r['distance_mm']:.1f} mm ({r['pair']}, fingers {how})")
    return "; ".join(out) or "no path checked"


# the take-out's pre-grasp elbow postures tried besides cuRobo's own (BodyAwareApproach): the
# seeds round its joints, J1 (the arm's turn toward or away from the lap) and J3 (the elbow's
# swivel) moved, rad; at most TAKE_OUT_PLANS cuRobo plans to the best of them
TAKE_OUT_SEED_J1 = (0.0, 0.2, 0.4, -0.2)
TAKE_OUT_SEED_J3 = (0.0, -0.5, 0.5, -1.0, 1.0)
TAKE_OUT_PLANS = 3


class BodyAwareApproach:
    """The arm #146's take-out plans with (plan_cavity_take_out): everything is the arm's but the
    approach, plan_to_pose to a pre-grasp with no hold. cuRobo's own IK picks that pre-grasp's
    joints, and with them the elbow the whole line after it keeps: twin run 28 (7e6f540) reached
    the pre-grasp 10.8 cm from the lap and the line in was refused at 9.6. Here the approach's
    goal is chosen for the body clearance of the whole line that follows it (#146's own
    plan_from_pregrasp and plan_withdrawal from those joints: in, lift, back out), as the move
    guard measures it: cuRobo's plan when its line passes; else the IK solutions of the same pose
    from seeds round its joints (TAKE_OUT_SEED_J1 / _J3, place_motion.Model.ik), those whose line
    passes tried from the most clearance (whole cm), nearest first within a cm, by plan_to_joints
    (at most TAKE_OUT_PLANS), the plan itself checked too. None passes: cuRobo's own, and the
    take-out's checks refuse it (check_body). Without a guard, the arm as it is."""

    def __init__(self, arm, model, take_out, cfg, cand, log):
        self._arm, self._model, self._to, self._cfg = arm, model, take_out, cfg
        self._cand, self._log = cand, log
        guard = getattr(arm, "guard", None)
        self._measure = getattr(guard, "measure", None)

    def __getattr__(self, name):
        return getattr(self._arm, name)

    def follow(self, q_pre, pre, checked=False):
        """The joints of the line in, the lift and the withdrawal from q_pre (#146's planners;
        `checked`: with the take-out's own collision_check, the fridge and the body)."""
        to, model = self._to, self._model
        cfg = (
            self._cfg if checked else {k: v for k, v in self._cfg.items() if k != "collision_check"}
        )
        cand = {**self._cand, "pre": np.asarray(pre, dtype=float)}
        cand.setdefault("minimum_withdrawal_m", 0.0)
        legs = to.plan_from_pregrasp(model, q_pre, cand, cfg, arm=self._arm)
        goal = getattr(to, "_withdrawal_goal", lambda _m, _q, c: c["pre"])(
            model, legs["lift"][0], cand
        )
        out = to.plan_withdrawal(None, model, legs["lift"][-1], goal, cfg)["out"]
        return np.vstack([legs["line"], legs["lift"], out])

    def score(self, q_pre, pre):
        """(PathCheck of the pre-grasp and the whole line after it, '' or why not)."""
        try:
            path = self.follow(q_pre, pre)
        except Exception as exc:  # noqa: BLE001 -- pm.Refused or an IK failure: not this one
            return None, f"no line from it ({exc})"
        got = self._measure(np.vstack([np.atleast_2d(q_pre), path]))
        return got, ("" if got.ok else got.why)

    def plan_to_pose(self, pos, quat, start, *a, **kw):
        if self._measure is None or a or kw.get("hold") is not None:
            return self._arm.plan_to_pose(pos, quat, start, *a, **kw)
        log = self._log
        plan = self._arm.plan_to_pose(pos, quat, start)
        if not getattr(plan, "success", False) or len(plan.q) < 2:
            return plan
        q_cu = np.asarray(plan.q[-1], dtype=float)
        got, why = self.score(q_cu, pos)
        path_ok = self._measure(np.asarray(plan.q, dtype=float)).ok
        if not why and path_ok:
            log(f"grab: the take-out's pre-grasp by cuRobo's IK: the line after it "
                f"{got.person_m * 100:.1f} cm from the person")  # fmt: skip
            return plan
        log(f"grab: the take-out's pre-grasp by cuRobo's IK: {why or 'its plan: too near'}; "
            f"other elbows of the same pose")  # fmt: skip
        found = []
        for d1 in TAKE_OUT_SEED_J1:
            for d3 in TAKE_OUT_SEED_J3:
                seed = q_cu.copy()
                seed[0] += d1
                seed[2] += d3
                q = self._model.ik(pos, quat, seed, restarts=0)
                if q is None:
                    continue
                # the free-spinning joints the short way from the start (IK wraps them to
                # [-pi, pi)): the goal cuRobo plans to, as its own IK's would be
                q = np.asarray(q, dtype=float).copy()
                s0 = np.asarray(start, dtype=float)
                for j in (0, 2, 4, 6):
                    q[j] = s0[j] + (q[j] - s0[j] + math.pi) % (2.0 * math.pi) - math.pi
                if any(np.allclose(q, f[2], atol=0.02) for f in found):
                    continue
                pc, bad = self.score(q, pos)
                if bad:
                    continue
                move = float(np.max(np.abs(np.asarray(q) - np.asarray(start, dtype=float))))
                found.append((-math.floor(pc.person_m * 100.0), move, np.asarray(q), pc))
        found.sort(key=lambda f: f[:2])
        for _, _, q, pc in found[:TAKE_OUT_PLANS]:
            try:
                self.follow(q, pos, checked=True)  # the fridge too, as #146 will check it
            except Exception:  # noqa: BLE001, S112 -- not this one
                continue
            alt = self._arm.plan_to_joints(q, start)
            if not getattr(alt, "success", False) or len(alt.q) < 2:
                continue
            if not self._measure(np.asarray(alt.q, dtype=float)).ok:
                continue
            log(f"grab: the take-out's pre-grasp with J1 {q[0]:+.2f}, J3 {q[2]:+.2f} rad: the "
                f"line after it {pc.person_m * 100:.1f} cm from the person ({len(found)} "
                f"elbows clear)")  # fmt: skip
            return alt
        log(f"grab: no other elbow of the take-out's pre-grasp clears the person ({len(found)} "
            f"whose line does, none planned and checked)")  # fmt: skip
        return plan


def _offset_scene(item, front, cfg, log):
    """(item, front) moved by scene_offset (grab_can_scene_offset_m), logged; as they are without
    one."""
    d = scene_offset(item, front, cfg)
    if d is None:
        return item, front
    from dataclasses import replace as _replace

    item = _replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
    front = {**front, "origin": np.asarray(front["origin"], dtype=float) + d}
    log(f"grab: the scene moved {np.round(d * 100, 1).tolist()} cm (grab_can_scene_offset_m: "
        f"the can and the fridge together)")  # fmt: skip
    return item, front


class TakeOutPlan:
    """The take-out planned (_take_out_plan): from joints q0, for the item at `key` (its id and
    centre), its candidate, legs and take-out cfg, and the checker it keeps for run_take_out's
    checks at the measured opening (close() when done)."""

    def __init__(self, key, q0, model, cand, legs, c, checker, worst, seconds):
        self.key, self.q0, self.model, self.cand, self.legs = key, q0, model, cand, legs
        self.c, self.checker, self.worst, self.seconds = c, checker, worst, float(seconds)

    def close(self) -> None:
        """The checker closed (once: a second call does nothing)."""
        checker, self.checker = self.checker, None
        if checker is not None:
            checker.close()

    def why_not(self, item, q_now) -> str:
        """'' when this plan is still the grab's: the same item where it was planned, the arm
        within place_motion's START_TOL_DEG of q0 on every joint; else why not."""
        if self.key != _plan_key(item):
            return "planned for the item elsewhere"
        d = np.asarray(q_now, dtype=float) - self.q0
        off = np.degrees(np.abs((d + math.pi) % (2.0 * math.pi) - math.pi))
        return (
            ""
            if float(np.max(off)) <= TAKE_OUT_AHEAD_TOL_DEG
            else (f"the arm {float(np.max(off)):.1f} deg from where it was planned from")
        )


TAKE_OUT_AHEAD_TOL_DEG = 1.0  # place_motion.START_TOL_DEG: run_take_out's own start check


def _plan_key(item):
    return item.item_id, tuple(round(float(v), 4) for v in item.center)


def take_out_ahead(item, front, cfg, arm, q0, above=None, world=None, libs=None,
                   log=lambda s: None, checkpoint=lambda: None):  # fmt: skip
    """The take-out planned from q0, the joints the move out ends on, while the arm is still on
    its way (strategies/container.py's warm, with no detect_brim: reviewer-9, the 5 s plan after
    the move out while the warm idled): grab_selected's own steps before it (the scene offset,
    can_reach, back_wall_fit, cuRobo's world) and _take_out_plan from q0. `arm` is used for its
    plans and its move guard's measure only: nothing moves. -> TakeOutPlan (the grab's
    grab_selected(planned=) takes it when the arm stands at q0); raises as the grab's own plan
    would (place_motion.Refused, GrabRefused)."""
    item, front = _offset_scene(item, front, cfg, log)
    ok, why = can_reach(item, front, cfg, above)
    if not ok:
        raise GrabRefused(why)
    _, take_out, place_motion, collision_world = libs or _libs()
    cfg, _ = back_wall_fit(item, front, cfg, GRIPPER_AHEAD_M)
    if world is not None and not world.push(curobo_boxes(item, front, cfg, above), "grab"):
        raise GrabRefused("cuRobo did not take the fridge's and the shelves' boxes")
    return _take_out_plan(item, front, cfg, arm, checkpoint, None, log, True, above, take_out,
                          place_motion, collision_world, q0)  # fmt: skip


def _take_out(item, front, cfg, arm, ctx, log, execute, above, take_out, place_motion,
              collision_world, planned=None) -> dict:  # fmt: skip
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    plan = None
    if planned is not None:
        why = planned.why_not(item, q_now)
        if why:
            planned.close()
            log(f"grab: the take-out planned ahead not used ({why}): planned again from here")
        else:
            plan = planned
            log(f"grab: the take-out planned during the move out ({plan.seconds:.1f} s)")
    if plan is None:
        plan = _take_out_plan(item, front, cfg, arm, ctx.checkpoint, ctx.progress, log, execute,
                              above, take_out, place_motion, collision_world, q_now)  # fmt: skip
    try:
        return _take_out_run(plan, item, cfg, arm, ctx, log, execute, take_out, place_motion)
    finally:
        plan.close()


def _take_out_plan(item, front, cfg, arm, checkpoint, progress, log, execute, above, take_out,
                   place_motion, collision_world, q0) -> TakeOutPlan:  # fmt: skip
    """microwave_grab's cavity take-out planned from joints q0 (nothing moves)."""

    t0 = time.monotonic()
    model = place_motion.Model()
    q0 = np.asarray(q0, dtype=float)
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
    boxes = path_boxes(item, front, cfg, above)
    checker = place_motion.Checker(model, boxes, within=place_motion.CHECK_WITHIN)
    # The fingers every in-fridge path is checked with, as #146's cavity take-out sets them
    # (microwave_grab_node._cavity_grasp): the knuckle at the opening they reach in with, and
    # closed. check_local_path's default is fully open and closed, and fully open the lower
    # fingertip reads 5.7 mm into the shelf at the brim (the twin's 4.999 / 4.83 / 3.98 mm
    # refusals were the first sample past the shelf's front face, not the minimum). run_take_out
    # moves the knuckle to what the gripper reports (grip_measured): at the pre-grasp the line in,
    # lift and withdrawal are checked again at the measured opening before the arm goes in.
    fingers = [float(cfg["grab_container_grip_open"]) * place_motion.GRIPPER_FULL_RAD, True]
    worst = {}
    cp = [checkpoint]  # the plan's, then the grab's (_take_out_run): run_take_out checks again
    try:
        guard = getattr(arm, "guard", None)

        def check(phase, qs):
            if guard is not None and hasattr(guard, "measure"):
                # the move guard's rules on every planned path, before anything moves (twin run
                # 28: the line in refused by the guard at the pre-grasp, the arm already there)
                got = guard.measure(np.asarray(list(qs), dtype=float))
                if not got.ok:
                    raise place_motion.Refused(f"{phase}: the body check: {got.why}")
            collision_world.check_local_path(
                checker,
                qs,
                place_motion.dense,
                place_motion.LINE_STEP_DEG,
                float(cfg["grab_container_clear_min_m"]),
                cp[0],
                phase,
                lambda record: worst.__setitem__(phase, record),
                fingers=tuple(fingers),
            )

        def grip_measured(position):
            fingers[0] = float(position) * place_motion.GRIPPER_FULL_RAD

        c = {**take_out_cfg(cfg, check), "grip_measured": grip_measured}
        log(
            f"grab: {item.item_id} by microwave_grab's take-out: brim "
            f"{np.round(point, 3).tolist()}, grasp "
            f"{np.round(cand['target'], 3).tolist()}, pre-grasp {np.round(cand['pre'], 3).tolist()}"
            + ("" if execute else " -- planned only")
        )
        if progress is not None:
            progress("plan", 0.0, "planning the take-out")
        # the cavity take-out's planner: the longest pre-grasp stand-off (reach_in, then 0.25 / 0.20
        # / 0.15 m) with a whole checked plan. No minimum withdrawal: the joystick backs the item
        # out, not the take-out
        planner = BodyAwareApproach(arm, model, take_out, c, cand, log)
        cand, legs = take_out.plan_cavity_take_out(planner, model, q0, cand, c, 0.0, checkpoint,
                                                   log)  # fmt: skip
        log(
            f"grab: the take-out's checked paths, gripper at {c['grip_open']:.2f}: "
            + clear_note(worst)
        )
    except BaseException:
        checker.close()
        raise
    plan = TakeOutPlan(_plan_key(item), q0, model, cand, legs, c, checker, worst,
                       time.monotonic() - t0)  # fmt: skip
    plan.cp = cp
    return plan


def _take_out_run(plan, item, cfg, arm, ctx, log, execute, take_out, place_motion) -> dict:
    """The planned take-out on the arm (run_take_out from the plan's q0); the caller closes it."""
    cand, legs, c = plan.cand, plan.legs, plan.c
    plan.cp[0] = ctx.checkpoint
    out = {
        "executed": bool(execute),
        "grasp_point": np.asarray(cand["target"]).tolist(),
        "pre_grasp": np.asarray(cand["pre"]).tolist(),
        "approach": np.asarray(cand["heading"]).tolist(),
        "approach_s": round(float(legs["approach_t"][-1]), 2),
    }
    if not execute:
        return out
    empty = float(cfg["grab_container_empty_grip"])
    try:
        with (
            stop_after_lift(take_out),
            miss_check(take_out, place_motion, empty, float(c["grip_open"]), log),
        ):
            take_out.run_take_out(arm, plan.model, plan.q0, cand, legs, c, ctx, log)
    except _Lifted as lifted:
        out["withdrawal_planned_to"] = (
            None if lifted.route is None else np.asarray(lifted.route["out_target"]).tolist()
        )
    out["lifted"] = True
    out["gripper"] = float(arm.gripper_state().position)
    log(
        f"grab: holding the {item.cls} (gripper {out['gripper']:.3f}, under "
        f"grab_container_empty_grip {empty:g}), lifted {c['take_lift'] * 100:.0f} cm in the "
        "fridge"
    )
    return out
