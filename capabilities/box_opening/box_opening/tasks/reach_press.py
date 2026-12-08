"""The reach-out press: how every box is pressed.

Flatbot, 2026-10-22: a table 0.30 m above the arm's mount and the box
0.80-0.89 m out — no straight-down pose reaches the button there at any
wrist yaw (planner probe, 12 yaws x 3 heights). It is pressed with the hand
tilted back toward the arm, ONE FINGERTIP coming STRAIGHT DOWN onto the
button. It was the press for a box out of straight-down reach; since
2026-10-28 it presses every box, however near (owner: "make the arm always
go to that 45 degree looking pose even if it's close enough to go straight
up and down"; press_demo's straight-down staging press is gone):

  LOOK    the hand pulled back toward the arm (REACH_PULLBACK_M) and up
          (REACH_LOOK_RISE_M) clear of the box's padded cuboid, already at
          the press attitude. The wrist
          camera looks down at the lid from there and aims (the oblique aim,
          perception/button_aim). The box is put where the aim found it and
          the hand moves to THAT button's look pose along a straight line,
          guarded in a guarded run — the scene camera's box can be 8-10 cm
          off.
  SLIDE   a plan-free straight line in and down, holding the attitude, to
          REACH_START_M above the aimed button. Guarded at DRAG_NM in a
          guarded run.
  TOUCH   a plan-free straight line DOWN in world z to travel_m below it,
          guarded at contact_nm like the straight-down touch: the force is
          vertical, nothing shoves the box sideways.
  PUSH    reach_push_m further down from the contact — no deeper than the
          gripper clears the lid at this tilt — backstopped, held, then the
          runner's recoil reverses it.
  UNLOAD  straight back up the stroke, judged for a PULL at the fingertip
          (HANG_N) against the free-air reading taken there before the
          touch: leaving the button reads as a push let go, never as a pull.
          It stops UNLOAD_CHECK_M up and checks at rest that nothing came
          with the finger — a latched box rises that far at most — then
          rises to the stroke's start, above the highest popped knob.
  CHECK   at rest at the stroke's start, against the same pose read before
          the touch: anything on the hand and the arm holds.
  SLIDE   back out to the look pose, guarded at DRAG_NM and HANG_N against
          that same free-air reading. No guard here can feel a box slid
          along the table (a 0.3-0.5 kg canister slides at 1-2.5 N, and the
          recorded residual reads as 2.4-2.6 N sideways): what keeps the
          box on the table is the hand starting this leg 35 mm or more above
          anything on the lid, with nothing on it.
  AFTER   the wrist re-aims from the look pose and the scene camera looks
          again: did the knob pop, did the box move? Judged BEFORE the arm
          goes anywhere; neither camera finding the box holds the arm.

Every guard here judges what the arm's own weight does not explain
(runtime/guards.CompensatedGuard with kinematics.GravityModel): along a
15 cm reach at 0.8-0.9 m joint_4's gravity torque moves 1.1-1.9 Nm — as
much as a canister hanging off a finger — so a raw guard either tripped on
the reach itself or missed the canister (review 2026-10-22). The model is
checked against the arm before any guarded line flies (gravity_mismatch).

The tilt is the smallest of REACH_TILTS_DEG that plans. It stops at 45 deg
because of the gripper's shape: past that its knuckles, then its palm, come
down onto the flush lid before the fingertip reaches the button (the URDF's
collision meshes with the measured 131 mm fingers: 8 mm of lid clearance at
30 deg, 5.6 at 45, under 3 past 60). A guarded press ends the run there. A
compliant depth press, the default, goes on to take the lid off — the look
at the knob from the look pose, the press once more where it reads flush, the
grip, the lift, the carry and the set-down (tasks/reach_lid_off) — unless
--press-only.

Each tilt is proven from its look pose's joints before the planner is asked
for anything, and only the first that proves has its look planned
(plan_reach). A compliant depth press's look goes to the posture — the same
pose, the elbow swung elsewhere — whose walks to the hand turned down over
the button are quickest, where that is LOOK_POSTURE_GAIN_S quicker than the
posture nearest HOME and its centre line keeps clear of the table and the
box (quickest_look, posture_refusal: a minimal guard, not a collision
check). With the chair and its user in a body model (runtime/body), every
look goes to a posture clear of them: where the arm's IK puts the look in
the chair, the quickest clear posture along the elbow's swing (clear_look),
and quickest_look weighs clear postures only — of equally quick ones, the
one farthest from the chair and the user first (_rank_clear).
"""

import dataclasses
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from box_opening import LOGGER as log
from box_opening.constants import (
    AIM_MOVING_ENV,
    AIR_ACCEL,
    AIR_CONTROL_ENV,
    AIR_DECEL,
    AIR_LINE_SPEED,
    AIR_LOOK_SPEED,
    AIR_SWITCH_S,
    COMPLIANT_ACCEL,
    COMPLIANT_DECEL,
    COMPLIANT_FOLD_CHORD,
    COMPLIANT_FOLD_DEG,
    COMPLIANT_FREE_LINE_SPEED,
    COMPLIANT_JUNCTION_SPEED,
    COMPLIANT_QD_CEILING,
    COMPLIANT_RUN_GAINS,
    CONTACT_SPEED,
    DRIFT_REPLAN_RAD,
    FINGERS_PAST_MODEL_M,
    FREE_LINE_SPEED,
    HOME_SPEED,
    IMPEDANCE_KQ,
    IMPEDANCE_NAMES,
    JOINT_VMAX,
    PLANNER_LIMIT_MARGIN_RAD,
    TCP_OFFSET_M,
    TIP_TO_TOOL_M,
    TRANSIT_SPEED,
    CustomGains,
)
from box_opening.geometry import rotate_about_world_axis
from box_opening.models.container import ContainerPose, attitude_quat
from box_opening.primitives.core import (
    CONTACT_SHIFT_PAD_M,
    ClearMarginFree,
    PlanState,
    _full_world,
    _interaction_world,
    _plan_motion,
    _push_guard_and_verify,
    as_home,
)
from box_opening.runtime import abort, fingers
from box_opening.runtime.guards import GuardSpec
from box_opening.runtime.legs import Kind, Leg, can_merge, merge_groups
from box_opening.runtime.retime import RetimeParams, positions_to_traj, retime_group

REACH_TILTS_DEG = (30, 35, 40, 45)
# run_reach_press's answer where no press plans from where the chair stands, nothing was pressed, and the
# arm rests (or rests but for the wrist the run's own look turned): not the run's end where the engine can
# guide the user's chair (press_demo --guide; no_way_in). press_demo then has the user move the chair,
# finds the box again and comes back here; it never leaves the process as an exit code
NO_WAY_IN = 7
# How far the rest of the gripper stands above the flush lid when the
# fingertip touches the button's centre, by tilt (URDF collision meshes with
# the measured 131 mm fingers; 30 and 45 computed, 35 and 40 interpolated).
# The push must never go deeper than this, or the knuckles press the lid.
# Off centre across the bearing it is less — 3.2 mm at 45 deg 4 mm off (the
# other fingertip's corner): such a push meets the lid, trips its backstop
# and the knob does not pop, which the run reports as a failure (exit 1).
REACH_LID_CLEAR_M = {30: 0.0082, 35: 0.0073, 40: 0.0064, 45: 0.0056}
PUSH_MARGIN_M = 0.0015
# CONTACT_TOOL and REACH_LID_CLEAR_M were measured for this attitude (the
# fingers side by side across the line to the box): another roll puts a
# different part of the hand lowest
REACH_ATTITUDE_RPY_DEG = (180.0, 0.0, 90.0)


def reach_push_m(cfg, tilt_deg):
    """The push's depth at this tilt: the configured bound, or less, so the
    gripper stays PUSH_MARGIN_M clear of the lid."""
    return min(float(cfg.button_travel_m), REACH_LID_CLEAR_M[int(tilt_deg)] - PUSH_MARGIN_M)


# the stroke starts this far above the button (a straight-down press's final
# approach) — and the unload ends there: above a popped knob's 10-25 mm
REACH_START_M = 0.06
# Where a compliant depth press's turn down at the slide's end does not fly,
# the slide carries on straight down at its attitude and the hand turns
# there, the fingertip this far above the button's top, highest first; the
# lowest is depth_press.TOUCH_SLOW_M, where its stroke slows anyway. Out at
# the edge of reach it is the turn's END that fails, not its path: with the
# pads 60 mm above the button the elbow runs out of bend (flatbot 2026-10-28
# 14:28:35, the aimed button r 0.791 az -39: the 15 deg turn reaches
# joint_4 -0.30 at 88% and its last step does not converge; the arm went
# home from the look). 15 mm lower the same turn ends at joint_4 -0.30 and
# the stroke bottoms at -0.68: the stroke goes DOWN, toward the shoulder
# (0.25 above arm_mount), so only the turn's height bounds the reach. The
# turn pivots on the fingertip, the lowest point of the hand at these
# tilts, so nothing comes lower than it (32.7 mm over the lid at 35 mm,
# flatbot's URDF); the box is shut (refuse_open_box), its lid flush.
TURN_LOW_ABOVE_M = (0.045, 0.035)
# Before planning home from over the box, the tool this far above the box's
# padded cuboid (worlds.planned_top_z). The planner's lowest collision
# spheres belong to the gripper's base link, not the fingers (rammp_curobo
# configs/robot_gen3_2f85.yaml: arm_robotiq_85_base_link centres
# (+-0.045, 0, 0.145) and (0, +-0.045, 0.145), r 0.018 + its
# collision_sphere_buffer 0.005), 25 mm past tool_frame and
# HAND_SPHERE_OFF_AXIS_M off its axis. Their lowest point is
# 0.025 cos(lean) + 0.045 sin(lean) + 0.023 below tool_frame: 48 mm with the
# hand straight down, which this leaves 12 mm clear; 67 mm at 30 deg, which
# it leaves 7 mm INSIDE the padded cuboid (2026-10-27 16:23: home refused
# INVALID_START_STATE_WORLD_COLLISION after the clear, then a 15 cm
# back-off). The four are symmetric, so the sin term bounds every lean.
HOME_CLEAR_M = 0.06
# A compliant run's clear (clear_targets) stands that, plus what the hand's
# lean hangs those spheres lower (HAND_SPHERE_OFF_AXIS_M: the robot's body,
# not the scene's), plus CLEAR_EXTRA_M over the padded cuboid, and pulls
# back toward the arm CLEAR_BACK_M as it rises, else REACH_PULLBACK_M.
# Straight up, a hand turned down drives joint_6 into its limit (15:19:
# 0.104 rad, a 1.44 s clear-margin step; 14:33: no line up flew, home was
# refused START_IN_LIMIT_MARGIN and the arm held over the box).
HAND_SPHERE_OFF_AXIS_M = 0.045
CLEAR_EXTRA_M = 0.005
CLEAR_BACK_M = 0.05
# The look pose, pulled back toward the arm from the stroke's start: 15-20 cm
# plans in the full world at both spots, 10 cm does not — the gripper meets
# the padded container cuboid (planner probe 2026-10-22).
REACH_PULLBACK_M = 0.15
# ... and this far above the stroke's start. Level with it the wrist camera
# stood ~0.245 m from the lid (flatbot 2026-10-27 14:04, the scene camera
# placed by its calibration) and the glossy lid and button held depth in
# patches; the looks that had depth on the lid stood ~0.30 m off it (12:58,
# when the scene camera put the lid 9 cm high). 6.5 cm up is ~0.30 m, and
# the slide in, from above the old one, comes no nearer the box.
REACH_LOOK_RISE_M = 0.065
# The wrist's aim puts the button this much nearer the arm than it is, along
# the box's bearing from arm_mount: every aim's point is moved out by it
# (aim_forward), so the press and the grip come down that much farther out,
# and an aim after the press is judged against the first on the same footing
# (owner 2026-10-29: "the camera calibration is slightly off, we need to make
# the arm move just 2 cm forward when pressing the box and gripping the lid so
# it grabs the middle, not the edge"). On 2026-10-29's full runs the wrist's
# look after the press put the button 6-11 mm farther out than the aim the
# press and the grip went by (12:02, 12:03, 12:04; 10:27's 0 mm), and 12:03's
# grip closed on air 11 mm short of it. The look pose and the proof before it
# go by the scene camera's button, as before. 2 cm was too much (owner
# 2026-10-29, after flying it: "2 cm was too much, change it to 1"): 1 cm, as
# the after-looks' 6-11 mm said.
AIM_FORWARD_M = 0.01
# The closed 2F-85's lowest point at these tilts, in tool_frame, with the
# reach attitude's roll (fingers side by side across the line to the box):
# one fingertip's end, past tool_frame like TCP_OFFSET_M straight down.
CONTACT_TOOL = (0.0, -0.009, TCP_OFFSET_M)
# the finger-tip links' midpoint (client.contact_xyz), with the gripper bolted on the flange (contact_from_tips
# takes the run's own description's)
TIP_MID_TOOL = (0.0, 0.0, -TIP_TO_TOOL_M)
# Every guard below judges the gravity-compensated residual. On flatbot's
# recording (kinematics.GravityModel) it stayed under 0.76 Nm on every wrist
# joint through 22 s of motion; the reach lines' own model error is ~0.15.
DRAG_NM = 1.5
# A pull straight down at the fingertip, read off the residual (guards
# CompensatedGuard `hang`): a 0.3-0.5 kg canister (estimated — weigh it) is
# 2.9-4.9 N; the recording's worst residual reads as 1.6-1.7 N moving, and
# 0.5-0.6 N between two readings at rest
HANG_N = 2.5
HANG_STATIC_N = 1.0
STATIC_NM = 0.75  # ... and at rest at the stroke's start, any wrist joint this far off its free-air reading
UNLOAD_CHECK_M = 0.015  # the first stop on the way up: past the button's travel
# The model against the arm, between the rest pose and the look pose: off by
# more than this on any wrist joint (and a sign error is off by twice the
# change) and no guard here can be trusted
GRAVITY_CHECK_NM = 1.0
GRAVITY_CHECK_FRAC = 0.3
LINE_MIN_M = 0.001  # a line shorter than this is not flown: the arm is there
# The re-aim (reach_from_here's move to the aimed button's look pose) turns
# the hand from the attitude it stands at to the aimed one along the line, no
# more than this between two of its waypoints (kinematics.ArmChain.walk), each
# kinematics.STEP_M on and solved from the last. Held at the aimed attitude
# from its first waypoint, its first 2 mm step made the whole turn — the aimed
# button's new bearing and the look's own arrival error — and in that one ~19
# ms interval the driver's quintic asked up to 173 rad/s^2 (93 median) at the
# start of 27 of the 33 way ins recorded 10-29..11-04 (the kparam study 11-05
# and its checks, I-K1/I-M11). Walked so, offline on the 25 of them whose walk
# ends within 1 mrad of the re-aim flown: 17 rad/s^2 median, 32 at most, and a
# way in 0.15 s quicker (median). Where the walk does not solve, the line as
# it flew before
REAIM_STEP_RAD = math.radians(1.0)
BOX_MOVED_M = 0.005  # the re-aimed button this far from the first aim: the press moved the box
BOX_LIFTED_M = 0.008  # ... or its lid this much higher or lower
SCENE_MOVED_M = 0.02  # the scene camera's box this far from where it was before the press


def reach_quat(model, xy, tilt_deg):
    """The press attitude turned to face `xy` — the wrist camera rides above
    the hand, the fingers side by side across the line to the box — with its
    down axis tilted `tilt_deg` away from the arm: the hand leans back."""
    d = math.hypot(xy[0], xy[1])
    q = attitude_quat(model.press_attitude_rpy_deg, math.atan2(xy[1], xy[0]))
    return list(rotate_about_world_axis(q, (xy[1] / d, -xy[0] / d, 0.0), math.radians(tilt_deg)))


def _rot(quat):
    from box_opening.perception.d405 import quat_to_mat

    return np.asarray(quat_to_mat(*quat), float)


def tool_for_contact(contact_xyz, quat):
    """The tool_frame position that puts the fingertip's contact point at
    `contact_xyz` with the hand at `quat`."""
    return [float(v) for v in np.asarray(contact_xyz, float) - _rot(quat) @ np.asarray(CONTACT_TOOL)]


def contact_from_tips(tip_mid_xyz, quat):
    """Where the fingertip's contact point is, from the finger-tip links'
    midpoint the arm measures at a trip (client.contact_xyz). The tip links
    ride the gripper: where the run's description has it further out of the
    flange (the sensor puck) their midpoint is that much further along the
    hand than TIP_MID_TOOL has it (fingers.tip_to_tool_m)."""
    tip_mid = (0.0, 0.0, -fingers.tip_to_tool_m())
    v = _rot(quat) @ (np.asarray(CONTACT_TOOL) - np.asarray(tip_mid))
    return [float(c) for c in np.asarray(tip_mid_xyz, float) + v]


def cpose_for_button(button, yaw, offset):
    """The container pose whose button (from_container with `offset`) is at
    `button`: every world from the aim on holds the box there."""
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = (float(v) for v in offset)
    return ContainerPose(
        xyz=(float(button[0]) - (c * ox - s * oy), float(button[1]) - (s * ox + c * oy), float(button[2]) - oz), yaw=yaw
    )


def unsupported(model):
    """Why this container cannot be pressed reaching out, or None."""
    rpy = tuple(float(v) for v in model.press_attitude_rpy_deg)
    if any(abs(a - b) > 1e-6 for a, b in zip(rpy, REACH_ATTITUDE_RPY_DEG, strict=False)):
        return "its press attitude is %s; the reach-out's fingertip contact and lid clearance were measured for %s" % (
            list(rpy),
            list(REACH_ATTITUDE_RPY_DEG),
        )
    return None


@dataclass
class ReachPlan:
    tilt_deg: int
    quat: list
    button: tuple  # the button top it is aimed at (x, y, z)
    look_xyz: list
    start_xyz: list
    bottom_xyz: list
    look_leg: object  # planned from the joints asked, full world; None for a look plan_reach kept unplanned
    slide_pts: list  # look -> start, the attitude held
    stroke_pts: list  # start -> bottom, straight down; None for a depth plan, which never flies it
    # a depth plan's (plan_reach depth=True, solve_way_in): how the hand turns
    # down from the look pose (depth_press.WayDown) and the compliant press
    # stroke from there (depth_press.StrokePlan)
    down: object = None
    stroke: object = None
    # plan_reach's: the joints its slide and the rest were proven from — the
    # arm's own IK's for the look pose (client.pose_goal_joints), or the
    # planned look's end where that IK found none or the plan ended elsewhere
    # — or, with shortest_walk, the posture quickest_look chose
    look_joints: list = None
    # plan_reach shortest_walk's: how the look's posture was chosen
    # (quickest_look's note, for the run record's reach_plan) — with, under
    # `clear_look`, clear_look's where the IK's posture stood in the body
    # model; None where neither was asked
    posture: dict = None


def _short(e):
    s = str(e)
    return s.split(": ", 1)[-1][:90]


def reach_geometry(model, button, tilt, travel_m):
    """(quat, start, bottom, look) for pressing `button` at `tilt`: the
    hand's attitude, the stroke's start REACH_START_M above the button and
    its bottom travel_m below it (tool_frame, for the fingertip's contact
    point), and the look pose REACH_PULLBACK_M back toward the arm from the
    start and REACH_LOOK_RISE_M above it."""
    bx, by, bz = (float(v) for v in button)
    d = math.hypot(bx, by)
    quat = reach_quat(model, (bx, by), tilt)
    start = tool_for_contact((bx, by, bz + REACH_START_M), quat)
    bottom = tool_for_contact((bx, by, bz - travel_m), quat)
    look = [start[0] - REACH_PULLBACK_M * bx / d, start[1] - REACH_PULLBACK_M * by / d, start[2] + REACH_LOOK_RISE_M]
    return quat, start, bottom, look


def way_in_guard(ctx, chain, top_z=None):
    """What a way-in line re-planned round the chair (kinematics.around_body)
    is held to beside every gate the plain line meets: posture_refusal on
    it — its centre line off the table and out of the box, the margin any
    elbow swung elsewhere keeps (quickest_look) — for the box up to its top
    or `top_z` (the button's or the lid's), whichever is higher. A run with
    no box (ctx.cpose None) takes no re-planned line."""
    top = (0.0, 0.0, -math.inf if top_z is None else float(top_z))
    return lambda pts: posture_refusal(ctx, chain, [pts], top)


def walk_or_turn(ctx, q_look, slide_pts, start_xyz, quat, top_z=None):
    """way_down's way to the hand turned down over the slide's end
    `start_xyz`, no stroke: one walk in from the look pose's joints
    `q_look` (depth_press.walk_down_path), else the turn about the
    fingertip where the slide `slide_pts` ends (depth_press.turn_down_path,
    up to 15 deg short: COMPLIANT_TURN_SHORT_DEG) — where that turn does not
    fly and `top_z` (the button's top, or the lid's) is given, the slide
    carried on straight down to TURN_LOW_ABOVE_M above it and the turn
    there (WayDown slide, start_xyz and above_m: the callers fly that
    slide). The reach-out's lid off comes down to the knob the same way
    (reach_lid_off.solve_grip_way). Each of those lines the chair's body
    model refuses is re-planned round it first (kinematics.around_body,
    held to way_in_guard). Returns (depth_press.WayDown, None) or (None,
    why)."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import around_body
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    chain = approach._chain()
    around = around_body(chain, way_in_guard(ctx, chain, top_z))
    pts, down, short, why_walk = dp.walk_down_path(chain, ctx.model, q_look, start_xyz, quat, **around)
    if pts is not None:
        return dp.WayDown(pts, down, short, True), None
    pts, down, short, why_turn = dp.turn_down_path(
        chain, ctx.model, slide_pts[-1], CONTACT_TOOL, dp.COMPLIANT_TURN_SHORT_DEG, **around
    )
    if pts is not None:
        return dp.WayDown(pts, down, short, False), None
    whys = ["turn after the slide: %s" % why_turn]
    if top_z is not None:
        tip = np.asarray(start_xyz, float) + _rot(quat) @ np.asarray(CONTACT_TOOL)
        for above in TURN_LOW_ABOVE_M:
            if float(tip[2]) <= float(top_z) + above + LINE_MIN_M:
                continue  # the slide already ends this low
            low = tool_for_contact((float(tip[0]), float(tip[1]), float(top_z) + above), quat)
            drop, why = chain.straight_line(slide_pts[-1], low, quat, **around)
            if drop is None:
                whys.append("slid on down to %.0f mm above the button: %s" % (1000 * above, why))
                continue
            pts, down, short, why_turn = dp.turn_down_path(
                chain, ctx.model, drop[-1], CONTACT_TOOL, dp.COMPLIANT_TURN_SHORT_DEG, **around
            )
            if pts is None:
                whys.append("turned %.0f mm above the button: %s" % (1000 * above, why_turn))
                continue
            slide = [list(q) for q in slide_pts] + [list(q) for q in drop[1:]]
            return dp.WayDown(pts, down, short, False, slide, low, above), None
    return None, "walk in: %s; %s" % (why_walk, "; ".join(whys))


def way_down(ctx, cfg, q_look, slide_pts, start_xyz, quat, top_z):
    """How the compliant depth press gets from the look pose's joints
    `q_look` to pressing the button whose top is at `top_z`, solved by the
    arm's own kinematics before anything flies: one walk in from the look
    pose to the hand turned straight down over the slide's end `start_xyz`
    (depth_press.walk_in_down; WayDown walked, its end the stroke's start),
    else the slide `slide_pts` held at `quat`, then the TURN about the
    fingertip (CONTACT_TOOL) where it ends (depth_press.turn_down), up to
    15 deg short of straight down as the compliant press turns
    (depth_press.COMPLIANT_TURN_SHORT_DEG: way_down serves only that
    press) — where that turn does not fly, the slide carried on straight
    down to TURN_LOW_ABOVE_M above the button and the turn there (WayDown
    slide and start_xyz: the callers fly that slide); then the press stroke
    from the hand turned down
    (depth_press.compliant_stroke). Each of those lines is one the runner
    flies (depth_press.line_refusal): a walk it refuses is no walk, and the
    slide and the turn are tried. The aimed button's walk or turn and
    stroke fly as solved, in one execution with the move and the slide
    before them (way_in_legs); only where those legs do not make one
    (_not_one_execution) is each solved again from where the arm stands,
    trying the same leans. Returns (WayDown, StrokePlan, None) or (None,
    None, why)."""
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    chain = approach._chain()
    way, why = walk_or_turn(ctx, q_look, slide_pts, start_xyz, quat, top_z)
    if way is None:
        return None, None, why
    slide = slide_pts if way.slide is None else way.slide  # it turned lower down: the slide carries on to there
    stroke, why = dp.compliant_stroke(
        chain,
        cfg,
        way.pts[-1] if way.pts else slide[-1],
        way.quat,
        top_z,
        **dp.low_top_kw(ctx),
    )
    if stroke is None:
        return None, None, why
    # the walk or the turn passed the runner's gate in turn_walk; the slide
    # before a turn and the stroke fly as legs of their own too
    lines = ([] if way.walked else [("the slide in", slide)]) + [(name, p) for name, p, _speed in stroke.legs]
    for name, line in lines:
        why = dp.line_refusal(chain, line)
        if why is not None:
            return None, None, "%s: %s" % (name, why)
    return way, stroke, None


# A look pose whose wrist stands further than this past everything the arm
# reaches (kinematics.ArmChain.past_reach_m) is refused without asking the
# planner. Where the arm's own IK finds no look the client hands the planner
# the pose, and cuRobo calls a pose reached within 5 mm and 5.7 deg
# (sin(err/2) < 0.05: its MotionGen defaults; rammp-curobo 4fa044d
# planner.py _verify_hold). 5.7 deg swings flatbot's wrist, 0.2875 m back
# from tool_frame, 29 mm: 34 mm in all, so no look it could still call
# reached is refused. 2026-10-28 14:29:19, a box seen at r 1.13 m: the four
# looks' wrists stood 99, 73, 47 and 21 mm past, and the planner answered
# IK_FAIL to each (~1.15 s); 14:29:54 (r 1.04 m): the 30 deg look's 22 mm.
LOOK_PAST_REACH_M = 0.04


# ... and a lid the arm could look at is still out of reach where no press comes down on it: the hand
# turned down as far short of straight down as the compliant press turns at most
# (depth_press.COMPLIANT_TURN_SHORT_DEG's last), its pads on the lid's top, the wrist nearer than this to
# the bound of everything the arm reaches (past_reach_m at or above it; the arm runs out before its
# bound). Flatbot 2026-11-12: lid-sized things 1.03-1.08 m out by the microwave were taken for the box by
# the wrist (20:15:04) and by both cameras (20:19:41) — their look's wrist 33-50 mm "past reach" at the 45
# deg tilt, inside LOOK_PAST_REACH_M's allowance — and each run stopped at "no reach-out press plans" with
# the real box nearer and unlooked for. The same replay as the lean's (flatbot's URDF with the chair and
# its user, lids at 0.316 and 0.357, three bearings): every lid a press reached had this at -27 mm or
# under (0.92 m out at most), every one none reached at -24 or over.
PRESS_PAST_REACH_M = -0.025


def no_way_in(ctx, cfg, runner, args, why, home=False, at=None):
    """No press plans from where the chair stands (`why`, with each tilt's reason): what the run says and
    answers. Flatbot 2026-11-17 16:43: a box 0.79 m out, the slide in swinging the arm wide at two tilts
    and the stroke crossing the user's padding at the two others, and the run "just ended" with the arm
    where its look had left it. The owner: "it should NOT just fail EVER".

    With the engine's guidance (`args.guide`: press_demo --guide) it is no STOP: the line says NO WAY IN,
    the row says the run was guided, and the answer is NO_WAY_IN, on which press_demo has the user move
    the chair and looks again. `home`: the arm stands at the look pose (the aimed button's press did not
    plan): it goes home first, as it always has there, and only an arm that got home is guided from; one
    that did not holds, which is the STOP it was. Without the guidance (a run by hand) everything is as
    it was: the STOP line, the row, exit 1.
    `at`: the lid's top (x, y, z) no press planned for, where that is NOT the place the run's find handed
    this reach (a look again's lid: the wrist's, 16-19 cm from the scene camera's on 2026-11-20). Left
    on ctx.no_way_in_at for press_demo, which hands the engine THAT place: the engine bars the cell
    of the place it is handed, and handed the find's own it barred a cell the lid does not stand in
    and asked "Ready?" with the chair unmoved (review of 2026-11-20). None: the find's own place."""
    guided = bool(getattr(args, "guide", False))
    word = "NO WAY IN" if guided else "STOP"
    ctx.no_way_in = why  # press_demo hands the engine the reason with its request to guide
    ctx.no_way_in_at = None if at is None else tuple(float(v) for v in at)
    if not home:
        log.info("[press_demo] %s: %s; nothing moved" % (word, why))
        runner.note("reach_refused", why=why, **({"guided": True} if guided else {}))
        return NO_WAY_IN if guided else 1
    if guided:
        # noted BEFORE the home: the engine reads a run's rows as they are written, and the home that follows
        # is the arm going to rest for the chair's move, not the run's way home (node.Tracker)
        runner.note("reach_refused", why=why, guided=True)
    homed = _go_home(ctx, cfg, runner, "%s: %s — nothing was pressed" % (word, why))
    if not guided:
        return 1
    if homed:
        return NO_WAY_IN
    log.info("[press_demo] STOP: %s, and the arm did not get home — the arm holds; nothing was pressed" % why[:200])
    return 1


def out_of_reach(model, top_xyz, travel_m=0.015, tilts=None):
    """Whether a lid whose top stands at `top_xyz` is where no reach-out presses it. At every tilt the press
    is tried at (REACH_TILTS_DEG) the look pose's wrist stands more than LOOK_PAST_REACH_M past everything
    the arm reaches (kinematics.ArmChain.past_reach_m), which is what find_reach refuses a tilt for before any
    planner is asked: the arm's own bound, read off its URDF, and what it says is out of reach no joint values
    reach. Or the hand that presses it stands too near that bound at its greatest lean (PRESS_PAST_REACH_M:
    measured on flatbot's arm, no proof). False where no arm chain is known or the geometry cannot be worked
    out (nothing is ruled out on no kinematics)."""
    from box_opening.runtime import approach

    try:
        if not approach.chain_ready()[0]:
            return False
        chain = approach._chain()
        top = [float(v) for v in top_xyz]
        looks = False
        for tilt in REACH_TILTS_DEG if tilts is None else tilts:
            quat, _start, _bottom, look = reach_geometry(model, top, tilt, travel_m)
            if chain.past_reach_m(look, quat) <= LOOK_PAST_REACH_M:
                looks = True
                break
        if not looks:
            return True
        from box_opening.tasks import depth_press as dp  # imports this module: not at the top

        quat, tool = dp.turn_target(model, top, max(dp.COMPLIANT_TURN_SHORT_DEG))
        return bool(chain.past_reach_m([float(v) for v in tool], quat) > PRESS_PAST_REACH_M)
    except Exception:  # noqa: BLE001 - a kinematics problem must never rule a place out
        return False


# A planned look that ends further than this from the joints its press was
# proven from (any joint; a continuous one the short way round) is proven
# again from where it ends, as every look was until 2026-10-28. The
# planner's joint plan ends on its goal (rammp-curobo's smoke test:
# goal_mismatch_rad under 1e-3); its FK-pose fallback inside PlanToJoints
# (3 of 10-28's 72 plans) and the client's PlanToPose end wherever their IK
# lands.
LOOK_END_RAD = 0.01


def _joint_gap(q_end, q):
    """The largest joint difference between `q_end` and `q`, a continuous
    joint the short way round (branches.on_branch)."""
    from box_opening.runtime.branches import on_branch

    return max(abs(a - float(b)) for a, b in zip(on_branch(q_end, q), q, strict=False))


def air_position(env=None):
    """Whether the free air before the press flies in position control (constants.AIR_CONTROL_ENV:
    "position"), the springs only for the press. Unset, or anything else: every leg in the run's own mode,
    as flown on 2026-11-12. Read at each call: a run's environment is its own."""
    return str((os.environ if env is None else env).get(AIR_CONTROL_ENV, "")).strip().lower() == "position"


def as_air(leg, speed):
    """`leg`, free air before the press, flown in position control (air_position): at `speed` of each
    joint's limit at most, easing out of rest at AIR_ACCEL and into it at AIR_DECEL, under no impedance
    gains (legs.can_merge keeps it out of the stroke's execution: one goal flies one mode). Returns it."""
    leg.compliant, leg.gains = False, None
    leg.speed = min(float(getattr(leg, "speed", speed)), float(speed))
    leg.ease = (AIR_ACCEL, AIR_DECEL)
    return leg


def _plan_look(ctx, q_from, look_xyz, quat):
    """The look leg from joints `q_from`, planned as it always has been —
    the pose goal, full world, TRANSIT_SPEED — which the client plans to its
    own IK's joints (client.pose_goal_joints), else hands the planner as a
    pose. Returns (leg, None) or (None, why)."""
    try:
        leg, _st = _plan_motion(
            ctx,
            PlanState(joints=list(q_from), chain=0),
            "reach:look",
            ("pose", look_xyz, quat),
            _full_world(ctx),
            TRANSIT_SPEED,
        )
    except RuntimeError as e:
        return None, _short(e)
    return (as_air(leg, AIR_LOOK_SPEED) if air_position() else leg), None


def _proven(ctx, cfg, chain, tilt, button, geometry, q_look, depth):
    """plan_reach's proof of `tilt` (`geometry`: reach_geometry's quat,
    start, bottom and look for `button`) from the look pose's joints
    `q_look`: (ReachPlan with no look leg yet, None, None) where the slide
    and the stroke — with `depth`, the way down — fly from there (the slide
    and the way down re-planned round the chair where its body model
    refuses them: kinematics.around_body; never the stroke); else
    (None, why, None), or, where the slide flies and the way down does not,
    (None, why, the ReachPlan plan_reach keeps in its `looks`)."""
    from box_opening.runtime.kinematics import around_body

    quat, start, bottom, look = geometry
    q_look = [float(v) for v in q_look]
    slide, why = chain.straight_line(q_look, start, quat, **around_body(chain, way_in_guard(ctx, chain, button[2])))
    if slide is None:
        return None, "the slide in (%s)" % why, None
    if depth:
        down, stroke, why = way_down(ctx, cfg, q_look, slide, start, quat, button[2])
        if down is None:
            kept = ReachPlan(tilt, quat, button, look, start, bottom, None, slide, None, look_joints=q_look)
            return None, "the way down (%s)" % why, kept
        if down.slide is not None:  # it turns lower down: the slide carries on to there
            slide, start = down.slide, down.start_xyz
        return ReachPlan(tilt, quat, button, look, start, bottom, None, slide, None, down, stroke, q_look), None, None
    stroke, why = chain.straight_line(slide[-1], bottom, quat)
    if stroke is None:
        return None, "the stroke (%s)" % why, None
    return ReachPlan(tilt, quat, button, look, start, bottom, None, slide, stroke, look_joints=q_look), None, None


# The look pose's POSTURE (plan_reach shortest_walk, the compliant depth
# press). The 7-joint arm holds the look pose — the same tool pose, the
# same wrist camera view — with its elbow anywhere along a swing about the
# line from its shoulder to its wrist (kinematics.ArmChain.self_motion). The
# client plans the look to the posture quickest to fly to from HOME
# (client.pose_goal_joints: ArmChain.nearest_solution), which minimises the
# one transit to the look and nothing after it. The run then walks between
# the look and the hand turned down over the button 3-4 times — the way in,
# the way back, the grip's way in, a back out — and on 2026-10-29 13:37
# those walks were ~15 s of a 34.5 s run: from that posture each is 1.9-2.4
# rad of joint travel for ~16 cm of the hand's. The elbow swung elsewhere,
# the same walk is shorter. Offline (flatbot's URDF, the compliant run's own
# timing: flown_s, transit_s), the posture quickest_look chooses:
#   10-28 16:23 (r 0.66 m, az -26 deg) walk 2.79 -> 1.79 s, look +0.34 s:
#               2.7 s quicker over the three walks (0.66 s over the one
#               walk a run flies since #109)
#   10-28 15:45 (r 0.75)  walk 3.15 -> 2.16 s, +0.15 s: 2.8 s (0.78 s)
#   10-29 12:04 (r 0.65)  walk 2.79 -> 1.70 s, +0.38 s: 2.9 s (0.79 s)
#   10-29 13:37 (r 0.76), 10-28 14:21 (r 0.73): today's kept — the best
#               other elbow there saves 0.6-0.7 s over three walks, under
#               LOOK_POSTURE_GAIN_S's 1.0 then; over the one walk, under its 0.3
# The candidates: the self-motion walked LOOK_POSTURE_SWING_RAD each way
# from today's posture, one every LOOK_POSTURE_EVERY_RAD, inside the
# planner's joint limits (a goal within PLANNER_LIMIT_MARGIN_RAD of one is
# refused: GOAL_IN_LIMIT_MARGIN), none within LOOK_POSTURE_DEDUP_RAD of
# today's or of one before it. They are ranked by a bound — the transit and
# the walk as straight joint lines at their joint speed caps — and the
# LOOK_POSTURE_PROOFS best are proven as today's is (_proven: the slide and
# the way down, every line one the runner flies), then GUARDED
# (posture_refusal) and timed as flown. The best is taken only where it is
# LOOK_POSTURE_GAIN_S quicker than today's over the transit and
# LOOK_POSTURE_WALKS walks: elsewhere today's posture stands, exactly as it
# was planned before.
LOOK_POSTURE_SWING_RAD = 2.4  # past ~2 rad the look's transit costs more than the walks save
LOOK_POSTURE_EVERY_RAD = 0.3
LOOK_POSTURE_DEDUP_RAD = 0.2  # any joint: closer than this is the same posture
# Only the best-ranked is proven (sweep planning-look-posture-proofs-1): replayed
# on 36 logged looks, the search of 3 stood the arm 0.467 s at HOME to save 0.277 s
# (-0.19 s a run); of 1, 0.208 s (+0.05 s a run), the posture saved 0.258 s
LOOK_POSTURE_PROOFS = 1
# IK time the search may spend (s): no proof is started that the time left
# would not hold at the slowest one so far. Flatbot's Jetson (offline,
# 2026-10-29): the sweep ~0.04 s, the ranking ~0.05, each proof 0.09-0.20
LOOK_POSTURE_BUDGET_S = 0.6
# How much quicker another posture must be, over the transit and the walks,
# for the look to go there (s). The estimate times each walk alone; the
# runner flies it merged into a longer execution (way_in_legs), so a few
# tenths are inside what the estimate cannot tell: at 14:21 and 13:37 the
# best other elbow saved 0.6-0.7 s by it, and the research pass of 10-28
# found no gain at 14:21
# (1.0 against three walks; 0.3 against the one a run flies since #109)
LOOK_POSTURE_GAIN_S = 0.3
# The walks the look's posture is timed over: the way in alone. Since #109 the
# grip goes straight from the press's hold (reach_lid_off.GRIP_FROM_PRESS): the
# way back and the grip's way in from the look pose fly only where that grip misses
LOOK_POSTURE_WALKS = 1
# posture_refusal: the arm's centre line kept this far off the table and
# the box — the links' radius (the Gen3's are ~0.06 m from their joints'
# axes) and 0.03 m more
POSTURE_LINK_RADIUS_M = 0.06
POSTURE_CLEAR_M = POSTURE_LINK_RADIUS_M + 0.03
POSTURE_LINE_STEP_M = 0.02  # the centre line sampled this finely between joint origins
# ArmChain.points' rows: joint_1 .. joint_7's origins, then the tool. The
# shoulder (joint_1 and joint_2) stands where the arm is mounted, below the
# table's top on flatbot (joint_2 0.244 m above arm_mount, the table 0.21),
# whatever the posture: the line is judged from joint_3's origin to
# joint_7's. The hand past joint_7 is not judged: the tool's pose alone puts
# it — the walk's and the stroke's poses are the same from every posture —
# and it must come down over the box, to the lid ~0.10 m above the table.
CENTRE_LINE = (2, 7)  # ArmChain.points rows [2, 7): joint_3 .. joint_7
CENTRE_LINE_NAMES = ("joint_3", "joint_4", "joint_5", "joint_6", "joint_7")
# The look's posture CLEAR of the chair and its user (a body model on:
# approach.body_check, runtime/body). On the chair study's side counter
# (11-06: flatbot's URDF, rammp-deployments 63e7563's layers, the counter
# 0.76 m high) the arm's own IK — the posture quickest to fly to from HOME
# (client.pose_goal_joints) — stood the look's upper arm in the padded box of
# the armrest beside the shoulder (seat/armrest_arm_1) or the lap on 233 of
# the cell-height rows (132 once fix/chair refused the lines in from there):
# a goal the planner refuses, and since approach.goal_refusal one box_opening
# never sends. The same pose held with the elbow swung along its swing
# (kinematics.ArmChain.self_motion) is clear on most of them, often no slower
# to fly to. Offline (study/fixes/lookchair probe2: the 52 cells of both
# 0.76 m side counters whose look was refused, at the 4 tilts) none of the
# 208 IK postures is clear; 194 looks have a clear posture within 5 rad of
# swing, 190 prove from the quickest of them (186 at the first try), and 48
# of the 52 cells have a tilt that does — 40 within LOOK_POSTURE_SWING_RAD's
# 2.4 rad, all 48 within 3.2 (LOOK_CLEAR_SWING_RAD). The clear windows are
# narrow (0.1-0.3 rad of swing at (0.55, 0.30)): the swing is searched every
# SELF_MOTION_STEP_RAD, in ~0.06 s. At (0.50, 0.45) the IK's look stands 0.1
# mm into the unpadded armrest, its transit bound 1.47 s; 1.0 rad along the
# swing it is 36 mm clear of every box, 1.28 s. So where the IK's posture is
# not clear (Body.pose_clear, strict), the look goes to the clear posture
# along its swing whose transit is quickest by the bound, proven as any look
# (_proven) and held to posture_refusal as any elbow swung elsewhere, up to
# LOOK_CLEAR_PROOFS of them (none within LOOK_POSTURE_DEDUP_RAD of one that
# did not prove; clear_look); a look no clear posture proves from is refused.
# Unlike quickest_look's search (LOOK_POSTURE_BUDGET_S), those proofs are not
# cut short by the IK time: whether the look flies at all must not hang on how
# busy the computer is. Cut at 0.6 s, a re-run of (0.60, 0.25) on the 0.86 m
# side counter under load refused it where the sweep had pressed: there its
# first clear posture's way down fails, the second proves. The wrist folded
# the other way (equivalents) is not searched: its half turn of joint_5 and
# joint_7 put its quickest clear posture 3.0-4.5 s behind the IK wrist's in
# the 8 of the first 10 looks probed that have one, and the other 2 have none
# either way.
LOOK_CLEAR_SWING_RAD = 3.2
LOOK_CLEAR_PROOFS = 3
# Of postures this close by the bound (s), the one with the most clearance
# (Body.distance: the arm's spheres to the unpadded boxes) is ranked first
# (_rank_clear), in clear_look and in quickest_look: a tenth of a second is
# inside what the bound can tell of the flown time (no ease in or out), and
# at (0.50, 0.45) it is the difference between 31 mm from the armrest and 36
LOOK_POSTURE_TIE_S = 0.1


def compliant_retime():
    """The profile a compliant run re-times every motion with
    (runtime/runner.py Runner.retime_params for a compliant client — the
    depth press flies only in one): the compliant ease out of rest and into
    it, the wrist's ceiling, the junction ceiling and the fold."""
    return dataclasses.replace(
        RetimeParams(),
        accel=COMPLIANT_ACCEL,
        decel=COMPLIANT_DECEL,
        qd_ceiling=COMPLIANT_QD_CEILING,
        junction_cruise=COMPLIANT_JUNCTION_SPEED,
        fold_deg=COMPLIANT_FOLD_DEG,
        fold_chord=COMPLIANT_FOLD_CHORD,
    )


def flown_s(legs, speed):
    """How long the chained joint paths `legs` take at the cruise fraction
    `speed` as ONE execution under a compliant run's profile (retime_group,
    as Runner._run_motion re-times a merged group): an estimate, rest to
    rest; the runner flies a walk merged into a longer execution."""
    names = ["joint_%d" % (i + 1) for i in range(len(JOINT_VMAX))]
    trajs = [positions_to_traj(names, [[float(v) for v in q] for q in pts]) for pts in legs if len(pts) > 1]
    if not trajs:
        return 0.0
    _traj, info = retime_group(trajs, [float(speed)] * len(trajs), JOINT_VMAX, compliant_retime())
    return float(info["duration_s"])


def _joint_line(a, b, step_rad=0.02):
    """The straight joint-space line from `a` to `b`, a waypoint every
    `step_rad` of the joint that moves most."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(math.ceil(float(np.abs(b - a).max()) / step_rad)))
    return [a + (b - a) * (k / n) for k in range(n + 1)]


def transit_s(q_from, q):
    """The look's transit from `q_from` to `q` (each continuous joint the
    short way round from q_from's planner branch, as the client sends the
    goal: plan_to_joints) as a straight joint line at TRANSIT_SPEED under a
    compliant run's profile — a stand-in for the planner's path, which in an
    empty world is near it, not it."""
    from box_opening.runtime.branches import nearest_branch, planner_branch

    start = planner_branch(q_from)
    return flown_s([_joint_line(start, nearest_branch(q, start))], TRANSIT_SPEED)


def _line_bound_s(a, b, speed):
    """The slowest joint's travel from `a` to `b` over its cruise cap at
    `speed` under a compliant run's profile (RetimeParams.vmax_margin x the
    limit x speed, no faster than COMPLIANT_QD_CEILING): quickest_look's
    ranking, no ease in or out."""
    p = compliant_retime()
    caps = [min(p.vmax_margin * v * float(speed), c) for v, c in zip(JOINT_VMAX, COMPLIANT_QD_CEILING, strict=False)]
    return max(abs(float(x) - float(y)) / c for x, y, c in zip(a, b, caps, strict=False))


def walk_legs(plan):
    """A depth ReachPlan's WALK: the joint paths from its look pose to the
    hand turned down over the button — the walk in, or the slide and the
    turn after it (way_in_legs flies them so)."""
    if plan.down.walked:
        return [plan.down.pts]
    return [plan.slide_pts, plan.down.pts]


def posture_refusal(ctx, chain, legs, button):
    """Why the arm's centre line along the joint paths `legs` comes nearer
    than POSTURE_CLEAR_M to the table or into the box padded by it, or None.
    A MINIMAL GUARD, NOT A COLLISION CHECK: nothing collision-checks the
    plan-free walks, and the planner's world is empty (worlds.py), so an
    elbow swung elsewhere (quickest_look) is held to this before its walk is
    taken. The centre line is ArmChain.points' joint origins from joint_3's
    to joint_7's (CENTRE_LINE) joined by straight lines, sampled every
    POSTURE_LINE_STEP_M at every waypoint; the links' bulk is the margin's
    POSTURE_LINK_RADIUS_M. Not judged: the shoulder, which stands where the
    arm is mounted at every posture, and the hand past joint_7 — the
    gripper, its fingers and the wrist camera — which the tool's poses put
    where they put it from every posture, down over the box. The table:
    ctx.worlds.table_top_z, the scene camera's
    (press_demo.adopt_scene_table), else the base of the scene camera's box
    (ctx.cpose). The box: ctx.cpose with the model's dims — the round
    model's disc a vertical cylinder, any other a cuboid at its yaw — up to
    its top or `button`'s, whichever is higher."""
    worlds, cpose, m = getattr(ctx, "worlds", None), getattr(ctx, "cpose", None), ctx.model
    if cpose is None:
        return "no box to keep the arm out of"
    table_z = getattr(worlds, "table_top_z", None)
    if table_z is None or not math.isfinite(float(table_z)):
        table_z = float(cpose.xyz[2])
    floor = float(table_z) + POSTURE_CLEAR_M
    top = max(float(cpose.xyz[2]) + float(m.dims[2]), float(button[2])) + POSTURE_CLEAR_M
    cx, cy = float(cpose.xyz[0]), float(cpose.xyz[1])
    c, s = math.cos(float(cpose.yaw)), math.sin(float(cpose.yaw))
    for k_leg, pts in enumerate(legs):
        if pts is None or len(pts) == 0:
            continue
        P = np.array([chain.points(q)[CENTRE_LINE[0] : CENTRE_LINE[1]] for q in pts])  # (n, 5, 3)
        n = len(P)
        for j in range(P.shape[1] - 1):  # the segment from row j to row j + 1
            a, b = P[:, j], P[:, j + 1]
            steps = max(1, int(math.ceil(float(np.linalg.norm(b - a, axis=1).max()) / POSTURE_LINE_STEP_M)))
            f = np.linspace(0.0, 1.0, steps + 1)
            S = a[:, None, :] + f[None, :, None] * (b - a)[:, None, :]  # (n, steps + 1, 3)
            low = S[..., 2] < floor
            if low.any():
                i = int(np.argwhere(low)[0][0])
                return (
                    "the centre line %.0f mm above the table between %s and %s (path %d, %.0f%% of the way): "
                    "under the %.0f mm kept"
                    % (
                        1000 * (float(S[i, :, 2].min()) - float(table_z)),
                        CENTRE_LINE_NAMES[j],
                        CENTRE_LINE_NAMES[j + 1],
                        k_leg + 1,
                        100.0 * i / max(1, n - 1),
                        1000 * POSTURE_CLEAR_M,
                    )
                )
            dx, dy = S[..., 0] - cx, S[..., 1] - cy
            if m.round:
                foot = np.hypot(dx, dy) < float(m.dims[0]) / 2.0 + POSTURE_CLEAR_M
            else:
                u, v = c * dx + s * dy, -s * dx + c * dy
                foot = (np.abs(u) < float(m.dims[0]) / 2.0 + POSTURE_CLEAR_M) & (
                    np.abs(v) < float(m.dims[1]) / 2.0 + POSTURE_CLEAR_M
                )
            inside = foot & (S[..., 2] < top)
            if inside.any():
                i = int(np.argwhere(inside)[0][0])
                return (
                    "the centre line between %s and %s inside the box padded %.0f mm (path %d, %.0f%% of the way)"
                    % (
                        CENTRE_LINE_NAMES[j],
                        CENTRE_LINE_NAMES[j + 1],
                        1000 * POSTURE_CLEAR_M,
                        k_leg + 1,
                        100.0 * i / max(1, n - 1),
                    )
                )
    return None


def _swing_postures(chain, q, start, swing_rad=None, every_rad=None, dedup_rad=None):
    """The postures along `q`'s elbow swing (ArmChain.self_motion,
    `swing_rad` each way), one every `every_rad` of it, each written on
    `start`'s branch (nearest_branch) and kept only inside the planner's
    joint limits (PLANNER_LIMIT_MARGIN_RAD: a goal within it is refused)
    and its continuous bound, none within `dedup_rad` (any joint) of `q` or
    of one kept before it: [(number from 1, s, joints)] in self_motion's
    order (`s` how far along the swing). quickest_look's by default — None:
    LOOK_POSTURE_SWING_RAD, LOOK_POSTURE_EVERY_RAD, LOOK_POSTURE_DEDUP_RAD,
    read at the call, as quickest_look always read them (a study sets
    them) —; clear_look's every step of a longer swing, none dropped as
    the same."""
    from box_opening.runtime.branches import CONTINUOUS_JOINTS, PLANNER_CONTINUOUS_LIMIT_RAD, nearest_branch
    from box_opening.runtime.kinematics import SELF_MOTION_STEP_RAD

    swing_rad = LOOK_POSTURE_SWING_RAD if swing_rad is None else float(swing_rad)
    every_rad = LOOK_POSTURE_EVERY_RAD if every_rad is None else float(every_rad)
    dedup_rad = LOOK_POSTURE_DEDUP_RAD if dedup_rad is None else float(dedup_rad)
    every = max(1, int(round(every_rad / SELF_MOTION_STEP_RAD)))
    cands, kept = [], [np.asarray(q, float)]
    for s, p in chain.self_motion(q, swing_rad):
        if int(round(abs(s) / SELF_MOTION_STEP_RAD)) % every:
            continue
        p = np.array(nearest_branch(p, start), float)
        if not chain.within_limits(p, PLANNER_LIMIT_MARGIN_RAD) or any(
            abs(p[i]) > PLANNER_CONTINUOUS_LIMIT_RAD for i in CONTINUOUS_JOINTS
        ):
            continue
        if any(float(np.abs(p - u).max()) < dedup_rad for u in kept):
            continue
        kept.append(p)
        cands.append((len(cands) + 1, s, p))
    return cands


def _rank_clear(rows, clearance=None):
    """`rows` [(bound, number, s, joints)] in the order they are tried: by
    the bound, quickest first, except that of the rows within
    LOOK_POSTURE_TIE_S of the quickest left, the one with the most
    `clearance` (number -> m: Body.distance) goes first, and so on down
    each such group. No clearance (no body model): by the bound alone, a
    tie in self_motion's order, as before there was one."""
    rest = sorted(rows, key=lambda r: r[0])  # stable: a tie keeps self_motion's order
    if not clearance:
        return rest
    out = []
    while rest:
        near = rest[0][0] + LOOK_POSTURE_TIE_S
        group = [r for r in rest if r[0] <= near]
        rest = [r for r in rest if r[0] > near]
        out += sorted(group, key=lambda r: -clearance.get(r[1], 0.0))
    return out


def _clear_of_body(check, cands):
    """The `cands` [(number, s, joints)] whose joints stand clear of the body
    model `check` (Body.pose_clear: strictly, a goal), and each one's
    clearance (number -> m, Body.distance to the unpadded boxes); with no
    body model, all of them and no clearance."""
    if check is None or not cands:
        return list(cands), {}
    clear = [c for c in cands if check.pose_clear([float(v) for v in c[2]])]
    if not clear:
        return [], {}
    m = check.distance(np.array([c[2] for c in clear], float)).m
    return clear, {c[0]: float(d) for c, d in zip(clear, m, strict=True)}


def clear_look(ctx, cfg, chain, check, tilt, button, geometry, q_ik, q_from, depth):
    """The look pose's posture clear of the body model `check` (the LOOK
    POSTURE CLEAR comment above), where the arm's IK put it at `q_ik`, not
    clear: of the postures along q_ik's swing (_swing_postures: every
    SELF_MOTION_STEP_RAD, LOOK_CLEAR_SWING_RAD each way) that are clear,
    ranked by their transit's bound from `q_from` (_line_bound_s at
    TRANSIT_SPEED; _rank_clear, the most clearance first among equally
    quick ones), the first that proves (_proven at `tilt`, `geometry`:
    reach_geometry's for `button`) and passes posture_refusal along its walk
    and stroke (`depth`; else its slide and stroke) — up to
    LOOK_CLEAR_PROOFS of them, none within LOOK_POSTURE_DEDUP_RAD of one
    already tried, however long the IK takes (not LOOK_POSTURE_BUDGET_S:
    the look flies or not by the arm, not the computer's load). Returns
    (ReachPlan or None, why,
    the kept plan _proven returns — its slide flies, its way down does not
    — or None, the note: `ik_mm` / `ik_box` how far the IK's posture stands
    from the nearest box (Body.distance: < 0 inside the unpadded box),
    `swing_rad` and `clear_mm` the chosen posture's, `candidates`, `clear`,
    `proven`, `refused` (why, by number), `ik_s`)."""
    from box_opening.runtime.branches import planner_branch
    from box_opening.runtime.kinematics import SELF_MOTION_STEP_RAD

    t0 = time.monotonic()
    start = planner_branch(q_from)
    d_ik = check.distance([float(v) for v in q_ik])
    cands = _swing_postures(chain, q_ik, start, LOOK_CLEAR_SWING_RAD, SELF_MOTION_STEP_RAD, 0.0)
    clear, clearance = _clear_of_body(check, cands)
    ranked = _rank_clear([(_line_bound_s(start, q, TRANSIT_SPEED), n, s, q) for n, s, q in clear], clearance)
    note = {
        "ik_mm": round(1000 * d_ik.m, 1),
        "ik_box": d_ik.box,
        "swing_rad": None,
        "clear_mm": None,
        "candidates": len(cands),
        "clear": len(clear),
        "proven": 0,
        "refused": {},
    }
    plan, why, kept, tried = None, None, None, []
    for _bound, number, s, q in ranked:
        if len(tried) >= LOOK_CLEAR_PROOFS:
            break
        if any(float(np.abs(q - u).max()) < LOOK_POSTURE_DEDUP_RAD for u in tried):
            continue  # the same posture as one that did not prove
        tried.append(q)
        alt, why, kept_alt = _proven(ctx, cfg, chain, tilt, button, geometry, [float(v) for v in q], depth)
        if alt is not None:
            legs = walk_legs(alt) + [p for _n, p, _s in alt.stroke.legs] if depth else [alt.slide_pts, alt.stroke_pts]
            why = posture_refusal(ctx, chain, legs, button)
            alt = alt if why is None else None
        if kept is None:
            kept = kept_alt
        if alt is None:
            note["refused"][str(number)] = why
            continue
        note.update(proven=1, swing_rad=round(s, 2), clear_mm=round(1000 * clearance[number], 1))
        plan = alt
        break
    note["ik_s"] = round(time.monotonic() - t0, 3)
    if plan is None:
        why = "the arm's IK stands it %.0f mm from %s, and %s" % (
            1000 * d_ik.m,
            d_ik.box,
            "no posture along its elbow's swing is clear of the chair and user"
            if not clear
            else "no clear posture along its elbow's swing proves: %s" % "; ".join(note["refused"].values()),
        )
    return plan, why, kept, note


def quickest_look(ctx, cfg, chain, tilt, button, geometry, q_from, plan):
    """plan_reach shortest_walk's posture for the look pose: of the arm's
    postures holding it (the LOOK POSTURE comment above), the one whose
    look and walks are quickest, where that is LOOK_POSTURE_GAIN_S quicker
    than today's — `plan`, the depth ReachPlan proven from the joints the
    client plans the look to (client.pose_goal_joints), or the clear
    posture clear_look put in their place — else `plan` itself. Every
    other posture is proven as `plan` was (_proven at `tilt`, `geometry`:
    reach_geometry's for `button`, from the posture) and must pass
    posture_refusal along its walk and its stroke; `plan` is not held to
    it, as it never was. With a body model (approach.body_check) only
    postures clear of it are weighed, and of equally quick ones the one
    with the most clearance is proven first (_rank_clear). Returns (the
    ReachPlan, the note: `chosen` 0 for today's posture, else its number
    among the candidates in self_motion's order, `swing_rad` how far along
    the elbow's swing it stands, `joint_gap_rad` its largest joint
    difference from today's; `walk_s` / `walk_s_today` and `transit_s` /
    `transit_s_today` as flown_s and transit_s time them, `saved_s` over
    the transit and LOOK_POSTURE_WALKS walks; `candidates`, `proven` and
    `refused` (why, by number) — with a body model `clear`, how many of the
    candidates are, and `clear_mm`, the chosen posture's clearance —;
    `ik_s` the time it took)."""
    from box_opening.runtime import approach
    from box_opening.runtime.branches import planner_branch

    t0 = time.monotonic()
    start = planner_branch(q_from)
    q_today = np.asarray(plan.look_joints, float)
    walk0, transit0 = flown_s(walk_legs(plan), COMPLIANT_FREE_LINE_SPEED), transit_s(start, q_today)
    best = (transit0 + LOOK_POSTURE_WALKS * walk0, 0, 0.0, plan, walk0, transit0)
    check = approach.body_check()
    every = _swing_postures(chain, q_today, start)
    cands, clearance = _clear_of_body(check, every)
    # ranked by the bound, each posture's walk ending where today's turns the hand down
    R_end, t_end = chain.fk(next(p[-1] for p in reversed(walk_legs(plan)) if len(p)))
    ranked = []
    for number, s, q in cands:
        end = chain.solve_pose(q, t_end, R_end)
        if end is not None:
            bound = _line_bound_s(start, q, TRANSIT_SPEED) + LOOK_POSTURE_WALKS * _line_bound_s(
                q, end, COMPLIANT_FREE_LINE_SPEED
            )
            ranked.append((bound, number, s, q))
    ranked = _rank_clear(ranked, clearance)
    proven, refused, slowest = 0, {}, 0.0
    for _bound, number, s, q in ranked[:LOOK_POSTURE_PROOFS]:
        if time.monotonic() - t0 + slowest > LOOK_POSTURE_BUDGET_S:
            refused[number] = "not proven: the IK time left (LOOK_POSTURE_BUDGET_S)"
            continue
        t1 = time.monotonic()
        alt, why, _kept = _proven(ctx, cfg, chain, tilt, button, geometry, [float(v) for v in q], True)
        if alt is not None:
            why = posture_refusal(ctx, chain, walk_legs(alt) + [p for _name, p, _speed in alt.stroke.legs], button)
        slowest = max(slowest, time.monotonic() - t1)
        if why is not None:
            refused[number] = why
            continue
        proven += 1
        walk, transit = flown_s(walk_legs(alt), COMPLIANT_FREE_LINE_SPEED), transit_s(start, q)
        est = transit + LOOK_POSTURE_WALKS * walk
        if est < best[0]:
            best = (est, number, s, alt, walk, transit)
    _est, number, s, chosen, walk, transit = best
    if number and best[0] > transit0 + LOOK_POSTURE_WALKS * walk0 - LOOK_POSTURE_GAIN_S:
        number, s, chosen, walk, transit = 0, 0.0, plan, walk0, transit0
    note = {
        "chosen": number,
        "swing_rad": round(s, 2),
        "joint_gap_rad": round(float(np.abs(np.asarray(chosen.look_joints, float) - q_today).max()), 3),
        "walk_s": round(walk, 2),
        "walk_s_today": round(walk0, 2),
        "transit_s": round(transit, 2),
        "transit_s_today": round(transit0, 2),
        "saved_s": round((transit0 + LOOK_POSTURE_WALKS * walk0) - (transit + LOOK_POSTURE_WALKS * walk), 2),
        "candidates": len(every),
        "proven": proven,
        "refused": {str(k): v for k, v in refused.items()},
        "ik_s": round(time.monotonic() - t0, 3),
    }
    if check is not None:
        note["clear"] = len(cands)
        note["clear_mm"] = round(1000 * check.distance([float(v) for v in chosen.look_joints]).m, 1)
    return chosen, note


def _plan_look_to(ctx, q_from, q_look):
    """The look leg from joints `q_from` to the posture `q_look`
    (quickest_look's), planned as a joint goal — full world, TRANSIT_SPEED,
    as _plan_look's — which the client sends on the start's branch and
    takes back only where it ends there (plan_to_joints). Returns (leg,
    None) or (None, why)."""
    try:
        leg, _st = _plan_motion(
            ctx,
            PlanState(joints=list(q_from), chain=0),
            "reach:look",
            ("joints", [float(v) for v in q_look]),
            _full_world(ctx),
            TRANSIT_SPEED,
        )
    except RuntimeError as e:
        return None, _short(e)
    return (as_air(leg, AIR_LOOK_SPEED) if air_position() else leg), None


def plan_reach(ctx, cfg, button, q_from, tilts=REACH_TILTS_DEG, depth=False, looks=None, shortest_walk=False):
    """The smallest tilt whose slide and stroke the arm's own kinematics
    can fly as straight lines from its look pose, and whose look pose plans
    (full world, from `q_from`). The way back out retraces both. `depth`
    (the compliant depth press): no tilted stroke — that press never flies
    it — but the hand must turn down from the look pose over the slide and
    stroke from there (way_down); a tilt whose look pose and slide solve but
    whose way down does not is passed over, and appended to `looks` (a
    list) with no `down`. `depth` and `shortest_walk` (the proof before the
    look, from HOME): the tilt proven, its look goes to the posture whose
    walks are quickest where that is LOOK_POSTURE_GAIN_S quicker
    (quickest_look; ReachPlan.posture says which), planned as a joint goal
    (_plan_look_to) — and to today's, as always, where that does not plan.

    Each tilt is proven from the joints the client plans its look pose to
    (client.pose_goal_joints: the arm's own IK) before the planner is asked
    for anything, and only the first that proves is planned, with the
    request its look has always gone with (_plan_look). On 2026-10-28
    14:28:13 four looks were planned, 0.15-0.17 s each, and no way down flew
    from any of them. A look the arm's IK solved is kept in `looks`
    unplanned (look_leg None; plan_shifted_look plans the one that flies).
    A planned look that ends off the joints it was proven from
    (LOOK_END_RAD) is proven again from its end. Where the arm's IK solves
    no look the pose goes to the planner, and its plan is proven from where
    it ends, as always — unless the look stands past everything the arm
    reaches (LOOK_PAST_REACH_M). With a body model (approach.body_check),
    a look whose IK posture is not clear of it goes to the clear posture
    clear_look proves (ReachPlan.posture's `clear_look` says which), planned
    as a joint goal — the pose would go to the IK's again — or, where none
    proves, that tilt is refused. Returns (ReachPlan, None) or (None,
    why)."""
    from box_opening.runtime import approach
    from box_opening.runtime.client import pose_goal_joints

    chain = approach._chain()
    check = approach.body_check()
    bx, by, bz = (float(v) for v in button)
    refused = []
    for tilt in tilts:
        geometry = reach_geometry(ctx.model, button, tilt, cfg.travel_m)
        quat, _start, _bottom, look = geometry
        try:
            past = chain.past_reach_m(look, quat)
        except Exception:  # noqa: BLE001 - a kinematics problem must never refuse a look: it is planned as always
            past = None
        if past is not None and past > LOOK_PAST_REACH_M:  # no IK solves it, the arm's own or the planner's
            refused.append("%d deg: the look pose (its wrist %.0f mm past the arm's reach)" % (tilt, 1000 * past))
            continue
        q_look, leg = pose_goal_joints(look, quat, list(q_from)), None  # as _plan_look's PlanState hands it
        if q_look is None:  # the pose to the planner, as the client hands it: proven from where its plan ends
            leg, why = _plan_look(ctx, q_from, look, quat)
            if leg is None:
                refused.append("%d deg: the look pose (%s)" % (tilt, why))
                continue
            q_look = leg.goal_joints
        swung = None  # clear_look's note: the IK's posture is in the body model, the look goes to a clear one
        if leg is None and check is not None and not check.pose_clear([float(v) for v in q_look]):
            plan, why, kept, swung = clear_look(
                ctx, cfg, chain, check, tilt, (bx, by, bz), geometry, q_look, q_from, depth
            )
            if kept is not None:
                kept.posture = {"chosen": 0, "clear_look": swung}  # its look_joints are no IK's: a joint goal
            if plan is None:
                why = "the look pose (%s)" % why
            else:
                q_look = plan.look_joints
                log.info(
                    "  NOTE reach:look at %d deg: the arm's IK stands the look %.0f mm from %s — it goes to the same "
                    "pose with the elbow swung %.1f rad along its swing, %.0f mm clear of the chair and user"
                    % (tilt, swung["ik_mm"], swung["ik_box"], swung["swing_rad"], swung["clear_mm"])
                )
        else:
            plan, why, kept = _proven(ctx, cfg, chain, tilt, (bx, by, bz), geometry, q_look, depth)
        posture = None if swung is None else {"chosen": 0, "clear_look": swung}
        if plan is not None and leg is None:  # the first tilt that proves: the one look planned
            if depth and shortest_walk:
                today = plan
                try:
                    plan, posture = quickest_look(ctx, cfg, chain, tilt, (bx, by, bz), geometry, q_from, plan)
                except Exception as e:  # noqa: BLE001 - a kinematics problem never costs the look: today's posture
                    plan, posture = today, {"chosen": 0, "error": _short(e)}
                if swung is not None:
                    posture["clear_look"] = swung
                if posture["chosen"]:
                    # the client takes a joint plan back only where it ends within PLAN_END_RAD (LOOK_END_RAD)
                    # of its goal, so the proof below is never made again from elsewhere unguarded
                    leg, why_leg = _plan_look_to(ctx, q_from, plan.look_joints)
                    if leg is None:  # today's posture, planned as it always was
                        log.info(
                            "  NOTE reach:look at %d deg: the quicker posture's look does not plan (%s) — the look "
                            "goes to today's" % (tilt, why_leg)
                        )
                        posture = dict(
                            posture,
                            chosen=0,
                            swing_rad=0.0,
                            joint_gap_rad=0.0,
                            walk_s=posture["walk_s_today"],
                            transit_s=posture["transit_s_today"],
                            saved_s=0.0,
                            not_planned={str(posture["chosen"]): why_leg},
                        )
                        plan = today
                    q_look = plan.look_joints
            if leg is None and swung is not None:  # the clear posture: as a pose, the look would go to the IK's
                leg, why_leg = _plan_look_to(ctx, q_from, q_look)
            elif leg is None:
                leg, why_leg = _plan_look(ctx, q_from, look, quat)
            if leg is None:
                plan, why = None, "the look pose (%s)" % why_leg
            else:
                gap = _joint_gap(leg.goal_joints, q_look)
                if gap > LOOK_END_RAD:
                    log.info(
                        "  NOTE reach:look at %d deg: planned to end %.3f rad from the joints its press was proven "
                        "from — proven again from there" % (tilt, gap)
                    )
                    plan, why, kept = _proven(ctx, cfg, chain, tilt, (bx, by, bz), geometry, leg.goal_joints, depth)
        if plan is None:
            refused.append("%d deg: %s" % (tilt, why))
            if kept is not None and looks is not None:
                kept.look_leg = leg  # None where it was not planned
                looks.append(kept)
            continue
        plan.look_leg = leg
        plan.posture = posture
        return plan, None
    return None, "; ".join(refused)


# Where the compliant depth press does not reach the scene camera's button,
# the look still flies when it reaches the button this far off it — toward
# the arm, or to either side (_shifted_buttons): the aim, not the scene
# camera, puts the button the press goes to. On 2026-10-27 the four aims
# put the button 12-23 mm from the scene camera's (14:33, 15:19, 15:34,
# 16:23), each 11-22 mm to its right and up to 11 mm nearer the arm.
# Refusing on the scene button alone at the edge of reach refuses boxes the
# aim brings into reach; two such were found offline (flatbot's URDF): the
# scene's button at az -22.0 deg, r 0.700 m with the aim's at -23.6, 0.692,
# and at r 0.766, az -15 with the aim's at 0.757, -16.6.
# 0: none is asked, the scene camera's button alone is proven. Offline (the
# reach study 11-05, I-K6/M21: flatbot's URDF, each placement aimed at with
# the 46 aim shifts recorded 10-27..11-03), the 30 mm shift pressed no more
# boxes than none — 0.593 of the placements against 0.592 — but stopped twice
# as many after the look had flown, no press reaching the aimed button: 9.7 %
# against 4.6 %. Of the 18 placements near the edge of reach only the shift
# let the look fly at, 87 % stopped after it.
PROOF_SHIFT_M = 0.0
SHIFTED = ("nearer the arm", "to its left", "to its right")  # _shifted_buttons' order, seen from the arm


def _shifted_buttons(button, m):
    """Three buttons at `button`'s height: `m` toward the arm along its
    bearing, and `m` to either side across it (SHIFTED's order)."""
    bx, by, bz = (float(v) for v in button)
    d = math.hypot(bx, by)
    ux, uy = bx / d, by / d
    return [(bx - m * ux, by - m * uy, bz), (bx - m * uy, by + m * ux, bz), (bx + m * uy, by - m * ux, bz)]


def shifted_way_down(ctx, cfg, look, button, m=PROOF_SHIFT_M):
    """For a scene button no tilt presses (plan_reach depth=True): whether
    the press reaches one of _shifted_buttons from `look` — the smallest
    tilt whose look pose and slide solved (plan_reach's `looks`) — the slide
    from its look joints (look_joints: those it was proven from, planned or
    not) straight to that button's start at its tilt, then way_down.
    Returns (SHIFTED's name, None) for the first that does, or (None,
    why); with `m` 0, at once: the scene camera's button itself, which
    plan_reach did not reach, is not proven again."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import around_body

    if m <= 0:
        return None, "no button off it is asked (PROOF_SHIFT_M 0)"
    chain = approach._chain()
    q = look.look_joints
    whys = []
    for name, b in zip(SHIFTED, _shifted_buttons(button, m), strict=False):
        quat, start, _bottom, _look = reach_geometry(ctx.model, b, look.tilt_deg, cfg.travel_m)
        slide, why = chain.straight_line(q, start, quat, **around_body(chain, way_in_guard(ctx, chain, b[2])))
        if slide is None:
            whys.append("%.0f mm %s: the slide in (%s)" % (1000 * m, name, why))
            continue
        down, _stroke, why = way_down(ctx, cfg, q, slide, start, quat, b[2])
        if down is None:
            whys.append("%.0f mm %s: the way down (%s)" % (1000 * m, name, why))
            continue
        return name, None
    return None, "; ".join(whys)


def plan_shifted_look(ctx, cfg, looks, button, q_from, m=PROOF_SHIFT_M):
    """For a scene button no tilt presses (plan_reach depth=True): the press
    to one of _shifted_buttons from the smallest tilt of its `looks`
    (shifted_way_down, as it always was asked), and that look's leg,
    planned from `q_from` only once the press reaches — plan_reach plans
    none of them, so a box nothing presses costs the planner nothing
    (14:28:12 2026-10-28: four looks planned, none pressed from). Where the
    press reaches but the look does not plan, the next look is asked in its
    place, as plan_reach passes over a look that does not plan; where the
    press does not reach, and with `m` 0 (shifted_way_down), the search
    ends there, unplanned. Until
    2026-10-28 a look that did not plan was never kept, so the next one was
    asked: a kept look that would not have planned now stops the run where
    a larger tilt's press might have flown — knowing would cost a plan on
    every such stop. One planned to end off the joints it was proven from
    (LOOK_END_RAD) is proven again from where it ends. Returns (the
    ReachPlan with its look leg planned, SHIFTED's name, None) or (None,
    None, why)."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import around_body

    whys = []
    for look in looks:
        near, why = shifted_way_down(ctx, cfg, look, button, m)
        if near is None:
            return None, None, "; ".join(whys + ["at %d deg: %s" % (look.tilt_deg, why)])
        leg = look.look_leg
        if leg is None:
            if (look.posture or {}).get("clear_look") is not None:  # a posture clear_look chose: no IK's
                leg, why = _plan_look_to(ctx, q_from, look.look_joints)
            else:
                leg, why = _plan_look(ctx, q_from, look.look_xyz, look.quat)
            if leg is None:
                whys.append(
                    "at %d deg the press reaches it %.0f mm %s, but the look pose does not plan (%s)"
                    % (look.tilt_deg, 1000 * m, near, why)
                )
                continue
        gap = _joint_gap(leg.goal_joints, look.look_joints)
        if gap > LOOK_END_RAD:
            log.info(
                "  NOTE reach:look at %d deg: planned to end %.3f rad from the joints its press was proven from — "
                "proven again from there" % (look.tilt_deg, gap)
            )
            q = [float(v) for v in leg.goal_joints]
            chain = approach._chain()
            guard = way_in_guard(ctx, chain, look.button[2])
            slide, why = chain.straight_line(q, look.start_xyz, look.quat, **around_body(chain, guard))
            if slide is None:
                whys.append("at %d deg, planned %.3f rad off: the slide in (%s)" % (look.tilt_deg, gap, why))
                continue
            look = dataclasses.replace(look, slide_pts=slide, look_joints=q)
            near, why = shifted_way_down(ctx, cfg, look, button, m)
            if near is None:
                return None, None, "; ".join(whys + ["at %d deg, planned %.3f rad off: %s" % (look.tilt_deg, gap, why)])
        return dataclasses.replace(look, look_leg=leg), near, None
    return None, None, "; ".join(whys)


@dataclass
class WayIn:
    """The compliant depth press's way in for the aimed button, from where
    the arm stands (solve_way_in): the MOVE to its look pose ([] when there),
    reach_from_here's ReachPlan, how the hand turns down (WayDown), the
    slide before the turn (None when the way down is walked) and the press
    stroke (StrokePlan). Flown with the sight (fly_press_way_in), `stroke`
    is the stroke that flew and `sighted` the button's xy the sight put it
    at where it was followed; else None. `sight`: the look pose's choice of
    the sight (_sight_at_look), flown once."""

    move: list
    plan: ReachPlan
    down: object
    slide: list
    stroke: object
    sighted: tuple = None
    # the sight before the press as the look pose decided it (_sight_at_look), for fly_press_way_in to fly once: a
    # SightChoice (its sight, or none and why); None: fly_press_way_in decides, as before
    sight: object = None


def solve_way_in(ctx, cfg, button, tilt, q_from):
    """The aimed button's whole way in at `tilt` from joints `q_from`, before
    the arm moves toward it: reach_from_here's lines (the move to the look
    pose — one the runner flies, depth_press.line_refusal — and the slide),
    then way_down from the look pose. Returns (WayIn, None, None) or (None,
    why, kind): kind 'lines' when the lines do not fly (the planner may plan
    the move instead), 'down' when the way down does not."""
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp

    move, plan, why = reach_from_here(ctx, cfg, button, tilt, need_stroke=False, q=q_from)
    if plan is None:
        return None, why, "lines"
    why = dp.line_refusal(approach._chain(), move)
    if why is not None:
        return None, "the move to its look pose (%s)" % why, "lines"
    down, stroke, why = way_down(
        ctx, cfg, move[-1] if move else q_from, plan.slide_pts, plan.start_xyz, plan.quat, float(button[2])
    )
    if down is None:
        return None, "the way down (%s)" % why, "down"
    plan.down, plan.stroke = down, stroke
    if down.slide is not None:  # it turns lower down: the slide carries on to there
        plan.slide_pts, plan.start_xyz = down.slide, down.start_xyz
    return WayIn(move, plan, down, None if down.walked else plan.slide_pts, stroke), None, None


def reach_from_here(ctx, cfg, button, tilt, need_stroke=True, q=None):
    """The reach for `button` at `tilt` as plan-free lines from where the arm
    stands (`q`, else the arm's joints): a MOVE to its look pose (the
    re-aim), turning the hand to its attitude on the way (REAIM_STEP_RAD),
    then the slide and the stroke (not solved without `need_stroke`: the
    depth press flies its own). The move and the slide the chair's body
    model refuses are re-planned round it first (kinematics.around_body,
    held to way_in_guard); the stroke never is. Returns (move points — []
    when already there —, ReachPlan with no look_leg, None) or (None, None,
    why)."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import MAX_STEP_RAD, STEP_M, around_body

    chain = approach._chain()
    quat, start, bottom, look = reach_geometry(ctx.model, button, tilt, cfg.travel_m)
    q = ctx.client.joints() if q is None else [float(v) for v in q]
    around = around_body(chain, way_in_guard(ctx, chain, button[2]))
    _R, t = chain.fk(q)
    if float(np.linalg.norm(np.asarray(look, float) - np.asarray(t, float))) < LINE_MIN_M:
        move, q_look = [], q
    else:
        move, why = chain.walk(
            q, look, quat, step_m=STEP_M, step_rad=REAIM_STEP_RAD, max_step_rad=MAX_STEP_RAD, **around
        )
        if move is None:  # the line as it flew before, at the new attitude from its first step
            move, why = chain.straight_line(q, look, quat, **around)
        if move is None:
            return None, None, "the move to its look pose (%s)" % why
        q_look = move[-1]
    slide, why = chain.straight_line(q_look, start, quat, **around)
    if slide is None:
        return None, None, "the slide in (%s)" % why
    stroke = None
    if need_stroke:
        stroke, why = chain.straight_line(slide[-1], bottom, quat)
        if stroke is None:
            return None, None, "the stroke (%s)" % why
    return (
        move,
        ReachPlan(int(tilt), quat, tuple(float(v) for v in button), look, start, bottom, None, slide, stroke),
        None,
    )


def line_leg(ctx, name, pts, quat, speed, guard, world, verify=None, chain=0):
    """A plan-free straight-line leg through joint waypoints `pts` (the arm's
    own kinematics, runtime/kinematics.straight_line). The runner never
    re-plans it (Leg.plan_free)."""
    from box_opening.runtime import approach

    _R, t = approach._chain().fk(pts[-1])
    world_name, world_path = world
    return Leg(
        name=name,
        kind=Kind.MOTION,
        traj=approach.line_trajectory(ctx.client.joint_names, pts),
        speed=float(speed),
        guard=guard,
        world=world_name,
        world_path=str(world_path),
        chain=chain,
        target=("pose", [float(v) for v in t], list(quat)),
        goal_joints=[float(v) for v in pts[-1]],
        verify=verify,
        plan_s=0.0,
        plan_free=True,
    )


def way_in_legs(ctx, cfg, way, air=None):
    """The compliant depth press's way in (`way`, solve_way_in's) as the
    legs of ONE execution, in this order, the empty ones left out:
    'reach:re-aim' (way.move, turning to the plan's attitude on the way);
    'reach:slide-in', the walk turning down when the way down is walked,
    else the slide at the plan's attitude, then 'depth:turn' in place; then
    the press stroke
    (way.stroke.legs: 'depth:approach' at press_speed, 'depth:press' at
    TOUCH_SPEED). The free-air lines fly at free_line_speed (a compliant
    run's COMPLIANT_FREE_LINE_SPEED). Each starts at the last waypoint of
    the one before — solve_way_in chains them — and every one is unguarded
    under depth_press.COMPLIANT_GAINS (compliant_line): the one gains spec
    legs.can_merge asks of one execution, and the spring the press is
    modelled on. Where the slide in or the turn meets 'depth:approach' the
    joints fold back while the hand still turns: that leg is marked a fold
    (Leg.fold), which the re-timer flows through (COMPLIANT_FOLD_DEG). `cfg`
    is the press config the stroke was solved with (its press_speed is in
    way.stroke). `air`: whether its free-air lines fly in position control
    (as_air), the stroke alone on its spring: None, as the run is set
    (air_position: the press's way in); False for a way whose flight stays
    one motion in the impedance whatever the run's setting (the grip's way
    down to the knob, reach_lid_off.take_lid_off)."""
    from box_opening.tasks import depth_press as dp

    # Their world is a label: a plan-free line is never planned, re-planned
    # or collision-checked against it (line_leg builds it, Runner._replan_group
    # refuses plan-free legs, push_name only writes a YAML). "full" only
    # satisfies Runner._refusal's spec §6 rule that an unguarded leg faster
    # than CONTACT_SPEED be labelled full or bench.
    world = _full_world(ctx)
    fast = free_line_speed(ctx)
    lines = [("reach:re-aim", way.move, way.plan.quat, fast)]
    if way.down.walked:
        lines.append(("reach:slide-in", way.down.pts, way.down.quat, fast))
    else:
        lines += [("reach:slide-in", way.slide, way.plan.quat, fast), ("depth:turn", way.down.pts, way.down.quat, fast)]
    lines += [(name, pts, way.stroke.quat, speed) for name, pts, speed in way.stroke.legs]
    legs = [
        dp.compliant_line(ctx, name, pts, quat, speed, world)
        for name, pts, quat, speed in lines
        if pts is not None and len(pts) > 0
    ]
    for leg in legs[1:]:
        leg.fold = leg.name == "depth:approach"
    if air_position() if air is None else air:
        # the free air in position control, the stroke on its spring as ever: two executions, the arm at
        # rest between them while the driver changes mode (fly_way_in), so no fold flows into the stroke
        stroke = {name for name, _pts, _speed in way.stroke.legs}
        for leg in legs:
            if leg.name not in stroke:
                as_air(leg, AIR_LINE_SPEED)
            leg.fold = False
    return legs


def way_in_parts(legs):
    """The way in's legs (way_in_legs) as the executions they fly in: [all of them], or, their free air
    in position control (air_position), [the free air, the stroke]. None where they merge any other way."""
    groups = merge_groups(legs)
    if len(groups) == 1:
        return groups
    if (
        len(groups) == 2
        and all(g.compliant is False for g in groups[0])
        and all(g.compliant is None for g in groups[1])
    ):
        return groups
    return None


# With the free air in position, the hold that puts the driver in its joint impedance at the stroke's start
# (client.prime_compliant) is asked for once more, this long after, where the client did not send it: no
# /joint_states sample newer than its 0.2 s, or the driver's action server not answering within its 0.2 s.
# 0.5 s is some 25 periods of the ~49 Hz joint stream and more than twice that wait on the server: a hiccup
# of either is over by then, and the arm stands in position control meanwhile, which holds it. One the
# second ask does not get past is no hiccup, and the stroke is not flown (fly_way_in).
AIR_PRIME_RETRY_S = 0.5


def fly_way_in(ctx, runner, legs, stroke, top_z, lookahead=None):
    """The way in flown: (results, the press's contact watch or None, the names of the legs of the
    execution the last result is of, whether the free air brought the arm over the box).

    One execution, as way_in_legs builds it in the joint impedance: watched from its lead (dp.watch_press)
    and flown, `lookahead` hosted in it. Its free air in position (air_position): that part first, then,
    where it arrived, the arm stood still, the driver put in its joint impedance there
    (client.prime_compliant) and AIR_SWITCH_S waited, and the stroke flown and watched as an execution of
    its own. A free-air part that did not arrive is where it ends: no springs, no stroke, no watch.
    Nor is the stroke flown where that hold did not go out, asked twice (AIR_PRIME_RETRY_S apart): the
    last result is then a refusal that says so, of a stroke that did not start.
    `lookahead` is hosted by the one execution only, never by a stroke flown on its own: the runner's
    lookahead_result is then None, and the caller plans after the hold (_fly_way_in).

    Over the box (the last of the four): True where the free air flew as an execution of its own and
    arrived, whatever the stroke did after. A stroke that then did not start leaves the arm at its start,
    the hand turned down 35-60 mm over the lid — not at the look pose, where a way in of one execution
    that did not start leaves it — and the callers bring it home from there (_home_from_over_box)."""
    from box_opening.tasks import depth_press as dp

    kw = {} if lookahead is None else {"lookahead": lookahead}
    parts = way_in_parts(legs) or [list(legs)]
    if len(parts) == 1:
        contact = dp.watch_press(ctx, legs, stroke, top_z)
        return runner.run(legs, execute=True, **kw), contact, [lg.name for lg in legs], False
    air, press = parts
    res = runner.run(air, execute=True)
    if any(not r.ok for r in res):
        return res, None, [lg.name for lg in air], False
    runner.wait_still("the stroke's start, before its spring")
    primed, tries = bool(ctx.client.prime_compliant()), 1
    if not primed:
        time.sleep(AIR_PRIME_RETRY_S)  # at rest in position control, no goal in flight
        primed, tries = bool(ctx.client.prime_compliant()), 2
    runner.note(
        "air_switch",
        primed=primed,
        tries=tries,
        wait_s=AIR_SWITCH_S if primed else 0.0,
        at=[round(float(v), 4) for v in ctx.client.joints()],
    )
    if not primed:
        # No stroke on a spring the driver was never asked for. It would be the first impedance goal after
        # a position one: the driver waits out its switch and fades the spring in under the descent, the
        # arm flies behind its reference, and the press's contact watch reads that as a box met early — a
        # refusal that blames the box for a hold that was not sent. Refused here instead, for what it is,
        # as a result of a stroke that did not start (no flown_traj, no progress): the callers take the arm
        # home from over the box
        from box_opening.runtime.runner import LegResult

        why = (
            "the driver did not enter its joint impedance at the stroke's start: the client's request for it "
            "did not go out, asked twice"
        )
        log.info("[press_demo] %s — the stroke is not flown" % why)
        return res + [LegResult(press[0].name, "refused", False, why)], None, [lg.name for lg in press], True
    time.sleep(AIR_SWITCH_S)
    contact = dp.watch_press(ctx, press, stroke, top_z)
    # No lookahead on this execution. The client runs what a goal hosts once the goal is accepted and only
    # then starts to poll its stop_when (client.execute): the press's contact watch would not see the pads
    # come down for as long as the planning took, and a planner call that outlasted the stroke would leave
    # it never polled at all, "none seen". As one execution the same planning runs at the re-aim's start,
    # seconds before the descent; here the execution is the descent
    return res + runner.run(press, execute=True), contact, [lg.name for lg in press], True


# THE SIGHT before the press (fly_press_way_in). The button is aimed once, from the look pose some 0.30 m off
# and 25-45 deg oblique, and the hand flies to the press in one motion: the wrist mount at that range, the
# arm's own error between two poses 15 cm and 45 deg apart, the wrist depth reading a top 20-35 mm low on an
# oblique ray, AIM_FORWARD_M's 10 mm (fitted to another robot's mount) and the hand's lean (the real pads
# FINGERS_PAST_MODEL_M past the point the heights go by: that times sin(lean) further out) stack to 2-3 cm
# on a 44 mm button, and nothing checked the result before the pads came down. With the sight the way in
# first stops with the hand turned down as the press turns it and the wrist lens over the aimed button,
# measures the button's centre in colour frames there (perception/button_sight: no depth, which reads nothing
# that close) and moves the real pad ends over it, level, before the stroke: what is left is the mount's
# lens-to-pads vector. Not flown. False: the way in of 5eeecf0, as it was sent.
SIGHT_BEFORE_PRESS = True
# The point the heights go by this far over the top the press goes by, at the sight: the recorded tops have
# read up to 45 mm low and the real pads end FINGERS_PAST_MODEL_M (20 mm) past it, which leaves them 15 mm
# clear of the real lid in the worst recorded case, over its rim or outside it. The level line from there
# and the stroke's start stand as high: nothing moves sideways lower than the sight
SIGHT_ABOVE_M = 0.080
# The sight: colour frames stamped after the arm stood still, until SIGHT_HITS of them place the button
# within SIGHT_AGREE_M of each other, or SIGHT_S has passed (some 9 frames at the wrist OAK's 15 fps)
SIGHT_HITS = 2
SIGHT_AGREE_M = 0.002
SIGHT_S = 0.6
# A button sighted farther than this from the aim is not followed (the press goes by the aim): the aim's own
# errors stack to 2-3 cm, and further than that the circle is more likely another than the button
SIGHT_MAX_OFF_M = 0.030
# The sight pose is solved for a stand-in target, moved by its lens's miss and solved again up to SIGHT_SOLVES
# times, until the solved end's lens stands within SIGHT_LENS_TOL_M of over the aimed button by the arm's own
# FK: the picture measures the rest
SIGHT_LENS_TOL_M = 0.003
SIGHT_SOLVES = 4
SIGHT_VIEW_POINTS = 24  # the in-view check projects this many points round the circle it asks for
# The real pad ends in tool_frame: FINGERS_PAST_MODEL_M past the point the heights go by
# (depth_press.DOWN_CONTACT_TOOL). A followed sight puts THEM over the button's centre: a hand leaning by
# `a` has them FINGERS_PAST_MODEL_M sin(a) further out than that point
SIGHT_PADS_TOOL = (0.0, 0.0, TCP_OFFSET_M + FINGERS_PAST_MODEL_M)
# Where the level line over the button sighted does not fly whole (a joint limit down it, near the edge of the
# arm's reach), the pads go these parts of the way from the aim to it, the first whose line and stroke fly
SIGHT_PARTS = (1.0, 0.75, 0.5, 0.25)


@dataclass
class SightWay:
    """The way in with the sight (plan_sight): `legs`, the free air to the sight pose as one execution, the
    hand there at joints `q` and attitude `quat`, its wrist lens over the aimed button; `tail`, the level line
    from there to the stroke's start with the heights point (depth_press.DOWN_CONTACT_TOOL) over the aimed
    xy `aim`, and `stroke`, the press stroke from its end: what flies where the sight is not followed (where
    today's press comes down); `lens`, the lens in the hand it was planned by (depth_press.lens_in_hand's
    pair); `short_deg`, how far short of straight down the hand stands there; `way_in`, the free air as a
    WayIn (its move, plan, walk or turn and slide), for what the run reads of the way in after it flew
    (_as_flown)."""

    legs: list
    q: list
    quat: list
    tail: list
    stroke: object
    aim: tuple
    lens: tuple
    short_deg: float = 0.0
    way_in: object = None


@dataclass
class Sighted:
    """What a sight measured (_sight): the button's centre in base xy (`xy`, the agreeing frames' median),
    the last agreeing frame's button_sight.ButtonSight, how many frames agreed of how many were judged, the
    lens in the hand it was placed by (m) and how far below the lens the arm expected the top (m)."""

    xy: tuple
    sight: object
    hits: int
    frames: int
    lens_in_hand: list
    expect_below: float


def _sight_in_view(R_base_cam, lens_xyz, k, dist, shape, aim, top_z, model):
    """Why the wrist camera at `lens_xyz` with axes `R_base_cam` would not have the aimed button whole in its
    picture, or None: its seam's circle at the top `top_z`, grown by SIGHT_MAX_OFF_M, projected through `k`
    and `dist` (frames `shape` (h, w)), must lie button_sight.EDGE_PX inside the frame's edge."""
    import cv2

    from box_opening.perception.button_sight import EDGE_PX

    r = float(model.button_diameter_m) / 2.0 + SIGHT_MAX_OFF_M
    a = np.linspace(0.0, 2.0 * math.pi, SIGHT_VIEW_POINTS, endpoint=False)
    pts = np.c_[aim[0] + r * np.cos(a), aim[1] + r * np.sin(a), np.full(a.shape, float(top_z))]
    pc = (pts - np.asarray(lens_xyz, float)) @ np.asarray(R_base_cam, float)
    if (pc[:, 2] <= 0.0).any():
        return "the button is behind the wrist camera from there"
    d = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()
    uv = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(k, float), d)[0].reshape(-1, 2)
    h, w = shape
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    if lo[0] < EDGE_PX or lo[1] < EDGE_PX or hi[0] > w - 1 - EDGE_PX or hi[1] > h - 1 - EDGE_PX:
        return "the button %.0f mm round would show at u %.0f-%.0f, v %.0f-%.0f of a %dx%d frame" % (
            2000 * r,
            lo[0],
            hi[0],
            lo[1],
            hi[1],
            w,
            h,
        )
    return None


def plan_sight(ctx, cfg, way, top_z, grab, q_from, lens=None):
    """The sight's way in for `way` (solve_way_in's, the aimed button's top at `top_z`; only its plan's button and
    tilt are read) from joints `q_from` where it starts, before the arm moves: (SightWay, None) or (None, why).

    Its end is the hand turned down as the press turns it (walk_or_turn, from the look pose
    reach_from_here's lines go to) with the wrist lens (depth_press.lens_in_hand, on `grab`'s newest frame)
    vertically over the aimed button and the heights point SIGHT_ABOVE_M over `top_z`: reach_from_here is
    handed a stand-in button where the heights point is to stand, moved by the lens's miss by the arm's FK at
    the solved end until within SIGHT_LENS_TOL_M. No turn lower down (TURN_LOW_ABOVE_M) is tried: the sight
    is at its height or not at all. From there the level line holding that attitude to the heights point over
    the aimed xy, and the press stroke from its end. Each a line the runner flies (depth_press.line_refusal),
    the lines walk_or_turn re-plans round the chair held to the same guard, the aimed button whole in the
    picture there (_sight_in_view), the free air one execution. `lens`: the lens in the hand
    (depth_press.lens_in_hand's pair) read with the arm at rest, for a plan made while it moves (look_ahead);
    None: read here, the arm at rest."""
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp

    k, color = getattr(grab, "k", None), getattr(grab, "color", None)
    if k is None or color is None:
        return None, "no wrist frame yet"
    pair = dp.lens_in_hand(ctx, grab) if lens is None else lens
    if pair is None:
        return None, "no camera pose for the wrist lens (TF)"
    lens = np.asarray(pair[0], float)
    r_hc = np.eye(3) if pair[1] is None else np.asarray(pair[1], float)
    chain = approach._chain()
    aim = np.asarray(way.plan.button[:2], float)
    top = float(top_z)
    target = aim.copy()  # where the heights point is asked to stand
    for _ in range(SIGHT_SOLVES):
        stand_in = (float(target[0]), float(target[1]), top + SIGHT_ABOVE_M - REACH_START_M)
        move, plan, why = reach_from_here(ctx, cfg, stand_in, way.plan.tilt_deg, need_stroke=False, q=q_from)
        if plan is None:
            return None, why
        down, why = walk_or_turn(ctx, move[-1] if move else q_from, plan.slide_pts, plan.start_xyz, plan.quat)
        if down is None:
            return None, "the way down to it (%s)" % why
        q = [float(v) for v in (down.pts[-1] if down.pts else plan.slide_pts[-1])]
        R, t = (np.asarray(v, float) for v in chain.fk(q))
        miss = aim - (t + R @ lens)[:2]
        if math.hypot(*miss) <= SIGHT_LENS_TOL_M:
            break
        target = target + miss
    else:
        return None, "its lens ends %.0f mm from over the button after %d solves" % (
            1000 * math.hypot(*miss),
            SIGHT_SOLVES,
        )
    why = _sight_in_view(R @ r_hc, t + R @ lens, k, getattr(grab, "dist", None), color.shape[:2], aim, top, ctx.model)
    if why is not None:
        return None, "the button is not in view from over it, the hand %.0f deg short of straight down: %s" % (
            down.short_deg,
            why,
        )
    tail, stroke, why = _level_and_stroke(
        ctx,
        cfg,
        q,
        down.quat,
        dp.DOWN_CONTACT_TOOL,
        aim,
        top,
        lambda goal, around: chain.straight_line(q, goal, down.quat, **around),
    )
    if tail is None:
        return None, "from it over the aimed button, %s" % why
    slide = None if down.walked else plan.slide_pts
    for name, pts in [("the move to its look pose", move), ("the slide in", slide or [])]:
        why = dp.line_refusal(chain, pts)
        if why is not None:
            return None, "%s: %s" % (name, why)
    # the free air as way_in_legs builds it, no stroke: one execution in the joint impedance
    air = WayIn(move, plan, down, slide, dataclasses.replace(stroke, legs=[]))
    legs = way_in_legs(ctx, cfg, air, air=False)
    if len(way_in_parts(legs) or []) != 1:
        return None, "its free air does not fly as one execution"
    aim = (float(aim[0]), float(aim[1]))
    return SightWay(legs, q, list(down.quat), tail, stroke, aim, pair, down.short_deg, air), None


def _sight_way(ctx, cfg, runner, way, legs, top_z, eyes):
    """(SightWay, None, ms) for the press's way in `way` (flown today as `legs`), or (None, why there is
    none, ms): with the free air in position (air_position) the stroke already flies on its own after it, and
    there is no sight; nor without the run's wrist camera (`eyes`: the node and the watcher whose grab holds
    its newest frame). The arm stands still first: the lens in the hand is read at rest (plan_sight). A plan
    that raises is no sight: the way in as before. `ms`: how long plan_sight took (its solves are paid on
    every press, a sight or not), None where it was not asked."""
    if air_position():
        return None, "the free air flies in position control (%s=position)" % AIR_CONTROL_ENV, None
    grab = getattr(eyes[1], "grab", None) if eyes is not None and len(eyes) > 1 else None
    if eyes is None or eyes[0] is None or grab is None:
        return None, "no wrist camera on this run", None
    if not legs:
        return None, "no way in to fly", None
    runner.wait_still("the sight's plan")
    t0 = time.monotonic()
    try:
        sight, why = plan_sight(ctx, cfg, way, top_z, grab, [float(v) for v in legs[0].traj.points[0].positions])
    except Exception as e:  # noqa: BLE001 - a sight that cannot be planned is no reason not to press
        sight, why = None, "its plan raised %s: %s" % (type(e).__name__, e)
    return sight, why, round(1000.0 * (time.monotonic() - t0), 1)


def _sight(ctx, eyes, sight, top_z, q):
    """Colour frames from the wrist camera stamped after the arm stood still at joints `q` (`eyes`: the node
    to spin and the watcher whose grab holds the newest frame), each judged once (button_sight.sight_button,
    the button expected at the aim and `top_z` from the lens), until SIGHT_HITS place the button within
    SIGHT_AGREE_M of each other or SIGHT_S has passed: (Sighted, None) or (None, why). The lens and the
    hand are placed by the same joints at the same rest (depth_press.lens_in_hand's mount, the arm's FK at
    `q`). The agreeing frame is saved as the aim's frames are."""
    from box_opening.perception.button_sight import sight_button
    from box_opening.perception.d405 import frame_snapshot
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp
    from box_opening.tasks.press_demo import _spin_detect, save_aim_frame

    node, grab = eyes[0], eyes[1].grab
    R, t = (np.asarray(v, float) for v in approach._chain().fk(q))
    aim = np.asarray(sight.aim, float)
    after = node.get_clock().now().nanoseconds
    seen, last, frames, pair, why = [], None, 0, None, "no wrist frame"
    end = time.monotonic() + SIGHT_S
    while time.monotonic() < end:
        _spin_detect(node)
        f = frame_snapshot(grab)
        if f.color is None or f.k is None or f.color_stamp is None:
            continue
        st = dp._stamp_ns(f.color_stamp)
        if st <= after or (last is not None and st <= last):
            continue  # shot while the arm was still moving, or not newer than the last judged
        last, frames = st, frames + 1
        if pair is None:
            pair = dp.lens_in_hand(ctx, grab, still_since_ns=after)
            if pair is None:
                why = "no camera pose for the wrist lens (TF)"
                continue
        lens = t + R @ np.asarray(pair[0], float)
        r_hc = np.eye(3) if pair[1] is None else np.asarray(pair[1], float)
        s, why = sight_button(f.color, f.k, f.dist, R @ r_hc, ctx.model, aim - lens[:2], lens[2] - float(top_z))
        if s is None:
            continue
        xy = lens[:2] + np.asarray(s.off_xy, float)
        seen.append(xy)
        near = [o for o in seen if math.hypot(*(o - xy)) <= SIGHT_AGREE_M]
        if len(near) >= SIGHT_HITS:
            save_aim_frame(grab, s, "sight", frame=(f, None, {}))
            mid = np.median(near, axis=0)
            below = float(lens[2]) - float(top_z)
            lens_in_hand = [float(v) for v in pair[0]]
            return Sighted((float(mid[0]), float(mid[1])), s, len(near), frames, lens_in_hand, below), None
    return None, "%d frame(s) after the arm stood still, %s (last: %s)" % (
        frames,
        "none agreeing" if seen else "the button in none",
        why,
    )


def _level_and_stroke(ctx, cfg, q, quat, point_tool, xy, top_z, solve):
    """From the hand at joints `q` holding attitude `quat`: (the level line that puts the hand's `point_tool`
    (tool_frame) over `xy` at its height, the press stroke from its end, None), or (None, None, why).
    `solve(goal, around)`: the line's joint points to the tool frame's `goal` (the planned joints' straight
    line, plan_sight; the live joints', _over), re-planned round the chair as the way in's are (`around`).
    Each a line the runner flies (depth_press.line_refusal)."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import around_body
    from box_opening.tasks import depth_press as dp

    chain = approach._chain()
    R, t = (np.asarray(v, float) for v in chain.fk(q))
    p = t + R @ np.asarray(point_tool, float)
    goal = [float(t[0] + xy[0] - p[0]), float(t[1] + xy[1] - p[1]), float(t[2])]
    pts, why = solve(goal, around_body(chain, way_in_guard(ctx, chain, top_z)))
    if pts is None:
        return None, None, "the level line over it is not one the arm flies (%s)" % why
    stroke, why = dp.compliant_stroke(chain, cfg, pts[-1] if pts else q, quat, top_z, **dp.low_top_kw(ctx))
    if stroke is None:
        return None, None, "the stroke from over it (%s)" % why
    for name, line in [("the level line over it", pts)] + [(name, line) for name, line, _speed in stroke.legs]:
        why = dp.line_refusal(chain, line)
        if why is not None:
            return None, None, "%s: %s" % (name, why)
    return pts, stroke, None


def _over(ctx, cfg, q, point_tool, xy, sight, top_z, planned=False):
    """_level_and_stroke from the sight, the arm still at joints `q`, the line solved from the live joints
    (_line); `planned`: the sight's own planned tail where the arm stands at its start (_line_from)."""

    def solve(goal, around):
        if planned:
            return _line_from(ctx, sight.tail, goal, sight.quat, **around)
        return _line(ctx, goal, sight.quat, **around)

    return _level_and_stroke(ctx, cfg, q, sight.quat, point_tool, xy, top_z, solve)


def _toward(ctx, cfg, q, sight, xy, top_z):
    """The real pad ends (SIGHT_PADS_TOOL) over `xy`, the button sighted, or where that line or its stroke
    does not fly, over the first point SIGHT_PARTS of the way from the aim to it whose do: (line, stroke,
    the part, why the whole way does not fly or None), or (None, None, None, why the whole way does not)."""
    aim = np.asarray(sight.aim, float)
    off = np.asarray(xy, float) - aim
    whole = None
    for part in SIGHT_PARTS:
        tail, stroke, why = _over(ctx, cfg, q, SIGHT_PADS_TOOL, aim + part * off, sight, top_z)
        if tail is not None:
            return tail, stroke, part, whole
        whole = whole or why
    return None, None, None, whole


def _as_flown(way, sight, tail):
    """`way` (a WayIn) as the sight flew it, so that every way back reverses lines that flew, from where the
    stroke starts back to the look pose the aim was taken from (reach_lid_off._down_backwards, _look_joints):
    its plan the sight way's; its walk or turn the sight way's with the level line flown after it as its last
    stretch (the arm stood a few mrad off the walk or turn's end when that line was solved from where it
    stood: that step is in it); and the sight way's move to its own look pose, which no way back reverses on
    its own, put in front of what is reversed last (the slide, or the walk where the way down is walked), so
    that `move` is empty and the way back ends where the move began: the aim's look pose, where the knob is
    then judged from as the aim was."""
    w = sight.way_in

    def joints(path):
        return [[float(v) for v in q] for q in (path or [])]

    def joined(a, b):
        if a and b and np.allclose(a[-1], b[0], atol=1e-9):
            return a + b[1:]
        return a + b

    move = joints(w.move)
    down = joints(w.down.pts) or [[float(v) for v in sight.q]]
    down += joints(tail)
    slide = joints(w.slide) if w.slide is not None else None
    if w.down.walked:
        down = joined(move, down)
    elif move:
        slide = joined(move, slide or [down[0]])
    way.move, way.plan, way.slide = [], w.plan, slide
    way.down = dataclasses.replace(w.down, pts=down)


def _fly_sight(ctx, cfg, runner, way, sight, top_z, eyes, plan_ms=None, ahead=False):
    """fly_press_way_in with the sight (`sight`, plan_sight's): the free air to the sight pose as one
    execution; where it arrived, the arm at rest, the sight (_sight); then the level line and the stroke as
    ONE execution, the press's contact watch on it (depth_press.watch_press), in the joint impedance
    throughout. A sight within SIGHT_MAX_OFF_M of the aim is followed: the real pad ends (SIGHT_PADS_TOOL)
    over the centre it measured, or part of the way there where the whole does not fly (_toward), and
    `way.sighted` set. Any other (an arm that did not come to rest, no button, frames that never agree, too
    far, none of its lines flown, an Exception on the way to the stroke's execution): the heights point over
    the aimed xy, where today's press comes down. `way.stroke` is the stroke that flies, and `way`'s way down
    what flew (_as_flown), whichever: written before the stroke's execution is known to have started (a
    caller after a stroke that did not start reads nothing of it). `plan_ms`: plan_sight's time, noted;
    `look_ms` beside it: from the arm at rest to the sight's answer, found or not (None where it was not
    looked for); `ahead`: planned while the arm flew to the look pose (look_ahead), noted so."""
    from box_opening.tasks import depth_press as dp

    log.info(
        "[press_demo] SIGHT: the hand turns down %.0f deg short of straight down with the wrist lens over the "
        "aimed button, %.0f mm over its top, and looks before the stroke" % (sight.short_deg, 1000 * SIGHT_ABOVE_M)
    )
    res = runner.run(sight.legs, execute=True)
    if any(not r.ok for r in res):
        return res, None, [lg.name for lg in sight.legs], False
    still = runner.wait_still("the sight")
    at_rest = time.monotonic()
    q = [float(v) for v in ctx.client.joints()]

    def legs_for(tail, stroke):
        world = _full_world(ctx)
        press = [dp.compliant_line(ctx, "sight:tail", tail, sight.quat, free_line_speed(ctx), world)] if tail else []
        return press + [dp.compliant_line(ctx, n, pts, stroke.quat, speed, world) for n, pts, speed in stroke.legs]

    seen = off = part = whole = look_ms = None
    try:
        if still is not None and still[1]:
            why = "the arm did not come to rest at the sight in %.1f s" % still[0]
        else:
            try:
                seen, why = _sight(ctx, eyes, sight, top_z, q)
            finally:
                look_ms = round(1000 * (time.monotonic() - at_rest), 1)
        tail = stroke = None
        if seen is not None:
            off = np.asarray(seen.xy, float) - np.asarray(sight.aim, float)
            if math.hypot(*off) > SIGHT_MAX_OFF_M:
                why = "the button sighted %.0f mm from the aim, past %.0f mm" % (
                    1000 * math.hypot(*off),
                    1000 * SIGHT_MAX_OFF_M,
                )
            else:
                tail, stroke, part, whole = _toward(ctx, cfg, q, sight, seen.xy, top_z)
                why = whole
        if tail is None:
            tail, stroke, why_aim = _over(ctx, cfg, q, dp.DOWN_CONTACT_TOOL, sight.aim, sight, top_z, planned=True)
            if tail is None:
                # the plan's own: the runner flies it from where the arm stands within DRIFT_REPLAN_RAD of its
                # start and refuses it past that, and the callers bring the arm home from over the box, as
                # where a stroke does not start
                tail, stroke = sight.tail, sight.stroke
                why = "%s; from here %s" % (why, why_aim)
        press = legs_for(tail, stroke)
    except Exception as e:  # noqa: BLE001 - a sight that fails never stops a run: the press goes by the aim
        part, tail, stroke = None, sight.tail, sight.stroke
        why = "the sight raised %s: %s" % (type(e).__name__, e)
        press = legs_for(tail, stroke)
    followed = part is not None
    fields = dict(planned=True, followed=followed, why=None if followed else why, plan_ms=plan_ms, look_ms=look_ms)
    if ahead:
        fields["ahead"] = True
    if followed:
        fields.update(part=part, whole_why=whole)
    if seen is not None:
        s = seen.sight
        fields.update(
            dx_mm=round(1000 * off[0], 1),
            dy_mm=round(1000 * off[1], 1),
            how=s.how,
            hits=seen.hits,
            frames=seen.frames,
            below_mm=round(1000 * s.below_m, 1),
            expect_below_mm=round(1000 * seen.expect_below, 1),
            r_px=round(s.r_px, 1),
            lens_in_hand_mm=[round(1000 * v, 1) for v in seen.lens_in_hand],
        )
    runner.note("sight", **fields)
    if followed:
        over = (
            "the pads come down over it"
            if part == 1.0
            else "the pads come down %.0f%% of the way to it (the whole way: %s)" % (100 * part, whole)
        )
        log.info(
            "[press_demo] SIGHT: the button %+.0f mm in x, %+.0f mm in y from the aim (by its %s, %d of %d frames)"
            " — %s" % (1000 * off[0], 1000 * off[1], seen.sight.how, seen.hits, seen.frames, over)
        )
        way.sighted = tuple(seen.xy)
    else:
        log.info("[press_demo] SIGHT: not followed (%s) — pressing by the aim" % why)
    way.stroke = stroke
    _as_flown(way, sight, tail)
    contact = dp.watch_press(ctx, press, stroke, top_z)
    return res + runner.run(press, execute=True), contact, [lg.name for lg in press], True


# THE LOOK'S LOOKAHEAD (owner 2026-12-04: implement all speed-ups). Run 4 of 2026-12-04, at full speed, stood 4.1 s at
# the look pose: the aim 0.9 s, the way in solved only once there 1.5 s, and a sight plan that could not solve 1.5 s
# (its level line: "IK did not converge 61 mm down the line"). While the arm flies there, the look leg's lookahead
# (look_ahead: the arm's own kinematics only, never the planner, which takes one plan at a time) judges, for the
# button the reach's proof went by (the scene camera's, at the press's top) and from where the look ends, whether
# the sight plans (its lens in the hand read at rest before the look: plan_sight's `lens`) and, where no sight will
# fly, the way in (solve_way_in). Each only where the look's flight, as the runner re-timed it, holds what it took at
# rest on run 4 (AHEAD_SIGHT_S, then AHEAD_WAY_S more): a lookahead outlasting the flight stands the arm at the look
# pose for it (the look's stood_s), and what it judged is used only where the aim agrees with it (AHEAD_AGREE_M).
# Replayed offline on gen_1_5's URDF at run 4's place: the sight's plan 0.76-1.25 s, the way in 0.36-0.93 s; under a
# motion the Jetson shares its cores with the driver (reach_lid_off.CHOICE_S: as much as 2.5 times slower). Not flown
# OFF since the safety review of 2026-12-07 (reviews/safety-1207-engine.md, finding 1): look_ahead's solves
# (solve_way_in, plan_sight: 0.4-1.3 s offline, up to 2.5x that on the Jetson) never ask for a cancel, so a Stop
# pressed while the look flies waited for them with the arm flying on. With air_control position (the default) no
# sight is wanted and no recorded aim has fallen within AHEAD_AGREE_M of the scene camera's button, so the lookahead
# saved nothing there. On again only once its solves ask abort.check between their candidates.
LOOK_AHEAD = False
AHEAD_SIGHT_S = 1.5
AHEAD_WAY_S = 1.5
# What the lookahead planned holds at the look pose for an aimed button this near the one it judged (in xy; the
# press's top and its lower top as near), the arm within AHEAD_START_RAD of where the look ended, its free air clear
# of the body model as the aim's counter map leaves it: it flies from where the arm stands, its first waypoint moved
# there, and nothing is planned at the look pose. Further off, the look pose plans as before. A few millimetres:
# the aims of one box from one place (BOX_MOVED_M). The aims of 11-30 to 12-04 put the button 8-47 mm from the find
# they looked from (11 runs; run 4: 9 mm), so this holds where the cameras agree, which they seldom did. That the
# sight does NOT plan holds for an aimed button within SIGHT_MAX_OFF_M of the one judged: the sight's own plan holds
# a button that far off in its picture (_sight_in_view), and run 4's failed alike for both (55 and 61 mm down the
# level line, replayed); there the look pose does not try it again
AHEAD_AGREE_M = BOX_MOVED_M
AHEAD_START_RAD = LOOK_END_RAD


@dataclass
class SightChoice:
    """The sight before the press as the look pose decided it (_sight_at_look): `sight` (SightWay) to fly, or None
    and `why`; `plan_ms` its plan's time (None: no plan made at the look pose); `ahead`: planned, or judged not to
    plan, while the arm flew to the look pose (look_ahead)."""

    sight: object = None
    why: str = None
    plan_ms: float = None
    ahead: bool = False


@dataclass
class LookAhead:
    """What the look's lookahead judged (look_ahead) for `button` (the proof's: its xy, the press's top) from `q`,
    the joints the look ends at, the press's lower top `low` then: whether the sight plans (`judged`; `sight`, a
    SightWay, or `sight_why`; `sight_ms` its time) and the way in (`way`, a WayIn, or `way_why`; `way_ms`);
    `flight_s` the look's flight as the runner re-timed it; `skipped` what it did not judge, and why."""

    button: tuple
    q: list
    low: float = None
    flight_s: float = 0.0
    judged: bool = False
    sight: object = None
    sight_why: str = None
    sight_ms: float = None
    way: object = None
    way_why: str = None
    way_ms: float = None
    skipped: list = dataclasses.field(default_factory=list)
    learned: float = None  # the button's learned top the press went by then (depth_press.learned_top_of)

    def record(self, stood_s=None):
        """The run record's 'look_ahead': what was judged, in what time, and how long the arm stood at the look
        pose for it (`stood_s`, the runner's lookahead_stood_s)."""
        return dict(
            button=[round(float(v), 4) for v in self.button],
            flight_s=self.flight_s,
            sight=None if not self.judged and self.sight_ms is None else self.sight is not None,
            sight_why=self.sight_why,
            sight_ms=self.sight_ms,
            way=None if self.way_ms is None else self.way is not None,
            way_why=self.way_why,
            way_ms=self.way_ms,
            skipped=list(self.skipped),
            stood_s=None if stood_s is None else round(float(stood_s), 3),
        )


def _sight_wanted(grab):
    """Whether a sight before the press is tried at all (fly_press_way_in's): SIGHT_BEFORE_PRESS, the free air in
    the joint impedance (air_position), and a wrist camera (`grab`, the watcher's)."""
    return bool(SIGHT_BEFORE_PRESS) and not air_position() and grab is not None


def _aimed_at(button, tilt):
    """What plan_sight reads of a way in: its plan's button and tilt."""
    from types import SimpleNamespace

    return SimpleNamespace(plan=SimpleNamespace(button=tuple(float(v) for v in button), tilt_deg=int(tilt)))


def look_ahead(ctx, cfg, runner, plan, end, grab, lens):
    """The look leg's lookahead (THE LOOK'S LOOKAHEAD): for the proof's `plan` (its button, its tilt) from `end`,
    the joints the look ends at, the sight's plan (plan_sight; `lens` the lens in the hand read at rest, `grab` the
    wrist camera's, None: no sight) where the look flies AHEAD_SIGHT_S or more, then, where no sight will be tried
    or it does not plan, the way in (solve_way_in) where it flies AHEAD_WAY_S more. Returns a LookAhead. A Ctrl+C
    goes on up (client.execute); a plan that raises judged nothing."""
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    flight = float((getattr(runner, "last_retime", None) or {}).get("duration_s") or 0.0)
    out = LookAhead(tuple(float(v) for v in plan.button), [float(v) for v in end], dp.low_top_of(ctx), round(flight, 3))
    out.learned = dp.learned_top_of(ctx)
    left, wanted = flight, _sight_wanted(grab)
    if wanted and lens is None:
        out.skipped.append("the sight: no lens in the hand read at rest")
    elif wanted and (getattr(grab, "k", None) is None or getattr(grab, "color", None) is None):
        out.skipped.append("the sight: no wrist frame yet")  # (no measure of whether the sight plans)
    elif wanted and left < AHEAD_SIGHT_S:
        out.skipped.append("the sight: the look flies %.1f s, under %.1f" % (flight, AHEAD_SIGHT_S))
    elif wanted:
        t0 = time.monotonic()
        try:
            out.sight, out.sight_why = plan_sight(
                ctx, cfg, _aimed_at(out.button, plan.tilt_deg), out.button[2], grab, out.q, lens=lens
            )
            out.judged = True
        except Exception as e:  # noqa: BLE001 - a sight not judged here is planned at the look pose
            out.sight_why = "its plan raised %s: %s" % (type(e).__name__, e)
        out.sight_ms = round(1000.0 * (time.monotonic() - t0), 1)
        left -= AHEAD_SIGHT_S
    if wanted and not (out.judged and out.sight is None):
        return out  # a sight will be tried, or flies: the way in is not what flies
    if left < AHEAD_WAY_S:
        out.skipped.append("the way in: %.1f s of the look's flight left, under %.1f" % (max(left, 0.0), AHEAD_WAY_S))
        return out
    t0 = time.monotonic()
    try:
        out.way, out.way_why, _kind = solve_way_in(ctx, cfg, out.button, plan.tilt_deg, out.q)
    except Exception as e:  # noqa: BLE001 - a way in not solved here is solved at the look pose
        out.way, out.way_why = None, "its solve raised %s: %s" % (type(e).__name__, e)
    out.way_ms = round(1000.0 * (time.monotonic() - t0), 1)
    return out


def _ahead_off(ahead, button):
    """How far `button` stands from the one `ahead` (a LookAhead) judged: (in xy, in height), m."""
    b = ahead.button
    return math.hypot(float(button[0]) - b[0], float(button[1]) - b[1]), abs(float(button[2]) - b[2])


def _ahead_holds(ctx, ahead, button):
    """Why what `ahead` planned does not hold for `button` (the aimed, at the press's top) with the arm where it
    stands now (AHEAD_AGREE_M, AHEAD_START_RAD), or None where it does."""
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    xy, z = _ahead_off(ahead, button)
    if xy > AHEAD_AGREE_M or z > AHEAD_AGREE_M:
        return "it was for a button %.0f mm from the aimed one (%.0f mm in height)" % (1000 * xy, 1000 * z)
    low = dp.low_top_of(ctx)
    if (low is None) != (ahead.low is None) or (low is not None and abs(low - ahead.low) > AHEAD_AGREE_M):
        return "the press reaches down to another top now"
    learned = dp.learned_top_of(ctx)
    if (learned is None) != (ahead.learned is None) or (
        learned is not None and abs(learned - ahead.learned) > AHEAD_AGREE_M
    ):
        return "the press slows over another learned top now"
    gap = _joint_gap(ctx.client.joints(), ahead.q)
    if gap > AHEAD_START_RAD:
        return "the arm stands %.3f rad from where the look was to end" % gap
    return None


def _from_here(way, q):
    """`way` (a WayIn solved from where the look was to end) from joints `q`, where the arm stands, within
    AHEAD_START_RAD of that: the first waypoint of its first line moved there, written on that line's branch. A
    copy, `way` as it was; None where it has no line before its stroke."""
    from box_opening.runtime.branches import on_branch

    def moved(pts):
        pts = [[float(v) for v in p] for p in pts]
        pts[0] = on_branch(q, pts[0])
        return pts

    if way.move:
        return dataclasses.replace(way, move=moved(way.move))
    if not way.down.walked and way.slide:
        return dataclasses.replace(way, slide=moved(way.slide))
    if way.down.pts:
        return dataclasses.replace(way, down=dataclasses.replace(way.down, pts=moved(way.down.pts)))
    return None


def _flies_now(way):
    """Why `way`'s free air (its move, its slide, its walk or turn) would not fly where the body model stands now
    (the chair, its user and the counter's keep-out the aim's map left: kinematics.body_refusal) or past the
    runner's gate (depth_press.line_refusal), or None."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import body_refusal
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    chain = approach._chain()
    for name, pts in (("its move", way.move), ("its slide", way.slide), ("its way down", way.down.pts)):
        if pts and len(pts) > 1:
            why = body_refusal(chain, pts) or dp.line_refusal(chain, pts)
            if why:
                return "%s: %s" % (name, why)
    return None


def _sight_way_in(sight):
    """The way in along the sight's plan (`sight`, a SightWay) as one, for what is said and drawn of it before it
    flies and for a press after this one that has no sight (fly_way_in): its free air, the level line on from its
    end (the walk or the turn carried on), and its stroke."""
    w = sight.way_in
    down = [[float(v) for v in p] for p in (w.down.pts or [sight.q])]
    tail = [[float(v) for v in p] for p in (sight.tail or [])]
    if tail and np.allclose(down[-1], tail[0], atol=1e-9):
        tail = tail[1:]
    return WayIn(list(w.move or []), w.plan, dataclasses.replace(w.down, pts=down + tail), w.slide, sight.stroke)


def _sight_at_look(ctx, cfg, runner, eyes, tilt, button, ahead):
    """The sight before the press decided at the look pose, BEFORE the way in is solved (where the sight flies the
    way in is never flown: _fly_sight): None where none is tried (_sight_wanted, the run's node and wrist camera in
    `eyes`); else a SightChoice, said and noted as fly_press_way_in said them — none, where the look's lookahead
    (`ahead`, a LookAhead) judged it does not plan for a button within SIGHT_MAX_OFF_M of this one; the lookahead's
    own, from where the arm stands, where it holds (_ahead_holds); else planned here for `button` (the aimed, at
    the press's top) at `tilt`, the arm still first, as before (plan_sight)."""
    grab = getattr(eyes[1], "grab", None) if eyes is not None and len(eyes) > 1 else None
    if eyes is None or eyes[0] is None or not _sight_wanted(grab):
        return None
    if ahead is not None and ahead.judged and ahead.sight is None:
        off, dz = _ahead_off(ahead, button)
        if off <= SIGHT_MAX_OFF_M and dz <= AHEAD_AGREE_M:
            why = "judged while the arm flew to the look pose, for the button %.0f mm from the aimed one: %s" % (
                1000 * off,
                ahead.sight_why,
            )
            log.info("[press_demo] SIGHT: not planned (%s) — the way in as before" % why)
            runner.note("sight", planned=False, why=why, plan_ms=None, ahead=True)
            return SightChoice(None, why, None, True)
    if ahead is not None and ahead.sight is not None and _ahead_holds(ctx, ahead, button) is None:
        q = [float(v) for v in ctx.client.joints()]
        air = _from_here(ahead.sight.way_in, q)
        if air is not None and _flies_now(air) is None:
            legs = way_in_legs(ctx, cfg, air, air=False)
            if len(way_in_parts(legs) or []) == 1:
                log.info(
                    "[press_demo] SIGHT: planned while the arm flew to the look pose (%.0f ms), for the button %.0f "
                    "mm from the aimed one" % (ahead.sight_ms or 0.0, 1000 * _ahead_off(ahead, button)[0])
                )
                return SightChoice(dataclasses.replace(ahead.sight, legs=legs, way_in=air), None, ahead.sight_ms, True)
    runner.wait_still("the sight's plan")  # the lens in the hand is read at rest (plan_sight)
    t0 = time.monotonic()
    try:
        sight, why = plan_sight(ctx, cfg, _aimed_at(button, tilt), button[2], grab, list(ctx.client.joints()))
    except Exception as e:  # noqa: BLE001 - a sight that cannot be planned is no reason not to press
        sight, why = None, "its plan raised %s: %s" % (type(e).__name__, e)
    plan_ms = round(1000.0 * (time.monotonic() - t0), 1)
    if sight is None:
        log.info("[press_demo] SIGHT: not planned (%s) — the way in as before" % why)
        runner.note("sight", planned=False, why=why, plan_ms=plan_ms)
    return SightChoice(sight, why if sight is None else None, plan_ms)


def _way_at_look(ctx, cfg, button, tilt, ahead):
    """The aimed button's way in at the look pose (`button` at the press's top, `tilt`): the look's lookahead's
    (`ahead`, a LookAhead) from where the arm stands where it holds (_ahead_holds) and still flies (_flies_now),
    said; else solved from where the arm stands, as before (solve_way_in). Returns solve_way_in's three and how
    the way came: 'ahead' or 'solved'."""
    if ahead is not None and ahead.way is not None:
        why = _ahead_holds(ctx, ahead, button)
        way = None if why is not None else _from_here(ahead.way, [float(v) for v in ctx.client.joints()])
        if why is None and way is None:
            why = "it has no line before its stroke"
        if way is not None:
            why = _flies_now(way)
        if why is None:
            log.info(
                "[press_demo] the way in was solved while the arm flew to the look pose (%.0f ms), for the button "
                "%.0f mm from the aimed one: it flies from where the arm stands"
                % (ahead.way_ms or 0.0, 1000 * _ahead_off(ahead, button)[0])
            )
            return way, None, None, "ahead"
        log.info("[press_demo] the way in solved while the arm flew to the look pose is not taken (%s)" % why)
    way, why, kind = solve_way_in(ctx, cfg, button, tilt, ctx.client.joints())
    return way, why, kind, "solved"


def fly_press_way_in(ctx, cfg, runner, way, legs, top_z, eyes=None, lookahead=None):
    """The press's way in (`way`, solve_way_in's, flown today as `legs`, way_in_legs') onto the button whose
    top is at `top_z`: fly_way_in's four, whichever way it flies. The one place that decides between the
    sight and today's way in (SIGHT_BEFORE_PRESS): the sight planned (plan_sight, `eyes` the node and the
    wrist camera's watcher), its free air, the sight and the stroke flown (_fly_sight) with the air split's
    return (over the box once its free air arrived; `lookahead` hosted by nothing); else fly_way_in, `legs`
    exactly as today, the reason the run says. Where the look pose decided it before the way in was solved
    (way.sight, _sight_at_look: said there), that choice is flown, once: a press after it decides afresh."""
    if not SIGHT_BEFORE_PRESS:
        return fly_way_in(ctx, runner, legs, way.stroke, top_z, lookahead=lookahead)
    choice, way.sight = getattr(way, "sight", None), None
    if choice is not None and choice.sight is not None:
        return _fly_sight(ctx, cfg, runner, way, choice.sight, top_z, eyes, plan_ms=choice.plan_ms, ahead=choice.ahead)
    if choice is not None:
        return fly_way_in(ctx, runner, legs, way.stroke, top_z, lookahead=lookahead)
    sight, why, plan_ms = _sight_way(ctx, cfg, runner, way, legs, top_z, eyes)
    if sight is None:
        log.info("[press_demo] SIGHT: not planned (%s) — the way in as before" % why)
        runner.note("sight", planned=False, why=why, plan_ms=plan_ms)
        return fly_way_in(ctx, runner, legs, way.stroke, top_z, lookahead=lookahead)
    return _fly_sight(ctx, cfg, runner, way, sight, top_z, eyes, plan_ms=plan_ms)


def _wrist_gravity():
    from box_opening.runtime import approach

    return approach._gravity().wrist_holding


def tip_load_at(q):
    """The wrist joints' holding torque per newton pulled straight down at
    the fingertip's contact point, with the arm at `q`."""
    from box_opening.runtime import approach

    return [float(v) for v in approach._gravity().tip_load(q, CONTACT_TOOL)]


def touch_leg(ctx, cfg, pts, quat, world, reference):
    """The TOUCH as a straight line down: stops at first contact
    (cfg.contact_nm on the compensated residual, against the free-air
    `reference` read at the stroke's start). Every trip is a surface found
    — how far above the button is touch_verdict's to judge from where the
    fingertip stopped; no trip found no surface."""
    guard = GuardSpec(touch_nm=cfg.contact_nm, trip="touch", gravity=_wrist_gravity(), reference=reference)

    def verify(v):
        if v.outcome == "touch":
            peak = "" if v.torque_peak is None else " at %.1f Nm" % v.torque_peak
            return True, "surface found%s" % peak
        if v.outcome == "arrived":
            return False, "no surface within %.0f mm below the aimed button" % (cfg.travel_m * 1000)
        return False, "touch %s" % v.outcome

    return line_leg(ctx, "press:down", pts, quat, cfg.press_speed, guard, world, verify)


def drag_guard(reference, hang_k=None):
    """Free air, nothing to meet: DRAG_NM of compensated residual on any
    wrist joint is a strike, and (with `hang_k`) HANG_N of pull at the
    fingertip is the box coming along."""
    return GuardSpec(
        touch_nm=DRAG_NM,
        trip="obstruction",
        gravity=_wrist_gravity(),
        reference=reference,
        hang=None if hang_k is None else (list(hang_k), HANG_N),
    )


def unload_guard(model, reference, hang_k):
    """Leaving the button: the leg starts loaded (the touch's contact), so
    only the push's own backstop bounds the residual — but any PULL at the
    fingertip past HANG_N, against the free-air `reference`, stops it."""
    return GuardSpec(
        touch_nm=float(model.touch_nm),
        trip="obstruction",
        gravity=_wrist_gravity(),
        reference=reference,
        hang=(list(hang_k), HANG_N),
    )


def compliant(ctx):
    """A compliant run (PlannerClient.compliant): impedance, nothing stops it."""
    return bool(getattr(ctx.client, "compliant", False))


def let_go(ctx):
    """A compliant stop lets go: the driver's joint spring holds where the
    arm stands (PlannerClient.release), no longer pulling it toward the
    reference it was stopped at — below the button, or the next point of a
    path cut short. Only where the arm is loaded or was stopped part-way:
    between legs in free air the reference is a leg's end, the arm at rest
    there, and a release would only add its own sag. A way home from the
    box that did not get home lets go: a leg of it stopped part-way, or,
    where a plan was refused instead, that sag is all it costs. A client
    with no release lets nothing go."""
    getattr(ctx.client, "release", lambda: None)()


def let_go_part_way(ctx, res):
    """let_go after a compliant runner.run (`res`, its results) that failed
    part-way: the runner flew its last execution and the driver reported
    progress on it, so the springs pull on toward its next point, its
    feed-forward on. One that did not start — the runner's gates, the
    client's own or the driver refused it, no progress — left the arm at
    rest at a leg's end: nothing to let go of, as _fly_way_in's way in that
    did not start. Nor in a guarded run, whose POSITION goals hold where
    they stopped. Called after the run returns, never with a goal in
    flight."""
    last = res[-1] if res else None  # the runner returns at the first leg that fails
    if compliant(ctx) and last is not None and not last.ok and last.flown_traj is not None and bool(last.progress):
        let_go(ctx)


def gains_text(profile):
    """A driver gains profile, or a custom spec (constants.CustomGains), as
    the console names it, e.g. "RIGID (Kq 400/400 N·m/rad on joints 1-4/5-7,
    zeta 1.0)": a custom spec's zeta too, its own, since one name has flown
    more than one (RIGID at 0.7 until 2026-10-29)."""
    p = profile if isinstance(profile, CustomGains) else int(profile)
    kq = IMPEDANCE_KQ.get(p)
    name = IMPEDANCE_NAMES.get(p, "gains profile %s" % (p,))
    if kq is None:
        return name
    zeta = ", zeta %s" % (p.zeta,) if isinstance(p, CustomGains) else ""
    return "%s (Kq %g/%g N·m/rad on joints 1-4/5-7%s)" % (name, kq[0], kq[4], zeta)


def free_guard(ctx, reference, hang_k=None):
    """drag_guard for a free-air leg — none in a compliant run, which stops
    for nothing it reads."""
    return None if compliant(ctx) else drag_guard(reference, hang_k)


def free_line_speed(ctx):
    """The cruise fraction of a plan-free line in free air, nothing under
    the hand but the lid it may carry: COMPLIANT_FREE_LINE_SPEED in a
    compliant run, which no guard has to stop in time and whose every
    motion the runner re-times under the wrist's ceiling and meets at
    COMPLIANT_JUNCTION_SPEED — read from the same flag (runtime/runner.py
    Runner.retime_params), so no line flies at it without them; else
    FREE_LINE_SPEED, a guarded run's."""
    return COMPLIANT_FREE_LINE_SPEED if compliant(ctx) else FREE_LINE_SPEED


def residual(gravity, ref, now):
    """What gravity does not explain between two (efforts, joints) readings."""
    return [
        (float(e1) - float(e0)) - (float(h1) - float(h0))
        for e0, e1, h0, h1 in zip(ref[0], now[0], gravity(ref[1]), gravity(now[1]), strict=False)
    ]


def down_force(k, r):
    """The residual `r` read as a pull straight down at the fingertip (N)."""
    kk = sum(float(v) * float(v) for v in k)
    return 0.0 if kk <= 0.0 else sum(float(a) * float(b) for a, b in zip(k, r, strict=False)) / kk


def gravity_mismatch(gravity, a, b):
    """Why the gravity model does not describe this arm, or None: the wrist
    joints' measured change between two rest readings `a` -> `b` against the
    model's. A sign error is off by twice the change, a wrong URDF or a
    payload by its own size."""
    r = residual(gravity, a, b)
    dh = [float(h1) - float(h0) for h0, h1 in zip(gravity(a[1]), gravity(b[1]), strict=False)]
    for j, (rj, dj) in enumerate(zip(r, dh, strict=False)):
        if abs(rj) > GRAVITY_CHECK_NM + GRAVITY_CHECK_FRAC * abs(dj):
            return "joint_%d's effort changed %+.2f Nm where the arm's gravity model says %+.2f" % (j + 4, dj + rj, dj)
    return None


def judge_box_moved(first_xy, again_xy):
    """The press moved the box by this much (m), from two aims of its button."""
    return math.hypot(float(again_xy[0]) - float(first_xy[0]), float(again_xy[1]) - float(first_xy[1]))


def oblique_aim_available():
    """Whether this install's wrist aim takes the reach-out's priors (the
    oblique aim, perception/button_aim): without it the look pose is flown
    for nothing."""
    import inspect

    from box_opening.perception.button_aim import ButtonAimer

    params = inspect.signature(ButtonAimer).parameters
    return "lid_z" in params and "prior_xy" in params


# The tilted look's own budget and fix (press_demo.STAGING_FIX_S and
# button_aim.MIN_HITS are the straight-down aim's, where most frames hit).
# Flatbot 2026-10-27: three agreeing hits took 14, 19 and 25 frames
# (1.38-1.78 s), and at 15:19 the first hit did not agree, so three more
# were needed. A compliant run aimed the moment the look leg arrived, with no
# at-rest read before it: 16:23's 1.78 s included the settle and left 0.72 s
# of the 2.5, and a timeout ends the run with nothing pressed. The aim
# returns on its fix: the longer budget is spent only where it would have
# timed out. The wait for a still arm before it (_aim) is its own, at most
# client.STILL_TIMEOUT_S.
REACH_AIM_S = 4.0
# two agreeing hits among the last four (button_aim.agreeing_fix), as
# depth_press.look's LOOK_HITS: one outlier no longer costs three hits
REACH_AIM_HITS = 2


def _aim(node, watcher, yaw, lid_z, prior_xy, runner, tag, min_hits=None, lid_by_view=False):
    """(got, status, the knob's height above its lid in mm, the press point
    as the wrist measured it) from aim_button_at_staging, within REACH_AIM_S
    and on REACH_AIM_HITS agreeing hits (`min_hits` where given), with
    `lid_by_view` the lid judged against `lid_z` as a frame of this view
    measured it (lid_under_look, _aim_heights), got's point moved
    AIM_FORWARD_M out from the arm (aim_forward). got's z is raised by the wrist's
    table offset (button_aim.ButtonAimer.fix): the height the arm and the
    scene camera are compared with. The measured point is the one the
    wrist's own readings are judged against — the lid after the press, the
    depth press's depth from over the box — so the wrist's own error
    cancels, as it did before the raise (flatbot 2026-10-27 15:19: the aim
    14 mm off the wrist's depth under the fingers measured, 36 mm raised).

    The arm stands still first (runner.wait_still, noted 'still' before
    `tag`): the aim's own still test passes frames from an arm creeping
    after the look (16:23 2026-10-28: its first two hits read the knob
    -7.2 and -5.5 mm above its lid, the pair that agreed +1.1 and +0.7).
    Its first frame may be one shot just before the wait passed (on 15:45's
    looks, in the creep's last 0.1-0.15 s, the tool under 15 mm/s). A
    recheck right after an aim, nothing flown between, finds it still at
    once (client.wait_still)."""
    from box_opening.tasks.press_demo import aim_button_at_staging

    if runner is not None:
        runner.wait_still(tag)
    seen = {}
    got, status = aim_button_at_staging(
        node,
        watcher,
        yaw,
        timeout_s=REACH_AIM_S,
        runner=runner,
        tag=tag,
        out=seen,
        lid_z=lid_z,
        prior_xy=prior_xy,
        min_hits=REACH_AIM_HITS if min_hits is None else int(min_hits),
        lid_by_view=lid_by_view,
    )
    measured = seen.get("measured_xyz", None if got is None else got[0])
    if got is not None:
        got = (aim_forward(got[0]), got[1])  # what the hand goes by; `measured` stays the wrist's own
    return got, status, seen.get("button_up_mm"), measured


def _aim_heights(prior_button, look):
    """(lid_z, the rest of _aim's arguments) for an aim at `prior_button`: its own top, or `look`
    (lid_under_look's top) with the lid judged against it as it is. The table is the run's either way."""
    if look is None:
        return prior_button[2], {}
    return look, {"lid_by_view": True}


def judge_knob(node, watcher, yaw, prior_button, runner, first, look=None):
    """The open/shut call before the press (press_demo.knob_call) on
    `first`, the look's aim (_aim's got, status, knob mm, measured). A
    knob read neither flush nor up, or not read, is aimed at once more from
    the same pose ('reach-recheck'), judged against the lid top the first
    was (`look`: lid_under_look's, _aim_heights), and that aim decides
    where it read the knob: still in between, the box is taken for open (the wrist study's
    band, press_demo.KNOB_SHUT_BELOW_MM). Returns (the deciding aim, its
    call, every reading in order), the call noted ('knob_call')."""
    from box_opening.tasks.press_demo import knob_call

    aim, reads = first, [first[2]]
    call = knob_call(first[2])
    looks = 1
    if call in ("band", "unread"):
        lid_z, by_look = _aim_heights(prior_button, look)
        again = _aim(node, watcher, yaw, lid_z, prior_button[:2], runner, "reach-recheck", **by_look)
        looks += 1
        if again[0] is not None:
            reads.append(again[2])
            if knob_call(again[2]) != "unread":
                aim, call = again, knob_call(again[2])
    runner.note(
        "knob_call",
        before_press=1,
        looks=looks,
        reads_mm=[None if r is None else round(float(r), 1) for r in reads],
        call=call,
        pressed=call == "shut",
    )
    return aim, call, reads


def aim_forward(xyz):
    """The wrist's aim `xyz` moved AIM_FORWARD_M farther from the arm along
    its bearing from arm_mount, its height kept: the cameras' error."""
    x, y, z = (float(v) for v in xyz)
    d = math.hypot(x, y)
    return (x + AIM_FORWARD_M * x / d, y + AIM_FORWARD_M * y / d, z)


def _lid_z(button_z, up_mm):
    return None if up_mm is None else float(button_z) - float(up_mm) / 1000.0


# THE AIM WITHOUT A STOP FOR IT (owner 2026-12-07: "create ... 24"). The look's aim stood the arm at the look pose for
# its frames: wait_still, the look frame (lid_under_look), then the aim (_aim: REACH_AIM_HITS agreeing hits, up to
# REACH_AIM_S; 0.9 s of run 4's 4.1 s there, 2026-12-04, at full speed). Its frames are taken while the look flies
# instead (moving_look, hosted on reach:look after the look's lookahead: what flight that leaves), each placed by the
# arm's joints at its own stamp (button_aim, THE AIM WHILE THE ARM FLIES), and the aim so taken is USED only where it
# proves itself: MOVING_HITS hits from poses of their own agreeing within MOVING_AGREE_M, each with the camera under
# MOVING_SPEED_MAX_MPS at the button, within PRIOR_MAX_M of the find's button, and its lid within LID_PRIOR_TOL_M of
# the look frame's top where that frame has one (_moving_holds). Anything less: the standing aim, exactly as before.
# The node's `aim_moving` (constants.AIM_MOVING_ENV, aim_moving_mode): "shadow" (the default) takes it and records it
# beside the standing aim, which is done and used as before, and how far apart the two are (row 'aim_moving'); "on"
# uses it where it proves itself; "off" takes none. The owner turns it on from the TUI once the shadow rows agree.
# What still stands the arm at the look pose with it on: the look frame (lid_under_look: a still arm and a frame, its
# finder; 0.2-0.6 s), and with the free air in the joint impedance the sight's plan (its wait_still and the lens read
# at rest, then its own stop and frames at the sight pose: its accuracy). Its knob recheck (judge_knob) is a standing
# aim, as before. Not flown
AIM_MOVING_MODES = ("shadow", "on", "off")
AIM_MOVING_TAG = "reach-aim-moving"
# After the look's own end (the driver's progress at 1) frames still land that were shot as it ended (a wrist frame
# arrives ~36 ms after its stamp, and judging one takes 45-75 ms): they are taken for this long more. The arm stands
# then; a frame from where it stands is no new pose (MOVING_POSE_*)
AIM_MOVING_TAIL_S = 0.1
# With no progress heard from the driver the frames stop this many times the look's re-timed flight after it was sent
# (a run at a quarter speed flies it four times as long), and a second more
AIM_MOVING_BACKSTOP = (
    1.0  # (4.0 until the safety review of 2026-12-07, finding 2: a look the driver ended early held the run 7-9 s)
)


def aim_moving_mode(env=None):
    """The node's `aim_moving` for this run (constants.AIM_MOVING_ENV): "on" or "shadow" where it says so; anything
    else, unset too, "off", as the node's own default (review of #139, 2026-12-08: a mistyped value ran as shadow).
    Read at each call: a run's environment is its own."""
    value = str((os.environ if env is None else env).get(AIM_MOVING_ENV, "")).strip().lower()
    return value if value in ("on", "shadow") else "off"


@dataclass
class MovingLook:
    """The look's aim taken while the arm flies (THE AIM WITHOUT A STOP FOR IT): `mode` (aim_moving_mode), `aimer` (a
    button_aim.MovingAimer, None where none could be: `why`), `left_s` how much of the look's re-timed flight was left
    when its frames began, `took_s` how long they were taken for, `past_end_s` how long after the look's end (the
    driver's progress at 1) the last was judged (None: none after it), `t0` when they began (time.monotonic()),
    `broke` what raised while they were taken (then none is taken)."""

    mode: str
    aimer: object = None
    why: str = None
    left_s: float = None
    took_s: float = None
    past_end_s: float = None
    t0: float = None
    broke: str = None  # what raised while its frames were taken: then it is none

    def fix(self):
        return None if self.aimer is None or self.broke else self.aimer.fix()

    def why_not(self):
        """Why it did not prove itself, or None where it did."""
        if self.broke:
            return self.broke
        if self.aimer is None:
            return self.why
        if self.t0 is None:
            return "no frames taken while the look flew (%s)" % (self.why or "the look hosted none")
        return self.aimer.why_not()

    def record(self, standing=None, used=False, why=None):
        """The run record's 'aim_moving': what was taken in flight and whether it was used (`used`; `why` not), and,
        `standing` the standing aim's measured point (shadow), how far apart the two are."""
        fx = self.fix()
        a = self.aimer
        hits = [] if a is None else a.hits
        t0 = hits[0].t if hits else None
        row = dict(
            mode=self.mode,
            proven=fx is not None,
            used=bool(used),
            why=why if why is not None else self.why_not(),
            frames=None if a is None else a.frames,
            # each hit: where, the camera's speed at the button, kept under the bound, its stamp after the first's
            hits=[
                dict(
                    xyz=[round(v, 4) for v in h.xyz],
                    speed_mm_s=round(1000 * h.speed_mps, 1) if math.isfinite(h.speed_mps) else None,
                    kept=h.kept,
                    at_s=round(h.t - t0, 3),
                )
                for h in hits
            ],
            fix_hits=None if fx is None else list(fx.hits),
            measured=None if fx is None else [round(v, 4) for v in fx.measured],
            press_xyz=None if fx is None else [round(v, 4) for v in fx.xyz],
            rejects=None if a is None else dict(a.rejects.most_common(8)),
            left_s=None if self.left_s is None else round(self.left_s, 3),
            took_s=None if self.took_s is None else round(self.took_s, 3),
            past_end_s=None if self.past_end_s is None else round(self.past_end_s, 3),
        )
        if standing is not None:
            row["standing"] = [round(float(v), 4) for v in standing]
            if fx is not None:
                row["apart_mm"] = round(
                    1000 * math.hypot(fx.measured[0] - standing[0], fx.measured[1] - standing[1]), 1
                )
                row["dz_mm"] = round(1000 * (fx.measured[2] - float(standing[2])), 1)
            # every hit's distance from the standing aim, beside its speed: what the stamp's error is
            row["hit_apart_mm"] = [
                round(1000 * math.hypot(h.xyz[0] - standing[0], h.xyz[1] - standing[1]), 1) for h in hits
            ]
        return row


def camera_by_joints(lens):
    """fk_cam for button_aim.pose_from_joints: the wrist camera's (rot, trans) at joints q, the arm's own kinematics
    (approach._chain) and `lens` (depth_press.lens_in_hand's: the lens from the tool frame and its axes, in the
    hand's), read with the arm at rest: TF's own placement of the camera, at the joints given."""
    from box_opening.runtime import approach

    off = np.asarray(lens[0], float)
    r_hand = np.asarray(lens[1], float)

    def fk_cam(q):
        R, t = approach._chain().fk(q)
        R = np.asarray(R, float)
        return R @ r_hand, np.asarray(t, float) + R @ off

    return fk_cam


def moving_look(ctx, watcher, lens, prior_button, mode=None):
    """The MovingLook for the look's aim at `prior_button` (the find's: its xy, its top the lid it is judged by, as the
    standing aim's without a look frame), on the watcher's table, `lens` the lens in the hand read at rest (None: no
    aim in flight). None where `mode` (aim_moving_mode's, by default) is "off"."""
    from box_opening.perception.button_aim import MovingAimer, pose_from_joints

    mode = aim_moving_mode() if mode is None else mode
    if mode == "off":
        return None
    out = MovingLook(mode)
    grab = getattr(watcher, "grab", None)
    if grab is None:
        out.why = "no wrist camera"
    elif lens is None:
        out.why = "no lens in the hand read at rest"
    elif getattr(watcher, "table_z", None) is None:
        out.why = "no table to judge the lid on"
    else:
        fk_cam = camera_by_joints(lens)
        client = ctx.client

        def pose_at(t):
            return pose_from_joints(client.joint_history(), t, fk_cam)

        out.aimer = MovingAimer(
            grab, ctx.model, watcher.table_z, pose_at, lid_z=prior_button[2], prior_xy=prior_button[:2]
        )
    return out


def fly_moving_aim(node, client, moving, flight_s):
    """`moving`'s frames (a MovingLook) while the goal client.execute is flying runs (its last_execution: when it was
    sent, the driver's progress): from now, what the look's lookahead left of its flight, until the aim proves itself
    or the look ends (progress 1) and AIM_MOVING_TAIL_S more, or AIM_MOVING_BACKSTOP times the look's re-timed
    `flight_s` with no progress heard. Spins `node` (frames, joints, the driver's feedback). An abort asked for returns
    at once (client.execute cancels); a Ctrl+C goes on up."""
    from box_opening.tasks.press_demo import _spin_detect

    if moving is None or moving.aimer is None:
        return
    info = getattr(client, "last_execution", None) or {}
    t0 = time.monotonic()
    sent = float(info.get("sent_at", t0))
    moving.t0 = t0
    moving.left_s = max(0.0, float(flight_s) - (t0 - sent))
    backstop = sent + AIM_MOVING_BACKSTOP * float(flight_s) + 1.0
    ab = getattr(client, "_abort", None)
    ended = None
    while True:
        now = time.monotonic()
        if ab is not None and ab.requested:
            break
        if ended is None and float(info.get("progress", 0.0) or 0.0) >= 1.0:
            ended = now
        if (ended is not None and now - ended >= AIM_MOVING_TAIL_S) or now >= backstop:
            break
        _spin_detect(node)
        n0 = moving.aimer.frames
        if moving.aimer.tick():
            break
        if moving.aimer.frames == n0:
            time.sleep(0.005)
    end = time.monotonic()
    moving.took_s = end - t0
    moving.past_end_s = None if ended is None else end - ended


def _moving_holds(moving, look):
    """Why the aim taken in flight (`moving`, a MovingLook) is not the look's aim (THE AIM WITHOUT A STOP FOR IT), or
    None where it is: it proved itself, and its lid stands within LID_PRIOR_TOL_M of the look frame's top (`look`,
    lid_under_look's; None: no such frame)."""
    from box_opening.perception.button_aim import LID_PRIOR_TOL_M

    if moving is None:
        return "none taken"
    fx = moving.fix()
    if fx is None:
        return moving.why_not()
    if look is not None and math.isfinite(fx.lid_z) and abs(fx.lid_z - float(look)) > LID_PRIOR_TOL_M:
        return "its lid %.0f mm from the look frame's top" % (1000 * (fx.lid_z - float(look)))
    return None


def _moving_aim(watcher, moving, yaw, runner, tag="reach-aim"):
    """The look's aim as _aim returns it — ((the press point moved AIM_FORWARD_M out, yaw), status, the knob over its
    lid in mm, the press point as measured) — from the aim taken in flight (`moving`, proven: _moving_holds), with
    the standing aim's AIM line, its frame saved and the watcher's aim kept as aim_button_at_staging keeps them (the
    newest of its hits' frame, placed by the joints at its stamp), and its row (`tag`, moving=True)."""
    from box_opening.perception.button_aim import MOVING_AGREE_M, MOVING_SPEED_MAX_MPS
    from box_opening.tasks.press_demo import (
        _table_offset_words,
        save_aim_frame,
        table_offset_warning,
    )

    fx = moving.fix()
    a = moving.aimer
    newest = a.hits[max(fx.hits)]
    s = newest.sighting
    up_mm = None if fx.above_m is None else 1000.0 * fx.above_m
    status = "%d of %d hits agree in %d frames, taken while the look flew" % (len(fx.hits), len(a.hits), a.frames)
    log.info(
        "[press_demo] AIM: button circle at pixel (%.0f, %.0f) r %.0f px, %.0f mm across, %s above its own lid%s; "
        "pressing its centre; %d hits from poses of their own agree within %.0f mm, the camera under %.0f mm/s at "
        "the button (%d hits, %d frames, taken while the look flew)"
        % (
            s.uv[0],
            s.uv[1],
            s.r_px,
            1000 * s.diameter_m,
            "height unknown" if up_mm is None else "%+.1f mm" % up_mm,
            _table_offset_words(fx.table_off, fx.table_raw),
            len(fx.hits),
            1000 * MOVING_AGREE_M,
            1000 * MOVING_SPEED_MAX_MPS,
            len(a.hits),
            a.frames,
        )
    )
    warn = table_offset_warning(fx.table_raw)
    if warn is not None:
        log.info(warn)
    judged = (newest.frame, newest.cam, {})
    folder = save_aim_frame(watcher.grab, s, tag, frame=judged)
    watcher.last_aim_frame = (tag, judged, fx.table_raw)  # the lid's room map (reach_lid_off.aim_cloud)
    watcher.last_aim, watcher.last_aim_capture = tuple(float(v) for v in fx.xyz), folder
    if runner is not None:
        runner.note(
            tag,
            moving=True,
            seam_uv=[round(v, 1) for v in s.uv],
            r_px=round(s.r_px, 1),
            diameter_mm=round(1000 * s.diameter_m, 1),
            press_xyz=[round(v, 4) for v in fx.xyz],
            measured_z=round(fx.measured[2], 4),
            button_above_lid_mm=None if up_mm is None else round(up_mm, 1),
            table_offset_mm=round(1000 * fx.table_off, 1) if math.isfinite(fx.table_off) else None,
            table_offset_raw_mm=round(1000 * fx.table_raw, 1) if math.isfinite(fx.table_raw) else None,
            table_offset_warn=warn is not None,
            hits=len(a.hits),
            frames=a.frames,
            agreeing=list(fx.hits),
            capture=None if folder is None else str(folder),
        )
    return (aim_forward(fx.xyz), yaw), status, up_mm, tuple(float(v) for v in fx.measured)


def look_aim(node, watcher, yaw, prior_button, runner, look, moving):
    """The look's aim (_aim's four), THE AIM WITHOUT A STOP FOR IT: the one taken in flight (`moving`, a MovingLook or
    None) where its mode is "on" and it holds (_moving_holds), else the standing aim (_aim) exactly as before, judged
    by `look` (lid_under_look's top) as ever; the 'aim_moving' row says which and why, and in "shadow" how far the
    two aims are apart."""
    if moving is not None and moving.mode == "on":
        why = _moving_holds(moving, look)
        if why is None:
            log.info("[press_demo] AIM: taken while the look flew (aim_moving on): no stand at the look pose for it")
            got = _moving_aim(watcher, moving, yaw, runner)
            runner.note("aim_moving", **moving.record(used=True))
            return got
        log.info("[press_demo] AIM: not the one taken while the look flew (%s) — aiming from the look pose" % why)
    lid_z, by_look = _aim_heights(prior_button, look)
    got = _aim(node, watcher, yaw, lid_z, prior_button[:2], runner, "reach-aim", **by_look)
    if moving is not None:
        row = moving.record(standing=got[3], why=_moving_holds(moving, look) if moving.mode == "on" else None)
        runner.note("aim_moving", **row)
        if moving.mode == "shadow" and row.get("apart_mm") is not None:
            log.info(
                "[press_demo] AIM (shadow): the aim taken while the look flew is %.1f mm from the standing one "
                "(%+.1f mm in height); the standing one decides" % (row["apart_mm"], row["dz_mm"])
            )
    return got


# THE PRESS'S TOP (owner 2026-12-04: implement all speed-ups — the press's slow band at the real lid top). A compliant
# press goes by the highest top it has: the cameras' (the scene camera's, the wrist's own find, the aim's) and the
# button's top as the container's own model stands it on the table the cameras measured (model_top: its
# button_offset over its base, the dims' height for a flush button, 0.121 for the pink canister, measured
# 2026-09-23). The cameras read a lid's top low: every press since 2026-11-12 met its button 40-45 mm over their
# top (depth_press's PRESS_BY_FORCE note), run 4 of 2026-12-04 38 mm (20 of them the fingers reaching past the point
# the heights go by, FINGERS_PAST_MODEL_M), the scene camera having the box 96.8 mm tall against the model's 121 on
# a table it read at 0.1495 (surveyed 0.149): the model's top 0.2705, 24 mm over the cameras' 0.2463, where the
# pads came down on it at ~0.265. The stroke's slow part (depth_press.compliant_stroke: TOUCH_SLOW_M, 35 mm of the
# heights point over the top, the real pads 15 mm over it) and its contact band (watch_press) stand over that top,
# the stroke reaching on down, slowly and watched, to the lowest camera's top before a press finds nothing
# (ctx.press_low_top_z, depth_press.LOW_TOP_REACH_MAX_M), and the reach's proof, the look and the way in go by it.
# At full speed the approach above the slow part flies ~40 mm/s (run 4's at 0.25x: 10), where a button met is
# ~3 N past the 12 N its force is read at by the time the stroke stops (STROKE_STOP_MARGIN_N's note: up to ~70 N/s
# then at 25 mm/s): run 4's was met 3 mm above the slow part. A model's top more than LOW_TOP_REACH_MAX_M over the
# cameras' highest is no measure of this box (another container, a table misread): said, and the cameras' stand.
# Within a micrometre of theirs it is theirs. Not flown
MODEL_TOP_SAME_M = 1e-6
MODEL_TOP_WHOSE = "the container's own height over the table the cameras measured"


def model_top(ctx, watcher, fix):
    """(The button's top as the container's own model stands it on the table the cameras measured, that table), or
    None where none was: the run's (main's adopt_scene_table puts the scene camera's on the watcher), else the one
    `fix` measured where the box stands. Never the world file's: nothing about the scene is configured."""
    for z in (getattr(watcher, "table_z", None), getattr(fix, "table_z_scene", None)):
        if isinstance(z, int | float) and math.isfinite(float(z)):
            return float(z) + float(ctx.model.button_offset[2]), float(z)
    return None


def model_over(ctx, watcher, fix, tops):
    """The container's own top (model_top) where the press goes by it (THE PRESS'S TOP): higher than every one of
    `tops` (the cameras' heights, m) and no more than depth_press.LOW_TOP_REACH_MAX_M over the highest. Returns
    (its z, the table, None); (None, the table, why) where it stands too far over them; (None, None, None) where no
    table was measured or no camera's top judges it, or it is no higher than theirs."""
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    got = model_top(ctx, watcher, fix)
    if got is None or not tops:
        return None, None, None
    z, table = got
    high = max(float(t) for t in tops)
    if z <= high + MODEL_TOP_SAME_M:
        return None, None, None
    if z - high > dp.LOW_TOP_REACH_MAX_M:
        return (
            None,
            table,
            "%s puts its top at %.3f, %.0f mm over the cameras' %.3f — more than %.0f mm: no measure of this box"
            % (MODEL_TOP_WHOSE, z, 1000 * (z - high), high, 1000 * dp.LOW_TOP_REACH_MAX_M),
        )
    return z, table, None


def press_top(ctx, runner, watcher, fix, button, cameras, said=True):
    """The press's top before the aim (THE PRESS'S TOP): `button` (x, y, the top the cameras give the reach) at the
    container's own top where model_over takes it over `cameras` (the cameras' tops, m), the press's lower top
    (ctx.press_low_top_z: the stroke reaches on down to the lowest of them) set; else `button` as it is, no lower
    top. `said`: the console says which, and the record ('press_top'). Returns the button the reach goes by."""
    from box_opening.tasks import depth_press as dp  # imports this module: not at the top

    ctx.press_low_top_z = None
    learned_over(ctx, watcher, fix, cameras)
    z, table, why_not = model_over(ctx, watcher, fix, cameras)
    if said and (z is not None or why_not is not None):
        runner.note(
            "press_top",
            cameras=[round(float(t), 4) for t in cameras],
            table=None if table is None else round(table, 4),
            model=None if z is None else round(z, 4),
            taken=z is not None,
            why=why_not,
        )
    if z is None:
        if said and why_not is not None:
            log.info("[press_demo] TOP: %s; the press goes by the cameras'" % why_not)
        return tuple(float(v) for v in button)
    low = min(float(t) for t in cameras)
    if z - low <= dp.LOW_TOP_REACH_MAX_M:
        ctx.press_low_top_z = low
    if said:
        log.info(
            "[press_demo] TOP: %s (%.3f) puts the button's top at %.3f, %.0f mm over the cameras' %.3f: the press "
            "goes by it, slowly from %.0f mm over it, on down to the cameras' top before a press finds nothing"
            % (MODEL_TOP_WHOSE, table, z, 1000 * (z - max(cameras)), max(cameras), 1000 * dp.TOUCH_SLOW_M)
        )
    return (float(button[0]), float(button[1]), z)


# THE BUTTON'S LEARNED TOP (owner 2026-12-07: the robot learns from its own presses how high the button stands over
# the table; tasks/press_learn): where the container's presses over this camera's table are enough, the stroke's slow
# part starts over the highest of them on today's table (depth_press.slow_of), not TOUCH_SLOW_M over the press's top.
# Which camera's table the press goes by is the fix's whose table it is (the run's table is the fix's own: main's
# adopt_scene_table, look_again); a table no fix here measured (the world file's, another look's) is the run's own
# pool. Not flown
def _table_by(fix, table):
    """Whose `table` (m) is: "wrist" or "scene" where it is `fix`'s own (its source's), else "run"."""
    own = getattr(fix, "table_z_scene", None)
    if isinstance(own, int | float) and math.isfinite(float(own)) and abs(float(own) - float(table)) < 1e-6:
        return "wrist" if getattr(fix, "source", None) == "wrist" else "scene"
    return "run"


def learned_over(ctx, watcher, fix, cameras):
    """ctx.press_learned (press_learn.expected) for the press onto the button whose tops the cameras give as `cameras`
    (m), on the table model_top measured (THE BUTTON'S LEARNED TOP): None where none was measured, or no camera's top
    judges it (a rough fix's). Never raises: a top not learned leaves the press's top as before."""
    from box_opening.tasks import press_learn

    ctx.press_learned = None
    got = model_top(ctx, watcher, fix)
    if got is None or not cameras:
        return None
    model_z, table = got
    try:
        ctx.press_learned = press_learn.expected(
            press_learn.container_of(ctx), table, _table_by(fix, table), model_z, max(float(t) for t in cameras)
        )
    except Exception as e:  # noqa: BLE001 - the press goes by its top
        log.info("[press_demo] (no learned top for this press: %s: %s)" % (type(e).__name__, e))
    return ctx.press_learned


def _stopped_by(res):
    """What stopped a guarded free-air leg, for its STOP line: a trip is
    something met; anything else says itself (15:34 2026-10-27: "met
    something" printed for a guard that only lost its stream)."""
    last = res[-1]
    if last.outcome == "touch":
        return "met something"
    return "stopped (%s)" % (last.detail or last.outcome)


def _settled(ctx, where):
    got = ctx.client.settled_efforts()
    if got is None:
        log.info(
            "[press_demo] STOP: no steady joint efforts at %s — the reach-out's guards cannot be referenced" % where
        )
    return got


def _line(ctx, xyz, quat, **gate):
    """Joint waypoints for a straight line from where the arm is, or
    ([], None) when it is already there. `gate`: straight_line's
    max_step_rad, where the line is a rise off the hold
    (kinematics.EXIT_MAX_STEP_RAD), or its around_body, where a way-in line
    is re-planned round the chair (kinematics.around_body)."""
    from box_opening.runtime import approach

    chain = approach._chain()
    q = ctx.client.joints()
    _R, t = chain.fk(q)
    if float(np.linalg.norm(np.asarray(xyz, float) - np.asarray(t, float))) < LINE_MIN_M:
        return [], None
    return chain.straight_line(q, xyz, quat, **gate)


REUSE_RAD = 1e-3  # the arm this close (every joint) to where a solved line starts: it is flown as solved


def _line_from(ctx, pts, xyz, quat, **gate):
    """`pts` (a line solved earlier, ending at `xyz`) when the arm stands at
    its start, else _line from where it stands (`gate`: _line's). The runner
    refuses a plan-free line that no longer starts where the arm is all the
    same."""
    if pts and float(np.abs(np.asarray(ctx.client.joints(), float) - np.asarray(pts[0], float)).max()) < REUSE_RAD:
        return pts, None
    return _line(ctx, xyz, quat, **gate)


def _home_legs(ctx, cfg, start=None):
    """Home to the rest pose from where the arm stands — or from joints
    `start`, where it will stand (plan_way_out: the clear's end, planned
    while the way in flies) — in the full world, the way every home is
    planned (primitives.core.home_any, as press_demo's first home and
    home_arm: the soft step clear of what is known, the plan-free step off a
    joint limit — flatbot 2026-10-27 14:33, the depth press ended with
    arm_joint_6 0.043 rad from its limit and home was refused
    START_IN_LIMIT_MARGIN —, the runner's sanity gate at planning, the table
    check, the waypoints). Until 2026-11-11 this home had the limit step
    alone. The planner's own refusal is raised as it is, asked for once
    (ask_again False): the callers answer it themselves (the back-off, the
    next way out). Raises the last refusal."""
    from box_opening.primitives.core import home_any
    from box_opening.tasks.press_demo import rest_joints

    rest = list(rest_joints(cfg))
    q = ctx.client.joints() if start is None else start
    state = PlanState(joints=[float(v) for v in q], chain=0)

    def plan_to(at, name, goal):
        return as_home(_plan_motion(ctx, at, name, ("joints", list(goal)), _full_world(ctx), HOME_SPEED)[0])

    return home_any(
        ctx, state, rest, plan_to, who="[press_demo]", goal_words="the rest pose", plan_words="home", ask_again=False
    )


def _back_off(ctx, runner, ref=None, why=None, lets_go=True):
    """Straight back toward the arm by REACH_PULLBACK_M, level, at the
    hand's own attitude — guarded, like the slide out: out of the
    padded cuboid of a box that is not where the arm's pose was planned
    around, so the planner takes the start again. Guarded against `ref`, a
    free-air reading the caller already holds, else one read here. `why`:
    the planner's refusal of home from here, printed as it said it — not
    always the box's padded volume (INVALID_START_STATE_JOINT_LIMITS takes
    the back-off too). False when it cannot be flown or met something; a
    compliant one stopped part-way lets go there (let_go_part_way) unless
    `lets_go` is False (_go_home's)."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import mat_to_quat_xyzw

    chain = approach._chain()
    q = ctx.client.joints()
    R, t = chain.fk(q)
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    d = math.hypot(bx, by)
    target = [float(t[0]) - REACH_PULLBACK_M * bx / d, float(t[1]) - REACH_PULLBACK_M * by / d, float(t[2])]
    quat = mat_to_quat_xyzw(R)
    pts, why_line = chain.straight_line(q, target, quat)
    if pts is None:
        log.info("[press_demo] the way back off toward the arm is not a straight line the arm can fly (%s)" % why_line)
        return False
    if not compliant(ctx):
        ref = ref or _settled(ctx, "where the arm stands")
        if ref is None:
            return False
    said = (
        "the planner sees the arm inside the box's padded volume"
        if why is None
        else "the planner refused home from here (%s)" % _short(why)
    )
    log.info("[press_demo] %s — backing %.0f cm straight off toward the arm first" % (said, 100 * REACH_PULLBACK_M))
    # from free air only (_go_home's callers), level and away from the box —
    # at FREE_LINE_SPEED in a compliant run too, not free_line_speed: it flies
    # only where the planner refused the start, the arm perhaps inside the
    # box's padded volume
    res = runner.run(
        [line_leg(ctx, "reach:back-off", pts, quat, FREE_LINE_SPEED, free_guard(ctx, ref), _full_world(ctx))],
        execute=True,
    )
    if lets_go:
        let_go_part_way(ctx, res)
    return all(r.ok for r in res)


def _planned_ahead(ctx, runner, legs):
    """`legs`, home planned before the arm stood here (_go_home's `ahead`),
    where the arm stands within DRIFT_REPLAN_RAD of where they start — the
    gap the short way round, as the start gate in front of the driver
    measures it (runtime/driver.start_gap_rad) — as the runner flies any
    planned leg from there. Else None, said on the console, and _go_home
    plans home from where the arm stands: a plan from somewhere else is
    never flown, and the runner's own re-plan of one would skip _home_legs'
    clear-margin step and _go_home's back-off. In the run log either way
    (home_ahead). None for none."""
    from box_opening.runtime.driver import start_gap_rad

    if not legs:
        return None
    off = start_gap_rad(ctx.client.joints(), legs[0].traj)
    flown = off <= DRIFT_REPLAN_RAD
    runner.note("home_ahead", flown=flown, off_rad=round(off, 4))
    if not flown:
        log.info(
            "[press_demo] the arm stands %.3f rad from where home was planned from (gate %.2f) — home is "
            "planned again from here" % (off, DRIFT_REPLAN_RAD)
        )
    return legs if flown else None


def _go_home(ctx, cfg, runner, why, ref=None, lets_go=True, ahead=None):
    """Home from free air (the look pose, or where the run started), planned
    in the full world around the box where it now is. A start the planner
    refuses INVALID_START — inside the box's padded cuboid (the box not
    where the pose was planned around: the scene camera 85 mm off,
    2026-10-22), or INVALID_START_STATE_JOINT_LIMITS, which the same test
    takes — backs straight off toward the arm first (guarded against `ref`
    when given), the refusal printed. Every refusal is in the run log.
    False — the arm holds — when the plan is refused (a STOP of its own:
    the run's last word, not the STOP that sent it home, whose class may
    be recoverable) or a move fails. A
    compliant run's back-off or home that stopped part-way lets go there
    (let_go_part_way), unless `lets_go` is False: _home_from_over_box's
    callers let go of a home that did not get there themselves. `ahead`:
    home's legs planned before the arm stood here — the full run's, from
    the look pose while the way back to it flew (reach_lid_off._stop_home)
    — flown as planned where the arm stands where they start
    (_planned_ahead), no planner call at rest; else home is planned here."""
    if why:
        log.info("[press_demo] %s — returning home" % why)
    try:
        legs = _planned_ahead(ctx, runner, ahead) or _home_legs(ctx, cfg)
    except RuntimeError as e:
        runner.note("home_refused", why=str(e)[:300])
        if "INVALID_START" not in str(e) or not _back_off(ctx, runner, ref, why=str(e), lets_go=lets_go):
            log.info(
                "[press_demo] STOP: home plan refused (%s) — the arm holds; home it with sheppy's home_arm" % _short(e)
            )
            return False
        try:
            legs = _home_legs(ctx, cfg)
        except RuntimeError as e2:
            runner.note("home_refused", why=str(e2)[:300], after="reach:back-off")
            log.info(
                "[press_demo] STOP: home plan refused (%s) — the arm holds; home it with sheppy's home_arm" % _short(e2)
            )
            return False
    res = runner.run(legs, execute=True)
    if lets_go:
        let_go_part_way(ctx, res)
    return all(r.ok for r in res)


def hand_lean(R):
    """How far the hand at attitude `R` (tool_frame in the world) leans off
    straight down (rad), as depth_press.turn_down measures it."""
    return math.acos(float(np.clip(-float(np.asarray(R, float)[2, 2]), -1.0, 1.0)))


def clear_targets(ctx, R, t, top_z=None):
    """Where a compliant run's clear takes the tool from (R, t) over the
    box, in the order they are tried: HOME_CLEAR_M + CLEAR_EXTRA_M over the
    box's padded cuboid, higher by what the hand's lean hangs the planner's
    lowest gripper spheres lower (HAND_SPHERE_OFF_AXIS_M sin(lean)) — so
    they clear it by 17 mm or more at any lean — and never lower than the
    hand; and back toward the arm along the box's bearing, CLEAR_BACK_M,
    then REACH_PULLBACK_M: where 16:23's planner took home after its 15 cm
    back-off. `top_z`: the box's top where the arm measured it (the lid's
    top as the fingers took it: reach_lid_off.box_top_z), the cuboid that
    much higher where it stands higher than the cameras' top."""
    from box_opening.worlds import planned_top_z

    over = 0.0 if top_z is None else max(0.0, float(top_z) - float(ctx.cpose.xyz[2]) - float(ctx.model.dims[2]))
    want = (
        planned_top_z(ctx.model, ctx.cpose)
        + over
        + HOME_CLEAR_M
        + HAND_SPHERE_OFF_AXIS_M * math.sin(hand_lean(R))
        + CLEAR_EXTRA_M
    )
    z = max(float(t[2]), want)
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    d = math.hypot(bx, by)
    return [[float(t[0]) - b * bx / d, float(t[1]) - b * by / d, z] for b in (CLEAR_BACK_M, REACH_PULLBACK_M)]


def _near_a_limit(ctx, q):
    """The joints `q` holds too near a limit for home to plan from without
    _home_legs' clear-margin step (primitives.ClearMarginFree.near, whose
    goal does not enter it), as text; "" when none is."""
    return ", ".join("%s %.3f rad from its limit" % jr for jr in ClearMarginFree(q).near(ctx, q))


def _clear_up_and_back(ctx, runner, R, t):
    """_clear_over_box for a compliant run: up and back toward the arm to
    the first of clear_targets whose straight line flies and leaves every
    joint room for home to plan from (_near_a_limit), else the first whose
    line flies — unguarded, at free_line_speed. Flatbot's URDF, 15:19's box
    pressed from the scene camera's top (0.3111), turned down: the 50 mm
    line ends with arm_joint_6 0.160 rad from its limit, the 150 mm one
    0.368. True when there (or already high enough), None when no line
    flies (the back-off is the fallback), False — the arm holds — when the
    leg failed."""
    from box_opening.runtime.kinematics import mat_to_quat_xyzw

    targets = clear_targets(ctx, R, t)
    if float(t[2]) >= targets[0][2]:
        return True
    quat = mat_to_quat_xyzw(R)
    up, lean = targets[0][2] - float(t[2]), math.degrees(hand_lean(R))
    chosen, whys = None, []
    for target in targets:
        back = math.hypot(target[0] - float(t[0]), target[1] - float(t[1]))
        pts, why = _line(ctx, target, quat)
        if pts is None:
            whys.append("%.0f mm back: %s" % (1000 * back, why))
            continue
        if not pts:
            return True
        near = _near_a_limit(ctx, pts[-1])
        if chosen is None or not near:
            chosen = (pts, back)
        if not near:
            break
        whys.append("%.0f mm back: %s at its end" % (1000 * back, near))
    if chosen is None:
        runner.note("depth_clear", flown=False, up_mm=round(1000 * up, 1), lean_deg=round(lean, 1), why="; ".join(whys))
        return None
    pts, back = chosen
    # the console says why a nearer target was passed over, as the run log does
    log.info(
        "[press_demo] up %.0f mm and %.0f mm back toward the arm (the hand leaning %.0f deg), clear of the box's "
        "padded volume, before home%s" % (1000 * up, 1000 * back, lean, " (%s)" % "; ".join(whys) if whys else "")
    )
    # up and away from the box, toward the look pose the hand came in from
    res = runner.run(
        [line_leg(ctx, "depth:clear", pts, quat, free_line_speed(ctx), None, _full_world(ctx))], execute=True
    )
    if any(not r.ok for r in res):
        log.info("[press_demo] STOP: the way up from over the box %s — the arm holds; check the box" % _stopped_by(res))
        return False
    runner.note(
        "depth_clear",
        flown=True,
        up_mm=round(1000 * up, 1),
        back_mm=round(1000 * back, 1),
        lean_deg=round(lean, 1),
        why="; ".join(whys) or None,
    )
    return True


@dataclass
class WayOut:
    """A compliant reach-out's way home from the stroke's start, planned
    while its way in flies (plan_way_out): the clear — joint waypoints up
    and back toward the arm to one of clear_targets, `back_m` back, the
    hand's attitude `quat` held — and the home legs planned from its end
    (_home_legs). `passed`: why a nearer target was passed over, or None."""

    clear: list
    quat: list
    home: list
    back_m: float = 0.0
    passed: str = None


def plan_way_out(ctx, cfg, q_from, quat):
    """The way home from joints `q_from` — the stroke's start, where the
    rise back up from the hold ends (depth_press.rise_back_up) — planned
    before the arm is there: _fly_way_in hands it to the runner as the way
    in's lookahead, so the planner is asked while the way in flies and
    never after the hold (16:23 2026-10-27: home refused INVALID_START after
    the clear, then a 3.54 s back-off). The clear goes to the first of
    clear_targets(fk(q_from)) whose straight line flies and leaves every
    joint room for home to plan from, else the first whose line flies, as
    _clear_up_and_back picks (15:19's box turned down: the 50 mm line ends
    with arm_joint_6 0.160 rad from its limit, the 150 mm one 0.368); home
    is planned from its end (_home_legs, its clear-margin step included),
    and a target whose home does not plan is passed over. Returns (WayOut,
    None) or (None, why)."""
    from box_opening.runtime import approach

    chain = approach._chain()
    q_from = [float(v) for v in q_from]
    R, t = chain.fk(q_from)
    whys, near_limit = [], []

    def home_from(pts, back):
        try:
            home = _home_legs(ctx, cfg, start=pts[-1])
        except RuntimeError as e:
            whys.append("%.0f mm back: home refused (%s)" % (1000 * back, _short(e)))
            return None
        return WayOut(pts, list(quat), home, back, "; ".join(whys) or None)

    for target in clear_targets(ctx, R, t):
        abort.check(ctx.client)  # hosted by the way in: a Ctrl+C goes out between two targets
        back = math.hypot(target[0] - float(t[0]), target[1] - float(t[1]))
        pts, why = chain.straight_line(q_from, target, quat)
        if pts is None:
            whys.append("%.0f mm back: %s" % (1000 * back, why))
            continue
        pts = [[float(v) for v in q] for q in pts]
        near = _near_a_limit(ctx, pts[-1])
        if near:
            whys.append("%.0f mm back: %s at its end" % (1000 * back, near))
            near_limit.append((pts, back))
            continue
        way = home_from(pts, back)
        if way is not None:
            return way, None
    for pts, back in near_limit:
        way = home_from(pts, back)
        if way is not None:
            return way, None
    return None, "; ".join(whys) or "no clear target"


def _clear_over_box(ctx, runner, ref):
    """From over the box, before its home is planned: straight up until the
    tool stands HOME_CLEAR_M above the box's cuboid as the planner pads it
    (worlds.planned_top_z) — the gripper base's collision spheres reach 48
    mm below tool_frame straight down, and a start among them is refused
    (20:04: INVALID_START twice, the arm held over the box). Slow, drag- and
    hang-guarded against the free-air `ref`: the hang's reference,
    tip_load_at the line's start, holds only along a short vertical line.
    A compliant run goes up as far as the hand's lean needs and back toward
    the arm instead (_clear_up_and_back). True when there (or already
    clear), None when no straight line flies from here (the back-off is the
    fallback), False — the arm holds — when it met something."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import mat_to_quat_xyzw
    from box_opening.worlds import planned_top_z

    R, t = approach._chain().fk(ctx.client.joints())
    if compliant(ctx):
        return _clear_up_and_back(ctx, runner, R, t)
    want = planned_top_z(ctx.model, ctx.cpose) + HOME_CLEAR_M
    if float(t[2]) >= want:
        return True
    quat = mat_to_quat_xyzw(R)
    pts, why = _line(ctx, [float(t[0]), float(t[1]), want], quat)
    if pts is None:
        runner.note("depth_clear", flown=False, up_mm=round(1000 * (want - float(t[2])), 1), why=why)
        return None
    if not pts:
        return True
    log.info("[press_demo] up %.0f mm, clear of the box's padded volume, before home" % (1000 * (want - float(t[2]))))
    res = runner.run(
        [
            line_leg(
                ctx, "depth:clear", pts, quat, CONTACT_SPEED, drag_guard(ref, tip_load_at(pts[0])), _full_world(ctx)
            )
        ],
        execute=True,
    )
    if any(not r.ok for r in res):
        log.info("[press_demo] STOP: the way up from over the box %s — the arm holds; check the box" % _stopped_by(res))
        return False
    return True


def _home_from_over_box(ctx, cfg, runner, result):
    """Home after a free depth press (DepthPress.free): clear of the box's
    padded volume first, then planned once, the back-off left as the
    fallback. False — the arm holds, and a compliant run's caller lets go
    (let_go) — when it did not get there."""
    ref = result.ref or (None if compliant(ctx) else _settled(ctx, "over the box"))
    if ref is not None or compliant(ctx):
        clear = _clear_over_box(ctx, runner, ref)
        if clear is False:
            return False
    from box_opening.tasks.depth_press import home_why

    return _go_home(ctx, cfg, runner, home_why(result), ref=ref, lets_go=False)


def _unload_stopped(res):
    """What a stopped unload means, from its guard's report."""
    trip = res[-1].trip or {}
    if trip.get("why") == "hang":
        return (
            "something pulled down on the hand (%.1f N — the box caught on the fingers?) — the arm holds; check the box"
            % (trip.get("down_n") or 0.0)
        )
    if trip.get("why") == "torque":
        return "the hand is still pressing on the box (%.1f Nm on the way up) — the arm holds ON it" % (
            trip.get("dev_nm") or 0.0
        )
    return "the way up stopped (%s) — the arm holds" % (res[-1].detail or res[-1].outcome)


def _still_free(ctx, runner, ref_start, where, strict):
    """At rest, nothing on the hand against the free-air reading at the
    stroke's start: a pull under HANG_STATIC_N, and (`strict`, above the
    knob) no wrist joint off by STATIC_NM. None when free, else why."""
    now = _settled(ctx, where)
    if now is None:
        return "no steady efforts at %s" % where
    r = residual(_wrist_gravity(), ref_start, now)
    pull = down_force(tip_load_at(now[1]), r)
    worst = max(range(len(r)), key=lambda j: abs(r[j]))
    runner.note("reach_free_check", where=where, residual_nm=[round(v, 3) for v in r], pull_n=round(pull, 2))
    if pull > HANG_STATIC_N:
        return "the hand carries %.1f N pulling down at the fingertip at %s — the box came with the hand?" % (
            pull,
            where,
        )
    if strict and abs(r[worst]) > STATIC_NM:
        return "joint_%d is %.1f Nm off its free-air reading at %s — something is on the hand" % (
            worst + 4,
            abs(r[worst]),
            where,
        )
    return None


def _back_out(ctx, runner, plan, world, ref_start):
    """Off the button and back to the look pose, never pulling the box:
    UNLOAD UNLOAD_CHECK_M straight up the stroke, CHECK at rest that nothing
    came with the finger, RISE to the stroke's start, CHECK again, SLIDE back
    out along the slide in. Every leg and check is judged against the
    free-air reading at the stroke's start (`ref_start`). False — the arm
    holds where it stopped, the reason printed — when anything was felt or
    a line cannot be flown."""
    from box_opening.runtime import approach

    m = ctx.model
    _R, t = approach._chain().fk(ctx.client.joints())
    first = [float(t[0]), float(t[1]), min(float(t[2]) + UNLOAD_CHECK_M, float(plan.start_xyz[2]))]
    # the rise only after the at-rest check 15 mm up found nothing on the hand
    for name, target, strict, speed in (
        ("reach:unload", first, False, CONTACT_SPEED),
        ("reach:rise", plan.start_xyz, True, FREE_LINE_SPEED),
    ):
        up, why = _line(ctx, target, plan.quat)
        if up is None:
            log.info(
                "[press_demo] STOP: the way up is not a straight line the arm can fly (%s) — the arm holds%s"
                % (why, " with the fingertip still on the button" if name == "reach:unload" else "")
            )
            return False
        if up:
            res = runner.run(
                [line_leg(ctx, name, up, plan.quat, speed, unload_guard(m, ref_start, tip_load_at(up[0])), world)],
                execute=True,
            )
            if any(not r.ok for r in res):
                log.info("[press_demo] STOP: %s" % _unload_stopped(res))
                return False
        why = _still_free(
            ctx,
            runner,
            ref_start,
            "%.0f mm up" % (1000 * UNLOAD_CHECK_M) if not strict else "the stroke's start",
            strict,
        )
        if why is not None:
            log.info("[press_demo] STOP: %s The arm holds; check the box" % why)
            return False
    out, why = _line(ctx, plan.look_xyz, plan.quat)
    if out is None:
        log.info("[press_demo] STOP: the slide out is not a straight line the arm can fly (%s) — the arm holds" % why)
        return False
    if out:
        # after the strict check at the stroke's start: away from the box, above it
        res = runner.run(
            [
                line_leg(
                    ctx,
                    "reach:slide-out",
                    out,
                    plan.quat,
                    FREE_LINE_SPEED,
                    drag_guard(ref_start, tip_load_at(out[0])),
                    world,
                )
            ],
            execute=True,
        )
        if any(not r.ok for r in res):
            log.info(
                "[press_demo] STOP: something pulled on the way out (the box caught on the fingers?) — the arm "
                "holds; check the box"
            )
            return False
    return True


def _after_check(node, ctx, runner, watcher, scene_fix, locator, button, lid_before, yaw):
    """From the look pose, before the arm goes anywhere: the wrist re-aims
    (did the knob pop, did the box move or lift?) and the scene camera looks
    again. Moves ctx.cpose to where the box is now seen. Returns
    (found, moved, popped, up_after)."""
    from box_opening.tasks.press_demo import SCENE_LOCATE_S, knob_is_up

    m = ctx.model
    if locator is not None:
        locator.prime()  # the segmenter's state, for the log
    again, status, up_after, measured_after = _aim(node, watcher, yaw, button[2], button[:2], runner, "reach-after")
    moved = None if again is None else judge_box_moved(button, again[0])
    # the wrist's lid against the wrist's (lid_before too): one of two aims
    # raised by its table offset and the other not would read a lift
    lid_after = None if again is None else _lid_z(measured_after[2], up_after)
    lifted = None if lid_before is None or lid_after is None else lid_after - lid_before
    popped = knob_is_up(up_after)
    seen_again = locator.locate(SCENE_LOCATE_S) if locator is not None else None
    # a ROUGH first fix (a box the frame cut, scene_source.SCENE_ROUGH) is no measure to judge a move
    # by: its own error is tens of mm. The wrist's re-aim judges it alone
    rough = bool(getattr(scene_fix, "rough", False))
    judged = None if rough else seen_again
    scene_moved = None if judged is None else judge_box_moved(scene_fix.top_xyz, judged.top_xyz)
    scene_dz = None if judged is None else float(judged.top_xyz[2]) - float(scene_fix.top_xyz[2])
    runner.note(
        "reach_after",
        knob_up_mm=None if up_after is None else round(up_after, 1),
        moved_mm=None if moved is None else round(1000 * moved, 1),
        lid_dz_mm=None if lifted is None else round(1000 * lifted, 1),
        scene_moved_mm=None if scene_moved is None else round(1000 * scene_moved, 1),
        scene_dz_mm=None if scene_dz is None else round(1000 * scene_dz, 1),
        scene_rough=rough,
    )
    log.info(
        "[press_demo] AFTER THE PRESS: knob %s; the button %s; the scene camera %s"
        % (
            "UP %.1f mm — the box is open" % up_after
            if popped
            else ("%.1f mm above the lid" % up_after if up_after is not None else "not judged"),
            "not re-found (%s)" % status
            if moved is None
            else "%.0f mm from where it was%s"
            % (1000 * moved, "" if lifted is None else ", its lid %+.0f mm" % (1000 * lifted)),
            ("found the box, not judged against its rough first fix" if seen_again is not None else "did not find it")
            if rough
            else "did not find the box"
            if scene_moved is None
            else "puts the box %.0f mm from where it was, %+.0f mm in height" % (1000 * scene_moved, 1000 * scene_dz),
        )
    )
    found = again is not None or seen_again is not None
    box_moved = (
        (moved is not None and moved > BOX_MOVED_M)
        or (lifted is not None and abs(lifted) > BOX_LIFTED_M)
        or (scene_moved is not None and (scene_moved > SCENE_MOVED_M or abs(scene_dz) > SCENE_MOVED_M))
    )
    # home is planned around the box where it is seen now; a popped knob's
    # top is not the box's height
    if again is not None:
        x, y, z = (float(v) for v in again[0])
        ctx.cpose = cpose_for_button((x, y, button[2] if popped else z), yaw, m.button_offset)
    elif seen_again is not None:
        ctx.cpose = seen_again.pose
    return found, box_moved, popped, up_after


def _home_after_contact(node, ctx, cfg, runner, watcher, scene_fix, locator, button, lid_before, yaw):
    """The look pose reached after a contact: judge the box, then home —
    or hold when neither camera finds it. Returns (homed, popped, up_after)."""
    found, box_moved, popped, up_after = _after_check(
        node, ctx, runner, watcher, scene_fix, locator, button, lid_before, yaw
    )
    if not found:
        log.info(
            "[press_demo] STOP: neither camera finds the box after the press — it may have left the table. The arm "
            "holds at the look pose; check the box, then home the arm with sheppy's home_arm"
        )
        return False, popped, up_after
    if box_moved:
        _go_home(ctx, cfg, runner, "STOP: the press MOVED the box — check it is still standing on the table")
        return False, popped, up_after
    return _go_home(ctx, cfg, runner, ""), popped, up_after


# _predicted_drift samples every this many points plus the last: it is a
# printed estimate, and evaluating the gravity model at every point (and the
# start again for each) cost ~0.2 s at rest before the look leg (2026-10-22)
DRIFT_SAMPLE_EVERY = 4


def _predicted_drift(plan):
    """joint_4's gravity torque change along the slide and the stroke (Nm):
    what a raw guard would have read as a strike. A display estimate only
    (gravity_mismatch is the gate): sampled every DRIFT_SAMPLE_EVERY points
    plus the last. A depth plan has no tilted stroke: 0 down it."""
    g = _wrist_gravity()

    def drift(pts):
        if pts is None or len(pts) == 0:
            return 0.0
        g0 = float(g(pts[0])[0])
        idx = sorted(set(range(DRIFT_SAMPLE_EVERY, len(pts), DRIFT_SAMPLE_EVERY)) | {len(pts) - 1})
        return max(abs(float(g(pts[i])[0]) - g0) for i in idx)

    return drift(plan.slide_pts), drift(plan.stroke_pts)


def _not_one_execution(ctx, legs):
    """Why the way in's legs (way_in_legs) do not fly as one execution, or
    None: they do not merge into one group (legs.merge_groups — solve_way_in
    chains them and way_in_legs names one gains spec on every one, so it
    should not happen), or the first does not start where the arm stands
    (REUSE_RAD, as _line_from reuses a solved line). After the planner's
    look leg the way in starts at the joints that leg was planned to
    (plan_reach's look_joints; the leg ends within LOOK_END_RAD of them),
    which an impedance arrival leaves a few mm off; the driver would jump
    to them, and the runner refuses it from DRIFT_REPLAN_RAD on. Leg by
    leg, each is solved again from where the arm stands."""
    if not legs:
        return "no line to fly"
    if way_in_parts(legs) is None:
        return "; ".join(
            "%s does not continue %s as one goal" % (b.name, a.name)
            for a, b in zip(legs, legs[1:], strict=False)
            if not can_merge(a, b)
        )
    start = np.asarray(legs[0].traj.points[0].positions, float)
    off = float(np.abs(np.asarray(ctx.client.joints(), float) - start).max())
    if off >= REUSE_RAD:
        return "the arm stands %.3f rad from where %s starts" % (off, legs[0].name)
    return None


def _phase_at(names, fracs, progress):
    """The member of a merged execution flying at `progress`, a time
    fraction of it: the last of `names` whose start fraction (retime_group's
    seg_start_fracs) is at or before it."""
    at = names[0]
    for name, frac in zip(names, fracs, strict=False):
        if float(frac) <= float(progress):
            at = name
    return at


def _note_flight(runner, kind, names, last):
    """The run record's row `kind` for one execution the runner re-timed
    and flew, its members `names` and its result `last`: a merged group
    logs every leg with the group's t_wall, and where each began, as a
    fraction of the execution's time, keeps them apart — with how fast it
    took each junction and how many it stopped at. Returns the runner's
    report of it (LegResult.retime; else the runner's last_retime)."""
    retimed = getattr(last, "retime", None) or runner.last_retime or {}
    runner.note(
        kind,
        legs=list(names),
        outcome=last.outcome,
        t_wall=None if last.t_wall is None else round(float(last.t_wall), 3),
        duration_s=round(float(retimed.get("duration_s") or 0.0), 3),
        seg_start_fracs=[round(float(v), 4) for v in retimed.get("seg_start_fracs") or []],
        junction_speeds=[round(float(v), 3) for v in retimed.get("junction_speeds") or []],
        stops=retimed.get("stops"),
    )
    return retimed


def _fly_way_in(ctx, cfg, runner, way, legs, top_z, scene_fix, locator, eyes=None):
    """A compliant depth press's way in (`way`, flown as `legs`,
    way_in_legs') from the aimed look pose to the stroke's end below the
    button's bottom: ONE runner.run, re-timed into one execution, nothing
    read between its legs — the way home planned while it flies, from the
    stroke's start (plan_way_out, the runner's lookahead); with its free
    air in position, or with the sight before the stroke (fly_press_way_in,
    `eyes` the run's cameras: two executions) the stroke's own execution
    hosts no planning, and the way home is planned after the hold. Then the hold on
    the button whose top is at `top_z` (depth_press.compliant_hold) and the
    way home from it (_way_home): the rise back up the stroke, the clear
    and home, one execution where they meet. A way in that did not start
    goes home from the look pose — from over the box, the clear first,
    where its free air flew in position and only the stroke did not start
    (fly_way_in); one that stopped part-way holds the arm
    there, its STOP naming the leg in flight, as does a hold the driver
    did not take at the touch (its DepthPress not free). From the way in's start to
    where the way home ends, a stop lets go (let_go): the way in stopped
    part-way, the way home stopped or did not get home (its fallback's
    clear or home, _home_from_over_box), anything raised. Returns the
    process exit code."""
    from box_opening.tasks import depth_press as dp
    from box_opening.tasks.press_demo import viz_hook

    names = [lg.name for lg in legs]
    if way.down.short_deg:
        log.info(
            "[press_demo] TURN: %.0f deg short of straight down (no hand nearer straight down flies here)"
            % way.down.short_deg
        )
    log.info("[press_demo] ONE MOTION from the look pose to below the button: %s" % ", ".join(names))
    log.info("[press_demo] %s" % dp.press_text(way.stroke, cfg))
    viz_hook("press", way.stroke, top_z, cfg)  # the stroke, drawn off this thread (perception/viz)
    # The stroke meets the box by design: from here every world pads it for
    # a shove, as depth_press.press_compliant's does — home's too, planned
    # while the way in flies, so it is padded before it flies
    pad = ctx.contact_pad
    ctx.contact_pad = CONTACT_SHIFT_PAD_M
    contact = None
    try:
        # The way home from the stroke's start, where the rise back up ends.
        # The end the lookahead is handed, the stroke's bottom inside the
        # padded box, is no start for it, and is left unused. Where the pads
        # meet the box ends the stroke past it (the contact watch)
        res, contact, names, over_box = fly_press_way_in(
            ctx,
            cfg,
            runner,
            way,
            legs,
            top_z,
            eyes,
            lookahead=lambda _end: plan_way_out(ctx, cfg, way.stroke.q0, way.stroke.quat),
        )
        ahead = runner.lookahead_result  # every run() resets it
        if over_box:
            # its free air in position, or the sight's: the stroke flew as an execution of its own, which hosts
            # no planning (fly_way_in, fly_press_way_in), so no plan failed. The way home is planned after the
            # hold (_way_home: the rise, then home from over the box)
            ahead = (None, "the stroke flew on its own, after the free air, and hosts no planning")
        last = res[-1]
        flown = all(r.ok for r in res)
        # The runner's report of the group it re-timed (last_retime) is this
        # execution's only where the runner went on to fly it, and so handed
        # back what flew (LegResult.flown_traj): a refusal before that — its
        # gates, a plan-free start the arm has left — leaves the report of
        # the last group that flew, the look's.
        tried = last.flown_traj is not None
        retimed = _note_flight(runner, "reach_way_in_flight", names, last) if tried else {}
        # nothing moved where the runner refused the execution, nor where the
        # client reports no progress for it: the driver rejected the goal, or
        # the client's own gates refused it before sending
        moved = flown or (tried and bool(last.progress))
        if flown:
            runner.note("reach_slid_in", turned_down=way.down.walked, residual_nm=None)
            seen = {}
            held = dp.compliant_hold(ctx, cfg, runner, way.stroke, top_z, seen, contact=contact)
            if held.free:
                result, homed = _way_home(
                    ctx,
                    cfg,
                    runner,
                    way.stroke,
                    held,
                    seen.get("held_joints") or ctx.client.joints(),
                    ahead,
                    scene_fix,
                    locator,
                )
    except BaseException:
        # A Ctrl+C in the hold's read lands with no goal in flight (abort.py
        # raises at once) and press_demo exits 130: the springs would push on
        # into the box toward the stroke's end, 27-72 mm below the button's
        # top, for as long as the driver runs
        let_go(ctx)
        raise
    if not moved and over_box:
        # Its free air flew in position and arrived, and the stroke's own execution did not start
        # (fly_way_in): the hand stands turned down at the stroke's start, 35-60 mm over the lid, not at
        # the look pose. Nothing was pressed, so there is no shove to pad the box for; and the arm leaves
        # as every other stop over the box does, up and back clear of it before home is planned
        # (_home_from_over_box) — as the press flown leg by leg does where its stroke does not start
        # (depth_press.press_compliant), in its words
        ctx.contact_pad = pad
        result = dp.DepthPress(
            free=True,
            why="the press stroke did not start (%s) — nothing was pressed" % (last.detail or last.outcome),
            judged=False,
        )
        # (the clear is solved in milliseconds and would be sent the instant the stroke was refused: a driver
        # that refused the stroke for an arm still moving would refuse it too. At rest first, as any goal
        # after a stop is)
        runner.wait_still("the clear, after a stroke that did not start")
        homed = _home_from_over_box(ctx, cfg, runner, result)
        if not homed:
            let_go(ctx)  # its clear or home stopped part-way, or a plan was refused: the arm holds
        runner.finish()
        return dp.finish(ctx, result, homed)
    if not moved:
        # from the look pose, in free air: nothing came near the box — no
        # shove to pad it for, and nothing to let go of but a home that
        # stops part-way (_go_home's own)
        ctx.contact_pad = pad
        _go_home(
            ctx,
            cfg,
            runner,
            "STOP: the way in did not start (%s) — nothing was pressed" % (last.detail or last.outcome),
        )
        return 1
    if not flown:
        log.info(
            "[press_demo] STOP: the way in stopped during %s (%s) — the arm holds"
            % (_phase_at(names, retimed.get("seg_start_fracs") or [0.0], last.progress), last.detail or last.outcome)
        )
        let_go(ctx)
        return 1
    if not held.free:
        # the driver did not take the hold at the touch (depth_press.compliant_hold), its springs let go
        # there: the run ends where the arm holds, as where the way in stopped part-way
        log.info("[press_demo] STOP: %s" % held.why)
        return 1
    if not result.free or not homed:
        # the way home stopped (_way_home): the arm holds on the button — no
        # way up flies — or where the rise or the one execution stopped. Free
        # but not home, its fallback home from over the box did not get there
        # (_home_from_over_box): its clear or home stopped part-way, as the one
        # execution can, or a plan was refused, the arm at rest at a leg's end
        let_go(ctx)
    runner.finish()
    return dp.finish(ctx, dataclasses.replace(result, touch_xyz=seen.get("touch_xyz")), homed)


def _in_flight(legs, last, retimed):
    """The leg of `legs` (one runner.run's) in flight when the execution
    whose result is `last` stopped: by where each member of its merge group
    began (_phase_at), where the runner re-timed and flew that group
    (`retimed`, its last_retime), else the group's first. A merged group's
    result carries its last member's name."""
    group = next((g for g in merge_groups(legs) if g[-1].name == last.leg_name), None)
    names = [lg.name for lg in group] if group else [last.leg_name]
    fracs = (retimed or {}).get("seg_start_fracs") or []
    if len(names) == 1 or last.flown_traj is None or len(fracs) != len(names):
        return names[0]
    return _phase_at(names, fracs, last.progress or 0.0)


def _rise_legs(ctx, stroke, q, world):
    """The way up from a compliant hold, the arm held at joints `q` by the
    button under `stroke`, as the legs that fly it, labelled `world`:
    'depth:rise' back up the stroke to its start (depth_press.rise_back_up)
    — else a straight line from where the arm stands to there, under the
    exit's looser gate (kinematics.EXIT_MAX_STEP_RAD; its steps past
    MAX_STEP_RAD slow, depth_press.exit_line); none when it stands there —
    at free_line_speed. Returns (legs, True where it goes back up the
    stroke, None), or (None, False, why) where no way up flies."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import EXIT_MAX_STEP_RAD
    from box_opening.tasks import depth_press as dp

    pts = dp.rise_back_up(approach._chain(), stroke, q)
    on_stroke = pts is not None
    line = dp.compliant_line
    if pts is None:
        pts, why = _line(ctx, [float(v) for v in stroke.t0], stroke.quat, max_step_rad=EXIT_MAX_STEP_RAD)
        if pts is None:
            return None, False, why
        line = dp.exit_line
    legs = [line(ctx, "depth:rise", pts, stroke.quat, free_line_speed(ctx), world)] if pts else []
    return legs, on_stroke, None


def _no_way_up(held, why):
    """(DepthPress, homed) where no way up from the hold flies: the hold's
    verdict `held`, free False — the arm holds."""
    why = "the way up is not a straight line the arm can fly (%s) — the arm holds" % why
    return dataclasses.replace(held, free=False, why=why), False


def _rise_then_home(ctx, cfg, runner, up, held, scene_fix, locator):
    """The way home from the hold as before the one execution: the rise
    `up` (its legs; none where the arm stands at the stroke's start) on its
    own, then home from over the box (_home_from_over_box: the clear up and
    back, then home planned, the back-off its fallback). Returns
    (DepthPress, homed): free False with why where the rise did not fly."""
    from box_opening.tasks import depth_press as dp

    if up:
        res = runner.run(up, execute=True)
        if any(not r.ok for r in res):
            return dataclasses.replace(
                held, free=False, why="the way up stopped (%s) — the arm holds" % res[-1].detail
            ), False
    result = dp.after_scene_check(ctx, runner, held, scene_fix, locator)
    return result, result.free and _home_from_over_box(ctx, cfg, runner, result)


def _way_home(ctx, cfg, runner, stroke, held, q_held, ahead, scene_fix, locator):
    """From a compliant hold to home, the arm held at `q_held` by the
    button under `stroke` (the hold's verdict `held`): the rise back up the
    stroke to its start (_rise_legs: depth_press.rise_back_up, else a
    straight line from where the arm stands), then the clear and
    home that plan_way_out planned while the way in flew (`ahead`, its
    (WayOut, why) as the runner's lookahead result), each home leg written
    on the branch of the end of the leg before it (approach.on_branch_of) —
    ONE runner.run, no planner call after the hold. All under
    COMPLIANT_GAINS, so they merge into one execution: the home transit
    flies STIFF too. Legs that do not meet (a home plan off the clear's end,
    home's clear-margin step, guarded) the runner flies as goals of their
    own. Where nothing was planned, or the runner refused the one execution
    before anything moved: the rise alone — never the pads left on the
    button — then home from over the box (_rise_then_home); after a refusal
    that rise is solved again from where the arm stands. Stopped part-way:
    the arm holds, the STOP naming the leg in flight. One execution — or
    the first, where it was not one and that one stopped — has its row in
    the run record (reach_way_out_flight), as the way in's has. Returns
    (DepthPress, homed): free False with why where the arm holds."""
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp

    world = _full_world(ctx)
    up, on_stroke, why = _rise_legs(ctx, stroke, q_held, world)
    if up is None:
        return _no_way_up(held, why)
    if not held.free:
        return _rise_then_home(ctx, cfg, runner, up, held, scene_fix, locator)  # off the button, and no further
    # None: the lookahead raised (the runner's "lookahead plan failed" line says what)
    way, why = ahead if ahead is not None else (None, "the lookahead plan failed")
    if way is None:
        runner.note(
            "reach_way_out",
            planned=False,
            why=why,
            clear_back_mm=None,
            legs=[lg.name for lg in up],
            rise_on_stroke=on_stroke,
        )
        log.info(
            "[press_demo] no way home was planned while the way in flew (%s) — up off the button, then home from "
            "over the box" % why
        )
        return _rise_then_home(ctx, cfg, runner, up, held, scene_fix, locator)
    legs = up + [dp.compliant_line(ctx, "depth:clear", way.clear, way.quat, free_line_speed(ctx), world)]
    for leg in way.home:
        if leg.traj is not None:
            leg.traj = approach.on_branch_of(leg.traj, legs[-1].goal_joints)
            leg.goal_joints = [float(v) for v in leg.traj.points[-1].positions]
        if leg.guard is None and getattr(leg, "compliant", None) is None:
            # one gains spec: a step off a joint limit merges, and flies RIGID; home itself flies its own,
            # MEDIUM (core.as_home), a goal of its own after the clear
            leg.gains = dp.COMPLIANT_GAINS
        legs.append(leg)
    names = [lg.name for lg in legs]
    groups = merge_groups(legs)
    runner.note(
        "reach_way_out",
        planned=True,
        why=way.passed,
        clear_back_mm=round(1000 * way.back_m, 1),
        legs=names,
        rise_on_stroke=on_stroke,
    )
    log.info(
        "[press_demo] %s from the button to home: %s — up to the stroke's start, then up and %.0f mm back toward "
        "the arm, clear of the box's padded volume"
        % ("ONE MOTION" if len(groups) == 1 else "in %d goals" % len(groups), ", ".join(names), 1000 * way.back_m)
    )
    res = runner.run(legs, execute=True)
    last = res[-1]
    if res[0].flown_traj is not None:
        # the first execution, the rise in it, re-timed and sent: its own
        # report (LegResult.retime), home's goal after it its own
        _note_flight(runner, "reach_way_out_flight", [lg.name for lg in groups[0]], res[0])
    if all(r.ok for r in res):
        return held, True
    started = last.flown_traj is not None and bool(last.progress)
    if len(res) == 1 and not started:
        # nothing moved: the runner's gates refused it, or the driver its
        # first goal. The pads are still on the button. One gate is the
        # arm no longer standing where a plan-free line starts, and the
        # held reading's rise would be refused again: it is solved anew
        # from where the arm stands
        log.info(
            "[press_demo] the way home did not start (%s) — up off the button on its own, then home from over the box"
            % (last.detail or last.outcome)
        )
        up, _on_stroke, why = _rise_legs(ctx, stroke, ctx.client.joints(), world)
        if up is None:
            return _no_way_up(held, why)
        return _rise_then_home(ctx, cfg, runner, up, held, scene_fix, locator)
    if not started:
        # a goal after the first did not start: the first, the rise in it,
        # flew, and the arm stands at its end in free air off the button
        log.info(
            "[press_demo] the way home's %s did not start (%s) — home from where the arm stands, over the box"
            % (_in_flight(legs, last, runner.last_retime), last.detail or last.outcome)
        )
        return held, _home_from_over_box(ctx, cfg, runner, held)
    return dataclasses.replace(
        held,
        free=False,
        why="the way home stopped during %s (%s) — the arm holds"
        % (_in_flight(legs, last, runner.last_retime), last.detail or last.outcome),
    ), False


# THE LOOK AGAIN, OVER THE LID THE WRIST SEES. The look goes where the find put the box, and the aim takes
# a button only near there (button_aim.PRIOR_MAX_M, 150 mm). RAMMP 1.5, 2026-11-20 13:40-13:44: the scene
# camera's place was 16-19 cm from the lid (its mount as TF has it turned ~14 deg from where it points),
# four looks stood short and left of the box with the lid whole in the frame's corner, the aim's one
# circle was "190 mm from the prior", and four runs ended "no button from the look pose". Where the aim
# finds no button, the wrist's own container finder (the survey's: perception/wrist_finder, by the lid's
# geometry) is asked of a frame from the look pose. What stands where the look was aimed is left out (no
# button was found there); of the lid-sized tops elsewhere, the one the run's own rule takes for the
# selected container, alone (press_demo.tie_refusal, alone_refusal; a run by hand: the one top there
# is), becomes the run's box: the look for IT is planned as every look is (plan_reach: the press proven
# from it, the planner's plan, the run's own checks with the counter's edges kept out) and flown, and the
# aim asked again with its prior there.
RELOOKS_MAX = 2  # looks again in one reach: the first over the lid, a second where that view placed it better
# A look again is flown only where the run's time (reach_lid_off.RunClock; None: no engine times it)
# still holds it and all a run does after its look. RELOOK_S: the frame, the finder, the proof and the
# plan (1.3-1.6 s on 2026-11-20's first looks), the flight (1.2-1.6 s planned, ~6 s to the aim's first
# frame with the arm standing still) and the aim (REACH_AIM_S at most). RELOOK_REST_S: node.RUN_LONGEST_S
# (55 s, a whole run at its longest) less the ~15 s a find and a first look take of it.
RELOOK_S = 8.0
RELOOK_REST_S = 40.0
RELOOK_TAG = "reach-look-again"
# What a run has seen of the counter, by which camera from where: how each is named in the keep-out's line
SEEN_SCENE, SEEN_SURVEY, SEEN_LOOK = "the scene camera", "the wrist survey", "the wrist from a look pose"


@dataclass
class LookAgain:
    """A look flown over the lid the wrist found from the look before it: `fix` the wrist's (a SceneFix,
    source "wrist"), the run's box from here on; `plan` its look's (plan_reach); `button` the aim's prior
    there; `counter_z` the table the counter's edges were read on; `q_from` where the arm stood as the
    frame was shot; `moved_m` how far the lid stands from where the look before was aimed; `seen` what
    the run has seen of the counter up to and with this look ([(fix, the arm's joints then, which camera
    from where)]: _seen), the newest last."""

    fix: object
    plan: object
    button: tuple
    counter_z: float
    q_from: list
    moved_m: float
    seen: list


def _selection(ctx, args, locator, scene_fix):
    """(the selected id or None, its SelectionTie or None, the id where --wrist-alone takes the one
    container or None): what a find of the wrist's is judged by, as the run's own look had it
    (press_demo.wrist_look leaves it on ctx.selection, with the scene locator it asked), else asked now
    of the scene camera's `locator`. A tie that has the one-container rule (SelectionTie.wide_deg) was
    made when the scene camera held ONE container of the kind: where it holds two now, or cannot say,
    the find is judged by the 75 mm alone."""
    from box_opening.tasks import press_demo as pd

    selected = getattr(args, "instance_id", None) or None
    if not selected:
        return None, None, None
    kept = getattr(ctx, "selection", None)
    if kept is not None and kept[0] == selected:
        tie, alone = kept[1], kept[2]
        asked = kept[3] if len(kept) > 3 and kept[3] is not None else locator
    elif locator is None:
        return selected, None, None
    else:
        by_scene = scene_fix if getattr(scene_fix, "source", None) != "wrist" else None
        tie, alone = pd.selection_look(locator, by_scene, ctx.model, selected, getattr(args, "wrist_alone", False))
        asked = locator
    if tie is not None and getattr(tie, "wide_deg", 0.0) > 0.0:
        one = getattr(asked, "only_one", None)
        if not (callable(one) and one()):
            tie = dataclasses.replace(tie, wide_deg=0.0)
    return selected, tie, alone


def _under_look(xy, aimed_xy, m):
    """Whether a top at `xy` stands within half a lid of `aimed_xy`, where the look was aimed: the lid the
    look stood over."""
    lid_m = float(max(m.lid_dims[0], m.lid_dims[1]))
    return math.hypot(float(xy[0]) - float(aimed_xy[0]), float(xy[1]) - float(aimed_xy[1])) < 0.5 * lid_m


def _frame_from_here(node, watcher, runner, m, tag, timeout_s=None):
    """One wrist frame shot from where the arm stands (survey.grab_frame, `tag` its wait for a still arm,
    `timeout_s` how long it waits for frames, unset survey.SURVEY_FRAME_S) and the wrist's finder on it,
    geometry alone (no button asked of it), the frame kept for inspection (survey.save_frame): (the frame,
    its WristFind, None, (the frame's s, the finder's s)), or (None, None, why, (the s waited, None)) with
    no frame."""
    from box_opening.perception import wrist_finder as wf
    from box_opening.tasks import survey as sv

    t0 = time.monotonic()
    wait = {} if timeout_s is None else {"timeout_s": float(timeout_s)}
    frame, snap, pose, why = sv.grab_frame(node, watcher, runner, tag, **wait)
    t1 = time.monotonic()
    if frame is None:
        return None, None, why, (t1 - t0, None)
    find = wf.find_container([frame], m, check_buttons=False)
    t2 = time.monotonic()
    try:
        sv.save_frame(watcher, snap, pose, frame, find.why)
    except Exception as e:  # noqa: BLE001 - a frame kept for inspection only
        log.info("[press_demo] (the look pose's frame was not kept: %s)" % e)
    return frame, find, None, (t1 - t0, t2 - t1)


# THE LID UNDER THE LOOK, BY THE LOOK'S OWN FRAME. The oblique aim expects the lid ring at the find's box
# height (its top less its own counter) carried onto the table the look's frame sees
# (button_aim.find_button_oblique), within LID_PRIOR_TOL_M (30 mm). Where the find is the wrist's survey
# from the rest pose, far and tilted, its counter is no measure of the box: RAMMP 1.5, 2026-11-20, two runs
# in a row ended "no button from the look pose" with the lid in plain view; the survey read the counter at
# 0.252 where the run before read 0.271, the box 116 mm tall against 94.5, and at 22:09 the aim threw the
# button's circle away, "lid ring -34 mm from its prior height" (the run before had passed by 18 mm). The
# look's own frame, the finder on it (22:09's: the lid 4 mm from the aimed point, top 0.377 over a counter
# at 0.282), has the lid where the aim sees it: the aim is judged against that top, nothing carried
# (lid_by_view), and with it found the button within 2 mm of the lid's centre. That top is all that changes,
# and only for the look's aims: the aim's table is the run's (its offset, and the fix's z raised by it, the
# wrist against that table, as ever); the run's box, its table, its worlds and what the press starts from
# are untouched. The frame waits no longer than the aim itself may (LOOK_LID_FRAME_S): with no wrist
# frames the aim cannot aim either.
LOOK_LID_TAG = "reach-look-lid"
LOOK_LID_FRAME_S = REACH_AIM_S


def lid_under_look(node, ctx, runner, watcher, aimed):
    """The lid under the look by the look pose's own frame (the note above): its top z where the wrist's
    finder has exactly one lid-sized top within half a lid of `aimed` (the look's prior button, its z the
    find's top) in one frame shot from where the arm stands, else None: no frame, none there, two there,
    one with no height over a counter, or a finder that raised. Says which in one LOOK line and a
    'look_lid' row, the frame's top and counter beside the find's top and the run's table. Changes
    nothing: the run's box, its table and its worlds stay what they are."""
    m = ctx.model
    given_top = float(aimed[2])
    given_table = getattr(watcher, "table_z", None)
    got, why, near_m, took = None, None, None, (None, None)
    try:
        frame, find, why, took = _frame_from_here(node, watcher, runner, m, LOOK_LID_TAG, LOOK_LID_FRAME_S)
        if frame is None:
            why = "no wrist frame from the look pose (%s)" % why
        else:
            tops = [q for q in find.places if q.button != "none"]
            if tops:
                near_m = min(math.hypot(q.xy[0] - aimed[0], q.xy[1] - aimed[1]) for q in tops)
            under = [q for q in tops if _under_look(q.xy, aimed, m)]
            if len(under) > 1:
                why = "%d lid-sized tops within half a lid of the aimed point" % len(under)
            elif not under:
                why = "no lid-sized top within half a lid of the aimed point (%s)" % (
                    "the nearest %.0f mm from it" % (1000 * near_m) if tops else find.why
                )
            elif not (math.isfinite(under[0].top_z) and math.isfinite(under[0].table_z)):
                why = "the lid-sized top under the look has no height over a counter"
            else:
                got = (float(under[0].top_z), float(under[0].table_z))
    except Exception as e:  # noqa: BLE001 - never the run's end: the look's aims go by the find's heights
        why = "the look pose's frame or finder failed: %s" % e
    table = float("nan") if given_table is None else float(given_table)
    if got is None:
        log.info(
            "[press_demo] LOOK: no lid by the look pose's own frame (%s) — the aim goes by the find's top at %.3f "
            "over the table at %.3f" % (why, given_top, table)
        )
    else:
        log.info(
            "[press_demo] LOOK: the look pose's own frame has the lid %.0f mm from the aimed point, its top at %.3f "
            "over a counter at %.3f; the find had its top at %.3f over the table at %.3f (the frame's top %+.0f mm "
            "from it, its counter %+.0f mm, the box %+.0f mm) — the aim judges the lid by this frame's top"
            % (
                1000 * near_m,
                got[0],
                got[1],
                given_top,
                table,
                1000 * (got[0] - given_top),
                1000 * (got[1] - table),
                1000 * ((got[0] - got[1]) - (given_top - table)),
            )
        )
    if runner is not None:
        runner.note(
            "look_lid",
            found=got is not None,
            why=why,
            top_z=None if got is None else round(got[0], 4),
            table_z=None if got is None else round(got[1], 4),
            find_top_z=round(given_top, 4),
            table_given=None if given_table is None else round(float(given_table), 4),
            from_aimed_mm=None if near_m is None else round(1000 * near_m, 1),
            frame_s=None if took[0] is None else round(took[0], 3),
            finder_s=None if took[1] is None else round(took[1], 3),
        )
    return None if got is None else got[0]


def lid_from_here(node, ctx, runner, watcher, args, locator, scene_fix, aimed_xy):
    """The container the wrist's finder has in a frame shot from where the arm stands (the look pose, the
    aim having found no button near `aimed_xy`): (its fix, None, how it was taken: press_demo.BY_*), or (None, why
    there is no lid to look at again, None). Geometry alone (no button asked of this frame: the aim that
    follows the look again asks).

    A lid-sized top within half a lid of `aimed_xy` is left out of everything here: the look stood over
    it and the aim found no button on it, so it is not the container and no rival of one. (The finder
    is NOT told where the look was aimed: told, it named whatever lid-sized top stood nearest that place,
    and the lid, in view elsewhere, was never looked at; review of 2026-11-20.) Of the tops elsewhere,
    the lid is the one the run's own rule takes, alone: with a selection the one its tie takes
    (press_demo.tie_refusal: two that it takes, a second top in its direction, or none, and there is
    no lid), with --wrist-alone the one container in the frame, by hand (no selection) the one top
    there is. A selection nothing ties a find to takes none."""
    from types import SimpleNamespace

    from box_opening.perception import wrist_finder as wf
    from box_opening.tasks import press_demo as pd
    from box_opening.tasks import survey as sv

    m = ctx.model
    frame, find, why, _took = _frame_from_here(node, watcher, runner, m, RELOOK_TAG)
    if frame is None:
        return None, "no wrist frame from the look pose (%s)" % why, None
    lid_m = float(max(m.lid_dims[0], m.lid_dims[1]))
    selected, tie, alone = _selection(ctx, args, locator, scene_fix)

    def aimed_at(xy):
        return _under_look(xy, aimed_xy, m)

    here = "the wrist's frame from the look pose"
    tops = [q for q in find.places if q.button != "none" and not aimed_at(q.xy)]
    # what the tie's rival test and --wrist-alone's count read: the frame's tops but for what stands where
    # the look was aimed
    rest = SimpleNamespace(
        places=tuple(tops), patches=tuple(p for p in find.patches if not aimed_at(p.xy)), fix=None, why=find.why
    )
    under_look = [q for q in find.places if q.button != "none" and aimed_at(q.xy)]
    if under_look and tops:
        # a lid-sized top stands where the look was aimed: the look stood over something lid-sized, and the aim
        # merely found no button on it. Looking at another top from here could take a neighbour for the
        # container (review of 2026-11-20); the STOP stands, as it did before the look again existed
        return (
            None,
            "%s has a lid-sized top at [%.3f, %.3f], where the look was aimed: the look stood over it, and no "
            "other is looked at" % (here, under_look[0].xy[0], under_look[0].xy[1]),
            None,
        )
    if not tops:
        under = [q for q in find.places if q.button != "none"]
        if under:
            return (
                None,
                "%s shows no lid but the lid-sized top at [%.3f, %.3f], where the look was aimed and the aim found "
                "no button" % (here, under[0].xy[0], under[0].xy[1]),
                None,
            )
        return None, "%s: %s" % (here, find.why), None
    if tie is not None:
        taken = [q for q in tops if tie.judge(q.xy)[0]]
        if len(taken) != 1:
            if not taken:
                q = tops[0]
                return (
                    None,
                    "%s: a container at [%.3f, %.3f], %s: not taken for the selected container %s"
                    % (here, q.xy[0], q.xy[1], tie.judge(q.xy)[1], tie.instance_id),
                    None,
                )
            return (
                None,
                "%s: lid-sized tops at [%.3f, %.3f] and [%.3f, %.3f], both where the scene camera has the selected "
                "container %s: nothing says which it is"
                % (here, taken[0].xy[0], taken[0].xy[1], taken[1].xy[0], taken[1].xy[1], tie.instance_id),
                None,
            )
        lid = taken[0]
        refused, _how = pd.tie_refusal(tie, rest, (lid.xy[0], lid.xy[1], lid.top_z))
        asked = getattr(tie, "cameras_apart", None)
        how = pd.BY_TIE_ONE if callable(asked) and asked(lid.xy) is not None else pd.BY_TIE
    elif alone:
        lid = tops[0]
        refused = (
            pd.alone_refusal(alone, rest, (lid.xy[0], lid.xy[1], lid.top_z), m)
            if len(tops) == 1
            else (
                "lid-sized tops at [%.3f, %.3f] and [%.3f, %.3f]: two containers, and the selected one (%s) is in none "
                "of the scene camera's detections, so nothing says which it is"
                % (tops[0].xy[0], tops[0].xy[1], tops[1].xy[0], tops[1].xy[1], alone)
            )
        )
        how = pd.BY_ALONE
    elif selected:
        lid, how = tops[0], None
        refused = (
            "a container at [%.3f, %.3f], and nothing the scene camera saw ties it to the selected container %s"
            % (
                lid.xy[0],
                lid.xy[1],
                selected,
            )
        )
    else:
        lid, how = tops[0], pd.BY_ONLY
        refused = (
            None
            if len(tops) == 1
            else (
                "lid-sized tops at [%.3f, %.3f] and [%.3f, %.3f]: refusing to guess"
                % (tops[0].xy[0], tops[0].xy[1], tops[1].xy[0], tops[1].xy[1])
            )
        )
    if refused is not None:
        return None, "%s: %s" % (here, refused), None
    # the finder's own fix of THAT top (its points, its counter): named to it, as another camera's detector
    # names one of several (wrist_finder's `seen_at`), and taken only where it is the one it then places
    named = wf.find_container([frame], m, check_buttons=False, seen_at=(float(lid.xy[0]), float(lid.xy[1])))
    fix = named.fix
    if fix is None or math.hypot(fix.top_xyz[0] - lid.xy[0], fix.top_xyz[1] - lid.xy[1]) >= 0.5 * lid_m:
        return (
            None,
            "%s: the lid-sized top at [%.3f, %.3f] is not placed (%s)" % (here, lid.xy[0], lid.xy[1], named.why),
            None,
        )
    # this frame's points, kept with the wrist's others (what ctx.survey_clouds holds of a wrist look's frames)
    try:
        ctx.survey_clouds = [*(getattr(ctx, "survey_clouds", None) or ()), sv._cloud(frame)]
    except Exception as e:  # noqa: BLE001 - kept for what else reads the counter: never the look's end
        log.info("[press_demo] (the look pose's points were not kept: %s)" % e)
    return fix, None, how


def _seen(scene_fix):
    """Which camera, from where, a run's first fix is of (SEEN_*): how its points are named."""
    return SEEN_SURVEY if getattr(scene_fix, "source", None) == "wrist" else SEEN_SCENE


def _seen_words(seen, aim=False):
    """'the scene camera, the wrist from a look pose and the wrist at the look': whose points a counter
    map pools, each named once, in the order they were seen."""
    names = list(dict.fromkeys(label for _fix, _q, label in seen))
    if aim:
        names.append("the wrist at the look")
    return names[0] if len(names) == 1 else "%s and %s" % (", ".join(names[:-1]), names[-1])


def _pooled_extent(*extents):
    """The table as far as any of `extents` ((x0, x1, y0, y1) or None) shows it, or None where none does."""
    got = [tuple(float(v) for v in e) for e in extents if e is not None]
    if not got:
        return None
    return (min(e[0] for e in got), max(e[1] for e in got), min(e[2] for e in got), max(e[3] for e in got))


def look_again(node, ctx, cfg, runner, watcher, args, locator, scene_fix, aimed, proof, n, clock=None, seen=()):
    """One look again (the note above), the aim having found no button near `aimed` (the look's prior
    button) from where the arm stands: (a LookAgain, None, None) with the arm at the new look pose; or
    (None, the run's answer, why) where the run ends or is guided from here (the lid's look does not plan:
    no_way_in from the look pose, home first, the lid's own place handed on; the look stopped part way:
    1); or (None, None, why) where there is no look again to fly and the aim's own STOP stands. `n`:
    looks again flown before this one. `clock`: the run's (reach_lid_off.RunClock). `seen`: what the run
    has seen of the counter so far ([(fix, the arm's joints then, SEEN_*)], the look before's fix last).

    Where the look before was aimed by the SCENE camera's fix, the two cameras' places of one container
    are measured against each other here, as soon as the lid is taken and whatever becomes of its look
    (perception/camera_check.adopt). What the run goes on with: the wrist's lid as its box and the
    wrist's own counter as its table (where the table is a fix's at all and not the world file's), as
    for a box the wrist's look found before the reach; the scene camera's lid top kept for the press's
    start height (ctx.scene_top_z); and the counter's edges and the table's extent POOLED from all the
    run has seen: `seen`, a scene fix among it as the check now in force has it (camera_check.refix),
    and this look's frame. One look-pose frame alone shows one to three edges and none of the near one
    (the four frames of 2026-11-20), where the scene camera's cloud gave 14-20 boxes."""
    from box_opening.models.container import from_container
    from box_opening.perception import camera_check
    from box_opening.tasks import press_demo as pd
    from box_opening.tasks import reach_lid_off as rlo

    if n >= RELOOKS_MAX:
        return None, None, "a reach looks again no more than %d times" % RELOOKS_MAX
    left = None if clock is None else clock.left_s()
    if left is not None and left < RELOOK_S + RELOOK_REST_S:
        return (
            None,
            None,
            "no time left for a look again (the run has %.0f s, a look again and the rest of a run need %.0f)"
            % (
                max(left, 0.0),
                RELOOK_S + RELOOK_REST_S,
            ),
        )
    fix, why, how = lid_from_here(node, ctx, runner, watcher, args, locator, scene_fix, aimed[:2])
    if fix is None:
        return None, None, why
    m = ctx.model
    at = fix.top_xyz
    moved = math.hypot(float(at[0]) - float(aimed[0]), float(at[1]) - float(aimed[1]))
    by_scene = getattr(scene_fix, "source", None) != "wrist"
    had = "the scene camera" if by_scene else "the wrist's own look"
    prior = from_container(fix.pose, m.button_offset)
    button = (float(prior[0]), float(prior[1]), float(at[2]))
    log.info(
        "[press_demo] LOOK AGAIN %d of %d: no button where %s had the box; the wrist sees the lid at [%.3f, %.3f, "
        "%.3f], %.0f mm from there — the look moves over it"
        % (n + 1, RELOOKS_MAX, had, at[0], at[1], at[2], 1000 * moved)
    )
    q_from = list(ctx.client.joints())
    seen = list(seen)
    if by_scene and locator is not None:
        # THE TWO CAMERAS' PLACES OF ONE CONTAINER: the scene camera's fix the look before was aimed by, and
        # the wrist's lid, taken for the same container by `how` (the selection's tie, by its 75 mm or by
        # the one-container rule; --wrist-alone's one container; by hand the one top in the frame). Measured
        # here, before the lid's look is planned: a look that does not plan must not lose the pair, and
        # what is pooled below is the scene camera's as the check now in force has it.
        # HOW THIS PAIR WAS ESTABLISHED is `how` (press_demo.BY_*), known here and nowhere else in this reach:
        # what camera_check.adopt is to be told of it. (The run's own row has it: look_again's `by`.)
        was = camera_check.in_force(locator)
        if how in (pd.BY_TIE, pd.BY_TIE_ONE):
            # the selection's tie took the lid for the container the scene camera has: the pairing itself
            paired, why_not = camera_check.corroborated(locator, None, tied=True)
        elif how == pd.BY_ONLY:
            # no selection: lid_from_here took the one whole top its frame holds, but tops its view cut are not
            # counted there, so "no other top" is not established: nothing is measured (the run still goes on
            # with the wrist's lid)
            paired, why_not = camera_check.corroborated(locator, None)
        else:
            paired, why_not = "", "--wrist-alone's one container is in none of the scene camera's detections"
        camera_check.adopt(
            ctx, locator, scene_fix, fix, runner, by=pd.runner_stamp(runner), paired=paired, why_not=why_not
        )
        counter_after = getattr(pd, "counter_after_adopt", None)
        if counter_after is not None:
            counter_after(ctx, runner)  # (keep-out boxes the old reading placed are not left standing unsaid)

        def as_now(f):
            try:
                return camera_check.refix(locator, f, was)
            except Exception as e:  # noqa: BLE001 - what cannot be re-expressed stays as it was measured
                log.info("[press_demo] (the scene camera's points are pooled as it measured them: %s)" % e)
                return f

        seen = [(as_now(f), q, label) if label == SEEN_SCENE else (f, q, label) for f, q, label in seen]
        if not getattr(scene_fix, "rough", False):
            # the scene camera's own top of this lid: the press starts from the higher of the two cameras'
            ctx.scene_top_z = float(scene_fix.top_xyz[2])
    # the wrist's lid is the run's box from here, and its own counter the table, where the table is a fix's
    # (as for a box the wrist's look found before the reach: main's adopt_scene_table); a table the world
    # file names stays
    before_z = getattr(scene_fix, "table_z_scene", None)
    own_table = (
        before_z is not None
        and getattr(watcher, "table_z", None) is not None
        and abs(float(watcher.table_z) - float(before_z)) < 1e-6
    )
    ctx.cpose = fix.pose
    tz = getattr(fix, "table_z_scene", None)
    if own_table and tz is not None and math.isfinite(float(tz)):
        ctx.worlds.table_top_z = watcher.table_z = float(tz)
        ctx.worlds.table_extent = _pooled_extent(
            *(getattr(f, "table_extent", None) for f, _q, _label in seen), getattr(fix, "table_extent", None)
        )
        if ctx.mission_frames is not None:
            ctx.mission_frames.note(table_z=float(tz))
    counter_z = rlo._table_z(watcher, fix, ctx.cpose)
    pooled = [*seen, (fix, q_from, SEEN_LOOK)]
    pd.keep_out_counter(
        ctx,
        rlo.counter_map(ctx, watcher, fix, q_from, counter_z, more=[(f, q) for f, q, _label in seen]),
        counter_z,
        _seen_words(pooled),
        runner,
        "look",
    )
    # the press's top for this lid (THE PRESS'S TOP): its own and the scene camera's (ctx.scene_top_z), or the
    # container's own over the table where it stands over both
    reach_button = button
    if proof:
        cams = [float(at[2])]
        scene_top = getattr(ctx, "scene_top_z", None)
        if scene_top is not None and math.isfinite(float(scene_top)):
            cams.append(float(scene_top))
        reach_button = press_top(ctx, runner, watcher, fix, button, cams)
    plan, why = plan_reach(ctx, cfg, reach_button, q_from, depth=proof)
    if plan is None and getattr(getattr(ctx.client, "_abort", None), "requested", False):
        # a Ctrl+C asked for while the plan was waited on comes out as a refusal (survey.fly_view's note):
        # the cancel it was, never a lid no press plans for, a home and a guided chair
        raise KeyboardInterrupt
    runner.note(
        "look_again",
        n=n + 1,
        lid_xyz=[round(float(v), 4) for v in at],
        from_aimed_mm=round(1000 * moved),
        had=had,
        by=how,
        planned=plan is not None,
        why=None if plan is not None else str(why)[:300],
        tilt_deg=None if plan is None else plan.tilt_deg,
    )
    if plan is None:
        stop = "no reach-out press plans for the lid the wrist sees from the look pose, at [%.3f, %.3f] (%s)" % (
            at[0],
            at[1],
            why,
        )
        return None, no_way_in(ctx, cfg, runner, args, stop, home=True, at=at), stop
    res = runner.run([plan.look_leg], execute=True)
    if any(not r.ok for r in res):
        let_go_part_way(ctx, res)
        return None, 1, "the look again stopped part way"
    return LookAgain(fix, plan, button, counter_z, q_from, moved, pooled), None, None


def run_reach_press(node, ctx, cfg, runner, watcher, args, scene_fix, locator):
    """The whole reach-out press from the scene camera's fix. Returns the
    process exit code: 0 pressed and the knob popped (--press-only: pressed),
    1 a failure, the box moved or the knob not up, 2 no button.

    THE FULL RUN (a compliant run without --press-only, the default since
    2026-10-28): from the one-execution way in and the hold
    on, tasks/reach_lid_off.run_full — back to the look pose, the knob
    judged there, the press once more where it reads flush, the lid off, set
    down at the spot chosen before the arm reached out (owner 2026-12-03:
    reach_lid_off.choose_spot_before_press; none, and the run ends there,
    nothing pressed), home: 0 only with the lid set down and the arm home.
    A box the aim sees already open, or does not call shut (judge_knob),
    has its lid taken off unpressed.

    COMPLIANT (args.compliant with args.depth_press, press_demo's default
    since 2026-10-27; press_demo sets depth_press on every run since
    2026-10-28): every leg in the driver's joint impedance, under the
    client's compliant_gains (RIGID) where a leg names none, and
    nothing the run reads stops the arm — no torque guard, no at-rest read
    or check, no look after the press (depth_press.press_compliant); a
    camera read at rest and the grip's close wait for the arm to stand
    still (runner.wait_still), between motions, never stopping one. Its
    free-air lines (the re-aim, the slide in, the clear before home) fly at
    COMPLIANT_FREE_LINE_SPEED (free_line_speed), the turn and the rise too,
    under the wrist's ceiling: CONTACT_SPEED is there so a guard can stop a
    line in time, and these carry none (16:23 crawled 10.5 s of them at 0.15).
    The box's height is the higher of the aim's and the scene camera's (15:19:
    the touch met the button at 0.312, the scene said 0.311, the wrist
    camera's aim 0.288). 0 then means pressed, by the spring's hold. Its
    press is proven by the arm's own kinematics before the arm moves
    toward the box: from the look pose the hand turns down and strokes —
    for the scene camera's button, or one PROOF_SHIFT_M off it where that
    is set (0: none), before the look (plan_reach depth=True,
    plan_shifted_look), and for the aimed
    button before the re-aim (solve_way_in). Where it does not, nothing
    moves, or the arm goes home from the look pose. Where it does, the way
    in flies as proven, as ONE execution from the aimed look pose to the
    stroke's end — the re-aim, the slide in or the walk, the turn and the
    stroke (way_in_legs, _fly_way_in) — then the hold, and from it the rise,
    the clear and home as ONE execution, planned while the way in flew
    (plan_way_out, _way_home); leg by leg, each solved again from where the
    arm stands, only where the way in's legs do not make one execution
    (_not_one_execution)."""
    on = bool(getattr(args, "compliant", False)) and bool(getattr(args, "depth_press", False))
    was = getattr(ctx.client, "compliant", False)
    if on:
        ctx.client.compliant = True
        log.info(
            "[press_demo] COMPLIANT: every move in the arm's joint impedance, %s, and nothing the run reads stops "
            "it — no torque guard, no at-rest check, no look after the press. The e-stop and Ctrl+C stop it"
            % gains_text(getattr(ctx.client, "compliant_gains", COMPLIANT_RUN_GAINS))
        )
    try:
        return _reach_press(node, ctx, cfg, runner, watcher, args, scene_fix, locator)
    finally:
        ctx.client.compliant = was


def _reach_press(node, ctx, cfg, runner, watcher, args, scene_fix, locator):
    from box_opening.models.container import from_container
    from box_opening.perception import camera_video
    from box_opening.runtime import approach
    from box_opening.tasks.press_demo import (
        CAPTURES_DIR,
        KNOB_SHUT_BELOW_MM,
        KNOB_UP_MIN_MM,
        dump_wrist_frame,
        knob_reads_text,
        refuse_band_box,
        refuse_open_box,
        touch_verdict,
    )

    m = ctx.model
    why = unsupported(m)
    if why is None and not oblique_aim_available():
        why = (
            "this install's wrist aim cannot look at the lid obliquely (perception/button_aim takes no lid_z/prior_xy)"
        )
    # Every refusal before the arm moves is noted as well as printed
    # (reach_refused, here and below): 14:28:12, 14:29:19 and 14:29:54
    # 2026-10-28 stopped at the proof or the look's plans, and their records
    # end at the scene fix with no reason
    if why is not None:
        log.info("[press_demo] STOP: no reach-out press — %s; nothing moved" % why)
        runner.note("reach_refused", why="no reach-out press — %s" % why)
        return 1
    yaw = scene_fix.pose.yaw
    prior = from_container(scene_fix.pose, m.button_offset)
    # the scene camera's own lid top: on flatbot it read 99-102 mm above the
    # table against the model's 121 (2026-10-22), so the aim measures it
    prior_button = (float(prior[0]), float(prior[1]), float(scene_fix.top_xyz[2]))
    log.info(
        "[press_demo] REACH-OUT: pressing with the hand tilted back toward the arm, one fingertip straight down onto "
        "the button"
    )
    soft = compliant(ctx)  # no guard references to read, no checks to make
    depth = bool(getattr(args, "depth_press", False))
    # A compliant depth press is proven before the arm moves toward the box:
    # from the look pose the hand turns down and strokes (way_down). 16:23
    # 2026-10-27 flew the look, aimed, flew the re-aim and a 7.4 s slide in
    # to a turn no IK reaches ("no straight-down hand reaches here"), then
    # the clear, a back-off and home: 20.2 s from the look to home, nothing
    # pressed. This is planning before the arm moves, not a check that stops it.
    proof = soft and depth
    # The full run (owner 2026-10-28): a compliant depth press goes on to
    # take the lid off (tasks/reach_lid_off); --press-only stops at the
    # press. Where the lid goes is chosen and checked here, before the arm
    # reaches out, from the scene camera's map (owner 2026-12-03; it was
    # chosen once the lid was lifted, from what the wrist camera saw then):
    # no spot, no press.
    lid_off = proof and not bool(getattr(args, "press_only", False))
    # the looks no tilt presses from, kept for the shifted proof: none with PROOF_SHIFT_M 0
    shift = proof and PROOF_SHIFT_M > 0
    looks = [] if shift else None
    # One read: the hold that primes the joint impedance and the look's plan
    # start from the same joints. The first compliant goal after a POSITION
    # one waits out the driver's switch (mode_settle_s 0.25 s) and starts on
    # a spring still fading in (gain_ramp_s 0.5 s): 16:23 2026-10-27's look
    # took 1.857 s against its 1.60 s preview, and no compliant leg after it
    # ran more than 3 ms over its own. The hold (client.prime_compliant) pays
    # both while the reach is planned. A preview and a guarded run send none.
    q0 = ctx.client.joints()
    # where the arm stood when the scene camera found the box: its points
    # there are the arm, not the table (reach_lid_off.spot_map)
    eyes = (node, watcher, scene_fix, list(q0))
    if args.execute and lid_off and camera_video.enabled():
        # what the wrist and the scene cameras see from the grip's way down
        # on, side by side (reach_lid_off.run_full starts and writes it)
        ctx.scene_locator = locator
        ctx.lid_video = camera_video.CameraVideo(
            [("wrist", getattr(watcher, "grab", None)), ("scene", getattr(locator, "grab", None))], CAPTURES_DIR
        )
    if args.execute and soft and not air_position():  # (a look in position: the springs come in at the stroke)
        prime = getattr(ctx.client, "prime_compliant", None)
        if prime is not None and getattr(runner, "before_motion", None) is not None:
            # a go is awaited (press_demo.PlannedLineUp: this plan is made before the person's Open): the driver
            # changes its mode only once they have said it, not while the chair is still driven and the arm at
            # rest beside them (review of #139, 2026-12-08). The go primes it (PlannedLineUp.go)
            runner.prime_at_go = lambda: prime(q0)
        elif prime is not None and prime(q0):
            log.info("[press_demo] the driver enters its joint impedance now, while the reach is planned")
    # the cabinet below the counter's edges the scene camera saw (the wrist survey's frames, where the survey
    # found the box: its fix's table_points), held out of the proof, the look's goal and every line from here on
    # (press_demo.keep_out_counter); the aim's frame adds its own once it is read
    from box_opening.tasks import press_demo as pd
    from box_opening.tasks import reach_lid_off as rlo

    counter_z = rlo._table_z(watcher, scene_fix, ctx.cpose)
    # what this reach has seen of the counter, by which camera from where the arm stood: the fix it starts
    # from, and each look again's frame after it (look_again pools them)
    seen = [(scene_fix, list(q0), _seen(scene_fix))]
    pd.keep_out_counter(
        ctx,
        rlo.counter_map(ctx, watcher, scene_fix, list(q0), counter_z),
        counter_z,
        _seen_words(seen),
        runner,
        "look",
    )
    # THE PRESS'S TOP: the proof, the look and the way in go by the container's own top where it stands over the
    # cameras' (model_over), its stroke reaching on down to theirs; the aim still judges the lid by the cameras'
    reach_button = prior_button
    if soft:
        cams = [] if getattr(scene_fix, "rough", False) else [float(prior_button[2])]
        scene_top0 = getattr(ctx, "scene_top_z", None)
        if cams and getattr(scene_fix, "source", None) == "wrist" and scene_top0 is not None:
            if math.isfinite(float(scene_top0)):
                cams.append(float(scene_top0))
        reach_button = press_top(ctx, runner, watcher, scene_fix, prior_button, cams)
    # the proof also picks the look's posture for the shortest walks (quickest_look): from here, not from the
    # look pose once the aim moved the button — the look's re-plan below keeps the elbow it flew there with
    plan, why = plan_reach(ctx, cfg, reach_button, q0, depth=proof, looks=looks, shortest_walk=True)
    proven = "scene" if proof and plan is not None else None
    if plan is None and shift and looks:
        # no look was planned for it: the shifted press's is, once it flies
        plan, near, why_near = plan_shifted_look(ctx, cfg, looks, reach_button, q0, PROOF_SHIFT_M)
        if plan is None:
            stop = (
                "no reach-out press for the scene camera's box — no tilt turns the hand down and strokes there, "
                "nor with the button %.0f mm nearer the arm or to either side (%s; %s)"
                % (1000 * PROOF_SHIFT_M, why, why_near)
            )
            return no_way_in(ctx, cfg, runner, args, stop)
        proven = "shifted"
        log.info(
            "[press_demo] REACH-OUT: the press does not reach the scene camera's button itself (%s), but at %d deg "
            "it does with the button %.0f mm %s — inside what the aim corrects — so the look flies and the aimed "
            "button decides" % (why, plan.tilt_deg, 1000 * PROOF_SHIFT_M, near)
        )
    if plan is None:
        return no_way_in(ctx, cfg, runner, args, "no reach-out press plans for the scene camera's box (%s)" % why)
    runner.note(
        "reach_plan",
        tilt_deg=plan.tilt_deg,
        look_xyz=[round(v, 4) for v in plan.look_xyz],
        button=list(reach_button),
        proof=proven,
        down=None
        if plan.down is None
        else dict(
            {"walked": plan.down.walked, "short_deg": plan.down.short_deg},
            **({} if plan.down.above_m is None else {"turn_above_mm": round(1000 * plan.down.above_m)}),
        ),
        look_posture=plan.posture,
    )
    if plan.posture is not None and plan.posture["chosen"]:
        p = plan.posture
        log.info(
            "[press_demo] REACH-OUT: the look holds the same pose with the elbow swung %.1f rad along its swing "
            "(joints up to %.2f rad from the nearest posture): each walk to the hand turned down %.2f s against "
            "%.2f, the look %.2f s against %.2f — %.1f s quicker over %d walk%s (%.2f s of IK)"
            % (
                p["swing_rad"],
                p["joint_gap_rad"],
                p["walk_s"],
                p["walk_s_today"],
                p["transit_s"],
                p["transit_s_today"],
                p["saved_s"],
                LOOK_POSTURE_WALKS,
                "" if LOOK_POSTURE_WALKS == 1 else "s",
                p["ik_s"],
            )
        )
    try:
        slide_nm, stroke_nm = _predicted_drift(plan)
        drift = "; gravity alone moves joint_4 %.2f Nm along the slide and %.2f down the stroke (taken out)" % (
            slide_nm,
            stroke_nm,
        )
    except Exception as e:  # noqa: BLE001 - a display line only; the check below is the gate
        drift = " (no gravity model: %s)" % _short(e)
    log.info(
        "[press_demo] REACH-OUT: hand tilted %d deg; looking from %.2f m back toward the arm%s"
        % (plan.tilt_deg, REACH_PULLBACK_M, drift)
    )
    if not args.execute:
        runner.run([plan.look_leg], execute=False)
        log.info(
            "[press_demo] preview ends at the look pose: the aim, the slide, the press and the checks need --execute"
        )
        return 0
    at_rest = None if soft else _settled(ctx, "the rest pose")
    if at_rest is None and not soft:
        runner.note(
            "reach_refused",
            why="no steady joint efforts at the rest pose — the reach-out's guards cannot be referenced",
        )
        return 1
    if lid_off:
        # the lid's spot, mapped and checked on the scene camera's map before the arm reaches out (owner
        # 2026-12-03): none, and the run ends here, the box shut
        none = rlo.choose_spot_before_press(ctx, cfg, runner, eyes, plan.stroke, float(prior_button[2]))
        if none is not None:
            log.info(
                "[press_demo] STOP: no spot for the lid on the table the scene camera measured (%s) — the arm has "
                "not reached out, nothing was pressed" % none
            )
            runner.note("reach_refused", why="no spot for the lid — %s" % none)
            return 1
    # THE LOOK'S LOOKAHEAD: the sight and the way in judged for the proof's button while the arm flies to the look
    # pose (look_ahead), the lens in the hand read here, the arm at rest, for the sight's plan under the motion
    ahead_fn, ahead = None, None
    if proof:
        from box_opening.tasks import depth_press as dp_ahead  # imports this module: not at the top

        grab = getattr(watcher, "grab", None) if eyes[0] is not None else None
        lens = None
        if _sight_wanted(grab):
            try:
                lens = dp_ahead.lens_in_hand(ctx, grab)
            except Exception:  # noqa: BLE001 - no lens read at rest: the sight is planned at the look pose
                lens = None
        proven_plan = plan

        def ahead_fn(end):
            return look_ahead(ctx, cfg, runner, proven_plan, end, grab, lens)

        if not LOOK_AHEAD:
            ahead_fn = None

    # THE AIM WITHOUT A STOP FOR IT: the look's aim taken in flight too, after the lookahead, in what flight it leaves
    # (aim_moving: shadow, on or off), the lens in the hand read here, the arm at rest
    moving = None
    if soft and aim_moving_mode() != "off":
        from box_opening.tasks import depth_press as dp_moving  # imports this module: not at the top

        lens_now = None
        try:
            if getattr(watcher, "grab", None) is not None:
                lens_now = dp_moving.lens_in_hand(ctx, watcher.grab)
        except Exception as e:  # noqa: BLE001 - no lens read at rest: no aim in flight, the standing aim decides
            log.info("[press_demo] (no lens in the hand read for the aim in flight: %s)" % e)
        moving = moving_look(ctx, watcher, lens_now, prior_button)
    look_hook = ahead_fn
    if moving is not None and moving.aimer is not None:  # (none: its row says why, and nothing more is hosted)

        def look_hook(end, _ahead=ahead_fn):
            out = None if _ahead is None else _ahead(end)
            try:
                # the look's flight as the runner re-timed it (look_ahead's)
                flight = float((getattr(runner, "last_retime", None) or {}).get("duration_s") or 0.0)
                fly_moving_aim(node, ctx.client, moving, flight)
            except Exception as e:  # noqa: BLE001 - an aim in flight that raised is none: the standing aim decides
                moving.broke = "its frames raised %s: %s" % (type(e).__name__, e)
            return out

    res = runner.run([plan.look_leg], execute=True, **({} if look_hook is None else {"lookahead": look_hook}))
    if ahead_fn is not None and isinstance(getattr(runner, "lookahead_result", None), LookAhead):
        ahead = runner.lookahead_result
        runner.note("look_ahead", **ahead.record(getattr(runner, "lookahead_stood_s", None)))
    if any(not r.ok for r in res):
        let_go_part_way(ctx, res)
        return 1
    at_look = None
    if not soft:
        at_look = _settled(ctx, "the look pose")
        if at_look is None:
            return 1
        mismatch = gravity_mismatch(_wrist_gravity(), at_rest, at_look)
        runner.note(
            "reach_gravity_check",
            ok=mismatch is None,
            residual_nm=[round(v, 3) for v in residual(_wrist_gravity(), at_rest, at_look)],
        )
        if mismatch is not None:
            _go_home(
                ctx,
                cfg,
                runner,
                "STOP: %s — the reach-out's guards would be judging the wrong arm; nothing was pressed" % mismatch,
            )
            return 1

    # the lid top by the look's own frame, where it shows one under the look: what the look's aims judge it by
    look = lid_under_look(node, ctx, runner, watcher, prior_button)
    # the aim taken while the look flew where aim_moving is on and it proved itself, else the standing aim as before
    got, status, up_mm, measured = look_aim(node, watcher, yaw, prior_button, runner, look, moving)
    relooks, no_more = 0, None
    # a compliant run only: a guarded one references its guards at the look pose it flew to (at_look)
    clock = rlo.RunClock(runner) if got is None and soft else None
    while got is None and soft:
        dump_wrist_frame(watcher, "reach-look")
        again, code, no_more = look_again(
            node, ctx, cfg, runner, watcher, args, locator, scene_fix, prior_button, proof, relooks, clock, seen
        )
        if code is not None:
            return code  # the lid's look did not plan (the chair is guided, or the run ends), or stopped part way
        if again is None:
            break
        relooks += 1
        # the wrist's lid is the run's box now: what follows goes by it, as for a box the wrist's look found
        # before the reach. The scene camera, which had the box elsewhere, does not judge it after the press
        # (the lid video still shows its view: ctx.scene_locator, its placement turned by the cameras' check)
        scene_fix, plan, prior_button, locator = again.fix, again.plan, again.button, None
        yaw, counter_z, seen = scene_fix.pose.yaw, again.counter_z, again.seen
        eyes = (node, watcher, scene_fix, list(again.q_from))
        look = None  # the frame's lid was under the look before: from here the aims go by the look again's lid
        got, status, up_mm, measured = _aim(node, watcher, yaw, prior_button[2], prior_button[:2], runner, "reach-aim")
    if got is None:
        if not soft:
            dump_wrist_frame(watcher, "reach-look")  # (a compliant run kept each look's frame as its aim failed)
        looked = "" if not relooks else ", nor from %d look%s again" % (relooks, "" if relooks == 1 else "s")
        said = [status]
        if relooks:
            said.append("each look again over the lid the wrist's frame showed")
        if no_more:
            said.append("no look again: %s" % no_more)
        _go_home(
            ctx,
            cfg,
            runner,
            "STOP: no button from the look pose%s (%s) — nothing was pressed" % (looked, "; ".join(said)),
        )
        return 2
    # pressed only with the knob read flush; in between, looked at once more (judge_knob)
    (got, status, up_mm, measured), call, reads = judge_knob(
        node, watcher, yaw, prior_button, runner, (got, status, up_mm, measured), look
    )
    if call == "unread":
        _go_home(
            ctx,
            cfg,
            runner,
            "STOP: the wrist read no height for the knob on two looks — the box may be open, and pressing an open "
            "box shuts it; nothing was pressed",
        )
        return 1
    open_already = refuse_open_box(up_mm) if call == "open" else refuse_band_box(reads) if call == "band" else None
    if open_already is not None:
        runner.note("open_box", button_above_lid_mm=round(up_mm, 1), opened=lid_off, call=call)
        if not lid_off:
            _go_home(ctx, cfg, runner, "STOP: " + open_already)
            return 1
        # the full run takes an open box's lid off: nothing presses the knob
        if call == "open":
            log.info(
                "[press_demo] ALREADY OPEN: the knob stands %.0f mm above its lid — not pressing it, which would "
                "shut the box; taking the lid off" % up_mm
            )
        else:
            log.info(
                "[press_demo] NOT CALLED SHUT: the knob reads %s mm above its lid, neither flush (below %.0f) nor "
                "up (%.0f or more) — not pressing it, which would shut an open box; taking the lid off as an open "
                "box's" % (knob_reads_text(reads), KNOB_SHUT_BELOW_MM, KNOB_UP_MIN_MM)
            )
    # The fingers are shut before the arm moves toward the box. press_demo
    # sent press:close before the look, and the runner joins it before a
    # gripper leg or a guarded motion only: a compliant run has neither, so
    # its close was collected after home and its result never read. An open
    # aperture strikes the lid and can still read "pressed", and fingers
    # closed on something press with it. The knuckle says which: shut is
    # what an empty close reads. The close has had the look and the aim
    # (about 3 s), so a normal run reads what it already did
    closed = runner.join_pending()
    if closed is not None and not fingers.reads_empty_close(closed.gripper_pos):
        _go_home(
            ctx,
            cfg,
            runner,
            "STOP: %s %s (%s) — the fingers are not shut; nothing was pressed"
            % (closed.leg_name, closed.outcome, closed.detail),
        )
        return 1
    if closed is not None and not closed.ok:
        # "never moved": the close found the fingers already shut, at a
        # reading press_demo did not take for shut. An empty close's reading
        # changes (0.793 to 0.636 at a driver restart, 2026-09-25) and was
        # learned at the straight-down touch only: learned here too, the
        # next run finds them shut and sends no close
        kept = fingers.learn_closed(closed.gripper_pos)
        runner.note("closed_unmoved", knuckle=round(closed.gripper_pos, 4), learned=kept)
        log.info(
            "[press_demo] %s %s (%s), but the knuckle reads an empty close: the fingers are shut%s"
            % (closed.leg_name, closed.outcome, closed.detail, " (kept as this gripper's empty close)" if kept else "")
        )
    button = tuple(float(v) for v in got[0])
    measured = tuple(float(v) for v in measured)  # the wrist's own (_aim)
    lid_before = _lid_z(measured[2], up_mm)
    by_wrist = getattr(scene_fix, "source", None) == "wrist"  # the find the look went by was the wrist's own
    log.info(
        "[press_demo] AIMED from the look pose: button at [%.3f, %.3f, %.3f], %.0f mm from %s%s"
        % (
            button[0],
            button[1],
            button[2],
            1000 * judge_box_moved(prior_button, button),
            "the wrist's own find" if by_wrist else "the scene camera's",
            " rough fix" if getattr(scene_fix, "rough", False) else "",
        )
    )
    rough = bool(getattr(scene_fix, "rough", False))  # a box the frame cut, placed roughly: its top is no measure
    # THE PRESS GOES BY THE HIGHER TOP, the stroke reaching on past it: the aim's, the top of the find the
    # look went by, and, where that find was the wrist's and the scene camera had the same container
    # (ctx.scene_top_z: press_demo.main after the wrist's look, look_again), the scene camera's too. The
    # wrist camera is the one known to read low (flatbot: the press met the lid 40-45 mm over its top;
    # RAMMP 1.5, 2026-11-20: its lid 39-58 mm under the scene camera's): with the wrist's find alone the
    # guard compared the wrist with itself, and had the scene camera been right the way in would have
    # ended 2-21 mm over the real lid (review of 2026-11-20). Nothing else goes by the scene camera's top.
    tops = []
    if not rough:
        tops.append((float(prior_button[2]), "the wrist's own find" if by_wrist else "the scene camera"))
    scene_top = getattr(ctx, "scene_top_z", None)
    if by_wrist and scene_top is not None and math.isfinite(float(scene_top)):
        tops.append((float(scene_top), "the scene camera"))
    ctx.press_low_top_z = None  # (dp.LOW_TOP_REACH_MAX_M: the stroke and its watch reach on down to the aim's top)
    # ... and the container's own top over the table the cameras measured, where it stands over all of theirs and
    # the aim's (THE PRESS'S TOP, model_over; not over a rough fix's, as the proof went): nothing but the press goes
    # by it (not the open lid's estimate below)
    press_tops = list(tops)
    ctx.press_learned = None  # (THE BUTTON'S LEARNED TOP: over the aim's top too, as the container's own)
    if soft and not rough:
        learned_over(ctx, watcher, scene_fix, [z for z, _whose in tops] + [float(button[2])])
        model_z, _table, _why = model_over(ctx, watcher, scene_fix, [z for z, _whose in tops] + [float(button[2])])
        if model_z is not None:
            press_tops.append((model_z, MODEL_TOP_WHOSE))
    if soft and press_tops and max(press_tops)[0] > button[2]:
        top_z, whose = max(press_tops)
        from box_opening.tasks import depth_press as dp  # imports this module: not at the top

        reach_low = top_z - float(button[2]) <= dp.LOW_TOP_REACH_MAX_M
        if reach_low:
            ctx.press_low_top_z = float(button[2])
        log.info(
            "[press_demo] %s puts the lid %.0f mm higher than the wrist's aim: pressing from that height%s"
            % (
                whose,
                1000 * (top_z - button[2]),
                ", on down to the aim's top before a press finds nothing" if reach_low else "",
            )
        )
        button = (button[0], button[1], top_z)
    # the box is where its button is, not where the scene camera put it: every
    # world from here on holds its cuboid there
    ctx.cpose = cpose_for_button(button, yaw, m.button_offset)
    # the counter's edges again, the scene camera's (or the survey's) points moved with the box and the aim's
    # frame pooled in: every line of the way in is held out of the cabinet below them
    pd.keep_out_counter(
        ctx,
        rlo.counter_map(
            ctx, watcher, seen[-1][0], seen[-1][1], counter_z, aim=True, more=[(f, q) for f, q, _label in seen[:-1]]
        ),
        counter_z,
        _seen_words(seen, aim=True),
        runner,
        "look",
    )
    if ctx.mission_frames is not None:
        # a "fix", not an "aim": the oblique aim goes through the wrist
        # camera's mount in TF, which is known to be off (76 mm high, 20:04)
        ctx.mission_frames.located(button, "fix")
    world = _interaction_world(ctx, button[2], cfg.travel_m, "reach")
    if open_already is not None:  # the full run (above): the knob up already, its lid off without a press
        from box_opening.tasks import reach_lid_off

        # the lid by the higher of the scene camera's top and the aim's knob
        # less its height: an estimate the grip errs low from (grip_lid_z)
        lid_z = max([float(got[0][2]) - float(up_mm) / 1000.0] + [z for z, _whose in tops])
        try:
            return reach_lid_off.take_lid_off(
                ctx, cfg, runner, eyes, button, plan.tilt_deg, lid_z, "the open box's lid at %.3f" % lid_z, yaw=yaw
            )
        except BaseException:
            let_go(ctx)
            raise
    # A compliant run flies the re-aim and the slide in at
    # COMPLIANT_FREE_LINE_SPEED, as its one-execution way in does
    # (way_in_legs): CONTACT_SPEED is there so a guard can stop a line in
    # time, and these carry none (16:23 2026-10-27 crawled them 9.9 s at
    # 0.15). Their world is a label: a plan-free line is never planned,
    # re-planned or collision-checked against it (line_leg builds it,
    # Runner._replan_group refuses plan-free legs, push_name only writes a
    # YAML). "full" only satisfies Runner._refusal's spec §6 rule that an
    # unguarded leg faster than CONTACT_SPEED be labelled full or bench, as
    # depth:turn, approach, press and rise already are; the speed without it
    # is refused, and the arm holds at the look pose with nothing pressed.
    line_speed, line_world = (COMPLIANT_FREE_LINE_SPEED, _full_world(ctx)) if soft else (CONTACT_SPEED, world)
    # To the look pose for the AIMED button. Where the scene camera's box was
    # wrong, the arm may already stand inside the padded cuboid of the box
    # where it really is, and the planner refuses every start there
    # (2026-10-22: the box 85 mm nearer the arm). So the arm moves there the
    # way it slides — a straight line at the tilt it holds, slow and guarded
    # in a guarded run — and only when no such line flies does the planner
    # plan the move.
    if proof:
        # the aimed button's whole way in — the move, the slide or the walk,
        # the turn and the stroke — proven from the look pose before the arm
        # moves toward it, then flown as it was proven, as one execution. The
        # sight before the press is decided first (_sight_at_look): where it
        # flies, its own way in is the one that flies and none is solved here;
        # else the look's lookahead's where the aim agrees with it, or solved
        # from where the arm stands (_way_at_look)
        ahead_now = ahead if relooks == 0 else None
        choice = _sight_at_look(ctx, cfg, runner, eyes, plan.tilt_deg, button, ahead_now)
        if choice is not None and choice.sight is not None:
            way, why_way, kind, came = _sight_way_in(choice.sight), None, None, "sight"
        else:
            way, why_way, kind, came = _way_at_look(ctx, cfg, button, plan.tilt_deg, ahead_now)
        if way is not None:
            way.sight = choice  # flown once by fly_press_way_in (None: it decides, as before)
        if way is None and kind == "lines":
            plan2, why = plan_reach(ctx, cfg, button, ctx.client.joints(), depth=True)
            if plan2 is None:
                why_way = "as straight lines: %s; planned: %s" % (why_way, why)
            else:
                res = runner.run([plan2.look_leg], execute=True)
                if any(not r.ok for r in res):
                    let_go_part_way(ctx, res)
                    return 1
                # plan_reach proved the way down from the joints the leg was
                # planned to (look_joints; the leg ends within LOOK_END_RAD of
                # them): that proof is the way in. Solved again from the live
                # joints, an impedance arrival a few mm off the look pose would
                # only add a re-aim, which the planned move never had. It
                # starts at those joints, though, and an impedance arrival read
                # the moment its goal ends stands mm off them, past REUSE_RAD:
                # this way in then flies leg by leg (_not_one_execution)
                way = WayIn([], plan2, plan2.down, None if plan2.down.walked else plan2.slide_pts, plan2.stroke)
                came = "planned"
        if way is None:
            # from the look pose, in free air: nothing slid into the box's
            # padded volume, so no clear and no back-off before home
            # after a look again the run's box is the wrist's lid, not the place main handed the reach: the
            # guidance is told where the press did not plan (review of 2026-11-20)
            at = tuple(float(v) for v in scene_fix.top_xyz) if relooks else None
            return no_way_in(
                ctx, cfg, runner, args, "no press reaches the aimed button (%s)" % why_way, home=True, at=at
            )
        move, plan2 = way.move, way.plan
        runner.note(
            "reach_way_in",
            tilt_deg=plan2.tilt_deg,
            walked=way.down.walked,
            short_deg=way.down.short_deg,
            k=round(way.stroke.k, 1),
            end_z=round(way.stroke.end_z, 4),
            # where it came from: solved here, the look's lookahead's, the sight's own, or planned with a look
            by=came,
            **({} if way.down.above_m is None else {"turn_above_mm": round(1000 * way.down.above_m)}),
        )
        # Nothing is read between the re-aim, the slide in, the turn and the
        # stroke here, yet each flew as a goal of its own, ending at rest
        # (16:23 2026-10-27: 0.18 s between its re-aim and its slide in), and
        # each new goal's first waypoint — the joints measured where the last
        # one stopped — became the driver's impedance reference. As one
        # execution the retimer flows through every junction but a reversal
        # in joint space (into the stroke), taken at rest inside the goal.
        legs = way_in_legs(ctx, cfg, way)
        why_not = _not_one_execution(ctx, legs)
        if why_not is not None and lid_off:
            # the full run's way in is one execution: solved again from where
            # the arm stands (a planned look it arrived a few mrad off), as
            # its press once more and its grip are (tasks/reach_lid_off)
            way2, _why2, _kind2 = solve_way_in(ctx, cfg, button, plan2.tilt_deg, ctx.client.joints())
            legs2 = None if way2 is None else way_in_legs(ctx, cfg, way2)
            if legs2 is not None and _not_one_execution(ctx, legs2) is None:
                way2.sight = way.sight  # (the sight as the look pose decided it: not decided again)
                way, legs, why_not = way2, legs2, None
        if why_not is None:
            if lid_off:
                from box_opening.tasks import reach_lid_off

                return reach_lid_off.run_full(
                    ctx,
                    cfg,
                    runner,
                    eyes,
                    way,
                    legs,
                    button,
                    yaw,
                    lid_before,
                    check_open=bool(getattr(args, "check_open", False)),  # press_demo's --check-open
                )
            return _fly_way_in(ctx, cfg, runner, way, legs, button[2], scene_fix, locator, eyes=eyes)
        log.info(
            "[press_demo] the way in does not fly as one execution (%s) — leg by leg, each solved again from where "
            "the arm stands" % why_not
        )
    else:
        move, plan2, why_line = reach_from_here(ctx, cfg, button, plan.tilt_deg, need_stroke=not depth)
    if plan2 is not None:
        if move:
            res = runner.run(
                [line_leg(ctx, "reach:re-aim", move, plan2.quat, line_speed, free_guard(ctx, at_look), line_world)],
                execute=True,
            )
            if any(not r.ok for r in res):
                log.info(
                    "[press_demo] STOP: the move to the aimed button's look pose %s — the arm holds; "
                    "nothing was pressed" % _stopped_by(res)
                )
                let_go_part_way(ctx, res)
                return 1
    else:
        plan2, why = plan_reach(ctx, cfg, button, ctx.client.joints())
        if plan2 is None:
            _go_home(
                ctx,
                cfg,
                runner,
                "STOP: no reach-out press for the aimed button (as straight lines: %s; planned: %s)" % (why_line, why),
            )
            return 1
        res = runner.run([plan2.look_leg], execute=True)
        if any(not r.ok for r in res):
            let_go_part_way(ctx, res)
            return 1
    if not soft:
        at_look = _settled(ctx, "the look pose")
        if at_look is None:
            return 1
    # With the depth press the slide in also turns the hand straight down,
    # its pads ending where the tilted fingertip would: one walk, flown as
    # the slide is (line_speed, the slide's guard), never lower than it
    # (tasks/depth_press walk_in_down). Where no such walk flies, the slide,
    # then the TURN.
    walk, turned = None, None
    if depth:
        from box_opening.tasks.depth_press import walk_in_down

        walk, turned, why_walk = walk_in_down(ctx, plan2.start_xyz, plan2.quat)
        if walk is None:
            log.info(
                "[press_demo] the slide in does not turn the hand down on the way (%s) — sliding, then turning"
                % why_walk
            )
    if walk is not None:
        slide, quat_in = walk, turned
    else:
        # solved again where the arm stands off the slide's start: as the proof's slide, re-planned round the
        # chair where its body model refuses the plain line (way_in_guard; reach_from_here, _proven)
        from box_opening.runtime.kinematics import around_body

        chain = approach._chain()
        around = around_body(chain, way_in_guard(ctx, chain, button[2]))
        slide, why = _line_from(ctx, plan2.slide_pts, plan2.start_xyz, plan2.quat, **around)
        if not slide:
            _go_home(
                ctx,
                cfg,
                runner,
                "STOP: the slide in to the button is not a straight line the arm can fly (%s)" % (why or "no length"),
            )
            return 1
        quat_in = plan2.quat
    res = runner.run(
        [line_leg(ctx, "reach:slide-in", slide, quat_in, line_speed, free_guard(ctx, at_look), line_world)],
        execute=True,
    )
    if any(not r.ok for r in res):
        log.info(
            "[press_demo] STOP: the slide in %s before the button — the arm holds; nothing was pressed"
            % _stopped_by(res)
        )
        let_go_part_way(ctx, res)  # toward the slide's next point, toward the box
        return 1
    at_start = (
        None if soft else _settled(ctx, "the stroke's start" if walk is None else "over the button, pointing down")
    )
    if at_start is None and not soft:
        return 1
    runner.note(
        "reach_slid_in",
        turned_down=walk is not None,
        residual_nm=None if soft else [round(v, 3) for v in residual(_wrist_gravity(), at_look, at_start)],
    )
    if depth:
        # over the box: from here the height is the wrist camera's depth and
        # the press the torques' (tasks/depth_press), not TF's lid — the
        # look's aim where the close-up does not confirm the button, as the
        # wrist measured it: the guarded press checks it against the wrist's
        # own depth under the fingers (_aim). The compliant one goes by top_z.
        from box_opening.tasks import depth_press

        result = depth_press.press_down_from_here(
            node,
            ctx,
            cfg,
            runner,
            watcher,
            CONTACT_TOOL,
            here=at_start,
            turned=turned,
            knob_up_mm=up_mm,
            aimed=measured,
            compliant=soft,
            top_z=button[2],
        )
        result = depth_press.after_scene_check(ctx, runner, result, scene_fix, locator)
        homed = result.free and _home_from_over_box(ctx, cfg, runner, result)
        if soft and result.free and not homed:
            # free but not home, its home from over the box did not get there
            # (_home_from_over_box): its clear or home stopped part-way, as
            # _fly_way_in's fallback can, or a plan was refused, the arm at
            # rest at a leg's end. Not free, press_compliant let go where it stopped
            let_go(ctx)
        runner.finish()
        code = depth_press.finish(ctx, result, homed)
        if lid_off:
            # flown leg by leg, the press is all a full run does: never a success
            log.info(
                "[press_demo] STOP: the way in flew leg by leg, which ends at the press — the lid is not taken off"
            )
            code = max(code, 1)
        return code

    def stop_after_back_out(why, code=1):
        log.info("[press_demo] STOP: %s" % why)
        if not _back_out(ctx, runner, plan2, world, at_start):
            return code
        if ctx.contact_pad > 0.0:  # something was touched: judge the box before going anywhere
            _home_after_contact(node, ctx, cfg, runner, watcher, scene_fix, locator, button, lid_before, yaw)
        else:
            _go_home(ctx, cfg, runner, "")
        return code

    stroke, why = _line_from(ctx, plan2.stroke_pts, plan2.bottom_xyz, plan2.quat)
    if not stroke:
        return stop_after_back_out(
            "the stroke down is not a straight line the arm can fly (%s) — nothing was pressed" % (why or "no length")
        )
    touch = touch_leg(ctx, cfg, stroke, plan2.quat, world, at_start)
    touched = runner.run([touch], execute=True)
    if touched[-1].outcome == "touch":
        # contact happened: from here every world pads the box for a shove
        ctx.contact_pad = CONTACT_SHIFT_PAD_M
    if any(not r.ok for r in touched) or touched[-1].contact_xyz is None:
        return stop_after_back_out("the touch did not find the button (%s)" % touched[-1].detail)
    pad = contact_from_tips(touched[-1].contact_xyz, plan2.quat)
    off = pad[2] - button[2]
    verdict = touch_verdict(off)
    runner.note(
        "touch",
        offset_mm=round(1000 * off, 1),
        verdict=verdict,
        reach_tilt_deg=plan2.tilt_deg,
        landed_mm=round(1000 * judge_box_moved(button, pad), 1),
    )
    log.info(
        "[press_demo] TOUCH: the fingertip met the surface %+.1f mm from the aimed button top, %.1f mm from its centre"
        % (1000 * off, 1000 * judge_box_moved(button, pad))
    )
    if verdict == "foreign":
        return stop_after_back_out(
            "the fingertip met a surface %.0f mm above the button — not this box's button" % (1000 * off)
        )
    pressed = verdict == "press"
    if pressed:
        depth = reach_push_m(cfg, plan2.tilt_deg)
        log.info(
            "[press_demo] PUSH %.1f mm (the gripper clears the lid by %.1f mm at %d deg)"
            % (1000 * depth, 1000 * REACH_LID_CLEAR_M[plan2.tilt_deg], plan2.tilt_deg)
        )
        _R, t = approach._chain().fk(ctx.client.joints())
        down, why = _line(ctx, [float(t[0]), float(t[1]), float(t[2]) - depth], plan2.quat)
        if not down:
            return stop_after_back_out(
                "the push is not a straight line the arm can fly (%s) — nothing was pressed" % (why or "no length")
            )
        # the backstop judged against the free-air reading at the stroke's
        # start: the push's first sample already carries the touch's
        # overshoot, and a backstop riding on it is no bound on the total
        _g, verify = _push_guard_and_verify(m, cfg, depth_m=depth)
        guard = GuardSpec(touch_nm=float(m.touch_nm), trip="press", gravity=_wrist_gravity(), reference=at_start)
        push = line_leg(ctx, "press:push", down, plan2.quat, cfg.press_speed, guard, world, verify)
        push.hold_s = float(cfg.push_hold_s)
        push.recoil_via = touch.traj  # the recoil carries on back up the touch
        res = runner.run([push], execute=True)  # held, then the runner's recoil reverses it
        if any(not r.ok for r in res):
            return stop_after_back_out("the push failed (%s)" % res[-1].detail)
        log.info("[press_demo] PRESSED — %s" % res[0].detail)
        if ctx.mission_frames is not None:
            ctx.mission_frames.note(stage="pressed")
    else:
        log.info(
            "[press_demo] the knob is ALREADY up — the fingertip met it %.1f mm above the lid; not pushing it down"
            % (1000 * off)
        )
    if not _back_out(ctx, runner, plan2, world, at_start):
        return 1

    # did the knob pop, did the box move — judged before the arm goes anywhere
    homed, popped, up_after = _home_after_contact(
        node, ctx, cfg, runner, watcher, scene_fix, locator, button, lid_before, yaw
    )
    if ctx.mission_frames is not None and pressed:
        ctx.mission_frames.note(popped=None if up_after is None else bool(popped))
    if not homed:
        return 1
    runner.finish()
    if not pressed:
        log.info("[press_demo] nothing was pressed: the knob was already up when the fingertip met it")
        return 1
    if not popped:
        log.info(
            "[press_demo] STOP: pressed, but the knob did not pop%s"
            % ("" if up_after is not None else " (the wrist could not judge it)")
        )
        return 1
    if not args.press_only:
        log.info(
            "[press_demo] a guarded reach-out run ends after the press: the lid comes off in the compliant run "
            "(without --guarded)"
        )
    return 0
