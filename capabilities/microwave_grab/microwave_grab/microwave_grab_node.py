"""The microwave_grab capability: put the held container into the open microwave, and take it out again.

  microwave_detection.py   where the microwave is, from the scene camera (SAM3 masks + depth)
  place_motion.py          planning, checking and running the arm (Walter Hsieh's place_container motion,
                           with the transit, the straight lines and the release the microwave needs)
  rim_detection.py         take_out: where the container's rim is, from the wrist camera (grab_container's SAM3
                           rim detection)
  take_out.py              take_out: planning and running the arm
  microwave_grab_node.py  this action server: parameters, the actions, the plan and state files

Everything is in arm_mount (x forward, y left, z up).

Action:
  place    the tupperware, gripped by its side (after grab_container), into the open microwave:
             1. locate (microwave_detection.locate): the opening's known size fitted to SAM3's cavity mask,
                frame after frame until most of `frames` consecutive detected frames agree (agree_m / agree_deg);
             2. obstacle (place_motion.microwave_obstacles): the microwave as one box, from the depth of SAM3's
                "microwave" mask; only the first motion (side shift, transit to in front of the door) avoids it,
                nothing after it is collision-checked;
             3. plan (place_motion.search_place): for each of side_shifts_cm (the hand moved level to its
                left first) and each of heading_offsets_deg: the side shift, the target and pre-insert pose
                reachable, the straight line in, cuRobo's level transit to the pre-insert pose (refused if it
                swings any joint more than TRANSIT_TRAVEL_MAX_DEG), then on the arm model: the side shift and
                the transit clear_min from the microwave box, the tilt within tilt_max_deg everywhere, the line
                in ending on the target, the line down, the release tilt and the back-out planned (none of
                them collision-checked). The first that passes wins. A dry run stops here and returns the plan
                (also written to state_dir/plans with debug_files);
             4. with execute (place_motion.run_place): the side shift, cuRobo's transit and the line in as ONE
                motion (insert_speed peak), the impedance lowering until the glass stops it, the gripper opened
                to RELEASE_OPEN in place (still in impedance), the hand pitched RELEASE_TILT_DEG nose-down
                (impedance) so the container slides off, a stop, then position control and the level line back
                out, the hand kept tilted, to above the pre-insert pose.

  take_out the container out of the open microwave, from the take-out start pose (the wrist camera looking at
             it, the gripper open; take_out.py has the steps): the container's nearest point from the wrist camera
             (rim_detection), cuRobo moves to pre-grasp with the hand turned 90 deg, then reaches straight in to
             `grasp_depth` /
             `grasp_up` from that point (position control, the last `impedance_in` in joint impedance), the gripper
             closed in position control, a `take_lift` raise and the level line back out. cuRobo plans the approach
             against flatbot collision layers; the insertion onward is planned on the arm model
             first; a dry run stops there and returns the plan (also written to state_dir/plans with
             debug_files).

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`.
Otherwise every goal is a dry run that locates, plans and checks, and returns the plan. Someone stands at
the e-stop whenever allow_execute is on. Take-out checks the cuRobo approach and exit against flatbot layers;
insertion and lift remain local IK.
For place, only the first motion (side shift, transit) is checked against the
microwave; from the line in on nothing is collision-checked. Any check that fails refuses with the reason.

  take_out with `"site": "fridge"`: the same take-out with the fridge's settings (fridge_take_home_joints,
             fridge_grasp_up, fridge_reach_in). The planner has no model of the fridge, shelves
             or open door, so an executing fridge take-out is refused unless fridge_accept_unmodeled_door is true.
             Direct goals only: the UI has no fridge grab.

UI actions (one press each, fixed settings, panels with Stop on the UI bridge: capability_ui.RunUI):
  pick_from_microwave              (microwave tap: microwave) take_out, executing (take_home_joints' view)
A recoverable refusal before the arm started (no "STOPPED" in front of it) offers the same action again; anything
after the arm started is shown with Done only. Stop cancels the run (the motion in flight stops) and says what the
hand was left holding.

    ros2 launch microwave_grab microwave_grab.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_grab ACTION=place PARAMS='{"execute": false}'
"""

import contextlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import atan2
from pathlib import Path

import numpy as np
import rammp_arm
from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_engine.arm import HOLD_LEVEL
from capability_engine.base import ODOM_TOPIC, BaseError
from capability_engine.driver_state import ArmError
from capability_engine.driver_state import Refused as ArmRefused
from capability_ui import PROMPT_TIMEOUT_S, STOP, STOPPED_MESSAGE, RunUI, cancel_own_run
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

from . import (
    collision_world,
    dock_guide,
    dock_zone,
    manual_pick,
    microwave_detection,
    place_motion,
    rim_detection,
    take_out,
    ui_text,
)

# the fridge take-out's own settings: take_out's setting <- this node's parameter
FRIDGE_TAKE = {
    "take_home_joints": "fridge_take_home_joints",
    "grasp_up": "fridge_grasp_up",
    "reach_in": "fridge_reach_in",
}
SITES = ("microwave", "fridge")
FRIDGE_DOOR_GAP = (
    "the fridge take-out is not collision-checked against the fridge: cuRobo uses the robot's collision scene, "
    "which has no cabinet, shelves or open door, and the reach in, lift and back-out are "
    "not checked at all. Set fridge_accept_unmodeled_door:=true only for an attended run with a clear path"
)

GRIPPER_FULL_RAD = 0.8  # the 2F-85 knuckle's travel (the URDF's limit) = gripper position 1.0 (closed)
BRIM_RELEASE_GAP_M = 0.003
BRIM_RELEASE_STEP = 0.005
BRIM_RELEASE_TRACKING_TOL = 0.04
BRIM_RELEASE_SPEED = 0.15
CAVITY_OBSTACLES_FILE = "last_cavity_obstacles.json"  # in state_dir: the boxes _cavity_world sends the planner

# ROS parameter -> default.
PARAMS = {
    "allow_execute": False,
    "door_geometry_file": "/microwave_data/door.json",
    "planner_config": "/config/robot/curobo/planner.yaml",
    "door_open_angle_deg": 90.0,
    "door_alignment_m": 0.08,
    "door_alignment_deg": 10.0,
    "microwave_wall_m": 0.02,
    "microwave_panel_width_m": 0.127,
    "microwave_border_m": 0.0254,
    # take_out with the whole cavity in cuRobo's world (collision_world, "the whole cavity"): the floor, glass,
    # ceiling, walls and back, compensated for cuRobo's gripper spheres; false: the shell without floor and back
    "cavity_model": True,
    "dock_check": True,
    # outside the dock zone, the UI's floor box (dock_line_up.py) shows where to park while the person drives (the
    # joystick handed back for it), until the chair is in the zone and the person presses Take out
    "ui_line_up": True,
    "line_up_timeout_s": 300.0,  # ... the floor box gives up after this long (s), nothing moved
    # without the floor box (no UI, or ui_line_up off): the text guide for this long (s; 0: refuse with the advice)
    "dock_line_up_s": 20.0,
    "dock_back_up_m": 0.0,
    # ... the hand pitched this far nose-down (deg) for the reach in: with the fingers over and under the brim it lifts
    # the gripper's body off the glass (15 deg, grab_container's, leaves the hull 1 mm short of the 5 mm margin at the
    # holder's brim; 20 deg leaves 7.6 mm in the PyBullet check, twin run 2026-12-04)
    "cavity_pitch_deg": 20.0,
    # ... the tool this far (m) along the line in from the brim's front edge (negative: short of it): the holder's
    # wall is 23.5 mm inside the brim's edge, and the fingertips reach ~35 mm past the tool (twin: 0 put the lower
    # pad on the wall; -0.015 left 7.9 mm)
    "cavity_grasp_depth": -0.015,
    # ... the gripper closed to this (0 open .. 1 closed) before the reach in: 0.5 = knuckle 0.4 rad, fingertips
    # ~43 mm apart round the 3.8 mm brim
    "cavity_grip_open": 0.5,
    # ... the tool's height: "measured" (the brim's height the wrist camera measures, brim_yolo only, plus
    # cavity_brim_offset_m; the model's below when it isn't measured) or "model" (the model's, always)
    "cavity_brim_source": "measured",
    "cavity_brim_offset_m": 0.0,
    # ... the model's brim: this height over the fitted turntable glass, in metres (and the measured brim must be within
    # cavity_brim_tol of it)
    "cavity_brim_height_m": 0.059,
    # ... nominal vertical rise and relative pitch during the lift after close
    "cavity_lift": 0.024,
    "cavity_lift_pitch_deg": -14.0,
    # ... the hull at least this far (m) off the glass and the ceiling at the chosen tool height
    "cavity_margin": 0.005,
    # ... the measured brim (or, not measured, the detected container point) at most this far (m) from the model's
    "cavity_brim_tol": 0.04,
    # the wrist camera's glass (round the container) may move the cavity model this far from the scene camera's fit
    "cavity_glass_tol": 0.05,
    # the scene camera's calibration error in height: the fitted oven is moved up by this (m) before anything is
    # built on it (both collision models, the grasp height). gen_1_5, 2026-12-07: the fit put the oven about 2 cm
    # high (the gripper closed over the brim; the wrist camera read the brim 1.9 cm under the model's)
    "cavity_height_offset_m": 0.0,
    # ... the line in along the oven's axis ("oven") or the hand's heading at take_home_joints ("home")
    "cavity_heading": "oven",
    # ... pre-validate in-cavity local legs from local pre-grasp IK before calling cuRobo, then warm-start cuRobo with
    # a continuous joint seed (seed_traj) and preferred_joints (reused from fridge_peering_mode)
    "cavity_seed_approach": True,
    # ... circular-brim approach yaw offsets (deg) around the oven axis; 0 is tried first, then +yaw (away from the
    # left-hinged open door) before -yaw, only if 0 fails or passes near the wrist singularity
    "cavity_yaw_offsets_deg": [0.0, 10.0, 15.0, -10.0, -15.0],
    # ... minimum |J6| (deg) preferred along insertion/lift/withdrawal to avoid wrist-singularity whips
    "cavity_min_wrist_deg": take_out.MIN_WRIST_DEG,
    # the per-run bag (runs/); off for demos: no recording on the robot's disk
    "record_bag": False,
    "bag_frame_hz": 1.0,
    "bag_state_hz": 25.0,
    # a run's bag stops taking camera sets and overlays at this size (MB); state, TF and logs still go in
    "bag_max_mb": 500.0,
    # flange face to the closed fingertips (m)
    "flange_to_tip": place_motion.FLANGE_TO_TIP,
    # contact: vz (m/s, + up) back up to this after moving down; 0.0 came 4.5 s late on the flatbot
    "vz_stop": -0.01,
    # the hold after contact, this far (m) below the contact point, while the gripper opens
    "hold_press": 0.003,
    # held in impedance at the start of the lowering this long (s); must end still
    "settle_s": 0.2,
    # contact more than this (m) above where the box's bottom meets the glass = not the glass
    "early_stop": 0.03,
    # joint impedance for the settle, lowering, hold, gripper opening and release tilt (one set: the stiffness never
    # changes mid-place). Default: the driver's documented starting point (rammp_arm.IMPEDANCE)
    "impedance_kq": list(rammp_arm.IMPEDANCE["kq"]),
    "impedance_zeta": rammp_arm.IMPEDANCE["zeta"],
    "impedance_torque_limit": list(rammp_arm.IMPEDANCE["torque_limit"]),
    # the hand's speed where the glass should be (m/s): what the contact test was tuned at
    "lower_speed": 0.12,
    # the plans (plans/, last_plan.json) and the descent recordings (descents/)
    "state_dir": "/config/microwave_grab",
    # write the diagnostic files to state_dir: plans/, last_plan.json, descents/, last_microwave_scene.json,
    # last_dock.json, last_cavity_obstacles.json, last_clearance*.json. Off: only the files an action reads back
    # (plans/first_insertion_latest.json) and the diagnostic actions' own outputs are written
    "debug_files": False,
    # locate: the scene camera's depth and intrinsics (the 3D detections are not used)
    "depth_topic": "/scene_camera/depth/image_rect_raw",
    "camera_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_3d",
    # detect continuously until most of `frames` consecutive detected frames lie within agree_m / agree_deg of
    # their median (at most timeout_s); the others are dropped and the median of the rest is used
    "frames": 3,
    "timeout_s": 20.0,
    "agree_m": 0.01,
    "agree_deg": 2.0,
    # SAM3's prompt for the whole oven (its outside, for the obstacles)
    "microwave_prompt": "microwave",
    # the tool this far (m) over the turntable glass at the end of the line in (the box's bottom
    # place_motion.BOX_ABOVE lower), then lowered from there
    "above": 0.055,
    # the container's spot this far (m) back from the turntable's middle toward the opening, along the oven's axis
    "closer": 0.02,
    # the hand's heading off the oven's axis (deg, + = left), tried in this order; the first that passes wins
    "heading_offsets_deg": [0.0],
    # before the transit, the hand moved this far (cm) level to its left (- = right), tried in this order
    # (each with every heading); the first that passes wins
    "side_shifts_cm": [3.0, -3.0, 6.0, -6.0, 9.0, -9.0],
    # the side shift and the transit: every arm and gripper link at least this far (m) from the microwave box
    "clear_min": 0.01,
    "take_clear_min": 0.005,  # local grab path clearance, metres
    # a UI press's take-out shows the wrist camera with the container's outline and the planned grasp (grasp_view.py)
    "grasp_view": True,
    # the hand's tilt vs the start, anywhere on the transit and the lines (deg)
    "tilt_max_deg": 2.0,
    # the hand's peak speed (m/s; position control, min-jerk: about half of it on average) on the approach
    # (side shift + transit + line in, one motion) and the back-out
    "insert_speed": 0.16,
    "take_approach_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
    "take_exit_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
    "take_pullback_m": 0.05,
    # Measured stationary pose with successful wrist-camera container detection, 2026-11-18.
    "take_home_joints": [
        0.5830700922169674,
        -0.746675268515478,
        -1.6893474753519921,
        -2.0094160288537477,
        -1.0276813740962787,
        -1.7364811655886498,
        -3.0368779584762042,
    ],
    # take_out with site "fridge" (direct goals only; no UI button): its viewing pose, arm_joint_1..7 in radians.
    # Default: the fridge capability's start pose (fridge/constants.py START_JOINTS_DEG, its start_joints_deg,
    # 11-12), the only recorded fridge-facing pose; NOT yet tried as a take-out viewing pose
    "fridge_take_home_joints": [
        1.7983872612549572,
        -0.5358160803622591,
        -2.9606020101579813,
        -2.1476276445790226,
        1.7739526517270365,
        1.9205603088945604,
        0.04363323129985824,
    ],
    # ... its grasp height over the detected point and line-in length (m): the microwave's values, untuned here
    "fridge_grasp_up": 0.035,
    "fridge_reach_in": 0.30,
    # ... an executing fridge take-out is refused unless this is true: nothing it plans or runs knows the fridge, its
    # shelves or its open door (FRIDGE_DOOR_GAP). Attended runs only
    "fridge_accept_unmodeled_door": False,
    # take_out: container detection on the wrist camera (colour, aligned depth, camera_info)
    "wrist_topics": [
        "/wrist_camera/color/image_raw",
        "/wrist_camera/depth/image_rect_raw",
        "/wrist_camera/color/camera_info",
    ],
    # the wrist's container detector: always the brim model (brim_yolo), whose mask also measures the brim's height.
    # "sam3" is no longer used: on 12-10 SAM3 found no container on the wrist view in any of 53 frames, and its
    # whole-container mask gives no brim height. A deployment that still says sam3 gets the brim model and a warning.
    "container_detector": "brim_yolo",
    "brim_model_path": "",  # empty: the weights installed in the package share directory
    # brim_yolo runs the TensorRT engine built from those weights into this directory (brim_engine.py:
    # built by the node the first time it starts on a robot, torch meanwhile), else the weights on torch; empty: torch
    "brim_engine_dir": "/config/microwave_grab/engines",
    # SAM3 prompt: the whole container with its sleeve
    "container_prompt": "food container together with its blue sleeve",
    "sam3_threshold": 0.5,
    # Agreement of consecutive masks from the selected detector.
    "rim_frames": 3,
    "rim_mask_iou": 0.85,
    "rim_timeout_s": 20.0,  # 3 agreeing frames take < 1 s on the GPU (0.13 s per frame); the CPU takes ~3 s each
    # the grasp: the tool frame this far (m) past the detected container point along the hand's heading (0: on it)
    "grasp_depth": 0.0,
    # ... and this far (m) above it: the tool's height for the pinch over the detected rim point (2026-11-03: the hand
    # placed by hand at the right height, tool z 0.332, over the rim the wrist camera found at z 0.302; +0.5 cm
    # after the first runs)
    "grasp_up": 0.035,
    # pre-grasp stand-off in metres: the longest tried with a fitted cavity
    "reach_in": 0.30,
    # the gripper's opening for the reach in (0 = fully open .. 1 closed)
    "grip_open": 0.0,
    # Manual Pick From Microwave (manual_pick.py): the driver lines the open hand up with the brim.
    # Its ready pose (rad):
    # the open hand out in front of the chair at the brim's height, as set on gen_1_5 on 2026-12-10 (tool at
    # 0.83, -0.19, 0.33 m in arm_mount)
    "manual_pick_joints": [0.1624, 0.2947, -2.7847, -1.4292, -2.5210, -0.6276, 2.4066],
    "manual_pick_speed_scale": 0.3,  # cuRobo's move there (position control)
    "manual_pick_lift_m": 0.024,  # up after the close: the container off the turntable (the cavity take-out's rise)
    # ... turning the hand this much about its level left axis on the way (-: nose-up, raising the container's far
    # side), as the cavity take-out's lift (cavity_lift_pitch_deg in the deployed yaml)
    "manual_pick_lift_pitch_deg": -22.0,
    # before the reach (back_up.py): the scene camera locates the opening once, then odometry alone; with the chair
    # too close, a top-down floor box on the UI until it has backed up. The opening's centre must be this far in front
    # of the pick pose's tool (m): the fingers past the tool, the opening's recess behind the front, and a margin
    "manual_pick_back_up": True,
    "manual_pick_clear_m": 0.12,
    "manual_pick_back_up_timeout_s": 300.0,
    # Stow waits until the opening's centre is this far in front of the pick pose's tool (m): manual_pick_clear_m's
    # empty hand plus the tupperware held ahead of it (its ~18 cm length). Not measured on the robot yet
    "manual_pick_stow_clear_m": 0.30,
    # the last this far (m) of the line in, in joint impedance (a short stop to switch); position control before it, and
    # from the gripper's close on
    "impedance_in": 0.10,
    # take_out's joint impedance: the driver's cap (kq <= 400) on every joint; the place's (impedance_*, kq 80/30)
    # let the arm sag under its own weight (2026-11-03). The torque limits are the place's (impedance_torque_limit)
    "take_impedance_kq": [400.0] * 7,
    "take_impedance_zeta": 0.7,
    # the hand's peak speed (m/s) on that impedance part of the line in: half the approach's insert_speed
    "impedance_speed": 0.08,
    # after closing: straight up this far (m), then the place's level retract
    "take_lift": 0.02,
    "take_lift_speed": take_out.LIFT_SPEED,  # m/s peak, that raise
}
EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
PLACE = EXECUTE
TAKE_OUT = {
    "type": "object",
    "properties": {
        "execute": {"type": "boolean", "default": False},
        "stop_after_first_insertion": {"type": "boolean", "default": False},
        "height_offset_m": {"type": "number", "default": -0.020},
        "straight_insertion": {
            "type": "boolean",
            "description": "Use local straight insertion. Default with a cavity.",
        },
        "use_saved_scene": {"type": "boolean", "default": False},
        "motion_speed_scale": {"type": "number", "minimum": 0.01, "maximum": 1.0},
        # where from: the microwave's settings, or the fridge's (FRIDGE_TAKE)
        "site": {"type": "string", "enum": list(SITES), "default": "microwave"},
    },
}

# The grab is offered on the microwave (the scene segmenter's class, as the microwave and button_press capabilities):
# the oven is always in the scene camera's view, the tupperware inside it is not
MICROWAVE_CLASSES = ["microwave"]

# The UI's buttons (the orchestrator labels them with the id): what each runs, with fixed params, and on which tapped
# class it is offered. The grab is offered on the microwave and runs take_out from take_home_joints (wherever
# that viewing pose looks); the fridge site stays a direct take_out goal, not a button.
BRIM_DETECTOR = "brim_yolo"  # the wrist's container detector, whatever container_detector says (PARAMS)

UI_ACTIONS = {
    "pick_from_microwave": ("take_out", "Grab", {"execute": True}, MICROWAVE_CLASSES),
    # the driver lines the open hand up with the brim (manual_pick.py): pick_ready, then pick_close
    "manual_pick_from_microwave": ("pick_close", "Manual Grab", {"execute": True}, MICROWAVE_CLASSES),
}
UI_TITLE = {
    "pick_from_microwave": "Microwave",
    "manual_pick_from_microwave": "Manual Pick",
}
UI_MOVING = {
    "pick_from_microwave": "Moving arm…",
    "pick_ready": "Moving arm…",
    "manual_pick_from_microwave": "Grabbing…",
    "pick_stow": "Stowing…",
}
UI_DONE = {
    "pick_from_microwave": "Holding the tupperware.",
    "manual_pick_from_microwave": "Holding the tupperware, stowed for the table.",
}
UI_NOT_STOWED = "Holding the tupperware where it is: no way to stow it was found."
UI_RETRY = {"pick_from_microwave": "Try Again", "manual_pick_from_microwave": "Try Again"}
# the manual pick's two questions: the path out in front, then the line-up
CLEAR = {"button_id": "clear", "label": "Path is clear"}
UI_ASK_CLEAR = "The arm will reach out in front of the chair with the gripper open. Is the path clear?"
GRAB_NOW = {"button_id": "grab", "label": "Grab"}
UI_ASK_LINE_UP = (
    "Drive the chair until the tupperware's rim is between the open fingers, and stop. Then tap Grab: the gripper "
    "closes and lifts it 2 cm."
)
UI_OPEN_FRONT = "The arm is out in front of the chair, the gripper open."
STOW = {"button_id": "stow", "label": "Stow"}
UI_ASK_STOW = (
    "Holding the tupperware. Drive straight back, slowly, until it is out of the microwave. Then tap Stow: the arm "
    "brings it in for the table."
)
UI_STILL_IN = "The tupperware may still be in the microwave: back out about {cm} cm more, then tap Stow."
UI_HOLDING_OUT = "The arm is out in front of the chair, holding the tupperware."
UI_LOOKING = "Looking at the microwave. Keep the chair still."
UI_UNSEEN = "The arm couldn't see the microwave: make sure the chair is far enough back for the arm to reach out."
BEAT_S = 20.0  # ctx.progress while waiting on the user: the orchestrator cancels a run silent for 120 s
# error codes a UI action offers again (when not "STOPPED ..."): checks that refused before the arm started
UI_RETRYABLE = ("refused", "home_failed", "recording")


def _site_words(text, site):
    """take_out's messages name the oven; on the fridge they name the fridge; for the UI's one grab (site "any",
    wherever the tupperware is) they name no place."""
    if site == "fridge":
        return text.replace("microwave", "fridge").replace("the oven", "the fridge").replace("oven", "fridge")
    if site == "any":
        for place in ("in the oven", "in the microwave"):
            text = text.replace(place, "at the tupperware")
        for place in ("the oven", "the microwave"):
            text = text.replace(place, "the tupperware's spot")
    return text


def _hand_note(action_id, phase, site="microwave"):
    """What the hand holds after a stop or failure in `phase` (the last ctx.progress phase of the run)."""
    if action_id in ("pick_ready", "pick_close", "pick_stow"):  # the manual pick (manual_pick.py)
        notes = {
            "reach": "The open hand is on its way out in front of the chair; nothing is held.",
            "close": "The gripper was closing on the tupperware: it may be holding it.",
            "lift": "The hand is holding the tupperware in the microwave.",
            "return": "The hand is holding the tupperware, on its way to stow it.",
        }
        # pick_stow runs holding it: a stop before its "return" phase leaves the hand holding it where it was
        held = "The hand is holding the tupperware." if action_id == "pick_stow" else "Nothing has been grasped."
        return notes.get(phase, held)
    where = "fridge" if site == "fridge" else "microwave"
    if action_id == "take_out" and site == "any":  # the UI's one grab: wherever the tupperware is
        notes = {
            "reach": "The open hand is at the tupperware; nothing is held.",
            "close": "The gripper was closing on the tupperware: it may be holding it.",
            "lift": "The hand is holding the tupperware where it stood.",
            "retract": "The hand is holding the tupperware, part way back from where it stood.",
            "return": "The hand is holding the tupperware, on its way home.",
        }
        return notes.get(phase, "Nothing has been grasped.")
    if action_id == "take_out":
        notes = {
            "reach": f"The open hand is in the {where}; nothing is held.",
            "close": f"The gripper was closing on the container in the {where}: it may be holding it.",
            "lift": f"The hand is holding the container in the {where}.",
            "retract": f"The hand is holding the container, part way out of the {where}.",
            "return": f"The hand is holding the container, out of the {where}, on its way home.",
        }
        return notes.get(phase, "Nothing has been grasped.")
    notes = {
        "approach": "The hand is holding the container, at or in the microwave's opening.",
        "lower": "The hand is holding the container in the microwave.",
        "open": "The container is on the turntable; the gripper may be open, still in the microwave.",
        "tilt": "The gripper is open in the microwave; the container is on the turntable.",
        "back-out": "The container is in the microwave; the open hand is part way out.",
    }
    return notes.get(phase, "The hand is still holding the container.")


@contextmanager
def _started(what, inside_dock=False):
    """Around the part of an action that runs the arm: any refusal from it reads "STOPPED ..." (the arm may have
    moved, so a UI action never offers it again), whatever its own wording (e.g. a check after the approach)."""
    try:
        yield
    except place_motion.Refused as e:
        if str(e).startswith("STOPPED"):
            raise
        detail = (
            f"The chair is in the zone; the planner refused: {e}"
            if inside_dock and "cuRobo refused:" in str(e)
            else str(e)
        )
        raise place_motion.Refused(f"STOPPED during the {what}: {detail}") from e


def _goal_camera(node, key, make):
    """The camera `make()` builds, built once per UI goal. A UI goal (_ui_goal) retries a refused attempt
    inside one action, and a camera's subscriptions, TF buffer and SAM3 client live until that action ends:
    a camera made per attempt left every earlier attempt's still receiving raw images. Under a UI goal each
    attempt gets the goal's one camera for `key` (its class and arguments); a direct action, with no retries,
    builds its own as before. A camera that could not be built is not kept."""
    cameras = getattr(node, "_goal_cameras", None)
    if cameras is None:
        return make()
    if key not in cameras:
        cameras[key] = make()
    return cameras[key]


class _PhaseCtx:
    """The action's ctx, remembering the last progress phase (to say what the hand holds after a stop)."""

    def __init__(self, ctx):
        self._ctx = ctx
        self.phase = ""
        self.dock_ui = None
        self.dock_press = None
        self.run_ui = None  # the UI press's RunUI: the take-out's grasp view draws on its overlay

    def poll_ui_event(self):
        event = self._ctx.poll_ui_event()
        if event and event.get("type") == "button" and event.get("button_id") == dock_guide.CONFIRM:
            self.dock_press = time.monotonic()
            return None
        return event

    def progress(self, phase, *args, **kwargs):
        self.phase = phase
        return self._ctx.progress(phase, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def _json_default(o):
    if isinstance(o, np.ndarray | np.generic):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


class Capability(CapabilityEngine):
    display_name = "Grab from microwave"
    # A microwave tap offers pick_from_microwave; placement has no UI action in this engine.
    perception_classes = list(MICROWAVE_CLASSES)
    # the base: only to hand the joystick the chair while the floor box guides it (request_mode("manual"))
    required_resources = ["arm", "gripper", "base"]
    actions = [
        Action("place", "Place the held container in the open microwave", params_schema=PLACE),
        Action(
            "compare_alignment", "Compare wrist and scene microwave alignment without motion", params_schema=EXECUTE
        ),
        Action("diagnose_grasp", "Diagnose saved grasp without moving", params_schema=EXECUTE),
        Action("finish_grasp", "Close, lift 2 cm, and retract from saved grasp", params_schema=EXECUTE),
        Action("move_to_grasp", "Continue to saved grasp point, leaving gripper open", params_schema=EXECUTE),
        Action(
            "release_and_back_out",
            "Back out of the microwave after a stopped grasp or insertion",
            params_schema=EXECUTE,
        ),
        Action("take_out", "Take the container out of the open microwave (or the fridge)", params_schema=TAKE_OUT),
        Action("pick_ready", "Open the gripper and reach out to the manual pick pose", params_schema=EXECUTE),
        Action("pick_close", "At the manual pick pose: close on the brim and lift it", params_schema=EXECUTE),
        Action("pick_stow", "Holding it out of the microwave: the level carry to near home", params_schema=EXECUTE),
        *(
            Action(ui_id, label, perception_classes=list(classes))
            for ui_id, (_, label, _, classes) in UI_ACTIONS.items()
        ),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("microwave_grab", **node_kwargs)
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import Image

        # Advertise debug images while idle; retain the last result for Foxglove.
        self.sam3_overlay = self.create_publisher(
            Image, rim_detection.OVERLAY_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        for axis, zone in zip(dock_zone.AXES, dock_zone.ZONE, strict=True):
            name = f"dock_{axis}"
            # The zone is the capability's own (dock_zone.ZONE, where the take-out plans). A deployment that still
            # sets these keys is told they are ignored.
            given = self.declare_parameter(name, Parameter.Type.DOUBLE_ARRAY).value
            if given is not None and [float(v) for v in given] != list(zone):
                self.get_logger().warning(f"{name} {list(given)} is ignored: the take-out's dock zone is {list(zone)}")
            self.cfg[name] = list(zone)
        self.cfg["take_home_dock_m"] = self.declare_parameter("take_home_dock_m", Parameter.Type.DOUBLE_ARRAY).value
        # where the microwave take-out carries the container to (rad, the driver's home preset); unset: it stays
        # where the withdrawal ends
        self.cfg["take_return_joints"] = self.declare_parameter("take_return_joints", Parameter.Type.DOUBLE_ARRAY).value
        self.cfg["gains"] = {
            "kq": [float(v) for v in self.cfg["impedance_kq"]],
            "zeta": float(self.cfg["impedance_zeta"]),
            "torque_limit": [float(v) for v in self.cfg["impedance_torque_limit"]],
        }
        self.cfg["take_gains"] = {
            "kq": [float(v) for v in self.cfg["take_impedance_kq"]],
            "zeta": float(self.cfg["take_impedance_zeta"]),
            "torque_limit": [float(v) for v in self.cfg["impedance_torque_limit"]],
        }
        self.state_dir = Path(self.cfg["state_dir"])
        self._stopped_grasp = None
        self._take_reach = None  # the cavity stand-off of the last take-out planned: tried first the next time
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )
        if self.cfg["container_detector"] != BRIM_DETECTOR:
            self.get_logger().warning(
                f"container_detector {self.cfg['container_detector']!r} is ignored: the take-out uses the brim model "
                f"({BRIM_DETECTOR}; SAM3 saw no container on the wrist view and gives no brim height)"
            )
        if not self.mock:
            threading.Thread(target=self._warm_brim_model, daemon=True).start()

    def _warm_brim_model(self):
        log = self.get_logger()
        try:
            rim_detection.start_brim_model(self.cfg["brim_model_path"], self.cfg["brim_engine_dir"], log.info)
        except Exception as error:  # noqa: BLE001 -- the take-out loads it itself and says why it cannot
            log.warning(f"brim YOLO not loaded at start: {type(error).__name__}: {error}")

    def execute(self, action_id, params, ctx):
        if action_id in UI_ACTIONS:
            return self._ui_goal(action_id, ctx)
        if not self.cfg["record_bag"]:
            return self._execute_behavior(action_id, params, ctx)
        # Lazy imports keep the pure planning helpers usable without ROS bag tools.
        try:
            from .bag import RecordingError, RunBag
        except ImportError as exc:
            raise EngineError("recording", f"rosbag dependencies unavailable: {exc}", recoverable=True) from exc
        c = self.cfg
        take = action_id == "take_out"
        scene = (microwave_detection.SAM3_IMAGE_TOPIC, c["camera_info_topic"], c["depth_topic"])
        camera = (c["wrist_topics"][0], c["wrist_topics"][2], c["wrist_topics"][1]) if take else scene
        try:
            recorder = RunBag(
                self,
                self.state_dir,
                action_id,
                params,
                json.loads(json.dumps(c, default=_json_default)),
                camera,
                frame_hz=c["bag_frame_hz"],
                state_hz=c["bag_state_hz"],
                # take_out: the scene camera too (the cavity fit), and every wrist frame SAM3 segmented (its overlay)
                cameras=[scene] if take else [],
                sam3_overlay=rim_detection.OVERLAY_TOPIC if take else None,
                max_mb=c["bag_max_mb"],
            )
        except RecordingError as exc:
            raise EngineError("recording", str(exc), recoverable=True) from exc
        self._run = recorder
        try:
            with recorder:
                self.get_logger().info(f"run bag: {recorder.path}")
                if take:
                    recorder.copy_file(c["door_geometry_file"], "inputs/door.json")
                recorder.copy_dir(Path(c["planner_config"]).parent, "inputs/curobo")
                result = self._execute_behavior(action_id, params, ctx)
                recorder.result = json.loads(json.dumps(result, default=_json_default))
        finally:
            self._run = None
        return {**result, "bag_path": str(recorder.path), "recording_errors": recorder.recording_errors}

    def _run_save(self, name, data):
        """Recording hook: `data` (a detection, the cavity grasp, ...) into the running action's record, if any."""
        run = getattr(self, "_run", None)
        if run is not None:
            run.save(name, data)

    def _ui_goal(self, ui_id, ctx):
        """_ui_run with one set of cameras for all its attempts (_goal_camera), dropped as the goal ends."""
        self._goal_cameras = {}
        try:
            return self._ui_run(ui_id, ctx)
        finally:
            self._goal_cameras = None
            self._pick_clear = None  # the manual pick's microwave in odom (its tf buffer): this goal's only

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole action (UI_ACTIONS) with its fixed params, under capability_ui.RunUI: a progress
        panel with Stop while it runs (Stop cancels this run: the motion in flight stops), then Done, failed or
        Stopped (saying what the hand holds). A recoverable refusal before the arm started (UI_RETRYABLE, not
        "STOPPED ...") shows its reason and offers the action again, waiting for an explicit tap; anything after the
        arm started is shown with Done only, never retried. Every final notice is shown and waited on (bounded) before
        this returns or raises."""
        action_id, _, params, _ = UI_ACTIONS[ui_id]
        # the UI's grab is one action wherever the tupperware is: its notes name no place ("any"); place names the oven
        site = params.get("site", "any" if action_id == "take_out" else "microwave")
        title = UI_TITLE[ui_id]
        run_ctx = _PhaseCtx(ctx)
        ui = RunUI(run_ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        if not self.mock and not self.cfg["allow_execute"]:
            message = f"{title} is disabled: launch with allow_execute:=true for an attended run."
            ui.refuse(ui_text.disabled(title))
            raise EngineError("execution_disabled", message, recoverable=True)
        if site == "fridge" and not self.mock and not self.cfg["fridge_accept_unmodeled_door"]:
            message = f"{title} is disabled: {FRIDGE_DOOR_GAP}."
            ui.refuse(ui_text.fridge_unmodeled(title))
            raise EngineError("fridge_door_unmodeled", message, recoverable=True)
        if ui_id == "manual_pick_from_microwave":
            return self._manual_pick_ui(ui, ctx, ui_id)
        while True:
            ctx.checkpoint()
            run_ctx.phase, run_ctx.dock_press = "", None
            ui_attached = getattr(self, "orchestrated", True)
            live_dock = not self.mock and site != "fridge" and self._live_dock(ui_attached)
            run_ctx.dock_ui = ui if live_dock and ui_attached else None
            run_ctx.run_ui = ui
            try:
                result = ui.motion(
                    dock_guide.LOOKING if live_dock else UI_MOVING[ui_id],
                    lambda run_ctx=run_ctx: self.execute(action_id, dict(params), run_ctx),
                    stopped_note=lambda run_ctx=run_ctx: _hand_note(action_id, run_ctx.phase, site),
                )
            except EngineError as error:
                self.get_logger().error(f"{ui_id}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                message = _site_words(str(error), site)
                hand = _hand_note(action_id, run_ctx.phase, site)
                if error.recoverable and error.error_code in UI_RETRYABLE and not message.startswith("STOPPED"):
                    if ui.retry(ui_text.retry(str(error), site), UI_RETRY[ui_id], title=f"{title}: not done"):
                        continue
                    raise  # no UI session, no answer in time
                ui.error(ui_text.failure(str(error), site, hand))
                raise
            except Exception as error:  # Cancelled, an arm error (e-stop, control taken), a bug
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(error, _hand_note(action_id, run_ctx.phase, site)))
                raise
            ui.done(UI_DONE[ui_id], mock=bool(result.get("mock")))
            return result

    def _manual_pick_ui(self, ui, ctx, ui_id):
        """Manual Pick From Microwave: "Path is clear?", pick_ready, "line up, then tap Grab", pick_close, Done."""
        title = UI_TITLE[ui_id]
        checked = self._pick_back_up(ui, ctx)  # None: not checked; True: the person tapped Reach out on the floor box
        if checked is not True:
            ask = UI_ASK_CLEAR if checked is False else f"{UI_UNSEEN} {UI_ASK_CLEAR}"
            self._ask(ui, ctx, ask, CLEAR, "Nothing moved.")
        self._ui_step(ui, ctx, ui_id, "pick_ready", UI_MOVING["pick_ready"])
        try:
            with self._wrist_feed(ui, ctx):  # the driver lines the fingers up on the wrist camera
                self._ask(ui, ctx, UI_ASK_LINE_UP, GRAB_NOW, UI_OPEN_FRONT)
        except Cancelled:
            if ui.user_stopped:  # RunUI's Stop shows nothing here: say where the arm is
                ui.notice(f"{STOPPED_MESSAGE} {UI_OPEN_FRONT}", title=f"{title}: stopped", style="warning")
            raise
        result = self._ui_step(ui, ctx, ui_id, "pick_close", UI_MOVING[ui_id])
        ask = UI_ASK_STOW
        while True:  # the driver backs out, then Stow; with the microwave in odom, not while the hand may be in it
            try:
                self._ask(ui, ctx, ask, STOW, UI_HOLDING_OUT, pct=0.8)  # after the lift's 0.7: not backwards
            except Cancelled:
                if ui.user_stopped:
                    ui.notice(f"{STOPPED_MESSAGE} {UI_HOLDING_OUT}", title=f"{title}: stopped", style="warning")
                raise
            short = self._stow_short()
            if short is None or short <= 0:
                break
            ask = UI_STILL_IN.format(cm=max(1, round(short * 100)))
        stowed = self._ui_step(ui, ctx, ui_id, "pick_stow", UI_MOVING["pick_stow"])
        done = UI_DONE[ui_id] if stowed.get("stowed", True) else UI_NOT_STOWED
        ui.done(done, mock=bool(result.get("mock")))
        return {**result, "stowed": stowed.get("stowed")}

    def _stow_short(self):
        """How much further back the chair must go before the stow (m; <= 0: clear), from the microwave the back-up
        check fixed in odom; None when it wasn't (not seen, no odom: the driver judges)."""
        pick = getattr(self, "_pick_clear", None)
        if pick is None:
            return None
        clearance, odom = pick
        chair = odom()
        return None if chair is None else float(self.cfg["manual_pick_stow_clear_m"]) - clearance.clear(chair)

    def _wrist_feed(self, ui, ctx):
        """pick_view.wrist_feed on the wrist camera; nothing without ramms_ui_tools (or in the mock)."""
        log = self.get_logger().info
        if self.mock:
            return contextlib.nullcontext()
        try:
            from . import pick_view  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"wrist feed: not shown ({error!r})")
            return contextlib.nullcontext()
        return pick_view.wrist_feed(self, ctx, ui, self.cfg["wrist_topics"][0], log)

    def _pick_back_up(self, ui, ctx):
        """Before the reach (back_up.py): None when the microwave wasn't seen (or the check is off), False when the
        chair is already clear, True once the person tapped Reach out on the floor box. Nothing moves; a timeout is a
        recoverable refusal, Stop a cancel."""
        c, log = self.cfg, self.get_logger().info
        self._pick_clear = None  # (Clearance, odom) for the stow's check, once the microwave is fixed in odom
        if self.mock or not c.get("manual_pick_back_up", True):
            return False
        try:
            from . import back_up  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"back up: no floor box ({error!r})")
            return None
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])

        def look():
            camera = _goal_camera(
                self, ("scene", *topics), lambda: microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
            )
            loc = microwave_detection.locate(
                self,
                rammp_arm.FRAME,
                topics,
                int(c["frames"]),
                c["timeout_s"],
                c["agree_m"],
                c["agree_deg"],
                log,
                camera=camera,
                checkpoint=ctx.checkpoint,
            )
            return camera, loc

        try:
            camera, loc = ui.motion(UI_LOOKING, look)
        except microwave_detection.NotLocated as error:
            log(f"back up: the microwave not located ({error}) -- the driver checks the distance")
            return None
        tf, odom = back_up.tf_fns(camera._tf)
        T_odom_arm, T_base_arm = tf("odom", rammp_arm.FRAME), tf("base_link", rammp_arm.FRAME)
        if T_odom_arm is None or T_base_arm is None:
            log("back up: no odom or base_link TF -- the driver checks the distance")
            return None
        try:
            tool = place_motion.Model(c["flange_to_tip"]).fk(manual_pick.ready_joints(c))[:3, 3]
        except place_motion.Refused as error:  # pick_ready refuses it with its reason
            log(f"back up: {error}")
            return None
        clearance = back_up.Clearance(loc["fit"], T_odom_arm, T_base_arm, tool, c["manual_pick_clear_m"])
        self._pick_clear = (clearance, odom)
        chair = odom() or clearance.chair_at_fit
        short = clearance.short(chair)
        log(
            f"back up: the opening {clearance.clear(chair) * 100:.0f} cm in front of the pick pose's tool (needs "
            f"{c['manual_pick_clear_m'] * 100:.0f}): {'clear' if short <= 0 else f'{short * 100:.0f} cm to back up'}"
        )
        if short <= 0:
            return False
        self._drive_by_hand(log)
        try:
            back_up.run(
                self,
                ctx,
                ui,
                tf,
                odom,
                clearance,
                c,
                microwave_detection.SAM3_IMAGE_TOPIC,
                c["manual_pick_back_up_timeout_s"],
                log,
            )
        except back_up.NoUI as error:
            raise EngineError("no_ui", f"{error} -- nothing moved", recoverable=True) from None
        except TimeoutError as error:
            ui.error(f"{error}. Nothing moved.")
            raise EngineError("refused", f"{error} -- nothing moved", recoverable=True) from None
        except Cancelled:
            if ui.user_stopped:
                ui.notice("Stopped. The arm did not move.", title=f"{ui.title}: stopped", style="warning")
            raise
        return True

    def _ui_step(self, ui, ctx, ui_id, action_id, moving):
        """`action_id` (execute) under ui's Stop panel; pick_ready offered again after a refusal before the arm
        started (pick_close's refusals, off the pose or its settings, would refuse the same again)."""
        title = UI_TITLE[ui_id]

        def run(run_ctx):
            result = self.execute(action_id, {"execute": True}, run_ctx)
            run_ctx.checkpoint()  # a Stop as the step ended (self.arm checks only until then) is a cancel
            return result

        while True:
            ctx.checkpoint()
            run_ctx = _PhaseCtx(ctx)
            try:
                return ui.motion(
                    moving,
                    lambda run_ctx=run_ctx: run(run_ctx),
                    stopped_note=lambda run_ctx=run_ctx: _hand_note(action_id, run_ctx.phase),
                )
            except EngineError as error:
                self.get_logger().error(f"{ui_id}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                hand = _hand_note(action_id, run_ctx.phase)
                retryable = error.recoverable and error.error_code in UI_RETRYABLE and action_id == "pick_ready"
                if retryable and not str(error).startswith("STOPPED"):
                    if ui.retry(ui_text.retry(str(error), "microwave"), UI_RETRY[ui_id], title=f"{title}: not done"):
                        continue
                    raise  # no UI session, no answer in time
                ui.error(ui_text.failure(str(error), "microwave", hand))
                raise
            except Exception as error:  # Cancelled, an arm error, a bug
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(error, _hand_note(action_id, run_ctx.phase)))
                raise

    def _ask(self, ui, ctx, message, button, left, pct=0.0):
        """`message` with `button` and Stop, until `button` is tapped. Stop cancels the action (RunUI raises); no UI,
        or no tap in PROMPT_TIMEOUT_S, fails it, saying what the arm was `left` like."""
        if not ui.send(message, [button, STOP]):
            raise EngineError("no_ui", f"Manual Pick From Microwave needs the touchscreen. {left}", recoverable=True)
        start = time.monotonic()
        while time.monotonic() - start < PROMPT_TIMEOUT_S:
            ctx.progress("wait", pct, f"waiting for {button['label']} on the UI", pausable=False)
            if ui._wait({button["button_id"]}, BEAT_S) == button["button_id"]:
                return
        ui.error(f"No {button['label']} tap in {PROMPT_TIMEOUT_S / 60:.0f} minutes. {left}")
        raise EngineError(
            "no_answer", f"no {button['label']} within {PROMPT_TIMEOUT_S:.0f} s. {left}", recoverable=True
        )

    # The touchscreen's buttons on a microwave tap: Manual Grab only. The autonomous Grab (pick_from_microwave,
    # take_out) stays a declared UI action -- callable directly (make action) and by its tests -- but isn't offered.
    ui_offered = ("manual_pick_from_microwave",)

    def availability(self, instance_id, world_state):
        """Offer Manual Grab on a microwave tap (ui_offered); Grab (pick_from_microwave), place, take_out: direct."""
        return [a for a in super().availability(instance_id, world_state) if a.action_id in self.ui_offered]

    def _execute_behavior(self, action_id, params, ctx):
        # only a JSON true executes: a hand-written "false" (a string) must stay a dry run
        execute = params.get("execute", False) is True and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            ctx.progress(action_id, 1.0, "mock: nothing planned or moved")
            return {"executed": False, "mock": True}
        log = self.get_logger().info
        site = params.get("site", "microwave") if action_id == "take_out" else "microwave"
        if site not in SITES:
            raise EngineError("bad_params", f"'site' must be one of {', '.join(SITES)}, not {site!r}", recoverable=True)
        try:
            if action_id == "release_and_back_out" and getattr(self, "_stopped_grasp", None) is None:
                raise place_motion.Refused(
                    "release and back out requires a cavity take-out stopped during insertion or before lift"
                )
            model = place_motion.Model(self.cfg["flange_to_tip"])
            if action_id == "release_and_back_out":
                return {**self._release_and_back_out(model, execute, ctx, log), "note": note}
            if action_id == "compare_alignment":
                return self._compare_alignment(ctx, log)
            if action_id == "diagnose_grasp":
                return self._diagnose_grasp(model, ctx, log)
            if action_id == "finish_grasp":
                return self._finish_grasp(model, execute, ctx, log)
            if action_id == "move_to_grasp":
                return self._move_to_grasp(model, execute, ctx, log)
            if action_id == "pick_ready":
                return {**manual_pick.pick_ready(self.arm, self.cfg, execute, ctx, log), "note": note}
            if action_id == "pick_close":
                return {**manual_pick.pick_close(self.arm, model, self.cfg, execute, ctx, log), "note": note}
            if action_id == "pick_stow":
                shape = self.cfg.get("take_return_joints")
                if shape is None:
                    log("stow: take_return_joints unset -- holding the container in place")
                    return {"executed": False, "stowed": False, "note": note}
                if not execute:
                    return {"executed": False, "stowed": None, "note": note or "dry run: nothing planned"}
                stowed = self._return_home(model, shape, self.cfg["take_exit_speed_scale"], ctx, log)
                return {"executed": True, "stowed": stowed, "note": note}
            if action_id == "take_out":
                if site == "microwave":
                    with self._grab_collision_world(
                        ctx, log, bool(params.get("use_saved_scene", False)), check_dock=True
                    ) as scene:
                        held = {
                            "checker": place_motion.Checker(
                                model, scene["metadata"]["obstacles"], within=place_motion.CHECK_WITHIN
                            )
                        }

                        def rebuild_checker(boxes):
                            old, held["checker"] = held["checker"], None
                            old.close()
                            held["checker"] = place_motion.Checker(model, boxes, within=place_motion.CHECK_WITHIN)

                        scene["rebuild_checker"] = rebuild_checker
                        try:

                            def report_clearance(record):
                                detail = held["checker"].closest_points(record["joints"], record["gripper_closed"])
                                record = {
                                    **record,
                                    "closest_points": detail,
                                    "obstacles": scene["metadata"]["obstacles"],
                                }
                                self._save("last_clearance.json", record)
                                if record["distance_mm"] < record["required_mm"]:
                                    self._save("last_clearance_refusal.json", record)
                                log_message = (
                                    f"{record['phase']}: minimum checked clearance "
                                    f"{record['distance_mm']:.3f} mm, required {record['required_mm']:.3f} mm "
                                    f"({record['pair']})"
                                    if record["pair"]
                                    else f"{record['phase']}: nothing within "
                                    f"{place_motion.CHECK_WITHIN * 1000:.0f} mm, required "
                                    f"{record['required_mm']:.3f} mm"
                                )
                                self.get_logger().info(log_message)

                            # the finger states every in-cavity path is checked with (the cavity model sets the
                            # reach in's opening and the closed hand)
                            scene.setdefault("fingers", (False, True))
                            bound = held["checker"].motion_bound()  # the model's: the same after a rebuild

                            def check_path(phase, qs, report=report_clearance, checkpoint=ctx.checkpoint):
                                # report, checkpoint: take_out's forked search collects the records and has no ctx
                                collision_world.check_local_path(
                                    held["checker"],
                                    qs,
                                    place_motion.dense,
                                    place_motion.LINE_STEP_DEG,
                                    self.cfg["take_clear_min"],
                                    checkpoint,
                                    phase,
                                    report,
                                    fingers=scene["fingers"],
                                    motion_bound=bound,  # skips the samples it proves clear
                                )

                            scene["check_path"], scene["report_clearance"] = check_path, report_clearance
                            return {
                                **self._take_out(
                                    model,
                                    execute,
                                    ctx,
                                    log,
                                    site,
                                    scene,
                                    params.get("stop_after_first_insertion", False),
                                    params.get("height_offset_m", -0.020),
                                    motion_params=params,
                                ),
                                "note": note,
                            }
                        finally:
                            if held["checker"] is not None:
                                held["checker"].close()
                return {
                    **self._take_out(
                        model,
                        execute,
                        ctx,
                        log,
                        site,
                        stop_after_first_insertion=params.get("stop_after_first_insertion", False),
                        height_offset_m=params.get("height_offset_m", -0.020),
                        motion_params=params,
                    ),
                    "note": note,
                }
            return {**self._place(model, execute, ctx, log), "note": note}
        except (
            place_motion.Refused,
            microwave_detection.NotLocated,
            rim_detection.NotDetected,
            collision_world.InvalidGeometry,
        ) as e:
            raise EngineError("refused", _site_words(str(e), site), recoverable=True) from e

    def _compare_alignment(self, ctx, log):
        import cv2

        c = self.cfg
        results, shots = {}, {}
        for name, color, depth, info in [
            ("scene", microwave_detection.SAM3_IMAGE_TOPIC, c["depth_topic"], c["camera_info_topic"]),
            ("wrist", c["wrist_topics"][0], c["wrist_topics"][1], c["wrist_topics"][2]),
        ]:
            ctx.checkpoint()
            ctx.progress("compare_" + name, 0.0)
            camera = microwave_detection.SceneCamera(self, rammp_arm.FRAME, (depth, info), sam3_image_topic=color)
            try:
                located = microwave_detection.locate(
                    self, rammp_arm.FRAME, (depth, info), 3, 30.0, c["agree_m"], c["agree_deg"], log, camera=camera
                )
            except microwave_detection.NotLocated as error:
                results[name] = {"success": False, "error": str(error)}
                continue
            shot = located["scene"]
            shots[name] = shot
            estimate = {key: value for key, value in located.items() if key not in ("scene", "body")}
            results[name] = {
                "success": True,
                "estimate": estimate,
                "yaw_deg": float(np.degrees(np.arctan2(located["insertion_axis"][1], located["insertion_axis"][0]))),
                "world_T_cam": shot["world_T_cam"].tolist(),
                "stamp": shot["stamp"],
                "image_topic": color,
            }
            directory = self.state_dir / "camera_alignment"
            directory.mkdir(exist_ok=True)
            np.savez_compressed(
                directory / f"{name}.npz",
                depth_m=shot["depth_m"],
                K=shot["K"],
                world_T_cam=shot["world_T_cam"],
                mask=shot["mask"],
            )
        result = {"executed": False, "frame": rammp_arm.FRAME, "cameras": results}
        if all(results.get(name, {}).get("success") for name in ("scene", "wrist")):
            a, b = results["scene"], results["wrist"]
            diff = (a["yaw_deg"] - b["yaw_deg"] + 180) % 360 - 180
            corners_a = np.asarray(a["estimate"]["fit"]["opening_corners"])
            corners_b = np.asarray(b["estimate"]["fit"]["opening_corners"])
            result["comparison"] = {
                "yaw_difference_deg": float(diff),
                "point_difference_m": (
                    np.asarray(a["estimate"]["point"]) - np.asarray(b["estimate"]["point"])
                ).tolist(),
                "point_distance_m": float(
                    np.linalg.norm(np.asarray(a["estimate"]["point"]) - np.asarray(b["estimate"]["point"]))
                ),
                "opening_corner_distances_m": np.linalg.norm(corners_a - corners_b, axis=1).tolist(),
                "floor_difference_m": a["estimate"]["floor_z"] - b["estimate"]["floor_z"],
            }
        for name, shot in shots.items():
            depth = np.nan_to_num(shot["depth_m"])
            image = cv2.applyColorMap(np.uint8(np.clip(depth / 2.0, 0, 1) * 255), cv2.COLORMAP_TURBO)
            image[depth <= 0] = 0
            contours, _ = cv2.findContours(shot["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (255, 255, 255), 1)
            for other in shots:
                corners = np.asarray(results[other]["estimate"]["fit"]["opening_corners"])
                camera_points = (np.linalg.inv(shot["world_T_cam"]) @ np.c_[corners, np.ones(len(corners))].T).T[:, :3]
                pixel = (shot["K"] @ camera_points.T).T
                pixel = np.round(pixel[:, :2] / pixel[:, 2:3]).astype(np.int32)
                color = (0, 255, 0) if other == name else (255, 0, 255)
                cv2.polylines(image, [pixel], True, color, 2)
            cv2.putText(
                image,
                name + " | own fit: green | other camera: magenta",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
            )
            cv2.imwrite(str(self.state_dir / "camera_alignment" / f"{name}.png"), image)
        saved = collision_world.read_saved_scene(self.state_dir / "grasp_reached_scene.json")
        corners = np.asarray(saved["opening_corners"])
        edge = corners[1] - corners[0]
        normal = np.cross(edge, [0, 0, 1])
        saved_yaw = float(np.degrees(np.arctan2(normal[1], normal[0])))
        result["saved_scene_yaw_deg_mod_180"] = saved_yaw % 180
        self._save("camera_alignment/comparison.json", result, keep=True)
        return result

    def _staged_plan(self):
        """Load a deliberately staged legacy insertion. Cavity attempts cannot use the staged actions."""
        if self.cfg.get("cavity_model"):
            raise place_motion.Refused(
                "the staged grasp actions require cavity_model:=false; cannot resume a cavity-model take-out"
            )
        try:
            saved = json.loads((self.state_dir / "plans/first_insertion_latest.json").read_text())
        except FileNotFoundError as error:
            raise place_motion.Refused("no staged first-insertion plan to continue") from error
        if saved["summary"].get("cavity_model"):
            raise place_motion.Refused(
                "the saved first insertion was planned with the cavity model (pitched hand, gripper part-closed): the "
                "staged grasp actions support only cavity_model:=false -- nothing moved"
            )
        return saved

    def _diagnose_grasp(self, model, ctx, log):
        saved = self._staged_plan()
        summary, c = saved["summary"], self.cfg
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        T = model.fk(q)
        target = np.asarray(summary["grasp"])
        cand = take_out.grasp_pose(
            model,
            np.asarray(saved["q0"]),
            summary["container_point"],
            c["reach_in"],
            c["grasp_depth"],
            summary["grasp_up_m"],
        )
        result = dict(
            executed=False,
            current=T[:3, 3].tolist(),
            target=target.tolist(),
            delta=(target - T[:3, 3]).tolist(),
            current_joints=q.tolist(),
        )
        try:
            line = place_motion.plan_line(
                model, q, target - T[:3, 3], "diagnostic straight insertion", step=place_motion.LINE_STEP
            )
        except place_motion.Refused as error:
            result["straight_ik_error"] = str(error)
            return result
        result["straight_ik_samples"] = len(line)
        result["endpoint_joints"] = np.asarray(line[-1]).tolist()
        result["endpoint"] = model.fk(line[-1])[:3, 3].tolist()
        result["joint_change_deg"] = place_motion.wrap_deg(np.asarray(line[-1]) - q).tolist()
        with self._grab_collision_world(ctx, log) as scene:
            result["scene"] = scene["metadata"]
            checker = place_motion.Checker(model, scene["metadata"]["obstacles"])
            try:
                records = []
                try:
                    collision_world.check_local_path(
                        checker,
                        line,
                        place_motion.dense,
                        place_motion.LINE_STEP_DEG,
                        c["take_clear_min"],
                        ctx.checkpoint,
                        "diagnostic straight insertion",
                        records.append,
                    )
                except collision_world.InvalidGeometry as error:
                    result["straight_collision_error"] = str(error)
                result["clearance"] = records
                result["endpoint_closest"] = checker.closest_points(line[-1], False)
            finally:
                checker.close()
            joint_plan = self.arm.plan_to_joints(line[-1], q)
            result["curobo_joint_goal"] = dict(success=joint_plan.success, message=joint_plan.message)
            pose_plan = self.arm.plan_to_pose(target, cand["quat"], q)
            result["curobo_free_pose_goal"] = dict(success=pose_plan.success, message=pose_plan.message)
        self._save("grasp_diagnostics.json", result, keep=True)
        log(f"grasp diagnostics: {json.dumps(result, default=_json_default)}")
        return result

    def _finish_grasp(self, model, execute, ctx, log):
        """Continue the staged grasp without homing or repeating insertion."""
        import yaml

        saved = self._staged_plan()
        summary, c = saved["summary"], dict(self.cfg)
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        start = model.fk(q)[:3, 3]
        if np.linalg.norm(start - summary["grasp"]) > place_motion.END_TOL:
            raise place_motion.Refused("arm is not at the saved grasp point; not closing")
        if abs(c["take_lift"] - 0.02) > 1e-9:
            raise place_motion.Refused("finish_grasp requires configured 2 cm lift")

        def move(qs, name):
            qs = np.asarray(qs)
            distances = np.asarray(place_motion.pose_lengths(model, qs))
            length = float(np.sum(distances))
            if length < 0.001:
                return
            duration = 1.875 * length / 0.16
            fractions = np.r_[0.0, np.cumsum(distances)] / length
            times = np.array([place_motion.minjerk_time(float(f)) for f in fractions]) * duration
            times[0], times[-1] = 0.0, duration
            velocities = np.gradient(qs, times, axis=0)
            velocities[0] = velocities[-1] = 0.0
            ctx.checkpoint()
            result = self.arm.execute_joint_trajectory(
                take_out.rammp_arm.JOINTS, zip(times, qs, velocities, strict=True), speed_scale=0.1
            )
            if result.error_code != place_motion.SUCCESSFUL:
                raise place_motion.Refused(f"{name} stopped: {result.error_string}")
            endpoint = model.fk(np.asarray(self.arm.raw_joints(), dtype=float))[:3, 3]
            if np.linalg.norm(endpoint - model.fk(qs[-1])[:3, 3]) > place_motion.END_TOL:
                raise place_motion.Refused(f"{name} endpoint error; holding position")

        saved = collision_world.read_saved_scene(self.state_dir / "grasp_reached_scene.json")
        with collision_world.loaded_obstacles(self.arm, saved["obstacles"], log):
            config_path = Path(c["planner_config"])
            config = yaml.safe_load(config_path.read_text())
            obstacles = list(saved["obstacles"])
            for layer in list(config["layers"]) + ["layer_mebot_floor.yaml"]:
                layer_path = Path(layer)
                if not layer_path.is_absolute():
                    layer_path = config_path.parent / layer_path
                obstacles.extend(yaml.safe_load(layer_path.read_text())["obstacles"])
            padded = [
                {**box, "rpy_deg": box.get("rpy_deg", [0, 0, 0]), "dims": (np.asarray(box["dims"]) + 0.04).tolist()}
                for box in obstacles
            ]
            checker = place_motion.Checker(model, padded)
            try:
                c["collision_check"] = lambda phase, qs: collision_world.check_local_path(
                    checker,
                    qs,
                    place_motion.dense,
                    place_motion.LINE_STEP_DEG,
                    c["take_clear_min"],
                    ctx.checkpoint,
                    phase,
                    lambda record: log(f"{phase} clearance: {record}"),
                )
                lift = place_motion.plan_line(
                    model, q, [0, 0, c["take_lift"]], "2 cm lift", step=place_motion.LINE_STEP
                )
                take_out.check_local(c, "2 cm lift", lift)
                take_out.plan_withdrawal(self.arm, model, lift[-1], summary["pre_grasp"], c)
                if not execute:
                    return {"executed": False, "lift_m": c["take_lift"], "speed_scale": 0.1}
                ctx.checkpoint()
                ctx.progress("close", 0.0)
                self._clear_stopped_grasp()
                pos = take_out.close_on_brim(self.arm, log)
                ctx.checkpoint()
                q = np.asarray(self.arm.raw_joints(), dtype=float)
                lift = place_motion.plan_line(
                    model, q, [0, 0, c["take_lift"]], "2 cm lift", step=place_motion.LINE_STEP
                )
                take_out.check_local(c, "measured-start 2 cm lift", lift)
                take_out.plan_withdrawal(self.arm, model, lift[-1], summary["pre_grasp"], c)
                ctx.progress("lift", 0.0)
                move(lift, "2 cm lift")
                ctx.checkpoint()
                q = np.asarray(self.arm.raw_joints(), dtype=float)
                route = take_out.plan_withdrawal(self.arm, model, q, summary["pre_grasp"], c)
                ctx.progress("retract", 0.0)
                move(route["out"], "straight withdrawal")
                actual = model.fk(np.asarray(self.arm.raw_joints(), dtype=float))[:3, 3]
                return {
                    "executed": True,
                    "lift_m": c["take_lift"],
                    "gripper": pos,
                    "stopped_at": "retracted_holding_container",
                    "actual": actual.tolist(),
                }
            finally:
                checker.close()

    def _move_to_grasp(self, model, execute, ctx, log):
        """Continue only the last saved first insertion to its grasp; never close."""
        saved = self._staged_plan()
        summary, c = saved["summary"], self.cfg
        cand = take_out.grasp_pose(
            model,
            np.asarray(saved["q0"]),
            summary["container_point"],
            c["reach_in"],
            c["grasp_depth"],
            summary["grasp_up_m"],
        )
        target = np.asarray(summary["grasp"], dtype=float)
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        current = model.fk(q)
        if np.linalg.norm(current[:3, 3] - summary["first_insertion_target"]) > place_motion.END_TOL:
            raise place_motion.Refused("arm is not at the saved first insertion endpoint")
        with self._grab_collision_world(ctx, log) as scene:
            from types import SimpleNamespace

            import yaml

            # Explicit Cartesian insertion requested by the operator, solved from measured joints.
            qs = np.asarray(
                place_motion.plan_line(
                    model, q, target - current[:3, 3], "straight grasp insertion", step=place_motion.LINE_STEP
                )
            )
            place_motion.check_line(model, qs, current[:3, 3], target, None, "straight grasp insertion")
            lengths = np.asarray(place_motion.pose_lengths(model, qs), dtype=float)
            distance = float(np.sum(lengths))
            if distance < 0.001:
                raise place_motion.Refused("already at grasp; no insertion required")
            fractions = np.r_[0.0, np.cumsum(lengths)] / distance
            duration = 1.875 * distance / 0.16
            times = np.array([place_motion.minjerk_time(float(f)) for f in fractions]) * duration
            times[0], times[-1] = 0.0, duration
            velocities = np.gradient(qs, times, axis=0)
            velocities[0] = velocities[-1] = 0.0
            plan = SimpleNamespace(q=qs, t=times, qd=velocities)
            reference = take_out.Rotation.from_quat(cand["quat"])
            for sample in place_motion.dense(plan.q, place_motion.LINE_STEP_DEG):
                actual = take_out.Rotation.from_matrix(model.fk(sample)[:3, :3])
                deviation = float(np.degrees((reference.inv() * actual).magnitude()))
                if deviation > take_out.INSERT_ORIENTATION_TOL_DEG:
                    raise place_motion.Refused(f"grasp continuation orientation deviation {deviation:.3f} deg")
            # Include persistent chair/person/floor layers and the planner's 20 mm padding.
            config_path = Path(c["planner_config"])
            config = yaml.safe_load(config_path.read_text())
            obstacles = list(scene["metadata"]["obstacles"])
            for layer in list(config["layers"]) + ["layer_mebot_floor.yaml"]:
                layer_path = Path(layer)
                if not layer_path.is_absolute():
                    layer_path = config_path.parent / layer_path
                obstacles.extend(yaml.safe_load(layer_path.read_text())["obstacles"])
            padded = [
                {
                    **box,
                    "rpy_deg": box.get("rpy_deg", [0.0, 0.0, 0.0]),
                    "dims": (np.asarray(box["dims"]) + 0.040).tolist(),
                }
                for box in obstacles
            ]
            checker = place_motion.Checker(model, padded)
            try:
                collision_world.check_local_path(
                    checker,
                    plan.q,
                    place_motion.dense,
                    place_motion.LINE_STEP_DEG,
                    c["take_clear_min"],
                    ctx.checkpoint,
                    "grasp continuation",
                    lambda record: log(f"grasp continuation clearance: {record}"),
                )
            finally:
                checker.close()
            endpoint = model.fk(np.asarray(plan.q[-1]))[:3, 3]
            if np.linalg.norm(endpoint - target) > place_motion.END_TOL:
                raise place_motion.Refused("grasp continuation plan misses the target")
            if not execute:
                return {"executed": False, "target": target.tolist(), "speed_scale": 0.1}
            ctx.checkpoint()
            ctx.progress("reach", 0.0)
            log("-> grasp point only: impedance, 10% maximum speed scale; gripper unchanged")
            self._clear_stopped_grasp()
            try:
                take_out.run_insertion_plan(
                    self.arm, model, plan, c["impedance_speed"], 0.1, "grasp continuation", gains=c["take_gains"]
                )
            finally:
                place_motion.exit_impedance(self.arm, log)
            actual = model.fk(np.asarray(self.arm.raw_joints(), dtype=float))[:3, 3]
            error = float(np.linalg.norm(actual - target))
            if error > place_motion.END_TOL:
                raise place_motion.Refused(f"stopped with gripper open: grasp endpoint error {error * 100:.2f} cm")
            ctx.progress("grasp_point_open", 100.0)
            return {
                "executed": True,
                "stopped_at": "grasp_point",
                "gripper_unchanged": True,
                "speed_scale_max": 0.1,
                "target": target.tolist(),
                "actual": actual.tolist(),
                "position_error_m": error,
            }

    def _clear_stopped_grasp(self):
        self._stopped_grasp = None

    def _place(self, model, execute, ctx, log):
        c = self.cfg
        q0 = np.asarray(self.arm.raw_joints(), dtype=float)
        oven, loc, boxes, curobo_boxes, world_info, stamp = self._oven_obstacles(ctx, log)
        with collision_world.loaded_obstacles(self.arm, curobo_boxes, log):
            checker = place_motion.Checker(model, boxes)
            try:
                # 4-5. the first heading that passes every stage
                ctx.progress("plan", 0.0)
                cand, plan, res, attempts = place_motion.search_place(self.arm, model, checker, q0, oven, c, log)
                summary, record = place_motion.summarize(
                    model, q0, loc, oven, world_info, boxes, cand, plan, res, attempts, c
                )
                path = self._save_plan(record, stamp)
                summary["plan_file"] = str(path) if path else ""
                log(
                    f"plan: side shift {cand['shift_cm']:+.0f} cm, heading {cand['offset_deg']:+.0f} deg, clearance "
                    + ", ".join(f"{k} {v[0]:.1f} cm" for k, v in summary["clearance_cm"].items())
                    + f", tilt {summary['max_tilt_deg']:.1f} deg, approach (shift + transit + line in "
                    f"{cand['insert_m'] * 100:.0f} cm) in {summary['duration_s']['approach']:.1f} s -> {path}"
                )
                if not execute:
                    log("DRY RUN -- all checks passed, nothing commanded")
                    return {"executed": False, "plan": summary}
                # 6. execute
                with _started("place"):
                    result = place_motion.run_place(
                        self.arm,
                        model,
                        q0,
                        oven,
                        cand,
                        plan,
                        {**c, "before_command": self._clear_stopped_grasp},
                        ctx,
                        log,
                        self.state_dir / "descents" if c["debug_files"] else None,
                        res,
                    )
                return {**result, "plan": summary}
            finally:
                checker.close()

    def _take_out(self, model, execute, ctx, log, *args, **kwargs):
        """_take_out_run with the grasp drawn on the UI's wrist feed (_grasp_view) while it runs, taken down after."""
        view = self._grasp_view(ctx, log)
        if view is not None:
            view.watch_arm(self.arm)  # cuRobo's plans drawn on the grasp view; view.stop() in the finally undoes it
        try:
            return self._take_out_run(model, execute, ctx, log, *args, view=view, **kwargs)
        finally:
            if view is not None:
                view.stop()

    def _grasp_view(self, ctx, log):
        """grasp_view.GraspView for a UI press's take-out (ctx.run_ui), not started; None in the mock, for a goal
        without the UI, or without ramms_ui_tools."""
        ui = vars(ctx).get("run_ui") if hasattr(ctx, "__dict__") else None  # _PhaseCtx's, set by _ui_run only
        if getattr(self, "mock", False) or ui is None or not self.cfg.get("grasp_view", True):
            return None
        try:
            from . import grasp_view  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"grasp view: not shown ({error!r})")
            return None
        return grasp_view.GraspView(self, ctx, ui, lambda: getattr(ctx, "phase", ""), log)

    def _take_out_run(
        self,
        model,
        execute,
        ctx,
        log,
        site="microwave",
        scene=None,
        stop_after_first_insertion=False,
        height_offset_m=-0.020,
        motion_params=None,
        view=None,
    ):
        """Find the nearest container-mask point, approach, insert, close, lift and retract. `site` "fridge": with the
        fridge's settings (FRIDGE_TAKE), and executing only if fridge_accept_unmodeled_door (FRIDGE_DOOR_GAP). `view`:
        the grasp view, started with the wrist camera and given the container and the grasp as they are found."""
        c = self.cfg
        if site != "microwave":
            c = {**self.cfg, **{key: self.cfg[name] for key, name in FRIDGE_TAKE.items()}}
            if execute and not self.cfg["fridge_accept_unmodeled_door"]:
                raise place_motion.Refused(f"refused before anything moved: {FRIDGE_DOOR_GAP}")
            log(f"take-out from the fridge settings. WARNING: {FRIDGE_DOOR_GAP.split('. Set')[0]}")
        motion_params = motion_params or {}
        cavity = scene and scene.get("cavity")
        c = {
            **c,
            "straight_insertion": bool(motion_params.get("straight_insertion", bool(cavity))),
            "seed_cavity_approach": bool(cavity) and bool(c.get("cavity_seed_approach", True)),
            "before_command": self._clear_stopped_grasp,
            # the take-out ends with a carry home (_return_home): a route must end where that can start
            "carry_home": scene is not None and c.get("take_return_joints") is not None,
        }
        if "motion_speed_scale" in motion_params:
            scale = float(motion_params["motion_speed_scale"])
            if not np.isfinite(scale) or not 0.01 <= scale <= 1.0:
                raise place_motion.Refused("motion_speed_scale must be in [0.01, 1]")
            c.update(
                motion_speed_scale=scale,
                take_approach_speed_scale=scale,
                take_exit_speed_scale=scale,
                insert_speed=0.16 * scale,
                impedance_speed=0.16 * scale,
            )
        inside_dock = bool(scene and scene.get("dock", {}).get("inside"))
        home = c["take_home_joints"]
        ctx.checkpoint()
        try:
            if cavity and c.get("take_home_dock_m") is not None:
                mouth_xy = dock_zone.pose_from_fit(scene["metadata"])[:2]
                home = take_out.follow_view(model, home, c["take_home_dock_m"], mouth_xy, scene["check_path"], log)
            q0 = take_out.prepare_home(
                self.arm,
                home,
                execute,
                c["take_approach_speed_scale"],
                ctx,
                log,
                before_command=self._clear_stopped_grasp,
            )
        except (place_motion.Refused, ArmRefused) as error:
            message = _site_words(str(error), site)
            if inside_dock and message.startswith("take-out home failed:"):
                message = f"The chair is in the zone; the planner refused: {message}"
            raise EngineError("home_failed", message, recoverable=True) from error
        if scene:
            c = {**c, "collision_check": scene["check_path"], "clearance_report": scene.get("report_clearance")}
            # the cavity search's local legs in a forked process (take_out._apart), off this node's callbacks
            c["plan_apart"] = bool(cavity) and c["clearance_report"] is not None
        ctx.progress("detect", 0.0)
        wrist = _goal_camera(
            self,
            ("wrist", *c["wrist_topics"], BRIM_DETECTOR, c["brim_model_path"], c["brim_engine_dir"]),
            lambda: rim_detection.WristCamera(
                self,
                rammp_arm.FRAME,
                c["wrist_topics"],
                BRIM_DETECTOR,
                c["brim_model_path"],
                ctx.checkpoint,
                c["brim_engine_dir"],
            ),
        )
        wrist._checkpoint = ctx.checkpoint  # (a camera kept from an earlier attempt: this attempt's Stop)
        if view is not None:
            view.start(wrist)
        rim = rim_detection.detect_container(
            wrist,
            c["container_prompt"],
            c["sam3_threshold"],
            int(c["rim_frames"]),
            c["rim_mask_iou"],
            c["rim_timeout_s"],
            log,
            ctx.checkpoint,
        )
        self._run_save("container", {**rim, "K": wrist.K() if hasattr(wrist, "K") else None})
        if view is not None:
            view.set_container(rim)
        height_offset_m = float(height_offset_m)
        if not np.isfinite(height_offset_m):
            raise place_motion.Refused("height_offset_m must be finite")
        cavity_info = None
        if cavity:
            self._anchor_to_glass(scene, rim, log)
            cand, c, cavity_info = self._cavity_grasp(model, q0, rim, scene, c, log)
        else:
            log(f"grasp height: {c['grasp_up']:.3f} m + {height_offset_m:.3f} m offset")
            cand = take_out.grasp_pose(
                model, q0, rim["point"], c["reach_in"], c["grasp_depth"], c["grasp_up"] + height_offset_m
            )
        ctx.progress("plan", 0.0)
        ctx.checkpoint()
        c = {**c, "stop_after_first_insertion": bool(stop_after_first_insertion)}
        try:
            if cavity:
                minimum = collision_world.minimum_withdrawal(
                    cavity["oven"], np.asarray(rim["point"]), cand["heading"], place_motion.END_TOL + 0.005
                )
                # the deep pre-grasp: MOUTH_STAND_OFF_M in front of the front face (RECESS in front of the frame plane)
                mouth = collision_world.stand_off_outside(
                    cavity["oven"],
                    cand["target"],
                    cand["heading"],
                    microwave_detection.RECESS + take_out.MOUTH_STAND_OFF_M,
                )
                yaw_offsets = tuple(float(y) for y in c.get("cavity_yaw_offsets_deg", (0.0,))) or (0.0,)
                plan_kw = {}
                if len(yaw_offsets) > 1 and hasattr(take_out, "rotated_brim_candidate"):

                    def _for_yaw(dyaw):
                        rc = take_out.rotated_brim_candidate(
                            model,
                            q0,
                            cand,
                            dyaw,
                            c["cavity_grasp_depth"],
                            pitch_deg=c["cavity_pitch_deg"],
                            brim_radius=collision_world.BRIM_DIAMETER / 2.0,
                        )
                        r_min = collision_world.minimum_withdrawal(
                            cavity["oven"], np.asarray(rim["point"]), rc["heading"], place_motion.END_TOL + 0.005
                        )
                        r_mouth = collision_world.stand_off_outside(
                            cavity["oven"],
                            rc["target"],
                            rc["heading"],
                            microwave_detection.RECESS + take_out.MOUTH_STAND_OFF_M,
                        )
                        return rc, r_min, r_mouth

                    plan_kw = dict(yaw_offsets_deg=yaw_offsets, for_yaw=_for_yaw)
                cand, legs = take_out.plan_cavity_take_out(
                    self.arm, model, q0, cand, c, minimum, ctx.checkpoint, log, self._take_reach, mouth, **plan_kw
                )
                self._take_reach = cand["reach_m"]
            else:
                legs = take_out.plan_take_out(self.arm, model, q0, cand, c)
        except place_motion.Refused as error:
            if inside_dock and not str(error).startswith("Move the chair "):
                raise place_motion.Refused(f"The chair is in the zone; the planner refused: {error}") from error
            raise
        gap = cavity_info["fingertip_gap_m"] if cavity_info else 0.085  # as the hand reaches in (open: 85 mm)
        # what the grasp view draws, for the run's record (re-drawn offline on the bag's wrist frames)
        self._run_save("grasp", dict(target=cand["target"], quat=cand["quat"], pre=cand["pre"], fingertip_gap_m=gap))
        if view is not None:
            view.set_grasp(cand, gap)
        if cavity and execute:

            def save_back_out(line=None, aperture=None, **grasp):
                if line is None:
                    self._stopped_grasp = None
                    return
                record = dict(
                    scene=scene["metadata"],
                    insertion=line,
                    aperture=aperture,
                    speed=c["insert_speed"],
                    speed_scale=c["take_approach_speed_scale"],
                    **grasp,
                )
                self._stopped_grasp = record
                self._run_save("stopped_grasp" if grasp else "open_insertion", record)

            c["save_back_out"] = save_back_out
        if stop_after_first_insertion:
            summary = dict(
                stopped_at="first_insertion",
                height_offset_m=height_offset_m,
                grasp_up_m=c["grasp_up"] + height_offset_m,
                grasp=np.asarray(cand["target"]).tolist(),
                container_point=np.round(rim["point"], 3).tolist(),
                pre_grasp=np.round(cand["pre"], 3).tolist(),
                first_insertion_target=(
                    np.asarray(cand["target"]) - c["impedance_in"] * np.asarray(cand["heading"])
                ).tolist(),
                # the staged actions (diagnose_grasp, move_to_grasp, finish_grasp) refuse a cavity-model plan
                cavity_model=cavity_info,
            )
            self._save(  # read back by the staged actions (_staged_plan)
                "plans/first_insertion_latest.json",
                dict(summary=summary, q0=q0, **{key: value for key, value in legs.items() if key != "insertion_plans"}),
                keep=True,
            )
            if not execute:
                return {"executed": False, "plan": summary}
            with _started("first-insertion", inside_dock):
                result = take_out.run_take_out(self.arm, model, q0, cand, legs, c, ctx, log)
            return {**result, "plan": summary}
        T_pre = model.fk(legs["approach"][-1])
        summary = dict(
            site=site,
            home_joints=list(home),
            obstacle_update=scene["message"] if scene else None,
            microwave_collision_model=scene["metadata"] if scene else None,
            cavity_model=cavity_info,
            approach_collision_checked=True,
            insertion_collision_checked=scene is not None,
            lift_collision_checked=scene is not None,
            exit_collision_checked=scene is not None,
            local_collision_checker="PyBullet arm/gripper vs microwave boxes" if scene else None,
            held_container_collision_checked=False,
            exit_speed_scale=float(legs["out_speed_scale"]),
            exit_duration_s=round(
                float(legs["out_t"][-1]) / legs["out_speed_scale"]
                + float(legs["pullback"]["out_t"][-1]) / legs["pullback"]["out_speed_scale"],
                2,
            ),
            pullback_m=0.0,
            pullback_target=legs["pullback"]["out_target"].tolist(),
            approach_duration_s=round(float(legs["approach_t"][-1]) / c["take_approach_speed_scale"], 2),
            container_point=np.round(rim["point"], 3).tolist(),
            container_depths_m=rim["info"]["depths_m"],
            container_frame_points=rim["info"]["frame_points"],
            container_frames_spread_cm=round(rim["info"]["frames_spread_m"] * 100, 1),
            container_mask_iou_min=round(rim["iou_min"], 3),
            start_tool=np.round(model.fk(q0)[:3, 3], 3).tolist(),
            pre_grasp=np.round(cand["pre"], 3).tolist(),
            grasp=np.round(cand["target"], 3).tolist(),
            heading=np.round(cand["heading"], 3).tolist(),
            yaw_offset_deg=round(float(cand.get("yaw_offset_deg", 0.0)), 1),
            min_wrist_deg=round(
                float(take_out.min_wrist_angle_deg(legs.get("line"), legs.get("lift"), legs.get("out"))), 1
            )
            if hasattr(take_out, "min_wrist_angle_deg")
            else None,
            fingers_line_from_up_deg=round(float(np.degrees(np.arccos(np.clip(T_pre[2, 0], -1.0, 1.0)))), 1),
            hand_pitch_deg=round(float(np.degrees(np.arcsin(-T_pre[2, 2]))), 1),
            joint_change_deg=dict(
                approach=np.round(
                    np.degrees(place_motion.joint_delta(legs["approach"][0], legs["approach"][-1])), 1
                ).tolist(),
                line_in=np.round(np.degrees(place_motion.joint_delta(legs["line"][0], legs["line"][-1])), 1).tolist(),
            ),
            end_off_cm=round(legs["end"][0] * 100, 1),
            lift_cm=round(c["take_lift"] * 100, 1),
            out_end=np.round(model.fk(legs["out"][-1])[:3, 3], 3).tolist(),
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = "take_out" if site == "microwave" else f"take_out_{site}"
        self._save(
            f"plans/{name}_{stamp}.json",
            dict(summary=summary, q0=q0, **{key: value for key, value in legs.items() if key != "insertion_plans"}),
        )
        log(f"take-out plan: {json.dumps(summary)}")
        if not execute:
            log("DRY RUN -- planned, nothing commanded")
            return {"executed": False, "plan": summary}
        ahead = {}
        # the carry home asked ahead (before_lift) runs here; leaving the block waits for it, so no plan is left
        # asking after the take-out, whatever happened
        with ThreadPoolExecutor(1) as planner:
            if c["carry_home"]:

                def carry_goal():  # while the approach runs: the carry's goal for the hand's tilt at the planned end
                    try:
                        ahead.update(end=legs["out"][-1], goal=take_out.near_home(model, legs["out"][-1], home_shape))
                    except Exception as error:  # noqa: BLE001 -- _return_home solves it from the measured joints
                        log(f"carry goal not solved ahead ({type(error).__name__}: {error})")

                def carry_ahead(end):
                    # before the lift: the carry home asked from the withdrawal's end (`end`, joints) while the arm
                    # lifts and withdraws, so it is ready when the arm gets there (_return_home runs it if the arm
                    # stopped there). Only with the goal solved during the approach for the same hand tilt: nothing
                    # is solved here (the lift waits for this). The pose is worked out here, the sim being free;
                    # the thread only asks the planner
                    if ahead.get("goal") is None or not tilt_kept(end, ahead["end"]):
                        return
                    T = model.fk(ahead["goal"])
                    quat = take_out.Rotation.from_matrix(T[:3, :3]).as_quat()
                    plan_pose = getattr(take_out, "plan_to_pose_seeded", None)
                    if plan_pose is not None:
                        carry_future = planner.submit(
                            plan_pose,
                            self.arm,
                            T[:3, 3],
                            quat,
                            end,
                            HOLD_LEVEL,
                            preferred_joints=ahead["goal"],
                        )
                    else:
                        carry_future = planner.submit(self.arm.plan_to_pose, T[:3, 3], quat, end, hold=HOLD_LEVEL)
                    ahead.update(
                        carry=carry_future,
                        carry_start=np.asarray(end, dtype=float),
                    )

                def tilt_kept(q, end):  # as _return_home decides whether the goal solved for `end` holds at q
                    return model.fk(q)[2, :3] @ model.fk(end)[2, :3] > np.cos(np.radians(1))

                home_shape = c["take_return_joints"]
                c["during_approach"] = carry_goal
                c["before_lift"] = carry_ahead
            with _started("take-out", inside_dock):
                result = take_out.run_take_out(self.arm, model, q0, cand, legs, c, ctx, log)
            # the oven and its open door are still in the planner's world
            if c["carry_home"]:
                result["returned"] = self._return_home(
                    model, c["take_return_joints"], c["take_exit_speed_scale"], ctx, log, ahead
                )
        ctx.progress("done", 1.0)
        return {**result, "plan": summary}

    def _return_home(self, model, shape, speed_scale, ctx, log, ahead=None):
        """After the withdrawal, with the container: a level carry planned by cuRobo (HOLD_LEVEL: the hand
        keeps the tilt it left the oven with) to near `shape` (take_return_joints: the home preset's joints), see
        take_out.near_home. The preset itself is refused from here: the hand's tilt at it is not this one. True if
        the arm got there. No such pose, or the planner refuses: the arm holds the container where the withdrawal
        left it and the take-out still stands. `ahead`: {end, goal} solved during the approach for the planned
        withdrawal's end joints, used when the hand's tilt now is that one's (else solved again, ~2.5 s on the Orin);
        and {carry, carry_start}: the carry to that goal asked from carry_start while the arm withdrew (a future), run
        when the arm's joints are within take_out.REUSE_TOL_DEG of carry_start (else asked again from here)."""
        ctx.checkpoint()
        q = self.arm.raw_joints()
        if ahead and "goal" in ahead and model.fk(q)[2, :3] @ model.fk(ahead["end"])[2, :3] > np.cos(np.radians(1)):
            goal = ahead["goal"]
        else:
            goal = take_out.near_home(model, q, shape)
        if goal is None:
            log("return skipped (no wrist turn at take_return_joints gives the hand's tilt) -- holding in place")
            return False
        T = model.fk(goal)
        ctx.progress("return", 0.95)
        log(
            f"-> cuRobo level carry (HOLD_LEVEL) to near home: tool to {np.round(T[:3, 3], 3).tolist()}, the wrist "
            f"{np.round(place_motion.wrap_deg(goal[4:] - np.asarray(shape)[4:]), 0).tolist()} deg from "
            "take_return_joints'"
        )
        quat = take_out.Rotation.from_matrix(T[:3, :3]).as_quat()
        start = np.asarray(self.arm.raw_joints(), dtype=float)
        asked = (ahead or {}).get("carry")
        if (  # the joints as reported, not wrapped: the plan asked ahead starts where the arm is, as it reports it
            asked is not None
            and goal is ahead["goal"]
            and float(np.max(np.abs(np.degrees(start - ahead["carry_start"])))) <= take_out.REUSE_TOL_DEG
        ):
            plan = asked.result()  # asked during the withdrawal from where the arm now stands, to this goal
        else:
            plan_pose = getattr(take_out, "plan_to_pose_seeded", None)
            if plan_pose is not None:
                plan = plan_pose(self.arm, T[:3, 3], quat, start, HOLD_LEVEL, preferred_joints=goal)
            else:
                plan = self.arm.plan_to_pose(T[:3, 3], quat, start, hold=HOLD_LEVEL)
        if not plan.success:
            log(f"return skipped ({plan.message}) -- holding the container in place")
            return False
        if len(plan.q) < 2:
            raise EngineError("carry_failed", "Level carry planner returned no trajectory", recoverable=False)
        ctx.checkpoint()
        result = self.arm.execute_joint_trajectory(
            rammp_arm.JOINTS, zip(plan.t, plan.q, plan.qd, strict=True), speed_scale=speed_scale
        )
        if result.error_code != place_motion.SUCCESSFUL:
            raise EngineError("carry_failed", f"Level carry stopped: {result.error_string}", recoverable=False)
        ctx.checkpoint()
        if not take_out.stopped_at(self.arm, np.asarray(plan.q[-1]), "level carry", log):
            raise EngineError("carry_failed", "Level carry endpoint was not reached", recoverable=False)
        end = np.asarray(self.arm.raw_joints(), dtype=float)
        log(
            "near home, holding the container: joints "
            f"{np.round(place_motion.wrap_deg(end - goal), 0).tolist()} deg from the pose asked for"
        )
        return True

    def _release_and_back_out(self, model, execute, ctx, log):
        """Return from an interrupted insertion or pre-lift grasp along a checked reverse line."""
        record = self._stopped_grasp
        holding = "after_close" in record
        advice = (
            "Keep the chair still and ask an operator to support the container and back the arm out manually."
            if holding
            else "Keep the chair still and ask an operator to back the arm out manually."
        )

        def measured_grasp():
            ctx.checkpoint()
            try:
                q = np.asarray(self.arm.joint_states().position, dtype=float)
                jaw = float(self.arm.gripper_state().position)
            except ArmError as error:
                raise place_motion.Refused(f"cannot read the stopped grasp: {error}. {advice}") from error
            if q.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(jaw):
                raise place_motion.Refused(f"the measured joints or aperture are unavailable. {advice}")
            if holding:
                if (
                    abs(jaw - record["closure"]) > take_out.SET_TOL
                    or jaw <= record["aperture"]
                    or np.max(np.abs(place_motion.wrap_deg(q - record["after_close"]))) > place_motion.START_TOL_DEG
                ):
                    raise place_motion.Refused(f"the arm or gripper moved since the stopped grasp. {advice}")
            elif not record["aperture"] - take_out.OPEN_EXTRA <= jaw <= record["aperture"] + take_out.SET_TOL:
                raise place_motion.Refused(
                    f"the gripper is no longer at the recorded open insertion aperture. {advice}"
                )
            return q, jaw

        current, aperture = measured_grasp()
        metadata = record["scene"]
        boxes = metadata["obstacles"]
        entrance = np.asarray(metadata["opening_corners"], dtype=float)[:2].mean(axis=0)
        inward = np.asarray(metadata["insertion_axis"], dtype=float)
        left = np.array([-inward[1], inward[0], 0.0])
        target = model.fk(record["insertion"][0])[:3, 3]
        checker = place_motion.Checker(model, boxes)
        clearances = []

        def check(phase, qs, openings):
            collision_world.check_local_path(
                checker,
                qs,
                place_motion.dense,
                place_motion.LINE_STEP_DEG,
                self.cfg["take_clear_min"],
                ctx.checkpoint,
                phase,
                clearances.append,
                fingers=tuple(float(value) * GRIPPER_FULL_RAD for value in openings),
            )

        def sweep(phase, qs, more_open, more_closed):
            step = np.radians(place_motion.LINE_STEP_DEG) / GRIPPER_FULL_RAD
            count = 1 + int(np.ceil((more_closed - more_open) / step))
            check(phase, qs, np.linspace(more_open, more_closed, count))

        def inside_cavity(start):
            offset = start - entrance
            width, height = microwave_detection.OPENING
            return (
                0 < offset @ inward < microwave_detection.DEPTH
                and abs(offset @ left) < width / 2
                and 0 < offset[2] < height
            )

        def reverse(q, openings):
            start = model.fk(q)[:3, 3]
            if not inside_cavity(start) or (target - entrance) @ inward >= 0:
                raise place_motion.Refused("the arm is outside the recorded cavity or the saved pre-grasp is inside")
            path = place_motion.plan_line(model, q, target - start, "back out", step=place_motion.LINE_STEP)
            place_motion.check_line(model, path, start, target, None, "back out")
            check("back out", path, openings)
            return path

        try:
            if not inside_cavity(model.fk(current)[:3, 3]):
                raise place_motion.Refused("the measured hand is outside the recorded cavity")
            release = None
            if holding:
                lower = max(0.0, record["aperture"] - take_out.OPEN_EXTRA)
                initial_gap = collision_world.finger_gap(model, current, aperture * GRIPPER_FULL_RAD)
                for release in np.arange(aperture - BRIM_RELEASE_STEP, record["aperture"], -BRIM_RELEASE_STEP):
                    gap = collision_world.finger_gap(model, current, release * GRIPPER_FULL_RAD)
                    if gap - initial_gap >= BRIM_RELEASE_GAP_M:
                        break
                else:
                    raise place_motion.Refused("cannot increase the finger gap enough to release the brim")
                # Work down from a smaller command: the observed opening can travel past its setpoint.
                first_command = min(aperture - BRIM_RELEASE_STEP, release + BRIM_RELEASE_TRACKING_TOL)
                commands = np.linspace(
                    first_command, release, 1 + int(np.ceil((first_command - release) / BRIM_RELEASE_STEP))
                )
                first_floor = max(0.0, first_command - BRIM_RELEASE_TRACKING_TOL)
                if first_floor < record["aperture"]:
                    raise place_motion.Refused("the brim-release opening would exceed the insertion aperture")
                sweep("initial brim release", [current, record["before_close"]], first_floor, aperture)
                band = (lower, record["aperture"] + take_out.SET_TOL)
            if not execute:
                if holding:
                    planned = reverse(record["before_close"], band)
                    sweep("predicted insertion aperture", [record["before_close"]], lower, aperture)
                else:
                    planned = reverse(current, (aperture,))
                result = dict(
                    executed=False,
                    target=target.tolist(),
                    joints=np.asarray(planned).tolist(),
                    clearances=clearances,
                    brim_release=None if release is None else float(release),
                    back_out_from_predicted_joints=holding,
                )
                self._run_save("back_out_plan", result)
                return result
            if not holding:
                reverse(current, (aperture,))
            place_motion.ready(self.arm)
            ctx.checkpoint()
            with collision_world.loaded_obstacles(self.arm, boxes, log):
                rechecked, aperture_now = measured_grasp()
                if np.max(np.abs(place_motion.wrap_deg(rechecked - current))) > place_motion.LINE_STEP_DEG or (
                    abs(aperture_now - aperture) > take_out.STILL_TOL
                ):
                    raise place_motion.Refused("the stopped grasp changed during back-out planning")
                released = None
                if holding:
                    current, released = rechecked, aperture_now
                    for command in commands:
                        if released <= release:
                            break
                        if command >= released:
                            continue
                        checked_opening = max(0.0, command - BRIM_RELEASE_TRACKING_TOL)
                        if checked_opening < record["aperture"]:
                            raise place_motion.Refused("the brim-release opening would exceed the insertion aperture")
                        # Check the jaw range while loaded and as the tool rebounds toward its pre-close pose.
                        sweep("brim release", [current, record["before_close"]], checked_opening, released)
                        ctx.checkpoint()
                        self._stopped_grasp = None
                        ctx.progress("release-brim", 0.0)
                        if not self.arm.gripper(float(command), speed=BRIM_RELEASE_SPEED):
                            raise place_motion.Refused("the small opening to release the brim did not complete")
                        ctx.checkpoint()
                        if not place_motion.wait_still(
                            self.arm, place_motion.SETTLE_WAIT_S, hold_s=take_out.STILL_CHECK_S
                        ):
                            raise place_motion.Refused("the arm did not settle after the small opening")
                        ctx.checkpoint()
                        released = float(self.arm.gripper_state().position)
                        if not checked_opening <= released <= aperture + take_out.STILL_TOL:
                            raise place_motion.Refused(
                                f"the small opening reached {released:.3f} outside its checked "
                                f"range {checked_opening:.3f}..{aperture + take_out.STILL_TOL:.3f}"
                            )
                        current = np.asarray(self.arm.joint_states().position, dtype=float)
                        log(f"initial brim release reached {released:.3f} (asked {command:.3f})")
                    if released > release:
                        raise place_motion.Refused(
                            f"the small opening did not free the brim: measured {released:.3f}, needs {release:.3f}"
                        )
                    log("initial brim release settled; checking the insertion aperture from measured joints")
                    sweep("insertion aperture", [current], lower, released)
                    reverse(current, band)
                    ctx.checkpoint()
                    ctx.progress("open", 0.0)
                    opened = take_out.set_gripper(self.arm, record["aperture"], log, "opened for back-out")
                    ctx.checkpoint()
                    current = np.asarray(self.arm.joint_states().position, dtype=float)
                else:
                    reverse(rechecked, (aperture_now,))
                    ctx.checkpoint()
                    if not place_motion.exit_impedance(self.arm, log):
                        raise place_motion.Refused("the driver did not accept a position hold for the open hand")
                    current, opened = measured_grasp()
                path = reverse(current, (opened,))
                ctx.checkpoint()
                self._stopped_grasp = None
                ctx.progress("back-out", 0.0)
                log("-> checked straight back-out to the saved pre-grasp (position control)")
                take_out.move_timed(
                    self.arm,
                    model,
                    path,
                    "back out",
                    record["speed"],
                    "gripper open in the microwave",
                    max_scale=record["speed_scale"],
                )
                ctx.checkpoint()
                end = model.fk(np.asarray(self.arm.joint_states().position, dtype=float))[:3, 3]
                if (end - entrance) @ inward >= 0 or np.linalg.norm(end - target) > place_motion.END_TOL:
                    raise place_motion.Refused("the open hand did not reach the saved pre-grasp")
            log(f"Done: open hand at the saved pre-grasp {np.round(end, 3).tolist()}")
            result = dict(
                executed=True,
                target=target.tolist(),
                joints=np.asarray(path).tolist(),
                clearances=clearances,
                brim_release=released,
                gripper=opened,
            )
            self._run_save("back_out_plan", result)
            return result
        except (place_motion.Refused, collision_world.InvalidGeometry, ArmError) as error:
            raise place_motion.Refused(f"back-out stopped: {error}. {advice}") from error
        finally:
            checker.close()

    def _live_dock(self, ui_attached=False):
        """Whether the take-out guides the chair into the dock zone: the floor box (ui_line_up) only with a UI to
        show it on, the text guide whenever dock_line_up_s > 0. Otherwise one fit, refused with the advice outside."""
        c = self.cfg
        guided = (ui_attached and c.get("ui_line_up")) or c.get("dock_line_up_s", 0) > 0
        return bool(c.get("cavity_model") and c.get("dock_check") and guided)

    def _drive_by_hand(self, log):
        """Hand the chair to the joystick (the base's manual mode): the person drives while a guide shows where.
        The orchestrator puts the base in IDLE after every action, so a retry would otherwise find it stopped."""
        if self.mock:
            return
        try:
            self.base.request_mode("manual")
            log("the joystick drives the chair (base: manual)")
        except BaseError as error:  # the guide still shows; the person may enable the chair (Stop: Cancelled raises)
            log(f"could not hand the chair to the joystick ({error}): the guide shows anyway")

    def _check_dock(self, fit, log, *, refuse=True, persist=True):
        pose = dock_zone.pose_from_fit(fit)
        bounds = [self.cfg[f"dock_{axis}"] for axis in dock_zone.AXES]
        if not self.cfg["dock_check"] and all(pair is None for pair in bounds):
            record = dict(pose=dict(zip(dock_zone.AXES, pose, strict=True)), inside=None, margins=None, advice=None)
        else:
            record = dock_zone.assess(pose, bounds)
        record["check_enabled"] = self.cfg["dock_check"]
        if persist:
            log(f"dock: {json.dumps(record)}")
            self._save("last_dock.json", record)
        if refuse and record["advice"] and record["check_enabled"]:
            raise EngineError(
                "refused",
                record["advice"],
                recoverable=True,
                payload={"suggestions": [record["advice"]], "dock": record},
            )
        return record

    def _line_up_dock(self, ctx, log, topics):
        """Fit without touching the arm or planner. Use a new steady fit after confirmation."""
        cfg = self.cfg
        bounds = [cfg[f"dock_{axis}"] for axis in dock_zone.AXES]
        ui = getattr(ctx, "dock_ui", None)
        floor_box = bool(ui is not None and cfg.get("ui_line_up"))
        guide = dock_guide.Guide(
            time.monotonic(),
            cfg["line_up_timeout_s"] if floor_box else cfg["dock_line_up_s"],
            bounds,
            cfg["agree_m"],
            cfg["agree_deg"],
            back_up_m=cfg.get("dock_back_up_m", 0.0),
        )
        stillness = dock_guide.ChairStillness()
        shown = None

        def observe_odometry(msg):
            pose = msg.pose.pose
            q = pose.orientation
            yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            stillness.observe(time.monotonic(), pose.position.x, pose.position.y, yaw)

        self.create_action_subscription(Odometry, ODOM_TOPIC, observe_odometry, qos_profile_sensor_data)

        def show(message):
            nonlocal shown
            if shown == message:
                return
            shown = message
            log(f"dock guide: {message}")
            ctx.progress("dock", 0.0, message)
            if ui is not None:
                buttons = [{"button_id": "stop", "label": "Stop"}]
                if message == dock_guide.READY:
                    buttons.insert(0, {"button_id": dock_guide.CONFIRM, "label": "Take out"})
                ui.send(message, buttons)

        warned_odom = False

        def fit_only(now):
            nonlocal warned_odom
            lost = not stillness.available(now) and (
                stillness.sample is not None or now - guide.start >= dock_guide.ODOM_START_WAIT_S
            )
            if lost and not warned_odom:
                log(f"dock guide: {dock_guide.NO_ODOMETRY}")
                warned_odom = True
            return lost

        def checkpoint():
            ctx.checkpoint()
            now = time.monotonic()
            fit_only(now)
            if guide.message == dock_guide.READY and now - guide.last_seen > guide.freshness:
                show(guide.update(now, locating=True))

        def locate(camera, frames, wait, min_span=0.0):
            checkpoint()
            start = time.monotonic()
            remaining = guide.deadline - start
            if remaining <= 0:
                return None, False, True
            try:
                loc = microwave_detection.locate(
                    self,
                    rammp_arm.FRAME,
                    topics,
                    frames,
                    min(wait, remaining),
                    cfg["agree_m"],
                    cfg["agree_deg"],
                    log,
                    camera=camera,
                    checkpoint=checkpoint,
                    min_span_s=min_span,
                    max_sample_gap_s=guide.freshness,
                )
            except microwave_detection.NotLocated as error:
                log(f"dock fit unavailable: {error}")
                fault, waiting = guide.locate_problem(time.monotonic(), error)
                return None, fault, waiting
            ctx.checkpoint()
            guide.observe_fit(time.monotonic() - start, loc.get("asked", frames))
            return loc, False, False

        show(dock_guide.LOOKING)
        try:
            camera = _goal_camera(
                self, ("scene", *topics), lambda: microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
            )
        except microwave_detection.NotLocated as error:
            log(f"dock camera unavailable: {error}")
            raise EngineError("refused", dock_guide.FAULT, recoverable=True) from error

        frames = int(cfg["frames"])
        initial = True
        stamp = None
        while time.monotonic() < guide.deadline:
            wait = cfg["timeout_s"] if initial else min(cfg["timeout_s"], guide.fit_wait)
            fit_started = time.monotonic()
            # the floor box only needs a first picture: one frame (a press takes the full fit before anything moves)
            loc, fault, waiting = locate(camera, 1 if floor_box or not initial else frames, wait)
            if loc is not None:
                new_stamp = loc.get("scene", {}).get("stamp")
                if new_stamp is not None and stamp is not None and new_stamp <= stamp:
                    loc = None
                else:
                    stamp = new_stamp
            now = time.monotonic()
            if now >= guide.deadline:
                break
            if loc is None:
                show(guide.update(now, fault=fault, locating=waiting))
                initial = False
                continue
            record = self._check_dock(loc["fit"], log, refuse=False, persist=False)
            pose = tuple(record["pose"].values())
            steady_since = min(guide.anchor[0], fit_started) if guide.anchor else fit_started
            still = stillness.still_since(now, steady_since)
            if initial and record["inside"] and still and not floor_box:
                self._save("last_dock.json", record)
                return loc, record
            if floor_box:
                done = self._dock_floor_box(ctx, log, ui, camera, topics, loc, stillness, frames)
                if done is not None:
                    return done
                floor_box = False  # no floor box after all (no TF, no UI session): the text guide
            initial = False
            press = ctx.dock_press if ui is not None else None
            ready = guide.accepts(press, now) if press is not None else False
            no_odometry = fit_only(now)
            message = guide.update(now, pose, still=still or no_odometry, fit_only=no_odometry, stamp=stamp)
            if message != shown:
                log(f"dock fit: {np.round(pose, 3).tolist()}, inside {record['inside']}, chair still {still}")
            show(message)
            if message != dock_guide.READY or (ui is not None and not ready):
                continue
            if ui is not None:
                ctx.dock_press = None
            show(dock_guide.HOLD)
            final_started = time.monotonic()
            final_frames = max(frames, dock_guide.FIT_ONLY_FRAMES) if no_odometry else frames
            final_span = dock_guide.FIT_ONLY_SPAN_S if no_odometry else 0.0
            final, fault, waiting = locate(camera, final_frames, cfg["timeout_s"], final_span)
            now = time.monotonic()
            stationary = stillness.still_since(now, final_started) or (no_odometry and fit_only(now))
            final_pose = None
            if final is not None and now < guide.deadline and stationary:
                final_record = self._check_dock(final["fit"], log, refuse=False, persist=False)
                final_pose = tuple(final_record["pose"].values())
                final_stamp = final.get("scene", {}).get("stamp")
                if (
                    final_record["inside"]
                    and (stamp is None or final_stamp is None or final_stamp > stamp)
                    and guide.steady_agreement(pose, final_pose)
                ):
                    self._save("last_dock.json", final_record)
                    return final, final_record
            log(
                f"dock fit: the check after Take out did not pass (fit {final is not None}, chair still {stationary}, "
                f"before {np.round(pose, 3).tolist()}, now "
                f"{None if final_pose is None else np.round(final_pose, 3).tolist()}): back to lining up"
            )
            # Confirmation never carries over to a different or lost dock.
            guide.update(time.monotonic(), fault=fault, locating=waiting)

        message = guide.timeout_message()
        show(message)
        raise EngineError("refused", message, recoverable=True)

    def _dock_floor_box(self, ctx, log, ui, camera, topics, loc, stillness, frames):
        """The floor box (dock_line_up.py) from the fit `loc`, until a press of Take out is confirmed by a fresh fit
        inside the zone: returns (loc, dock record). None: no floor box here (no TF or no UI), the text guide
        instead. Raises a recoverable refusal past line_up_timeout_s; Stop cancels."""
        c = self.cfg
        try:
            from . import dock_line_up  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"dock line-up: no floor box ({error!r})")
            return None
        tf, odom = dock_line_up.tf_fns(camera._tf)
        stamp = loc.get("scene", {}).get("stamp")
        T_odom_arm, T_base_arm = tf("odom", rammp_arm.FRAME, stamp), tf("base_link", rammp_arm.FRAME)
        if T_odom_arm is None or T_base_arm is None:
            log("dock line-up: no odom or base_link TF -- the text guide instead")
            return None
        bounds = [c[f"dock_{axis}"] for axis in dock_zone.AXES]
        spot = dock_line_up.DockSpot(
            loc["fit"], T_odom_arm, T_base_arm, bounds, dock_zone.TARGET, warn=self.get_logger().warning
        )
        log(f"dock line-up: the floor box, steering the opening to {list(spot.target)} in {bounds}")
        self._drive_by_hand(log)

        def fit_now(n):
            return microwave_detection.locate(
                self,
                rammp_arm.FRAME,
                topics,
                n,
                c["timeout_s"],
                c["agree_m"],
                c["agree_deg"],
                log,
                camera=camera,
                checkpoint=ctx.checkpoint,
            )

        # fits taken while the box is up (one frame each, when the chair stops somewhere new): a press then goes on
        # at once with the one taken where the chair is
        prefetch = dock_line_up.Prefetch(lambda: fit_now(1), odom, log)

        def confirm(anyway=False):
            """The press's fit: the prefetched one if the chair hasn't moved since it, else one frame now (about 3 s;
            three without odometry). Goes on if it is inside the zone (or anyway); the stillness is odometry's: the
            chair still across the fit."""
            prefetch.pause()
            chair = odom()
            final, source = prefetch.fresh(chair), "prefetched"
            if final is None:
                source = "fresh"
                try:
                    final = fit_now(1 if chair is not None else frames)
                except microwave_detection.NotLocated as error:
                    log(f"dock line-up: no fit after Take out ({error}): still lining up")
                    prefetch.resume()
                    return None, None, None
                after = odom()
                if chair is not None and (after is None or dock_line_up.moved(chair, after)):
                    log("dock line-up: the chair moved during the check after Take out: still lining up")
                    prefetch.resume()
                    return None, final["fit"], tf("odom", rammp_arm.FRAME, final.get("scene", {}).get("stamp"))
            record = self._check_dock(final["fit"], log, refuse=False, persist=False)
            pose = np.round(list(record["pose"].values()), 3).tolist()
            if anyway or record["inside"]:
                record["anyway"] = bool(anyway)
                log(
                    f"dock line-up: {'taking out anyway' if anyway else 'confirmed'}, the opening at {pose} "
                    f"(inside the zone {record['inside']}; {source} fit, {prefetch.fits} prefetched)"
                )
                self._save("last_dock.json", record)
                return (final, record), None, None
            log(f"dock line-up: after Take out the opening is at {pose}: outside the zone ({source} fit)")
            prefetch.resume()
            return None, final["fit"], tf("odom", rammp_arm.FRAME, final.get("scene", {}).get("stamp"))

        prefetch.start()
        try:
            return dock_line_up.run(
                self,
                ctx,
                ui,
                tf,
                odom,
                spot,
                c,
                microwave_detection.SAM3_IMAGE_TOPIC,
                c["line_up_timeout_s"],
                confirm,
                log,
            )
        except dock_line_up.NoUI as error:
            log(f"dock line-up: {error}")
            return None
        except TimeoutError as error:
            raise EngineError("refused", f"{error}. Nothing moved.", recoverable=True) from None
        finally:
            prefetch.stop()

    @contextmanager
    def _grab_collision_world(self, ctx, log, use_saved_scene=False, *, check_dock=False):
        """Observe the shell before HOME; keep it in cuRobo until retrieval ends."""
        c = self.cfg
        if use_saved_scene:
            metadata = collision_world.read_saved_scene(self.state_dir / "grasp_reached_scene.json")
            log("using verified static microwave scene")
            dock = {}
            if check_dock:
                if "opening_corners" in metadata:
                    fit = metadata
                    if "insertion_axis" not in fit:
                        # Legacy records retained the ordered bottom-right and bottom-left corners.
                        right, left = fit["opening_corners"][:2]
                        fit = {**fit, "insertion_axis": [left[1] - right[1], right[0] - left[0], 0.0]}
                    dock = self._check_dock(fit, log)
                else:
                    log("dock pose unavailable: saved microwave scene has no opening corners")
            with collision_world.loaded_obstacles(self.arm, metadata["obstacles"], log) as message:
                yield dict(message=message, metadata=metadata, dock=dock)
            return
        ctx.checkpoint()
        ctx.progress("microwave_model", 0.0)
        try:
            door = collision_world.read_door(c["door_geometry_file"])
            topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])
            if check_dock and self._live_dock(getattr(ctx, "dock_ui", None) is not None):
                loc, dock = self._line_up_dock(ctx, log, topics)
            else:
                loc = microwave_detection.locate(
                    self,
                    rammp_arm.FRAME,
                    topics,
                    int(c["frames"]),
                    c["timeout_s"],
                    c["agree_m"],
                    c["agree_deg"],
                    log,
                    checkpoint=ctx.checkpoint,
                )
                dock = self._check_dock(loc["fit"], log) if check_dock else {}
            self._run_save("cavity_locate", loc)  # the fit and its frame: depth, SAM3 mask, K, camera pose
            height_offset = float(c.get("cavity_height_offset_m", 0.0))
            if height_offset:
                log(f"oven height: the fit moved {height_offset * 100:+.1f} cm (cavity_height_offset_m)")
                loc = {**loc, "fit": microwave_detection.raised(loc["fit"], height_offset)}
            ctx.checkpoint()
            ui = getattr(ctx, "dock_ui", None)
            if check_dock and ui is not None and self._live_dock(True):
                ui.moving(UI_MOVING["pick_from_microwave"])
            oven = place_motion.Oven(loc["fit"])
            outer = collision_world.fixed_outer_bounds(
                microwave_detection.OPENING,
                c["microwave_panel_width_m"],
                c["microwave_border_m"],
                c["microwave_wall_m"],
            )
            cavity = bool(c["cavity_model"])
            if cavity:
                if c["cavity_heading"] not in ("oven", "home"):
                    raise ValueError(f"cavity_heading must be 'oven' or 'home', not {c['cavity_heading']!r}")
                # the planner's padding and gripper spheres (_cavity_grasp, _cavity_world), read before anything moves
                padding, robot_yaml, no_pad = collision_world.planner_settings(c["planner_config"])
                planner = dict(padding=padding, no_pad=no_pad, spheres=collision_world.robot_spheres(robot_yaml))
                # true size: what the PyBullet check measures against, and (padded as usual) cuRobo's world until
                # the take-out knows its hand pose and pushes the compensated one (_cavity_world)
                boxes = collision_world.cavity_boxes(
                    oven,
                    microwave_detection.OPENING,
                    microwave_detection.DEPTH,
                    microwave_detection.RECESS,
                    microwave_detection.FLOOR,
                    outer,
                    c["microwave_wall_m"],
                )
            else:
                boxes = collision_world.shell_boxes(
                    oven,
                    outer,
                    microwave_detection.OPENING,
                    microwave_detection.DEPTH,
                    microwave_detection.RECESS,
                    c["microwave_wall_m"],
                )
            door_box = collision_world.door_box(
                oven,
                door,
                c["door_open_angle_deg"],
                c["door_alignment_m"],
                c["door_alignment_deg"],
                microwave_detection.OPENING,
                outer,
                microwave_detection.RECESS,
            )
            boxes.append(door_box)
            metadata = dict(
                outer_bounds=outer,
                opening_corners=loc["fit"]["opening_corners"],
                insertion_axis=loc["fit"]["insertion_axis"],
                door_file=c["door_geometry_file"],
                door_angle_deg=c["door_open_angle_deg"],
                door_angle_source="configured assumption",
                door_registration="door right surface aligned to cavity left edge at 90 degrees",
                exterior_source="configured dimensions: right panel, top/bottom border, left wall",
                panel_width_m=c["microwave_panel_width_m"],
                border_m=c["microwave_border_m"],
                home_source="configured take-out wrist view",
                obstacles=boxes,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise collision_world.InvalidGeometry(f"microwave collision model unavailable: {error}") from error
        self._save("last_microwave_scene.json", metadata)
        log(
            "microwave collision model: "
            + ("the whole cavity, true size, padded" if cavity else "shell, control panel, left door")
        )
        ctx.checkpoint()
        with collision_world.loaded_obstacles(self.arm, boxes, log) as message:
            scene = dict(message=message, metadata=metadata, dock=dock)
            if cavity:
                scene["cavity"] = dict(oven=oven, outer=outer, door_box=door_box, fit=loc["fit"], door=door, **planner)
            yield scene

    def _anchor_to_glass(self, scene, rim, log):
        """Put the cavity model's glass where the wrist camera measured it round the container (rim's glass_z, from the
        view pose): the scene camera's fit sets the height only until then. It supersedes cavity_height_offset_m (on
        12-11 the fit was within 0.5 cm of the wrist's glass, so the robot's -2.1 cm put the model 2 cm low and the
        brim check refused). The fit's place and heading stay; the true-size boxes and the door go to cuRobo again
        and the clearance check is rebuilt with them. Not measured: the fit stays (logged). More than
        cavity_glass_tol off the fit: refused (the two cameras disagree)."""
        cav, c = scene["cavity"], self.cfg
        glass = rim.get("glass_z")
        model_glass = float(cav["oven"].floor_z)
        if glass is None or not np.isfinite(glass):
            why = (rim.get("glass_z_info") or {}).get("why", "no measurement")
            log(f"cavity model: the scene camera's height kept (glass {model_glass:.4f} m): {why}")
            return
        dz = float(glass) - model_glass
        record = dict(glass_z=round(float(glass), 4), fit_glass_z=round(model_glass, 4), moved_m=round(dz, 4))
        self._run_save("glass", record)
        if abs(dz) > float(c["cavity_glass_tol"]):
            raise place_motion.Refused(
                f"the wrist camera puts the microwave's glass {dz * 100:+.1f} cm off the scene camera's fit (more "
                f"than {c['cavity_glass_tol'] * 100:.0f} cm): a wrong microwave fit -- not reaching in"
            )
        fit = microwave_detection.raised(cav["fit"], dz)
        oven = place_motion.Oven(fit)
        boxes = collision_world.cavity_boxes(
            oven,
            microwave_detection.OPENING,
            microwave_detection.DEPTH,
            microwave_detection.RECESS,
            microwave_detection.FLOOR,
            cav["outer"],
            c["microwave_wall_m"],
        )
        door_box = collision_world.door_box(
            oven,
            cav["door"],
            c["door_open_angle_deg"],
            c["door_alignment_m"],
            c["door_alignment_deg"],
            microwave_detection.OPENING,
            cav["outer"],
            microwave_detection.RECESS,
        )
        boxes.append(door_box)
        scene["message"] = collision_world.install_obstacles(self.arm, collision_world.planner_boxes(boxes))
        cav.update(fit=fit, oven=oven, door_box=door_box)
        scene["metadata"] = {**scene["metadata"], "opening_corners": fit["opening_corners"], "obstacles": boxes}
        scene["metadata"]["glass_source"] = "wrist camera round the container"
        if "rebuild_checker" in scene:
            scene["rebuild_checker"](boxes)
        self._save("last_microwave_scene.json", scene["metadata"])
        log(
            f"cavity model: moved {dz * 100:+.1f} cm to the glass the wrist camera measured ({float(glass):.4f} m; "
            f"the scene camera's fit {model_glass:.4f} m)"
        )

    def _cavity_world(self, scene, comp_down, comp_up, log):
        """Make cuRobo's boxes the cavity with its floor lowered by comp_down and ceiling raised by comp_up, pre-shrunk
        by the planner's padding (so cuRobo sees it unpadded), the door padded as usual: they replace the true-size
        ones (set_obstacles; the scene's loaded_obstacles still clears them at its end). Returns its message."""
        c, cav = self.cfg, scene["cavity"]
        padding = cav["padding"]
        boxes = collision_world.cavity_boxes(
            cav["oven"],
            microwave_detection.OPENING,
            microwave_detection.DEPTH,
            microwave_detection.RECESS,
            microwave_detection.FLOOR,
            cav["outer"],
            c["microwave_wall_m"],
            comp_down,
            comp_up,
        )
        # under the names the planner holds them by: its no_pad_names are matched on those
        pushed = collision_world.pre_shrink(
            collision_world.planner_boxes(boxes), padding, cav["no_pad"]
        ) + collision_world.planner_boxes([cav["door_box"]])
        self._save(  # before it is sent: a refusal keeps what was asked
            CAVITY_OBSTACLES_FILE,
            dict(obstacles=pushed, sphere_compensation_m=[comp_down, comp_up], planner_padding_m=padding),
        )
        message = collision_world.install_obstacles(self.arm, pushed)
        log(
            f"cavity for cuRobo: floor -{comp_down * 100:.1f} cm, ceiling +{comp_up * 100:.1f} cm, unpadded via "
            f"-{padding * 100:.0f} cm per side ({message})"
        )
        return message

    def _cavity_grasp(self, model, q0, rim, scene, c, log):
        """The take-out's grasp with the whole cavity modelled: (cand, cfg, info).

        The tool goes to the brim's height the wrist camera measured (brim_yolo: the median height of the brim mask's
        depth, rim_detection.brim_height) plus cavity_brim_offset_m; with cavity_brim_source "model", or when the
        height wasn't measured, to cavity_brim_height_m over the model's glass. Either is refused more than
        cavity_brim_tol off the model's. The detection gives the brim's front (x, y). The hand pitched
        cavity_pitch_deg nose-down with the gripper closed to cavity_grip_open, the line in along the oven's axis. The
        hull of that hand must fit between the glass and the ceiling there with cavity_margin, and the brim between
        the fingertips with 1 cm to spare; otherwise refused. Then cuRobo's world becomes the cavity
        compensated for its spheres at this hand pose (_cavity_world), and every in-cavity path is checked at this
        finger opening and closed."""
        oven = scene["cavity"]["oven"]
        glass_z = float(oven.floor_z)
        ceiling_z = float(oven.b0[2] + microwave_detection.OPENING[1])
        brim_height = float(c["cavity_brim_height_m"])
        lift_pitch = float(c["cavity_lift_pitch_deg"])
        if not np.isfinite([brim_height, lift_pitch]).all() or brim_height <= 0:
            raise place_motion.Refused("cavity grasp needs a positive finite brim height and a finite lift pitch")
        model_brim_z = glass_z + brim_height
        point = np.asarray(rim["point"], dtype=float)
        source = c.get("cavity_brim_source", "model")
        if source not in ("measured", "model"):
            raise place_motion.Refused(f"cavity_brim_source {source!r}: use measured or model")
        measured = rim.get("brim_z")
        if source == "measured" and measured is not None and np.isfinite(measured):
            offset = float(c.get("cavity_brim_offset_m", 0.0))
            brim_z, used = float(measured) + offset, "measured"
            off = float(measured - model_brim_z)
            seen = f"the brim's measured height is {off * 100:+.1f} cm off"
        else:
            if source == "measured":
                why = (rim.get("brim_z_info") or {}).get("why", "no measurement")
                log(f"brim height: the model's (glass + {brim_height * 100:.1f} cm), not measured: {why}")
            brim_z, used = model_brim_z, "model"
            off = float(point[2] - model_brim_z)
            seen = f"the container's detected point is {off * 100:+.1f} cm off"
        if abs(off) > c["cavity_brim_tol"]:
            raise place_motion.Refused(
                f"{seen} the brim height the microwave model gives (glass + {brim_height * 100:.1f} cm): not standing "
                "on the glass, or a wrong microwave fit -- not reaching in"
            )
        heading = oven.n if c["cavity_heading"] == "oven" else None
        cand = take_out.grasp_pose(
            model,
            q0,
            np.r_[point[:2], brim_z],
            c["reach_in"],
            c["cavity_grasp_depth"],
            0.0,
            c["cavity_pitch_deg"],
            heading,
        )
        knuckle = float(c["cavity_grip_open"]) * GRIPPER_FULL_RAD
        q_g = model.ik(cand["target"], cand["quat"], q0)
        if q_g is None:
            raise place_motion.Refused("no arm configuration reaches the grasp pose -- not reaching in")
        extent = collision_world.hand_extent(model, q_g, knuckle, scene["cavity"]["spheres"])
        lo, hi = collision_world.tool_band(glass_z, ceiling_z, extent, c["cavity_margin"])
        z = float(cand["target"][2])
        gap = collision_world.finger_gap(model, q_g, knuckle)
        # the brim just outside the band: the tool to the band's edge when the brim still sits 1 cm inside the
        # fingertips there (a tall container's brim near the ceiling: 12-11's tool was 0.3 mm under the band's top)
        slack = gap / 2 - collision_world.BRIM_THICKNESS / 2 - 0.01
        shift = (hi - 0.0005 - z) if z > hi else (lo + 0.0005 - z) if z < lo else 0.0
        if shift and abs(shift) <= slack:
            log(
                f"cavity grasp: the tool {shift * 100:+.1f} cm off the brim, to fit the band (fingertip slack "
                f"{slack * 100:.1f} cm)"
            )
            cand = take_out.grasp_pose(
                model,
                q0,
                np.r_[point[:2], brim_z + shift],
                c["reach_in"],
                c["cavity_grasp_depth"],
                0.0,
                c["cavity_pitch_deg"],
                heading,
            )
            q_g = model.ik(cand["target"], cand["quat"], q0)
            if q_g is None:
                raise place_motion.Refused("no arm configuration reaches the grasp pose -- not reaching in")
            z = float(cand["target"][2])
        else:
            shift = 0.0
        info = dict(
            glass_z=round(glass_z, 4),
            ceiling_z=round(ceiling_z, 4),
            brim_z=round(brim_z, 4),
            brim_source=used,
            model_brim_z=round(model_brim_z, 4),
            measured_brim_z=None if measured is None else round(float(measured), 4),
            detected_point_minus_brim_m=round(float(point[2] - model_brim_z), 4),
            pitch_deg=float(c["cavity_pitch_deg"]),
            lift_pitch_deg=lift_pitch,
            grip_open=float(c["cavity_grip_open"]),
            fingertip_gap_m=round(gap, 4),
            hull_down_up_m=[round(extent[0], 4), round(extent[1], 4)],
            spheres_down_up_m=[round(extent[2], 4), round(extent[3], 4)],
            tool_band_m=[round(lo, 4), round(hi, 4)],
            tool_z=round(z, 4),
            tool_minus_brim_m=round(z - brim_z, 4),
        )
        log(f"cavity grasp: {json.dumps(info)}")
        self._run_save("cavity_grasp", info)
        if not lo <= z <= hi:
            raise place_motion.Refused(
                f"the hand does not fit the cavity at the brim: the tool would be at {(z - glass_z) * 100:.1f} cm "
                f"over the glass, the hand needs {(lo - glass_z) * 100:.1f}..{(hi - glass_z) * 100:.1f} cm -- not "
                "reaching in"
            )
        if gap / 2 - collision_world.BRIM_THICKNESS / 2 < 0.01:
            raise place_motion.Refused(
                f"the fingertips are {gap * 1000:.0f} mm apart at cavity_grip_open {c['cavity_grip_open']:.2f}: too "
                "close round the brim -- not reaching in"
            )
        comp = collision_world.sphere_compensation(extent)
        info["sphere_compensation_m"] = [round(comp[0], 4), round(comp[1], 4)]
        scene["message"] = self._cavity_world(scene, comp[0], comp[1], log)
        # in state_dir: the plan's microwave_collision_model is the true-size one
        info["planner_obstacles"] = CAVITY_OBSTACLES_FILE
        scene["fingers"] = (knuckle, True)

        def grip_measured(position):
            # Use the reported aperture during insertion and the reported closure during lift and retreat.
            # Also check full closure in case the fingers finish closing.
            scene["fingers"] = (float(position) * GRIPPER_FULL_RAD, True)

        c = {
            **c,
            "grip_open": float(c["cavity_grip_open"]),
            "take_lift": float(c["cavity_lift"]),
            "lift_pitch_deg": lift_pitch,
            "grip_measured": grip_measured,
        }
        # Remaining downward fingertip slack (keeping the brim >= 1 cm inside the fingertips and tool_z >= lo + 0.5 mm)
        # so plan_cavity_take_out can nudge the tool down slightly if the nose-up lift grazes microwave_top.
        cand = {**cand, "ceiling_z_slack_m": max(0.0, min(z - (lo + 0.0005), slack + shift))}
        return cand, c, info

    def _oven_obstacles(self, ctx, log):
        """Locate the oven and build its local and planner obstacle boxes."""
        c = self.cfg

        # 2. locate
        ctx.progress("locate", 0.0)
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])
        camera = _goal_camera(
            self, ("scene", *topics), lambda: microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
        )
        loc = microwave_detection.locate(
            self,
            rammp_arm.FRAME,
            topics,
            int(c["frames"]),
            c["timeout_s"],
            c["agree_m"],
            c["agree_deg"],
            log,
            camera=camera,
            extra_prompt=c["microwave_prompt"],
        )
        oven = place_motion.Oven(loc["fit"])
        log(
            f"microwave: point {np.round(oven.point, 3).tolist()}, axis {np.round(oven.n[:2], 3).tolist()}, glass z "
            f"{oven.floor_z:.3f} (the frame nearest the median of {loc['frames']} of {loc['detected']}, "
            f"within {loc['spread_m'] * 100:.1f} cm, {loc['spread_deg']:.1f} deg)"
        )

        # 3. obstacles
        ctx.progress("obstacles", 0.0)
        shot = loc["body"]  # the locate's frame of SAM3's "microwave" (the oven's body)
        boxes, curobo_boxes, world_info = place_motion.microwave_obstacles(
            oven, shot["depth_m"], shot["K"], shot["world_T_cam"], shot["mask"]
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log(
            f"world: the microwave as one box from {world_info['points']} depth points, in oven coordinates (cm) "
            f"along {world_info['along_cm']}, across {world_info['across_cm']}, up {world_info['up_cm']}"
        )
        return oven, loc, boxes, curobo_boxes, world_info, stamp

    # -- state files -----------------------------------------------------------------------------

    def _save_plan(self, record, stamp):
        """The plan as plans/plan_<stamp>.json and last_plan.json (debug files); its path, or None when not written."""
        path = self.state_dir / "plans" / f"plan_{stamp}.json"
        self._save(f"plans/plan_{stamp}.json", record)
        self._save("last_plan.json", record)
        return path if self.cfg["debug_files"] else None

    def _save(self, name, record, keep=False):
        """`record` as state_dir/name. keep: a file an action reads back or exists to produce, always written, and a
        failed write refuses. Otherwise a diagnostic file: written only with debug_files, and a failed write is
        logged, never a refusal. Either way it goes into the running action's bag record, if any."""
        run = getattr(self, "_run", None)
        write = keep or self.cfg["debug_files"]
        if not write and run is None:
            return
        text = json.dumps(record, indent=1, default=_json_default)
        if write:
            try:
                path = self.state_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            except OSError as e:
                if keep:
                    raise place_motion.Refused(f"can't save {name} in {self.state_dir} ({e}) -- set state_dir") from e
                self.get_logger().warning(f"debug file {name} not saved in {self.state_dir}: {e}")
        if run is not None:  # recording hook: every save of the run, in order
            run.save_text(name, text)


def main():
    run(Capability)


if __name__ == "__main__":
    main()
