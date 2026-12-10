"""The microwave_place capability: put the held container into the open microwave, and take it out again.

  microwave_detection.py   where the microwave is, from the scene camera (SAM3 masks + depth)
  place_motion.py          planning, checking and running the arm (Walter Hsieh's place_container motion,
                           with the transit, the straight lines and the release the microwave needs)
  rim_detection.py         take_out: where the container's rim is, from the wrist camera (grab_container's SAM3
                           rim detection)
  take_out.py              take_out: planning and running the arm
  microwave_place_node.py  this action server: parameters, the actions, the plan and state files

Everything is in arm_mount (x forward, y left, z up).

Action:
  place    the tupperware, gripped by its side (after grab_container), into the open microwave:
             1. locate (microwave_detection.locate): the opening's known size fitted to SAM3's cavity mask,
                frame after frame until `frames` consecutive detected frames agree (agree_m / agree_deg);
             2. obstacles: the microwave box from SAM3's "microwave" mask and the shared open-door/body model
                from the microwave's door.json; only the side shift and transit are collision-checked;
             3. plan (place_motion.search_place): for each of side_shifts_cm (the hand moved level to its
                left first) and each of heading_offsets_deg: the side shift, the target and pre-insert pose
                reachable, the straight line in, cuRobo's level transit to the pre-insert pose;
                then check the side shift and
                the transit clear_min from the microwave box, the tilt within tilt_max_deg everywhere, the line
                in ending on the target, the line down, the release tilt and the back-out planned (none of
                them collision-checked). The first that passes wins. A dry run stops here and returns the plan
                (also written to state_dir/plans);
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
             first; a dry run stops there and returns the plan (also written to state_dir/plans).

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
  retrieve              (tupperware tap: food_container) take_out, executing (take_home_joints' view)
  place_in_microwave    (microwave tap)                  place, executing
A recoverable refusal before the arm started (no "STOPPED" in front of it) offers the same action again; anything
after the arm started is shown with Done only. Stop cancels the run (the motion in flight stops) and says what the
hand was left holding.

    ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_place ACTION=place PARAMS='{"execute": false}'
"""

import json
import time
from contextlib import ExitStack, contextmanager
from math import hypot
from pathlib import Path

import numpy as np
import rammp_arm
from capability_engine import Action, CapabilityEngine, EngineError, run
from capability_engine.base import ODOM_TOPIC
from capability_engine.driver_state import Refused as ArmRefused
from capability_ui import RunUI, cancel_own_run
from door_common import common as door_common
from microwave import constants as microwave_constants
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

from . import (
    collision_world,
    dock_guide,
    dock_zone,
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

# ROS parameter -> default.
PARAMS = {
    "allow_execute": False,
    # TEMPLATE: a place from the UI first shows a line-up guide on the camera overlay (line_up.py, the microwave open's
    # and the fridge's guide): the person drives the chair until the oven's opening sits where the user's parking of
    # 2026-12-09 had it (line_up.REF_FIT), then presses Place it (or Place anyway). Off by default; needs ramms_ui_tools
    # in the image. With it on, leave dock_line_up_s 0 (the dock zone's own live line-up). Bounds: loose, as the
    # microwave open's guide found on the chair (12-09); not measured for the place
    "ui_line_up": False,
    "ui_line_up_style": "ghost_top",  # line_up.STYLES: ghost_top (both), ghost, top, gauges, arrow
    "line_up_along_m": 0.05,
    "line_up_across_m": 0.08,
    "line_up_yaw_deg": 6.0,
    "line_up_timeout_s": 300.0,
    "scene_color_topic": "/scene_camera/color/image_raw",
    # Routes the touchscreen's place action to a test-only result without planning or commanding hardware.
    "ui_test_mode": False,
    # in mock mode: the mock cycles through MOCK_FAILURE_CYCLE[action_id] (place/take_out), holding each entry for
    # this many attempts before moving on; once every entry has had its turn (or this is 0), the mock always
    # succeeds. A per-goal override is not offered (there's no goal-level equivalent in the other engines either).
    "mock_fail_repeat": 1,
    "record_bag": True,
    "bag_frame_hz": 1.0,
    "bag_state_hz": 25.0,
    # flange face to the closed fingertips (m)
    "tip_past_tool": place_motion.TIP_PAST_TOOL,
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
    "state_dir": "/config/microwave_place",
    # microwave/open_door's shared door.json; must use the same persistent directory.
    "door_data_dir": "/microwave_data",
    # false: plan the side shift and transit against the scene's microwave box only, without door.json's door model
    "use_door_model": True,
    # place: the whole microwave from the cavity fit (collision_world): the hollow cavity and the open door at true
    # size on the arm model, every leg from the side shift to the back-out checked against them with the container in
    # the hand; cuRobo gets the compensated hollow cavity and the door. door.json supplies its size only.
    # false: the scene's microwave box and door.json's door model (use_door_model), the first motion only
    "cavity_model": True,
    "planner_config": "/config/robot/curobo/planner.yaml",
    # ... the door's opening angle (deg): assumed, not observed
    "door_open_deg": 90.0,
    # ... the oven's shell around the cavity (m): the control panel right of it, the border over and under it, the walls
    "microwave_panel_width_m": 0.127,
    "microwave_border_m": 0.0254,
    "microwave_wall_m": 0.02,
    # Retained for configuration compatibility; cavity planning uses only physical shell and door boxes.
    "door_sweep_m": 0.0,
    # place: where the chair must stand, as the located mouth in arm_mount: its centre's x (depth) and y (lateral, +
    # = left of the arm) and the heading of the oven's inward axis (yaw). Outside it the place refuses before planning
    # and says how to move the chair (dock_zone, microwave_grab's). dock_check false: recorded, never refused
    "dock_check": True,
    "dock_line_up_s": 0.0,
    "dock_back_up_m": 0.17,
    "dock_depth_m": [0.85, 0.95],
    "dock_lateral_m": [-0.30, -0.05],
    "dock_yaw_deg": [-5.0, 5.0],
    # locate: the scene camera's depth and intrinsics (the 3D detections are not used)
    "depth_topic": "/scene_camera/depth/image_rect_raw",
    "camera_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_3d",
    # detect continuously until `frames` consecutive detected frames lie within agree_m / agree_deg of their
    # median (at most timeout_s)
    "frames": 3,
    "timeout_s": 20.0,
    "agree_m": 0.01,
    "agree_deg": 2.0,
    # SAM3's prompt for the whole oven (its outside, for the obstacles)
    "microwave_prompt": "microwave",
    # the tool this far (m) over the turntable glass on the line in, then lowered from there. The slot is tight: the
    # hand's upper finger reaches 7.3 cm above the tool frame and the cavity is 17.5 cm tall, a level container hangs
    # 5.9 cm under the tool and a sagging one (place_motion.SAG_DEG) 8.6 cm. 0.09: the finger 1.2 cm under the top,
    # the level container 3.1 cm and the sagging one 0.4 cm over the glass
    "above": 0.09,
    # the line down is aimed this far (m) below the target; the contact stop ends it (0: down to line_floor, ~5 cm)
    "descent_m": 0.20,
    "release_above_m": 0.01,
    "pitch_up_deg": 0.0,
    # the container's spot this far (m) back from the turntable's middle toward the opening, along the oven's axis
    # (0.035: the reach-in then stops with the wrist camera, above the opening, 1 cm off the microwave's front face;
    # at 0.02 it was 0.6 cm, twin 2026-12-10)
    "closer": 0.035,
    # the hand's heading off the oven's axis (deg, + = left), tried in this order; the first that passes wins
    "heading_offsets_deg": [0.0],
    # before the transit, the hand moved this far (cm) level to its left (- = right), tried in this order
    # (each with every heading); the first that passes wins
    "side_shifts_cm": [3.0, -3.0, 6.0, -6.0, 9.0, -9.0],
    # the pre-insert pose's stand-off: the container's box this far (m) outside the oven's outer front (- = already in
    # the mouth), tried in this order, each with every side shift and heading; the first that passes wins
    "insert_out_m": [0.03],
    "pre_insert_back_m": 0.15,
    # the side shift and the transit: every arm and gripper link at least this far (m) from the microwave box
    "clear_min": 0.01,
    # the hand's tilt vs the start, anywhere on the transit and the lines (deg)
    "tilt_max_deg": 2.0,
    # the hand's peak speed (m/s; position control, min-jerk: about half of it on average) on the approach
    # (side shift + transit + line in, one motion) and the back-out
    "insert_speed": 0.16,
    "take_approach_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
    "take_exit_speed_scale": rammp_arm.GO_TO_SPEED_SCALE,
    "take_pullback_m": 0.05,
    # Saved viewing configuration: arm_joint_1..7 in radians, captured 2026-11-11.
    "take_home_joints": [
        -2.9723690063395423,
        0.4406113803695808,
        -0.4320526131268245,
        -2.4519407240189826,
        2.8028915598374065,
        -0.9451441529603253,
        -1.413206432450548,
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
    # take_out: whole-container detection on the wrist camera (colour, aligned depth, camera_info)
    "wrist_topics": [
        "/wrist_camera/color/image_raw",
        "/wrist_camera/depth/image_rect_raw",
        "/wrist_camera/color/camera_info",
    ],
    # SAM3 prompt: the whole container with its sleeve
    "container_prompt": "food container together with its blue sleeve",
    "sam3_threshold": 0.5,
    # Historical parameter names: agreement of whole-container masks; no rim detection.
    "rim_frames": 3,
    "rim_mask_iou": 0.85,
    "rim_timeout_s": 60.0,
    # the grasp: the tool frame this far (m) past the detected container point along the hand's heading (0: on it)
    "grasp_depth": 0.0,
    # ... and this far (m) above it: the tool's height for the pinch over the detected rim point (2026-11-03: the hand
    # placed by hand at the right height, tool z 0.332, over the rim the wrist camera found at z 0.302; +0.5 cm
    # after the first runs)
    "grasp_up": 0.035,
    # the pre-grasp pose this far (m) back from the grasp along the hand's level heading: the line in's length
    "reach_in": 0.30,
    # the gripper's opening for the reach in (0 = fully open .. 1 closed)
    "grip_open": 0.0,
    # the last this far (m) of the line in, in joint impedance (a short stop to switch); position control before it, and
    # from the gripper's close on
    "impedance_in": 0.10,
    # take_out's joint impedance: the driver's cap (kq <= 400); the place's (impedance_*, kq 80/30) let the arm sag
    # under its own weight (2026-11-03). The torque limits are the place's (impedance_torque_limit)
    "take_impedance_kq": [400.0, 400.0, 400.0, 400.0, 200.0, 200.0, 200.0],
    "take_impedance_zeta": 0.7,
    # the hand's peak speed (m/s) on that impedance part of the line in: half the approach's insert_speed
    "impedance_speed": 0.08,
    # after closing: straight up this far (m), then the place's level retract
    "take_lift": 0.03,
}
EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
PLACE = EXECUTE
TAKE_OUT = {
    "type": "object",
    "properties": {
        "execute": {"type": "boolean", "default": False},
        # where from: the microwave's settings, or the fridge's (FRIDGE_TAKE)
        "site": {"type": "string", "enum": list(SITES), "default": "microwave"},
    },
}

# The tupperware's perception classes: "food container" is the scene segmenter's class; "food_container" the same
# without its space, for a selection typed by hand (as box_opening's perception_classes)
CONTAINER_CLASSES = ["food_container", "food container"]

# The UI's buttons (the orchestrator labels them with the id): what each runs, with fixed params, and on which tapped
# class it is offered. The grab is offered on the tupperware itself and runs take_out from take_home_joints (wherever
# that viewing pose looks); the fridge site stays a direct take_out goal, not a button.
UI_ACTIONS = {
    "retrieve": ("take_out", "Grab Tupperware", {"execute": True}, CONTAINER_CLASSES),
    "place_in_microwave": ("place", "Place Tupperware in Microwave", {"execute": True}, ["microwave"]),
}
UI_TITLE = {
    "retrieve": "Grab tupperware",
    "place_in_microwave": "Place in microwave",
}
UI_MOVING = {
    "retrieve": "Grabbing the tupperware: the arm is moving.",
    "place_in_microwave": "Placing the tupperware in the microwave: the arm is moving.",
}
UI_TEST_MOVING = "Touchscreen route test running. No robot motion will be commanded."
UI_DONE = {
    "retrieve": "Holding the tupperware.",
    "place_in_microwave": "Tupperware placed in the microwave.",
}
UI_TEST_DONE = "Touchscreen test passed: request reached microwave_place. No placement was performed."
UI_RETRY = {"retrieve": "Grab Tupperware", "place_in_microwave": "Place"}
# error codes a UI action offers again (when not "STOPPED ..."): checks that refused before the arm started
UI_RETRYABLE = ("refused", "home_failed", "recording")

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (error_code,
# message), copied verbatim/near-verbatim from place_motion.py/microwave_detection.py/rim_detection.py/take_out.py's
# own Refused/NotLocated/NotDetected text. Unlike fridge/microwave, every real failure here is error_code "refused"
# (or "home_failed" for take_out's own home-motion failures) -- whether it's retryable is decided purely by the
# message starting with "STOPPED" (added by _started()/the real code once the arm has actually been commanded), so
# that's reproduced here directly in the message text rather than as a separate flag.
#
# Why both "place" and "take_out" stay a fully-separated canned branch here, unlike grab_container/microwave's
# woven mock (real pipeline run with only perception/camera swapped): both of this engine's actions plan transit
# moves with cuRobo (arm.plan_to_pose/plan_to_joints, via search_place()/take_out.plan_take_out()), and
# capability_engine.arm's mock stub for those planner actions (_plan_goal) always returns a "successful" Plan with
# NO trajectory samples ("mock: not sent"). Every real caller here checks len(plan.q) >= 2 right after planning, so
# running the real planning code under mock would deterministically hit "cuRobo returned no executable trajectory"
# every time, not a usable weave. "place" also has a second, independent blocker: run_place's descent
# (place_motion.lower()) stops on a live contact-detection monitor (a velocity reversal on /ee_state) -- the mock
# arm backend has no simulated force/contact physics at all, so that check could never pass either. Fixing this for
# real would mean teaching capability_engine/arm.py's shared mock stub to synthesize trajectory samples (and, for
# "place", simulated contact) -- a cross-engine change with a much bigger blast radius than this one capability,
# deliberately left out of scope here.
MOCK_FAILURE_CYCLE = {
    "place": (
        ("refused", "no SAM3 'microwave' mask on the scene frame"),
        ("refused", "12 depth points on SAM3's 'microwave' mask (need 40)"),
        ("refused", "cuRobo refused microwave obstacles: scene rejected"),
        ("refused", "nothing passed: shift +3 heading +0 cuRobo: no plan; shift -3 heading +0 cuRobo: no plan"),
        ("refused", "the arm is 3.4 deg from where the plan starts (max 2): re-plan"),
        ("refused", "STOPPED, nothing moved: the arm is e-stopped (fault)"),
        ("refused", "STOPPED: the approach did not complete (driver fault)"),
        (
            "refused",
            "STOPPED in the oven, holding the container: the hand is 2.1 cm / 3.0 deg from the target -- not lowering",
        ),
        (
            "refused",
            "STOPPED in the oven, holding the container, not lowering: went down 8 cm without stopping on anything",
        ),
        (
            "refused",
            "STOPPED: the hand stopped at tool z=0.210, 4 cm above where the bottom meets the table -- it "
            "hit something else; NOT letting go (holding in impedance)",
        ),
        ("refused", "STOPPED, hand NOT backed out: the gripper only opened to 0.03 (asked 0.08)"),
        ("refused", "STOPPED, gripper open, in the oven (position control): the tilt failed (driver fault)"),
        (
            "refused",
            "STOPPED, gripper open, hand NOT backed out (position control): the arm can't go straight 6 cm of 8 cm",
        ),
        ("refused", "STOPPED, gripper open: the back-out ended 3.2 cm from its planned end (max 2 cm)"),
    ),
    "take_out": (
        ("home_failed", "take-out home failed: driver fault"),
        ("home_failed", "take-out home ended 3.1 deg off target -- not detecting"),
        ("refused", "SAM3 service /sam3/segment not available within 20 s"),
        ("refused", "wrist depth (480, 640) px, SAM3's masks (480, 480) px"),
        ("refused", "no wrist camera_info"),
        ("refused", "pre-grasp is 2.4 cm / 3.0 deg off target -- not inserting"),
        ("refused", "take-out exit: cuRobo refused: no collision-free plan"),
        ("refused", "STOPPED before insertion: cuRobo approach failed (driver fault)"),
        ("refused", "STOPPED at the opening: the impedance hold ended early stop"),
        ("refused", "STOPPED in the oven, gripper open: 2.0 cm off the grasp -- not closing"),
        ("refused", "STOPPED in the oven: the gripper only closed to 0.400 -- not lifting"),
        ("refused", "STOPPED in the oven: the fingers are still moving (0.400 -> 0.450) -- not lifting"),
        ("refused", "STOPPED holding the container: local retreat endpoint tracking error"),
    ),
}


def _shared_door_model(door_file, common):
    """The recorded microwave door's shared collision boxes at its recorded open angle."""
    try:
        door = json.loads(door_file.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise place_motion.Refused(f"can't read microwave door record {door_file}: {error}") from error
    if not isinstance(door, dict) or "door_open_deg" not in door:
        raise place_motion.Refused(f"microwave door record {door_file} has no door_open_deg")
    try:
        frame = common.DoorFrame(door, float(door.get("open_sign", 1.0)))
        open_grasp_pos = frame.bodies_point(float(door["door_open_deg"]))
        boxes, info = common.door_model_boxes(door, open_grasp_pos)
    except (KeyError, TypeError, ValueError) as error:
        raise place_motion.Refused(f"microwave door record {door_file} is invalid: {error}") from error
    return door, open_grasp_pos, boxes, info


def _shared_curobo_boxes(scene_boxes, door_boxes):
    """Convert the existing scene boxes to door_common's box format and append its door model."""
    return [
        (
            box["name"],
            box["position"],
            [float(dimension) / 2 for dimension in box["dims"]],
            np.radians(float(box["rpy_deg"][2])),
        )
        for box in scene_boxes
    ] + list(door_boxes)


@contextmanager
def _place_obstacles(obstacles):
    """Report a planner transport refusal at setup as a refusal before motion."""
    with ExitStack() as stack:
        try:
            loaded = stack.enter_context(obstacles)
        except ArmRefused as error:
            raise place_motion.Refused(f"could not set microwave planner obstacles: {error}") from error
        yield loaded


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
    where = "fridge" if site == "fridge" else "microwave"
    if action_id == "take_out" and site == "any":  # the UI's one grab: wherever the tupperware is
        notes = {
            "reach": "The open hand is at the tupperware; nothing is held.",
            "close": "The gripper was closing on the tupperware: it may be holding it.",
            "lift": "The hand is holding the tupperware where it stood.",
            "retract": "The hand is holding the tupperware, part way back from where it stood.",
        }
        return notes.get(phase, "Nothing has been grasped.")
    if action_id == "take_out":
        notes = {
            "reach": f"The open hand is in the {where}; nothing is held.",
            "close": f"The gripper was closing on the container in the {where}: it may be holding it.",
            "lift": f"The hand is holding the container in the {where}.",
            "retract": f"The hand is holding the container, part way out of the {where}.",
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
def _started(what):
    """Around the part of an action that runs the arm: any refusal from it reads "STOPPED ..." (the arm may have
    moved, so a UI action never offers it again), whatever its own wording (e.g. a check after the approach)."""
    try:
        yield
    except place_motion.Refused as e:
        if str(e).startswith("STOPPED"):
            raise
        raise place_motion.Refused(f"STOPPED during the {what}: {e}") from e


class _PhaseCtx:
    """The action's ctx, remembering the last progress phase (to say what the hand holds after a stop)."""

    def __init__(self, ctx):
        self._ctx = ctx
        self.phase = ""
        self.dock_ui = None
        self.dock_press = None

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
    display_name = "Place in microwave"
    # a microwave tap offers place_in_microwave, a tupperware tap retrieve (each UI action's own perception_classes)
    perception_classes = ["microwave", *CONTAINER_CLASSES]
    required_resources = ["arm", "gripper"]
    actions = [
        Action("place", "Place the held container in the open microwave", params_schema=PLACE),
        Action("take_out", "Take the container out of the open microwave (or the fridge)", params_schema=TAKE_OUT),
        *(
            Action(ui_id, label, perception_classes=list(classes))
            for ui_id, (_, label, _, classes) in UI_ACTIONS.items()
        ),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("microwave_place", **node_kwargs)
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import Image

        # Advertise debug images while idle; retain the last result for Foxglove.
        self.sam3_overlay = self.create_publisher(
            Image, rim_detection.OVERLAY_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        microwave_constants.configure(self.cfg["door_data_dir"])
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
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
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def execute(self, action_id, params, ctx):
        if self.cfg.get("ui_test_mode", False):
            if action_id in UI_ACTIONS:
                return self._ui_run(action_id, ctx)
            if action_id != "place":
                raise EngineError(
                    "ui_test_only",
                    f"{action_id} is disabled in ui_test_mode; only the no-motion place UI test is available.",
                    recoverable=True,
                )
            message = "UI test only: place handler reached; no robot motion commanded and no placement performed."
            ctx.progress("ui_test", 100.0, message, pausable=False)
            return {"executed": False, "placed": False, "ui_test_only": True, "message": message}
        if action_id in UI_ACTIONS:
            # the whole press is one recorded run: the line-up and every retry too, not just the place it starts
            return self._recorded(action_id, UI_ACTIONS[action_id][0], params, lambda: self._ui_run(action_id, ctx))
        return self._recorded(action_id, action_id, params, lambda: self._execute_behavior(action_id, params, ctx))

    def _recorded(self, name, action_id, params, run):
        """run() inside one RunBag named `name` (state_dir/runs/), with action_id's camera; just run() when record_bag
        is off or a run is already being recorded (a UI press's own place)."""
        if not self.cfg["record_bag"] or getattr(self, "_run_bag", None) is not None:
            return run()
        # Lazy imports keep the pure planning helpers usable without ROS bag tools.
        try:
            from .bag import RecordingError, RunBag
        except ImportError as exc:
            raise EngineError("recording", f"rosbag dependencies unavailable: {exc}", recoverable=True) from exc
        c = self.cfg
        camera = (
            (c["wrist_topics"][0], c["wrist_topics"][2], c["wrist_topics"][1])
            if action_id == "take_out"
            else (microwave_detection.SAM3_IMAGE_TOPIC, c["camera_info_topic"], c["depth_topic"])
        )
        try:
            recorder = RunBag(
                self,
                self.state_dir,
                name,
                params,
                json.loads(json.dumps(c, default=_json_default)),
                camera,
                frame_hz=c["bag_frame_hz"],
                state_hz=c["bag_state_hz"],
            )
        except RecordingError as exc:
            raise EngineError("recording", str(exc), recoverable=True) from exc
        with recorder:
            self.get_logger().info(f"run bag: {recorder.path}")
            self._run_bag = recorder
            try:
                result = run()
            finally:
                self._run_bag = None
            recorder.result = json.loads(json.dumps(result, default=_json_default))
        return {**result, "bag_path": str(recorder.path), "recording_errors": list(recorder.errors)}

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
        test_place_route = self.cfg.get("ui_test_mode", False) and ui_id == "place_in_microwave"
        if self.cfg.get("ui_test_mode", False) and not test_place_route:
            message = "UI test mode only supports the Place Tupperware in Microwave no-motion test."
            ui.refuse(message)
            raise EngineError("ui_test_only", message, recoverable=True)
        if not self.mock and not self.cfg["allow_execute"] and not test_place_route:
            message = f"{title} is disabled: launch with allow_execute:=true for an attended run."
            ui.refuse(ui_text.disabled(title))
            raise EngineError("execution_disabled", message, recoverable=True)
        if site == "fridge" and not self.mock and not self.cfg["fridge_accept_unmodeled_door"]:
            message = f"{title} is disabled: {FRIDGE_DOOR_GAP}."
            ui.refuse(ui_text.fridge_unmodeled(title))
            raise EngineError("fridge_door_unmodeled", message, recoverable=True)
        if (
            action_id == "place"
            and self.cfg.get("ui_line_up", False)
            and not self.mock
            and not test_place_route
            and ui.connected is not False  # no one could press Place it
        ):
            self._line_up(run_ctx, ui)  # once per press, before the place's own locate
        while True:
            ctx.checkpoint()
            run_ctx.phase, run_ctx.dock_press = "", None
            live_dock = not self.mock and action_id == "place" and site != "fridge" and self._live_dock()
            run_ctx.dock_ui = ui if live_dock and getattr(self, "orchestrated", True) else None
            try:
                result = ui.motion(
                    UI_TEST_MOVING
                    if self.cfg.get("ui_test_mode", False) and ui_id == "place_in_microwave"
                    else dock_guide.LOOKING
                    if live_dock
                    else UI_MOVING[ui_id],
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
            done_message = UI_TEST_DONE if result.get("ui_test_only") else UI_DONE[ui_id]
            ui.done(done_message, mock=bool(result.get("mock")))
            return result

    def _line_up(self, ctx, ui):
        """Before the place: the line-up guide on the UI (line_up.run) until Place it (or Place anyway) is pressed.
        Refused (recoverable: the UI offers the place again), nothing moved, if no one presses within
        line_up_timeout_s or the scene camera has no camera_info / TF."""
        from . import line_up  # here: ramms_ui_tools is only needed with ui_line_up on

        c = self.cfg
        tolerance = line_up.Tolerance(c["line_up_along_m"], c["line_up_across_m"], c["line_up_yaw_deg"])
        try:
            line_up.run(
                self,
                ctx,
                ui,
                (c["depth_topic"], c["camera_info_topic"], c["detections_topic"]),
                c["scene_color_topic"],
                line_up.Front.from_fit(line_up.REF_FIT),
                c["ui_line_up_style"],
                tolerance,
                c["line_up_timeout_s"],
                self.get_logger().info,
            )
        except (TimeoutError, RuntimeError) as error:
            raise EngineError("refused", f"{error} -- nothing moved.", recoverable=True) from None
        finally:
            ui.hide_overlay()

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (UI_ACTIONS), each on its own tapped class (a microwave:
        place_in_microwave; the tupperware, food_container: retrieve). `place` / `take_out` stay callable directly
        (their params need setting: from the UI they would only dry-run)."""
        return [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]

    def _mock_outcome(self, action_id):
        """mock_fail_repeat's own cycle (microwave's/fridge's convention): this action_id's next MOCK_FAILURE_CYCLE
        entry, each one taken `mock_fail_repeat` attempts in a row before the next takes its turn; once every entry
        has had its turn, None forever after (the mock succeeds unconditionally, as it did before this parameter
        existed). 0 (or an empty cycle) means always None."""
        repeat = int(self.cfg["mock_fail_repeat"])
        cycle = MOCK_FAILURE_CYCLE.get(action_id, ())
        if repeat <= 0 or not cycle:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        return cycle[index] if index < len(cycle) else None

    def _execute_behavior(self, action_id, params, ctx):
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            outcome = self._mock_outcome(action_id)
            if outcome is not None:
                error_code, message = outcome
                raise EngineError(error_code, message, recoverable=True)
            ctx.progress(action_id, 100.0, "mock: nothing planned or moved")
            return {"executed": False, "mock": True}
        log = self.get_logger().info
        site = params.get("site", "microwave") if action_id == "take_out" else "microwave"
        if site not in SITES:
            raise EngineError("bad_params", f"'site' must be one of {', '.join(SITES)}, not {site!r}", recoverable=True)
        try:
            model = place_motion.Model(self.cfg["tip_past_tool"])
            if action_id == "take_out":
                return {**self._take_out(model, execute, ctx, log, site), "note": note}
            return {**self._place(model, execute, ctx, log), "note": note}
        except (place_motion.Refused, microwave_detection.NotLocated, rim_detection.NotDetected) as e:
            raise EngineError("refused", _site_words(str(e), site), recoverable=True) from e

    def _place(self, model, execute, ctx, log):
        c = {**self.cfg, "checkpoint": ctx.checkpoint}
        q0 = np.asarray(self.arm.raw_joints(), dtype=float)
        oven, loc, boxes, curobo_boxes, world_info, stamp = self._oven_obstacles(ctx, log)
        outgoing = [{**box, "name": f"microwave_place_{box['name']}"} for box in curobo_boxes]
        with _place_obstacles(door_common.planner_obstacles(self.arm, outgoing, "microwave place")) as (ok, message):
            if not ok:
                raise place_motion.Refused(f"cuRobo refused microwave obstacles: {message}")
            checker = place_motion.Checker(model, boxes)
            held = None
            try:
                if c["cavity_model"]:
                    held = place_motion.Held(model, q0)

                    def check_actual(phase, qs, carrying, fingers=True, on_floor=False):
                        return place_motion.check_route(
                            model,
                            checker,
                            held,
                            [(phase, qs, fingers, carrying, on_floor)],
                            c["clear_min"],
                            ctx.checkpoint,
                        )

                    c["check_actual"] = check_actual
                    c["prepare_candidate"] = self._cavity_candidate(model, oven, held, c, world_info, log)
                    ctx.progress("plan", 0.0)
                    cand, plan, res, attempts = place_motion.search_place(
                        self.arm, model, checker, q0, oven, c, log, held
                    )
                elif c["use_door_model"]:
                    door, open_grasp_pos, door_boxes, door_info = _shared_door_model(door_common.DOOR_FILE, door_common)
                    world_info["door_open_deg"] = door_info["open_deg"]
                    world_info["door_boxes"] = [box[0] for box in door_boxes]
                    bodies, _ = door_common.add_door_model(model.scene, model.rb, door, open_grasp_pos)
                    checker.bodies.extend(bodies)
                    # 4-5. the first heading that passes every stage
                    ctx.progress("plan", 0.0)
                    with _place_obstacles(
                        door_common.door_in_curobo(
                            self.arm, _shared_curobo_boxes(boxes, door_boxes), "microwave place transit"
                        )
                    ) as door_loaded:
                        if not door_loaded:
                            raise place_motion.Refused("cuRobo refused microwave door obstacles")
                        cand, plan, res, attempts = place_motion.search_place(
                            self.arm, model, checker, q0, oven, c, log
                        )
                else:
                    world_info["door_model"] = "off"
                    log("door model OFF (use_door_model false): side shift and transit checked against the scene box")
                    ctx.progress("plan", 0.0)
                    cand, plan, res, attempts = place_motion.search_place(self.arm, model, checker, q0, oven, c, log)
                summary, record = place_motion.summarize(
                    model, q0, loc, oven, world_info, boxes, cand, plan, res, attempts, c
                )
                path = self._save_plan(record, stamp)
                summary["plan_file"] = str(path)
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
                        c,
                        ctx,
                        log,
                        self.state_dir / "descents",
                        res,
                    )
                return {**result, "plan": summary}
            finally:
                checker.close()
                if held is not None:
                    held.close()

    def _take_out(self, model, execute, ctx, log, site="microwave"):
        """Find the nearest container-mask point, approach, insert, close, lift and retract. `site` "fridge": with the
        fridge's settings (FRIDGE_TAKE), and executing only if fridge_accept_unmodeled_door (FRIDGE_DOOR_GAP)."""
        c = self.cfg
        if site != "microwave":
            c = {**self.cfg, **{key: self.cfg[name] for key, name in FRIDGE_TAKE.items()}}
            if execute and not self.cfg["fridge_accept_unmodeled_door"]:
                raise place_motion.Refused(f"refused before anything moved: {FRIDGE_DOOR_GAP}")
            log(f"take-out from the fridge settings. WARNING: {FRIDGE_DOOR_GAP.split('. Set')[0]}")
        ctx.checkpoint()
        try:
            q0 = take_out.prepare_home(
                self.arm, c["take_home_joints"], execute, c["take_approach_speed_scale"], ctx, log
            )
        except (place_motion.Refused, ArmRefused) as error:
            raise EngineError("home_failed", _site_words(str(error), site), recoverable=True) from error
        ctx.progress("detect", 0.0)
        wrist = rim_detection.WristCamera(self, rammp_arm.FRAME, list(c["wrist_topics"]))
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
        cand = take_out.grasp_pose(model, q0, rim["point"], c["reach_in"], c["grasp_depth"], c["grasp_up"])
        ctx.progress("plan", 0.0)
        ctx.checkpoint()
        legs = take_out.plan_take_out(self.arm, model, q0, cand, c)
        T_pre = model.fk(legs["approach"][-1])
        summary = dict(
            site=site,
            home_joints=list(c["take_home_joints"]),
            approach_collision_checked=True,
            insertion_collision_checked=False,
            lift_collision_checked=False,
            exit_collision_checked=False,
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
        self._save(f"plans/{name}_{stamp}.json", dict(summary=summary, q0=q0, **legs))
        log(f"take-out plan: {json.dumps(summary)}")
        if not execute:
            log("DRY RUN -- planned, nothing commanded")
            return {"executed": False, "plan": summary}
        with _started("take-out"):
            result = take_out.run_take_out(self.arm, model, q0, cand, legs, c, ctx, log)
        return {**result, "plan": summary}

    def _oven_obstacles(self, ctx, log):
        """Locate the oven and build its local and planner obstacle boxes."""
        c = self.cfg

        # 2. locate
        ctx.progress("locate", 0.0)
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])
        if self._live_dock():
            loc, _ = self._line_up_dock(ctx, log, topics)
            ui = getattr(ctx, "dock_ui", None)
            if ui is not None:
                ui.moving(UI_TEST_MOVING if c.get("ui_test_mode", False) else UI_MOVING["place_in_microwave"])
        else:
            camera = microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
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
                extra_prompt=None if c["cavity_model"] else c["microwave_prompt"],
                checkpoint=ctx.checkpoint,
            )
            self._check_dock(loc["fit"], log)
        oven = place_motion.Oven(loc["fit"])
        log(
            f"microwave: point {np.round(oven.point, 3).tolist()}, axis {np.round(oven.n[:2], 3).tolist()}, glass z "
            f"{oven.floor_z:.3f} (the frame nearest the median of {loc['frames']} of {loc['detected']}, "
            f"within {loc['spread_m'] * 100:.1f} cm, {loc['spread_deg']:.1f} deg)"
        )

        # 3. obstacles
        ctx.progress("obstacles", 0.0)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if c["cavity_model"]:
            boxes, curobo_boxes, world_info = self._cavity_obstacles(oven)
            log(
                f"world: the cavity and the open door ({c['door_open_deg']:g} deg, {world_info['door_width_cm']} cm "
                "wide) from the fit; true-size local checks and a compensated hollow cavity in cuRobo"
            )
            return oven, loc, boxes, curobo_boxes, world_info, stamp
        shot = loc["body"]  # the locate's frame of SAM3's "microwave" (the oven's body)
        boxes, curobo_boxes, world_info = place_motion.microwave_obstacles(
            oven, shot["depth_m"], shot["K"], shot["world_T_cam"], shot["mask"]
        )
        log(
            f"world: the microwave as one box from {world_info['points']} depth points, in oven coordinates (cm) "
            f"along {world_info['along_cm']}, across {world_info['across_cm']}, up {world_info['up_cm']}"
        )
        return oven, loc, boxes, curobo_boxes, world_info, stamp

    def _live_dock(self):
        return self.cfg.get("cavity_model") and self.cfg.get("dock_check") and self.cfg.get("dock_line_up_s", 0) > 0

    def _check_dock(self, fit, log, *, refuse=True):
        """Refuse, with how to move the chair, when the located mouth is outside the dock zone (microwave_grab's
        check, the same words). `refuse` False (the live line-up): only the record."""
        record = dock_zone.assess(dock_zone.pose_from_fit(fit), [self.cfg[f"dock_{axis}"] for axis in dock_zone.AXES])
        record["check_enabled"] = bool(self.cfg["dock_check"])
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
        guide = dock_guide.Guide(
            time.monotonic(),
            cfg["dock_line_up_s"],
            bounds,
            cfg["agree_m"],
            cfg["agree_deg"],
            back_up_m=cfg.get("dock_back_up_m", 0.0),
        )
        ui = getattr(ctx, "dock_ui", None)
        stillness = dock_guide.ChairStillness()
        shown = None

        def observe_odometry(msg):
            twist = msg.twist.twist
            stillness.observe(time.monotonic(), hypot(twist.linear.x, twist.linear.y), twist.angular.z)

        self.create_action_subscription(Odometry, ODOM_TOPIC, observe_odometry, qos_profile_sensor_data)

        def show(message):
            nonlocal shown
            if shown == message:
                return
            shown = message
            log(f"dock guide: {message}")
            if ui is not None:
                buttons = [{"button_id": "stop", "label": "Stop"}]
                if message == dock_guide.READY:
                    buttons.insert(0, {"button_id": dock_guide.CONFIRM, "label": "Put in"})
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
            camera = microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
        except microwave_detection.NotLocated as error:
            log(f"dock camera unavailable: {error}")
            raise EngineError("refused", dock_guide.FAULT, recoverable=True) from error

        frames = int(cfg["frames"])
        initial = True
        stamp = None
        while time.monotonic() < guide.deadline:
            wait = cfg["timeout_s"] if initial else min(cfg["timeout_s"], guide.fit_wait)
            fit_started = time.monotonic()
            loc, fault, waiting = locate(camera, frames if initial else 1, wait)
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
            record = self._check_dock(loc["fit"], log, refuse=False)
            pose = tuple(record["pose"].values())
            steady_since = min(guide.anchor[0], fit_started) if guide.anchor else fit_started
            still = stillness.still_since(now, steady_since)
            if initial and record["inside"] and still:
                return loc, record
            initial = False
            press = ctx.dock_press if ui is not None else None
            ready = guide.accepts(press, now) if press is not None else False
            no_odometry = fit_only(now)
            message = guide.update(now, pose, still=still or no_odometry, fit_only=no_odometry, stamp=stamp)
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
            if final is not None and now < guide.deadline and stationary:
                final_record = self._check_dock(final["fit"], log, refuse=False)
                final_pose = tuple(final_record["pose"].values())
                final_stamp = final.get("scene", {}).get("stamp")
                if (
                    final_record["inside"]
                    and (stamp is None or final_stamp is None or final_stamp > stamp)
                    and guide.steady_agreement(pose, final_pose)
                ):
                    return final, final_record
            # Confirmation never carries over to a different or lost dock.
            guide.update(time.monotonic(), fault=fault, locating=waiting)

        message = guide.timeout_message()
        show(message)
        raise EngineError("refused", message, recoverable=True)

    def _cavity_obstacles(self, oven):
        """The cavity model's boxes for the located oven: (the hollow cavity and the open door at true size, for
        the arm model; the hollow cavity and the door, for cuRobo; info). The door's width and height come from
        door.json (the microwave capability's record of the closed door), its place from the fit."""
        c = self.cfg
        det = microwave_detection
        try:
            outer = collision_world.fixed_outer_bounds(
                det.OPENING, c["microwave_panel_width_m"], c["microwave_border_m"], c["microwave_wall_m"]
            )
            door = collision_world.door_box(
                oven,
                collision_world.read_door(door_common.DOOR_FILE),
                c["door_open_deg"],
                det.OPENING,
                outer,
                det.RECESS,
            )
            cavity = collision_world.cavity_boxes(
                oven, det.OPENING, det.DEPTH, det.RECESS, det.FLOOR, outer, c["microwave_wall_m"]
            )

        except (OSError, KeyError, TypeError, ValueError) as error:
            raise place_motion.Refused(
                f"can't build the microwave's collision model from the fit and {door_common.DOOR_FILE}: {error}"
            ) from error
        info = dict(
            cavity_model=True,
            door_open_deg=float(c["door_open_deg"]),
            door_width_cm=place_motion.cm(door["dims"][1]),
            boxes_true_size=[box["name"] for box in [*cavity, door]],
        )
        return [*cavity, door], [*cavity, door], info

    def _cavity_candidate(self, model, oven, held, cfg, world_info, log):
        """Prepare a hollow cuRobo world for this hand pitch and the carrying height band."""
        import sys

        det = microwave_detection
        try:
            padding, robot_yaml, no_pad = collision_world.planner_settings(cfg["planner_config"])
            spheres = collision_world.robot_spheres(robot_yaml)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise place_motion.Refused(f"cannot read the active cuRobo collision model: {error}") from error
        outer = collision_world.fixed_outer_bounds(
            det.OPENING, cfg["microwave_panel_width_m"], cfg["microwave_border_m"], cfg["microwave_wall_m"]
        )
        door = collision_world.door_box(
            oven, collision_world.read_door(door_common.DOOR_FILE), cfg["door_open_deg"], det.OPENING, outer, det.RECESS
        )
        motion = sys.modules[place_motion.__name__]

        def prepare(cand, seed):
            cand = {**cand, "target": np.asarray(cand["target"]).copy()}
            # Payload pitch is relative to the actual grab_container hand pose captured by Held.
            # Raising the candidate uses the loaded envelope, not the empty hand's brim height.
            for _ in range(3):
                cfg["checkpoint"]()
                q = model.ik(cand["target"], cand["quat"], seed)
                if q is None:
                    raise place_motion.StageFailed("height band", "no IK at the carrying pose")
                extent = collision_world.hand_extent(model, q, place_motion.GRIPPER_FULL_RAD, spheres, motion)
                payload = held.extent(model.fk(q))
                lo, hi = collision_world.tool_band(
                    oven.floor_z,
                    oven.b0[2] + det.OPENING[1],
                    extent,
                    cfg["clear_min"],
                    carrying=True,
                    payload_extent=payload,
                )
                if lo > hi:
                    raise place_motion.StageFailed(
                        "height band",
                        f"hand and held container do not fit the cavity: the tool would have to be {lo:.3f} m "
                        f"(the container's {payload[0] * 100:.1f} cm / the hand's {extent[0] * 100:.1f} cm below it) "
                        f"and {hi:.3f} m (the container's {payload[1] * 100:.1f} cm / the hand's "
                        f"{extent[1] * 100:.1f} cm above it) high, at "
                        f"{place_motion.nose_down_deg(model.fk(q)):.1f} deg nose-down",
                    )
                height = max(float(cand["target"][2]), lo)
                if height > hi:
                    raise place_motion.StageFailed("height band", "carrying height exceeds the cavity ceiling band")
                if abs(height - cand["target"][2]) < 1e-6:
                    break
                cand["target"][2] = height
            else:
                raise place_motion.StageFailed("height band", "carrying envelope did not converge")
            cand["pre"] = cand["target"] - cand["insert_m"] * cand["heading"]
            comp_down, comp_up = collision_world.sphere_compensation(extent)
            boxes = collision_world.cavity_boxes(
                oven, det.OPENING, det.DEPTH, det.RECESS, det.FLOOR, outer, cfg["microwave_wall_m"], comp_down, comp_up
            )
            keepout = [
                *place_motion.carry_keepout(
                    oven, outer, det.RECESS, det.DEPTH + cfg["microwave_wall_m"], payload, cfg["clear_min"]
                ),
                place_motion.carry_door_keepout(door, oven, payload, cfg["clear_min"]),
            ]
            pushed = collision_world.pre_shrink(
                collision_world.planner_boxes([*boxes, *keepout], "microwave_place"), padding, no_pad
            ) + collision_world.planner_boxes([door], "microwave_place")
            try:
                collision_world.install_obstacles(self.arm, pushed)
            except ValueError as error:
                raise place_motion.StageFailed("world", str(error)) from error
            record = dict(
                pitch_deg=place_motion.nose_down_deg(model.fk(q)),
                tool_band_m=[lo, hi],
                payload_extent_m=list(payload),
                sphere_compensation_m=[comp_down, comp_up],
                planner_padding_m=padding,
                planner_obstacles=pushed,
            )
            cand["cavity"] = record
            world_info.update(record)
            log(f"carrying cavity: tool band {lo:.3f}..{hi:.3f} m, pitch {record['pitch_deg']:.1f} deg")
            return cand

        return prepare

    # -- state files -----------------------------------------------------------------------------

    def _save_plan(self, record, stamp):
        path = self.state_dir / "plans" / f"plan_{stamp}.json"
        self._save(f"plans/plan_{stamp}.json", record)
        self._save("last_plan.json", record)
        return path

    def _save(self, name, record):
        try:
            path = self.state_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1, default=_json_default))
        except OSError as e:
            raise place_motion.Refused(f"can't save {name} in {self.state_dir} ({e}) -- set state_dir") from e


def main():
    run(Capability)


if __name__ == "__main__":
    main()
