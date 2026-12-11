"""The microwave_place capability: put the held container into the open microwave, and take it out again.

  drive_in.py              the place on the touchscreen: the driver drives the container in, the arm sets it down
  stream.py                its streamed motion, the force watched
  microwave_detection.py   where the microwave is, from the scene camera (SAM3 masks + depth)
  place_motion.py          planning, checking and running the arm (Walter Hsieh's place_container motion,
                           with the transit, the straight lines and the release the microwave needs)
  rim_detection.py         take_out: where the container's rim is, from the wrist camera (grab_container's SAM3
                           rim detection)
  take_out.py              take_out: planning and running the arm
  microwave_place_node.py  this action server: parameters, the actions, the plan and state files

Everything is in arm_mount (x forward, y left, z up).

Actions:
  get_ready, set_down   the place on the touchscreen, with no camera (drive_in.py): the arm out in front at the height
             of the microwave; the driver drives the container in; then straight down until it stands, and let go.

  place    (direct goals only) the tupperware, gripped by its side (after grab_container), into the open microwave:
             1. locate (microwave_detection.locate): the opening's known size fitted to SAM3's cavity mask,
                frame after frame until `frames` consecutive detected frames agree (agree_m / agree_deg);
             2. obstacles: the microwave box from SAM3's "microwave" mask and the shared open-door/body model
                from the microwave's door.json; only the side shift and transit are collision-checked;
             3. plan (place_motion.search_place): for each of side_shifts_cm (the hand moved level to its
                left first) and each of heading_offsets_deg: the side shift, the target and pre-insert pose
                reachable, the straight line in, cuRobo's level transit to the pre-insert pose (refused if it
                swings any joint more than TRANSIT_TRAVEL_MAX_DEG), then on the arm model: the side shift and
                the transit clear_min from the microwave box, the tilt within tilt_max_deg everywhere, the line
                in ending on the target, the line down, the release tilt and the back-out planned (none of
                them collision-checked). The first that passes wins. A dry run stops here and returns the plan
                (also written to state_dir/plans with debug_files on);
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
             first; a dry run stops there and returns the plan (also written to state_dir/plans with debug_files on).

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
  manual_place_in_microwave  (microwave tap)  "Path is clear?", get_ready, the user drives the container in and taps
                                              Place, set_down; each executing
A recoverable refusal before the arm started (no "STOPPED" in front of it) offers the same action again; anything
after the arm started is shown with Done only. Stop cancels the run (the motion in flight stops) and says what the
hand was left holding.

    ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_place ACTION=place PARAMS='{"execute": false}'
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rammp_arm
from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_engine.driver_state import ArmError
from capability_engine.driver_state import Refused as ArmRefused
from capability_ui import PROMPT_TIMEOUT_S, STOP, STOPPED_MESSAGE, RunUI, cancel_own_run
from door_common import common as door_common
from microwave import constants as microwave_constants

from . import drive_in, microwave_detection, place_motion, rim_detection, take_out, ui_text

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
    # Routes the touchscreen's place action to a test-only result without planning or commanding hardware.
    "ui_test_mode": False,
    # in mock mode: the mock cycles through MOCK_FAILURE_CYCLE[action_id] (place/take_out), holding each entry for
    # this many attempts before moving on; once every entry has had its turn (or this is 0), the mock always
    # succeeds. A per-goal override is not offered (there's no goal-level equivalent in the other engines either).
    "mock_fail_repeat": 1,
    "record_bag": False,
    # debug files: each place's plan (plans/plan_*.json, last_plan.json), each take-out's plan
    # (plans/take_out_*.json) and the descent recording (descents/); false = none. Nothing reads them back
    "debug_files": False,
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
    # the plans (plans/, last_plan.json) and the descent recordings (descents/), with debug_files on
    "state_dir": "/config/microwave_place",
    # microwave/open_door's shared door.json; must use the same persistent directory.
    "door_data_dir": "/microwave_data",
    # false: plan the side shift and transit against the scene's microwave box only, without door.json's door model
    "use_door_model": True,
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
    # the tool this far (m) over the turntable glass at the end of the line in (the box's bottom
    # place_motion.BOX_ABOVE lower), then lowered from there; 0.075 keeps the box 2.5 cm over the
    # glass on the way in
    "above": 0.075,
    # the line down is aimed this far (m) below the target; the contact stop ends it (0: down to line_floor, ~5 cm)
    "descent_m": 0.20,
    # the container's spot this far (m) back from the turntable's middle toward the opening, along the oven's axis
    "closer": 0.02,
    # the hand's heading off the oven's axis (deg, + = left), tried in this order; the first that passes wins
    "heading_offsets_deg": [0.0],
    # before the transit, the hand moved this far (cm) level to its left (- = right), tried in this order
    # (each with every heading); the first that passes wins
    "side_shifts_cm": [3.0, -3.0, 6.0, -6.0, 9.0, -9.0],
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
    # the place the driver drives in (drive_in.py): Get Ready's pose, arm_joint_1..7 in radians, the held container in
    # front of the chair at the height it goes into the microwave at. Per robot and microwave: found by hand on gen_1_5,
    # 2026-12-10 (17.9, 3.7, -164.5, -126.0, 27.0, 77.6, -28.8 deg: the tool at x 0.75, y -0.15, z 0.33 m)
    "drive_in_joints": [0.31241, 0.06458, -2.87107, -2.19911, 0.47124, 1.35438, -0.50265],
    # ... then lowered at most this far (m), at this speed (m/s, steady: the container meets the glass at it)
    "drive_in_lower_m": 0.08,
    "drive_in_lower_speed": 0.015,
    # ... after letting go: once the driver reverses this far (m, from /base/odom), the arm retracts to "home"
    # automatically (0 disables auto-retract); waited at most this long (s)
    "drive_in_retract_m": 0.25,
    "drive_in_retract_timeout_s": 120.0,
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
    # get_ready first, then this (_ui_run)
    "manual_place_in_microwave": ("set_down", "Manual Place in Microwave", {"execute": True}, ["microwave"]),
}
UI_TITLE = {
    "retrieve": "Grab tupperware",
    "manual_place_in_microwave": "Place in microwave",
}
UI_MOVING = {
    "retrieve": "Grabbing the tupperware: the arm is moving.",
    "get_ready": "The arm is reaching out in front with the tupperware. Keep clear, and don't drive.",
    "manual_place_in_microwave": "Lowering the tupperware until it touches, then letting go. Don't drive.",
}
UI_TEST_MOVING = "Touchscreen route test running. No robot motion will be commanded."
UI_DONE = {
    "retrieve": "Holding the tupperware.",
    "manual_place_in_microwave": "Tupperware placed in the microwave. Drive straight back, slowly.",
}
UI_DONE_RETRACTED = "Tupperware placed in the microwave. The arm is home."
UI_TEST_DONE = "Touchscreen test passed: request reached microwave_place. No placement was performed."
UI_RETRY = {"retrieve": "Grab Tupperware", "manual_place_in_microwave": "Try Again"}
# the manual place's two questions: the path out in front, then the drive in
CLEAR = {"button_id": "clear", "label": "Path is clear"}
UI_ASK_CLEAR = "The arm will reach out in front of the chair with the tupperware. Is the path clear?"
PLACE_NOW = {"button_id": "place", "label": "Place"}
UI_ASK_DRIVE_IN = (
    "Drive the tupperware into the microwave and stop. Then tap Place: the arm lowers it until it touches, and lets go."
)
UI_OUT_FRONT = "The arm is out in front of the chair, holding the tupperware."
BEAT_S = 20.0  # ctx.progress while waiting on the user: the orchestrator cancels a run silent for 120 s
# error codes a UI action offers again (when not "STOPPED ..."): checks that refused before the arm started
UI_RETRYABLE = ("refused", "home_failed", "recording")
RETRY_WAIT_S = 90.0  # ... for at most this long: the orchestrator cancels an action silent for 120 s

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (error_code,
# message), copied verbatim/near-verbatim from place_motion.py/microwave_detection.py/rim_detection.py/take_out.py's
# own Refused/NotLocated/NotDetected text. As in a real run, "stopped" (its message starts with "STOPPED": the arm had
# been commanded) is the one code here that isn't recoverable.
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
    "get_ready": (
        ("stopped", "STOPPED on the way to the microwave ready pose, holding the container: MotionGenStatus.IK_FAIL"),
    ),
    "set_down": (
        (
            "refused",
            "the arm is 32 deg from the microwave ready pose: run Manual Place in Microwave again -- nothing moved",
        ),
        (
            "stopped",
            "STOPPED holding the container, not let go: lowered 8 cm without it standing on anything: is it in the "
            "microwave?",
        ),
        ("stopped", "STOPPED, hand NOT backed out: the gripper only opened to 0.80 (asked 0.50)"),
    ),
    "place": (
        ("refused", "no SAM3 'microwave' mask on the scene frame"),
        ("refused", "12 depth points on SAM3's 'microwave' mask (need 40)"),
        ("refused", "cuRobo refused microwave obstacles: scene rejected"),
        ("refused", "nothing passed: shift +3 heading +0 cuRobo: no plan; shift -3 heading +0 cuRobo: no plan"),
        ("refused", "the arm is 3.4 deg from where the plan starts (max 2): re-plan"),
        ("stopped", "STOPPED, nothing moved: the arm is e-stopped (fault)"),
        ("stopped", "STOPPED: the approach did not complete (driver fault)"),
        (
            "stopped",
            "STOPPED in the oven, holding the container: the hand is 2.1 cm / 3.0 deg from the target -- "
            "not lowering",
        ),
        (
            "stopped",
            "STOPPED in the oven, holding the container, not lowering: went down 8 cm without stopping on " "anything",
        ),
        (
            "stopped",
            "STOPPED: the hand stopped at tool z=0.210, 4 cm above where the bottom meets the table -- it "
            "hit something else; NOT letting go (holding in impedance)",
        ),
        ("stopped", "STOPPED, hand NOT backed out: the gripper only opened to 0.03 (asked 0.08)"),
        ("stopped", "STOPPED, gripper open, in the oven (position control): the tilt failed (driver fault)"),
        (
            "stopped",
            "STOPPED, gripper open, hand NOT backed out (position control): the arm can't go straight 6 cm " "of 8 cm",
        ),
        ("stopped", "STOPPED, gripper open: the back-out ended 3.2 cm from its planned end (max 2 cm)"),
    ),
    "take_out": (
        ("home_failed", "take-out home failed: driver fault"),
        ("home_failed", "take-out home ended 3.1 deg off target -- not detecting"),
        ("refused", "SAM3 service /sam3/segment not available within 20 s"),
        ("refused", "wrist depth (480, 640) px, SAM3's masks (480, 480) px"),
        ("refused", "no wrist camera_info"),
        ("refused", "pre-grasp is 2.4 cm / 3.0 deg off target -- not inserting"),
        ("refused", "take-out exit: cuRobo refused: no collision-free plan"),
        ("stopped", "STOPPED before insertion: cuRobo approach failed (driver fault)"),
        ("stopped", "STOPPED at the opening: the impedance hold ended early stop"),
        ("stopped", "STOPPED in the oven, gripper open: 2.0 cm off the grasp -- not closing"),
        ("stopped", "STOPPED in the oven: the gripper only closed to 0.400 -- not lifting"),
        ("stopped", "STOPPED in the oven: the fingers are still moving (0.400 -> 0.450) -- not lifting"),
        ("stopped", "STOPPED holding the container: local retreat endpoint tracking error"),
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
        "back_out": "The container is in the microwave; the open hand is waiting for you to back out.",
        "retract": "The container is in the microwave; the empty arm stopped on the way home.",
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

    def __init__(self, ctx, ui=None):
        self._ctx = ctx
        self.ui = ui
        self.phase = ""

    def progress(self, phase, *args, **kwargs):
        self.phase = phase
        return self._ctx.progress(phase, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


# `gripper.holding` after a take-out names the container's instance in the world state (Capability._held_name); HELD
# where it holds none (a direct goal with no selection)
HELD = "tupperware"
HELD_CLASSES = ("food_container", "food container")
# what a successful mock run leaves in the hand (HELD: _HandCtx's `held`; None: nothing), as the real action would
MOCK_HAND = {"take_out": HELD, "place": None}


class _HandCtx:
    """The action's ctx, also telling the orchestrator's world state what the hand holds as an executed run's phases
    say it (`gripper.holding`, which grab_container and box_opening refuse on): `held` from the lift (the gripper has
    closed on the brim) or from hand_closed() (a close no lift follows), nothing from the first phase after "open" or
    from the back-out (the gripper has let go).
    Written as it happens, not at the end: the base class takes no world-state write once the action is cancelled.
    A write the orchestrator does not take is logged (`warn`) and tried again at each later phase.
    `mock_hand` (MOCK_HAND): the mock's one progress call is named after its action and comes only when it succeeds;
    it says what that action leaves in the hand.
    Every other attribute, read or set, is the wrapped ctx's own (the node keeps state on its _PhaseCtx)."""

    def __init__(self, ctx, held, mock_hand=None, warn=None):
        self._ctx, self._held, self._last = ctx, held, ""
        self._want = self._said = ...  # ...: nothing to say yet
        self._mock_hand = mock_hand or {}
        self._warn = warn or (lambda text: None)

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._ctx, name, value)

    def progress(self, phase, *args, **kwargs):
        if phase in self._mock_hand:
            self._want = self._held if self._mock_hand[phase] else None
        elif phase == "lift":
            self._want = self._held
        elif phase == "back-out" or (self._last == "open" and phase != "open"):
            self._want = None
        new_phase, self._last = phase != self._last, phase
        if new_phase:  # (not at every progress call of a phase: a refused write waits on the orchestrator)
            self._tell()
        return self._ctx.progress(phase, *args, **kwargs)

    def hand_closed(self):
        """The gripper has closed on the container (for a close that no lift follows)."""
        self._want = self._held
        self._tell()

    def _tell(self):
        if self._want is ... or self._want == self._said:
            return
        if self._ctx.write_world_state(gripper={"holding": self._want}):
            self._said = self._want
        else:
            self._warn(f"the world state did not take gripper.holding = {self._want!r}: trying again at the next phase")


def _json_default(o):
    if isinstance(o, np.ndarray | np.generic):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


class Capability(CapabilityEngine):
    display_name = "Place in microwave"
    # a microwave tap offers manual_place_in_microwave, a tupperware tap retrieve (each UI action's own
    # perception_classes)
    perception_classes = ["microwave", *CONTAINER_CLASSES]
    required_resources = ["arm", "gripper"]
    actions = [
        Action("get_ready", "Reach out with the held container, to drive it into the microwave", params_schema=EXECUTE),
        Action("set_down", "Lower the container driven into the microwave until it stands", params_schema=EXECUTE),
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

    def _hand_ctx(self, params, ctx):
        """`ctx` for a run that can change what the hand holds (an executed one, or the mock's): it also tells the
        world state (_HandCtx)."""
        if not self.orchestrated:
            return ctx
        warn = self.get_logger().warning
        if self.mock:
            return _HandCtx(ctx, self._held_name(), MOCK_HAND, warn=warn)
        if bool(params.get("execute", False)) and self.cfg["allow_execute"]:
            return _HandCtx(ctx, self._held_name(), warn=warn)
        return ctx

    def _held_name(self):
        """What `gripper.holding` names after a take-out: an instance id the orchestrator knows, so it can offer the
        held object's own actions. The tapped object when that is a container; else the container in the world
        state the engine was activated with (the one seen last, of several); else HELD."""
        objects = (self.world_state_snapshot or {}).get("objects") or {}

        def is_container(instance_id):
            return (objects.get(instance_id) or {}).get("perception_class") in HELD_CLASSES

        if is_container(self.instance_id):
            return self.instance_id

        def seen(instance_id):
            stamp = objects[instance_id].get("last_seen")
            return float(stamp) if isinstance(stamp, int | float) and not isinstance(stamp, bool) else 0.0

        containers = sorted((i for i in objects if is_container(i)), key=lambda i: (seen(i), i))
        return containers[-1] if containers else HELD

    def execute(self, action_id, params, ctx):
        # "false" in quotes is a true string: it must not move the arm
        if not isinstance(params, dict) or not isinstance(params.get("execute", False), bool):
            raise EngineError("bad_params", f"'execute' must be true or false, not {params!r}")
        if self.cfg.get("ui_test_mode", False):
            if action_id in UI_ACTIONS:
                return self._ui_goal(action_id, ctx)
            if action_id not in ("place", "get_ready", "set_down"):
                raise EngineError(
                    "ui_test_only",
                    f"{action_id} is disabled in ui_test_mode; only the no-motion place UI test is available.",
                    recoverable=True,
                )
            message = "UI test only: place handler reached; no robot motion commanded and no placement performed."
            ctx.progress("ui_test", 1.0, message, pausable=False)
            return {"executed": False, "placed": False, "ui_test_only": True, "message": message}
        if action_id in UI_ACTIONS:
            return self._ui_goal(action_id, ctx)
        ctx = self._hand_ctx(params, ctx)
        if not self.cfg["record_bag"]:
            return self._execute_behavior(action_id, params, ctx)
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
                action_id,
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
            result = self._execute_behavior(action_id, params, ctx)
            recorder.result = json.loads(json.dumps(result, default=_json_default))
        return {**result, "bag_path": str(recorder.path), "recording_errors": list(recorder.errors)}

    def _ui_goal(self, ui_id, ctx):
        """_ui_run with one set of cameras for all its attempts (_goal_camera), dropped as the goal ends."""
        self._goal_cameras = {}
        try:
            return self._ui_run(ui_id, ctx)
        finally:
            self._goal_cameras = None

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole action (UI_ACTIONS) with its fixed params, under capability_ui.RunUI: a progress
        panel with Stop while it runs (Stop cancels this run: the motion in flight stops), then Done, failed or
        Stopped (saying what the hand holds). A recoverable refusal before the arm started (UI_RETRYABLE, not
        "STOPPED ...") shows its reason and offers the action again, waiting for an explicit tap; anything after the
        arm started is shown with Done only, never retried. Every final notice is shown and waited on (bounded) before
        this returns or raises.

        The manual place asks "Path is clear?" first, runs get_ready, waits for the user to drive the container in and
        tap Place, then runs set_down."""
        action_id, _, params, _ = UI_ACTIONS[ui_id]
        # the UI's grab is one action wherever the tupperware is: its notes name no place ("any"); place names the oven
        site = params.get("site", "any" if action_id == "take_out" else "microwave")
        title = UI_TITLE[ui_id]
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        test_place_route = self.cfg.get("ui_test_mode", False) and ui_id == "manual_place_in_microwave"
        if self.cfg.get("ui_test_mode", False) and not test_place_route:
            message = "UI test mode only supports the Manual Place in Microwave no-motion test."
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
        if ui_id == "manual_place_in_microwave":
            self._ask(ui, ctx, UI_ASK_CLEAR, CLEAR, "Nothing moved.")
            self._ui_step(ui, ctx, ui_id, "get_ready", params, site, UI_MOVING["get_ready"])
            try:
                self._ask(ui, ctx, UI_ASK_DRIVE_IN, PLACE_NOW, UI_OUT_FRONT)
            except Cancelled:
                if ui.user_stopped:  # RunUI.ask's Stop shows nothing: say where the arm is
                    ui.notice(f"{STOPPED_MESSAGE} {UI_OUT_FRONT}", title=f"{title}: stopped", style="warning")
                raise
        result = self._ui_step(ui, ctx, ui_id, action_id, params, site, UI_MOVING[ui_id])
        if result.get("ui_test_only"):
            done_message = UI_TEST_DONE
        elif action_id == "set_down" and result.get("retracted"):
            done_message = UI_DONE_RETRACTED
        else:
            done_message = UI_DONE[ui_id]
        ui.done(done_message, mock=bool(result.get("mock")))
        return result

    def _ui_step(self, ui, ctx, ui_id, action_id, params, site, moving):
        """`action_id` under ui's Stop panel, offering it again after a recoverable refusal before the arm started (not
        set_down: off the ready pose, its settings or no line down, it would refuse the same again)."""
        title = UI_TITLE[ui_id]

        def run(run_ctx):
            result = self.execute(action_id, dict(params), run_ctx)
            run_ctx.checkpoint()  # a Stop as the step ended (self.arm checks only until then) is a cancel, not success
            return result

        while True:
            ctx.checkpoint()
            run_ctx = _PhaseCtx(ctx, ui=ui)
            try:
                return ui.motion(
                    UI_TEST_MOVING if self.cfg.get("ui_test_mode", False) else moving,
                    lambda run_ctx=run_ctx: run(run_ctx),
                    stopped_note=lambda run_ctx=run_ctx: _hand_note(action_id, run_ctx.phase, site),
                )
            except EngineError as error:
                self.get_logger().error(f"{ui_id}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                message = _site_words(str(error), site)
                hand = _hand_note(action_id, run_ctx.phase, site)
                if error.error_code == "arm_error":
                    ui.error(ui_text.unexpected(error.__cause__, hand))
                    raise
                retryable = error.recoverable and error.error_code in UI_RETRYABLE and action_id != "set_down"
                if retryable and not message.startswith("STOPPED"):
                    ctx.progress("waiting", 0.0, "Waiting for your answer", pausable=False)
                    ask, label = ui_text.retry(str(error), site), UI_RETRY[ui_id]
                    if ui.retry(ask, label, title=f"{title}: not done", timeout_s=RETRY_WAIT_S):
                        continue
                    raise  # no UI session, no answer in time
                ui.error(ui_text.failure(str(error), site, hand))
                raise
            except Exception as error:  # Cancelled, a bug
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(error, _hand_note(action_id, run_ctx.phase, site)))
                raise

    def _ask(self, ui, ctx, message, button, left):
        """`message` with `button` and Stop, until `button` is tapped (manual_close's). Stop cancels the action (RunUI
        raises); no UI, or no tap in PROMPT_TIMEOUT_S, fails it, saying what the arm was `left` like."""
        if not ui.send(message, [button, STOP]):
            raise EngineError("no_ui", f"the manual place needs the touchscreen. {left}", recoverable=True)
        start = time.monotonic()
        while time.monotonic() - start < PROMPT_TIMEOUT_S:
            ctx.progress("wait", 0.0, f"waiting for {button['label']} on the UI", pausable=False)
            if ui._wait({button["button_id"]}, BEAT_S) == button["button_id"]:
                return
        ui.error(f"No {button['label']} tap in {PROMPT_TIMEOUT_S / 60:.0f} minutes. {left}")
        raise EngineError(
            "no_answer", f"no {button['label']} within {PROMPT_TIMEOUT_S:.0f} s. {left}", recoverable=True
        )

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (UI_ACTIONS), each on its own tapped class (a microwave:
        manual_place_in_microwave; the tupperware, food_container: retrieve). The others stay
        callable directly (their params need setting: from the UI they would only dry-run). One that would only refuse
        (_ui_run: motion off, or the touchscreen test) is there, not available."""
        offered = [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]
        for a in offered:
            if self.cfg.get("ui_test_mode", False):
                if a.action_id != "manual_place_in_microwave":
                    a.available, a.reason = False, "Touchscreen test: only Manual Place in Microwave runs."
            elif not self.mock and not self.cfg["allow_execute"]:
                a.available, a.reason = False, "Arm motion is off."
        return offered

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
                raise EngineError(error_code, message, recoverable=error_code != "stopped")
            ctx.progress(action_id, 1.0, "mock: nothing planned or moved")
            return {"executed": False, "mock": True}
        log = self.get_logger().info
        site = params.get("site", "microwave") if action_id == "take_out" else "microwave"
        if site not in SITES:
            raise EngineError("bad_params", f"'site' must be one of {', '.join(SITES)}, not {site!r}", recoverable=True)
        try:
            model = place_motion.Model(self.cfg["tip_past_tool"])
            if action_id == "take_out":
                return {**self._take_out(model, execute, ctx, log, site), "note": note}
            if action_id == "get_ready":
                return {**drive_in.get_ready(self.arm, model, self.cfg, execute, ctx, log), "note": note}
            if action_id == "set_down":
                retract_m = self.cfg.get("drive_in_retract_m", 0.0)
                watch = execute and isinstance(retract_m, int | float) and retract_m > 0.0
                odom = self._odom_watcher() if watch else None
                ui = getattr(ctx, "ui", None)
                say = ui.moving if ui is not None else None
                return {
                    **drive_in.set_down(self.arm, model, self.cfg, execute, ctx, log, odom=odom, say=say),
                    "note": note,
                }
            return {**self._place(model, execute, ctx, log), "note": note}
        except (place_motion.Refused, microwave_detection.NotLocated, rim_detection.NotDetected) as e:
            stopped = str(e).startswith("STOPPED")  # with the arm part way: trying again can't succeed from there
            code = "stopped" if stopped else "refused"
            raise EngineError(code, _site_words(str(e), site), recoverable=not stopped) from e
        except ArmError as e:  # an e-stop, control taken, the driver gone
            raise EngineError("arm_error", str(e), recoverable=False) from e

    def _odom_watcher(self):
        """Read-only action subscription on /base/odom (volatile, best-effort).
        Returns `() -> (x, y, yaw, recv_t) | None`."""
        from capability_engine.base import ODOM_TOPIC
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data

        latest = [None]

        def on_odom(msg):
            p, o = msg.pose.pose.position, msg.pose.pose.orientation
            vals = (float(p.x), float(p.y), float(o.x), float(o.y), float(o.z), float(o.w))
            if not np.isfinite(vals).all():
                return
            x, y, ox, oy, oz, ow = vals
            yaw = float(np.arctan2(2.0 * (ow * oz + ox * oy), 1.0 - 2.0 * (oy * oy + oz * oz)))
            latest[0] = (x, y, yaw, time.monotonic())

        self.create_action_subscription(Odometry, ODOM_TOPIC, on_odom, qos_profile_sensor_data)
        return lambda: latest[0]

    def _place(self, model, execute, ctx, log):
        c = self.cfg
        q0 = np.asarray(self.arm.raw_joints(), dtype=float)
        oven, loc, boxes, curobo_boxes, world_info, stamp = self._oven_obstacles(ctx, log)
        outgoing = [{**box, "name": f"microwave_place_{box['name']}"} for box in curobo_boxes]
        with door_common.planner_obstacles(self.arm, outgoing, "microwave place") as (ok, message):
            if not ok:
                raise place_motion.Refused(f"cuRobo refused microwave obstacles: {message}")
            checker = place_motion.Checker(model, boxes)
            try:
                if c["use_door_model"]:
                    door, open_grasp_pos, door_boxes, door_info = _shared_door_model(door_common.DOOR_FILE, door_common)
                    world_info["door_open_deg"] = door_info["open_deg"]
                    world_info["door_boxes"] = [box[0] for box in door_boxes]
                    bodies, _ = door_common.add_door_model(model.scene, model.rb, door, open_grasp_pos)
                    checker.bodies.extend(bodies)
                    # 4-5. the first heading that passes every stage
                    ctx.progress("plan", 0.0)
                    with door_common.door_in_curobo(
                        self.arm, _shared_curobo_boxes(boxes, door_boxes), "microwave place transit"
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
                summary["plan_file"] = "" if path is None else str(path)
                log(
                    f"plan: side shift {cand['shift_cm']:+.0f} cm, heading {cand['offset_deg']:+.0f} deg, clearance "
                    + ", ".join(f"{k} {v[0]:.1f} cm" for k, v in summary["clearance_cm"].items())
                    + f", tilt {summary['max_tilt_deg']:.1f} deg, approach (shift + transit + line in "
                    f"{cand['insert_m'] * 100:.0f} cm) in {summary['duration_s']['approach']:.1f} s"
                    + ("" if path is None else f" -> {path}")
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
                        self.state_dir / "descents" if self.cfg["debug_files"] else None,
                        res,
                    )
                return {**result, "plan": summary}
            finally:
                checker.close()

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
        wrist_topics = list(c["wrist_topics"])
        wrist = _goal_camera(
            self,
            ("wrist", *wrist_topics),
            lambda: rim_detection.WristCamera(self, rammp_arm.FRAME, wrist_topics),
        )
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

    # -- debug files -----------------------------------------------------------------------------

    def _save_plan(self, record, stamp):
        path = self._save(f"plans/plan_{stamp}.json", record)
        self._save("last_plan.json", record)
        return path

    def _save(self, name, record):
        """Write a debug file (nothing reads it back): only with debug_files on. Returns its path, or None when
        off or the write failed; a failed write is logged and the action goes on."""
        if not self.cfg["debug_files"]:
            return None
        path = self.state_dir / name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1, default=_json_default))
        except OSError as e:
            self.get_logger().warning(f"can't save {name} in {self.state_dir} ({e}); going on without it")
            return None
        return path


def main():
    run(Capability)


if __name__ == "__main__":
    main()
