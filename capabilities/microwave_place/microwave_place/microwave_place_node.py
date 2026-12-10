"""The microwave_place capability: put the held container into the open microwave, and take it out again.

  microwave_detection.py   where the microwave is, from the scene camera (SAM3's mask + depth)
  place_motion.py          the place: planning, checking and running the arm
  left_wall.py             what the place may not go left of; the chair's and its user's boxes
  stream.py                the place's streamed motions, the force watched
  ready.py                 Get Ready for Microwave: the arm to where the place starts
  fit_worker.py, plan_worker.py  the fit and the search, each in a process of its own
  rim_detection.py         take_out: where the container is, from the wrist camera
  take_out.py              take_out: planning and running the arm
  microwave_place_node.py  this action server: parameters, the actions, the plan and state files

Everything is in arm_mount (x forward, y left, z up).

Actions:
  get_ready the held container to where the place starts (ready.py), the gripper not touched.

  place    the held tupperware, from where get_ready leaves it, into the open microwave:
             1. locate (microwave_detection.locate): the opening's known size fitted to SAM3's cavity mask and depth,
                until `frames` consecutive detected frames agree (agree_m / agree_deg);
             2. plan (place_motion.search_place), at most plan_deadline_s: for each heading and reach, straight over
                to in front of the opening, straight in, down, let go, and back out; every leg checked on the arm
                model against the oven, everything more than max_left_m left of the start (the open door is there:
                left_wall), and the chair and its user. The first that passes wins. A dry run stops here and returns
                the plan (also written to state_dir/plans with debug_files on);
             3. with execute (place_motion.run_place): over, in and down as one streamed motion, the lowering at
                lowering_speed until the force says the container touched the glass; the gripper opens to
                RELEASE_OPEN while cuRobo plans the way home; then out, rising 1 cm, and home: one streamed motion.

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
insertion and lift remain local IK. Any check that fails refuses with the reason.

  take_out with `"site": "fridge"`: the same take-out with the fridge's settings (fridge_take_home_joints,
             fridge_grasp_up, fridge_reach_in). The planner has no model of the fridge, shelves
             or open door, so an executing fridge take-out is refused unless fridge_accept_unmodeled_door is true.
             Direct goals only: the UI has no fridge grab.

UI actions (one press each, fixed settings, panels with Stop on the UI bridge: capability_ui.RunUI):
  grab_from_microwave      (tupperware tap: food_container) take_out, executing (take_home_joints' view)
  get_ready_for_microwave  (microwave tap)                  get_ready, executing
  place_in_microwave       (microwave tap)                  place, executing
A recoverable refusal before the arm started (no "STOPPED" in front of it) offers the same action again; anything
after the arm started is shown with Done only. Stop cancels the run (the motion in flight stops) and says what the
hand was left holding.

    ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_place ACTION=place PARAMS='{"execute": false}'
"""

import json
import time
from contextlib import contextmanager
from math import hypot
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import Action, CapabilityEngine, EngineError, run
from capability_engine.base import ODOM_TOPIC
from capability_engine.driver_state import ArmError
from capability_engine.driver_state import Refused as ArmRefused
from capability_ui import RunUI, cancel_own_run
from microwave_common import collision_world
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

from . import (
    dock_guide,
    dock_zone,
    fit_worker,
    left_wall,
    microwave_detection,
    place_motion,
    plan_worker,
    ready,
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
    # Routes the touchscreen's place action to a test-only result without planning or commanding hardware.
    "ui_test_mode": False,
    # in mock mode: the mock cycles through MOCK_FAILURE_CYCLE[action_id] (place/take_out), holding each entry for
    # this many attempts before moving on; once every entry has had its turn (or this is 0), the mock always
    # succeeds. A per-goal override is not offered (there's no goal-level equivalent in the other engines either).
    "mock_fail_repeat": 1,
    "record_bag": False,
    # debug files: each place's plan (plans/plan_*.json, last_plan.json), each take-out's plan (plans/take_out_*.json)
    # and the last dock check (last_dock.json); false = none. Nothing reads them back
    "debug_files": False,
    "bag_frame_hz": 1.0,
    "bag_state_hz": 25.0,
    # flange face to the closed fingertips (m)
    "tip_past_tool": place_motion.TIP_PAST_TOOL,
    # take_out: held in impedance at the start of its last stretch in this long (s)
    "settle_s": 0.2,
    # take_out's joint impedance torque limits (its stiffness: take_impedance_kq)
    "impedance_torque_limit": list(rammp_arm.IMPEDANCE["torque_limit"]),
    # the lowering's speed (m/s), steady: the container meets the glass at it. At most LOWERING_MAX_MPS
    "lowering_speed": 0.015,
    # the place's streamed lines over and in, and Get Ready's pull back: m/s on average
    "stream_speed": 0.15,
    # the open hand's way out of the oven: m/s on average (1.9 x it at its fastest)
    "pull_out_speed": 0.075,
    # the run bags (record_bag) and the debug files (debug_files)
    "state_dir": "/config/microwave_place",
    # the active planner's config: the chair's and its user's collision boxes, which the place's moves keep clear of
    "planner_config": "/config/robot/curobo/planner.yaml",
    # the oven's shell around the cavity (m): the control panel right of it, the border over and under it, the walls
    "microwave_panel_width_m": 0.127,
    "microwave_border_m": 0.0254,
    "microwave_wall_m": 0.02,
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
    "timeout_s": 10.0,
    "agree_m": 0.02,
    "agree_deg": 3.0,
    # added to the located opening and its glass (m, arm_mount x, y, z): this robot's scene camera's calibration error,
    # and how low the place goes in. gen_1_5: [0, 0, -0.038], the gripper's top 5 cm under the top edge the camera sees
    "scene_offset_m": [0.0, 0.0, 0.0],
    # the tool this far (m) over the turntable glass on the line in, then lowered from there. The slot is tight: the
    # hand's upper finger reaches 7.3 cm above the tool frame and the cavity is 17.5 cm tall, a level container hangs
    # 5.9 cm under the tool and a sagging one (place_motion.SAG_DEG) 8.6 cm. 0.09: the finger 1.2 cm under the top,
    # the level container 3.1 cm and the sagging one 0.4 cm over the glass
    "above": 0.09,
    # the container's spot this far (m) back from the turntable's middle toward the opening, along the oven's axis
    "closer": 0.0,
    # the hand's heading off the oven's axis (deg, + = left), tried in this order; the first that passes wins
    "heading_offsets_deg": [0.0, 5.0, -5.0, 10.0, -10.0],
    # the pre-insert pose's stand-off: the container's box this far (m) outside the oven's outer front (- = already in
    # the mouth), tried in this order, each with every heading; the first that passes wins
    "insert_out_m": [0.03],
    # ... and this far (m) further back
    "pre_insert_back_m": 0.15,
    # m, the place moves the hand at most this far to the oven's left of where it starts
    "max_left_m": 0.02,
    # m, the lowering goes on this far under where the container should meet the glass: a touch ends it, the tool's
    # force this far (N) off what it was as the lowering began
    "touch_below_m": 0.03,
    "touch_n": 6.0,
    # after the place: home (the driver's gen_1_5 home preset, rad), at this much of cuRobo's speed
    "home_joints": [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785],
    "home_speed_scale": 0.5,
    # s, the place's search for a way in: then it refuses with why nothing passed
    "plan_deadline_s": 5.0,
    # every arm and gripper link and the held container at least this far (m) from the oven, the chair and its user,
    # and what is left of the start, on every leg
    "clear_min": 0.005,
    # the hand's tilt vs the start, anywhere on the place's way in (deg)
    "tilt_max_deg": 2.0,
    # take_out: the hand's peak speed (m/s; position control, min-jerk: about half of it on average) on its lines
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
    # under its own weight (2026-11-03). The torque limits: impedance_torque_limit
    "take_impedance_kq": [400.0, 400.0, 400.0, 400.0, 200.0, 200.0, 200.0],
    "take_impedance_zeta": 0.7,
    # the hand's peak speed (m/s) on that impedance part of the line in: half the approach's insert_speed
    "impedance_speed": 0.08,
    # after closing: straight up this far (m), then the place's level retract
    "take_lift": 0.03,
}
LOWERING_MAX_MPS = 0.03  # the container meets the turntable's glass at lowering_speed: faster is refused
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

# The UI's buttons (the touchscreen shows the id, underscores as spaces: the id IS the button's text): what each runs,
# with fixed params, and on which tapped class it is offered. The grab is offered on the tupperware itself and runs
# take_out from take_home_joints (wherever that viewing pose looks); the fridge site stays a direct take_out goal, not
# a button.
UI_ACTIONS = {
    "grab_from_microwave": ("take_out", "Grab from Microwave", {"execute": True}, CONTAINER_CLASSES),
    # the held container to the place's start pose (ready.py), so Place Tupperware in Microwave starts there
    "get_ready_for_microwave": ("get_ready", "Get Ready for Microwave", {"execute": True}, ["microwave"]),
    "place_in_microwave": ("place", "Place Tupperware in Microwave", {"execute": True}, ["microwave"]),
}
UI_TITLE = {
    "grab_from_microwave": "Grab from microwave",
    "get_ready_for_microwave": "Get ready for microwave",
    "place_in_microwave": "Place in microwave",
}
UI_MOVING = {
    "grab_from_microwave": "Grabbing the tupperware from the microwave: the arm is moving.",
    "get_ready_for_microwave": (
        "Getting ready for the microwave: the arm is bringing the tupperware to the microwave. The arm is moving."
    ),
    "place_in_microwave": "Placing the tupperware in the microwave: the arm is moving.",
}
UI_TEST_MOVING = "Touchscreen route test running. No robot motion will be commanded."
UI_DONE = {
    "grab_from_microwave": "Holding the tupperware.",
    "get_ready_for_microwave": (
        "The arm is ready at the microwave, holding the tupperware. Tap the microwave and press Place Tupperware in "
        "Microwave."
    ),
    "place_in_microwave": "Tupperware placed in the microwave.",
}
# after a place whose way home didn't pass: the hand, empty, is in front of the opening
UI_NOT_HOME = (
    " The arm couldn't find a safe way home, so it stopped in front of the microwave. Move it home before closing the "
    "door."
)
UI_TEST_DONE = "Touchscreen test passed: request reached microwave_place. No placement was performed."
UI_RETRY = {"grab_from_microwave": "Grab", "get_ready_for_microwave": "Get Ready", "place_in_microwave": "Place"}
# error codes a UI action offers again (when not "STOPPED ..."): checks that refused before the arm started
UI_RETRYABLE = ("refused", "microwave_not_found", "container_not_found", "home_failed", "recording")
RETRY_WAIT_S = 90.0  # ... for at most this long: the orchestrator cancels an action silent for 120 s

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (error_code,
# message), copied verbatim/near-verbatim from place_motion.py/microwave_detection.py/rim_detection.py/take_out.py's
# own Refused/NotLocated/NotDetected text. As in a real run, "stopped" (its message starts with "STOPPED": the arm had
# been commanded) is the one code here that isn't recoverable.
#
# Why both "place" and "take_out" stay a fully-separated canned branch here, unlike grab_container/microwave's
# woven mock (real pipeline run with only perception/camera swapped): this engine's actions plan moves
# with cuRobo (arm.plan_to_pose/plan_to_joints, via take_out.plan_take_out() and the place's way home), and
# capability_engine.arm's mock stub for those planner actions (_plan_goal) always returns a "successful" Plan with
# NO trajectory samples ("mock: not sent"). Every real caller here checks len(plan.q) >= 2 right after planning, so
# running the real planning code under mock would deterministically hit "cuRobo returned no executable trajectory"
# every time, not a usable weave. "place" also has a second, independent blocker: it streams its motions against the
# measured joints and force, which the mock arm doesn't simulate. Fixing this for real would mean teaching
# capability_engine/arm.py's shared mock stub to synthesize trajectory samples (and, for "place", the stream's feedback)
# -- a cross-engine change with a much bigger blast radius than this one capability, deliberately left out of scope
# here.
MOCK_FAILURE_CYCLE = {
    "place": (
        ("refused", "SAM3 service /perception/sam3/detect not available within 2 s"),
        ("refused", "can't see inside the microwave in 4 frames: is its door open?"),
        ("refused", "no way in found in 5 s: transit: the arm can't go straight to the opening (40% of the way)"),
        (
            "refused",
            "no way in found: the way in goes left of where the arm starts, and it only moves right: route: line in "
            "clearance 0.1 cm < 0.5 (the container vs left_of_start_door_5)",
        ),
        ("refused", "the arm is 3.4 deg from where the plan starts (max 1): re-plan"),
        (
            "stopped",
            "STOPPED holding the container: approach: force 13.1 N off its start at 62% -- stopped, HOLDING HERE",
        ),
        (
            "stopped",
            "STOPPED in the oven, holding the container, not let go: route: opening clearance 0.2 cm < 0.5 "
            "(arm_robotiq_85_left_finger_tip_link vs microwave_top)",
        ),
        ("stopped", "STOPPED, hand NOT backed out: the gripper only opened to 0.80 (asked 0.50)"),
        (
            "stopped",
            "STOPPED, gripper open, hand NOT backed out: back-out: the arm can't go straight 6 cm of 8 cm",
        ),
        (
            "stopped",
            "STOPPED, gripper open, on the way out: out and home: force 14.2 N off its start at 30% -- stopped, "
            "HOLDING HERE",
        ),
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
    if action_id == "get_ready":
        return "The hand is still holding the container, where it stopped."
    notes = {
        "approach": "The hand is holding the container, in front of or in the microwave.",
        "open": "The container is on the turntable; the gripper may be open, still in the microwave.",
        "back-out": "The container is in the microwave; the open hand is on its way out.",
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
    # a microwave tap offers get_ready_for_microwave and place_in_microwave, a tupperware tap grab_from_microwave (each
    # UI action's own perception_classes)
    perception_classes = ["microwave", *CONTAINER_CLASSES]
    required_resources = ["arm", "gripper"]
    actions = [
        Action("place", "Place the held container in the open microwave", params_schema=PLACE),
        Action("take_out", "Take the container out of the open microwave (or the fridge)", params_schema=TAKE_OUT),
        Action("get_ready", "Bring the held container to where the place starts", params_schema=EXECUTE),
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
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
        self.cfg["take_gains"] = {
            "kq": [float(v) for v in self.cfg["take_impedance_kq"]],
            "zeta": float(self.cfg["take_impedance_zeta"]),
            "torque_limit": [float(v) for v in self.cfg["impedance_torque_limit"]],
        }
        self.state_dir = Path(self.cfg["state_dir"])
        if not self.mock:
            fit_worker.start()  # seconds to come up: before the first place asks for it
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def execute(self, action_id, params, ctx):
        # "false" in quotes is a true string: it must not move the arm
        if not isinstance(params, dict) or not isinstance(params.get("execute", False), bool):
            raise EngineError("bad_params", f"'execute' must be true or false, not {params!r}")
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
            ctx.progress("ui_test", 1.0, message, pausable=False)
            return {"executed": False, "placed": False, "ui_test_only": True, "message": message}
        if action_id in UI_ACTIONS:
            return self._ui_run(action_id, ctx)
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
                if error.error_code == "arm_error":
                    ui.error(ui_text.unexpected(error.__cause__, hand))
                    raise
                if error.recoverable and error.error_code in UI_RETRYABLE and not message.startswith("STOPPED"):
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
            done_message = UI_TEST_DONE if result.get("ui_test_only") else UI_DONE[ui_id]
            if result.get("not_home"):
                done_message += UI_NOT_HOME
            ui.done(done_message, mock=bool(result.get("mock")))
            return result

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (UI_ACTIONS), each on its own tapped class (a microwave:
        get_ready_for_microwave and place_in_microwave; the tupperware, food_container: grab_from_microwave). `place`,
        `take_out` and `get_ready` stay callable directly (their params need setting: from the UI they would only
        dry-run). One that would only refuse (_ui_run: motion off, or the touchscreen test) is there, not available."""
        offered = [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]
        for a in offered:
            if self.cfg.get("ui_test_mode", False):
                if a.action_id != "place_in_microwave":
                    a.available, a.reason = False, "Touchscreen test: only Place Tupperware in Microwave runs."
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
            raise EngineError("bad_params", f"'site' must be one of {', '.join(SITES)}, not {site!r}")
        try:
            model = place_motion.Model(self.cfg["tip_past_tool"])
            if action_id == "take_out":
                return {**self._take_out(model, execute, ctx, log, site), "note": note}
            if action_id == "get_ready":
                return {**self._get_ready(model, execute, ctx, log), "note": note}
            return {**self._place(model, execute, ctx, log), "note": note}
        except place_motion.Refused as e:
            stopped = str(e).startswith("STOPPED")  # with the arm part way: trying again can't succeed from there
            raise EngineError(
                "stopped" if stopped else "refused", _site_words(str(e), site), recoverable=not stopped
            ) from e
        except microwave_detection.NotLocated as e:
            raise EngineError("microwave_not_found", _site_words(str(e), site), recoverable=True) from e
        except rim_detection.NotDetected as e:
            raise EngineError("container_not_found", _site_words(str(e), site), recoverable=True) from e
        except ArmError as e:  # an e-stop, control taken, the driver gone
            raise EngineError("arm_error", str(e), recoverable=False) from e

    def _get_ready(self, model, execute, ctx, log):
        """get_ready (ready.py): the held container to the place's start pose, planned and checked first. The gripper is
        not touched. Refused before moving: the reason (the UI offers it again). A move that fails once started holds
        where the arm is ("STOPPED ...")."""
        from capability_engine.arm import HOLD_LEVEL
        from capability_engine.arm import Refused as DriverRefused
        from scipy.spatial.transform import Rotation

        def fk(q):
            T = model.fk(q)
            return T[:3, 3], Rotation.from_matrix(T[:3, :3])

        ctx.progress("ready", 0.0, pausable=False)
        pulled = execute and ready.reaching(fk, self.arm.raw_joints())
        if pulled:
            place_motion.pull_back(self.arm, model, ready.pulled_back_x(fk), self.cfg, log)
        try:
            legs = ready.plan(self.arm, fk, HOLD_LEVEL, log)
        except ready.NotReady as e:
            if pulled:
                raise place_motion.Refused(f"STOPPED after coming straight back, holding the container: {e}") from e
            raise place_motion.Refused(f"{e} -- nothing moved") from e
        if not execute:
            return {"executed": False, "legs": [name for name, _, _ in legs]}
        for k, (name, leg, scale) in enumerate(legs):
            ctx.checkpoint()
            ctx.progress("ready", k / len(legs), name, pausable=False)
            try:
                res = self.arm.execute_joint_trajectory(
                    rammp_arm.JOINTS, zip(leg.t, leg.q, leg.qd, strict=True), speed_scale=scale
                )
            except DriverRefused as e:
                if k == 0 and not pulled:
                    raise place_motion.Refused(f"the driver refused the {name} ({e}) -- nothing moved") from e
                raise place_motion.Refused(f"STOPPED before the {name}, holding the container: {e}") from e
            if res.error_code != 0:
                raise place_motion.Refused(
                    f"STOPPED in the {name}, holding the container: {res.error_string or res.error_code} -- the arm "
                    "holds where it is"
                )
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        off = ready.off_deg(q)
        log(
            f"get ready: joints {np.round(np.degrees(q), 1).tolist()} deg, {off:.1f} deg off the start at most, holding"
        )
        if off > ready.END_TOL_DEG:
            raise place_motion.Refused(
                f"STOPPED {off:.1f} deg from the microwave start, holding the container -- the arm holds where it is"
            )
        return {"executed": True, "joints_deg": np.degrees(q).round(1).tolist()}

    def _place(self, model, execute, ctx, log):
        c = {**self.cfg, "checkpoint": ctx.checkpoint}
        if not 0.0 < c["lowering_speed"] <= LOWERING_MAX_MPS:
            raise place_motion.Refused(
                f"lowering_speed {c['lowering_speed']:g} m/s: must be in (0, {LOWERING_MAX_MPS:g}]: the container "
                "meets the glass at it -- nothing moved"
            )
        if not 0.0 < c["pull_out_speed"] <= place_motion.PULL_OUT_MAX_MPS:
            raise place_motion.Refused(
                f"pull_out_speed {c['pull_out_speed']:g} m/s: must be in (0, {place_motion.PULL_OUT_MAX_MPS:g}] "
                "-- nothing moved"
            )
        q0 = np.asarray(self.arm.raw_joints(), dtype=float)
        oven, loc, boxes, world_info, stamp = self._oven_obstacles(ctx, log)
        checker, held = place_motion.Checker(model, boxes), None
        try:
            held = place_motion.Held(model, q0)
            self._left_wall(model, held, q0, oven, c, checker, world_info, log)

            def check_actual(phase, qs, carrying, fingers=True, on_floor=False):
                legs = [(phase, qs, fingers, carrying, on_floor)]
                return place_motion.check_route(model, checker, held, legs, c["clear_min"], ctx.checkpoint)

            def check_home(qs, fingers):
                """The way home, empty: the oven, its door's side and the chair (not what is left of the start behind
                the door, where home itself may be)."""
                seen = SimpleNamespace(bodies=[b for b in checker.bodies if not b[1].endswith("_behind")])
                place_motion.check_route(model, seen, held, [("home", qs, fingers, False, False)], 0.0, ctx.checkpoint)

            c["check_actual"], c["check_home"] = check_actual, check_home
            c["lower_oven"] = lambda by: checker.lower("microwave_", by)
            ctx.progress("plan", 0.0, pausable=False)
            cand, plan, res, attempts = place_motion.search_place(model, checker, q0, oven, c, log, held)
            summary, record = place_motion.summarize(model, q0, loc, oven, world_info, boxes, cand, plan, res, attempts)
            path = self._save_plan(record, stamp)
            summary["plan_file"] = "" if path is None else str(path)
            log(
                f"plan: heading {cand['offset_deg']:+.0f} deg, clearance "
                + ", ".join(f"{k} {v[0]:.1f} cm" for k, v in summary["clearance_cm"].items())
                + f", tilt {summary['max_tilt_deg']:.1f} deg, over, in {cand['insert_m'] * 100:.0f} cm and down in "
                f"{summary['duration_s']['approach']:.1f} s" + ("" if path is None else f" -> {path}")
            )
            if not execute:
                log("DRY RUN -- all checks passed, nothing commanded")
                return {"executed": False, "plan": summary}
            with _started("place"):
                result = place_motion.run_place(self.arm, model, q0, oven, cand, c, ctx, log, res)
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
        """Locate the oven and build its obstacle boxes."""
        c = self.cfg
        plan_worker.start(c["tip_past_tool"])  # the search's process comes up while the oven is located

        ctx.progress("locate", 0.0)
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])
        if self._live_dock():
            loc, record = self._line_up_dock(ctx, log, topics)
            self._record_dock(record, log)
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
                checkpoint=ctx.checkpoint,
                offset_m=c["scene_offset_m"],
            )
            self._check_dock(loc["fit"], log)
        oven = place_motion.Oven(loc["fit"])
        log(
            f"microwave: point {np.round(oven.point, 3).tolist()}, axis {np.round(oven.n[:2], 3).tolist()}, glass z "
            f"{oven.floor_z:.3f} (the frame nearest the median of {loc['frames']} of {loc['detected']}, "
            f"within {loc['spread_m'] * 100:.1f} cm, {loc['spread_deg']:.1f} deg)"
        )

        ctx.progress("obstacles", 0.0)
        boxes, world_info = self._cavity_obstacles(oven)
        return oven, loc, boxes, world_info, time.strftime("%Y%m%d_%H%M%S")

    def _live_dock(self):
        return self.cfg.get("dock_check") and self.cfg.get("dock_line_up_s", 0) > 0

    def _check_dock(self, fit, log, *, refuse=True):
        """Refuse, with how to move the chair, when the located mouth is outside the dock zone (microwave_grab's
        check, the same words). `refuse` False (the live line-up, at every fit): only what it says."""
        record = dock_zone.assess(dock_zone.pose_from_fit(fit), [self.cfg[f"dock_{axis}"] for axis in dock_zone.AXES])
        record["check_enabled"] = bool(self.cfg["dock_check"])
        if refuse:
            self._record_dock(record, log)
        if refuse and record["advice"] and record["check_enabled"]:
            raise EngineError(
                "refused",
                record["advice"],
                recoverable=True,
                payload={"suggestions": [record["advice"]], "dock": record},
            )
        return record

    def _record_dock(self, record, log):
        log(f"dock: {json.dumps(record)}")
        self._save("last_dock.json", record)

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
                    offset_m=cfg.get("scene_offset_m"),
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
        """The hollow cavity's boxes at true size for the located oven, and what they are. The open door is not among
        them: left_wall keeps the place right of where it starts."""
        c = self.cfg
        det = microwave_detection
        try:
            outer = collision_world.fixed_outer_bounds(
                det.OPENING, c["microwave_panel_width_m"], c["microwave_border_m"], c["microwave_wall_m"]
            )
            cavity = collision_world.cavity_boxes(
                oven, det.OPENING, det.DEPTH, det.RECESS, det.FLOOR, outer, c["microwave_wall_m"]
            )
        except (TypeError, ValueError) as error:
            raise place_motion.Refused(f"can't build the microwave's collision model from the fit: {error}") from error
        return cavity, dict(boxes_true_size=[box["name"] for box in cavity])

    def _left_wall(self, model, held, q0, oven, cfg, checker, world_info, log):
        """What the cavity place may not touch besides the oven, added to `checker`: everything left of the start
        pose (left_wall), and the chair and its occupant (the planner's own boxes)."""
        walls, info = left_wall.walls(
            model, held, q0, oven, microwave_detection.RECESS, cfg["clear_min"], cfg["max_left_m"], cfg["checkpoint"]
        )
        try:
            padding, _, _ = collision_world.planner_settings(cfg["planner_config"])
            chair = left_wall.chair_boxes(cfg["planner_config"], padding)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise place_motion.Refused(f"cannot read the chair's collision boxes: {error}") from error
        for box in [*walls, *chair]:
            checker.bodies.append((place_motion._box_body(model, box), box["name"]))
        world_info.update(left_of_start=info, left_walls=walls)
        log(
            f"nothing goes more than {cfg['max_left_m'] * 100:g} cm left of the start: the container is "
            f"{info['container_left_edge_m'] * 100:+.1f} cm left of the opening's middle (its left edge "
            f"{microwave_detection.OPENING[0] * 50:.1f}); the open door is not modelled"
        )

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
