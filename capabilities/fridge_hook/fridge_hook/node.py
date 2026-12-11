"""Fridge hook opening and closing through the fridge capability engine.

See the README for the default fixed-base open, the motion phases and the
parameters controlling dry runs. The node also accepts the standard open and
close goal options from the fridge engine.
"""

import contextlib
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import rammp_arm
import yaml
from capability_engine import Action, BaseError, Cancelled, CapabilityEngine, EngineError, run
from capability_engine import arm as arm_module
from capability_engine.driver_state import Refused as ArmRefused
from capability_ui import RunUI, cancel_own_run
from door_common.contact import ContactThresholds
from door_common.contact import parameter as contact_parameter

from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared_open
from fridge_hook._door import perception as shared_perception
from fridge_hook._door import timing

from . import (
    arrival,
    base_close,
    base_drive,
    close_door,
    close_library,
    close_view,
    constants,
    docking,
    guidance_overlay,
    motion,
    open_door,
    plan_library,
    planning,
    push_open,
    relocalize,
    scene_look,
    scene_taps,
    start_routine,
    ui_text,
    ui_view,
)
from .door_checks import DoorChecks
from .door_sweep import SweepBlocked
from .kinematics import Chain
from .perception import WristCamera
from .planning import Planner
from .tee_logger import TeeLogger
from .world import PlannerWorld, chair_stand_in

# Guided docking marks the wrist camera's looks with this key on the detection (the open plans from such a look as is).
WRIST_LOOK = "guided_wrist_look"

# The arm driver's contact stop (door_common.contact): while an executed action is in contact with the door it raises
# the driver's default thresholds, [16, 16, 12, 12, 4, 4, 4] N.m, to PARAMS' <action>_contact_thresholds, and puts the
# default back when the contact ends, whatever happens. The open: from the hand at the handle, before the gripper
# closes, until what follows the pull (the back-off, or the push-open) is over. The close: its arm motion. close_base:
# its push and the back-off off the door. Observe / off: the driver refuses the switch or stops nothing; either way
# the action runs as before.
CONTACT_THRESHOLDS = ("open", "close", "close_base")

COMMON = {
    "execute": {"type": "boolean", "default": False},
    "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0},
    # the base drives the wheelchair moves the plan needs (fixed distances, base_drive), instead of asking for them
    "drive_base": {"type": "boolean", "default": False},
    # ... at this speed (m/s), at most the node's base_max_speed
    "base_speed": {"type": "number", "exclusiveMinimum": 0, "default": base_drive.SPEED_DEFAULT},
}


def _schema(default):
    """JSON Schema type of a close setting from its default (None: a number or unset)."""
    if isinstance(default, bool):
        return {"type": "boolean", "default": default}
    if default is None:
        return {"type": ["number", "null"], "default": None}
    return {"type": "number", "default": default}


# ROS parameter -> default. Topics, paths and what is measured on the fridge are per robot (the fragment's params:).
PARAMS = {
    "allow_execute": False,
    "open_profile": "standard",
    "open_hook_fallback": True,
    "open_speed": 0.7,
    "close_speed": constants.CLOSE_SPEED,  # a `close` goal with no 'speed' (direct: the UI's close runs close_base)
    # the arm driver's contact thresholds (N.m, joints 1..7) while an executed open holds or pushes the door: the
    # default with the wrist's J5 and J6 at the driver's ceiling of 7. 12-06, the hook pull at 0.5: J5 5.3 and J6 5.5
    # at most over two pulls that finished (J1..J4 at most 8.8, 7.6, 6.7, 7.4; J7 0.9); two at 0.6 stopped as J6
    # passed the loose profile's 6
    "open_contact_thresholds": [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0],
    # ... during the close's arm motion: the default, with J5 and J6 left at the 6 the loose profile gave them
    # (12-06, two closes: no joint past 3.4 N.m, J6 1.4) ...
    "close_contact_thresholds": [16.0, 16.0, 12.0, 12.0, 6.0, 6.0, 4.0],
    # ... and during close_base's push (never recorded; it stops at 12 N on the hand): the same
    "close_base_contact_thresholds": [16.0, 16.0, 12.0, 12.0, 6.0, 6.0, 4.0],
    "open_grasp_offset_m": 0.0,
    "open_base_moves": True,
    "open_execute": False,
    "data_dir": "/fridge_data",
    # the arm's forward lean in its mount (deg): 0 (dojo) or 30 (flatbot, gen_1_5). Picks constants.MOUNTS
    "mount_tilt_deg": 0,
    # the open's grasp (constants.GRASPS): "side" (side_grasp.py: in along the door from the hinge side, one finger
    # behind the bar, tilted -40..40 deg) or "front" (fingers across the bar, straight in). Picks the placement advice
    "grasp": "auto",
    "color_topic": "/wrist_camera/color/image_raw",
    "camera_info_topic": "/wrist_camera/color/camera_info",
    # every wrist camera's depth, aligned to colour on the D405 and the OAK; the D435i needs aligned_depth_to_color
    "depth_topic": "/wrist_camera/depth/image_rect_raw",
    "camera_frame": "",
    # which camera finds the handle and measures the door: "wrist" (color_topic, camera_info_topic, depth_topic: what
    # every executed open has used) or "scene" (the scene_* topics below)
    "detect_camera": "wrist",
    # where the handle comes from: "sam3" (SAM 3's mask of sam3_prompts, from sam3_service) or "depth" (the vertical bar
    # sticking out of the door)
    "handle_source": "sam3",
    # how each look measures the door's direction (open_door.DOOR_NORMALS): "handle_model" (the printed handle's model,
    # RAMMP.Fridge.Handle5.STL, fit to SAM 3's handle mask on the depth: door_normal.py, from the side grasp), "handle"
    # (the bar's front and its plate), "plane" (a door-plane fit over the whole image), "square" (TESTING ONLY: the door
    # taken as square to the arm). handle_model and handle need handle_source sam3
    "door_normal": "handle_model",
    "sam3_service": "/perception/sam3/detect",
    # Nov 16 replays recovered bar and bracket silhouettes with complementary handle prompts.
    "sam3_prompts": ["handle", "door handle", "black handle"],
    "sam3_threshold": 0.3,
    **constants.MEASURED,
    "hinge_side": "left",
    "cabinet_bay_file": "",  # handle-relative CAD profile; empty keeps the legacy world
    "cabinet_inflation_m": 0.0,  # additional padding per face for arm-to-bay registration
    # how often a request to the planner polls for its answer (s); 0: arm.poll_s (0.01), as before. A hook open asks
    # the planner about 80 things before it moves, each answered in a few ms and each then waiting out two polls
    "planner_poll_s": 0.0,
    # the legs the node solves itself (the IK along a line or an arc and the swing's door checks; Planner._along) in a
    # child process forked for each, away from the node's other threads; false: in the planning thread, as before
    "planner_fork_local_legs": False,
    # each look's handle fit (open3d and numpy on the wrist frame) in a child process forked for it, away from the
    # node's other threads; false: in the action's thread, as before
    "detect_fork_fit": False,
    "planner_sweep_config": "/config/robot/curobo/planner.yaml",
    "chair_back_dir": list(constants.CHAIR_BACK_DIR),
    # go_to_start's pose: the arm's joints J1..J7 (deg)
    "start_joints_deg": list(constants.START_JOINTS_DEG),
    # go_to_start chooses the look pose from the scene camera (scene_look): the handle found on the scene_* topics, the
    # wrist camera then look_standoff_m straight out from it and look_height_m above it, aimed at it, as a joint goal
    # continued from start_joints_deg. start_joints_deg itself when the scene look refuses, the wrist camera has no
    # transform or no joint solution is near start_joints_deg; and always with go_to_start_stepped or in mock
    "look_from_scene": False,
    "look_standoff_m": scene_look.LOOK_STANDOFF_M,
    "look_height_m": scene_look.LOOK_HEIGHT_M,
    # every run also records a rosbag into its run folder (bag.RunBag): the wrist camera this many times a second
    # (~75 MB a minute at 1) and TF. Off by default: no disk writes during a demo
    "record_bag": False,
    # every run's debug files (dc.DEBUG_FILES): its run log (run.json, arm.npz, start and end frames), console.log,
    # each look's detection frame, close_base's plan.json and close.csv. Off: none written. door.json, the
    # relocalization reference and the proven opens, which later actions read back, are written either way
    "debug_files": False,
    "bag_frame_hz": 1.0,
    # ... and the scene camera's frames too (any of its topics "": not recorded), and boxer's 3D boxes ("": not)
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    # ... and the wrist camera's rectified stereo pair (the OAK's infra1 and infra2, each with its camera_info; any ""
    # or no publisher: not recorded), to run a learned stereo matcher on later. The OAK names its left mono infra2: the
    # camera_infos say which is left. ~30 MB a minute at 1 (two 640 x 400 mono images)
    "wrist_infra1_topic": "/wrist_camera/infra1/image_rect_raw",
    "wrist_infra1_info_topic": "/wrist_camera/infra1/camera_info",
    "wrist_infra2_topic": "/wrist_camera/infra2/image_rect_raw",
    "wrist_infra2_info_topic": "/wrist_camera/infra2/camera_info",
    "boxes_topic": "/perception/object_detections_3d",
    # drive_base: its limits and the MIB drive profile (base_drive.PARAMS)
    **base_drive.PARAMS,
    "docking_max_linear_speed": 0.05,
    "docking_max_yaw_speed": 0.12,
    "docking_enabled": False,  # fixture A / Gen1.5, after verifying the route and odometry datum on hardware
    "open_timing_enabled": False,
    # a live view of the open's stages for Foxglove (stage_viz.py: /fridge/stage/markers, image, status, numbers), and
    # the planned joint trajectories saved into the run folder (stage_plan.npz). Off: nothing is published or saved
    "stage_viz_enabled": False,
    # an open or close_base from the UI shows its steps on the moving panel, and its looks and the routes it checks on
    # the UI's camera overlay until the arm starts to move (door_common.ui_view: ui_view.py for the open's wrist camera,
    # close_view.py for close_base's scene camera). Off: the panel says only that the arm is moving. On: the hook open
    # holds the arm still 10-20 s on the chair while it looks and plans; this shows why
    "ui_planning_view": True,
    "motion_stop_details": False,
    "motion_camera_timeout_s": 0.0,
    "open_step_through": False,
    # go_to_start one confirmed step at a time at speed 0.2 (start_routine): a lift of joint 2 out of the rest poses
    # cuRobo refuses to plan from on the Gen1.5 chair, then the planned move. Off: go_to_start as it always was.
    "go_to_start_stepped": False,
    # An open from the UI first waits at the start pose while the person lines the chair up with the fridge, guided on
    # the UI's camera overlay by the open's own handle looks (line_up.py: the microwave's guide, #173), until they press
    # Open the door (or Open anyway). On by default; needs ramms_ui_tools in the image (the fridge_hook image has it)
    "ui_line_up": True,
    # line_up.STYLES: ghost_top (both), ghost, top, gauges, arrow on the wrist camera; floor_box: the scene camera
    # with a box on the floor where the chair has to be and a map (floor_box.py, the microwave's #173 view), the same
    # measurement and words
    "ui_line_up_style": "ghost_top",
    # lined up (line_up_region): wherever the hook plan library (the packaged file, whatever the open's own settings)
    # hooked the handle round where the 2026-12-09 20:08 open stood (line_up.REF), the guide steering there. False:
    # within the tolerance below of that spot, which asked for 5 cm where the open allows 8 behind and 3.5 in front
    "line_up_region": True,
    # without line_up_region: the chair within these of where the 2026-12-09 20:08 open stood (line_up.REF); with it,
    # the words' tolerance until the library's region is known. Provisional and loose:
    # the 12-08 19:49 open opened the door 6.4 cm further out; one 12 cm further left failed (the hook pull didn't
    # plan). Loose as the microwave's guide found on the chair (12-09: 3-4 cm / 4 deg made the chair hard to line up,
    # its opens worked 8 cm to the side): a tight box costs more than the open's own checks refusing a bad parking
    "line_up_along_m": 0.05,
    "line_up_across_m": 0.08,
    "line_up_yaw_deg": 6.0,
    "line_up_timeout_s": 300.0,
    # The UI's Close Fridge Door first shows the scene camera with a box on the floor where close_base plans, with or
    # without the container in the hand (close_line_up.TARGETS), until the person presses Close the door (or Close
    # anyway): the microwave's floor box (#173). On by default (ramms_ui_tools is in the image); off: none
    "ui_close_line_up": True,
    # parked: the chair within [along m, across m, yaw deg] of the target (close_line_up.TARGETS), one per hand. Every
    # bench position inside these planned (12-10 sweeps: 80 of 80 empty, 42 of 42 holding); all planned out to
    # 14 cm / 20 cm / 12 deg empty and 12 cm / 13 cm / 12 deg holding
    "close_line_up_tolerance_empty": [0.10, 0.12, 8.0],
    "close_line_up_tolerance_holding": [0.08, 0.10, 8.0],
    "close_line_up_timeout_s": 300.0,
    "open_early_empty_view_switch": False,
    # the side grasp's planning budget before any motion (s): 8 s on the desktop planner leaves ~1 s to spare on a
    # feasible plan (WS11-MON4), so a slower planner refuses opens it could plan. Raise it where robustness matters more
    "open_preflight_s": 8.0,
    # profile hook: its own planning budget before any motion (s), then the fallback search gets open_preflight_s.
    # 40 s covers the Orin's 1.3 s a plan (a hook that plans took 2.6-4.0 s on the desktop, WS11-MON4)
    "open_hook_preflight_s": 40.0,
    # profile hook: the approach's cuRobo plan is abandoned after this long (s) and the hook declined, with no other
    # request while cuRobo finishes it (open_door.HOOK_APPROACH_PLAN_S); 0: no limit but open_hook_preflight_s
    "open_hook_approach_plan_s": 0.0,
    # profile hook: refuse before planning when the plan library planned 4 or more handles near this one and none hooked
    # (open_door.LIBRARY_REFUSE); false: plan as any other
    "open_hook_library_refuse": False,
    # closed jaws open while the approach runs, not before it with the arm still; the arm stops if they do not read open
    # by the time the tool is 6 cm from the grasp (open_door.JAWS_ON_APPROACH); false: they open first, as before
    "open_jaws_on_approach": False,
    # profile hook: how far the hand ends behind the door (deg), in the order tried (open_door.HOOK_LAGS_DEG)
    "open_hook_lags_deg": [55.0, 60.0, 45.0],
    # profile hook: the jaws' force setting on the bar (the normal close uses 0.5)
    "open_hook_force": 0.15,
    # profile hook, firm then light (WS11-HOOK3): 0 = off (the light pinch from the closed door). 6-30: the jaws close
    # as the Standard grasp does, the hand pulls the door through its seal to this angle (deg) and stops, the jaws go
    # to open_hook_force with the arm still, and the hook pull goes on. open_hook_relax_force_n: the jaws loosen only
    # if the hand's opening force at that stop is under this (N); over it the open stops there, the bar in the jaws
    "open_hook_firm_deg": 0.0,
    "open_hook_relax_force_n": 13.0,
    # profile hook: a failure after the jaws closed on the bar lets go of the handle and backs off before it is
    # reported (open_door.HOOK_LET_GO); false: the arm stops there with the jaws closed, for release_only
    "open_hook_let_go": False,
    # profile hook: how far straight out from the grasp the hand lines up (m); 0 = the front grasp's first (0.12)
    "open_hook_lineup_m": 0.0,
    # how much deeper than the middle of the finger pads the front and hook grasps take the bar (m, 0 to 0.02)
    "open_grasp_deeper_m": 0.0,
    # the driver's preset the arm goes to after a completed hook open ('' = it stays backed off the handle)
    "open_hook_home_preset": "",
    # the way to open_hook_home_preset planned while the arm backs off the bar, to the arm node's joints for the preset
    # (its presets.<name> parameter), and run when the back-off ends; false (or no joints from the arm node):
    # go_to_preset after the back-off, the arm still while the driver plans it
    "open_hook_home_ahead": False,
    # profile hook: before the jaws open at the end of the pull (and in release_only on a hook door) the arm is held at
    # its measured joints in position control (one 0.1 s trajectory at those joints, no streaming session), so the wrist
    # does not go back to the planned stop as the bar lets it go. Off: the jaws open under the pull's impedance
    "open_hook_hold_before_release": False,
    # the hook grasp's tilt, deg (+ nose-down, 0 level); 25 is the front grasp's first tilt
    "open_hook_tilt_deg": 25,
    # the swing's checks against the door where it is (side and hook pulls). pose: one cuRobo request per 2 deg pose, as
    # before. stretch: the same per-pose trajectories, the ones checked against one world (6 deg of door) in one
    # request. local: the same trajectories checked here, with cuRobo's spheres, padding and test (door_checks; the
    # 30 deg mount only, else pose), no planner request
    "open_swing_checks": "pose",
    # the hook's plan library (plan_library): what the planner found offline for handles near this one orders the lags
    # and seeds the approach. "packaged": the one shipped with this package (hook_library.jsonl); a path; "" for none.
    # Used only when it was built with this configuration (plan_library.settings), else ignored with a warning
    "open_hook_library": "packaged",
    # the close's plan library (close_library): what the planner found offline for doors near this one, as the close
    # plans them, orders the close's push starts and back-outs. "packaged": the one shipped with this package
    # (close_library.jsonl); a path; "" for none. Used only when built with this configuration (close_library.settings)
    "close_library": "packaged",
    # the close's search time limit (s): past it, the close refuses with the wheelchair moves it tried, nothing moved.
    # 0: only the planner's whole budget (PLAN_BUDGET_S, 240 s: past the orchestrator's action limit)
    "close_plan_s": 40.0,
    # the frame saved at a run's start: false, the camera's latest, which is the last frame of the action before this
    # one and costs a 2 s wait for its camera pose once it is over 10 s old; true, the first frame captured after the
    # goal (waited for 0.5 s at most, as before)
    "open_fresh_start_frame": False,
    # the pull's joint impedance (constants.PULL_GAINS, PULL_PATH_TOL_RAD), j1..j7: stiffness N m/rad (at most 400),
    # damping ratio, torque limits N m (at most 39 for j1-j4, 9 for j5-j7) and the tracking limit rad
    "open_pull_kq": [400.0, 400.0, 400.0, 400.0, 60.0, 60.0, 60.0],
    "open_pull_zeta": 1.0,
    "open_pull_torque_limit": [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0],
    "open_pull_path_tol_rad": [0.15, 0.15, 0.15, 0.15, 0.30, 0.30, 0.30],
    # two checks from feedback the open already has, for every profile: off, report or stop (pull_checks.py).
    # open_grip_check: the bar leaving the jaws during the pull; stop halts the arm there (the hook pull always does).
    # open_door_angle_check: the door's least verified angle at the end (the hand's, while the grip held; the push is
    # not a measurement); stop fails a goal whose pull ended short or unverified
    "open_grip_check": "off",
    "open_door_angle_check": "off",
    # WS11-PLAN1, the push's planning time; all off by default (push_open.configure_planning).
    # open_push_first: [m from the hinge, approach deg, tool y up 1 / down -1], the hand placement planned first,
    # ending at the step-off; [0.0] = off (the usual search over every placement and finish).
    # open_release_replan: search (as before) or same (after the release, the placement of the checked plan first;
    # if nothing plans the hand backs off the handle before the goal fails).
    # open_plan_during_pull: before motion only the release and straight back-off are planned; the push is planned
    # while the pull runs. Needs open_push_first.
    "open_push_first": [0.0],
    "open_release_replan": "search",
    "open_plan_during_pull": False,
    # open_release_reuse_m: after the release the checked plan runs with the door's hinge and free edge up to this far
    # (m) from where it was planned; 0.01 = as built. Wider (at most 0.03): its legs off the handle and round the door
    # are checked again against the door as measured first; the push legs are not.
    "open_release_reuse_m": 0.01,
    # open_push_point_deg: the push's poses and its per-step door checks every this much door; 2.0 = as built, up to 6
    "open_push_point_deg": 2.0,
    # open_replan_while_releasing (needs open_plan_during_pull): when the door measured at the end of the pull is
    # further from the plan made during the pull than open_release_reuse_m, plan again while the jaws open
    "open_replan_while_releasing": False,
    # one SAM 3 detect call may take this long (s), and synced frames are kept this long (s) for its reply: a reply
    # older than the kept frames is a missed look. The defaults were set on a lightly loaded Orin (~0.5 s a call)
    "sam3_timeout_s": 10.0,
    "sam3_frame_keep_s": 3.0,
    # an open whose look is older than this (s) at its first motion refuses and asks to be sent again; 0 = no limit.
    # The search (and, in step-through, the operator's confirmations) can take minutes on the chair's computer
    "open_look_max_age_s": 0.0,
    # after the release, the shortest back-off (m) accepted when the full one ends in J6's limit margin; 0 = off
    "open_release_back_off_min_m": 0.0,
    "open_wrist_relook_enabled": False,  # alternate wrist motion needs calibrated scene geometry
    "open_scene_fallback_enabled": False,  # retry a refused fixed-base wrist look on the scene camera
    "guided_docking_enabled": False,  # show checked drive steps on the Open UI buttons
    "guided_parking_instruction": "",  # deployment-specific floor mark for the initial arrival
    # guided docking: between steps, the last look carried along by the chair's odometry instead of a new look, which
    # comes only when that says the chair is parked (false: a look before every step, as before)
    "guided_carry_estimates": True,
    # guided docking's looks: the wrist camera first (the scene camera when the wrist sees no handle), so the look
    # that ends the guidance is the open's own detection and no separate wrist confirmation follows (false: the scene
    # camera's looks, then the wrist's confirmation, as before)
    "guided_wrist_looks": True,
    # guided docking is done where the open's plan library has planned every handle within guided_ready_radius_m of
    # this one and hooked them all (at least guided_ready_min_planned of them); without a usable library, within
    # docking's tolerance of docking_target_handle_xy / _yaw_deg, as before
    "guided_ready_radius_m": 0.04,
    "guided_ready_min_planned": 4,
    # guided docking's camera overlay: the open's camera image with a ghost handle where it should be
    "guided_overlay": True,
    "docking_target_handle_xy": docking.TARGET_HANDLE.tolist(),
    "docking_target_yaw_deg": float(np.degrees(docking.TARGET_YAW)),
    "docking_axle_to_mount_xy": list(docking.AXLE_TO_MOUNT[:2]),
    "docking_odom_to_axle_xy": list(docking.ODOM_TO_AXLE),
}

# The UI's buttons (one press each, no settings): the action each runs, with what. An open first moves the arm to the
# start pose (start_joints_deg: where the wrist camera sees the handle) at UI_START_SPEED, then opens: the hook at its
# configured speed, the wheelchair still (the hook open never asks for a wheelchair move, so it has no driving button).
# UI_START_SPEED 1: the start pose at cuRobo's full speed (speed_scale 1), as the hook's approach; until 12-09 0.5,
# then GO_TO_SPEED_SCALE x 1 (0.3): ~26 s, then ~13 s from home. A wheelchair move the standard profile's push needs
# is asked for on the UI (Continue, then the rest with chair_moved).
# The one close button moves the arm and the wheelchair base together: close_base, at its own settings
# (base_close.SETTINGS). It reads the gripper at its start (closed past CLOSE_HOLDING_GRIPPER: the hand holds the
# container) and closes accordingly: empty, the 12-02 close; holding, its level close (base_close.holding_prepushes: the
# hand turned only about vertical, the container kept clear of the door, the cabinet front and the handle). Until 12-09
# the button ran the flick (`close`, the base driving its move) while holding; offline at the 12-09 door's height it
# planned from fewer chair positions than close_base's level close, and slower (data/close_speed). `close` stays
# callable as a direct goal. _ui_holding reads the same gripper for the moving notice.
UI_START_SPEED = 1.0
UI_ACTIONS = {
    "open_door": ("open", "Open Fridge", {"execute": True, "speed": 0.7}),
    "close_door": ("close_base", "Close Fridge Door", {"execute": True}),
}
# The door's pre- and post-conditions, on the orchestrator's record of this fridge (`opened` in its object state).
# Pre: the UI offers an open only while the door is closed and a close only while it is open (availability); with no
# record yet (no executed open since the orchestrator started) both are offered. Post: an executed open that finished
# writes `opened` true (_execute_action); an executed close that finished, with or without driving, clears the
# record (`opened` null: its seal is unverified, so the door is neither known open nor known closed, and open and
# close are both offered again, as before the first open); a dry run, a refusal, a stop or an open still waiting on
# its push write nothing. go_to_start (the open's first leg, and a direct goal) has neither.
UI_DOOR_NEEDS = {"open": False, "close": True, "close_base": True}  # the `opened` each action needs
UI_TITLE = {"open": "Open fridge", "close": "Close fridge", "close_base": "Close fridge"}
UI_MOVING = {
    "open": "Opening the fridge door. The arm is moving.",
    "close": "Closing the fridge door. The arm is moving.",
    "close_base": "Closing the fridge door. The arm and the wheelchair are moving.",
}
UI_MOVING_HOLDING = {
    "close_base": "Closing the fridge door with the container in the hand. The arm and the wheelchair are moving.",
}
UI_DONE = {"open": "Fridge door opened.", "close": "Fridge door closed.", "close_base": "Fridge door closed."}
UI_NOT_MOVED = {
    "open": "Mock: fridge door opened. No arm motion.",
    "close": "Mock: fridge door closed. No arm motion.",
    "close_base": "Mock: fridge door closed. No arm or wheelchair motion.",
}
# a failure's title: "Couldn't ..." (go_to_start: the open's first leg)
UI_WHAT = {
    "open": "open the fridge",
    "close": "close the fridge",
    "close_base": "close the fridge",
    "go_to_start": "move to the fridge",
}
# close_base's `why` when the door seated (the hand met it, or its line ended: base_close.SEATED_ENDS), for a result
# without "seated" (base_close.seated: a force stop or a stall at the seat too): any other end is shown as a failure
CLOSE_BASE_SEATED = ("contact", "line end")
# A failed goal on the UI: its own reason in plain words, what state it leaves things in and what to do (ui_text; the
# full message stays in the log)
ARM_NODE = "/kinova_gen3_node"  # the arm's driver node (the manifest's arm and arm mock): its presets.<name> parameters
PRESET_WAIT_S = 1.0  # how long _preset_joints waits for the arm node's service, then for its answer
# The arm driver's contact stop latches: it holds the arm, refusing every motion, until an operator calls /clear_faults
# (2026-12-08: two trips, cleared by hand). Its /diagnostics status (~1 Hz) then reads, at ERROR, "stopped on contact:
# joint 5, |r| = 6.03 N.m > ... call /clear_faults". After a motion stopped, the action's error says so; this node
# never clears it
CONTACT_STATUS = "Contact detection"
CONTACT_LATCH_WAIT_S = 1.5
BASE_CONTROL_STATUS_TOPIC = "/base/control_status"  # the MIB's rt/base/control_status (rammp-rtps control_message.hpp)


def _base_topics():
    """The drive base's topics for the run bag, every message (RunBag's `full`): what the MIB says (MibStatus: state,
    profile, ground speed, error; ControlStatus: arbitration on, owner, commands it rejected), what was sent to it
    (DriveCommand, and TwistSetpoint: this node's own twists, token included), and its odometry. Names from
    capability_engine.base, so they are the ones self.base uses. QoS as their publishers': best-effort, except
    ControlStatus (reliable, latched: transient_local, depth 1)."""
    from capability_engine import base as B
    from nav_msgs.msg import Odometry
    from rammp_base_interfaces.msg import DriveCommand, MibStatus, TwistSetpoint
    from rammp_common_interfaces.msg import ControlStatus
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return [
        (B.MIB_STATUS_TOPIC, "rammp_base_interfaces/msg/MibStatus", MibStatus, qos_profile_sensor_data),
        (BASE_CONTROL_STATUS_TOPIC, "rammp_common_interfaces/msg/ControlStatus", ControlStatus, latched),
        (B.DRIVE_COMMAND_TOPIC, "rammp_base_interfaces/msg/DriveCommand", DriveCommand, qos_profile_sensor_data),
        (B.TWIST_TOPIC, "rammp_base_interfaces/msg/TwistSetpoint", TwistSetpoint, qos_profile_sensor_data),
        (B.ODOM_TOPIC, "nav_msgs/msg/Odometry", Odometry, qos_profile_sensor_data),
    ]


def _joint_gap_deg(q_a, q_b):
    """The largest joint difference between `q_a` and `q_b` (rad), deg; the free joints compared the short way."""
    d = np.asarray(q_a, float) - np.asarray(q_b, float)
    d[rammp_arm.CONTINUOUS] = (d[rammp_arm.CONTINUOUS] + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(np.max(np.abs(d))))


def _start_refused(why):
    """go_to_start's refusal: cuRobo found no path to the start pose (`why`: its message, or the driver's error)."""
    msg = " ".join(str(why).split())
    hint = (
        " The arm's start is inside an obstacle of the planner's world (the boxes it names): teleop it clear first."
        if "START_STATE" in msg
        else ""
    )
    return EngineError(
        "refused",
        f"cuRobo found no collision-free path to the fridge start pose: {msg}.{hint} -- the arm holds where it is",
        recoverable=True,
    )


class Capability(CapabilityEngine):
    _action_subscription_default_callbacks = False
    display_name = "Fridge"
    perception_classes = ["fridge"]
    required_resources = ["arm", "gripper", "base"]  # the base only with drive_base
    actions = [
        Action(
            "go_to_start",
            "Go to the fridge start pose",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": COMMON["execute"],
                    "speed": COMMON["speed"],
                    # go_to_start_stepped only: the step this direct goal confirms (start_routine)
                    "step": {"type": "string", "enum": ["", "lift", "move"], "default": ""},
                },
            },
        ),
        Action(
            "open",
            "Open the door",
            params_schema={
                "type": "object",
                "properties": {
                    **{key: value for key, value in COMMON.items() if key != "execute"},
                    "execute": {"type": "boolean"},
                    "speed": {key: value for key, value in COMMON["speed"].items() if key != "default"},
                    "profile": {"type": "string", "enum": ["standard", "fast", "hook"]},
                    # profile hook only: false refuses before any motion when the hook pull does not plan, instead of
                    # opening by the fast push-open
                    "hook_fallback": {"type": "boolean"},
                    "swing_deg": {"type": "integer", "minimum": 30, "maximum": 110},
                    "push_open": {"type": "boolean", "default": True},
                    "short_reentry": {"type": "boolean"},
                    # full-pull path only (push_open false): False tests the pull alone -- after the swing just let go
                    # and back off the handle, no round-the-door (the plan is gated by the back-off only)
                    "around": {"type": "boolean", "default": True},
                    # grasp this far (m) above the middle of the handle bar, below if negative; refused off the bar
                    # (handle_length_m)
                    "grasp_offset_m": {"type": "number"},
                    # a run stopped holding the handle: let go, back off, nothing else
                    "release_only": {"type": "boolean", "default": False},
                    # stage_viz_enabled only: wait after these stages (stage_viz.STOPS: look, search, approach, close,
                    # pull, release; "all") for "continue <stage> <goal>" on /fridge/stage/step, the arm holding (a
                    # goal that executes: look, search and approach only, parked Standard)
                    "stop_after": {"type": "array", "items": {"type": "string"}, "default": []},
                    "step_timeout_s": {"type": "number", "default": 600.0},
                    # the push-open asked for a wheelchair move after the pull and it was made: push the door on
                    "chair_moved": {"type": "boolean", "default": False},
                    # false: plan the open with no wheelchair move (the push from where the chair is, or refuse)
                    "base_moves": {"type": "boolean"},
                    "search_alternate_placements": {"type": "boolean", "default": False},
                    # a dry run that plans OK also writes the door file as the planned open would leave it, so the
                    # close can be tested without an executed open (open the door to that angle by hand)
                    "save_door": {"type": "boolean", "default": False},
                },
            },
        ),
        Action(
            "close",
            "Close the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    # at least this, or the swing doesn't carry the door shut
                    "speed": {**COMMON["speed"], "default": constants.CLOSE_SPEED},
                    **{k: _schema(v) for k, v in close_door.GOAL_SETTINGS.items()},
                },
            },
        ),
        Action(
            "close_base",
            "Close the door with the arm and wheelchair",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": COMMON["execute"],
                    **{k: _schema(v) for k, v in base_close.SETTINGS.items()},
                    "base_speed": {**_schema(base_close.SETTINGS["base_speed"]), "exclusiveMinimum": 0},
                    "base_max_m": {**_schema(base_close.SETTINGS["base_max_m"]), "minimum": 0},
                    "force_stop_n": {**_schema(base_close.SETTINGS["force_stop_n"]), "exclusiveMinimum": 0},
                    "hold_force_n": {**_schema(base_close.SETTINGS["hold_force_n"]), "exclusiveMinimum": 0},
                    "arm_speed": {**_schema(base_close.SETTINGS["arm_speed"]), "exclusiveMinimum": 0, "maximum": 1},
                    "look_back_max_m": {**_schema(base_close.SETTINGS["look_back_max_m"]), "minimum": 0},
                },
            },
        ),
        # the UI's buttons: one press runs the whole action (UI_ACTIONS), panels on the UI bridge
        *(Action(ui_id, label) for ui_id, (_, label, _) in UI_ACTIONS.items()),
    ]

    def get_logger(self):
        return TeeLogger(super().get_logger())

    def __init__(self):
        super().__init__("fridge")
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        # an empty string can arrive as "null" (sheppy's params file, 10-29: camera_frame) -- it means empty
        self.cfg = {
            k: "" if isinstance(v, str) and v.strip().lower() in ("null", "none") else v for k, v in self.cfg.items()
        }
        open_door.configure(
            self.cfg["data_dir"],
            self.cfg["mount_tilt_deg"],
            self.cfg["door_normal"],
            self.cfg["grasp"],
            hinge_side=self.cfg["hinge_side"],
            early_empty_view_switch=self.cfg["open_early_empty_view_switch"],
            preflight_s=self.cfg["open_preflight_s"],
            release_back_off_min_m=self.cfg["open_release_back_off_min_m"],
            look_max_age_s=self.cfg["open_look_max_age_s"],
            hook_preflight_s=self.cfg["open_hook_preflight_s"],
            hook_approach_plan_s=self.cfg["open_hook_approach_plan_s"],
            hook_library_refuse=self.cfg["open_hook_library_refuse"],
            jaws_on_approach=self.cfg["open_jaws_on_approach"],
            hook_lags_deg=self.cfg["open_hook_lags_deg"],
            hook_force=self.cfg["open_hook_force"],
            hook_firm_deg=self.cfg["open_hook_firm_deg"],
            hook_relax_force_n=self.cfg["open_hook_relax_force_n"],
            hook_let_go=self.cfg["open_hook_let_go"],
            hook_lineup_m=self.cfg["open_hook_lineup_m"],
            grasp_deeper_m=self.cfg["open_grasp_deeper_m"],
            hook_home_preset=self.cfg["open_hook_home_preset"],
            hook_hold_before_release=self.cfg["open_hook_hold_before_release"],
            hook_tilt_deg=self.cfg["open_hook_tilt_deg"],
            swing_checks=self.cfg["open_swing_checks"],
            pull_kq=self.cfg["open_pull_kq"],
            pull_zeta=self.cfg["open_pull_zeta"],
            pull_torque_limit=self.cfg["open_pull_torque_limit"],
            pull_path_tol_rad=self.cfg["open_pull_path_tol_rad"],
            grip_check=self.cfg["open_grip_check"],
            door_angle_check=self.cfg["open_door_angle_check"],
            push_first=[] if len(self.cfg["open_push_first"]) < 3 else self.cfg["open_push_first"],
            release_replan=self.cfg["open_release_replan"],
            plan_during_pull=self.cfg["open_plan_during_pull"],
            release_reuse_m=self.cfg["open_release_reuse_m"],
            push_point_deg=self.cfg["open_push_point_deg"],
            replan_while_releasing=self.cfg["open_replan_while_releasing"],
            cabinet_bay_file=self.cfg["cabinet_bay_file"],
            cabinet_inflation_m=self.cfg["cabinet_inflation_m"],
            **{k: self.cfg[k] for k in constants.MEASURED},
        )
        open_door.PLAN_LIBRARY = self._plan_library()
        close_door.CLOSE_LIBRARY = self._close_library()
        if self.cfg["close_plan_s"] < 0:
            raise ValueError("close_plan_s must be 0 (no limit of its own) or positive")
        close_door.CLOSE_PLAN_S = float(self.cfg["close_plan_s"])
        if self.cfg["handle_source"] not in ("depth", "sam3"):
            raise ValueError(f"handle_source must be 'depth' or 'sam3', not {self.cfg['handle_source']!r}")
        if self.cfg["door_normal"] in ("handle_model", "handle") and self.cfg["handle_source"] != "sam3":
            raise ValueError(f"door_normal {self.cfg['door_normal']} needs handle_source sam3 (the handle's mask)")
        if self.cfg["detect_camera"] not in ("scene", "wrist"):
            raise ValueError(f"detect_camera must be 'scene' or 'wrist', not {self.cfg['detect_camera']!r}")
        scene_cam = self.cfg["detect_camera"] == "scene"
        self.detect_topics = tuple(
            self.cfg[k]
            for k in (
                ("scene_color_topic", "scene_camera_info_topic", "scene_depth_topic")
                if scene_cam
                else ("color_topic", "camera_info_topic", "depth_topic")
            )
        )
        if not all(self.detect_topics):
            raise ValueError(
                f"detect_camera {self.cfg['detect_camera']}: its colour, info and depth topics must be set"
            )
        shared_open.configure(HANDLE_SOURCE=self.cfg["handle_source"], FORK_FIT=bool(self.cfg["detect_fork_fit"]))
        shared_perception.configure_sam3(self.cfg["sam3_timeout_s"], self.cfg["sam3_frame_keep_s"])
        for action_id in CONTACT_THRESHOLDS:
            name = f"{action_id}_contact_thresholds"
            self.cfg[name] = contact_parameter(name, self.cfg[name])
        self._contact = ContactThresholds(self, self.arm)
        if len(self.cfg["start_joints_deg"]) != len(constants.START_JOINTS_DEG):
            raise ValueError(f"start_joints_deg must be 7 joint angles (deg), not {self.cfg['start_joints_deg']!r}")
        if not 0.35 <= self.cfg["look_standoff_m"] <= 0.70 or not 0.0 <= self.cfg["look_height_m"] <= 0.40:
            raise ValueError("look_standoff_m must be from 0.35 to 0.70 m and look_height_m from 0 to 0.40 m")
        if self.cfg["record_bag"] and not self.mock:
            from .bag import RunBag  # here, not at import: rosbag2, which the planning tests don't have

            cams = [(self.cfg["color_topic"], self.cfg["camera_info_topic"], self.cfg["depth_topic"])]
            scene = (self.cfg["scene_color_topic"], self.cfg["scene_camera_info_topic"], self.cfg["scene_depth_topic"])
            if all(scene):
                cams.append(scene)
            extra = []
            if self.cfg["boxes_topic"]:
                from rammp_perception_interfaces.msg import ObjectDetections

                extra.append(
                    (self.cfg["boxes_topic"], "rammp_perception_interfaces/msg/ObjectDetections", ObjectDetections)
                )
            stereo = tuple(
                self.cfg[f"wrist_{k}"]
                for k in ("infra1_topic", "infra1_info_topic", "infra2_topic", "infra2_info_topic")
            )
            stereo = [stereo] if all(stereo) else []
            full = _base_topics()
            motion.BAG = lambda run_dir: RunBag(self, run_dir, cams, self.cfg["bag_frame_hz"], extra, stereo, full)
        motion.FRESH_START_FRAME = bool(self.cfg["open_fresh_start_frame"])
        dc.DEBUG_FILES = bool(self.cfg["debug_files"])
        if not 0.0 <= self.cfg["planner_poll_s"] <= 0.05:
            raise ValueError("planner_poll_s must be from 0 (arm.poll_s) to 0.05 s")
        arm_module.PLANNER_POLL_S = float(self.cfg["planner_poll_s"]) or None
        planning.LOCAL_LEGS_FORKED = bool(self.cfg["planner_fork_local_legs"])
        self._fk = None  # the arm's forward kinematics, from its model (read in the first action)
        self._stage = None
        if self.cfg["stage_viz_enabled"] and not self.mock:
            from .stage_viz import StageViz  # here: visualization_msgs, only when asked for

            self._stage = StageViz(
                self, {k: self.cfg[k] for k in constants.MEASURED}, 1 if self.cfg["hinge_side"] == "left" else -1
            )
        # SAM 3's client lives as long as the node (a client gets no messages; only subscriptions are per action)
        self._presets = {}
        self._preset_client = None
        open_door.PRESET_JOINTS = self._preset_joints if self.cfg["open_hook_home_ahead"] else None
        self.sam3 = None
        if self.cfg["handle_source"] == "sam3":
            from rammp_perception_interfaces.srv import Detect
            from rclpy.callback_groups import ReentrantCallbackGroup

            self.sam3 = self.create_client(Detect, self.cfg["sam3_service"], callback_group=ReentrantCallbackGroup())
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def _contact_latch(self):
        """The arm driver's latched contact stop in its own words, or "": a CONTACT_STATUS status at ERROR on
        /diagnostics within CONTACT_LATCH_WAIT_S (it comes ~1 Hz, so a latch the stop has just made shows by then)."""
        until = time.monotonic() + CONTACT_LATCH_WAIT_S
        while True:
            try:
                for status in self.arm.diagnostics().status:
                    if CONTACT_STATUS in status.name and status.level >= 2:
                        return status.message
            except Exception:  # noqa: BLE001 -- no /diagnostics (mock, a stale driver): nothing to add
                pass
            if time.monotonic() >= until:
                return ""
            time.sleep(0.05)

    @staticmethod
    def _latch_words(latch):
        if not latch:
            return ""
        return (
            f". The arm driver latched a contact stop ({latch}): it refuses every motion until an operator clears the"
            " fault (/clear_faults) -- check the arm, the gripper and the door first"
        )

    def _preset_joints(self, name):
        """The arm node's joints for its preset `name` (7, rad: its presets.<name> parameter, which go_to_preset goes
        to), or None when it gives none within PRESET_WAIT_S (open_door.PRESET_JOINTS)."""
        if name in self._presets:
            return self._presets[name]
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters
        from rclpy.callback_groups import ReentrantCallbackGroup

        if self._preset_client is None:
            self._preset_client = self.create_client(
                GetParameters, f"{ARM_NODE}/get_parameters", callback_group=ReentrantCallbackGroup()
            )
        if not self._preset_client.wait_for_service(timeout_sec=PRESET_WAIT_S):
            dc.say(f"  no {ARM_NODE}/get_parameters in {PRESET_WAIT_S:g} s")
            return None
        future = self._preset_client.call_async(GetParameters.Request(names=[f"presets.{name}"]))
        until = time.monotonic() + PRESET_WAIT_S
        while not future.done() and time.monotonic() < until:
            time.sleep(0.01)
        if not future.done():
            future.cancel()
            dc.say(f"  {ARM_NODE} gave no presets.{name} in {PRESET_WAIT_S:g} s")
            return None
        values = future.result().values
        q = list(values[0].double_array_value) if values else []
        if not values or values[0].type != ParameterType.PARAMETER_DOUBLE_ARRAY or len(q) != 7:
            dc.say(f"  {ARM_NODE} has no presets.{name} of 7 joints (its built-in default, if any, is not readable)")
            return None
        self._presets[name] = q  # the driver reads its presets once, at its start
        return q

    def availability(self, instance_id, world_state):
        """The UI is offered only its buttons (UI_ACTIONS), each available only while the door meets its
        pre-condition (_ui_unavailable); go_to_start / open / close / close_base stay callable directly, unchecked
        (their settings are available through the one-press actions)."""
        offered = []
        for a in super().availability(instance_id, world_state):
            if a.action_id not in UI_ACTIONS:
                continue
            why = self._ui_unavailable(a.action_id, instance_id, world_state)
            if why:
                a.available, a.reason = False, why
            offered.append(a)
        return offered

    def _ui_unavailable(self, action_id, instance_id, world_state):
        """Why the UI button `action_id` can't run on the door as the world state has it ("" when it can): an open
        needs the door closed, a close needs it open (UI_DOOR_NEEDS). No record of the door: no objection."""
        need = UI_DOOR_NEEDS.get(UI_ACTIONS[action_id][0])
        opened = ((world_state.get("objects") or {}).get(instance_id) or {}).get("opened")
        if need is None or not isinstance(opened, bool) or opened == need:
            return ""
        return "The fridge door is already open." if opened else "The fridge door is already closed."

    def execute(self, action_id, params, ctx):
        if action_id in UI_ACTIONS:
            try:
                return self._ui_run(action_id, ctx)
            finally:
                self._ui = self._ui_moving = None  # a direct goal after it shows nothing
                self._line_up_ui = None  # ... nor waits on this press's line-up (a UI open that failed before it)
        if action_id == "close_base":
            return self._close_base(params, ctx)
        return self._execute(action_id, params, ctx)

    # -- the UI's buttons (UI_ACTIONS): panels through ctx.update_user_panel(), docs/UI_JSON_SCHEMA.md -----------

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole action (UI_ACTIONS), with panels (capability_ui.RunUI): what it is doing, with
        Stop (it cancels this run as the orchestrator's cancel does: the arm and base stop, then a "Stopped" notice);
        a wheelchair move it needs (Continue / Stop); a recoverable refusal (its reason, the same button to try again,
        Stop); and how it ended (Done). A failure that may have left the hand on the handle, or any other, is shown
        with Done only and not retried. Every wait is bounded (Done UI_NOTICE_TIMEOUT_S, a question
        UI_PROMPT_TIMEOUT_S, then no_answer). With no UI session (no token) nothing is shown or waited for: a move or
        retry it would ask for ends the goal as the direct action would.

        An open goes to the start pose first (go_to_start at UI_START_SPEED, then the open, in the one press): the
        open looks from there. Not in commissioning (open_step_through: every motion there is confirmed), and not
        when the press continues an open whose pull is done (chair_moved). A failure of that first leg is shown and
        retried as go_to_start's: it never touches the door. With the gripper closed the press refuses before that
        leg: an open that stopped leaves the hand closed on the handle, and moving from there would pull on the door."""
        action_id, label, ui_params = UI_ACTIONS[ui_id]
        params = dict(ui_params)
        if ui_id == "open_door" and self.cfg.get("open_step_through"):
            params.update(profile="standard", speed=0.2, base_moves=False)
        if ui_id == "open_door" and self.cfg.get("open_profile") == "hook" and not self.cfg.get("open_step_through"):
            params.pop("speed")  # use the same deployment default as a direct goal
        start_first = action_id == "open" and not self.cfg.get("open_step_through")
        title = UI_TITLE[action_id]
        log = self.get_logger()
        # the clock is this module's `time`, so a test can run the waits on a fake one
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=log, clock=time.monotonic, sleep=time.sleep)
        self._ui = ui  # _ui_driving's panel while the base drives the wheelchair (drive_base)
        if not self.mock and not self.cfg["allow_execute"]:
            error = EngineError(
                "execution_disabled", "allow_execute is false: the UI's buttons run only with it true", recoverable=True
            )
            self._ui_failed(ui, action_id, error)
            raise error
        if action_id != "open" and self.cfg.get("open_step_through"):
            # commissioning: a close would move the arm at its own speed with no confirmations
            error = EngineError(
                "commissioning_open_only",
                "open_step_through is on (commissioning): the UI runs only Open Fridge",
                recoverable=True,
            )
            self._ui_failed(ui, action_id, error)
            raise error
        try:  # a close: the container in the hand picks how (UI_ACTIONS' note)
            holding = self._ui_holding(action_id)
        except EngineError as error:
            self._ui_failed(ui, action_id, error)
            raise
        if holding:
            log.info(f"{ui_id}: the hand holds the container: close_base's level close")
        self._ui_moving = UI_MOVING_HOLDING[action_id] if holding else UI_MOVING[action_id]
        parking = self.cfg.get("guided_parking_instruction", "").strip()
        if (
            parking
            and not self.mock
            and self.cfg.get("guided_docking_enabled")
            and action_id == "open"  # either open goes to the start pose first
        ):
            pressed = ui.ask(
                f"{parking} Stop the wheelchair, then press Continue.",
                [{"button_id": "continue", "label": "Continue"}],
                timeout_s=constants.UI_PROMPT_TIMEOUT_S,
            )
            if not self._ui_answer(ui, "parking at the fridge", pressed, "continue"):
                raise EngineError("parking_required", parking, recoverable=True)
        leg = [action_id]  # the action a failure or a Stop belongs to: go_to_start during the open's first leg
        cameras = {}

        def scene():
            """The scene camera, one per press (its subscriptions end with the action): the close's line-up and
            close_base, and every retry within the press, share it."""
            if "scene" not in cameras:
                cameras["scene"] = self._scene_camera(ctx)
            return cameras["scene"]

        def taps():
            """The scene camera's image and camera-info subscriptions, one each per press: every try's floor box and
            planning view attach to them (scene_taps.SceneTaps)."""
            if "taps" not in cameras:
                cameras["taps"] = scene_taps.SceneTaps.for_engine(self, scene())
            return cameras["taps"]

        def run():
            if start_first and not params.get("chair_moved"):
                leg[0] = "go_to_start"
                self._execute("go_to_start", {"execute": True, "speed": UI_START_SPEED}, ctx)
                leg[0] = action_id
            # ui_line_up: the open lines the chair up at the start pose first (_line_up), once per press. Not without
            # a UI session (no one could press), not when the open drives the wheelchair itself (drive_base), and not
            # when the press continues an open whose pull is done (chair_moved)
            line_up = (
                action_id == "open"
                and self.cfg.get("ui_line_up", False)
                and not self.mock
                and ui.connected is not False
                and not params.get("drive_base")
                and not params.get("chair_moved")
            )
            self._line_up_ui = ui if line_up else None
            if action_id == "close_base":
                # ui_close_line_up: the chair parked where close_base plans (with the container or without) first
                if self.cfg.get("ui_close_line_up", True) and not self.mock and ui.connected is not False:
                    self._close_line_up(ctx, ui, holding, scene(), taps())
                return self._ui_close_base(params, ctx, scene, taps)
            return self._execute(action_id, dict(params), ctx)

        while True:
            ctx.checkpoint()
            self._drove = False  # a Stop before _execute runs mustn't read the last goal's
            self._guided = False
            leg[0] = action_id
            try:
                result = ui.motion(self._ui_moving, run, stopped_note=lambda: self._ui_stopped_note(leg[0]))
            except Cancelled:
                raise
            except EngineError as error:
                if ui.user_stopped:  # stopped on the UI (a move that ended as a failure): the Stopped notice said so
                    raise
                log.error(f"{ui_id}: {error}")
                if self._ui_can_retry(leg[0], error):
                    if not self._ui_ask_retry(ui, leg[0], label, error):
                        raise
                    if self.cfg.get("ui_planning_view"):
                        ui.hide_overlay()  # the failed try's last picture (ui_view): not this try's
                    continue
                self._ui_failed(ui, leg[0], error)
                raise
            except Exception:  # a bug: shown, then failed as the engine reports it
                if not ui.user_stopped:
                    self._ui_failed(ui, leg[0], None)
                raise
            move = push_open.NEXT_MOVE if action_id == "open" and result.get("executed") else 0.0
            if move and not params.get("chair_moved"):  # the pull is done; the push needs the wheelchair moved first
                log.info(f"{ui_id}: the push-open asks for a wheelchair move of {move * 100:+.0f} cm (+ back)")
                if not self._ui_ask_move(ui, action_id, move, "push the door open"):
                    return result  # no UI session: as the direct open, whose note says the move
                params["chair_moved"] = True
                continue
            # mock: nothing moved (go_to_start dry-runs there). On hardware a go_to_start already at the pose doesn't
            # execute, and is done all the same
            done = UI_NOT_MOVED[action_id] if self.mock else UI_DONE[action_id]
            ui.notice(done, timeout_s=constants.UI_NOTICE_TIMEOUT_S)
            return result

    def _ui_holding(self, action_id):
        """For a close: whether the hand holds the container at the press -- the gripper closed past
        CLOSE_HOLDING_GRIPPER (close_door.gripper_holds, the reading close_door.run then picks its strategy by), with
        the world state's gripper.holding logged against it (grab_container writes it; nothing clears it, and the grabs
        from the microwave and the fridge don't write it: the gripper decides). Mock: the world state's. An open: False.
        Raises EngineError if the gripper can't be read."""
        if action_id not in ("close", "close_base"):
            return False
        said = ((getattr(self, "world_state_snapshot", None) or {}).get("gripper") or {}).get("holding")
        if self.mock:
            return bool(said)
        try:
            position = float(self.arm.gripper_state().position)
        except Cancelled:  # the read waits for the gripper's state: a cancel meanwhile ends the goal cancelled
            raise
        except Exception as e:
            raise EngineError(
                "gripper_state_unavailable",
                f"the gripper's state can't be read ({e}), so the close can't tell whether it holds the container -- "
                "nothing moved",
                recoverable=True,
            ) from e
        holds = bool(close_door.gripper_holds({"gripper_pos": position}))
        if bool(said) != holds:
            self.get_logger().warning(
                f"the gripper reads {position:.3f} ({'closed' if holds else 'open'}) but the world state "
                + (f"says it holds {said}" if said else "records nothing held")
                + f": closing as {'holding' if holds else 'empty'} (the gripper decides)"
            )
        return holds

    def _line_up(self, ctx, ui, camera):
        """At the start pose, before the open's looks: the line-up guide on the UI (line_up.run) until Open the door
        (or Open anyway) is pressed, then the open goes on as it would have. Refused (recoverable: the UI offers the
        open again), nothing moved since the start pose, if no one presses within line_up_timeout_s or the wrist
        camera has no TF."""
        from . import line_up  # here: ramms_ui_tools is only needed with ui_line_up on

        cfg = self.cfg
        tolerance = line_up.Tolerance(cfg["line_up_along_m"], cfg["line_up_across_m"], cfg["line_up_yaw_deg"])
        try:
            line_up.run(
                self,
                ctx,
                ui,
                camera,
                shared_open.MAKE_DETECTOR(),
                line_up.Front.from_det(line_up.REF),
                cfg["ui_line_up_style"],
                tolerance,
                cfg["line_up_timeout_s"],
                self.get_logger().info,
                scene_topics=(cfg["scene_color_topic"], cfg["scene_camera_info_topic"]),
                library=self._line_up_library() if cfg.get("line_up_region", True) else None,
            )
        except (TimeoutError, RuntimeError) as error:  # not lined up in time; no TF for the camera: nothing moved
            raise EngineError("refused", f"{error} -- nothing moved since the start pose.", recoverable=True) from None
        finally:
            ui.hide_overlay()
        ui.moving(UI_MOVING["open"])

    def _close_line_up(self, ctx, ui, holding, camera, taps=None):
        """Before close_base: the floor box on the scene camera (close_line_up.run) until Close the door (or Close
        anyway) is pressed, then the close goes on as it would have. Refused (recoverable: the UI offers the close
        again), nothing moved, if no one presses within close_line_up_timeout_s or there is no odometry."""
        from . import close_line_up  # here: ramms_ui_tools is only needed with ui_close_line_up on

        cfg = self.cfg
        try:
            close_line_up.run(
                self,
                ctx,
                ui,
                camera,
                holding,
                close_line_up.tolerance_from(cfg, holding),
                cfg["close_line_up_timeout_s"],
                self.get_logger().info,
                taps=taps,
            )
        except (TimeoutError, RuntimeError) as error:  # not parked in time; no odometry: nothing moved
            raise EngineError("refused", f"{error} -- nothing moved.", recoverable=True) from None
        finally:
            ui.hide_overlay()
        ui.moving(self._ui_moving)

    def _ui_close_base(self, params, ctx, scene=None, taps=None):
        """close_base on its UI button: as the direct goal, but an executed close that didn't end on the shut door
        (its result's "seated", base_close.seated) is a failure here, where the direct goal reports it in its result.
        A seated close whose arm stopped short of home fails in _close_base (arm_not_home); its notice says the door
        shut."""
        result = self._close_base(dict(params), ctx, scene=scene, taps=taps)
        why = str(result.get("why", ""))
        seated = result.get("seated", why.startswith(CLOSE_BASE_SEATED))
        if result.get("executed") and not seated:
            raise EngineError(
                "stopped",
                f"the close with the wheelchair ended early ({why}) -- the base is stopped and the arm holds where it "
                "is",
                recoverable=True,
                payload=result,
            )
        return result

    def _ui_can_retry(self, action_id, error):
        """A check refused (recoverable) with nothing holding: the same button may try again. Never after an open
        that may have left the hand on the handle, and never once the goal drove the wheelchair (drive_base): a
        retry would drive the picked move again from where it now is."""
        if (
            error.error_code not in {"refused", "open_no_motion", "start_staging_required"}
            or not error.recoverable
            or getattr(self, "_drove", False)
            or getattr(self, "_guided", False)
        ):
            return False
        return not Capability._ui_maybe_holding(action_id, error)

    @staticmethod
    def _ui_maybe_holding(action_id, error):
        """Whether a failed open may have left the hand on the handle: a motion that stopped short, a refusal that
        says so, or a bug (None). Not a refusal before or without the grasp, a gate, bad settings or the base."""
        if action_id != "open":
            return False
        if error is None or error.error_code == "stopped" or (error.payload or {}).get("possibly_holding", False):
            return True
        return error.error_code == "refused" and any(t in str(error) for t in ("on the handle", "holding the handle"))

    def _ui_stopped_note(self, action_id):
        """What the Stopped notice adds: the hand may be on the handle (an open; the closes push with the hand and
        go_to_start never touches the door), and the wheelchair has moved (drive_base, close_base)."""
        note = ui_text.STOPPED_OPEN if action_id == "open" else ""
        if getattr(self, "_drove", False):
            note += f" {ui_text.DROVE} {ui_text.DROVE_TODO}"
        return note.strip()

    @contextlib.contextmanager
    def _ui_driving(self, action_id, move):
        """Around a drive_base move of the wheelchair, on a UI button: the moving panel says the wheelchair is driving
        (`move` m, + back, or None during docking), with a Stop button. Restore the action's moving text
        when the drive ends. A panel failure is logged. A direct goal has no panel."""
        ui = getattr(self, "_ui", None)

        def show(message):
            try:
                ui.moving(message)
            except Exception as e:
                self.get_logger().warning(f"UI driving panel: couldn't show it: {e!r}")

        if ui is not None:
            show("Docking the wheelchair. Keep the route clear." if move is None else ui_text.driving(move))
        yield
        if ui is not None:  # not after a drive that raised: the Stopped or failure notice follows
            show(getattr(self, "_ui_moving", None) or UI_MOVING[action_id])

    def _ui_failed(self, ui, action_id, error):
        """The failure on the UI (Done): its reason in plain words, the state it leaves things in, what to do
        (ui_text, from the error's own message). It never hides the failure it reports: anything it raises is only
        logged."""
        try:
            if error is not None and error.error_code == "arm_not_home":  # close_base: the door shut, the arm didn't
                ui.error(ui_text.ARM_NOT_HOME, title=UI_DONE[action_id], timeout_s=constants.UI_NOTICE_TIMEOUT_S)
                return
            message = ui_text.failure(
                action_id,
                error,
                maybe_holding=self._ui_maybe_holding(action_id, error),
                drove=bool(getattr(self, "_drove", False)),
            )
            ui.error(message, title=f"Couldn't {UI_WHAT[action_id]}", timeout_s=constants.UI_NOTICE_TIMEOUT_S)
        except Exception as e:
            self.get_logger().warning(f"UI failure panel: couldn't show it: {e!r}")

    def _ui_answer(self, ui, what, pressed, yes):
        """A question's answer: True once `yes` was pressed; False with no UI session to ask on. No answer in
        UI_PROMPT_TIMEOUT_S raises no_answer. (Stop, or a cancel, has already raised Cancelled in ui.ask.)"""
        self.get_logger().info(f"UI prompt {what!r}: {pressed or 'no answer'}")
        if pressed == yes:
            return True
        if not ui.connected:
            return False
        raise EngineError("no_answer", f"no answer on the UI in {constants.UI_PROMPT_TIMEOUT_S:.0f} s", True)

    def _confirm_open_phase(self, ctx, phase):
        ctx.checkpoint()
        descriptions = {
            "look": "The chair must be parked at the surveyed mark. Confirm to look and plan.",
            "approach": "Verify the path and open jaws. Confirm to approach the handle.",
            "close": "Verify the jaws straddle the bar. Confirm to close the gripper.",
            "pull": "Verify the grasp and door sweep. Confirm to pull.",
            "release": "Verify the supported door and stationary arm. Confirm to release the grip.",
            "withdraw": "Verify the jaws are clear of the bar and the path is clear. Confirm to continue off the bar.",
        }
        ui = self._ui
        pressed = ui.ask(
            descriptions[phase],
            [{"button_id": phase, "label": "Continue"}],
            timeout_s=constants.UI_PROMPT_TIMEOUT_S,
        )
        ctx.checkpoint()
        if pressed != phase:
            raise EngineError(
                "step_through_stopped",
                f"No confirmation for the {phase} phase. The action ended before that phase.",
                payload={"possibly_holding": phase in {"pull", "release", "withdraw"}},
            )
        ui.moving(UI_MOVING["open"])

    def _step_open_phase(self, ctx, stops, timeout_s, phase):
        """confirm_phase for a goal with stop_after: the same stops as the touchscreen's step-through, answered on
        /fridge/stage/step (stage_viz.wait_step). A phase whose stage was not named goes straight on."""
        from . import stage_viz

        ctx.checkpoint()
        name = stage_viz.STOP_BEFORE.get(phase)
        if name not in stops:
            return
        answer = self._stage.wait_step(name, timeout_s, ctx.checkpoint)
        ctx.checkpoint()
        if answer != "continue":
            raise EngineError(
                "step_through_stopped",
                f"Stopped after the {name} stage ({answer}). The arm holds where it is. {stage_viz.STOPS[name][2]}.",
                recoverable=True,
                payload={"possibly_holding": stage_viz.STOPS[name][1], "stopped_after": name},
            )

    def _ui_ask_move(self, ui, action_id, move, then):
        """Ask for the wheelchair move `move` (m, + back), then Continue (or Stop)."""
        way = "back, away from the fridge" if move > 0 else "forward, toward the fridge"
        message = (
            f"Move your wheelchair straight {way}, about {abs(move) * 100:.0f} cm, without turning it. "
            f"Then press Continue to {then}."
        )
        buttons = [{"button_id": "continue", "label": "Continue"}]
        pressed = ui.ask(message, buttons, timeout_s=constants.UI_PROMPT_TIMEOUT_S)
        return self._ui_answer(ui, "wheelchair move", pressed, "continue")

    def _ui_ask_retry(self, ui, action_id, label, error):
        """A recoverable refusal: what happened and what to change (ui_text), and the same button to try again (or
        Stop)."""
        message = ui_text.retry_prompt(action_id, error, label)
        buttons = [{"button_id": "retry", "label": label}]
        title = f"Couldn't {UI_WHAT[action_id]}"
        pressed = ui.ask(message, buttons, timeout_s=constants.UI_PROMPT_TIMEOUT_S, title=title, style="warning")
        return self._ui_answer(ui, "try again", pressed, "retry")

    def _contact_expected(self, execute, action_id):
        """`action_id`'s contact thresholds for the length of the block, the driver's default after. A dry run and
        the mock ask the driver nothing."""
        if not execute or self.mock:
            return contextlib.nullcontext()
        return self._contact.during(self.cfg[f"{action_id}_contact_thresholds"])

    def _open_contact(self, on):
        """The open's contact with the door starts (its thresholds) or is over (the driver's default)."""
        if on:
            self._contact.raise_to(self.cfg["open_contact_thresholds"])
        else:
            self._contact.restore()

    def _open_scene_camera(self, camera, checkpoint):
        topics = tuple(self.cfg[k] for k in ("scene_color_topic", "scene_camera_info_topic", "scene_depth_topic"))
        if not all(topics):
            raise dc.Refused("The fridge look needs the scene RGB-D camera topics")
        return (
            camera
            if self.cfg["detect_camera"] == "scene"
            else WristCamera(
                self,
                *topics,
                rammp_arm.FRAME,
                sam3=self.sam3,
                sam3_prompts=self.cfg["sam3_prompts"],
                sam3_threshold=self.cfg["sam3_threshold"],
                checkpoint=checkpoint,
            )
        )

    def _detect_open_with_scene_fallback(self, camera, checkpoint):
        try:
            return open_door.detect(self.arm)
        except dc.Refused:
            scene = self._open_scene_camera(camera, checkpoint)
            self.get_logger().info("Fridge wrist look refused. Trying the scene view.")
            try:
                dc.set_camera(scene)
                scene.require_frames_after_now()
                return open_door.detect(self.arm)
            finally:
                dc.set_camera(camera)

    def _dock_open(self, ctx, world, camera, speed, cfg, *, planner=None, guided=False, autonomous=True, preview=None):
        if self.cfg["door_normal"] == "square":
            raise dc.Refused("Docking needs a measured door normal")
        if not np.allclose(self.cfg["chair_back_dir"], [1.0, 0.0]):
            raise dc.Refused("Docking needs the Gen1.5 arm mount square to the wheelchair")
        scene = self._open_scene_camera(camera, ctx.checkpoint)
        mount = np.asarray(self.cfg["docking_axle_to_mount_xy"], float)
        odom = np.asarray(self.cfg["docking_odom_to_axle_xy"], float)
        if any(offset.shape != (2,) or not np.isfinite(offset).all() for offset in (mount, odom)):
            raise dc.Refused("Invalid docking axle calibration")

        target_handle = np.asarray(self.cfg.get("docking_target_handle_xy", docking.TARGET_HANDLE), float)
        target_yaw = np.radians(self.cfg.get("docking_target_yaw_deg", np.degrees(docking.TARGET_YAW)))
        if target_handle.shape != (2,) or not np.isfinite([*target_handle, target_yaw]).all():
            raise dc.Refused("Invalid docking target")
        target = {}
        if not np.array_equal(target_handle, docking.TARGET_HANDLE) or target_yaw != docking.TARGET_YAW:
            target = dict(target_handle=target_handle, target_yaw=target_yaw)

        def look():
            scene.require_frames_after_now()
            dc.set_camera(scene)
            try:
                return open_door.detect(self.arm, for_docking=True)
            except dc.Refused:
                if camera is scene:
                    raise
                self.get_logger().info("Docking scene look refused. Trying the stationary wrist view.")
                dc.set_camera(camera)
                camera.require_frames_after_now()
                return open_door.detect(self.arm, for_docking=True)
            finally:
                dc.set_camera(camera)

        guided_mark = (
            getattr(self, "_ui", None) is not None
            and self.cfg.get("guided_docking_enabled")
            and self.cfg.get("guided_parking_instruction", "").strip()
        )
        raw_arrival = not guided and not guided_mark

        def parked_joints_and_layers():
            q = np.asarray(self.arm.joint_states().position, float)
            start = np.radians(self.cfg["start_joints_deg"])
            if not np.isfinite(q).all() or _joint_gap_deg(start, q) > constants.START_REACHED_DEG:
                raise dc.Refused("Move the arm to the verified Fridge start pose before docking")
            boxes, padding = world.door_sweep_boxes()
            if not boxes:
                raise dc.Refused("Docking requires the deployed chair and occupant geometry")
            return q, boxes, padding

        def check_arrival():
            q, boxes, padding = parked_joints_and_layers()
            arm_boxes = arrival.arm_envelopes(self._fk, q)
            scene.require_frames_after_now()
            try:
                frame = scene.grab()
            except RuntimeError as error:
                raise dc.Refused(arrival.REPARK) from error
            return arrival.reverse_distance(frame, boxes, arm_boxes, padding)

        def arrival_relook():
            scene.require_frames_after_now()
            obstacles = arrival.relook_obstacle(scene.grab())
            wrist = camera
            if camera is scene:
                wrist = WristCamera(
                    self,
                    self.cfg["color_topic"],
                    self.cfg["camera_info_topic"],
                    self.cfg["depth_topic"],
                    rammp_arm.FRAME,
                    self.cfg["camera_frame"],
                    sam3=self.sam3,
                    sam3_prompts=self.cfg["sam3_prompts"],
                    sam3_threshold=self.cfg["sam3_threshold"],
                    checkpoint=ctx.checkpoint,
                )
            dc.set_camera(wrist)
            try:
                return open_door.detect_after_arrival_relook(self.arm, planner, wrist, obstacles)
            finally:
                dc.set_camera(camera)

        route_guard = docking.ParkedRouteGuard(
            world.sweep_config, self.arm.robot_description, self._fk, mount, raw_arrival, self.get_logger().warning
        )

        def guard(geom, route):
            q, boxes, padding = parked_joints_and_layers()
            route_guard.check(geom["closed_model"], q, boxes, padding, route)

        def confirm(detected):
            if camera is scene:
                return detected

            def wrist_look():
                camera.require_frames_after_now()
                # Predictive docking may still have a planner request and a
                # checked ready prefix to reverse on a refused observation.
                if (
                    planner is not None
                    and preview is None
                    and self.cfg.get("open_wrist_relook_enabled")
                    and self.cfg["door_normal"] == "handle_model"
                ):
                    return open_door.detect_with_wrist_relook(
                        self.arm, planner, camera, lambda: detected[0]["closed_model"]
                    )
                return open_door.detect(self.arm)

            return docking.confirm_wrist(self.base, self.arm, detected, wrist_look, odom, mode_entered=self._drove)

        drive_cfg = {
            **cfg,
            "docking_max_linear_speed": self.cfg["docking_max_linear_speed"],
            "docking_max_yaw_speed": self.cfg["docking_max_yaw_speed"],
        }
        guidance = None
        with contextlib.ExitStack() as ui_motion:

            def moving():
                self._drove = True
                ui_motion.enter_context(self._ui_driving("open", None))
                ctx.progress("open", 0.0, "Docking the wheelchair. Keep the route clear.", pausable=False)

            if guided:
                ui = self._ui
                guidance = self._guidance_options(camera, scene, look, target_handle, ui)

                def show(distance, turn):
                    message = docking.guidance_text(distance, turn)
                    ui.moving(message)
                    if not ui.connected:
                        raise dc.Refused("Guided docking needs the wheelchair instructions panel")
                    self._guided = True
                    ctx.progress("open", 0.0, message, pausable=False)

                with ui.overlay_shown() if guidance["on_wait"] is not None else contextlib.nullcontext():
                    detected, iterations = docking.guide(
                        self.base,
                        self.arm,
                        ctx,
                        guidance["look"],
                        guard,
                        axle_to_mount=mount,
                        odom_to_axle=odom,
                        show=show,
                        coarse=autonomous,
                        geometry=guidance["geometry"],
                        ready=None if autonomous else guidance["ready"],
                        on_wait=guidance["on_wait"],
                        **target,
                    )
                ui.moving("Checking the parking position. Keep the wheelchair stopped.")
            if autonomous:
                detected, iterations = docking.dock(
                    self.base,
                    self.arm,
                    ctx,
                    look,
                    guard,
                    speed=speed,
                    cfg=drive_cfg,
                    axle_to_mount=mount,
                    odom_to_axle=odom,
                    on_motion=moving,
                    on_route=preview,
                    confirm=confirm,
                    arrival_check=check_arrival if raw_arrival else None,
                    arrival_relook=(
                        arrival_relook if planner is not None and self.cfg.get("open_wrist_relook_enabled") else None
                    ),
                    **target,
                )
        ctx.progress("open", 0.0, f"Dock confirmed after {iterations} correction(s)", pausable=False)
        if autonomous or (guided and guidance["wrist"](detected)):
            return detected  # the guidance's last look is the wrist's: the open's detection itself
        return confirm(detected)

    def _guidance_options(self, camera, scene, scene_look_fn, target_handle, ui):
        """guide()'s look, geometry, parked test and overlay for guided docking (the guided_* parameters), and
        `wrist(detected)`: whether a detection guide() returned is the wrist camera's."""
        wrist_looks = bool(self.cfg["guided_wrist_looks"]) and camera is not scene

        def look():
            if not wrist_looks:
                return scene_look_fn()
            camera.require_frames_after_now()
            try:
                detected = open_door.detect(self.arm, for_docking=True)
            except dc.Refused as error:
                self.get_logger().info(f"Guided docking: the wrist sees no handle ({error}). Trying the scene view.")
                return scene_look_fn()
            detected[0][WRIST_LOOK] = True  # a mark on the detection itself: id() of a freed dict can come back
            return detected

        geometry = None
        if self.cfg["guided_carry_estimates"]:

            def geometry(handle, normal):
                return open_door.geometry_from_handle(handle, normal, for_docking=True)

        ready = None
        lib = open_door.PLAN_LIBRARY
        if lib is not None:
            radius, least = float(self.cfg["guided_ready_radius_m"]), int(self.cfg["guided_ready_min_planned"])

            def ready(handle, normal):
                """Parked where every planned handle near hooked; None (the docking tolerance decides) where the
                library planned too few near this handle, e.g. a handle at another height than the sweep's."""
                hooked, planned = lib.feasible(handle, plan_library.door_yaw_deg(normal), radius=radius)
                if planned < least:
                    return None
                return hooked == planned

        on_wait = None
        if self.cfg["guided_overlay"]:
            from cv_bridge import CvBridge  # here: the image's, not needed to plan

            bridge, length = CvBridge(), float(self.cfg.get("handle_length_m", 0.25))

            def publish(handle, normal):
                frame = camera.grab(0.2)
                target = np.r_[target_handle, handle[2]]
                image = guidance_overlay.draw(frame["rgb"], frame["K"], frame["base_T_cam"], target, handle, length)
                ui.publish_overlay_image(bridge.cv2_to_imgmsg(image, "bgr8"))

            on_wait = guidance_overlay.Throttle(publish, 0.25, time.monotonic, self.get_logger().warning)
        return dict(
            look=look,
            geometry=geometry,
            ready=ready,
            on_wait=on_wait,
            wrist=lambda detected: bool(detected[0].get(WRIST_LOOK)),
        )

    def _close_base(self, params, ctx, scene=None, taps=None):
        self._contact.restore()  # asks only if the default did not come back when the last action ended
        settings = {key: params.get(key, default) for key, default in base_close.SETTINGS.items()}
        if not isinstance(params.get("execute", False), bool) or not isinstance(settings["home"], bool):
            raise EngineError("bad_params", "'execute' and 'home' must be booleans", recoverable=True)
        for key, value in settings.items():
            if key != "home" and (isinstance(value, bool) or not isinstance(value, float | int)):
                raise EngineError("bad_params", f"'{key}' must be a number", recoverable=True)
        if not 0.0 < settings["base_speed"] <= self.cfg["base_max_speed"]:
            raise EngineError(
                "bad_params", f"'base_speed' must be in (0, {self.cfg['base_max_speed']}] m/s", recoverable=True
            )
        for key in ("base_max_m", "look_back_max_m"):
            if not math.isfinite(settings[key]) or settings[key] < 0:
                raise EngineError("bad_params", f"'{key}' must be finite and nonnegative", recoverable=True)
        if not math.isfinite(settings["force_stop_n"]) or settings["force_stop_n"] <= 0:
            raise EngineError("bad_params", "'force_stop_n' must be finite and positive", recoverable=True)
        if not 0.0 < settings["hold_force_n"] <= settings["force_stop_n"]:
            raise EngineError("bad_params", "'hold_force_n' must be in (0, force_stop_n]", recoverable=True)
        if not 0.0 < settings["arm_speed"] <= 1.0:
            raise EngineError("bad_params", "'arm_speed' must be in (0, 1]", recoverable=True)
        if self.mock:
            ctx.progress("close_base", 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}
        container = self._ui_holding("close_base")  # the gripper decides, as for the close
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        ctx.progress("close_base", 0.0, note or ("executing" if execute else "dry run"))
        ctx.checkpoint()
        if self._fk is None:
            self._fk = Chain(self.arm.robot_description())
        camera = scene() if scene is not None else self._scene_camera(ctx)  # scene: the UI press's, shared
        # ui_planning_view, on a UI press: the routes close_base checks on the live scene camera until the arm moves
        view = None
        if self.cfg.get("ui_planning_view") and getattr(self, "_ui", None) is not None:
            # taps: the press's scene subscriptions (a UI press); None: the view subscribes for this goal
            view = close_view.view(self._ui, container, log=self.get_logger().warning, taps=taps() if taps else None)
            view.begin(self, lambda: camera)
        dc.set_output(view.tee(self.get_logger().info) if view is not None else self.get_logger().info)
        failed = True  # a failure keeps the view's last picture up beside the failure notice; a Stop does not
        try:
            report = base_close.run(self, ctx, self._fk, camera, execute, container=container, view=view, **settings)
            failed = False
        except Cancelled:
            failed = False
            raise
        except dc.Refused as e:
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        except BaseError as e:
            raise EngineError(
                "base_stopped",
                f"{e} -- the base is stopped and the arm holds where it is; check where the wheelchair is before any "
                "new goal",
                recoverable=True,
            ) from e
        finally:
            dc.set_output(None)
            if view is not None:
                view.end(failed=failed)
        if execute:  # the door's record cleared, as after the arm-only close (UI_DOOR_NEEDS)
            ctx.update_object(self.instance_id, opened=None)
        if report.get("arm_not_home"):
            # the door is shut, but the back-off or the move home stopped short (an e-stop, lost control, an aborted
            # move): the goal fails, so nothing goes on as if the arm were home
            raise EngineError(
                "arm_not_home",
                f"the door is shut, but {report['arm_not_home']} -- the arm is not home; check it before any new goal",
                recoverable=False,
                payload={**report, "note": note},
            )
        return {**report, "note": note}

    def _scene_camera(self, ctx):
        """The scene RGB-D camera, for this action only (its subscriptions end with it): close_base's look, and the
        close's measure of the wheelchair's move since the open (relocalize)."""
        return WristCamera(
            self,
            self.cfg["scene_color_topic"],
            self.cfg["scene_camera_info_topic"],
            self.cfg["scene_depth_topic"],
            rammp_arm.FRAME,
            "",
            checkpoint=ctx.checkpoint,
        )

    def _execute(self, action_id, params, ctx):
        self._contact.restore()  # asks only if the default did not come back when the last action ended
        if action_id != "open" or not self.cfg.get("open_timing_enabled", False):
            return self._execute_action(action_id, params, ctx)
        with timing.record() as trace:
            try:
                result = self._execute_action(action_id, params, ctx)
            except EngineError as error:
                error.payload = {**(error.payload or {}), "timing": trace.diagnostics()}
                raise
            result["timing"] = trace.diagnostics()
            return result

    def _execute_action(self, action_id, params, ctx):
        goal_t0 = time.monotonic()  # the close logs how long the user waited, still, from here to its first motion
        self._drove = False  # whether this goal has driven the wheelchair (drive_base)
        self._guided = False
        profile = "standard"
        if action_id == "open":
            params = {
                "profile": self.cfg.get("open_profile", "standard"),
                "hook_fallback": self.cfg.get("open_hook_fallback", True),
                "base_moves": self.cfg.get("open_base_moves", True),
                "execute": self.cfg.get("open_execute", False),
                **params,
            }
            profile = params["profile"]
        if profile not in ("standard", "fast", "hook"):
            raise EngineError("bad_params", "'profile' must be standard, fast or hook", recoverable=True)
        fast = profile in ("fast", "hook")
        default_speed = constants.CLOSE_SPEED if action_id == "close" else 0.7 if fast else 1.0
        if action_id == "open":
            default_speed = self.cfg.get("open_speed", default_speed)
        if action_id == "close":
            default_speed = self.cfg.get("close_speed", default_speed)
        speed = float(params.get("speed", default_speed))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        drive_base = bool(params.get("drive_base", False))
        base_speed = float(params.get("base_speed", base_drive.SPEED_DEFAULT))
        if drive_base and not 0.0 < base_speed <= self.cfg["base_max_speed"]:
            raise EngineError(
                "bad_params", f"'base_speed' must be in (0, {self.cfg['base_max_speed']}] m/s", recoverable=True
            )
        if drive_base and params.get("chair_moved"):
            raise EngineError(
                "bad_params",
                "drive_base drives the wheelchair itself; chair_moved is for after you moved it by hand -- send one",
                recoverable=True,
            )
        # release_only is the recovery after a stop that holds the handle (let go, back straight off): a direct goal,
        # never stepped, so commissioning has a software release
        release_only = action_id == "open" and bool(params.get("release_only"))
        step_through = action_id == "open" and execute and self.cfg.get("open_step_through", False) and not release_only
        if step_through and (
            getattr(self, "_ui", None) is None
            or profile != "standard"
            or drive_base
            or params.get("base_moves", True)
            or params.get("chair_moved")
            or self.cfg.get("open_wrist_relook_enabled")
        ):
            raise EngineError(
                "step_through_parked_only",
                "Step-through requires the stationary Open Fridge button, with wrist re-look motion disabled.",
                recoverable=True,
            )
        if action_id == "go_to_start":  # mock too: self.arm's mock plans and moves the mock joints
            return self._go_to_start(ctx, execute, speed, note, step=str(params.get("step", "")))
        if self.mock:
            ctx.progress(action_id, 1.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}

        ctx.checkpoint()
        if self._fk is None:  # the arm's own model, as the planner plans on it (/arm/robot_description)
            self._fk = Chain(self.arm.robot_description())
        world = self._planner_world()
        planner = Planner(
            self.arm, world, self._fk, ctx.checkpoint, budget_s=constants.PLAN_BUDGET_S, door_checks=self._door_checks()
        )
        if step_through:
            planner.confirm_phase = partial(self._confirm_open_phase, ctx)
            planner.confirm_phase("look")
        stops = params.get("stop_after") or [] if action_id == "open" and not release_only else []
        if stops:  # the same stops, answered from a terminal: stage_viz_enabled only, never with the touchscreen's
            from . import stage_viz

            stops = set(stage_viz.STOPS) if "all" in stops else set(stops)
            if getattr(self, "_stage", None) is None or step_through or stops - set(stage_viz.STOPS):
                raise EngineError(
                    "bad_params",
                    "stop_after needs stage_viz_enabled true and open_step_through false, and takes "
                    f"{list(stage_viz.STOPS)} or all",
                    recoverable=True,
                )
            if execute and (
                profile != "standard"
                or drive_base
                or params.get("base_moves", True)
                or params.get("chair_moved")
                or self.cfg.get("open_wrist_relook_enabled")
                or self.cfg.get("open_plan_during_pull")
                or stops - {"look", "search", "approach"}
            ):
                raise EngineError(
                    "bad_params",
                    "Powered terminal stepping requires a stationary Standard open and permits only "
                    "look, search and approach stops.",
                    recoverable=True,
                )
            step_timeout_s = float(params.get("step_timeout_s", 600.0))
            if not (math.isfinite(step_timeout_s) and step_timeout_s > 0.0):
                raise EngineError("bad_params", "'step_timeout_s' must be finite and above 0", recoverable=True)
            if not execute and stops - {"look"}:  # a dry goal returns after its plan: it never reaches these
                skipped = f"DRY RUN: no stop after {sorted(stops - {'look'})} (a dry goal can only stop after look)"
                note = f"{note}. {skipped}" if note else skipped
            step = partial(self._step_open_phase, ctx, stops, step_timeout_s)
            # none of look, search and approach holds the handle: an empty close lets go as in an open without stops
            planner.hold_on_failure = bool(stops - {"look", "search", "approach"})
            planner.confirm_phase = step
            planner.confirm_plan = partial(step, "plan")
        # the camera's subscriptions and tf buffer are this action's: the engine destroys them when it ends
        camera = WristCamera(  # the detection camera (detect_camera): the wrist's or the scene's
            self,
            *self.detect_topics,
            rammp_arm.FRAME,
            self.cfg["camera_frame"] if self.cfg["detect_camera"] == "wrist" else "",
            sam3=self.sam3,
            sam3_prompts=self.cfg["sam3_prompts"],
            sam3_threshold=self.cfg["sam3_threshold"],
            checkpoint=ctx.checkpoint,
        )
        if action_id == "open" and execute and self.cfg.get("motion_camera_timeout_s", 0.0) > 0:
            planner.motion_monitor = partial(self._check_open_camera, camera)
        dc.set_camera(camera)
        dc.set_output(self.get_logger().info)
        shared_open.configure(CHECKPOINT=ctx.checkpoint)  # a cancel stops a long plan, not only a motion
        line_up_ui, self._line_up_ui = getattr(self, "_line_up_ui", None), None
        if action_id == "open" and execute and line_up_ui is not None:
            self._line_up(ctx, line_up_ui, camera)  # at the start pose, before the open's own looks
        stage = getattr(self, "_stage", None) if action_id == "open" else None
        if stage is not None:  # the live view: it listens, nothing else changes
            dc.set_output(stage.tee(self.get_logger().info))
            shared_open.configure(LOOK_HOOK=stage.on_look)
            world.on_push = stage.on_world
            stage.begin(self.arm, open_door, self.base if drive_base else None)
            stage.watch_planner(planner)
        view = None
        if action_id == "open" and self.cfg.get("ui_planning_view") and getattr(self, "_ui", None) is not None:
            view = ui_view.view(  # the UI's view of the open: it listens too
                self._ui,
                {k: self.cfg[k] for k in constants.MEASURED},
                1 if self.cfg["hinge_side"] == "left" else -1,
                log=self.get_logger().warning,
            )
            dc.set_output(view.tee(stage.tee(self.get_logger().info) if stage else self.get_logger().info))
            looks = [h for h in (stage and stage.on_look, view.on_look) if h]
            shared_open.configure(LOOK_HOOK=lambda *a: [h(*a) for h in looks])
            view.begin(self, dc.camera)
            view.watch_legs(planner)
            handling = sys.exc_info()[1]  # an exception this goal runs inside the handler of is not its own failure
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        log_args = {**params, "execute": execute}
        # a dry run gets it too, for its messages; it refuses to drive unless the goal executes
        drive_chair = None
        may_park = (
            action_id == "open"
            and bool(params.get("base_moves", True))
            and not params.get("release_only")
            and not params.get("chair_moved")
        )
        docking_requested = may_park and drive_base and bool(self.cfg.get("docking_enabled"))
        guidance_requested = (
            may_park
            and bool(self.cfg.get("guided_docking_enabled"))
            and getattr(self, "_ui", None) is not None
            and not (docking_requested and self.cfg.get("guided_parking_instruction", "").strip())
        )
        if drive_base:
            base_cfg = {k: self.cfg[k] for k in base_drive.PARAMS}
            move_chair = partial(
                base_drive.move_chair,
                self.base,
                self.arm,
                ctx,
                speed=min(base_speed, 0.05) if docking_requested else base_speed,
                cfg=base_cfg,
                execute=execute,
                keep_heading=docking_requested,
            )

            def drive_chair(move):
                mode_entered = self._drove
                self._drove = True  # from its first command on, wherever it ends: the UI then never retries
                with self._ui_driving(action_id, move):  # a UI button's panel says the wheelchair is driving
                    return move_chair(move, mode_entered=mode_entered)

        try:
            # before the arm moves, if this goal may drive the base: its odometry and the arm's e-stop status are there
            may_dock = (docking_requested or guidance_requested) and execute
            if action_id == "open":
                may_drive = (
                    bool(params.get("push_open", True))
                    and not params.get("release_only")
                    and bool(params.get("base_moves", True))
                )
            else:
                may_drive = params.get("chair_back") is None or float(params["chair_back"]) != 0
            if (drive_base and may_drive) or may_dock:
                base_drive.check(self.base, self.arm)

            def dock_open(preview=None):
                if guidance_requested:
                    detected = self._dock_open(
                        ctx,
                        world,
                        camera,
                        base_speed,
                        self.cfg,
                        planner=planner,
                        guided=True,
                        autonomous=docking_requested,
                    )
                else:
                    detected = self._dock_open(
                        ctx, world, camera, base_speed, base_cfg, planner=planner, preview=preview
                    )
                return detected

            def start_wrist():
                def scene_model():
                    scene = self._open_scene_camera(camera, ctx.checkpoint)
                    scene.require_frames_after_now()
                    dc.set_camera(scene)
                    try:
                        geom, _ = open_door.detect(self.arm, for_docking=True)
                        return geom["closed_model"]
                    finally:
                        dc.set_camera(camera)

                return open_door.detect_with_wrist_relook(self.arm, planner, camera, scene_model)

            def retry_wrist():
                if self.cfg["detect_camera"] == "wrist":
                    camera.require_frames_after_now()
                    return open_door.detect(self.arm)
                wrist = WristCamera(
                    self,
                    self.cfg["color_topic"],
                    self.cfg["camera_info_topic"],
                    self.cfg["depth_topic"],
                    rammp_arm.FRAME,
                    self.cfg["camera_frame"],
                    sam3=self.sam3,
                    sam3_prompts=self.cfg["sam3_prompts"],
                    sam3_threshold=self.cfg["sam3_threshold"],
                    checkpoint=ctx.checkpoint,
                )
                dc.set_camera(wrist)
                try:
                    return open_door.detect(self.arm)
                finally:
                    dc.set_camera(camera)

            if action_id == "open":
                detect_open = dock_open if may_dock else None
                if (
                    detect_open is None
                    and self.cfg.get("open_scene_fallback_enabled")
                    and self.cfg["detect_camera"] == "wrist"
                ):
                    detect_open = partial(self._detect_open_with_scene_fallback, camera, ctx.checkpoint)

                ok = open_door.run(
                    self.arm,
                    planner,
                    execute,
                    swing_deg=params.get("swing_deg"),
                    push=bool(params.get("push_open", True)),
                    release_only=bool(params.get("release_only", False)),
                    speed=speed,
                    log_args=log_args,
                    grasp_offset=float(params.get("grasp_offset_m", self.cfg.get("open_grasp_offset_m", 0.0))),
                    save_door=bool(params.get("save_door", False)),
                    around=bool(params.get("around", True)),
                    chair_moved=bool(params.get("chair_moved", False)),
                    chair_back_dir=self.cfg["chair_back_dir"],
                    drive_chair=drive_chair,
                    base_moves=bool(params.get("base_moves", True)) and not (guidance_requested and not drive_base),
                    search_alternate_placements=bool(params.get("search_alternate_placements", False)),
                    staging=np.radians(self.cfg["start_joints_deg"]),
                    progress=lambda fraction, message: ctx.progress(action_id, fraction, message, pausable=False),
                    detect_at_dock=detect_open,
                    detect_at_start=start_wrist
                    if execute
                    and self.cfg.get("open_wrist_relook_enabled")
                    and self.cfg["detect_camera"] == "wrist"
                    and self.cfg["door_normal"] == "handle_model"
                    else None,
                    detect_retry=retry_wrist,
                    allow_short_handoff=docking_requested,
                    short_reentry=bool(params.get("short_reentry", fast)),
                    fast=fast,
                    hook=profile == "hook",
                    hook_fallback=bool(params.get("hook_fallback", True)),
                    predictive=fast and may_dock and docking_requested and not guidance_requested,
                    on_contact=None if self.mock else self._open_contact,  # the mock has no driver to ask
                )
                if ok and execute:  # the door file is true now: the scene frame the close measures the move from
                    relocalize.capture_reference(self._scene_camera(ctx))
                if ok and push_open.NEXT_STEP:  # the wheelchair move it asks for, where the goal was sent
                    ctx.progress(action_id, 1.0, push_open.NEXT_STEP)
                    note = f"{note}. {push_open.NEXT_STEP}" if note else push_open.NEXT_STEP
            else:
                settings = {k: v for k, v in params.items() if k in close_door.GOAL_SETTINGS}
                ok = close_door.run(
                    self.arm,
                    planner,
                    execute,
                    chair_back_dir=self.cfg["chair_back_dir"],
                    speed=speed,
                    log_args=log_args,
                    drive_chair=drive_chair,
                    pushing=partial(self._contact_expected, execute, "close"),
                    goal_t0=goal_t0,
                    # the scene camera measures the wheelchair's move since the open (the wrist sees the container)
                    scene=self._scene_camera(ctx) if settings.get("relocalize", True) else None,
                    world_holding=((getattr(self, "world_state_snapshot", None) or {}).get("gripper") or {}).get(
                        "holding"
                    ),
                    **settings,
                )
                chair_back = close_door.LAST_CHAIR_BACK or 0.0  # the move the plan used
                if ok and not execute and chair_back != 0 and drive_base:
                    next_step = (
                        f"Plan OK. With execute true and drive_base true the base drives the wheelchair "
                        f"{close_door.how_moved(chair_back)} at {base_speed:.2f} m/s, then closes."
                    )
                    ctx.progress(action_id, 1.0, next_step)
                    note = f"{note}. {next_step}" if note else next_step
                elif ok and not execute and chair_back != 0 and not settings.get("chair_moved"):
                    # the plan passed: say, where the goal was sent (feedback and the result), what comes next
                    next_step = (
                        f"Plan OK. {close_door.move_chair(chair_back)}, then send the close with execute true and "
                        "chair_moved true."
                    )
                    ctx.progress(action_id, 1.0, next_step)
                    note = f"{note}. {next_step}" if note else next_step
        except (open_door.Infeasible, open_door.StagingRequired) as e:
            code = "start_staging_required" if isinstance(e, open_door.StagingRequired) else "open_no_motion"
            payload = dict(e.payload)
            if self._drove:
                payload["base_motion_attempted"] = True
            raise EngineError(code, str(e), recoverable=True, payload=payload) from e
        except SweepBlocked as e:
            payload = {**e.payload, **({"base_motion_attempted": True} if self._drove else {})}
            if params.get("chair_moved"):  # the resumed push: the door is part open, so a retry blocks the same way
                raise EngineError("refused", str(e), recoverable=False, payload=payload) from e
            raise EngineError("open_no_motion", str(e), recoverable=True, payload=payload) from e
        except dc.Refused as e:
            payload = {"base_motion_attempted": True} if self._drove else {}
            if action_id == "open" and getattr(open_door, "LAST_CHECKS", None):
                payload["checks"] = dict(open_door.LAST_CHECKS)
            if self.cfg.get("motion_stop_details") and planner.last_motion_stop:
                payload["motion_stop"] = planner.last_motion_stop
            latch = self._contact_latch() if execute and planner.last_motion_stop else ""
            if latch:
                payload["contact_stop"] = latch
            let_go = self._let_go_error(action_id, str(e), latch, payload)
            if let_go is not None:
                raise let_go from e
            raise EngineError(
                "refused",
                f"{e} -- the arm holds where it is{self._latch_words(latch)}",
                recoverable=True,
                payload=payload or None,
            ) from e
        except BaseError as e:  # a wheelchair move stopped part way (or the MIB refused it): the base commanded still
            raise EngineError(
                "base_stopped",
                f"{e} -- the base is stopped and the arm holds where it is; check where the wheelchair is before any "
                "new goal",
                recoverable=True,
            ) from e
        finally:
            self._open_contact(False)  # the default contact thresholds back, also after a refusal or a cancel
            world.clear()  # clear the action's boxes, also after a refusal or cancel
            dc.set_output(None)
            dc.set_camera(None)
            shared_open.configure(CHECKPOINT=None)
            if stage is not None or view is not None:
                shared_open.configure(LOOK_HOOK=None)
            if stage is not None:
                stage.end()
            if view is not None:  # a failure keeps its last picture up beside the failure notice; a Stop does not
                error = sys.exc_info()[1]
                view.end(failed=error is not None and error is not handling and not isinstance(error, Cancelled))
        if not ok:
            payload = None
            if self.cfg.get("motion_stop_details") and planner.last_motion_stop:
                payload = {"motion_stop": planner.last_motion_stop}
            if action_id == "open" and getattr(open_door, "LAST_CHECKS", None):
                payload = {**(payload or {}), "checks": dict(open_door.LAST_CHECKS)}
            latch = self._contact_latch() if execute else ""
            if latch:
                payload = {**(payload or {}), "contact_stop": latch}
            let_go = self._let_go_error(action_id, f"the {action_id} stopped", latch, payload)
            if let_go is not None:
                raise let_go
            short = (getattr(open_door, "LAST_CHECKS", None) or {}).get("hook_short") if action_id == "open" else None
            if short and short.get("backed_off") and not latch:
                # the hook let go short of the open band and the arm backed off (and went home): not at the handle
                raise EngineError(
                    "door_short",
                    f"the hook pull ended with the door ~{short['door_deg']:.0f} deg open, outside the 90 to "
                    f"{open_door.HOOK_ANGLE_DEG + 2:g} deg an open counts"
                    + (" (the grip on the bar was lost)" if short.get("grip_lost") else "")
                    + ": the hand let go and the arm backed off the handle",
                    recoverable=True,
                    payload=payload,
                )
            where = close_door.LAST_STOP if action_id == "close" else None
            if where:  # where the close stopped: the hand left at the door or not, and what to do next
                payload = {**(payload or {}), "close_stop": where["phase"]}
            raise EngineError(
                "stopped",
                f"the {action_id} stopped short -- the arm holds where it is{self._latch_words(latch)}"
                + (f"; it stopped {where['text']}" if where else ""),
                recoverable=True,
                payload=payload,
            )
        # the post-condition (UI_DOOR_NEEDS): the door open after an open. An open that stopped for a wheelchair move
        # left the door part way, the push still to come: not opened yet (the chair_moved goal that pushes it reports
        # that). A close never writes the door closed: its trajectory finishing doesn't show the door shut (WS11-CLOSE:
        # reported closed at 59 deg), and nothing here measures the seal. It clears the record instead, so the door it
        # did shut can be opened again and one it left ajar can be closed again (_ui_unavailable has no objection
        # without a record). A recovery release only clears the hand.
        if execute and action_id == "open" and not release_only and not push_open.NEXT_STEP:
            ctx.update_object(self.instance_id, opened=True)
        elif execute and action_id == "close":
            ctx.update_object(self.instance_id, opened=None)
        result = {"executed": execute, "note": note, "runs_dir": str(dc.RUNS_DIR)}
        if action_id == "open" and push_open.FINAL_ANGLE_DEG is not None:
            result["push_final_angle_deg"] = push_open.FINAL_ANGLE_DEG
        if action_id == "close":  # flick (holding the container) or push (an empty hand)
            result["close_strategy"] = getattr(close_door, "LAST_STRATEGY", None)
        if action_id == "open" and getattr(open_door, "LAST_CHECKS", None):
            result["checks"] = dict(open_door.LAST_CHECKS)
        return result

    def _let_go_error(self, action_id, why, latch, payload):
        """The error of an open that failed after the hook's jaws closed on the bar and then let go
        (open_door.let_go): let_go when the arm backed off the handle, stopped (the hand may be at the handle) when the
        back-off didn't run. None for any other failure."""
        record = (getattr(open_door, "LAST_CHECKS", None) or {}).get("let_go") if action_id == "open" else None
        if not record:
            return None
        text = why if record["words"] in why else f"{why}. Then: {record['words']}"
        if record["backed_off"]:
            return EngineError("let_go", text, recoverable=True, payload=payload or None)
        return EngineError(
            "stopped",
            f"{text} -- the arm holds where it is{self._latch_words(latch)}",
            recoverable=True,
            payload={**(payload or {}), "possibly_holding": not record["released"]},
        )

    def _check_open_camera(self, camera):
        if camera.frame_age_s() > self.cfg["motion_camera_timeout_s"]:
            raise EngineError(
                "camera_motion_stale",
                "The synchronized camera stream stopped. Verify the door and gripper before recovery.",
                recoverable=True,
                payload={"possibly_holding": True},
            )

    def _plan_library(self):
        """open_hook_library, if it was built with this configuration; None otherwise (the open plans unseeded)."""
        path = self.cfg["open_hook_library"]
        if not path or self.cfg["open_profile"] != "hook":
            return None
        if path == "packaged":
            path = str(Path(__file__).with_name("hook_library.jsonl"))
        try:
            expected = plan_library.settings(self.cfg, self.cfg["planner_sweep_config"])
        except OSError as e:
            self.get_logger().warning(f"hook plan library: not used, the planner config is unreadable ({e})")
            return None
        logger = self.get_logger()
        return plan_library.PlanLibrary.load(path, expected, log=logger.info, warn=logger.warning)

    def _line_up_library(self):
        """The line-up's handles (line_up_region): the packaged hook plan library's, read whatever the open's own
        settings: the deployment's hook lags (65, 60, 55, 45 deg) turn it down for planning, but include the 55 and 45
        it was built with, so a handle it hooked is one the open can hook. None when it can't be read: the line-up
        then counts lined up within its tolerance."""
        path = Path(__file__).with_name("hook_library.jsonl")
        try:
            return plan_library.read(path)["entries"]
        except (OSError, ValueError) as error:
            self.get_logger().warning(f"line-up: the hook plan library {path} can't be read ({error}): a fixed box")
            return None

    def _close_library(self):
        """close_library, if it was built with this configuration; None otherwise (the close plans unordered)."""
        path = self.cfg["close_library"]
        if not path:
            return None
        if path == "packaged":
            path = str(Path(__file__).with_name("close_library.jsonl"))
        try:
            expected = close_library.settings(self.cfg, self.cfg["planner_sweep_config"])
        except OSError as e:
            self.get_logger().warning(f"close plan library: not used, the planner config is unreadable ({e})")
            return None
        logger = self.get_logger()
        return close_library.CloseLibrary.load(path, expected, log=logger.info, warn=logger.warning)

    def _door_checks(self):
        """open_swing_checks local: the swing's door checks on the CPU with the planner's collision model (door_checks),
        built once from planner_sweep_config and the arm's model. None (cuRobo checks every stretch) for another mode,
        without the 30 deg mount's planner config, or when that config can't be read."""
        if self.cfg["open_swing_checks"] != "local" or self.cfg["mount_tilt_deg"] != 30:
            return None
        if getattr(self, "_door_checker", None) is None:
            try:
                self._door_checker = DoorChecks(self.cfg["planner_sweep_config"], self.arm.robot_description())
            except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as e:
                self.get_logger().error(
                    f"open_swing_checks local: the planner's collision model is unavailable ({e}); cuRobo checks "
                    "every stretch of the swing instead"
                )
                return None
        return self._door_checker

    def _planner_world(self):
        """Include the chair stand-in on the level mount."""
        return PlannerWorld(
            self.arm,
            extra=[chair_stand_in(self.cfg["chair_keep_out_behind_m"])] if self.cfg["mount_tilt_deg"] == 0 else [],
            sweep_config=self.cfg["planner_sweep_config"] if self.cfg["mount_tilt_deg"] == 30 else None,
        )

    def _go_to_start(self, ctx, execute, speed, note, step=""):
        """Action go_to_start: the arm to start_joints_deg by cuRobo's joint-space plan from where it is, against the
        robot's world (no fridge: it isn't detected yet). A dry run plans it here and says whether it would go;
        executing, the driver plans it from the measured joints and runs it (go_to_joint_config), with no plan of the
        node's own first (12-09: one cuRobo plan, ~0.35 s offline, before a move the driver plans again anyway). A
        refusal names what blocked the plan; a refusal or a stop leaves the arm holding where it is."""
        action_id = "go_to_start"
        target = np.radians(np.asarray(self.cfg["start_joints_deg"], float))
        ctx.checkpoint()
        if self.cfg["look_from_scene"] and not self.mock and not self.cfg.get("go_to_start_stepped"):
            target = self._look_from_scene(ctx, target)
        q_now = np.asarray(self.arm.joint_states().position, float)
        gap = _joint_gap_deg(target, q_now)
        if gap <= constants.START_REACHED_DEG:
            done = f"already at the fridge start pose (every joint within {gap:.1f} deg): nothing moved"
            ctx.progress(action_id, 1.0, done)
            return {"executed": False, "note": f"{note}. {done}" if note else done}
        world = self._planner_world()
        try:
            if not self.mock:
                world.push([], "go_to_start: the robot's world, no fridge (not detected yet)")
            if self.cfg.get("go_to_start_stepped") and not self.mock:
                return self._go_to_start_stepped(ctx, execute, target, note, step)
            if not execute:
                ctx.progress(action_id, 0.0, f"planning to the fridge start pose (furthest joint {gap:.0f} deg away)")
                plan = self.arm.plan_to_joints(list(map(float, target)), list(map(float, q_now)))
                if not plan.success:
                    raise _start_refused(plan.message)
                planned_s = float(plan.t[-1]) if len(plan.t) else 0.0
                done = f"dry run: the fridge start pose plans ({planned_s:.1f} s at full speed); nothing moved"
                ctx.progress(action_id, 1.0, f"{note}. {done}" if note else done)
                return {"executed": False, "note": f"{note}. {done}" if note else done}
            ctx.progress(action_id, 0.1, f"moving to the fridge start pose (furthest joint {gap:.0f} deg away)")
            # As fast as the hook's approach at the same `speed` (its free legs: open_door's hook_free_speed), not
            # GO_TO_SPEED_SCALE x `speed`: at the UI's 1 that was 0.3, a third of the approach's joint speed (12-09)
            scale = max(0.01, min(1.0, speed / open_door.HOOK_DEFAULT_SPEED))
            try:
                reached = self.arm.go_to_joint_config(target, label="go_to_start", speed_scale=scale)
            except ArmRefused as e:  # the driver's plan or its move: the arm holds where it is
                if "PLANNING_FAILED" in str(e):
                    raise _start_refused(e) from e
                raise EngineError(
                    "stopped", f"the move to the fridge start pose: {e} -- the arm holds where it is", recoverable=True
                ) from e
            if not reached:
                raise EngineError(
                    "stopped",
                    f"the move to the fridge start pose stopped short ({self.arm.last_error}) -- the arm holds where "
                    "it is",
                    recoverable=True,
                )
        except dc.Refused as e:  # the planner refused the world
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        finally:
            world.clear()  # clear the action's added boxes
        ctx.progress(action_id, 1.0, "at the fridge start pose")
        return {"executed": True, "note": note}

    def _look_from_scene(self, ctx, reference):
        """look_from_scene: the look joints (rad) for where the scene camera sees the handle (scene_look), or
        `reference` (start_joints_deg), saying why."""
        log = self.get_logger().info
        try:
            if self.cfg["detect_camera"] != "wrist":
                raise dc.Refused("detect_camera is not the wrist's")
            if self._fk is None:
                self._fk = Chain(self.arm.robot_description())
            wrist = WristCamera(
                self, *self.detect_topics, rammp_arm.FRAME, self.cfg["camera_frame"], checkpoint=ctx.checkpoint
            )
            scene = self._open_scene_camera(None, ctx.checkpoint)
            if not wrist.wait_for_frames(10.0):
                raise dc.Refused("no wrist camera frames")
            base_T_cam = wrist.grab()["base_T_cam"]
            if base_T_cam is None:
                raise dc.Refused("no transform from the arm to the wrist camera")
            tool_T_cam = np.linalg.inv(scene_look.pose_matrix(self.arm.get_state()["ee_pos"])) @ base_T_cam
            dc.set_camera(scene)
            dc.set_output(log)
            shared_open.configure(CHECKPOINT=ctx.checkpoint)
            shared_open.FRAME_ARM = self.arm
            scene.require_frames_after_now()
            handle = scene_look.scene_handle()
            joints, why = scene_look.look_joints(
                self._fk, handle, tool_T_cam, reference, self.cfg["look_standoff_m"], self.cfg["look_height_m"]
            )
            if joints is None:
                raise dc.Refused(f"handle {np.round(handle, 3)} from the scene camera: {why}")
        except (dc.Refused, RuntimeError) as e:
            log(f"look_from_scene: {e} -- the look pose is start_joints_deg")
            return reference
        log(
            f"look_from_scene: handle {np.round(handle, 3)} from the scene camera; look joints "
            f"{np.round(np.degrees(joints), 1)} deg, {_joint_gap_deg(joints, reference):.1f} deg at most from "
            "start_joints_deg"
        )
        return joints

    def _go_to_start_stepped(self, ctx, execute, target, note, step):
        """go_to_start_stepped: start_routine's steps at speed 0.2, each confirmed on the UI's panel or, on a direct
        goal, by the goal's `step`. Called with the robot's own world already pushed."""
        action_id = "go_to_start"
        if self._fk is None:
            self._fk = Chain(self.arm.robot_description())
        ui = getattr(self, "_ui", None)

        def confirm(name, text):
            ctx.checkpoint()
            pressed = ui.ask(text, [{"button_id": name, "label": "Continue"}], timeout_s=constants.UI_PROMPT_TIMEOUT_S)
            ctx.checkpoint()
            if pressed != name:
                raise start_routine.Refused(f"no confirmation for the {name} step: nothing more moved")
            ui.moving(UI_MOVING[action_id])

        try:
            result = start_routine.run(
                self.arm,
                self._fk,
                target,
                execute=execute,
                step=step,
                confirm=confirm if ui is not None else None,
                speed_scale=max(0.01, rammp_arm.GO_TO_SPEED_SCALE * constants.START_STEPPED_SPEED),
                say=lambda text: ctx.progress(action_id, 0.5, text),
            )
        except start_routine.Refused as e:
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        except start_routine.Stopped as e:
            raise EngineError("stopped", str(e), recoverable=True) from e
        ctx.progress(action_id, 1.0, result["note"])
        result["note"] = f"{note}. {result['note']}" if note else result["note"]
        return result


def main():
    run(Capability)


if __name__ == "__main__":
    main()
