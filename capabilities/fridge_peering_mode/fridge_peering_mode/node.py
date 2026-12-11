"""The fridge_peering_mode capability: shelf view of an open fridge (docs/shelf_view.md).

One action, `look_inside_fridge` ("Look Inside" on the UI, offered on a selected fridge,
fixed params): the joystick stops driving the chair (the base in SHARED), the arm takes the wrist
camera in front of the fridge and scans it (SAM 3), the items are sorted into rows, and the user
steps between them with the joystick (by default a digital pan within the scan's image: the arm
stays still), then Grab (the arm stops level and centred in front of the
selected item, which goes out in the result and on ~/selected_item) or exit (the arm goes home and
the joystick drives again once it is let go). shelf_view.py has the run's logic; arm_views.py the
arm moves and the scanner; shelf_io.py the joystick, the panel, the base and the wrist feed.

The fridge front is measured when the run starts (front_measure.py: SAM 3 on the scene camera with
the door taken out, cross-checked by a depth plane; the run is refused, nothing moved, when they
disagree) and held for the whole run: the scan, the row views, the item filter (door bins) and
cuRobo's fridge boxes (obstacles.py) all use it. odom3d's tracked fridge (fridge_front.FrontTracker)
gives only where to look and, failing better, the lateral centre.

SAFETY: the arm moves only with `allow_execute:=true`; otherwise the action is offered greyed out
and refused. There is no deadman and this node never publishes /estop: someone stands at the
e-stop whenever allow_execute is on.

    ros2 launch fridge_peering_mode fridge_peering_mode.launch.py use_orchestrator:=false \
        allow_execute:=true
    make action CAP=fridge_peering_mode ACTION=look_inside_fridge PARAMS='{}'
    ros2 topic pub --once /fridge_peering_mode/ui_button std_msgs/String '{data: grab}'
"""

import math
import sys
import threading
import time
import traceback

import numpy as np
from capability_ui import STOPPED_MESSAGE, RunUI, cancel_own_run, sentence

from capability_engine import (
    Action,
    ArmError,
    Cancelled,
    CapabilityEngine,
    ControlTaken,
    EngineError,
    EStopped,
    StreamClosed,
    run,
)
from capability_engine.driver_state import Refused

try:  # vendored in the image (Dockerfile, with the cup route); the offline tests run without it
    from rammp_drinking.ui_goal import UiGoalRetry
except ImportError:  # pragma: no cover

    class UiGoalRetry:  # noqa: D101  (the library's own update and reopen, unchanged)
        pass


from . import body_layers, cavity_shadow, lookat_cache, lookat_early, obstacles, poses, shelf_grab
from . import geometry as geo
from . import items as itm
from .arm_views import VIEWS, Scanner
from .base_shared import SharedBase
from .fridge_front import FRONT_NORMALS, FrontTracker
from .front_live import OdomBuffer, run_drive_confirm
from .front_measure import FrontMeasure, MeasureError, robot_axes
from .gestures import GestureParams
from .safe_cb import install_thread_excepthook, safe_callback
from .shelf_io import (
    FRIDGE_MODEL,
    HOMING,
    MEASURING,
    MODEL_TITLE,
    FeedRenderer,
    Heartbeat,
    RosIo,
    ShelfFeed,
)
from .shelf_view import SessionError, Settings, ShelfView
from .strategies import can as can_strategy
from .strategies import container as container_strategy

ENGINE_ID = "fridge_peering_mode"  # = the package, its image and /<id>/... (make action CAP=)
LOOK = "look_inside_fridge"
TITLE = "Look Inside Fridge"  # the panel's title
LABEL = "Look Inside"  # the button, on a tapped fridge
SCAN_MODES = ("lookat", "views")
LOOKAT_TARGETS = ("ahead", "auto", "front", "orchestrator")
DISABLED_REASON = "arm motion is off: fridge_peering_mode was started with allow_execute false"
FRONT_SOURCES = ("sam3_checked", "odom3d_unsafe")

# ROS parameter -> default. Frames, topics and what is measured on the fridge are per robot (the
# fragment's params:). /ee_state's frame and the goals' frame are arm.frame, not one of these.
PARAMS = {
    "allow_execute": False,
    # the wheelchair base (base_shared.py): with base_shared, the run puts it in SHARED first --
    # the joystick is then this node's and the chair stays still. Not SHARED within
    # base_enter_timeout_s (s): base_shared_required refuses the run, else it runs, warned. Losing
    # it mid-run (e-stop, another node's grant, MibStatus older than base_status_timeout_s) ends
    # the run with the arm holding. Exit hands driving back (release, then ENABLE once the stick
    # is centred) within base_hand_back_timeout_s, else leaves the base IDLE. base_profile: the
    # DriveCommand's profile (0 = LOW; nothing here drives the base)
    "base_shared": True,
    "base_shared_required": True,
    "base_owner_id": "fridge_peering_mode",
    "base_enter_timeout_s": 3.0,
    "base_status_timeout_s": 1.5,
    "base_hand_back_timeout_s": 5.0,
    "base_profile": 0,
    # frames: /ee_state reports driver_ee_frame (the flange); camera_frame (the wrist camera's
    # optical frame, rigid to it) is what is placed, level and upright. up_axis of up_frame is
    # world up; scene_forward_axis of base_frame the robot's forward (the fridge front's normal)
    "base_frame": "arm_mount",
    "driver_ee_frame": "arm_end_effector_link",
    "camera_frame": "wrist_camera_color_optical_frame",
    "static_tf_timeout_s": 5.0,
    "up_frame": "arm_mount",
    "up_axis": "+z",
    "scene_forward_axis": "+x",
    # the fridge front (fridge_front.py): odom3d's (rammp-perception/odom3d) tracked 3D box of the
    # best front_class object (has_pose, score >= front_min_score) on front_detections_topic,
    # its front plane: level normal front_normal ("robot_forward": scene_forward_axis of
    # base_frame; "box_face": the box's level face axis nearest it; "from_arm"), at the box's near
    # extent along it, moved front_offset_m (m, + = into the fridge). Published as TF front_frame
    # (parent arm.frame, z INTO the fridge, y down) at front_tf_hz while at most front_max_age_s
    # (s) old. With front_source odom3d_unsafe, a run averages up to front_hold_frames estimates
    # seen within front_hold_wait_s (s) and holds that; otherwise odom3d's fridge only gives the
    # depth cross-check's 2D box and, failing better, the front's lateral centre
    "front_detections_topic": "/perception/object_detections",
    "front_class": "fridge",
    "front_min_score": 0.3,
    "front_normal": "robot_forward",
    "front_offset_m": 0.0,
    # hot-patch 12-08: front_lateral_offset_m moves the front's centre along its lateral axis
    # (m, + = to the robot's LEFT, i.e. -x of fridge_front_frame), after front_offset_m. odom3d's
    # front sits toward the hinge with the door open. front_fixed: use front_fixed_origin_m
    # (x, y, z in arm.frame) as the front's centre instead of odom3d's (normal still front_normal;
    # front_offset_m and front_lateral_offset_m not applied) and, where > 0,
    # front_fixed_size_m (width, height) as its size; odom3d must still see a fridge.
    "front_lateral_offset_m": 0.0,
    "front_fixed": False,
    "front_fixed_origin_m": [0.0, 0.0, 0.0],
    "front_fixed_size_m": [0.0, 0.0],
    "front_frame": "fridge_front_frame",
    "front_tf_hz": 10.0,
    "front_max_age_s": 5.0,
    "front_hold_frames": 5,
    "front_hold_wait_s": 3.0,
    # the front a run holds (front_measure.py). front_source "sam3_checked": one SAM 3 Detect on
    # scene_color_topic with the fridge, door and interior prompts, lifted with the registered
    # depth (scene_depth_topic) of its stamp: the door taken out, the 5th percentile of the
    # fridge's points along forward (door closed: its face + front_door_face_ahead_m, m),
    # cross-checked by the level plane facing the robot (the cabinet's face frame) in
    # front_check_frames depth frames, looked for only round SAM 3's fridge and never on its door
    # (yaw within front_check_yaw_deg of forward, deg, and not pinned at that edge) +
    # front_check_plane_ahead_m (m); more than front_max_disagreement_m (m)
    # apart, or either failing, refuses the run with nothing moved. The front's normal is
    # forward; its width and height the fridge's fridge_width_m x fridge_height_m (m, the
    # ARCTIC CHEF's body, taped). Its lateral centre: the middle of the opening's rim (door
    # open) or of the door's edges (closed), checked by the body's outer edge away from the door
    # (or each door edge) + or - fridge_width_m / 2; more than front_max_lateral_disagreement_m
    # (m) apart, or no check, refuses the run too. "odom3d_unsafe": odom3d's box front as
    # before (85-417 mm toward the robot on the chair: only for a fridge the arm can't reach)
    "front_source": "sam3_checked",
    # Live drive-up fridge model tracking & confirmation (Alex 12-09): lets the user start the
    # task while driving up to the fridge, tracks the 3D wireframe at 20+ Hz via odometry between
    # SAM 3 ticks, and waits for "Model looks good" before entering SHARED and scanning.
    "front_live_confirm": True,
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_depth_topic": "/scene_camera/depth/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "front_fridge_prompt": "refrigerator",
    "front_door_prompt": "refrigerator door",
    "front_interior_prompt": "refrigerator interior",
    "front_door_face_ahead_m": 0.0505,
    "front_check_plane_ahead_m": 0.055,
    "front_check_frames": 3,
    "front_check_yaw_deg": 25.0,
    "front_max_disagreement_m": 0.15,
    "front_max_lateral_disagreement_m": 0.15,
    "fridge_width_m": 0.4477,
    "fridge_height_m": 0.8262,
    # Drive-up lateral alignment guide: target fridge-center offset in arm_mount (+y = left;
    # 0.0 centers the left-mounted arm on the fridge, chair ~34 cm / 1.1 ft right of center)
    "drive_lateral_target_m": 0.0,
    "drive_lateral_tol_m": 0.08,
    # the wrist camera (depth ALIGNED TO COLOUR) and SAM 3 (sam3_service, Detect). The feed: the
    # wrist colour image with everything drawn on it, on the UI at ui_overlay_hz (0: none), as
    # frames ui_overlay_height_px tall (0: the camera's) of aspect ui_overlay_aspect (width /
    # height; RammpUI shows the feed in a square panel and crops the rest; 0: the camera's)
    "sam3_service": "/perception/sam3/detect",
    "wrist_color_topic": "/wrist_camera/color/image_raw",
    "wrist_depth_topic": "/wrist_camera/aligned_depth_to_color/image_raw",
    "wrist_camera_info_topic": "/wrist_camera/color/camera_info",
    "ui_overlay_hz": 24.0,
    "ui_overlay_aspect": 1.0,
    "ui_overlay_height_px": 720,
    # the feed drawn in a worker process (feed_draw_worker; false: in the engine's process, where
    # its frames waited on the engine's busy threads: 50-60 ms, spikes of 400), with gold
    # sparkles along the edges the scan line passes (feed_scan_sparkles; only in the worker)
    "feed_draw_worker": True,
    "feed_scan_sparkles": True,
    # items (items.py): SAM 3's item_prompts above item_sam3_threshold, each prompt's detections
    # of the item class at the same place in item_prompt_classes (shown on the feed and in the
    # result); each mask eroded item_mask_erode_px, its depth (the median of the
    # scan_depth_frames frames nearest the image) within item_depth_range_m (m). An item's face
    # must be item_min_depth_m (m) behind the held front (in front of it: the door's bins), its
    # centre within item_outside_margin_m (m) of the body's sides, top and bottom; two closer than
    # item_merge_m (m) are one. Rows: bottoms within row_gap_m (m) of each other
    "item_prompts": ["food container", "cup", "mug", "can"],
    "item_prompt_classes": ["food container", "cup", "cup", "can"],
    "scan_depth_frames": 3,
    "item_sam3_threshold": 0.4,
    "item_mask_erode_px": 2,
    "item_depth_range_m": [0.1, 2.2],
    "item_min_depth_m": 0.0,
    "item_outside_margin_m": 0.05,
    "item_merge_m": 0.05,
    # a can is this wide and deep and at least this tall above its measured bottom (items.py)
    "item_can_diameter_m": 0.066,
    "item_can_min_height_m": 0.115,
    "row_gap_m": 0.08,
    # the scan (poses.py, pan.py): first one overview, the camera at scan_across (a fraction
    # across from the left as seen from the robot) and scan_overview_down (a fraction down from the
    # top), at the first of scan_overview_standoffs_m (m in front of the held front) from which it
    # sees the front's width and scan_overview_span_m (m) of its height (the shelves) at
    # scan_overview_inset_m (m) behind it. No overview that plans: one view per scan_heights
    # (fractions down from the top) at scan_standoffs_m (m). Where cuRobo can't plan a view, every
    # scan_height_offsets_m (m, + = up) with every standoff, in order. scan_settle_s (s) still
    # before each SAM 3 detect (and each re-detect)
    # scan_mode "lookat" (the default): the scan is ONE view. The wrist camera stays where it is
    # (or moves at most lookat_max_shift_m, m, when cuRobo can't plan the pure rotation) and turns
    # to look at the fridge, upright; one SAM 3 detect there. lookat_target "auto": the held
    # front's centre (the opening's) with front_fixed, else the orchestrator's last_pose of the
    # goal's instance (odom3d's box: biased toward the open door), else the held front's centre;
    # "front" / "orchestrator" force one. A plan turning any joint more than lookat_max_joint_deg
    # (deg) is rejected. Speed: lookat_speed x arm.go_to_speed_scale. Exit: within
    # lookat_home_tol_deg (deg, every joint) of the look-at's end, a tiny move onto it and the
    # look-at in reverse; else (or failing) the home preset, then the camera lookat_backoff_m (m)
    # back out of the fridge and the preset again. scan_mode "views": the overview / per-height
    # views below. grab_execute false: Grab plans the grab view and logs it, the arm does not move
    "scan_mode": "lookat",
    # "front": aim the initial wrist look-at straight at the confirmed 3D fridge model center
    # (front["origin"]) rather than "ahead" which ignored lateral offset.
    "lookat_target": "front",
    "lookat_ahead_offset_m": 0.0,
    "lookat_max_shift_m": 0.10,
    "lookat_speed": 0.9,
    # Every free cuRobo move of this capability runs at this fraction of its planned speed.
    "curobo_speed_scale": 0.65,
    # The look-at move timed so its largest joint peaks at this (rad/s); 0 keeps lookat_speed's pace
    "lookat_joint_speed_rad_s": 0.75,
    "lookat_max_joint_deg": 90.0,
    "lookat_home_tol_deg": 3.0,
    "lookat_backoff_m": 0.10,
    # lookat_level: the wrist camera's horizon kept level through the look-at and its reverse
    # (level.py: the goal by a local IK, then J7 turned to cancel the roll; logged per run)
    "lookat_level": True,
    # lookat_cache (lookat_cache.py): the guarded look-at's trajectory is kept on the node, and the
    # next look-at sends it again, unplanned, when the arm is within lookat_home_tol_deg and
    # move_guard's 0.03 rad of its start, the target and the camera's start within
    # lookat_cache_tol_m (m) of the kept ones, its end camera within lookat_cache_tol_m of the
    # same candidate and lookat_cache_tol_deg (deg) off the target, every fridge box within
    # lookat_cache_tol_m, the tool clear of them and the move guard passes its path; else planned
    "lookat_cache": True,
    # lookat_early.py: disabled by default so the arm makes one smooth move after front_measure
    # instead of jerking on a failed front or sweeping home <-> fridge on >1 cm shift.
    "lookat_early": False,
    "lookat_cache_tol_m": 0.01,
    "lookat_cache_tol_deg": 2.0,
    "grab_execute": True,
    "scan_overview_standoffs_m": [0.45, 0.5, 0.55, 0.6],
    "scan_overview_span_m": 0.5,
    "scan_overview_inset_m": 0.05,
    "scan_overview_down": 0.5,
    "scan_heights": [0.3, 0.7],
    "scan_across": 0.6,
    "scan_standoffs_m": [0.1, 0.2],
    "scan_height_offsets_m": [0.0, 0.1, -0.1],
    "scan_settle_s": 0.3,
    # a row's view, row_views "pan" (the arm stays still, a flick only changes the part of the scan
    # image shown): the scan image that shows the row best, cropped to the image's aspect round the
    # row's items with pan_margin (a fraction of the image's width) round them, at most
    # pan_max_zoom times zoomed in, centred on the selected item; pan_live: the live wrist image
    # instead, the boxes and the crop reprojected on it every frame (the camera's pose at the
    # frame's stamp), the scan image when the newest frame TF has a pose for is over
    # feed_live_max_age_s (s) old or a box leaves it (live again after 2 fresh frames). row_views
    # "move" (the arm moves for each row): level, centred on its items, between view_standoffs_m
    # (m) from the nearest item's face, far enough to fit them all with view_margin_m (m) round
    # them. Grab: the camera level and centred on the selected item, grab_standoff_m (m) from its
    # face. Exit: the driver's preset home_preset. redetect ("move" only): each row reached is
    # detected again; a known item with no detection within redetect_match_m (m) is dropped
    "row_views": "pan",
    "pan_max_zoom": 2.0,
    "pan_margin": 0.05,
    "pan_live": True,
    "feed_live_max_age_s": 1.0,
    # pan_twitch (row_views "pan", scan_mode "lookat"): on each selection the arm turns the camera
    # toward the item, at most pan_twitch_max_deg (deg), at pan_twitch_speed (deg/s), and holds
    # there; precomputed and checked by cuRobo after the scan (twitch.py). On for the demo (12-08)
    "pan_twitch": True,
    "pan_twitch_max_deg": 4.0,
    "pan_twitch_speed": 30.0,
    "view_standoffs_m": [0.2, 0.45],
    "view_margin_m": 0.03,
    "grab_standoff_m": 0.36,
    "home_preset": "home",
    # home_preset's joints (rad, arm_joint_1..7): a copy of rammp-deployments
    # december_2026/config/robots/current/arm_presets.yaml presets.home. After the look-at in
    # reverse, a joint more than home_tol_deg (deg) from them sends the arm on to the preset
    # (shelf view may start away from home); empty: always on to the preset
    "home_joints_rad": [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785],
    "home_tol_deg": 2.0,
    # the arm to home_preset before anything else in a run (its start pose is not known to be a
    # good one), unless every joint is within home_tol_deg of home_joints_rad already
    "home_at_start": True,
    # with approach_enabled, the look-at's local IK also starts from these joints (rad,
    # arm_joint_1..7) and from home_joints_rad, J1 held (level.Level.goals): a look-at that
    # cleared the armrest bracket by 80 mm (twin c904d3b, from home toward a front 0.97 m
    # ahead); empty: none
    "lookat_seed_joints_rad": [0.5271, -1.9565, 3.2638, -2.1817, -0.0855, -1.2287, 1.494],
    "redetect": True,
    "redetect_match_m": 0.06,
    # the joystick (gestures.py): rammp_peripheral_interfaces/XYTwist on joystick_topic (best
    # effort), x (+ = right) and y (+ = up); a sample older than joystick_timeout_s (s) is none.
    # A step fires when the dominant axis crosses flick_fire and re-arms under flick_rearm; held
    # exit_hold_s (s) toward a side with no next item, it exits; driving is handed back once the
    # stick has been within centred_max of centre for centred_s (s)
    "joystick_topic": "/rammp/joystick/xy_twist",
    "joystick_timeout_s": 0.25,
    "flick_fire": 0.5,
    "flick_rearm": 0.2,
    "exit_hold_s": 1.5,
    "centred_max": 0.05,
    "centred_s": 0.5,
    # progress to the orchestrator at least this often (s; it cancels a run silent for 120 s)
    "progress_period_s": 5.0,
    # a move whose start is inside cuRobo's joint-limit margin (START_IN_LIMIT_MARGIN) is retried
    # once after turning only those joints unwind_extra_rad (rad) past the margin, by a slow direct
    # joint trajectory (not collision-checked; refused if it needs > unwind_max_rad)
    "unwind_limits": True,
    "unwind_extra_rad": 0.05,
    "unwind_max_rad": 0.25,
    # cuRobo plans every move round the fridge (obstacles.py): boxes on the held front for the
    # body's carcass, open at the front, the cabinet round it and the open door with its bins.
    # Sizes (m) from demo-twin ws11-fridge/scene/fridge_cabinet.yaml (ARCTIC CHEF in its cabinet):
    # body depth without the door (taped), wall (estimated), the cabinet's gap to the body (taped:
    # (cavity 0.5112 - door 0.4477) / 2), its wall (taped), its rail this far above the body
    # (estimated), its face frame this far in front of the body (door slab + inset, estimated).
    # The door: hinge on this side as seen from the robot, open this far (deg, 0 = closed), its
    # width (taped), depth with the bins (estimated), slab in front of the body when closed
    # (taped) and the hinge pin this far behind the slab's face (taped).
    "obstacles": True,
    "obstacle_body_depth_m": 0.3683,
    "obstacle_wall_m": 0.04,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    # demo 12-09 (Alex: "fridge door constantly stopping me ... this space is always free"): the
    # door modelled folded flat back (180), out of every approach; 95 was its measured opening
    "door_open_deg": 180.0,
    # demo 12-09: a can is grabbed by the direct reach (base_follow.ApproachViews._direct): straight
    # lines from the look-at inside the box Alex's jog swept, no fridge model, no drive-in
    "approach_direct": True,
    # The fridge's interior fitted to the wrist depth as a box (cavity_fit.py), in shadow
    # (cavity_shadow.py): logged and recorded beside the run (cavity_shadow_dir; "": no record),
    # read by nothing. Off until it has been compared with the model the run moves on.
    "cavity_shadow": False,
    "cavity_shadow_hz": 5.0,
    "cavity_shadow_dir": "/tmp/fpm_cavity",
    # snorlax 12-09 (Alex): no shelves in the collision model; just grab the items (the
    # measured rows refused grasps in free space)
    "model_shelves": False,
    # Alex 12-09: the door's model ignored until collisions with it are seen to be a problem;
    # arm_left_wall_y_m puts a virtual keep-out wall on the arm's outer-left (+y in arm_mount) so
    # cuRobo never swings left into the unmodeled open fridge door (0.0 disables).
    "model_door": False,
    "arm_left_wall_y_m": 0.30,
    "curobo_forearm_obstacle": True,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
    # approach and retreat (approach.py, base_follow.py; docs/shelf_view.md "Approach and
    # retreat"). approach_enabled: Grab starts an approach instead of the planned move in front of
    # the item. 1 the intermediate: the tool moved by itself (at most approach_speed_mps) straight
    # from the look pose toward shelf_grab's grasp point, its orientation held, to
    # approach_start_out_m in front of the front (or approach_reach_handoff_m from the arm's base
    # axis), as ONE joint trajectory of the joints the corridor check saw (no Cartesian stream;
    # approach_accel_mps2 is the joystick follower's, unused by it). approach_chair off (the
    # default): no chair motion at all, the grab straight from there, then back by the joints it
    # went by. 2 with approach_chair, the drive-in:
    # the arm holds its joints and rides with the chair; the stick drives the chair as in ENABLED
    # (the MIB's active profile; its turn ignored), capped at 0.15 m/s and stopping by itself short
    # of contact (chair_fence; odometry: approach_odom_topic, approach_base_frame), until the
    # gripper is approach_pregrasp_m from the grasp point ("Grab ready"), within the window where
    # shelf_grab.can_reach holds, at most approach_base_max_m, its footprint approach_chair_boxes_m
    # (6 numbers per box in arm.frame) kept approach_chair_margin_m off the cabinet and the open
    # door, and only with the chair within approach_max_yaw_deg of square. Before anything moves,
    # the line and the arm riding in are checked on the sim: at least approach_corridor_clear_m
    # from the fridge's boxes, 10 cm from the user (move_guard). Grab is offered at the pre-grasp
    # distance with the chair still; the views' refine_item, then its grab. 5 the retreat with the
    # item: the stick backs it out (the chair reverses once the tool is approach_clear_m out).
    # Stops: the tool approach_track_stop_m off its reference, approach_force_stop_n, a joint
    # turned approach_max_joint_turn_deg. Exits back out by themselves at approach_exit_speed_mps.
    # approach_pregrasp_m, approach_grab_ready_m, approach_reach_max_m, approach_blend_m,
    # approach_trim_margin_m and approach_height_offset_m shape the stick-driven allocation the
    # retreat uses
    "approach_enabled": True,
    "approach_chair": True,
    # the drive-in's 0.15 m/s cap, slow-down and stops at the pre-grasp distance and short of
    # contact; False: the stick drives the chair exactly as in normal operation and the user stops
    # it (Grab offered once the chair is still within the grab's reach)
    "approach_drive_limits": False,
    # one Grab press (the menu's): the drive-in grabs by itself once the chair is driven into the
    # grab's window (up to approach_grab_range_m deep, short of the pre-grasp distance and of
    # contact) and stopped there; the panel says how far forward, and how far at most
    "approach_auto_grab": True,
    "approach_grab_range_m": 0.08,
    "approach_speed_mps": 0.18,
    "approach_accel_mps2": 0.3,
    "approach_deadzone": 0.15,
    "approach_start_out_m": 0.15,
    "approach_pregrasp_m": 0.10,
    "approach_height_offset_m": 0.0,
    "approach_grab_ready_m": 0.03,
    "approach_clear_m": 0.08,
    "approach_reach_handoff_m": 0.60,
    "approach_reach_max_m": 0.68,
    "approach_blend_m": 0.05,
    "approach_base_speed_mps": 0.15,
    "approach_base_accel_mps2": 0.08,
    "approach_base_max_m": 1.20,
    "approach_trim_margin_m": 0.03,
    "approach_chair_margin_m": 0.08,
    # gen_1_5's chair (approach.CHAIR_BOXES_GEN_1_5, from fridge's base_close.py)
    "approach_chair_boxes_m": [
        -0.97,
        0.09,
        -0.64,
        0.06,
        -0.51,
        1.10,
        0.09,
        0.27,
        -0.64,
        -0.04,
        -0.51,
        -0.33,
        0.09,
        0.27,
        -0.64,
        -0.17,
        -0.52,
        0.41,
    ],
    # the user's near forearm and hand on the armrest (cuRobo's person layer has no arms): centre
    # x, y, z then size x, y, z (m, arm_mount) per box; every approach and grab move keeps
    # approach_forearm_goal_min_m off it (body_layers.forearm_need). gen_1_5: 37 x 9 x 8 cm on the
    # near armrest pad, as the twin measures it (12-08 chair repro)
    "approach_forearm_box_m": [-0.327, -0.0175, 0.388, 0.37, 0.09, 0.08],
    # the forearm's floor (m), the one knob: no move comes nearer, so no goal is nearer; a move
    # starting nearer (where the arm is) comes no nearer than its start less 5 mm
    "approach_forearm_goal_min_m": 0.045,
    # the move out's tool speed (m/s) where the arm is 25 cm or more from the person and the
    # forearm (routes.Pace: linear from routes.DIRECT_SPEED_MPS, 0.12, at 15 cm; the last 15 cm
    # onto the item at most 0.10 whatever this is). Alex 12-09: 0.16, the microwave's
    "approach_route_fast_mps": 0.18,
    "approach_route_fast_joint_rad_s": 0.75,
    "approach_max_yaw_deg": 15.0,
    "approach_track_stop_m": 0.03,
    "approach_force_stop_n": 12.0,
    "approach_max_joint_turn_deg": 120.0,
    "approach_corridor_clear_m": 0.02,
    "approach_exit_speed_mps": 0.10,
    # the retreat with the chair: the held item and the fingertips this far out of the front before
    # the chair goes on to the carry (driving as in ENABLED, the arm home holding the item level)
    "approach_retreat_clear_m": 0.10,
    # the carry home (Alex 12-09, a trial): the held item's tool speed (m/s; 0.10 before), the
    # cup's own (carry_speed_cup_mps: 0.15 if it sloshes), and the tool's acceleration cap (m/s^2,
    # trapezoid ramps: ~2 deg of liquid tilt); a can's and a food container's joints at most 0.65
    # rad/s, a cup's 0.4 (base_follow.CARRY_JOINT_SPEED_*). Logged with each carry, with the limit
    # that binds
    "carry_speed_mps": 0.20,
    "carry_speed_cup_mps": 0.16,
    "carry_accel_mps2": 0.35,
    "approach_base_frame": "base_link",
    "approach_odom_topic": "/base/odom",
    # Grab (shelf_grab.py), grab_mode "grasp": a can by grab_container's grab_can (#142), a cup by
    # the drinking task's handle grasp (cup_grab.py), a food container by microwave_grab's
    # take-out (#146), ending holding it lifted in the fridge;
    # "view": the camera stops in front of it (grab_standoff_m). grab_execute false: planned only.
    # Grab ready: the grasp point within grab_reach_min_m .. grab_reach_max_m (m, level) of the
    # arm's base, room over it to lift it. A can: the tool grab_can_depth_m (m) along the approach
    # and grab_can_lateral_m (m) to its left of our centre (+: past its axis); raised
    # grab_raise_m (m, at most 0.02), refused with less room than that plus grab_headroom_margin_m
    # (m) under the shelf over it, or a raise under grab_min_raise_m (m). The push is guarded: the
    # tool's force over grab_palm_contact_n (N) in its last 3 cm is the palm on the can (arrived).
    # A container: the take-out's cavity grasp with the shelf as the glass: the tool
    # grab_brim_height_m (m) over the shelf (the item at most grab_brim_tol_m shorter),
    # grab_container_depth_m (m) along the line in from its face, pitched grab_container_pitch_deg
    # (deg) nose-down, gripper at grab_container_grip_open, pre-grasp grab_container_reach_in_m (m)
    # back, lifted grab_container_lift_m (m), a close to grab_container_empty_grip (0 open .. 1
    # closed) or more a miss (reopened, not lifted: grab_failed); its in-fridge lines kept
    # grab_container_clear_min_m (m) off the boxes. Shelves: grab_shelf_thickness_m (m) thick, in
    # cuRobo's world moved grab_curobo_shelf_clear_m (m) away from the item (its gripper spheres
    # reach past the hull).
    # A can's pre-grasp: J2 at most grab_pre_j2_max_deg (deg; #142's -40 refuses the posture the
    # approach leaves the arm in), solved in its own process, refused after grab_ik_timeout_s (s).
    # The last look (refine_item): its class within grab_refine_tol_m (m) of where it was expected
    "grab_mode": "grasp",
    "grab_reach_min_m": 0.70,
    "grab_reach_max_m": 1.15,
    "grab_can_depth_m": 0.025,
    "grab_can_direct_stream": True,
    # snorlax 12-09 run 16 (Alex floated the gripper to the right grasp): 2.3 cm right of and
    # 2.1 cm under #142's push end, the depth right (+0.1 cm), the approach within 0.4 deg
    "grab_can_lateral_m": 0.0,
    # ... applied to the scene instead (the can and the fridge's model together): in, left, up
    "grab_can_scene_offset_m": [0.0, -0.023, -0.021],
    "grab_min_raise_m": 0.01,
    "grab_raise_m": 0.010,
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
    # the first solve after a restart loads its process: 8.8, 9.4 s, then over 10 (snorlax 12-09
    # run 23, refused); later ones 2 s
    "grab_ik_timeout_s": 30.0,
    # The can's push and raise from its pre-grasp (#142's route_check joint paths, in the same
    # process): J6 within grab_min_wrist_deg (deg) of 0 (the wrist singularity, on ee_twist) ->
    # they follow those joints on joint_velocity, if J5 / J7 swing at most
    # grab_wrist_swing_max_deg (deg); else refused, nothing moved. The raise is cut to the
    # highest that keeps J4 grab_min_elbow_deg (deg) from straight (the arm stretched)
    "grab_min_elbow_deg": 20.0,
    # a can grasped this fraction of its height above its bottom (the shelf)
    "grab_can_height_frac": 0.6,  # run 16's 2.1 cm down: grab_can_scene_offset_m
    "grab_min_wrist_deg": 10.0,
    "grab_wrist_swing_max_deg": 30.0,
    "grab_refine_tol_m": 0.05,
    # every last look saved here (frame with its detections and where the item was expected,
    # .png and .json); "" saves nothing (default off per REVIEW_RULES R6)
    "grab_refine_debug_dir": "",
    # a grab refused or failed at the pre-look recovers by itself first, each way at most once
    # (recovery.py): a look and a retarget, a better view, Pick on screen, the chair's drive, one
    # more grasp after a miss; false: the hold's Retry / Adjust / Back out at once
    "grab_recover_auto": True,
    # A cup (cup_grab.py): the drinking task's handle finder at the last look, the handle pointing
    # left, its window turned within grab_cup_turn_ok_deg (deg, + anticlockwise from above) of
    # facing the arm; Grab ready with its grasp point grab_cup_reach_min_m .. grab_cup_reach_max_m
    # (m) from the arm's base; into the window at drinking's speeds, lifted grab_cup_lift_m (m).
    # The cup's model: its window's centre grab_cup_handle_above_bottom_m (m) over its bottom, its
    # top (the straw's) grab_cup_height_m (m): the cup in use as rammp-drinking docs/snorlax-site.md
    # measured it on 12-07 (0.058; 0.170, its drinking.mug.height_m). rammp-feeding's CAD cup (the
    # twin's): 0.150, 0.270 and grab_cup_reach_min_m 0.82, on the fridge's floor
    "grab_cup_lift_m": 0.02,
    "grab_cup_turn_ok_deg": [-5.0, 35.0],
    "grab_cup_reach_min_m": 0.60,
    "grab_cup_reach_max_m": 1.10,
    "grab_cup_handle_above_bottom_m": 0.058,
    "grab_cup_height_m": 0.170,
    # The cup's float-demo correction (tools/float_offset.py): up, left, out of the handle's
    # window (m, its frame), moving the handle, the cup and the fridge's model together as the
    # can's grab_can_scene_offset_m does. The grab pipeline's move ends grab_cup_look_back_m (m)
    # further out than drinking's pre (strategies/cup.py pre_look), where the wrist camera looks.
    # snorlax 12-09 jog4 (Alex jogged to where opening the fingers locks them in the handle:
    # drinking's inside_top): 0.8 cm up, 1.1 cm right, 0.5 cm in of inside_top on the handle
    # measured from that run's last look (its window fitted on the wrist image; no depth or masks
    # were saved), moved by the chair's 1.4 cm back-out (odometry). Uncertain: out +-3 cm (the
    # window's range), up and left +-1.5 cm (odometry's yaw: 1.2 cm more right with it)
    "grab_cup_scene_offset_m": [0.008, -0.011, -0.005],
    "grab_cup_look_back_m": 0.10,
    # A plain cup (no blue handle) is grabbed as a can when no wider than the can
    # (shelf_grab.CAN_WIDTH_M 0.066) plus grab_cup_as_can_extra_m (m); a wider one gets no grab
    "grab_cup_as_can_extra_m": 0.01,
    # The food container (strategies/container.py): the brim from grab_container's YOLO at the look,
    # the wrist camera grab_container_look_back_m (m, level) out from the brim's centre and
    # grab_container_look_up_m (m) over it (less under a low shelf); the brim point nearest the
    # gripper moved grab_container_brim_offset_m (m: in, left, up of the front; a float demo's)
    "grab_container_brim_offset_m": [0.015, 0.0, 0.0],
    "grab_container_look_back_m": 0.35,
    "grab_container_look_up_m": 0.10,
    "grab_container_direct_stream": True,
}


def lookat_point(pose):
    """[x, y, z] of a world-state last_pose ({x, y, z}, {position: {x, y, z}}, a list) or None."""
    if not pose:
        return None
    try:
        if isinstance(pose, dict):
            pose = pose.get("position", pose)
            return np.array([float(pose["x"]), float(pose["y"]), float(pose["z"])])
        return np.array([float(v) for v in list(pose)[:3]]) if len(pose) >= 3 else None
    except (KeyError, TypeError, ValueError):
        return None


def _pair(cfg, name, lo_min=0.0):
    v = list(cfg[name])
    return len(v) == 2 and lo_min <= float(v[0]) < float(v[1])


def gesture_params(cfg) -> GestureParams:
    return GestureParams(
        fire=float(cfg["flick_fire"]),
        rearm=float(cfg["flick_rearm"]),
        exit_hold_s=float(cfg["exit_hold_s"]),
        centred_max=float(cfg["centred_max"]),
        centred_s=float(cfg["centred_s"]),
    )


def settings(cfg) -> Settings:
    return Settings(
        row_gap_m=float(cfg["row_gap_m"]),
        gestures=gesture_params(cfg),
        progress_s=float(cfg["progress_period_s"]),
        redetect=bool(cfg["redetect"]) and cfg["row_views"] == "move",
        match_m=float(cfg["redetect_match_m"]),
    )


def _problems(cfg) -> list[str]:
    """Everything wrong with the parameters; the node refuses to start on any."""
    out = []
    for name in (
        "static_tf_timeout_s",
        "front_tf_hz",
        "cavity_shadow_hz",
        "front_max_age_s",
        "front_hold_wait_s",
        "base_enter_timeout_s",
        "base_status_timeout_s",
        "base_hand_back_timeout_s",
        "item_merge_m",
        "item_can_diameter_m",
        "item_can_min_height_m",
        "row_gap_m",
        "view_margin_m",
        "grab_standoff_m",
        "scan_overview_span_m",
        "redetect_match_m",
        "joystick_timeout_s",
        "progress_period_s",
        "unwind_max_rad",
        "feed_live_max_age_s",
        "front_max_disagreement_m",
        "front_max_lateral_disagreement_m",
        "fridge_width_m",
        "fridge_height_m",
    ):
        if not cfg[name] > 0.0:
            out.append(f"{name} must be > 0, got {cfg[name]}")
    for name in (
        "ui_overlay_hz",
        "ui_overlay_aspect",
        "ui_overlay_height_px",
        "item_mask_erode_px",
        "item_outside_margin_m",
        "scan_settle_s",
        "unwind_extra_rad",
        "scan_overview_inset_m",
        "pan_margin",
    ):
        if cfg[name] < 0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if not 0.0 < cfg["progress_period_s"] <= 60.0:
        out.append("progress_period_s must be in (0, 60]: the orchestrator cancels at 120 s")
    if len(cfg["front_fixed_origin_m"]) != 3 or len(cfg["front_fixed_size_m"]) != 2:
        out.append("front_fixed_origin_m wants 3 numbers, front_fixed_size_m 2")
    if cfg["front_hold_frames"] < 1:
        out.append("front_hold_frames must be >= 1")
    if cfg["front_source"] not in FRONT_SOURCES:
        out.append(f"front_source must be one of {FRONT_SOURCES}, got {cfg['front_source']!r}")
    if cfg["front_check_frames"] < 1:
        out.append("front_check_frames must be >= 1")
    if not 0.0 <= cfg["front_check_yaw_deg"] <= 35.0:
        out.append(f"front_check_yaw_deg must be in [0, 35], got {cfg['front_check_yaw_deg']}")
    for name in ("front_door_face_ahead_m", "front_check_plane_ahead_m"):
        if not 0.0 <= cfg[name] <= 0.2:
            out.append(f"{name} must be in [0, 0.2], got {cfg[name]}")
    for name in ("front_fridge_prompt", "front_door_prompt", "front_interior_prompt"):
        if not str(cfg[name]).strip():
            out.append(f"{name} must not be empty")
    if cfg["base_profile"] not in (0, 1, 2):
        out.append("base_profile must be 0 (LOW), 1 (NORMAL) or 2 (HIGH)")
    if cfg["front_normal"] not in FRONT_NORMALS:
        out.append(f"front_normal must be one of {FRONT_NORMALS}, got {cfg['front_normal']!r}")
    for name in ("front_min_score", "item_sam3_threshold", "scan_across", "scan_overview_down"):
        if not 0.0 <= cfg[name] <= 1.0:
            out.append(f"{name} must be in [0, 1], got {cfg[name]}")
    if not [p for p in cfg["item_prompts"] if str(p).strip()]:
        out.append("item_prompts must name at least one item")
    if len(list(cfg["item_prompt_classes"])) != len(list(cfg["item_prompts"])):
        out.append("item_prompt_classes needs one class per item_prompts entry")
    if cfg["scan_depth_frames"] < 1:
        out.append("scan_depth_frames must be >= 1")
    if cfg["row_views"] not in VIEWS:
        out.append(f"row_views must be one of {sorted(VIEWS)}, got {cfg['row_views']!r}")
    if cfg["scan_mode"] not in SCAN_MODES:
        out.append(f"scan_mode must be one of {SCAN_MODES}, got {cfg['scan_mode']!r}")
    if cfg["scan_mode"] == "lookat" and cfg["row_views"] != "pan":
        out.append('scan_mode "lookat" pans within its one image: row_views must be "pan"')
    if not 0.0 <= cfg["lookat_max_shift_m"] <= 0.3:
        out.append(f"lookat_max_shift_m must be in [0, 0.3], got {cfg['lookat_max_shift_m']}")
    if not 0.0 <= cfg["lookat_joint_speed_rad_s"] <= 1.4:
        out.append("lookat_joint_speed_rad_s must be in [0, 1.4]")
    if not 0.1 <= cfg["curobo_speed_scale"] <= 1.0:
        out.append("curobo_speed_scale must be in [0.1, 1.0]")
    if not 0.0 < cfg["lookat_speed"] <= 1.0:
        out.append(f"lookat_speed must be in (0, 1], got {cfg['lookat_speed']}")
    if not 0.0 < cfg["lookat_max_joint_deg"] <= 180.0:
        out.append(f"lookat_max_joint_deg must be in (0, 180], got {cfg['lookat_max_joint_deg']}")
    if len(list(cfg["home_joints_rad"])) not in (0, 7):
        out.append("home_joints_rad needs 7 joints (arm_joint_1..7), or none")
    if len(list(cfg["lookat_seed_joints_rad"])) not in (0, 7):
        out.append("lookat_seed_joints_rad needs 7 joints (arm_joint_1..7), or none")
    if not 0.0 < cfg["home_tol_deg"] <= 10.0:
        out.append(f"home_tol_deg must be in (0, 10], got {cfg['home_tol_deg']}")
    if cfg["lookat_target"] not in LOOKAT_TARGETS:
        out.append(f"lookat_target must be one of {LOOKAT_TARGETS}, got {cfg['lookat_target']!r}")
    if not 0.0 < cfg["lookat_home_tol_deg"] <= 10.0:
        out.append(f"lookat_home_tol_deg must be in (0, 10], got {cfg['lookat_home_tol_deg']}")
    if not 0.0 <= cfg["lookat_backoff_m"] <= 0.3:
        out.append(f"lookat_backoff_m must be in [0, 0.3], got {cfg['lookat_backoff_m']}")
    if not 0.0 < cfg["lookat_cache_tol_m"] < lookat_cache.MAX_TOL_M:
        out.append(
            f"lookat_cache_tol_m must be in (0, {lookat_cache.MAX_TOL_M}) (cuRobo's "
            f"world_padding), got {cfg['lookat_cache_tol_m']}"
        )
    if not 0.0 < cfg["lookat_cache_tol_deg"] <= 5.0:
        out.append(f"lookat_cache_tol_deg must be in (0, 5], got {cfg['lookat_cache_tol_deg']}")
    if not 0.0 < cfg["pan_twitch_max_deg"] <= 8.0:
        out.append(f"pan_twitch_max_deg must be in (0, 8], got {cfg['pan_twitch_max_deg']}")
    if not 1.0 <= cfg["pan_twitch_speed"] <= 60.0:
        out.append(f"pan_twitch_speed must be in [1, 60], got {cfg['pan_twitch_speed']}")
    if not cfg["pan_max_zoom"] >= 1.0:
        out.append(f"pan_max_zoom must be >= 1, got {cfg['pan_max_zoom']}")
    if not all(float(v) > 0 for v in cfg["scan_overview_standoffs_m"]):
        out.append("scan_overview_standoffs_m must be > 0")
    if not _pair(cfg, "item_depth_range_m", 1e-9):
        out.append("item_depth_range_m must be [min, max], 0 < min < max")
    if not _pair(cfg, "view_standoffs_m"):
        out.append("view_standoffs_m must be [min, max], 0 <= min < max")
    if not (list(cfg["scan_heights"]) and all(0.0 <= v <= 1.0 for v in cfg["scan_heights"])):
        out.append("scan_heights must be fractions in [0, 1], at least one")
    if not list(cfg["scan_standoffs_m"]) or not list(cfg["scan_height_offsets_m"]):
        out.append("scan_standoffs_m and scan_height_offsets_m need at least one value each")
    out += [f"gestures: {p}" for p in gesture_params(cfg).problems()]
    if cfg["approach_enabled"]:
        from .base_follow import params_from

        out += params_from(cfg).problems()
        if not cfg["grab_execute"]:
            out.append("approach_enabled moves the arm on Grab: it needs grab_execute true")
        if cfg["row_views"] != "pan" or cfg["scan_mode"] != "lookat":
            out.append('approach_enabled wants scan_mode "lookat" and row_views "pan"')
        if not cfg["lookat_level"]:  # its local IK: the look-at's goal, never cuRobo's free IK
            out.append("approach_enabled wants lookat_level true (the look-at's local IK goal)")
        if not 0.0 < cfg["approach_max_joint_turn_deg"] <= 180.0:
            out.append("approach_max_joint_turn_deg must be in (0, 180]")
        if not cfg["approach_corridor_clear_m"] >= 0.0:
            out.append("approach_corridor_clear_m must be >= 0")
        if not 0.05 <= cfg["carry_speed_mps"] <= 0.45:
            out.append("carry_speed_mps must be in [0.05, 0.45]")
        if not 0.05 <= cfg["carry_speed_cup_mps"] <= 0.35:
            out.append("carry_speed_cup_mps must be in [0.05, 0.35]")
        if not 0.05 <= cfg["carry_accel_mps2"] <= 1.2:
            out.append("carry_accel_mps2 must be in [0.05, 1.2]")
        if not 0.03 <= cfg["approach_retreat_clear_m"] <= 0.5:
            out.append("approach_retreat_clear_m must be in [0.03, 0.5]")
        if not 0.0 <= cfg["approach_forearm_goal_min_m"] <= 0.10:
            out.append("approach_forearm_goal_min_m must be in [0, 0.10]")
        if not 0.12 <= cfg["approach_route_fast_mps"] <= 0.35:
            out.append("approach_route_fast_mps must be in [0.12, 0.35]")
        if not 0.4 <= cfg["approach_route_fast_joint_rad_s"] <= 1.35:
            out.append("approach_route_fast_joint_rad_s must be in [0.4, 1.35]")
        try:
            body_layers.forearm_boxes(cfg["approach_forearm_box_m"])
        except (TypeError, ValueError) as exc:
            out.append(str(exc))
    out += obstacles.problems(cfg)
    out += shelf_grab.problems(cfg)
    out += container_strategy.problems(cfg)
    try:
        geo.axis_vector(cfg["up_axis"])
        geo.axis_vector(cfg["scene_forward_axis"])
    except ValueError as exc:
        out.append(str(exc))
    return out


# EStopped is a Refused: it comes first.
_ARM_ERROR_CODES = (
    (EStopped, "estopped"),
    (ControlTaken, "control_taken"),
    (StreamClosed, "stream_closed"),
    (Refused, "refused"),
)


def _error_code(exc: ArmError) -> str:
    return next((code for cls, code in _ARM_ERROR_CODES if isinstance(exc, cls)), "arm_error")


# UiGoalRetry: the shelf view's menu kept through the UI bridge's accept/execute window. The
# bridge accepts a RequestUserInput goal before making it its active one; the panel's first update
# lands in between and is refused "no active RequestUserInput goal", the library drops its goal and
# opens another, which the bridge rejects ("another engine's goal is already active": our own
# first one), and the menu never fills (snorlax 12-08 night). rammp_drinking's mixin (rammp_feeding
# 0.8.18's fix) sends that update again to the goal still held.
class Capability(UiGoalRetry, CapabilityEngine):
    display_name = "Look inside the fridge"
    perception_classes = ["fridge"]
    required_resources = ["arm"]
    actions = [
        # the UI's one button: fixed params (a UI tap sends none), the fridge stays selected
        # after it (the drinking task's grab follows a Grab)
        Action(
            LOOK,
            LABEL,
            params_schema={"type": "object", "properties": {}},
            sticky_followup=True,
            perception_classes=["fridge"],
        ),
    ]

    def __init__(self):
        super().__init__(ENGINE_ID)
        install_thread_excepthook(self.get_logger())
        self.fpm_cfg = {
            name: self.declare_parameter(name, default).value for name, default in PARAMS.items()
        }
        bad = _problems(self.fpm_cfg)
        if bad:
            raise ValueError("fridge_peering_mode parameters: " + "; ".join(bad))
        shelf_grab.set_cup_as_can_extra(self.fpm_cfg["grab_cup_as_can_extra_m"])
        # the feed's render worker: one for the node, started now in the background (shelf_io)
        self.fpm_renderer = FeedRenderer(
            bool(self.fpm_cfg["feed_draw_worker"]) and self.fpm_cfg["ui_overlay_hz"] > 0,
            self.get_logger(),
        )
        # Local GPU YOLO brim detector (strategies/container.py): preloaded and warmed in the
        # background at startup so container grabs find it ready with no cross-container call.
        self.fpm_brim_loader = (
            None if self.mock else container_strategy.start_brim_preload(self.get_logger().info)
        )
        # Local YOLOE-26m-seg can detector (strategies/can.py): preloaded at startup using 8 KB
        # precomputed text embeddings (no CLIP download) for continuous approach refinement.
        self.fpm_can_loader = (
            None if self.mock else can_strategy.start_can_yoloe_preload(self.get_logger().info)
        )
        if not self.mock:
            shelf_grab.start_fast_ik_worker(self.get_logger().info)
        from rammp_perception_interfaces.msg import ObjectDetections
        from rammp_perception_interfaces.srv import Detect
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        # SAM 3's client lives as long as the node (a client gets no messages; only subscriptions
        # are per action)
        self.fpm_sam3 = self.create_client(
            Detect, self.fpm_cfg["sam3_service"], callback_group=ReentrantCallbackGroup()
        )
        # Action-scoped fridge front tracker: created inside _fpm_live/_fpm_run on the action's
        # ActionScope TF buffer so idle CPU stays near zero (no permanent /tf or detection subs).
        self.fpm_front = None
        # the guarded look-at's trajectory, kept for the next run (lookat_cache.py)
        self.fpm_lookat_cache = lookat_cache.Cache()
        self.fpm_lookat_early = None  # this run's lookat_early.Early (sent at the front's capture)
        # The base's endpoints are made once, here (the MIB's docs: re-made ones may never match)
        use_base = self.fpm_cfg["base_shared"] and not self.mock
        self.fpm_base = SharedBase(self, self.fpm_cfg) if use_base else None
        self._fpm_base_held = False
        # The last Grab's item, latched for the task that grabs it (outlives the action)
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.fpm_selected_pub = self.create_publisher(ObjectDetections, "~/selected_item", latched)
        # Permanent latched subscription to /arm/robot_description so mid-action URDF lookups
        # never create+destroy a transient subscription while MultiThreadedExecutor spins.
        self._fpm_urdf = None
        self._fpm_urdf_ready = threading.Event()
        self._fpm_orig_robot_description = getattr(self.arm, "robot_description", None)
        if not self.mock:
            from std_msgs.msg import String

            def _on_urdf(msg):
                if getattr(msg, "data", ""):
                    self._fpm_urdf = msg.data
                    self._fpm_urdf_ready.set()

            self.create_subscription(String, "/arm/robot_description", _on_urdf, latched)
            # Route all internal sim.make_sim() and ArmInterface._read_tool_z() URDF reads
            # through the permanent latched subscription too.
            self.arm.robot_description = self.fpm_robot_description
            try:
                from capability_engine import sim

                sim.set_model_provider(self.fpm_robot_description)
            except Exception:  # noqa: BLE001
                pass
        moves = self.fpm_cfg["allow_execute"]
        self.get_logger().info(
            f"allow_execute={moves}: "
            + ("the arm WILL move in shelf view" if moves else "shelf view is refused")
        )

    def create_subscription(self, msg_type, topic, callback, qos_profile, *args, **kwargs):
        return super().create_subscription(
            msg_type,
            topic,
            safe_callback(callback, self.get_logger(), f"sub {topic}"),
            qos_profile,
            *args,
            **kwargs,
        )

    def create_timer(self, timer_period_sec, callback, *args, **kwargs):
        return super().create_timer(
            timer_period_sec,
            safe_callback(
                callback, self.get_logger(), f"timer {getattr(callback, '__name__', '')}"
            ),
            *args,
            **kwargs,
        )

    def create_action_subscription(self, msg_type, topic, callback, qos_profile):
        return super().create_action_subscription(
            msg_type,
            topic,
            safe_callback(callback, self.get_logger(), f"action_sub {topic}"),
            qos_profile,
        )

    def stop(self):
        """Log why stop() was called (active exception traceback if any, plus caller stack)
        before delegating to CapabilityEngine.stop()."""
        try:
            log = self.get_logger()
            exc_type = sys.exc_info()[0]
            stack = "".join(traceback.format_stack())
            if exc_type is not None:
                log.error(
                    f"Capability.stop() called with active exception:\n{traceback.format_exc()}"
                    f"Caller stack:\n{stack}"
                )
            else:
                log.warning(f"Capability.stop() called:\n{stack}")
        except Exception:  # noqa: BLE001 -- never block super().stop()
            pass
        try:
            shelf_grab.stop_fast_ik_worker()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.fpm_renderer.close()
        except Exception:  # noqa: BLE001
            pass
        return super().stop()

    def fpm_robot_description(self) -> str:
        """Cached URDF from the permanent /arm/robot_description subscription, avoiding
        RammpArm.robot_description()'s one-shot destroy_subscription() race with the executor."""
        if self._fpm_urdf is not None:
            return self._fpm_urdf
        if not self.mock and self._fpm_urdf_ready.wait(timeout=10.0) and self._fpm_urdf is not None:
            return self._fpm_urdf
        orig = self._fpm_orig_robot_description
        urdf = orig() if orig is not None else ""
        if urdf:
            self._fpm_urdf = urdf
            self._fpm_urdf_ready.set()
        return urdf

    def availability(self, instance_id, world_state):
        """Look Inside Fridge on a fridge; with arm motion off (not mock) offered unavailable, with
        the reason (REVIEW_RULES O1: an action reported available must be runnable)."""
        offered = super().availability(instance_id, world_state)
        if not (self.mock or self.fpm_cfg["allow_execute"]):
            for a in offered:
                a.available = False
                a.reason = DISABLED_REASON
        return offered

    # ------------------------------------------------------------------ the base

    def fpm_base_lost(self) -> str:
        """'' while the base is ours and SHARED (or not ours to hold), else why not."""
        return self.fpm_base.check() if self._fpm_base_held else ""

    def _fpm_base_ok(self) -> None:
        why = self.fpm_base_lost()
        if why:
            raise EngineError(
                "base_not_shared", f"{why} -- the arm holds where it is", recoverable=True
            )

    def fpm_hand_back(self, ready, cancelled, timeout_s) -> str:
        """Release the base and hand driving back (exit only). '' once it drives again."""
        if not self._fpm_base_held:
            return "the base is not held"
        self._fpm_base_held = False
        return self.fpm_base.hand_back(ready, cancelled, timeout_s)

    def _fpm_enter_base(self, ctx) -> None:
        if self.fpm_base is None:
            return
        ctx.progress(LOOK, 0.0, "putting the base in SHARED")
        ok, why = self.fpm_base.enter(ctx, float(self.fpm_cfg["base_enter_timeout_s"]))
        if ok:
            self._fpm_base_held = True
        elif self.fpm_cfg["base_shared_required"]:
            raise EngineError(
                "base_not_shared",
                f"{why} -- nothing moved (base_shared_required)",
                recoverable=True,
            )
        else:
            self.get_logger().warning(
                f"{why}; running anyway (base_shared_required is false): the joystick may also "
                f"drive the chair"
            )

    # ------------------------------------------------------------------ the action

    def execute(self, action_id, params, ctx):
        if action_id != LOOK:
            raise EngineError("bad_params", f"no action {action_id!r}", recoverable=True)
        if self.mock:
            ctx.progress(LOOK, 100.0, "mock: nothing detected or moved")
            return {"ended": "mock", "mock": True}
        hb = Heartbeat(ctx, float(self.fpm_cfg["progress_period_s"]))
        hb.start()
        ui = RunUI(hb, TITLE, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        try:
            if not self.fpm_cfg["allow_execute"]:
                ui.refuse(f"{TITLE} is off: arm motion is disabled on this robot.")
                raise EngineError("execution_disabled", DISABLED_REASON, recoverable=True)
            try:
                return self._fpm_live(hb, ui)
            except EngineError as error:
                if not (ui.user_stopped or hb.cancelled()):
                    hb.progress("failed", 100.0, "the failure notice is up", pausable=False)
                    ui.error(sentence(str(error)))
                raise
            except Cancelled:
                if ui.user_stopped:
                    hb.progress("stopped", 100.0, "the Stopped notice is up", pausable=False)
                    ui.notice(STOPPED_MESSAGE, title=f"{TITLE}: stopped", style="warning")
                raise
        finally:
            ui.quiet()  # no Stop watcher, so no panel resent, once the action is over
            hb.stop()

    def _fpm_live(self, ctx, ui) -> dict:
        """_fpm_run with the feed live from the tap (reviewer-10 §1.1): the wrist image, the scan
        line and what the robot does, through homing and the front's measure, until the session
        takes it over."""
        tf = self.create_action_tf_buffer()
        front_tracker = FrontTracker(self, self.fpm_cfg, tf_buffer=tf)
        self.fpm_front = front_tracker
        feed = None
        try:
            feed = ShelfFeed(self, ctx, self.fpm_cfg, tf, None)
            feed.start()
            return self._fpm_run(ctx, ui, feed, tf)
        finally:
            if feed is not None:
                feed.stop()
            self.fpm_front = None
            front_tracker.close()

    def _fpm_run(self, ctx, ui, feed=None, tf=None) -> dict:
        cfg, log = self.fpm_cfg, self.get_logger()
        own_front = None
        if self.fpm_front is None:
            tf = self.create_action_tf_buffer() if tf is None else tf
            own_front = FrontTracker(self, cfg, tf_buffer=tf)
            self.fpm_front = own_front
        try:
            ctx.checkpoint()
            if cfg["home_at_start"]:
                self._fpm_home_at_start(ctx, feed)
            if feed is not None:
                feed.say(MEASURING)
            t0 = time.monotonic()
            t_base = 0.0
            ctx.progress(LOOK, 0.0, "measuring the fridge front")
            if cfg["front_source"] == "odom3d_unsafe":
                self._fpm_enter_base(ctx)
                t_base = time.monotonic() - t0
                front, iid, report = self._fpm_odom3d_front(ctx)
            elif cfg.get("front_live_confirm", True):

                def _enter_on_confirm():
                    nonlocal t_base
                    tb0 = time.monotonic()
                    self._fpm_enter_base(ctx)
                    t_base = time.monotonic() - tb0

                front, iid, report = self._fpm_drive_and_confirm(
                    ctx, ui, feed, tf, _enter_on_confirm
                )
                if front is None:
                    return {"ended": "exit", "why": "model_cancelled"}
            else:
                self._fpm_enter_base(ctx)
                t_base = time.monotonic() - t0
                front, iid, report = self._fpm_measure_front(ctx)
            t_front = max(0.0, time.monotonic() - t0 - t_base)
            log.info(f"shelf view: base SHARED in {t_base:.2f} s, front held in {t_front:.2f} s")
            o, n = front["origin"], front["normal"]
            log.info(
                f"shelf view: holding the fridge front ({iid}, {cfg['front_source']}): "
                f"({o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}), {front['width']:.2f} x "
                f"{front['height']:.2f} m, normal ({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f}); {report}"
            )
            self.fpm_front.hold_for_run(front)
            if feed is not None:
                feed.set_front(front)
                feed.say(FRIDGE_MODEL, title=MODEL_TITLE)
            ctx.progress(LOOK, 15.0, "fridge model built")
            out = self._fpm_session(ctx, ui, front, iid, feed, tf)
            out["front"]["source"] = cfg["front_source"]
            out["front"]["measured"] = report
            out["timing"] = {"base_s": round(t_base, 2), "front_hold_s": round(t_front, 2)}
            return out
        finally:
            early, self.fpm_lookat_early = self.fpm_lookat_early, None
            if early is not None:  # the arm still before anything else lets go
                early.hold("the run ended")
                early.wait()
            if self.fpm_front is not None:
                self.fpm_front.hold_for_run(None)
            if own_front is not None:
                self.fpm_front = None
                own_front.close()
            if self._fpm_base_held:  # not handed back: a grab, a stop, a failure -> IDLE
                self._fpm_base_held = False
                self.fpm_base.exit()

    def _fpm_home_at_start(self, ctx, feed=None) -> None:
        """The arm to the driver's home_preset before the run (Alex 12-09: no guarantee it starts
        anywhere good); nothing if every joint is within home_tol_deg of home_joints_rad.
        EngineError "home_failed" (nothing else moved) when the preset fails."""
        cfg, log = self.fpm_cfg, self.get_logger()
        home = np.asarray(cfg["home_joints_rad"], dtype=float)
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        if home.size == q.size:
            off = float(np.max(np.abs((q - home + np.pi) % (2.0 * np.pi) - np.pi)))
            if math.degrees(off) <= float(cfg["home_tol_deg"]):
                log.info(f"shelf view: the arm starts at home ({math.degrees(off):.1f} deg)")
                return
            log.info(f"shelf view: the arm starts {math.degrees(off):.0f} deg from home: homing")
        ctx.progress(LOOK, 0.0, "taking the arm home before starting")
        if feed is not None:
            feed.say(HOMING)
        ok = self.arm.go_to_preset(cfg["home_preset"])
        ctx.checkpoint()
        if not ok:
            why = getattr(self.arm, "last_error", "") or "the driver refused or failed"
            raise EngineError(
                "home_failed",
                f"couldn't take the arm home before starting ({why}) -- nothing else moved",
                recoverable=True,
            )
        log.info(f"shelf view: the arm is home ({cfg['home_preset']})")

    def _fpm_drive_and_confirm(self, ctx, ui, feed, tf, enter_base):
        """Drive-up fridge model tracking & user confirmation (front_live.py). Keeps the chair in
        ENABLED while scanning and tracking the 3D fridge wireframe on screen, then calls
        `enter_base()` once the user taps "Model looks good". Returns `(front, iid, report)` or
        `(None, '', {})` if cancelled."""
        from collections import deque

        from std_msgs.msg import String

        cfg, log = self.fpm_cfg, self.get_logger()
        tf_buf = self.create_action_tf_buffer() if tf is None else tf
        up = self._fpm_lookup(ctx, tf_buf, cfg["up_frame"]) @ geo.axis_vector(cfg["up_axis"])
        fwd = self._fpm_lookup(ctx, tf_buf, cfg["base_frame"]) @ geo.axis_vector(
            cfg["scene_forward_axis"]
        )
        axes = robot_axes(fwd, up)
        T_S_base = None
        try:
            import rammp_arm
            from rclpy.time import Time

            from .front_measure import _matrix

            base_frame = str(cfg.get("approach_base_frame", "base_link"))
            T_S_base = _matrix(tf_buf.lookup_transform(rammp_arm.FRAME, base_frame, Time()))
        except Exception:  # noqa: BLE001 -- falls back to arm_mount pivot
            T_S_base = None
        stop_ev = threading.Event()
        measure_bg = FrontMeasure(
            self,
            cfg,
            self.fpm_sam3,
            tf_buf,
            log,
            lambda: ctx.cancelled() or stop_ev.is_set(),
        )
        measure_fg = FrontMeasure(self, cfg, self.fpm_sam3, tf_buf, log, ctx.cancelled)
        odom = OdomBuffer(self, cfg["approach_odom_topic"], log)
        btns = deque(maxlen=32)
        btn_lock = threading.Lock()

        def on_btn(msg):
            with btn_lock:
                btns.append(str(msg.data).strip().lower())

        self.create_action_subscription(
            String, "~/ui_button", safe_callback(on_btn, log, "front_live.ui_button"), 10
        )

        def poll_btn():
            with btn_lock:
                return btns.popleft() if btns else None

        prior = self.fpm_front.prior()

        def measure_once(moving: bool = False):
            p = self.fpm_front.prior()
            m = measure_fg if stop_ev.is_set() else measure_bg
            f, rep = m.measure(axes, p, moving=moving)
            return f, rep, m.last_stamp_ns

        front, report = run_drive_confirm(
            ctx=ctx,
            ui=ui,
            feed=feed,
            axes=axes,
            T_S_base=T_S_base,
            stop_ev=stop_ev,
            odom=odom,
            measure_once=measure_once,
            enter_base=enter_base,
            log=log,
            prior_front=prior.front,
            ui_button_poll=poll_btn,
            lateral_target_m=float(cfg.get("drive_lateral_target_m", 0.0)),
            lateral_tol_m=float(cfg.get("drive_lateral_tol_m", 0.08)),
        )
        if front is None:
            return None, "", {}
        iid = self.fpm_front.prior().instance_id or "sam3"
        return front, iid, report or {}

    def _fpm_measure_front(self, ctx):
        """(front, odom3d's instance id or "sam3", report): front_measure's, or EngineError
        "front_unsure" (nothing moved)."""
        cfg, log = self.fpm_cfg, self.get_logger()
        tf = self.create_action_tf_buffer()
        try:
            up = self._fpm_lookup(ctx, tf, cfg["up_frame"]) @ geo.axis_vector(cfg["up_axis"])
            fwd = self._fpm_lookup(ctx, tf, cfg["base_frame"]) @ geo.axis_vector(
                cfg["scene_forward_axis"]
            )
            measure = FrontMeasure(self, cfg, self.fpm_sam3, tf, log, ctx.cancelled)
            prior = self.fpm_front.prior()
            early = self._fpm_early_lookat(ctx, tf)
            fire = None if early is None else early.fire
            front, report = measure.measure(robot_axes(fwd, up), prior, on_captured=fire)
            if early is not None and measure.late_ms is not None and early.decided() != "not sent":
                early.hold(
                    f"SAM 3's frame came {measure.late_ms:.0f} ms after the frames it was sent "
                    f"on: the arm may be in it"
                )
                early.wait()
                log.warning("shelf view: the front measured again, the arm still")
                front, report = measure.measure(robot_axes(fwd, up), prior)
        except MeasureError as e:
            early = self.fpm_lookat_early
            moved = early is not None and early.sent
            if moved:
                early.hold(f"no front: {e}")
                early.wait()
            ctx.checkpoint()  # a cancel is a cancel
            log.warning(f"shelf view: no fridge front: {e}; measured {e.report}")
            raise EngineError(
                "front_unsure",
                f"couldn't measure where the fridge's front is: {e} -- "
                + ("the look-at held where it was" if moved else "nothing moved"),
                recoverable=True,
            ) from e
        if early is not None and early.decided() in ("running", "done"):
            why = early.quick_check(obstacles.fridge_boxes(front, cfg), cfg["lookat_cache_tol_m"])
            if why:
                early.hold(f"the measured front disagrees: {why}")
        if prior.front is not None:
            off = (np.asarray(prior.front["origin"]) - front["origin"]) @ front["normal"]
            report["odom3d_toward_robot_mm"] = round(float(-off) * 1000.0, 1)
        return front, prior.instance_id or "sam3", report

    def _fpm_early_lookat(self, ctx, tf):
        """This run's lookat_early.Early (held on the node for the session's look-at), or None
        (why logged): made before the front is measured, fired at its capture."""
        import rammp_arm
        from rclpy.time import Time
        from tf2_ros import TransformException

        from .front_measure import _matrix
        from .move_guard import GuardedArm, session_guard

        cfg, log = self.fpm_cfg, self.get_logger()
        if lookat_early.why_off(cfg):
            return None
        self._fpm_base_ok()
        guard = session_guard(cfg, log)
        arm = GuardedArm(
            self.arm,
            guard,
            speed_scale=float(cfg["curobo_speed_scale"]),
            urdf_fn=self.fpm_robot_description,
        )

        def p0():
            deadline = time.monotonic() + lookat_early.TF_WAIT_S
            while True:
                try:
                    tr = tf.lookup_transform(rammp_arm.FRAME, cfg["camera_frame"], Time())
                    return _matrix(tr)[:3, 3]
                except TransformException:
                    if time.monotonic() > deadline:
                        return None
                time.sleep(0.02)

        early, why = lookat_early.make(
            cfg, self.fpm_lookat_cache, arm, rammp_arm.JOINTS, p0, log, ctx.cancelled
        )
        if early is None:
            log.info(f"look-at early: not sent at the front's capture ({why})")
            return None
        ctx.progress(LOOK, 0.0, "measuring the fridge front; the arm turns to look at it")
        self.fpm_lookat_early = early
        return early

    def _fpm_lookup(self, ctx, tf, frame):
        """The rotation of `frame` in arm.frame (S) from the action's TF, waiting up to
        static_tf_timeout_s for it."""
        import rammp_arm
        from rclpy.time import Time
        from tf2_ros import TransformException

        S = rammp_arm.FRAME
        if frame.lstrip("/") == S:
            return np.eye(3)
        deadline = time.monotonic() + float(self.fpm_cfg["static_tf_timeout_s"])
        while True:
            try:
                r = tf.lookup_transform(S, frame, Time()).transform.rotation
                return geo.quat_to_matrix((r.x, r.y, r.z, r.w))
            except TransformException as exc:
                if time.monotonic() > deadline:
                    raise MeasureError(f"no TF {S} -> {frame} ({exc})") from exc
            ctx.checkpoint()
            time.sleep(0.05)

    def _fpm_odom3d_front(self, ctx):
        """odom3d's box front averaged over front_hold_frames (front_source odom3d_unsafe)."""
        cfg = self.fpm_cfg
        self.get_logger().warning(
            "shelf view: front_source odom3d_unsafe: the fridge front is odom3d's box, 85-417 mm "
            "toward the robot on the chair; the arm's moves near the fridge are not safe on it"
        )
        got = self.fpm_front.hold(
            ctx, int(cfg["front_hold_frames"]), float(cfg["front_hold_wait_s"])
        )
        if got is None:
            raise EngineError(
                "no_fridge",
                f"no fridge front from odom3d within {cfg['front_hold_wait_s']:g} s on "
                f"{cfg['front_detections_topic']} (is odom3d up, the fridge in the scene "
                f"camera's view?) -- nothing moved",
                recoverable=True,
            )
        front, frames, iid = got
        return front, iid, {"odom3d_estimates": frames}

    def _fpm_session(self, ctx, ui, front, iid, feed=None, tf=None) -> dict:
        """The shelf view on `feed` (live since the action started; stopped by its owner) or a
        feed of its own."""
        cfg, log = self.fpm_cfg, self.get_logger()
        tf = self.create_action_tf_buffer() if tf is None else tf
        world = obstacles.PlannerWorld(self.arm, log) if cfg["obstacles"] else None
        own = feed is None
        feed = ShelfFeed(self, ctx, cfg, tf, front) if own else feed
        feed.set_front(front)
        io = shadow = None
        try:
            feed.start()
            io = RosIo(self, ctx, ui, cfg, self.fpm_base, feed, lambda: cancel_own_run(self))
            scanner = Scanner(self, cfg, self.fpm_sam3, tf, front, log, ctx.cancelled)
            target = self._fpm_lookat_target(front) if cfg["scan_mode"] == "lookat" else None
            views = VIEWS[cfg["row_views"]](
                self, ctx, cfg, front, scanner, world, tf, self._fpm_base_ok, lookat_target=target
            )
            if cfg["cavity_shadow"]:  # watches the scanner's depth; nothing reads its answer
                held = views  # its _front is the one in use: an approach moves it with the chair
                shadow = cavity_shadow.start(
                    scanner, lambda: getattr(held, "_front", None) or front, cfg, log
                )
            views._set_scanning = feed.set_scanning
            if cfg["approach_enabled"]:  # Grab becomes an approach (base_follow.py)
                views = self._fpm_approach_views(views, io)
            try:
                out = ShelfView(views, io, settings(cfg)).run()
            finally:
                views.close()  # no twitch after the run, however it ends
        except SessionError as e:
            raise EngineError(e.code, str(e), recoverable=True) from e
        except ArmError as e:  # Cancelled is not one: it propagates, as the engine expects
            raise EngineError(
                _error_code(e), f"{e} -- the arm holds where it is", recoverable=True
            ) from e
        finally:
            if shadow is not None:
                shadow.stop()
            if io is not None:
                io.close()
            if own:
                feed.stop()
            if world is not None:
                world.clear()
        out["front"] = {
            "instance_id": iid,
            "origin": [round(float(v), 4) for v in front["origin"]],
            "normal": [round(float(v), 4) for v in front["normal"]],
            "width": round(float(front["width"]), 4),
            "height": round(float(front["height"]), 4),
            "frame": "arm_mount",
        }
        if out["ended"] == "grab":
            self._fpm_publish_selected(out, front)
        return out

    def _fpm_approach_views(self, views, io):
        """The approach's views wrapper; the chair follows only with the base held in SHARED."""
        from .base_follow import ApproachViews, BaseLink

        cfg = self.fpm_cfg
        base = None
        if cfg["approach_chair"] and self._fpm_base_held:
            base = BaseLink(self, self.fpm_base, cfg["approach_odom_topic"])
        elif cfg["approach_chair"]:
            self.get_logger().warning("approach: the base is not held in SHARED: the arm alone")
        return ApproachViews(views, io, cfg, base, self.fpm_base_lost, self.get_logger())

    def _fpm_lookat_target(self, front):
        """(the point the look-at aims at in arm_mount, where it came from), by lookat_target
        (lookat_from): the held front's centre (the opening's; the fixed front's with
        front_fixed), or the orchestrator's last_pose of the goal's instance (its world state at
        activate) put in arm_mount by TF, the front's centre without one. Logged with its
        source."""
        import rammp_arm

        cfg, log = self.fpm_cfg, self.get_logger()
        iid = getattr(self, "instance_id", "") or ""
        world = getattr(self, "world_state_snapshot", None) or {}
        rec = (world.get("objects") or {}).get(iid) or {}
        p, frame = lookat_point(rec.get("last_pose")), rec.get("pose_frame_id") or ""
        use = poses.lookat_from(cfg["lookat_target"], bool(cfg["front_fixed"]))
        why = f"lookat_target {cfg['lookat_target']!r}, front_fixed {bool(cfg['front_fixed'])}"
        if use == "ahead":
            try:
                cam = self.fpm_front._lookup(rammp_arm.FRAME, cfg["camera_frame"])[:3, 3]
                o = np.asarray(front["origin"], dtype=float)
                c = np.array([o[0], cam[1] + float(cfg["lookat_ahead_offset_m"]), o[2]])
                src = (
                    "straight ahead of the wrist (the fridge square with the chair), "
                    "at the front's depth and height"
                )
                log.info(f"look-at target: {src} ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})")
                return c, src
            except Exception as exc:  # no TF for the camera: the front's centre
                why = (
                    f"no TF arm_mount -> {cfg['camera_frame']} for the look straight ahead ({exc})"
                )
        elif use != "orchestrator":
            pass
        elif p is None or not frame:
            why = f"no last_pose / pose_frame_id for {iid or 'the goal (no instance_id)'}"
        else:
            try:
                T = self.fpm_front._lookup(rammp_arm.FRAME, frame)
                c = (T @ np.r_[p, 1.0])[:3]
                age = time.time() - float(rec.get("last_seen") or 0.0)
                log.info(
                    f"look-at target: the orchestrator's {iid} last_pose in {frame} "
                    f"(last seen {age:.1f} s ago) -> arm_mount ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})"
                )
                return c, f"the orchestrator's {iid} last_pose"
            except Exception as exc:  # TransformException, or anything odd in the record
                why = f"no TF {frame} -> arm_mount for {iid}'s last_pose ({exc})"
        c = np.asarray(front["origin"], dtype=float)  # front_fixed: the fixed front's centre
        src = (
            "the fixed front's centre (front_fixed_origin_m)"
            if cfg["front_fixed"]
            else "odom3d's held front centre"
        )
        log.info(f"look-at target: {src} ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) ({why})")
        return c, src

    def _fpm_publish_selected(self, out, front) -> None:
        """The grabbed item on ~/selected_item (latched): one DetectedObject, its pose and 3D box
        in arm.frame (axes: x into the fridge, y left, z up), box on the wrist image at the grab
        pose."""
        import rammp_arm
        from rammp_perception_interfaces.msg import DetectedObject, ObjectDetections

        sel = out["selected_item"]
        msg = ObjectDetections()
        msg.header.frame_id = rammp_arm.FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        o = DetectedObject()
        o.instance_id, o.perception_class = sel["item_id"], sel["cls"]
        o.score, o.state, o.mask_id, o.has_pose = float(sel["score"]), 0, 0, True
        box = out.get("grab", {}).get("wrist_box") or sel["box"]
        o.box = [float(v) for v in box]
        p, q = o.pose.position, o.pose.orientation
        p.x, p.y, p.z = (float(v) for v in sel["center"])
        q.x, q.y, q.z, q.w = (float(v) for v in geo.matrix_to_quat(itm.front_basis(front)[1]))
        o.size.x, o.size.y, o.size.z = (float(v) for v in sel["size"])
        msg.objects = [o]
        self.fpm_selected_pub.publish(msg)


def main():
    run(Capability)


if __name__ == "__main__":
    main()
