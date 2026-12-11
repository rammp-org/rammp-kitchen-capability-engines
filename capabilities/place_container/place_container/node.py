"""The place_container capability: put the held food container down at a spot on the table.

Ported from RAMMP-table (place_bowl.py + kinova_arm.py), where it placed the container on a marked
sticky note on the flatbot (2026-10-26). Everything is in arm_mount (x forward, y left, z true up).

Actions:
  place_here  the UI's tap on a `table`: tap-to-place. The scene camera's view of the table gets a grid of
           free spots (spots.py: the segmenter's table mask or a plane fit to depth, the reach, the table's
           edge, what is on it); the user taps one and presses Place here (or Use marked spot), and it is
           placed for real there and ends back at the start (capability_ui.RunUI: Stop on every panel).
           Every action shows its phases and any error on the UI panel and is recorded (a rosbag + run.json,
           bag.py).
  mark     the closed fingertips touching the target -> saved as the spot (its z = the table). No motion.
  place    the container, gripped by its lip, to the spot ({x, y, table_z}, or the marked one):
             1. adjust: square the hand in place to the nearest hold (level, pointing `pitch_deg` down);
             2. lift to SAFE_HEIGHT above the table, if lower; 3. transit to above the spot; 3b. the
             approach straight down to `lower_from` above where the container meets the table
             -- 1-3 are ONE go_to_joint_configs motion through our planned joints (cuRobo, around the
             chair's collision volumes, blended at the waypoints), stopping above the spot; 3b runs
             right after on move_joints in position mode, through the planned straight line's joints
             (cuRobo planned each 4 cm of it on its own and swung the hand out and back on every one,
             plan.split_carry); `carry_targets` pose: go_to_ee_poses for 1-3b; `blend` false: separate
             moves as before;
             4. the rest of the straight line down in the driver's IMPEDANCE mode
             until contact, then hold `hold_press` below it (lower.py); 5. open, drop `release_drop`;
             6. back out: straight back, or a short way back and then a turn of the hand that swings
             the fingertips off the lip (plan.plan_swing).
           The arm is left in impedance, held where the retreat ended.
  retreat  only step 6 (after a place stopped with the gripper open).
  reset    back to the start position (where the last place started, or `save`d): straight up,
           then to the start's joints, one cuRobo motion (go_to_joint_configs, around the chair's
           collision volumes); gripper closed.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`.
Otherwise every goal is a dry run that plans and checks and returns the plan. Someone stands at the
e-stop whenever allow_execute is on.

    ros2 launch place_container place_container.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=place_container ACTION=mark
    make action CAP=place_container ACTION=place PARAMS='{"execute": false}'
"""

import contextlib
import json
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import Action, ArmError, Cancelled, CapabilityEngine, EngineError, run
from capability_engine.arm import HOLD_LEVEL, HOLD_NONE, SUCCESSFUL, JointTarget, PoseTarget
from capability_ui import RunUI, cancel_own_run
from rammp_arm import _unwrap_from
from scipy.spatial.transform import Rotation

from . import forked, level_path, lower, manual_place, place_map, plan, spots, table_view, ui
from .scene import NoTableMask, Sam3, SceneCamera

# The arm moved 8 in (0.2032 m) forward on the flatbot's chair (rammp-deployments #156, merged
# 2026-11-07 17:56 UTC). Everything here is in arm_mount, which moved with the arm: the arm's own
# geometry (tip_past_tool, pitch, reach as kinematics) still holds, but a spot or start position saved
# before then was saved relative to a chair and table that are now 0.2032 m nearer in x.
ARM_MOVED = 1794074180.0  # 2026-11-07T17:56:20Z
# deg: after the carry, the planned line down is used if the arm is within this of its first joints
# (lower() starts the line from the measured joints, so this much is a smooth start, not a jump)
REPLAN_DEG = 1.0
# place_here's map picker: no new picture for this long (s) and nothing can be picked until one comes
MAP_STALE_S = 2.0
# place_here, while it looks at the table (the arm still): no Stop on the panel for this long (s). A second tap on the
# button that opened it would land on the Stop that takes its place (2026-12-10: pressed 0.9 s after Place here).
NO_STOP_S = 1.5
# _go_to_map_start: a container lower over the table than a carry's, held further out than LOW_REACH_M (m, arm_mount x
# of the tool), may be inside the microwave, which nothing here models: not moved. Low anywhere, it goes at most
# LOW_OUT_M further out. The map's plans are for a container held within START_HOLD_DEG of how the map's start holds it;
# the level move's end is put on the map's joints if none turns more than START_JOINT_DEG
LOW_REACH_M, LOW_OUT_M, START_HOLD_DEG, START_JOINT_DEG = 0.80, 0.03, 2.0, 45.0
START_JOINT_SPEED = 0.25  # speed_scale of those last joints

# ROS parameter -> default: the flatbot's values (2026-10-26, unless noted).
LINE_UP_STYLES = ("floor_box", "ghost_top")  # table_line_up.run.STYLES (checked at start-up: no ramms_ui_tools needed)
# Manual Place on Table's panels (_manual_place)
MANUAL_TITLE = "Place on table"
MANUAL_CLEAR = {"button_id": "clear", "label": "Path is clear"}
MANUAL_ASK_CLEAR = "The arm will reach out in front of the chair with the tupperware. Is the path clear?"
MANUAL_PLACE_NOW = {"button_id": "place", "label": "Place"}
MANUAL_ASK_DRIVE = (
    "Drive the tupperware over the spot on the table and stop. Then tap Place: the arm lowers it until it touches, "
    "and lets go."
)
MANUAL_OUT_FRONT = "The arm is out in front of the chair, holding the tupperware."
MANUAL_MOVING_READY = "The arm is reaching out in front with the tupperware. Keep clear, and don't drive."
MANUAL_MOVING_DOWN = "Lowering the tupperware until it touches, then letting go. Don't drive."
MANUAL_DONE = "Tupperware placed on the table. Drive straight back, slowly."
MANUAL_DONE_HOME = "Tupperware placed on the table. The arm is home."
MANUAL_ASK_S = 600.0  # a question waits at most this long

PARAMS = {
    # Manual Place on Table (manual_place.py, microwave_place's drive-in place for a table): the held container out in
    # front of the chair at manual_ready_joints (rad; default: microwave_place's drive_in_joints on gen_1_5, the tool
    # at x 0.75, y -0.15, z 0.33 m in arm_mount: the container's bottom ~5-8 cm over a 0.17-0.20 m table), the
    # driver drives it over the spot, then straight down at manual_lower_speed (m/s), at most manual_lower_m, until it
    # stands, let go, and the arm home once the driver has reversed manual_retract_m (0: no auto-retract)
    "manual_ready_joints": [0.31241, 0.06458, -2.87107, -2.19911, 0.47124, 1.35438, -0.50265],
    "manual_ready_speed_scale": 0.3,
    "manual_lower_m": 0.15,
    "manual_lower_speed": 0.015,
    "manual_retract_m": 0.25,
    "manual_retract_timeout_s": 120.0,
    "allow_execute": False,
    # The UI's run first shows a line-up guide on the camera overlay (shared/table_line_up): the person drives the chair
    # until the tapped spot sits where the place has worked, guided by the scene camera, then presses Place (or Place
    # anyway).
    # Off by default; needs ramms_ui_tools in the image. Targets: provisional, from one success; tolerances loose, as
    # the microwave's guide found on the chair (12-09)
    # (gen_1_5, 2026-12-08 dry run); the chair's outline is ramms_ui_tools' Gen1.5 stand-in
    "ui_line_up": False,
    # its picture (table_line_up.run.STYLES): floor_box, a box on the floor where the chair has to be with a map from
    # above (as the microwave's and the fridge's line-ups), or ghost_top, the table's edge and the item where they
    # have to be with a card from above
    "ui_line_up_style": "floor_box",
    "line_up_along_m": 0.06,
    "line_up_across_m": 0.08,
    "line_up_yaw_deg": 8.0,
    "line_up_timeout_s": 300.0,
    # flange face to the closed fingertips (m): sets where the container centre lands
    "tip_past_tool": plan.TIP_PAST_TOOL,
    # the hand points this many deg down while placing, so the container touches first
    "pitch_deg": plan.PLACE_PITCH_DEG,
    # contact: vz (m/s, + up) back up to this after moving down; 0.0 came 4.5 s late on the flatbot. -0.5 x
    # lower_speed: -0.01 at the 0.02 the contact test was tuned at, scaled with it (as plan.check_lowering says)
    "vz_stop": -0.0125,
    # the hold after contact, this far (m) below the contact point, while the gripper opens
    "hold_press": 0.003,
    # after the gripper opens, the hand goes this far (m) straight down before the retreat, which then
    # doesn't lift: the open fingers leave the lip downward (lifting first dragged the container,
    # 2026-11-10). 0.0 = off (the retreat lifts by hold_press as before)
    "release_drop": 0.01,
    # held in impedance at the start this long (s) before going down; must end still. 0 = no pause:
    # the arm goes compliant as the descent starts (contact_ignore_m covers its sag)
    "settle_s": 0.0,  # flatbot 2026-11-10: contact_ignore_m covers the sag; 3.0 added ~4 s
    # contact also when the wrist force (fz, + up) rises this many N over its free-air value, taken once the sag at
    # the start of the line down is over (plan.FzContact): it catches a touch before the speed test is armed or a
    # hand lagging too much for it (gen_1_5 2026-11-20: a table 2.5 cm higher than marked pressed to +20 N unseen).
    # 0 = off (speed only)
    "contact_fz_rise": 5.0,
    # contact is ignored until the descent's command has gone this far down (m): the sag when the arm
    # goes compliant must not read as moving down and being stopped
    "contact_ignore_m": 0.08,  # 0.03 armed mid catch-up: a false contact (flatbot 2026-11-10)
    # contact more than this (m) above where the bottom meets the table = not the table: held, not let go. 6 cm (was
    # 3): on gen_1_5 the arm's frame is tilted ~4-6 deg from level (its mount, 2026-11-20), so one marked table_z is
    # up to ~4 cm off across the table; the far-left corner's real touch was refused at 3
    "early_stop": 0.06,
    # joint impedance for the settle, lowering, hold, retreat and reset, one set so the stiffness never
    # changes mid-place (move_joints takes custom gains, not the driver's named profiles). Default: the
    # driver's documented starting point (rammp_arm.IMPEDANCE), NOT the "medium" profile RAMMP-table
    # used -- compare the settle's sag in the recording (medium: 1.0 cm on the flatbot, 2026-10-26)
    "impedance_kq": list(rammp_arm.IMPEDANCE["kq"]),
    "impedance_zeta": rammp_arm.IMPEDANCE["zeta"],
    "impedance_torque_limit": list(rammp_arm.IMPEDANCE["torque_limit"]),
    # the slow impedance lowering starts this far (m) above where the container's bottom meets the table;
    # the carrying motion takes the hand straight down to there first (position mode, fast). 0.0 = the
    # whole way down from the carrying height slow, as before (~14 s at the flatbot's spot, 2026-11-10)
    "lower_from": 0.06,
    # speeds. The hand's speed where the table should be (m/s): 1.25x the 2 cm/s the contact test was tuned at
    # (RAMMP-table's steady 2 cm/s), the 12 cm lowering 9 s instead of 11; every speed threshold of the contact test
    # scales with it (the gate, VzContact's "moving", vz_stop). The rest is 2x RAMMP-table's (2026-10-29)
    "lower_speed": 0.025,
    # speed_scale of the carrying moves (go_to_ee_pose; was 0.2)
    "go_to_speed_scale": 0.8,  # 80% (flatbot 2026-11-12, the level place; was 0.6, 0.4 on 2026-11-10)
    # speed_scale of the squaring turn with blend false (move_joints; was 0.5)
    "adjust_speed_scale": 1.0,
    # adjust -> lift -> transit as ONE go_to_ee_poses motion (cuRobo, blended at the waypoints, all at
    # go_to_speed_scale); false = separate moves as on 2026-10-29 (adjust on move_joints)
    "blend": True,
    # with blend: "pose" = the squaring turn is the motion's first target (unheld: it changes the tilt);
    # "joints" = a go_to_joint_config to our checked joints first (if cuRobo swings the hand for the
    # pose, as it did 2026-10-08), then lift -> transit blended
    "adjust_mode": "pose",
    # with blend: "level" = level_path.py: however the start holds the container is the reference; the
    # carry goes straight to above the spot (the lowest height that plans, the container's bottom >= 10 cm
    # over the table), the hand only turning about vertical, the elbow kept clear of the chair and user by
    # the arm's spare joint, every timed sample checked (tilt, clearance, height, limits) and exactly that
    # trajectory run; then straight down (flatbot 2026-11-12: a joint-space carry from a home-based start
    # flipped the arm and tipped the container 70-90 deg); "joints" = through OUR planned joints
    # (go_to_joint_configs, blended, cuRobo's path unchecked); "pose" = hand poses, cuRobo picks the joints
    # -- on 2026-11-10 it chose another posture at the spot (J1 +101, J3 -147 deg from the start)
    "carry_targets": "level",
    # the retreat's peak speed (m/s; was 0.03)
    # the level place's scripted back-out, right after the gripper opens: this far straight back along the hand's
    # horizontal heading (the open fingertips slide off the lip; lifting first dragged the container, flatbot
    # 2026-11-10), then this far straight up (m; position control, retreat_speed peak). It was 8 cm back and 3 up in
    # one line: backing toward the arm's base folds the elbow, and spots closer than ~0.87 m ran J4 into its limit
    # (gen_1_5, 2026-11-19)
    # the level place's hand directions over the spot, tried in this order (deg about vertical in arm_mount: 0 =
    # straight forward, - = toward the arm's right, the person's side), then straight out from the arm's base (the
    # old way); the first whose whole place plans is used. Coming in from the arm's side angled to its right backs
    # out sideways, not toward the base (gen_1_5 offline model, 2026-11-19: 77 -> ~174 of 195 spots on the table
    # 0.50-0.92 m out, 10 cm right to 50 cm left of the arm). [] = only straight out, as before
    "hand_angles_deg": [-30.0, -15.0, -45.0, 0.0, -60.0, -75.0, -90.0, 15.0],
    # the level place searches its hand directions in this many forked processes at once (forked.py; each a copy of
    # the model, none with ROS callbacks to compete with) and asks cuRobo about each in the listed order: the hand
    # picked is the one a search one direction after another picks. 0 = in the node's own process, one after another
    "plan_workers": 2,
    "back_out_back_m": 0.03,
    "back_out_up_m": 0.05,
    "retreat_speed": 0.128,  # 80% of arm.cart_speed (flatbot 2026-11-12; was 0.10, 0.06 on 2026-11-10)
    # speed_scale of reset's joint moves with reset_mode legacy (move_joints; was ~0.5)
    "reset_speed_scale": 1.0,
    # reset: "curobo" = one go_to_joint_configs motion (up, then the start), planned around the chair's
    # collision volumes, at go_to_speed_scale; "legacy" = the impedance move_joints moves (no chair check)
    "reset_mode": "curobo",
    # blend_radius (m) where a blended motion passes a waypoint near the table or the container (the
    # table is not in cuRobo's world), and up at the carrying height
    "blend_radius_near": 0.03,
    "blend_radius_far": 0.05,
    # before lowering, ask cuRobo whether the ends of the moves it doesn't plan (the line down, the
    # retreat) are clear of the chair's collision volumes
    "curobo_check": True,
    # spot distance from the arm base axis (m) where the whole place plans with the full descent
    # (flatbot, table z 0.198: test_place_bowl.py --sweep, 2026-10-29). Arm kinematics only: the sweep
    # had no chair collision volumes, so re-measure it with the planner's. Outside it the plan decides
    "reach": [0.70, 1.10],
    # where the line down can't reach the table in the arm's posture, switch to another posture that can
    # (go_to_joint_config: a bigger move, cuRobo in joint space, no level hold); off = refuse instead
    "allow_reconfigure": False,
    # the squaring turn may correct at most this much (deg)
    "max_adjust_deg": plan.MAX_ADJUST_DEG,
    # a marked spot older than this (min) is refused: the chair may have moved
    "max_spot_age_min": 30.0,
    # the arm's tool frame vs the model's (m): further apart = wrong model or tool configuration
    "tool_frame_tol": 0.015,
    # where the spot, the start position and the descent recordings are kept
    "state_dir": "/config/place_container",
    # a spot or start position saved before this (unix s) is refused: the arm has moved on the chair
    # since (default: ARM_MOVED)
    "state_valid_after": ARM_MOVED,
    # a failure is shown on the user's UI panel with an OK button; the action waits this long (s) for
    # the OK before it ends with the error (the panel closes when the action ends). 0 = don't wait
    "ui_error_wait_s": 60.0,
    # after letting go: "blended" = drop, back out (and swing) and go back to the start as ONE
    # go_to_joint_configs motion in impedance (cuRobo, blended), so place ends at the start; "legacy"
    # = the separate drop / back_out moves of 2026-11-10, ending by the container (then reset)
    "return_mode": "legacy",
    # speed_scale of that motion's legs by the container (the drop and the retreat); the way up and
    # over to the start goes at go_to_speed_scale
    "return_speed_scale": 0.3,
    # a rosbag + run.json for every action run, in <state_dir>/runs/ (bag.py); false = none
    "record_bag": False,
    # debug files: each place's descent CSV in <state_dir>/descents/ (for plot_descent.py); false = none.
    # The spot and the start position are kept either way (later actions read them back)
    "debug_files": False,
    # arm state / scene camera frames per second in the bag
    "bag_state_hz": 25.0,
    "bag_frame_hz": 1.0,
    # the scene camera's colour, camera_info and depth in the bag (context; this capability uses no camera)
    "bag_camera": True,
    "bag_camera_topics": [
        "/scene_camera/color/image_raw",
        "/scene_camera/color/camera_info",
        "/scene_camera/depth/image_rect_raw",
    ],
    # mock only: place fails at this phase (carry, lower, open, return), to try the UI's error panel
    # from the UI (which sends no params); "" = none. A goal's own mock_fail wins (over mock_fail_repeat too)
    "mock_fail": "",
    # the mock only (mock_fail unset): every failure this node can really report at "place"/"place_here"
    # (MOCK_FAILURE_CYCLE), each raised for this many consecutive mock attempts before the next one takes its
    # turn -- so a live UI run's every retry panel gets rehearsed, one press at a time, in the order a real run
    # would meet them (box_opening/microwave's own mock_fail_repeat, same convention). Then (every one having
    # had its turn) the mock succeeds unconditionally -- place_container's mock never calls the real planner
    # anyway (_mock() returns before plan.Model is built), so there is no real-planner fallback to bypass here.
    # 0: the cycle is off -- the mock always succeeds, same as before this parameter existed. Counted per
    # cycle (place and place_here share one: _mock_outcome), kept across separate goals
    "mock_fail_repeat": 1,
    # place_here's tap-to-place (spots.py): the scene camera's depth (aligned to colour), its camera_info, and
    # the scene segmenter's own detections with their masks (the table's; "" = the plane fit to depth only).
    # Not /perception/object_detections: odom3d's tracked objects there carry no masks
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    "scene_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_raw",
    # the picture's table first from odom3d's table_clear (rammp-perception#35): the clear part of each table it
    # tracks, also a counter the segmenter doesn't call a table, with what stands on it carved out (2 cm round
    # a detection's mask, a tracked object's box, anything tall in the depth). The segmenter's table mask when
    # nothing publishes it or it gives no spot; "" = the segmenter's first
    "table_clear_topic": "/perception/table_clear",
    # place_here's picker as a picture (table_view.py): the table the scene camera sees as a coloured point cloud
    # from above at an angle, where the container fits shaded green, its outline at the spot with the most room;
    # Place here places there. false = the tappable spots on the camera image (spots.py)
    "picker_view": True,
    # place_here's reach filter: the picker's green only where the place plans from the arm's current pose (the
    # place's own dry run, cuRobo off: the chosen spot is still checked in full at Place here). On gen_1_5, after a
    # grab, most of the table the camera calls free could not be placed on (J4's limit, the descent's reach, the
    # person's boxes). false: the green is every free spot, as before
    "reach_filter": True,
    # greedy: check the free spots nearest the arm first and stop at the first that plans; the green is that spot and
    # the place goes exactly there (a spot a few cm from one that plans can still be refused). One check took ~25 s on
    # the Jetson. false: spread the checks over the green, reach_filter_budget_s in all, each free cell taking the
    # answer of the nearest check within 8 cm
    "reach_filter_greedy": True,
    "reach_filter_greedy_s": 60.0,  # greedy: at most this long a look; no spot planned by then: none offered
    "reach_filter_budget_s": 25.0,  # spread: at most this long a look; free spots not checked in time are not green
    # greedy: [x, y] (m, arm_mount) where the container should ideally go -- checked first if it is free, else the
    # free cell nearest it, then the free spots nearest it. [0.0, 0.0] (the arm's base, never on the table) = none:
    # the spots nearest the arm first. arm_mount moves with the chair: it is the same place on the table only if the
    # chair parks where it was when the spot was taken
    "preferred_spot": [0.0, 0.0],
    # greedy, with no preferred_spot: the free spots whose container edge leaves place_away_gap (m) from what the
    # segmenter calls this class (its mask's depth points) first, nearest the arm; then the rest, the most room from it
    # first. So the container doesn't go down against the microwave, where it is hard to grab again. "" = off
    "place_away_from": "microwave",
    "place_away_gap": 0.15,
    "scene_color_topic": "/scene_camera/color/image_raw",
    # frames (each with the table's mask, ~5 a second) fused for the picture
    "view_frames": 5,
    # when neither odom3d's nor the segmenter's table gives a spot (no mask: the table seen edge-on, a counter
    # it doesn't call a table; or a bad one), the picture again from SAM3's masks of this prompt (~0.65 s a
    # frame, asked only then); "" = no fallback
    "table_sam3_prompt": "table top",
    "sam3_service": "/perception/sam3/detect",
    "sam3_score_min": 0.5,
    # wait this long (s) for the scene camera's depth, camera_info and tf
    "scene_wait_s": 3.0,
    # place_here's picker from a preplanned map (place_map.py): the spots where the place plans from the grab's end
    # pose at the counter's height, worked out offline by tools/preplan.py; the user picks among them on the scene
    # camera's live image, nothing is planned while they pick. A map directory (map.npz, plans/): a name in
    # <state_dir>/maps/ or a path (counter_gen15 on gen_1_5's stack); "" = the picture picker (picker_view) that looks
    # for free space and plans while the user waits
    "place_map": "",
    # the picked spot's stored plan runs as it is (no planning) with the arm within this (deg, any joint) of the map's
    # start; within place_map_lineup_deg a short joint move to the map's start (its samples checked like the plan's:
    # the chair and user boxes, the container's tilt, limits) goes first; further, the arm goes to the map's start
    # first (_go_to_map_start), at place_map_start_speed of cuRobo's speed
    "place_map_plan_tol_deg": 0.1,
    "place_map_lineup_deg": 3.0,
    "place_map_start_speed": 0.3,
    # the live picture's refresh rate (Hz)
    "place_map_hz": 3.0,
    # the table is measured once, from this many frames together, when the picker opens, and held while the user picks
    # (one frame's plane wandered 1.4-4 deg on a table that stood still, 2026-12-10: every spot blinked); measured
    # again at Place here
    "place_map_frames": 5,
    # ... and a table that looks more tilted than this (deg) to the scene camera can't be picked on. Each spot's height
    # is checked by itself too (place_map.look's z_tol)
    "place_map_max_tilt_deg": 5.0,
    # the offered spots: this far apart (m); the table must reach this far past the container's footprint (m),
    # and nothing on it may be closer to the footprint than this (m)
    "spot_step": 0.09,
    "spot_edge_margin": 0.03,
    "spot_clearance": 0.03,
    # the table's height at the chosen spot (a plane fitted to the depth around it) is raised by this (m): the
    # descent stops on contact, so a table found too high only makes it stop later; too low would be pushed
    # into faster (the approach ends lower_from above it)
    "table_z_bias": 0.01,
    # a table that looks more tilted than this (deg) to the scene camera: its mount is off, no spots
    "max_table_tilt_deg": 3.0,
    # with a marked spot: the camera's table height there more than this (m) from the arm's mark = no spots
    "table_check_tol": 0.03,
    # where (m, arm_mount z) a table may be, for the plane fit without the segmenter's table mask
    "table_z_range": [-0.10, 0.50],
}
EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
PLACE = {
    "type": "object",
    "properties": {
        **EXECUTE["properties"],
        # the container centre (m, arm_mount); all three, or none for the marked spot
        "x": {"type": "number"},
        "y": {"type": "number"},
        "table_z": {"type": "number"},
        # an empty-gripper test run: don't refuse an open gripper
        "allow_empty_gripper": {"type": "boolean", "default": False},
        # mock only: fail at this phase (carry, lower, open, return) to see the error on the UI
        "mock_fail": {"type": "string"},
    },
}
RESET = {
    "type": "object",
    "properties": {
        **EXECUTE["properties"],
        "save": {"type": "boolean", "default": False},
        # nothing in the (closed) gripper: skip the container-tilt check on the way back
        "empty": {"type": "boolean", "default": False},
        # empty hand only: allow a joint to turn more than 120 deg on the way back (one big cuRobo joint
        # move, around the chair's volumes) -- to recover from a different arm posture
        "big_turn": {"type": "boolean", "default": False},
    },
}

# mock_fail_repeat cycles through these, in the order a real run would meet them: (phase, message). `phase`:
# which ui.MOCK_PHASES checkpoint the mock has reached when it fires (None: before any phase runs at all --
# a pre-motion gate, same as `_ready()`/the gripper check below run before the carry). Every message is copied
# verbatim (or near enough, with representative numbers) from an actual plan.Refused/lower.py Refused this node
# can really raise, so ui.py's _FAILURES regex table turns it into the SAME plain words a real failure would get.
# place and place_here share this one cycle (one placement behavior, two entry points -- _mock_outcome keys it
# "place" for both, not kept apart by action_id).
MOCK_FAILURE_CYCLE = {
    "place": (
        (
            None,
            "the gripper is at 0.02 (0 = open; under 0.05 holds nothing): it isn't holding the container. "
            "Close it on the lip, or set allow_empty_gripper for an empty test run",
        ),
        (
            None,
            "the arm can't be commanded now: e-stop is pressed. Next: clear that (e-stop, control), then " "run again",
        ),
        (
            "carry",
            "no arm pose puts the tool at [0.95, 0.3, 0.25] m (1.00 m from the base axis) -- out of reach "
            "or joint limits; move the spot or the start position",
        ),
        ("carry", "carry at 12 cm, 50%: the container would tilt 4.2 deg (max 3.0) -- nothing moved"),
        (
            "carry",
            "carry at 12 cm, 60%: every elbow position is within 8.0 cm of the chair and user boxes or "
            "needs a joint jump (last kept: forearm 3.2 cm from chair) -- nothing moved",
        ),
        (
            "carry",
            "no carry height plans: carry at 10 cm: no arm shape continues the line at 6/12 (tool at "
            "[0.6, 0.1, 0.3]): every elbow position is within 8.0 cm of the chair and user boxes or needs a joint "
            "jump -- nothing moved | carry at 16 cm: the container would tilt 5.0 deg (max 3.0) -- nothing moved",
        ),
        (
            "lower",
            "went down 8 cm without stopping on anything (tool now at z=0.150 m, 8 cm above the marked "
            "table). Next: the table is lower than marked or the spot is off it -- mark it again",
        ),
        (
            "lower",
            "STOPPED: the hand stopped at tool z=0.180, 3 cm above where the bottom meets the table -- it "
            "hit something else; NOT letting go (holding in impedance). Next: look at what is under the container; "
            "take it out of the hand, then reset",
        ),
        ("open", "STOPPED, hand NOT backed out: the gripper only opened to 0.30. Open it, then `retreat`"),
        ("return", "STOPPED on the way back (gripper open): IK_FAIL -- no solution found near the goal"),
        ("return", "STOPPED in the retreat (gripper open): COLLISION -- the path crosses the chair's keep-out"),
    ),
}


def _panel_open(ctx):
    """Whether the run's UI panel goal is still open (or opening): the engine's own run record (PR #42).
    True when it can't tell, so nothing is re-sent needlessly. From microwave (feature/14)."""
    run = getattr(ctx, "_run", None)
    if run is None or not hasattr(run, "ui_goal_handle"):
        return True
    return bool(run.ui_goal_handle is not None or getattr(run, "ui_opening", False))


def _image_msg(image):
    """HxWx3 uint8 RGB -> sensor_msgs/Image (rgb8)."""
    from sensor_msgs.msg import Image

    h, w = image.shape[:2]
    return Image(height=h, width=w, encoding="rgb8", step=w * 3, data=image.tobytes())


class _Overlay:
    """The picker's picture on the UI: this run's overlay feed (RunUI.publish_overlay_image), sent again every
    second while it is up -- the UI shows a feed, not one picture -- and hidden by close(). Standalone (no
    session token: nothing to show it on) it does nothing."""

    def __init__(self, run_ui, logger):
        self._ui, self._log = run_ui, logger
        self._msg, self._quit, self._thread = None, threading.Event(), None

    def show(self, image):
        self._msg = _image_msg(image)
        if not self._ui.publish_overlay_image(self._msg) or self._thread is not None:
            return
        self._ui.show_overlay()
        self._thread = threading.Thread(target=self._resend, daemon=True)
        self._thread.start()

    def _resend(self):
        while not self._quit.wait(1.0):
            self._ui.publish_overlay_image(self._msg)

    def close(self):
        if self._thread is None:
            return
        self._quit.set()
        self._thread.join(2.0)
        self._ui.hide_overlay()


# A place_here plans again from the directions it already planned for a spot if the arm is within this of where they
# started (the joints the driver reports drift a few thousandths of a degree while it holds still)
MEMO_REUSE_DEG = 0.1


class _LevelMemo:
    """The level place's hand search for one spot from one arm position, as far as it got: `results`, forked.in_order's
    (ok, plan or Refused) for the first len(results) of `headings`, in order. A later search of the same spot, table
    height, directions and speed from the same joints (within MEMO_REUSE_DEG) takes them, and plans only the rest."""

    def __init__(self, spot, table_z, q0, up, headings, speed):
        self.spot, self.table_z = np.asarray(spot, dtype=float), float(table_z)
        self.q0, self.up = np.asarray(q0, dtype=float), up
        self.names, self.speed = [name for name, _ in headings], speed
        self.results = []

    def matches(self, spot, table_z, q, headings, speed):
        moved = float(np.degrees(np.max(np.abs(plan.wrap(np.asarray(q, dtype=float) - self.q0)))))
        return (
            np.allclose(self.spot, np.asarray(spot, dtype=float), rtol=0.0, atol=1e-9)
            and abs(self.table_z - float(table_z)) <= 1e-9
            and [name for name, _ in headings] == self.names
            and speed == self.speed
            and moved <= MEMO_REUSE_DEG
        )

    def results_then(self, sim_plan, workers, checkpoint):
        """The results so far, then the rest of the directions planned (forked.in_order), each kept as it comes.
        Only a plan or a refusal is kept: any other error ends the search where it is. Close it to end the workers."""
        yield from list(self.results)
        start, n = len(self.results), len(self.names)
        if start >= n:
            return
        with forked.in_order(lambda i: sim_plan(start + i), n - start, workers, checkpoint, plan.Refused) as rest:
            for ok, got in rest:
                if ok or isinstance(got, plan.Refused):
                    self.results.append((ok, got))
                yield ok, got


class _PanelContext:
    """The action's ctx, with every progress() also put on the user's UI panel in words
    (ui.progress_panel). Everything else is ctx's own. `panel` False (standalone: no orchestrator,
    so no session token) skips the panel altogether instead of a logged no-op on every call."""

    def __init__(self, ctx, action_id, panel=True):
        self._ctx, self._action_id, self._panel = ctx, action_id, panel
        self.bag = None  # the run's RunBag while it records: each phase goes in it too
        self.ui_run = None  # place_here: its RunUI, which shows each phase with Stop
        self.phase = None  # the last phase reported
        self.camera = None  # place_here: the scene camera's subscriptions, made once per action
        self.clear = False  # place_here: odom3d publishes table_clear, so the picture's table is from it first

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def update_user_panel(self, **kwargs):
        return self._ctx.update_user_panel(**kwargs) if self._panel else False

    def progress(self, phase, pct, message="", pausable=False):
        """No phase can be paused: a pause is only taken between motions, so one pressed during a carry or the
        lowering would do nothing until it ended."""
        self._ctx.progress(phase, pct, message, pausable)
        self.phase = phase
        if self.bag is not None:
            self.bag.event("phase", dict(phase=phase, pct=pct, message=message))
        if self.ui_run is not None:
            text, bar = ui.PHASES.get(phase, (message or phase, None))
            self.ui_run.moving(text, bar, phase)
        else:
            self.update_user_panel(panel_json=ui.progress_panel(self._action_id, phase, message))


class Capability(CapabilityEngine):
    ENGINE_ID = "place_container"  # a subclass that places something else is its own engine
    display_name = "Place container"
    # The UI offers this engine's actions when the user taps a table (perception's class name)
    perception_classes = ["table"]
    required_resources = ["arm", "gripper"]
    actions = [
        # The UI's tap on a table: pick a spot on the scene camera's view, then the place for real, back to the start
        Action("place_here", ui.PLACE_HERE),
        Action("place", "Place the container on the table", params_schema=PLACE),
        Action("mark", "Save the fingertip position as the spot", params_schema={"type": "object"}),
        Action("retreat", "Back the hand straight out", params_schema=EXECUTE),
        Action("reset", "Back to the start position", params_schema=RESET),
        # the UI's manual place (manual_place.py): "Path is clear?", table_get_ready, "drive it over the spot",
        # table_set_down
        Action("manual_place_on_table", "Manual Place"),
        Action("table_get_ready", "Hold the container out in front, over the table's height", params_schema=EXECUTE),
        Action("table_set_down", "From there, straight down until it stands, then let go", params_schema=EXECUTE),
    ]

    def __init__(self, **node_kwargs):
        super().__init__(self.ENGINE_ID, **node_kwargs)
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        if self.cfg["ui_line_up_style"] not in LINE_UP_STYLES:
            raise ValueError(f"ui_line_up_style {self.cfg['ui_line_up_style']!r}: one of {LINE_UP_STYLES}")
        self.cfg["gains"] = {
            "kq": [float(v) for v in self.cfg["impedance_kq"]],
            "zeta": float(self.cfg["impedance_zeta"]),
            "torque_limit": [float(v) for v in self.cfg["impedance_torque_limit"]],
        }
        self.state_dir = Path(self.cfg["state_dir"])
        self._mock_attempts = {}  # mock_fail_repeat's count, per cycle key, across separate goals (_mock_outcome)
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def execute(self, action_id, params, ctx):
        """Runs the action with the user's UI panel showing each phase; a failure is shown there too
        (with an OK button, waited for up to ui_error_wait_s) before the action ends with it.
        Standalone (no orchestrator, no session token) every panel call is a logged no-op.
        place_here is the UI's tap-to-place (_place_here)."""
        self._level_memo = None  # the level place's plans are kept within one action only (_place_level)
        if action_id == "place_here":
            try:
                return self._place_here(params, ctx)
            finally:
                self._map_view = None  # the map picker's last view, and the pictures in it
        if action_id == "manual_place_on_table":
            return self._manual_place(ctx)
        ctx = _PanelContext(ctx, action_id, panel=self.orchestrated)
        first = {"place": "plan", "reset": "reset", "retreat": "retreat"}
        first = first.get(action_id, action_id)
        while True:
            ctx.update_user_panel(panel_json=ui.progress_panel(action_id, first))
            try:
                with self._recording(action_id, params) as bag:
                    ctx.bag = bag
                    result = self._act(action_id, params, ctx)
                    if bag is not None:
                        bag.result = result  # into run.json when the bag closes
                break
            except Cancelled:
                raise
            except EngineError as e:
                self._show_error(ctx, action_id, ui.failure_message(action_id, str(e)))
                raise
            except Exception:  # a bug: still say so on the UI, then let the engine report it
                self._show_error(ctx, action_id, ui.bug_message(action_id))
                raise
        if bag is not None:
            self.get_logger().info(f"run recorded: {bag.run_dir} (bag + run.json)")
            result = {**result, "bag_path": str(bag.path), "recording_errors": list(bag.errors)}
        ctx.update_user_panel(panel_json=ui.done_panel(action_id, "Done"))
        return result

    # -- place_here: the UI's tap-to-place ---------------------------------------------------------

    def _place_here(self, params, ctx):
        """The spot picker (_pick_spot), then the place there for real under a progress panel with Stop, then
        a Done notice. A refusal before anything moved goes back to the picker with the reason; a failure after
        the arm moved ("STOPPED ...") is shown and ends the action; Stop shows what was left where. Goal params
        x, y, table_z (all three) skip the picker (driving it by CLI)."""
        pctx = _PanelContext(ctx, "place_here", panel=self.orchestrated)
        run_ui = RunUI(pctx, self._panel_title(), cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        pctx.ui_run = run_ui
        if not self.mock and not self.cfg["allow_execute"]:
            run_ui.refuse(ui.REFUSED_OFF_UI)
            raise EngineError("refused", ui.REFUSED_OFF, recoverable=True)
        given = {k: params[k] for k in ("x", "y", "table_z") if k in params}
        note = ""
        while True:
            choice = given or self._pick_spot(pctx, run_ui, note)
            try:
                if self.cfg.get("ui_line_up", False) and not self.mock and not given and choice:
                    # the tapped spot stays where it is on the table; the line-up says where it is after the drive.
                    # The plain ctx: its progress beat must not put up pctx's Stop-only panel over Place. Inside
                    # the try: a timeout or missing TF goes back to the picker with its reason, as any refusal
                    spot = self._table_line_up(ctx, run_ui, (choice["x"], choice["y"], choice["table_z"]))
                    if spot is not None:
                        choice = {**choice, "x": float(spot[0]), "y": float(spot[1])}
                result = run_ui.motion(
                    ui.MOVING,
                    lambda choice=choice: self._place_here_run(pctx, choice),
                    stopped_note=lambda: ui.stopped_note(pctx.phase),
                )
                break
            except Cancelled:
                raise
            except EngineError as e:
                if run_ui.user_stopped:  # motion() has shown "Stopped"
                    raise
                if e.recoverable and "STOPPED" not in str(e) and not given and run_ui.connected:
                    # refused before anything moved: back to the picker, with the reason
                    self.get_logger().warning(f"place_here: {e} -- back to the spot picker")
                    note = ui.retry_note(str(e))
                    continue
                run_ui.error(ui.failure_message("place_here", str(e)))
                raise
            except Exception:  # a bug: still say so on the UI, then let the engine report it
                if not run_ui.user_stopped:
                    run_ui.error(ui.bug_message("place_here"))
                raise
        run_ui.done(ui.placed_message(result.get("not_back"), result.get("not_home")), mock=self.mock)
        return result

    def _line_up_scope(self):
        """An ActionScope of the line-up's own: the engine's class and callback group, so its subscriptions and tf
        buffer are made and destroyed as safely as the action's, but closed as soon as the line-up ends (the
        caller's finally) instead of with the action: none of them runs while the arm plans and moves, and a retry
        opens no second set (as microwave's _floor_box_scope)."""
        from capability_engine.action_scope import ActionScope

        return ActionScope(self, self._group, default_callbacks=self._action_subscription_default_callbacks)

    def _table_line_up(self, ctx, ui, spot_arm=None):
        """The line-up guide before the place (ui_line_up): until the person presses Place or Place anyway. Returns the
        spot in arm_mount now (the place's, moved by the chair's drive) or None. Refused, nothing moved, if no one
        lines up within line_up_timeout_s."""
        from table_line_up import guide as line_up_guide
        from table_line_up import run as line_up_run

        c = self.cfg
        tolerance = line_up_guide.Tolerance(c["line_up_along_m"], c["line_up_across_m"], c["line_up_yaw_deg"])
        scope = self._line_up_scope()
        try:
            _, spot = line_up_run.run(
                self,
                ctx,
                ui,
                line_up_guide.PLACE,
                (c["scene_color_topic"], c["scene_depth_topic"], c["scene_info_topic"]),
                self.get_logger().info,
                spot_arm=spot_arm,
                timeout_s=c["line_up_timeout_s"],
                tolerance=tolerance,
                style=c["ui_line_up_style"],
                scope=scope,
            )
        except TimeoutError as error:
            raise EngineError("refused", f"{error} -- nothing moved", recoverable=True) from None
        finally:
            ui.hide_overlay()
            scope.close()  # the scene camera, odom3d's objects and TF off before the arm plans
        return spot

    def _place_here_run(self, pctx, choice):
        """The place itself (recorded): at `choice` (x, y, table_z), or {} for the marked spot."""
        with self._recording("place_here", choice) as bag:
            pctx.bag = bag
            result = self._act("place_here", dict(choice), pctx)
            if bag is not None:
                bag.result = result
        result = {**result, "spot": dict(choice) or "marked"}
        if bag is not None:
            self.get_logger().info(f"run recorded: {bag.run_dir} (bag + run.json)")
            result = {**result, "bag_path": str(bag.path), "recording_errors": list(bag.errors)}
        return result

    @contextlib.contextmanager
    def _looking(self, pctx, run_ui, message):
        """The panel while place_here looks at the table, the arm still: `message` alone for NO_STOP_S, then with Stop.
        It lasts at least that long, so what follows doesn't put its Stop under that tap either. Yields
        `say(message)`, which changes the message."""
        t0 = time.monotonic()
        lock, now = threading.Lock(), dict(text=message, stop=False)

        def with_stop():
            with lock:
                now["stop"] = True
                run_ui.moving(now["text"])

        def say(text):
            with lock:
                now["text"] = text
                (run_ui.moving if now["stop"] else run_ui.send)(text)

        run_ui.send(message)
        show_stop = threading.Timer(NO_STOP_S, with_stop)
        show_stop.daemon = True
        show_stop.start()

        try:
            yield say
            while run_ui.connected and time.monotonic() - t0 < NO_STOP_S:
                pctx.checkpoint()
                time.sleep(0.05)
        finally:
            show_stop.cancel()
            show_stop.join()
            run_ui.quiet()

    def _pick_spot(self, pctx, run_ui, note=""):
        """Ask the user where to put the container: the free spots on the scene camera's view of the table as
        tappable boxes, Place here (after a tap), Use marked spot (if a valid one is saved). Returns the place's
        params: {x, y, table_z} of the tapped spot, or {} for the marked spot. Without a UI (standalone): the
        marked spot (mock: the first free spot), else refused."""
        if self._map_name() and not self.mock:
            return self._pick_spot_map(pctx, run_ui, note)
        if self.cfg["picker_view"]:
            return self._pick_spot_view(pctx, run_ui, note)
        marked = self._marked_spot()
        look = True
        while True:
            if look:
                search, scene = self._find_spots(pctx, marked)
                objects = [] if search.problem else spots.ui_objects(search.spots, scene, self.cfg["spot_step"])
                shown = {o["instance_id"] for o in objects}
                by_id = {k: s for k, s in search.by_id().items() if k in shown}
                look = False
            tapped = {"id": None}

            def on_tap(instance_id, by_id=by_id, tapped=tapped):
                if instance_id in by_id:
                    tapped["id"] = instance_id
                    pctx.update_user_panel(selected_instance_id=instance_id)  # the highlight follows the tap

            if objects:
                buttons, message = [ui.PLACE], ui.pick_message(len(objects), note)
            else:
                buttons, message = [ui.LOOK], ui.no_spot_message(search.problem, marked is not None, note)
            buttons += [ui.MARKED] if marked is not None else []
            answer = run_ui.ask(message, buttons, objects=objects, on_tap=on_tap)
            note = ""
            if answer is None:
                if run_ui.connected:
                    raise EngineError("no_answer", "no spot was chosen on the UI in time", recoverable=True)
                if marked is not None:
                    return {}
                if self.mock and by_id:
                    s = next(iter(by_id.values()))
                    return dict(x=s["x"], y=s["y"], table_z=s["z"])
                raise EngineError(
                    "refused",
                    "place_here without the UI needs x, y and table_z, or a marked spot (run mark)",
                    recoverable=True,
                )
            if answer == ui.LOOK["button_id"]:
                look = True
            elif answer == ui.MARKED["button_id"]:
                return {}
            elif tapped["id"] is None:
                note = ui.TAP_FIRST
            else:
                spot = by_id[tapped["id"]]
                table_z, why = self._table_z(search, spot)
                if table_z is not None:
                    self.get_logger().info(
                        f"place_here: spot {spot['id']} x={spot['x']:.3f} y={spot['y']:.3f}, table z "
                        f"{table_z:.3f} (incl. +{self.cfg['table_z_bias']:.3f} bias), from the {search.source}"
                    )
                    return dict(x=spot["x"], y=spot["y"], table_z=table_z)
                note = ui.table_note(why)

    def _find_spots(self, pctx, marked):
        """(spots.Search, spots.Scene) of the scene camera's newest frame (mock: a made-up table). A Search
        with `problem` when there is nothing to offer: the camera isn't ready, no table, the camera's view of
        the table disagrees with the arm (tilted, or not at the marked height)."""
        if self.mock:
            scene = spots.synthetic_scene()
        else:
            if pctx.camera is None:
                pctx.camera = SceneCamera(
                    self,
                    rammp_arm.FRAME,
                    self.cfg["scene_depth_topic"],
                    self.cfg["scene_info_topic"],
                    self.cfg["detections_topic"],
                )
            try:
                scene = pctx.camera.grab(float(self.cfg["scene_wait_s"]), pctx.checkpoint)
            except NoTableMask as e:
                return spots.Search(problem=str(e)), None
            except RuntimeError as e:
                return spots.Search(problem=f"the scene camera isn't ready ({e})"), None
        search = spots.find_spots(
            scene,
            step=float(self.cfg["spot_step"]),
            edge_margin=float(self.cfg["spot_edge_margin"]),
            clearance=float(self.cfg["spot_clearance"]),
            footprint_r=plan.BOWL_RADIUS + plan.LIP_WIDTH,
            reach=tuple(float(v) for v in self.cfg["reach"]),
            table_z_range=tuple(float(v) for v in self.cfg["table_z_range"]),
            max_tilt_deg=float(self.cfg["max_table_tilt_deg"]),
            exclude=self._hand_exclusion(),
        )
        if not search.problem and marked is not None:
            # the camera against the arm: the table's height where the fingertips marked it
            off = float(spots.plane_z(search.plane, marked["x"], marked["y"])) - float(marked["table_z"])
            if abs(off) > float(self.cfg["table_check_tol"]):
                search.spots = []
                search.problem = (
                    f"the scene camera sees the table {abs(off) * 100:.0f} cm {'higher' if off > 0 else 'lower'} "
                    f"than the arm measured it at the marked spot, so the camera's calibration is off"
                )
        self.get_logger().info(
            f"place_here: {len(search.spots)} free spots from the {search.source or 'scene camera'} "
            f"{getattr(search, 'counts', '')}, table tilt "
            + ("?" if search.tilt_deg is None else f"{search.tilt_deg:.1f} deg")
            + (f"; {search.problem}" if search.problem else "")
        )
        return search, scene

    def _map_name(self):
        """The preplanned map's name ("": none)."""
        return str(self.cfg.get("place_map") or "")

    def _panel_title(self):
        """The title of place_here's panels."""
        return ui.title("place_here")

    def _spot_for_tap(self, pmap, view, box, event):
        """The map picker's spot for a tap: place_map.tapped's (map index, "") or (None, why for the user)."""
        return place_map.tapped(pmap, view, box, event)

    def _map_look(self):
        """The map picker's place_map.look arguments: what is held (`footprint_r`, m) and what table will do."""
        return dict(
            footprint_r=plan.BOWL_RADIUS + plan.LIP_WIDTH,
            table_bias=float(self.cfg["table_z_bias"]),
            edge_margin=float(self.cfg["spot_edge_margin"]),
            max_tilt_deg=float(self.cfg["place_map_max_tilt_deg"]),
            whole=True,
        )

    def _place_map(self):
        """The preplanned map (_map_name: a directory in place_container/maps/, or a path), loaded once."""
        name = self._map_name()
        path = Path(name) if "/" in name else self.state_dir / "maps" / name
        cached = getattr(self, "_map_cache", None)
        if cached is None or cached.path != str(path):
            self._map_cache = place_map.load(path)
            m = self._map_cache
            self.get_logger().info(
                f"place map {path}: {int(m.ok.sum())} of {len(m.x)} spots plan, table_z {m.table_z:.3f}, "
                f"step {m.step * 100:.0f} cm, start (deg) {np.round(np.degrees(m.q0), 1).tolist()}"
            )
        return self._map_cache

    def _pick_spot_map(self, pctx, run_ui, note=""):
        """The picker from the preplanned map (place_map.py): the scene camera's live image, refreshed place_map_hz
        times a second, with the table where the place is known to plan in full colour and the rest dimmed (what
        stands on the table is not checked: the user picks). The table is measured once, from place_map_frames frames
        together, and those spots are held while the user picks: only the image is live. A tap snaps to the nearest
        such spot and shows the container's outline there; Place here measures the table again and, if it hasn't moved,
        places there, its stored plan run as _stored_plan allows. A tap is refused, loudly, while the camera's table
        isn't the counter the map was planned for. Returns the place's params {x, y, table_z, hand} (or {} for Use
        marked spot)."""
        log = self.get_logger()
        try:
            pmap = self._place_map()
        except place_map.UNREADABLE as e:
            msg = f"the place map {self._map_name()!r} can't be read ({e}) -- nothing moved"
            run_ui.error(ui.failure_message("place_here", msg))
            raise EngineError("refused", msg, recoverable=True) from e
        off = pmap.start_off_deg(self.arm.raw_joints())
        log.info(
            f"place_here: map picker: the arm is {off:.2f} deg from the map's start: at Place here "
            + (
                "the stored plan runs as it is"
                if off <= float(self.cfg["place_map_plan_tol_deg"])
                else "a short line-up to the map's start, then the stored plan"
                if off <= float(self.cfg["place_map_lineup_deg"])
                else "the arm goes to the map's start first"
            )
        )
        marked = self._marked_spot()
        kw = self._map_look()
        radius = kw["footprint_r"]
        if getattr(pctx, "map_camera", None) is None:
            pctx.map_camera = SceneCamera(
                self,
                rammp_arm.FRAME,
                self.cfg["scene_depth_topic"],
                self.cfg["scene_info_topic"],
                "",
                self.cfg["scene_color_topic"],
            )
        camera = pctx.map_camera
        lock = threading.Lock()
        # view: the held measurement of the table (a problem in it: none yet, so it is measured again)
        st = dict(view=None, box=None, k=None, bad=None, problem=None)
        n_frames = max(1, int(self.cfg["place_map_frames"]))
        overlay = _Overlay(run_ui, log)
        quit_ = threading.Event()
        checking = threading.Event()  # Place here is measuring: the panel is its, not the live picture's

        def show():  # with the lock held
            v = st["view"]
            if v is None or st["box"] is None:
                return
            ring = (pmap.x[st["k"]], pmap.y[st["k"]]) if st["k"] is not None else st["bad"]
            overlay.show(place_map.render(pmap, v, st["box"], radius, ring=ring, ring_ok=st["k"] is not None))

        def take(view):  # a new measurement, held from now on; with the lock held
            st["view"], st["k"], st["bad"] = view, None, None
            self._map_view = view
            if view.plane is not None and (st["box"] is None or not view.problem):
                st["box"] = place_map.crop_box(pmap, view, radius)
            elif st["box"] is None:
                st["box"] = (0.0, 0.0, float(view.size[0]), float(view.size[1]))
            show()

        def trouble(problem):  # why nothing can be picked ("": something can); with the lock held
            changed = problem != st["problem"]
            st["problem"] = problem
            if changed and problem:
                log.info(f"place_here: map picker: {problem}")
            return changed

        def measure(wait, newer_than=None, checkpoint=lambda: None):  # the table, from the next n_frames frames
            scenes, t0 = [], time.monotonic()
            while len(scenes) < n_frames:  # each waited for up to `wait` s
                last = scenes[-1].stamp if scenes else newer_than
                scenes.append(camera.grab(wait, checkpoint, newer_than=last))
            t1 = time.monotonic()
            view = place_map.look(place_map.fused(scenes), pmap, **kw)
            view.ms = (time.monotonic() - t0) * 1000
            view.look_ms = (time.monotonic() - t1) * 1000
            return view

        def measured(view):
            return (
                f"table z {view.table_z if view.table_z is None else round(view.table_z, 3)}, "
                f"tilt {view.tilt_deg if view.tilt_deg is None else round(view.tilt_deg, 1)} deg, "
                f"{int(view.pick.sum())} of {int(pmap.ok.sum())} planned spots on the table ({n_frames} frames, "
                f"{view.ms:.0f} ms, {view.look_ms:.0f} ms of it finding them)"
                + (f"; {view.problem}" if view.problem else "")
            )

        def message():
            if st["problem"]:
                return ui.no_map_spot_message(st["problem"], marked is not None)
            return ui.MAP_TAPPED if st["k"] is not None else ui.MAP_PICK

        def going():  # stops the live picture's waits for frames when the picker ends
            if quit_.is_set():
                raise RuntimeError("the picker has ended")

        def tell():  # the panel, from the live picture
            if not quit_.is_set() and not checking.is_set():
                run_ui.select_object(None, message=message())

        def refresh():  # the live picture, until the picker ends
            last, period = None, 1.0 / max(float(self.cfg["place_map_hz"]), 0.1)
            seen = time.monotonic()  # the newest frame's arrival
            while not quit_.is_set():
                t0, changed = time.monotonic(), False
                if checking.is_set():  # the camera's frames are Place here's
                    quit_.wait(period)
                    seen = time.monotonic()
                    continue
                try:
                    with lock:
                        unmeasured = st["view"] is None or bool(st["view"].problem)
                    if unmeasured:  # no table to pick on yet: look again
                        view = measure(1.0, last, going)
                        last, seen = view.stamp, time.monotonic()
                        with lock:
                            if st["view"] is None or st["view"].problem:  # still: Place here measures too
                                take(view)
                            changed = trouble(st["view"].problem)
                        if not view.problem:
                            log.info(f"place_here: map picker: {measured(view)}")
                    else:  # the held spots on the newest picture
                        scene = camera.grab(1.0, going, newer_than=last)
                        last, seen = scene.stamp, time.monotonic()
                        with lock:
                            st["view"].rgb = scene.rgb
                            changed = trouble(st["view"].problem)
                            show()
                except RuntimeError as e:  # no newer frame in time: keep showing the last
                    if quit_.is_set():
                        return
                    log.warning(f"place_here: map picker: no new frame ({e})", throttle_duration_sec=5.0)
                    if time.monotonic() - seen > MAP_STALE_S:
                        with lock:  # nothing can be picked on a picture this old, until a frame comes
                            changed = trouble("the scene camera isn't ready (no new picture)")
                except Exception as e:  # the picture can't be made: nothing can be picked until the next action
                    log.error(f"place_here: map picker: the live picture stopped ({type(e).__name__}: {e})")
                    with lock:
                        trouble(f"the live picture stopped ({type(e).__name__}: {e})")
                    tell()
                    return
                if changed:
                    tell()
                quit_.wait(max(0.0, period - (time.monotonic() - t0)))

        t0 = time.monotonic()
        with self._looking(pctx, run_ui, ui.LOOKING_MAP):
            try:
                first = measure(float(self.cfg["scene_wait_s"]), checkpoint=pctx.checkpoint)
            except RuntimeError as e:
                with lock:
                    trouble(f"the scene camera isn't ready ({e})")
            else:
                with lock:
                    take(first)
                    trouble(first.problem)
                log.info(
                    f"place_here: map picker: first picture in {(time.monotonic() - t0) * 1000:.0f} ms: "
                    f"{measured(first)}"
                )
        thread = threading.Thread(target=refresh, daemon=True)
        thread.start()

        def on_image_tap(event):
            with lock:
                v, box = st["view"], st["box"]
                if v is None or v.plane is None or box is None:
                    return
                k, why = self._spot_for_tap(pmap, v, box, event)
                where = f"{event.get('stream_id')} at {event.get('tap_point')} of {event.get('image_size')}"
                if st["problem"]:  # nothing can be picked: the panel says why, not that the tap was off the table
                    log.info(f"place_here: tap on {where}: {st['problem']}")
                    text = message()
                elif k is None:
                    xy, _ = place_map.tap_xy(v, box, event)
                    st["k"], st["bad"] = None, xy
                    show()
                    log.info(f"place_here: tap on {where}: {why}")
                    text = ui.map_tap_refused(why)
                else:
                    st["k"], st["bad"] = k, None
                    show()
                    log.info(f"place_here: tap on {where} -> map spot x={pmap.x[k]:.3f} y={pmap.y[k]:.3f}")
                    text = ui.MAP_TAPPED
            run_ui.select_object(None, message=text)

        try:
            while True:
                buttons = [ui.PLACE] + ([ui.MARKED] if marked is not None else [])
                answer = run_ui.ask(f"{note}{message()}", buttons, on_image_tap=on_image_tap)
                note = ""
                if answer is None:
                    if run_ui.connected:
                        raise EngineError("no_answer", "no spot was chosen on the UI in time", recoverable=True)
                    if marked is not None:
                        return {}
                    raise EngineError(
                        "refused",
                        "place_here without the UI needs x, y and table_z, or a marked spot (run mark)",
                        recoverable=True,
                    )
                if answer == ui.MARKED["button_id"]:
                    return {}
                with lock:
                    k, v = st["k"], st["view"]
                if k is None:
                    note = ui.TAP_FIRST
                    continue
                checking.set()
                try:
                    with self._looking(pctx, run_ui, ui.MAP_CHECK):
                        # newer than the picture the user pressed on: the next frames, from now
                        now = measure(float(self.cfg["scene_wait_s"]), camera.newest_stamp(), pctx.checkpoint)
                except RuntimeError as e:
                    with lock:
                        trouble(f"the scene camera isn't ready ({e})")
                    continue
                finally:
                    checking.clear()
                why = place_map.moved(pmap, v, now, k)
                log.info(f"place_here: map picker: at Place here: {measured(now)}{'; ' + why if why else ''}")
                if why:  # what the user picked isn't there any more: the new measurement, to pick on again
                    with lock:
                        take(now)
                        trouble(now.problem)
                    note = "" if now.problem else ui.MAP_GONE
                    continue
                self._map_view = now  # what a nearby spot (place_mug) must be clear in: not what was there on opening
                log.info(
                    f"place_here: map spot x={pmap.x[k]:.3f} y={pmap.y[k]:.3f} (hand {pmap.hand[k]}), table z "
                    f"{pmap.table_z:.3f} as planned (the camera's {now.table_z:.3f} + "
                    f"{self.cfg['table_z_bias']:.3f} bias)"
                )
                return dict(
                    x=float(pmap.x[k]),
                    y=float(pmap.y[k]),
                    table_z=pmap.table_z,
                    hand=str(pmap.hand[k]),
                    map_spot=int(k),
                    map_route=pmap.route(k),
                )
        finally:
            quit_.set()
            thread.join(2.0)
            overlay.close()

    def _pick_spot_view(self, pctx, run_ui, note=""):
        """The picker as a picture (table_view.py) on the UI's overlay feed: the table, where the container fits
        (green), its outline at the free spot with the most room. A tap on the picture (or on the scene camera's
        image, if the user switched the overlay to it) moves the outline to where it was tapped, if the container
        fits there (table_view.tapped); a tap where it doesn't says so and leaves the outline. Place here places
        at the outline; Look again looks again; Use marked spot (if a valid one is saved). Returns the place's
        params, as _pick_spot does. Standalone: the marked spot (mock: the spot shown), else refused."""
        marked = self._marked_spot()
        overlay = _Overlay(run_ui, self.get_logger())
        try:
            while True:
                with self._looking(pctx, run_ui, ui.LOOKING) as say:  # a look can take seconds (SAM3)
                    view = self._look(pctx, marked, say)
                spot = None if view.problem else view.spot
                radius = plan.BOWL_RADIUS + plan.LIP_WIDTH
                if view.image is not None:
                    overlay.show(table_view.with_ring(view, spot["x"], spot["y"], radius) if spot else view.image)
                if spot:
                    buttons, message = [ui.PLACE, ui.LOOK], ui.view_message(note)
                else:
                    buttons, message = [ui.LOOK], ui.no_spot_message(view.problem, marked is not None, note)
                buttons += [ui.MARKED] if marked is not None else []
                chosen = {"spot": spot, "how": "the free spot with the most room"}

                def on_image_tap(event, view=view, chosen=chosen, radius=radius):
                    tapped, why = table_view.tapped(view, event)
                    where = f"{event.get('stream_id')} at {event.get('tap_point')} of {event.get('image_size')}"
                    if tapped is None:
                        self.get_logger().info(f"place_here: tap on {where}: {why}")
                        run_ui.select_object(None, message=ui.tap_refused_message(why))
                        return
                    self.get_logger().info(
                        f"place_here: tap on {where} -> spot x={tapped['x']:.3f} y={tapped['y']:.3f}"
                    )
                    chosen["spot"], chosen["how"] = tapped, "where the user tapped"
                    overlay.show(table_view.with_ring(view, tapped["x"], tapped["y"], radius))
                    run_ui.select_object(None, message=ui.VIEW_TAPPED)

                # taps only with a spot on offer: no green to tap otherwise, or the look's checks (the camera against
                # the arm) refused it
                answer = run_ui.ask(message, buttons, on_image_tap=on_image_tap if spot else None)
                spot = chosen["spot"]
                note = ""
                if answer is None:
                    if run_ui.connected:
                        raise EngineError("no_answer", "no spot was chosen on the UI in time", recoverable=True)
                    if marked is not None:
                        return {}
                    if self.mock and spot:
                        return dict(x=spot["x"], y=spot["y"], table_z=spot["z"])
                    raise EngineError(
                        "refused",
                        "place_here without the UI needs x, y and table_z, or a marked spot (run mark)",
                        recoverable=True,
                    )
                if answer == ui.MARKED["button_id"]:
                    return {}
                if answer == ui.PLACE["button_id"] and spot:
                    table_z = spot["z"] + float(self.cfg["table_z_bias"])
                    self.get_logger().info(
                        f"place_here: spot x={spot['x']:.3f} y={spot['y']:.3f} ({chosen['how']}), table z "
                        f"{table_z:.3f} (incl. +{self.cfg['table_z_bias']:.3f} bias), from the table ({view.source}) "
                        f"over {view.frames} frames"
                    )
                    return dict(x=spot["x"], y=spot["y"], table_z=table_z)
        finally:
            overlay.close()

    def _look(self, pctx, marked, say=lambda text: None):
        """table_view.fuse of `view_frames` scene-camera frames (mock: the made-up table), `frames` set; `problem`
        (and no `image`) when the camera can't give them. The table's masks are odom3d's table_clear
        (table_clear_topic, when something publishes it); when that gives no spot, whatever the reason (odom3d
        may have stopped), the segmenter's; when that gives none either, SAM3's (table_sam3_prompt), after
        `say`ing so to the user."""
        if self.mock:
            view = self._fuse([spots.synthetic_scene()])
        else:
            if pctx.camera is None:
                clear_topic = self.cfg["table_clear_topic"]
                # an odom3d from before table_clear: no wait for a topic nobody publishes
                pctx.clear = bool(clear_topic) and self.count_publishers(clear_topic) > 0
                pctx.camera = SceneCamera(
                    self,
                    rammp_arm.FRAME,
                    self.cfg["scene_depth_topic"],
                    self.cfg["scene_info_topic"],
                    self.cfg["detections_topic"],
                    self.cfg["scene_color_topic"],
                    clear_topic if pctx.clear else "",
                )
            view = self._look_with(pctx, None, clear=True) if pctx.clear else None
            if view is None or view.spot is None:
                if view is not None:
                    self.get_logger().info(f"place_here: no spot from odom3d's table_clear ({view.problem})")
                view = self._look_with(pctx, None)
            if view.spot is None and view.mask_problem and self.cfg["table_sam3_prompt"]:
                self.get_logger().info(f"place_here: no spot from the segmenter's table ({view.problem}); asking SAM3")
                say(ui.LOOKING_HARDER)
                if getattr(pctx, "sam3", None) is None:
                    pctx.sam3 = Sam3(
                        self,
                        self.cfg["sam3_service"],
                        self.cfg["table_sam3_prompt"],
                        float(self.cfg["sam3_score_min"]),
                        self.cfg["scene_color_topic"],
                    )
                view = self._look_with(pctx, pctx.sam3)
        if not view.problem and marked is not None:
            # the camera against the arm: the table's height where the fingertips marked it
            off = float(spots.plane_z(view.plane, marked["x"], marked["y"])) - float(marked["table_z"])
            if abs(off) > float(self.cfg["table_check_tol"]):
                view.spot = None
                view.problem = (
                    f"the scene camera sees the table {abs(off) * 100:.0f} cm {'higher' if off > 0 else 'lower'} "
                    f"than the arm measured it at the marked spot, so the camera's calibration is off"
                )
        self.get_logger().info(
            f"place_here: the table ({view.source}) over {view.frames} frames, tilt "
            + ("?" if view.tilt_deg is None else f"{view.tilt_deg:.1f} deg")
            + (f", spot x={view.spot['x']:.3f} y={view.spot['y']:.3f}" if view.spot else "")
            + (f"; {view.problem}" if view.problem else "")
        )
        return view

    def _look_with(self, pctx, sam3, clear=False):
        """The view from `view_frames` new frames, the table's masks odom3d's table_clear (`clear`), the
        segmenter's (sam3 None) or SAM3's. `mask_problem`: no spot for a reason a better table mask could fix
        (not the camera being down)."""
        source = "odom3d's table_clear" if clear else "segmenter" if sam3 is None else f"SAM3 {sam3.prompt!r}"
        scenes, last = [], None
        try:
            for _ in range(int(self.cfg["view_frames"])):
                scene = pctx.camera.grab(
                    float(self.cfg["scene_wait_s"]), pctx.checkpoint, newer_than=last, sam3=sam3, clear=clear
                )
                scenes.append(scene)
                last = scene.stamp
        except NoTableMask as e:
            problem, mask_problem = str(e), True
        except RuntimeError as e:
            problem, mask_problem = f"the scene camera isn't ready ({e})", False
        else:
            away = self.cfg.get("place_away_from") or ""
            avoid = pctx.camera.object_points(away) if away and not self._preferred_spot() else None
            if away and not self._preferred_spot():
                gap_cm = float(self.cfg.get("place_away_gap", 0.15)) * 100
                self.get_logger().info(
                    f"place_here: {away}: "
                    + (
                        f"{len(avoid)} points, the spots {gap_cm:.0f} cm from it first"
                        if avoid is not None
                        else "not seen: the spots nearest the arm first"
                    )
                )
            view = self._fuse(scenes, avoid)
            view.source = source
            return view
        return SimpleNamespace(
            problem=problem, image=None, spot=None, frames=0, tilt_deg=None, source=source, mask_problem=mask_problem
        )

    def _can_place(self, xs, ys, zs):
        """For each table point: (does the place plan there from the arm's current pose, why not), or None if
        reach_filter_budget_s ran out before it (the dry run of _place, cuRobo off: fast). The picker's reach filter."""
        model = plan.Model(self.cfg["tip_past_tool"], self.cfg["pitch_deg"])
        quiet = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        saved = self.cfg["curobo_check"]
        self.cfg["curobo_check"] = False
        greedy = bool(self.cfg.get("reach_filter_greedy"))
        budget = float(self.cfg.get("reach_filter_greedy_s" if greedy else "reach_filter_budget_s", 25.0))
        out, t0 = [], time.monotonic()
        try:
            for x, y, z in zip(xs, ys, zs, strict=False):
                if time.monotonic() - t0 > budget or (greedy and any(a and a[0] for a in out)):
                    out.append(None)
                    continue
                spot = dict(x=float(x), y=float(y), table_z=float(z) + float(self.cfg["table_z_bias"]))
                t1 = time.monotonic()
                try:
                    self._place(model, {**spot, "allow_empty_gripper": True}, False, quiet, lambda text: None)
                    out.append((True, ""))
                except plan.Refused as e:
                    out.append((False, str(e)))
                ok, why = out[-1]
                self.get_logger().info(
                    f"place_here: reach filter: x={x:.3f} y={y:.3f}: {'plans' if ok else 'refused'} "
                    f"({time.monotonic() - t1:.1f} s){'' if ok else ' -- ' + why[:220]}"
                )
        finally:
            self.cfg["curobo_check"] = saved
        n_ok = sum(1 for a in out if a and a[0])
        n_done = sum(1 for a in out if a is not None)
        first = (
            "nearest the preferred spot"
            if self._preferred_spot()
            else f"away from the {self.cfg['place_away_from']}, nearest the arm"
            if self.cfg.get("place_away_from")
            else "nearest the arm"
        )
        mode = f" (greedy: {first} first, stop at the first that plans)" if greedy else ""
        self.get_logger().info(
            f"place_here: reach filter{mode}: "
            f"{n_ok} of {n_done} checked spots plan ({len(out) - n_done} not checked"
            + (")" if greedy and n_ok else f" in the {budget:.0f} s budget)")
            + f", {time.monotonic() - t0:.1f} s"
        )
        return out

    def _preferred_spot(self):
        p = [float(v) for v in (self.cfg.get("preferred_spot") or [])]
        return (p[0], p[1]) if len(p) == 2 and (p[0], p[1]) != (0.0, 0.0) else None

    def _fuse(self, scenes, avoid=None):
        feasible = self._can_place if self.cfg.get("reach_filter") and not self.mock else None
        greedy = bool(self.cfg.get("reach_filter_greedy"))
        view = table_view.fuse(
            scenes,
            feasible=feasible,
            feasible_greedy=greedy,
            feasible_prefer=self._preferred_spot(),
            feasible_avoid=avoid,
            feasible_avoid_gap=float(self.cfg.get("place_away_gap", 0.15)),
            feasible_radius=0.015 if greedy else 0.08,
            footprint_r=plan.BOWL_RADIUS + plan.LIP_WIDTH,
            edge_margin=float(self.cfg["spot_edge_margin"]),
            clearance=float(self.cfg["spot_clearance"]),
            reach=tuple(float(v) for v in self.cfg["reach"]),
            max_tilt_deg=float(self.cfg["max_table_tilt_deg"]),
            exclude=self._hand_exclusion(),
        )
        view.frames, view.source, view.mask_problem = len(scenes), "segmenter", bool(view.problem)
        return view

    def _hand_exclusion(self):
        """[(x, y, r)]: the hand and the container it holds, which the scene camera may see over the table, are
        not obstacles. None in mock or without the arm's state."""
        if self.mock:
            return ()
        try:
            x, y = (float(v) for v in self.arm.get_state()["ee_pos"][:2])
        except Exception as e:  # no state: nothing left out (more conservative)
            self.get_logger().warning(f"place_here: no hand position to leave out of the obstacles ({e})")
            return ()
        return ((x, y, plan.BOWL_RADIUS + plan.LIP_WIDTH + 0.06),)

    def _table_z(self, search, spot):
        """(table_z for the place at `spot`, "") or (None, why): a plane fitted to the table's depth around the
        spot, raised by table_z_bias (erring high is safe: the descent stops on contact)."""
        try:
            z = spots.local_table_z(search.inliers, spot["x"], spot["y"])
        except ValueError as e:
            return None, str(e)
        if abs(z - spot["z"]) > 0.02:
            return None, f"the table there is {abs(z - spot['z']) * 100:.0f} cm off the table's plane"
        return z + float(self.cfg["table_z_bias"]), ""

    def _marked_spot(self):
        """The saved spot.json if it can be used (saved after state_valid_after, younger than
        max_spot_age_min), else None. Never raises: it only decides whether Use marked spot is offered."""
        try:
            spot = self._load("spot.json", "no marked spot")
        except (plan.Refused, OSError, ValueError):
            return None
        if (time.time() - float(spot.get("time", 0.0))) / 60 > float(self.cfg["max_spot_age_min"]):
            return None
        return spot

    def _recording(self, action_id, params):
        """The run's RunBag (a context manager), or a no-op one with record_bag off. A recording
        that can't start refuses the action before anything moves."""
        if not self.cfg["record_bag"]:
            return contextlib.nullcontext(None)
        from .bag import RecordingError, RunBag  # lazy: the planning tests need no rosbag2

        camera = tuple(self.cfg["bag_camera_topics"]) if self.cfg["bag_camera"] else ()
        try:
            return RunBag(
                self,
                self.state_dir,
                action_id,
                params,
                {k: v for k, v in self.cfg.items() if k != "gains"},
                camera,
                frame_hz=float(self.cfg["bag_frame_hz"]),
                state_hz=float(self.cfg["bag_state_hz"]),
            )
        except RecordingError as e:
            why = f"{e}. Next: check the disk and state_dir, or run with record_bag:=false"
            raise EngineError("recording", why, recoverable=True) from e

    def _show_error(self, ctx, action_id, message):
        """The failure on the user's panel with an OK button, waited for (see _wait_for_button) so it
        is read before the action ends and the panel closes."""
        self._wait_for_button(ctx, ui.error_panel(action_id, message), ui.OK)

    def _wait_for_button(self, ctx, panel, button_id):
        """`panel` on the UI until its `button_id` is tapped (True), or ui_error_wait_s passes or the
        action is cancelled (False). Pushed again only once the UI's goal for it has ended (the bridge
        dropped or aborted it): re-sending an open panel every second made it flash (microwave, 11-12).
        False at once if the panel can't be shown (standalone, no bridge)."""
        if not ctx.update_user_panel(panel_json=panel):
            return False
        deadline = time.monotonic() + float(self.cfg["ui_error_wait_s"])
        refresh = time.monotonic() + 1.0
        while time.monotonic() < deadline and not ctx.cancelled():
            if ui.is_button(ctx.poll_ui_event(), button_id):
                return True
            if time.monotonic() >= refresh:
                if not _panel_open(ctx):
                    ctx.update_user_panel(panel_json=panel)
                refresh = time.monotonic() + 1.0
            time.sleep(0.1)
        return False

    def _mock_outcome(self, action_id):
        """mock_fail_repeat's own cycle (box_opening/microwave's convention): this cycle's next
        MOCK_FAILURE_CYCLE entry (phase, message), each taken `mock_fail_repeat` attempts in a row before
        the next one takes its turn; once every entry has had its turn, None forever after (the mock always
        succeeds, as it did before this parameter existed). 0 (or an empty cycle) means always None."""
        repeat = int(self.cfg["mock_fail_repeat"])
        cycle = MOCK_FAILURE_CYCLE.get(action_id, ())
        if repeat <= 0 or not cycle:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        return cycle[index] if index < len(cycle) else None

    def _mock(self, action_id, params, ctx):
        """No hardware: place walks through its phases on the panel (ui.MOCK_PHASE_S each), so the UI can
        be tried in a sim. `mock_fail` (a phase; the goal's, else the node parameter) ends it there with a
        refusal, same as before mock_fail_repeat existed -- it wins over the cycle below. Otherwise
        mock_fail_repeat cycles through MOCK_FAILURE_CYCLE["place"] (place and place_here share it): a
        `phase` entry fires once the loop reaches it (so progress up to there looks like a real run that
        far along); a `None` entry fires before the loop at all (a pre-motion gate, e.g. the gripper/ready
        checks the real _place() runs before any phase). mark/retreat/reset have no phases, so neither
        mock_fail nor the cycle ever fires for them -- they always succeed here, as before."""
        fail = params.get("mock_fail") or self.cfg["mock_fail"]
        phases = ui.MOCK_PHASES if action_id in ("place", "place_here") else ()
        outcome = self._mock_outcome("place") if phases and not fail else None
        if outcome is not None and outcome[0] is None:
            raise EngineError("refused", outcome[1], recoverable=True)
        for phase in phases:
            ctx.checkpoint()
            ctx.progress(phase, 0.0)
            if phase == fail:
                raise EngineError(
                    "refused",
                    f"mock: a failure at '{phase}', as asked (mock_fail). Next: run again without mock_fail",
                    recoverable=True,
                )
            if outcome is not None and phase == outcome[0]:
                raise EngineError("refused", outcome[1], recoverable=True)
            time.sleep(ui.MOCK_PHASE_S)
        return {"executed": False, "mock": True}

    def _act(self, action_id, params, ctx):
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            return self._mock(action_id, params, ctx)
        log = self.get_logger().info
        try:
            model = plan.Model(self.cfg["tip_past_tool"], self.cfg["pitch_deg"])
            if action_id == "mark":
                return self._mark(model, log)
            if action_id == "place_here":
                # The UI's tap: for real, at the chosen spot (x, y, table_z; none = the marked spot), back to the start
                if not self.cfg["allow_execute"]:
                    raise plan.Refused(
                        "placing is switched off on this robot (allow_execute is false). Next: start "
                        "place_container with allow_execute:=true, with someone at the e-stop"
                    )
                result = self._place(model, params, True, ctx, log)
                # legacy: the separate reset brings it back (the level carry has no blended return)
                if self.cfg["return_mode"] != "blended" or self.cfg["carry_targets"] == "level":
                    ctx.progress("reset", 0.0)
                    try:
                        self._reset(model, {"execute": True, "empty": True}, True, log)
                    except plan.Refused as e:
                        if "STOPPED" in str(e):  # the reset moved and was stopped (e-stop, an aborted goal): a failure
                            raise
                        # refused before it moved: the container is down, say so, don't go back to the picker
                        self.get_logger().warning(f"place_here: placed, but not back at the start: {e}")
                        result = {**result, "not_back": str(e)}
                if "not_back" not in result:
                    ctx.progress("home", 0.0)
                    result = {**result, **self._home(log)}
                return result
            if action_id == "table_get_ready":
                return {**manual_place.get_ready(self.arm, model, self.cfg, execute, ctx, log), "note": note}
            if action_id == "table_set_down":
                retract_m = self.cfg.get("manual_retract_m", 0.0)
                odom = self._odom_watcher() if execute and float(retract_m or 0.0) > 0.0 else None
                ui_run = getattr(ctx, "ui_run", None)
                say = ui_run.moving if ui_run is not None else None
                return {
                    **manual_place.set_down(self.arm, model, self.cfg, execute, ctx, log, odom=odom, say=say),
                    "note": note,
                }
            if action_id == "place":
                return {**self._place(model, params, execute, ctx, log), "note": note}
            if action_id == "retreat":
                return {**self._retreat(model, execute, log), "note": note}
            return {**self._reset(model, params, execute, log), "note": note}
        except plan.Refused as e:
            raise EngineError("refused", str(e), recoverable=True) from e
        except ArmError as e:  # the driver or its state, outside this capability (Cancelled is not one)
            # (the engine logs every EngineError's message as an error: /rosout, and a run's bag)
            why = plan.explain_failure(f"{type(e).__name__}: {e}", [action_id])
            raise EngineError(type(e).__name__, why, recoverable=True) from e

    def availability(self, instance_id, world_state):
        """The UI is offered only place_here (one tap, no params). place / mark / retreat / reset stay
        callable directly: from the UI, with no params, they would only dry-run (microwave's UI actions
        do the same, feature/14-microwave-close)."""
        offered = ("place_here", "manual_place_on_table")
        return [a for a in super().availability(instance_id, world_state) if a.action_id in offered]

    # -- Manual Place on Table (manual_place.py) -----------------------------------------------------

    def _manual_place(self, ctx):
        """The UI's manual place: "Path is clear?", table_get_ready (the container out in front), "drive it over the
        spot, then tap Place", table_set_down (down until it stands, let go, home once the driver backs out). Each
        question has Stop; with no touchscreen it refuses before anything moves."""
        pctx = _PanelContext(ctx, "manual_place_on_table", panel=self.orchestrated)
        title = MANUAL_TITLE
        run_ui = RunUI(pctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        pctx.ui_run = run_ui
        if not self.mock and not self.cfg["allow_execute"]:
            run_ui.refuse(ui.REFUSED_OFF_UI)
            raise EngineError("refused", ui.REFUSED_OFF, recoverable=True)
        self._manual_ask(run_ui, pctx, MANUAL_ASK_CLEAR, MANUAL_CLEAR, "Nothing moved.")
        self._manual_step(run_ui, pctx, "table_get_ready", MANUAL_MOVING_READY)
        try:
            self._manual_ask(run_ui, pctx, MANUAL_ASK_DRIVE, MANUAL_PLACE_NOW, MANUAL_OUT_FRONT)
        except Cancelled:
            if run_ui.user_stopped:
                run_ui.notice(f"Stopped. {MANUAL_OUT_FRONT}", title=f"{title}: stopped", style="warning")
            raise
        result = self._manual_step(run_ui, pctx, "table_set_down", MANUAL_MOVING_DOWN)
        run_ui.done(MANUAL_DONE_HOME if result.get("retracted") else MANUAL_DONE, mock=bool(result.get("mock")))
        return result

    def _manual_step(self, run_ui, pctx, action_id, moving):
        """One manual step under the Stop panel; a refusal (nothing moved) or a failure shown with Done."""
        try:
            return run_ui.motion(moving, lambda: self._act(action_id, {"execute": True}, pctx))
        except EngineError as e:
            if run_ui.user_stopped or pctx.cancelled():
                raise
            run_ui.error(ui.failure_message("place", str(e)))
            raise
        except Cancelled:
            raise
        except Exception:
            if not run_ui.user_stopped:
                run_ui.error(ui.bug_message("place"))
            raise

    def _manual_ask(self, run_ui, pctx, message, button, left):
        """`message` with `button` and Stop until `button` is tapped; no UI or no tap in MANUAL_ASK_S fails it."""
        from capability_ui import STOP

        if not run_ui.send(message, [button, STOP]):
            raise EngineError("no_ui", f"Manual Place needs the touchscreen. {left}", recoverable=True)
        start = time.monotonic()
        while time.monotonic() - start < MANUAL_ASK_S:
            pctx.progress("wait", 0.0, f"waiting for {button['label']} on the UI")
            if run_ui._wait({button["button_id"]}, 20.0) == button["button_id"]:
                return
        run_ui.error(f"No {button['label']} tap in {MANUAL_ASK_S / 60:.0f} minutes. {left}")
        raise EngineError("no_answer", f"no {button['label']} within {MANUAL_ASK_S:.0f} s. {left}", recoverable=True)

    def _odom_watcher(self):
        """Read-only action subscription on /base/odom: () -> (x, y, yaw, received monotonic s) or None."""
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

    # -- actions -------------------------------------------------------------------------------

    def _mark(self, model, log):
        tip = model.fk(self._joints(), "tip")[:3, 3]
        spot = dict(x=float(tip[0]), y=float(tip[1]), table_z=float(tip[2]), time=time.time(), source="mark")
        self._save("spot.json", spot)
        log(
            f"fingertip at x={tip[0]:.3f} y={tip[1]:.3f} z={tip[2]:.3f} m, "
            f"{np.hypot(*tip[:2]):.2f} m from the base axis"
        )
        return {"spot": [spot["x"], spot["y"]], "table_z": spot["table_z"]}

    def _place(self, model, params, execute, ctx, log):
        spot, table_z = self._spot(params, log)
        # the hand direction that planned there before (the place map's): tried first (_hand_headings)
        self._hand_first = str(params.get("hand") or "")
        # the place map's spot (place_here's map picker): its stored plan runs as it is (_place_level)
        self._map_spot = int(params["map_spot"]) if params.get("map_spot") is not None else None
        try:
            self._map_route = tuple(
                (float(x), float(y), float(z), float(t)) for x, y, z, t in params.get("map_route") or ()
            )
        except (TypeError, ValueError) as e:
            raise EngineError("bad_params", f"map_route: a list of [x, y, z, turn] numbers ({e})") from e
        q_now = self._joints()
        self._check_tool_frame(model, q_now, log)
        gripper = float(self.arm.gripper_state().position)
        if gripper < 0.05 and not params.get("allow_empty_gripper", False):
            raise plan.Refused(
                f"the gripper is at {gripper:.2f} (0 = open; under 0.05 holds nothing): "
                "it isn't holding the container. "
                "Close it on the lip, or set allow_empty_gripper for an empty test run"
            )
        plan.check_lowering(self.cfg["lower_speed"], self.cfg["vz_stop"], rammp_arm.CART_SPEED)
        r = float(np.hypot(*spot))
        lo, hi = self.cfg["reach"]
        if not lo <= r <= hi:
            log(
                f"NOTE: the spot is {r:.2f} m from the arm's base axis, outside the reach param {lo:.2f}-{hi:.2f} m "
                "(measured without the chair volumes); the plan decides"
            )
        if self.cfg["blend"] and self.cfg["carry_targets"] == "level":
            if self._map_spot is not None and self._map_name():
                self._go_to_map_start(model, table_z, execute, ctx, log)
                q_now = self._joints()
            return self._place_level(model, spot, table_z, q_now, execute, ctx, log)
        moves, descent, info = plan.plan_place(
            model,
            q_now,
            spot,
            table_z,
            max_adjust=self.cfg["max_adjust_deg"],
            allow_reconfigure=self.cfg["allow_reconfigure"],
            reach=(lo, hi),
            lower_from=self.cfg["lower_from"],
            log=log,
        )
        if info["reconfigure"]:
            log(
                "NOTE: the transit changes the arm's posture (cuRobo, joint space): a bigger move, the container's "
                "tilt is checked only along a straight joint path -- watch it"
            )
        steps = self._describe(model, moves, descent, table_z, log)
        log(
            f"adjust turns the hand {info['adjust_deg']:.1f} deg. cuRobo avoids the chair's collision volumes; the "
            "table and what is on it are NOT in its world -- keep the way to the spot clear"
        )
        # With joint targets the approach (3b) runs on move_joints after the carrying motion, not
        # through cuRobo: it must be the straight line it was planned as.
        carry, approach = plan.split_carry(moves)
        on_line = bool(approach) and self.cfg["blend"] and self.cfg["carry_targets"] == "joints"
        if on_line:
            problems = plan.check_approach(model, carry[-1][1], approach)
            if problems:
                raise plan.Refused("the approach down to the slow line is not straight: " + "; ".join(problems))
        # Before anything moves (no pause at the top): the ends of the approach, the line down and the
        # retreat against the chair's volumes, on the planned line (the one from where the arm ends is
        # the same line down, a few mm apart at most).
        self._check_contact_zone(model, descent, table_z, log, q_approach=carry[-1][1] if on_line else None)
        if not execute:
            if self.cfg["blend"] and self.cfg["curobo_check"]:
                if self.cfg["carry_targets"] == "joints":
                    self._check_carry_joints(carry if on_line else moves, log)
                else:
                    self._check_carry(info["waypoints"], log)
            if on_line:
                log(f"approach: {self._approach_text(model, carry[-1][1], approach)}")
            log("DRY RUN -- all checks passed, nothing commanded")
            return {"executed": False, "plan": steps}

        self._ready()
        self._save("start.json", dict(q=[float(v) for v in q_now], time=time.time()))
        if self.cfg["blend"] and self.cfg["carry_targets"] == "joints":
            self._carry_joints(model, carry if on_line else moves, table_z, ctx, log)
            if on_line:
                self._approach(model, carry[-1][1], approach, log)
        elif self.cfg["blend"]:
            self._carry(info["waypoints"], table_z, ctx, log)
        else:
            self._carry_separately(model, moves, ctx, log)
        return self._lower_and_let_go(model, spot, table_z, q_now, descent, info, ctx, log)

    def _lower_and_let_go(self, model, spot, table_z, q_now, descent, info, ctx, log, up_tool=None):
        """After the carrying motion (and the approach): the container's level checked above the spot,
        the line down (again from where the arm IS when it ended elsewhere), then lower.py's impedance
        lowering, letting go and backing out (or the blended return)."""
        q_top = self._joints()
        if up_tool is not None:  # the level place: off how the START held it
            tilt = level_path.tilt_from(model.fk(q_top)[:3, :3], up_tool)
            if tilt > level_path.MAX_TILT_DEG:
                raise plan.Refused(
                    f"STOPPED above the spot: the container is {tilt:.1f} deg from how the start held it "
                    f"(max {level_path.MAX_TILT_DEG:g}) -- nothing let go"
                )
        elif model.tilt(q_top) > 1.0:
            raise plan.Refused(
                f"STOPPED above the spot: the container is {model.tilt(q_top):.1f} deg off level after the carrying "
                "motion (max 1.0); "
                "nothing let go. Next: reset, then run again with adjust_mode:=joints or blend:=false"
            )
        # The arm ended on the planned joints (a joint-target carry does): the planned line down starts
        # here, use it -- planning it again (~60 IK solves) held the arm still above the spot. Otherwise
        # (pose targets: cuRobo chose the joints) the line again, from where the arm IS, or a line planned
        # from other joints would start with a jump between the two postures.
        off_deg = float(np.max(np.abs(plan.wrap_deg(q_top - np.asarray(descent[1][0])))))
        if off_deg > REPLAN_DEG and up_tool is not None:  # the level line was searched clear: not replanned blind
            raise plan.Refused(
                f"STOPPED above the spot: the arm ended {off_deg:.1f} deg from the planned line's start -- "
                "nothing let go"
            )
        if off_deg > REPLAN_DEG:
            log(f"the arm ended {off_deg:.1f} deg from the planned joints: the line down planned again from there")
            descent = plan.plan_descent(model, q_top, info["floor_z"], log=log)
        if not plan.reaches(descent, table_z):
            raise plan.Refused(
                f"STOPPED above the spot: {plan.reach_refusal(descent, table_z, spot)} in the posture cuRobo "
                "chose -- nothing let go"
            )

        rec, cfg = lower.Recorder(), {**self.cfg, "table_z": table_z, "bowl_depth": plan.BOWL_DEPTH}
        try:
            ctx.progress("lower", 0.0)
            hold_q = self._lower(model, descent, cfg, rec, log)
            ctx.progress("open", 0.0)
            lower.let_go(self.arm, rec, log)
            drop = self.cfg["release_drop"]
            if up_tool is not None:  # the level place: no sink, no pause, the scripted back-out
                ctx.progress("retreat", 0.0)
                lower.exit_impedance(self.arm, log)
                q = np.asarray(self.arm.raw_joints(), dtype=float)
                back, _ = self._plan_back_out(model, q, table_z)
                log(
                    f"-> back-out: {self.cfg['back_out_back_m'] * 100:.0f} cm back, then "
                    f"{self.cfg['back_out_up_m'] * 100:.0f} cm up (position control, {back[0][-1]:.1f} s)"
                )
                res = self.arm.execute_joint_trajectory(
                    rammp_arm.JOINTS, list(zip(*back, strict=True)), path_tolerance=rammp_arm.PATH_TOL_RAD
                )
                if res.error_code != SUCCESSFUL:
                    raise plan.Refused(
                        "STOPPED in the back-out (the container is down, the gripper open): "
                        + plan.explain_failure(f"back-out ended {res.error_code} {res.error_string}", ["retreat"])
                    )
                where = "Position control, the hand backed out by the container."
            elif self.cfg["return_mode"] == "blended":
                # the drop, the retreat (and swing) and the way back to the start: ONE blended motion
                ctx.progress("return", 0.0)
                moves = plan.return_moves(model, hold_q, q_now, drop=drop, log=log)
                lower.go_back(self.arm, model, moves, self.cfg, log)
                self.arm.gripper(1.0)  # ready for the next run, as reset leaves it
                where = "Back at the start position (position control)."
            else:
                time.sleep(0.5)
                hold_q = lower.sink(self.arm, model, hold_q, drop, self.cfg["gains"], rec, log)
                ctx.progress("retreat", 0.0)
                # with the drop, the retreat stays down (no lift while the fingers may still be by the lip)
                release = 0.0 if drop > 0 else self.cfg["hold_press"]
                lower.back_out(self.arm, model, hold_q, cfg, rec, log, release=release)
                where = "The arm is still in impedance mode, by the container."
        finally:
            path = None
            if self.cfg["debug_files"]:
                try:  # a debug file: a failed write is logged, never the place's outcome
                    path = rec.write(self.state_dir / "descents")
                except OSError as e:
                    log(f"the descent recording was not written: {e}")
                if path is not None:
                    log(f"recorded {len(rec.rows)} /ee_state messages -> {path} (plot: plot_descent.py)")
        log(f"Done: container placed, hand clear. {where}")
        return {"executed": True, "recording": "" if path is None else str(path)}

    def _retreat(self, model, execute, log):
        gripper = float(self.arm.gripper_state().position)
        if gripper > lower.OPEN_STALLED:
            raise plan.Refused(
                f"the gripper is at {gripper:.2f}, still closed past {lower.OPEN_STALLED} -- "
                "backing out would drag what "
                "it holds. Open it, then retreat"
            )
        q = self._joints()
        line = plan.plan_retreat(model, q, log=log)
        end = model.fk(line[-1])[:3, 3]
        if not execute:
            return {"executed": False, "to": np.round(end, 3).tolist()}
        self._ready()
        lower.back_out(self.arm, model, q, self.cfg, lower.Recorder(), log)
        return {"executed": True, "to": np.round(end, 3).tolist()}

    def _reset(self, model, params, execute, log):
        if params.get("save", False):
            q = self._joints()
            self._save("start.json", dict(q=[float(v) for v in q], time=time.time()))
            T = model.fk(q)
            log(f"saved the start position: hand at x={T[0, 3]:.3f} y={T[1, 3]:.3f} z={T[2, 3]:.3f}")
            return {"saved": True}
        start = self._load("start.json", "no start position saved: run reset with save, or a place first")
        # Nothing in the hand (the gripper is open, or the goal says so): the way back may turn the hand.
        empty = float(self.arm.gripper_state().position) <= lower.OPEN_STALLED or bool(params.get("empty", False))
        big_turn = bool(params.get("big_turn", False))
        if big_turn and not empty:
            raise plan.Refused("big_turn is only for an empty hand: open the gripper or set empty, then reset")
        moves = plan.reset_moves(
            model, self._joints(), np.asarray(start["q"], dtype=float), empty=empty, big_turn=big_turn
        )
        steps = [dict(name=n, tool=np.round(model.fk(q)[:3, 3], 3).tolist()) for n, q in moves]
        if not execute:
            return {"executed": False, "plan": steps}
        self._ready()
        if self.cfg["reset_mode"] == "legacy":
            lower.joint_moves(self.arm, model, moves, self.cfg, log)
        else:
            # After a place the arm holds in impedance a few cm off its setpoint: leave it on the
            # current joints first. Joint targets on the measured joints' branch (J1/J3/J5/J7 spin
            # freely: a wrapped target could send one the long way round).
            lower.exit_impedance(self.arm, log)
            qs = _unwrap_from(self.arm.raw_joints(), [q for _, q in moves])
            radii = plan.reset_radii(model, self._joints(), moves, self.cfg["blend_radius_near"])
            targets = [
                JointTarget(q, blend_radius=r, speed_scale=self.cfg["go_to_speed_scale"])
                for q, r in zip(qs, radii, strict=True)
            ]
            names = " -> ".join(n for n, _ in moves)
            log(f"-> reset: {names} (go_to_joint_configs, speed x{self.cfg['go_to_speed_scale']}, blend {radii})")
            if not self.arm.go_to_joint_configs(targets, "reset"):
                legs = [n for n, _ in moves]
                where = {n: model.fk(q)[:3, 3] for n, q in moves}
                raise plan.Refused("STOPPED in reset: " + plan.explain_failure(self.arm.last_error, legs, where))
        self.arm.gripper(1.0)  # ready for the next run, up here clear of the container
        log("Back at the start position.")
        return {"executed": True, "plan": steps}

    def _home(self, log):
        """After a place, back at its start with the hand empty: the driver's `home` preset, planned by cuRobo. From
        the start and not from over the table, which cuRobo doesn't know. No plan: the arm stays at the start, and
        the result says why ("not_home")."""
        log("-> home")
        try:
            if self.arm.go_to_preset("home", speed_scale=self.cfg["go_to_speed_scale"]):
                return {}
        except ArmError as e:  # control taken, the driver gone: the container is down, so never back to the picker
            why = plan.explain_failure(f"{type(e).__name__}: {e}", ["home"])
            raise plan.Refused(f"STOPPED on the way home: {why}") from e
        why = self.arm.last_error or "no reason given"
        if "PLANNING_FAILED" not in why:
            raise plan.Refused("STOPPED on the way home: " + plan.explain_failure(why, ["home"]))
        self.get_logger().warning(f"place_here: placed, but not home: {why}")
        return {"not_home": why}

    # -- helpers -------------------------------------------------------------------------------

    def _joints(self):
        return np.asarray(self.arm.get_state()["position"], dtype=float)

    def _ready(self):
        why = self.arm.not_ready()
        if why is not None:
            raise plan.Refused(
                f"the arm can't be commanded now: {why}. Next: clear that (e-stop, control), then run again"
            )

    def _carry(self, waypoints, table_z, ctx, log):
        """adjust -> lift -> transit as ONE go_to_ee_poses motion: cuRobo plans every leg around the
        chair's collision volumes and blends them, so the arm doesn't stop at the waypoints."""
        speed = self.cfg["go_to_speed_scale"]
        poses = [w for w in waypoints if not w.get("joints")]
        if self.cfg["adjust_mode"] == "joints":
            # the squaring turn to our own checked joints first (a joint-space plan: no swing), then
            # the rest from there
            w = poses.pop(0)
            ctx.progress("adjust", 0.0)
            (q,) = _unwrap_from(self.arm.raw_joints(), [w["q"]])
            log(f"-> adjust (go_to_joint_config, speed x{speed})")
            if not self.arm.go_to_joint_config(q, "adjust", speed_scale=speed):
                raise plan.Refused(
                    "STOPPED: " + plan.explain_failure(self.arm.last_error, ["adjust"], {"adjust": w["pos"]})
                )
        if poses:
            radii = plan.blend_radii(poses, table_z, self.cfg["blend_radius_near"], self.cfg["blend_radius_far"])
            targets = [
                PoseTarget(
                    w["pos"],
                    w["quat"],
                    hold=HOLD_LEVEL if w["hold"] == "level" else HOLD_NONE,
                    blend_radius=r,
                    speed_scale=speed,
                )
                for w, r in zip(poses, radii, strict=True)
            ]
            names = [w["name"] for w in poses]
            label = " -> ".join(names)
            ctx.progress(names[0] if len(names) == 1 else "carry", 0.0)
            log(f"-> {label} (go_to_ee_poses, one motion, speed x{speed}, blend {radii} m)")
            if not self.arm.go_to_ee_poses(targets, label):
                where = {w["name"]: w["pos"] for w in poses}
                raise plan.Refused("STOPPED: " + plan.explain_failure(self.arm.last_error, names, where))
        for w in waypoints:
            if w.get("joints"):  # transit-reconfigure: to these exact joints, the posture that reaches
                ctx.progress(w["name"], 0.0)
                (q,) = _unwrap_from(self.arm.raw_joints(), [w["q"]])
                log(f"-> {w['name']} (go_to_joint_config, speed x{speed})")
                if not self.arm.go_to_joint_config(q, w["name"], speed_scale=speed):
                    raise plan.Refused(
                        "STOPPED: " + plan.explain_failure(self.arm.last_error, [w["name"]], {w["name"]: w["pos"]})
                    )

    def _carry_joints(self, model, moves, table_z, ctx, log):
        """adjust -> lift -> transit as ONE go_to_joint_configs motion through plan_place's joints
        (every leg checked level and above the table, on the start's posture): cuRobo plans around the
        chair's volumes and blends, but can't pick another posture."""
        speed = self.cfg["go_to_speed_scale"]
        names = [n for n, _ in moves]
        qs = _unwrap_from(self.arm.raw_joints(), [q for _, q in moves])
        where = {n: model.fk(q)[:3, 3] for n, q in moves}
        radii = plan.blend_radii(
            [dict(pos=where[n]) for n in names], table_z, self.cfg["blend_radius_near"], self.cfg["blend_radius_far"]
        )
        targets = [JointTarget(q, blend_radius=r, speed_scale=speed) for q, r in zip(qs, radii, strict=True)]
        label = " -> ".join(names)
        ctx.progress("carry", 0.0)
        log(f"-> {label} (go_to_joint_configs, one motion, speed x{speed}, blend {radii} m)")
        if not self.arm.go_to_joint_configs(targets, label):
            raise plan.Refused("STOPPED: " + plan.explain_failure(self.arm.last_error, names, where))

    def _approach_text(self, model, q_top, approach):
        lengths = plan.approach_lengths(model, q_top, approach)
        z_top, z_end = model.fk(q_top)[2, 3], model.fk(approach[-1][1])[2, 3]
        return (
            f"straight down {sum(lengths) * 100:.0f} cm (z {z_top:.3f} -> {z_end:.3f}) through {len(approach)} "
            f"joint waypoint(s), move_joints in position mode, speed x{self.cfg['go_to_speed_scale']}"
        )

    def _approach(self, model, q_top, approach, log):
        """3b: from above the spot straight down to where the slow line starts, on move_joints through
        the planned line's joints (check_approach checked it straight and level), position mode, timed
        in metres of tool travel. Not a cuRobo leg: cuRobo doesn't keep a path straight (split_carry);
        its ends were checked against the chair's volumes (contact_zone_checks)."""
        lengths = plan.approach_lengths(model, q_top, approach)
        log(f"-> approach: {self._approach_text(model, q_top, approach)}")
        ok = self.arm.move_joints(
            [q for _, q in approach], cart_lengths=lengths, speed_scale=self.cfg["go_to_speed_scale"]
        )
        if not ok:
            where = {"approach": model.fk(approach[-1][1])[:3, 3]}
            raise plan.Refused(
                "STOPPED above the spot, nothing let go: "
                + plan.explain_failure(self.arm.last_error, ["approach"], where)
            )

    def _plan_back_out(self, model, q, table_z):
        """The scripted back-out from joints q (the hand on the lip, the gripper open): the tool straight back
        back_out_back_m along the hand's horizontal heading, then straight up back_out_up_m, orientation kept, each
        leg searched like the carry, the two timed as one trajectory (retreat_speed peak) and every sample checked
        against the chair and user boxes and the driver's joint limits (the hand is empty: no container).
        ((t, q, qd), summary). The chair's container check is put back as it was (a level plan's next hand direction
        is checked with the container)."""
        chair = self._chair(model)
        held = chair.up_tool
        chair.set_container(None)
        try:
            T = model.fk(q)
            h = T[:3, 2].copy()
            h[2] = 0.0
            h /= np.linalg.norm(h)
            back = T[:3, 3] - self.cfg["back_out_back_m"] * h
            up = back + np.array([0.0, 0.0, self.cfg["back_out_up_m"]])
            knots = []
            for name, p_to in (("back-out (back)", back), ("back-out (up)", up)):
                if np.linalg.norm(p_to - model.fk(knots[-1] if knots else q)[:3, 3]) < 1e-4:
                    continue  # a leg of 0 m (a param set to 0)
                knots += level_path.search_line(
                    model,
                    chair,
                    knots[-1] if knots else q,
                    p_to,
                    T[:3, :3],
                    level_path.LINE_KNOT_M,
                    name,
                    level_path.LINE_NULL_STEPS,
                )
            if not knots:
                raise plan.Refused("back-out: back_out_back_m and back_out_up_m are both 0 -- nothing moved")
            scale = min(1.0, self.cfg["retreat_speed"] / rammp_arm.CART_SPEED)
            samples, _ = level_path.timed(q, knots, model, scale)
            summary = level_path.check_samples(
                model, chair, samples, level_path.up_in_tool(T[:3, :3]), table_z, "back-out", scale, min_bottom=None
            )
        finally:
            chair.set_container(held)
        return samples, summary

    def _chair(self, model):
        """The chair and user boxes in the model's sim (level_path.Chair), made once per sim."""
        key = model.rb.physics_client_id
        if getattr(self, "_chair_cache", None) is None or self._chair_cache[0] != key:
            self._chair_cache = (key, level_path.Chair(model))
        return self._chair_cache[1]

    def _place_level(self, model, spot, table_z, q_now, execute, ctx, log):
        """carry_targets level (level_path.py): the start, however it holds the container, is the reference.
        The carry goes straight to above the spot (the lowest height whose path plans, the container's bottom
        >= 10 cm over the table), the hand only turning about vertical, the elbow kept clear of the chair and
        its user; then straight down, fast to lower_from and slow in impedance until it feels the table.
        Every timed sample of the carry, the approach and the line down is checked before anything moves,
        and exactly those trajectories run."""
        chair = self._chair(model)
        speed = self.cfg["go_to_speed_scale"]
        t_plan = time.monotonic()
        headings = self._hand_headings(spot)
        q_raw = np.asarray(self.arm.raw_joints(), dtype=float)  # as the driver reports them: the plan starts here
        # The directions this place_here already planned for this spot from here (the reach filter's dry run plans
        # the spot the picture offers): taken in order, the rest planned now
        memo = getattr(self, "_level_memo", None)
        stored = None
        if getattr(self, "_map_spot", None) is not None:  # place_here's map picker: the spot's stored plan
            stored = self._stored_plan(model, spot, table_z, q_raw, headings, speed, log)
        if stored is not None:
            memo = stored
        elif memo is not None and memo.matches(spot, table_z, q_raw, headings, speed):
            log(f"hand search: {len(memo.results)} direction(s) already planned for this spot from here")
        else:
            T0 = model.fk(q_raw)
            memo = _LevelMemo(spot, table_z, q_raw, level_path.up_in_tool(T0[:3, :3]), headings, speed)
        self._level_memo = memo
        q0, up = memo.q0, memo.up
        chair.set_container(up)  # the held container is checked against the chair and user too
        # The hand's direction over the spot (about vertical; the container is round, so any works): each of
        # hand_angles_deg in turn, then straight out from the arm's base (as before), the first whose whole
        # place plans. Coming in from the arm's side, angled toward its right, backs out sideways instead of
        # toward the base, which folds the elbow far less (gen_1_5 offline model, 2026-11-19: 77 -> ~174 of 195
        # spots on the table 0.50-0.92 m out, 10 cm right to 50 cm left of the arm).
        # The hand directions are searched in plan_workers forked processes at once (forked.py), cuRobo's check of
        # each in this one, in the listed order: the same hand as one after another, without the ROS callbacks of
        # this process slowing the search.
        route = getattr(self, "_map_route", ())

        def sim_plan(i):
            # the map's route to the spot goes with the map's hand, listed first (_hand_headings)
            via = route if headings[i][0] == getattr(self, "_hand_first", "") else ()
            return self._plan_level_sim(model, chair, q0, up, spot, table_z, headings[i][1], speed, via)

        tried = []
        workers = int(self.cfg["plan_workers"])
        with contextlib.closing(memo.results_then(sim_plan, workers, ctx.checkpoint)) as results:
            for (name, _), (ok, got) in zip(headings, results, strict=True):
                try:
                    if not ok:
                        raise got
                    p = got
                    self._check_level_contact_zone(model, p, log)
                except plan.Refused as e:
                    tried.append(f"{name}: {e}")
                    log(f"hand {name}: refused ({e})")
                    continue
                break
            else:
                raise plan.Refused("no hand angle plans -- " + " | ".join(tried))
        log(f"hand {name}: plans" + (f" (after {len(tried)} other angle(s) refused)" if tried else ""))
        p = self._as_run(model, chair, p, up, table_z, speed, log)
        height, knots, (t, q, qd), s_carry = p.height, p.knots, p.carry, p.s_carry
        table_tool, floor_z, line, approach, descent = p.table_tool, p.floor_z, p.line, p.approach, p.descent
        appr, s_appr, s_line, back, s_back = p.appr, p.s_appr, p.s_line, p.back, p.s_back
        top = model.fk(knots[-1])[:3, 3]
        via = route if name == getattr(self, "_hand_first", "") else ()
        log(
            f"carry: {'through ' + str([list(v) for v in via]) if via else 'straight'} to above the spot at "
            f"{height * 100:.0f} cm (tool {np.round(top, 3).tolist()}), "
            f"{len(knots)} knots, {t[-1]:.1f} s at speed x{speed}: container within {s_carry['tilt_deg']:.1f} deg of "
            f"how the start holds it, arm >= {s_carry['clear_m'] * 100:.1f} cm from the padded chair/user boxes "
            f"(closest: {s_carry['clear_link']} to {s_carry['clear_box']}), container bottom >= "
            f"{s_carry['bottom_m'] * 100:.0f} cm over the table"
        )
        log(
            "carry joints (deg): "
            + " ".join(f"J{j + 1} {np.degrees(q[:, j]).min():.0f}..{np.degrees(q[:, j]).max():.0f}" for j in range(7))
        )
        if approach:
            log(
                f"approach: straight down {(line[0][0] - descent[0][0]) * 100:.0f} cm in {appr[0][-1]:.1f} s "
                f"(position control, every 2 mm point of the line); tilt {s_appr['tilt_deg']:.1f} deg, "
                f">= {s_appr['clear_m'] * 100:.1f} cm from the boxes"
            )
        zs = descent[0]
        log(
            f"lower: from z={zs[0]:.3f} down to at most {zs[-1]:.3f} ({(zs[0] - zs[-1]) * 100:.0f} cm) in impedance "
            f"until it feels the table; tilt {s_line['tilt_deg']:.1f} deg, >= {s_line['clear_m'] * 100:.1f} cm from "
            f"the boxes (closest: {s_line['clear_link']} to {s_line['clear_box']}). "
            f"Planned in {time.monotonic() - t_plan:.0f} s. "
            "The table and what is on it are NOT modelled: keep the way to the spot clear"
        )
        log(
            f"back-out: as soon as the gripper is open, {self.cfg['back_out_back_m'] * 100:.0f} cm straight back, "
            f"then {self.cfg['back_out_up_m'] * 100:.0f} cm straight up "
            f"(position control, {back[0][-1]:.1f} s, no sink, no pause); >= {s_back['clear_m'] * 100:.1f} cm from the "
            "boxes from where the container should touch the table (planned again from where it does)"
        )
        steps = [
            dict(name="carry", tool=np.round(top, 3).tolist(), above_table=round(float(top[2] - table_z), 3)),
            dict(name="lower", from_z=round(float(zs[0]), 3), to_z=round(float(zs[-1]), 3)),
        ]
        if not execute:
            log("DRY RUN -- all checks passed, nothing commanded")
            return {"executed": False, "plan": steps, "hand": name}

        self._ready()
        off = float(np.degrees(np.max(np.abs(plan.wrap(np.asarray(self.arm.raw_joints()) - q0)))))
        if off > 0.5:
            raise plan.Refused(
                f"the arm moved {off:.1f} deg while the place was planned -- nothing moved; run it again"
            )
        self._save("start.json", dict(q=[float(v) for v in q_now], time=time.time()))
        ctx.progress("carry", 0.0)
        log(f"-> carry: the checked trajectory as planned (execute_joint_trajectory, {t[-1]:.1f} s)")
        res = self.arm.execute_joint_trajectory(
            rammp_arm.JOINTS, list(zip(t, q, qd, strict=True)), path_tolerance=rammp_arm.PATH_TOL_RAD
        )
        if res.error_code != SUCCESSFUL:
            raise plan.Refused(
                "STOPPED in the carry, nothing let go: "
                + plan.explain_failure(f"carry ended {res.error_code} {res.error_string}", ["carry"], {"carry": top})
            )
        if approach:  # exactly the checked samples, from where the carry ended
            off = float(np.degrees(np.max(np.abs(plan.wrap(np.asarray(self.arm.raw_joints()) - appr[1][0])))))
            if off > 1.0:
                raise plan.Refused(f"STOPPED above the spot: the arm is {off:.1f} deg from the approach's start")
            log(f"-> approach: the checked straight line down ({appr[0][-1]:.1f} s)")
            res = self.arm.execute_joint_trajectory(
                rammp_arm.JOINTS, list(zip(*appr, strict=True)), path_tolerance=rammp_arm.PATH_TOL_RAD
            )
            if res.error_code != SUCCESSFUL:
                raise plan.Refused(
                    "STOPPED in the approach, nothing let go: "
                    + plan.explain_failure(f"approach ended {res.error_code} {res.error_string}", ["approach"])
                )
        info = {"floor_z": floor_z}
        return self._lower_and_let_go(model, spot, table_tool, q_now, descent, info, ctx, log, up_tool=up)

    def _hand_headings(self, spot):
        """[(name, unit horizontal heading)]: hand_angles_deg in order (deg about vertical in arm_mount, 0 =
        straight forward, - = toward the arm's right), then straight out from the arm's base unless a listed angle
        is within 5 deg of it."""
        radial = plan.approach_direction(spot)
        radial_deg = float(np.degrees(np.arctan2(radial[1], radial[0])))
        out = []
        for a in self.cfg["hand_angles_deg"]:
            a = float(a)
            out.append((f"{a:+.0f} deg", np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0])))
        if all(abs(plan.wrap_deg(np.radians(float(a) - radial_deg))) > 5.0 for a in self.cfg["hand_angles_deg"]):
            out.append((f"{radial_deg:+.0f} deg (straight out from the base)", radial))
        first = getattr(self, "_hand_first", "")
        if first:
            out.sort(key=lambda h: h[0] != first)  # stable: the rest keep their order
        return out

    def _as_run(self, model, chair, p, up, table_z, speed, log):
        """The level plan `p` as its motions are run: as it was planned."""
        return p

    def _lower(self, model, descent, cfg, rec, log):
        """Down to the table and the hold there (lower.lower's contract)."""
        return lower.lower(self.arm, model, descent, cfg, rec, log)

    def _check_level_contact_zone(self, model, p, log):
        """cuRobo's check of a level plan's contact zone (_check_contact_zone), in this process: only it asks the
        planner. A place map's stored plan that passed it earlier in this node's life is not asked again (the
        planner's volumes are only known to be the same within it: nothing is kept across restarts)."""
        key = getattr(p, "map_key", None)
        passed = self.__dict__.setdefault("_curobo_ok", set())
        if key is not None and self.cfg["curobo_check"] and key in passed:
            log("cuRobo check: this stored plan's ends passed it earlier in this node's life: not asked again")
            return
        self._check_contact_zone(
            model, p.descent, p.table_tool, log, q_approach=p.knots[-1] if p.approach else None, q_retreat=p.back[1][-1]
        )
        if key is not None and self.cfg["curobo_check"]:
            passed.add(key)

    def _go_to_map_start(self, model, table_z, execute, ctx, log):
        """The place map's plans run from its start: an arm further from it than place_map_lineup_deg goes there first,
        in one motion planned and checked before it starts (_way_to_map_start). Refused, nothing moved, if it can't."""
        try:
            pmap = self._place_map()
        except place_map.UNREADABLE:
            return  # _stored_plan says so, and the spot is planned from here
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        off = pmap.start_off_deg(q)
        if off <= float(self.cfg["place_map_lineup_deg"]):
            return
        ctx.progress("to_start", 0.0)
        way = self._way_to_map_start(model, pmap.q0, q, table_z, log)
        if way is None:
            return
        t, qs, qd = way
        log(f"the arm is {off:.0f} deg from the place map's start: going there first ({t[-1]:.1f} s)")
        if not execute:
            return
        self._ready()
        ctx.checkpoint()
        moved = float(np.degrees(np.max(np.abs(plan.wrap(np.asarray(self.arm.raw_joints()) - q)))))
        if moved > 0.5:
            raise plan.Refused(
                f"the arm moved {moved:.1f} deg while its way was planned -- nothing moved; run it again"
            )
        try:
            res = self.arm.execute_joint_trajectory(
                rammp_arm.JOINTS, list(zip(t, qs, qd, strict=True)), path_tolerance=rammp_arm.PATH_TOL_RAD
            )
        except ArmError as e:  # control taken, the driver gone: it may have moved
            raise plan.Refused(
                "STOPPED on the way to the place's starting position, nothing let go: "
                + plan.explain_failure(f"{type(e).__name__}: {e}", ["to_start"])
            ) from e
        if res.error_code != SUCCESSFUL:
            raise plan.Refused(
                "STOPPED on the way to the place's starting position, nothing let go: "
                + plan.explain_failure(f"to_start ended {res.error_code} {res.error_string}", ["to_start"])
            )

    def _way_to_map_start(self, model, q_start, q, table_z, log):
        """(t, q, qd) from joints q to the map's start: cuRobo's path for the hand to the start's pose, the container
        level all the way as it is held now (HOLD_LEVEL), then the joints the rest of the way to the start's. Every
        sample checked as a carry's: the container's tilt, the chair and user boxes, joint limits and speeds, and its
        height over the table (no lower than now, if it starts lower than a carry). A container held another way than at
        the map's start goes only to the start's pose: the map's plans don't fit it, and the spot is planned from there.
        None when it is there already. Refused, nothing moved."""
        cannot = "can't get to the place's starting position from here"
        T, T_to = model.fk(q), model.fk(q_start)
        up = level_path.up_in_tool(T[:3, :3])
        bottom = level_path.bottom_z(model, q) - table_z
        low = bottom < level_path.MIN_BOTTOM_ABOVE_TABLE
        if low and T[0, 3] > LOW_REACH_M:
            raise plan.Refused(
                f"{cannot}: the container is {bottom * 100:.0f} cm over the table and held out in front "
                f"({T[0, 3]:.2f} m), maybe inside the microwave -- nothing moved"
            )
        heading = T_to[:3, 2] * [1.0, 1.0, 0.0]
        R = level_path.turned_to(T[:3, :3], heading / np.linalg.norm(heading))
        held = level_path.tilt_from(T_to[:3, :3], up)
        turn = np.degrees(Rotation.from_matrix(R @ T[:3, :3].T).magnitude())
        if held > START_HOLD_DEG and np.linalg.norm(T_to[:3, 3] - T[:3, 3]) < 0.01 and turn < 1.0:
            return None  # as far as a container held like this goes: the hand is at the start's pose
        level = self.arm.plan_to_pose(T_to[:3, 3], Rotation.from_matrix(R).as_quat(), q, HOLD_LEVEL)
        if not level.success or len(level.q) < 2:
            raise plan.Refused(f"{cannot}: cuRobo: {level.message} -- nothing moved")
        speed = float(self.cfg["place_map_start_speed"])
        t, qd = np.asarray(level.t, float) / speed, np.asarray(level.qd, float) * speed
        qs = np.array(_unwrap_from(q, level.q))
        if held <= START_HOLD_DEG:
            goal = _unwrap_from(qs[-1], [q_start])[0]
            turn = float(np.degrees(np.max(np.abs(goal - qs[-1]))))
            if turn > START_JOINT_DEG:
                raise plan.Refused(
                    f"{cannot}: cuRobo's way ends with the arm bent another way ({turn:.0f} deg off) -- nothing moved"
                )
            if turn > 0.05:
                t2, q2, qd2 = level_path.timed(qs[-1], [goal], model, START_JOINT_SPEED)[0]
                t, qs, qd = np.r_[t, t2[1:] + t[-1]], np.vstack([qs, q2[1:]]), np.vstack([qd, qd2[1:]])
        else:
            log(
                f"the container is held {held:.0f} deg from how the place map's start holds it: its plans don't fit, "
                "the spot is planned from the starting position"
            )
        chair = self._chair(model)
        chair.set_container(up)
        try:
            s = level_path.check_samples(
                model,
                chair,
                (t, qs, qd),
                up,
                table_z,
                "way to the start",
                float(self.cfg["go_to_speed_scale"]),
                min_bottom=min(level_path.MIN_BOTTOM_ABOVE_TABLE, bottom - 0.005),
            )
            for x in qs if low else ():
                if level_path.bottom_z(model, x) - table_z < level_path.MIN_BOTTOM_ABOVE_TABLE:
                    out = float(model.fk(x)[0, 3] - T[0, 3])
                    if out > LOW_OUT_M:
                        raise plan.Refused(f"the hand would go {out * 100:.0f} cm further out, low over the table")
        except plan.Refused as e:
            raise plan.Refused(f"{cannot}: {e} -- nothing moved") from e
        log(
            f"way to the start: container within {s['tilt_deg']:.1f} deg of how it is held, its bottom >= "
            f"{s['bottom_m'] * 100:.0f} cm over the table, >= {s['clear_m'] * 100:.1f} cm from the padded chair/user "
            f"boxes ({s['clear_link']} to {s['clear_box']}). The table and what is on it are NOT modelled"
        )
        return t, qs, qd

    def _stored_plan(self, model, spot, table_z, q_raw, headings, speed, log):
        """A _LevelMemo holding the place map's stored plan for the picked spot (place_here's map picker), when the
        spot, table height, hand and speed are the map's and the arm is within place_map_plan_tol_deg of the map's
        start; else None (the place plans as usual, the map's hand first), saying why."""
        k = getattr(self, "_map_spot", None)
        if k is None or not self._map_name():
            return None
        try:
            pmap = self._place_map()
        except place_map.UNREADABLE as e:
            log(f"place map: can't be read ({e}): planning the spot now")
            return None
        off = pmap.start_off_deg(q_raw)
        why = ""
        if not (0 <= k < len(pmap.x)) or abs(pmap.x[k] - spot[0]) > 1e-9 or abs(pmap.y[k] - spot[1]) > 1e-9:
            why = "the spot isn't the map's"
        elif abs(pmap.table_z - float(table_z)) > 1e-9:
            why = f"table_z {table_z:.3f} isn't the map's {pmap.table_z:.3f}"
        elif pmap.speed is None or abs(pmap.speed - float(speed)) > 1e-9:
            why = f"the map's plans run at speed {pmap.speed}, the place at {speed}"
        elif pmap.chair_id != place_map.chair_id(level_path.CHAIR_DIR, level_path.CHAIR_LAYERS):
            why = "the map was planned against other chair and user boxes"
        elif pmap.urdf_id != self._urdf_id():
            why = "the map was planned on another arm model (URDF)"
        elif not headings or headings[0][0] != pmap.hand[k]:
            why = "the hand isn't the map's"
        elif other := [n for n in place_map.PLAN_PARAMS if self.cfg[n] != pmap.params.get(n, PARAMS[n])]:
            why = f"the map was planned with another {', '.join(other)}"
        elif off > float(self.cfg["place_map_lineup_deg"]):
            why = (
                f"the arm is {off:.2f} deg from the map's start, past place_map_lineup_deg "
                f"({self.cfg['place_map_lineup_deg']})"
            )
        if why:
            log(f"place map: spot {k}'s stored plan not used ({why}): planning it now, the map's hand first")
            return None
        t0 = time.monotonic()
        try:
            p = pmap.plan(k)
        except place_map.UNREADABLE as e:
            log(f"place map: spot {k}'s stored plan can't be read ({e}): planning it now, the map's hand first")
            return None
        if p is None:
            log(f"place map: no stored plan for spot {k} in {pmap.path}/plans: planning it now, the map's hand first")
            return None
        p.map_key = f"{pmap.id}:{k}"
        # the container's up as the map's start holds it: the stored plan was checked with it, and any other hand
        # planned after it (cuRobo refusing this one) is checked with it too
        up = level_path.up_in_tool(model.fk(pmap.q0)[:3, :3])
        turns = place_map.whole_turns(pmap.q0, q_raw)
        if turns.any():  # a joint reads whole turns from the map's start: the same plan, that many turns on
            p = place_map.turned_by(p, turns)
        start, how = pmap.q0 + turns, "as it is"
        if off > float(self.cfg["place_map_plan_tol_deg"]):
            try:
                p.carry = self._line_up(model, q_raw, start, p.carry, up, table_z, speed)
            except plan.Refused as e:
                log(f"place map: spot {k}'s stored plan not used (the line-up to its start: {e}): planning it now")
                return None
            start, how = q_raw, f"after a {off:.2f} deg line-up to its start ({p.carry[0][-1]:.1f} s carry in all)"
        memo = _LevelMemo(spot, table_z, start, up, headings, speed)
        memo.results = [(True, p)]
        log(
            f"place map: spot {k}'s stored plan (hand {pmap.hand[k]}), loaded in "
            f"{(time.monotonic() - t0) * 1000:.0f} ms, "
            f"runs {how}: no planning"
        )
        return memo

    def _urdf_id(self):
        """place_map.urdf_id of the driver's URDF (the model the arm runs), once per node."""
        if getattr(self, "_urdf_id_cache", None) is None:
            self._urdf_id_cache = place_map.urdf_id(self.arm.robot_description())
        return self._urdf_id_cache

    def _line_up(self, model, q_from, q_to, carry, up, table_z, speed):
        """The stored carry (t, q, qd) from q_to, with a short joint move q_from -> q_to (minimum jerk, timed as the
        driver runs it, every sample checked as the plan's: the padded chair and user boxes, the container's tilt,
        limits, speed) put in front: one trajectory, at rest where they meet. Refused if a check fails or a joint is
        a turn away (the stored plan's joints would jump)."""
        chair = self._chair(model)
        chair.set_container(up)
        samples = level_path.timed(q_from, [q_to], model, speed)[0]
        t1, q1, qd1 = (np.asarray(a, dtype=float) for a in samples)
        if not np.allclose(q1[-1], q_to, atol=1e-6):
            raise plan.Refused("a joint is a full turn from the map's start")
        level_path.check_samples(model, chair, (t1, q1, qd1), up, table_z, "line-up", speed, min_bottom=None)
        t2, q2, qd2 = (np.asarray(a, dtype=float) for a in carry)
        return np.r_[t1, t2[1:] + t1[-1]], np.vstack([q1, q2[1:]]), np.vstack([qd1, qd2[1:]])

    def _plan_level_sim(self, model, chair, q0, up, spot, table_z, heading, speed, route=()):
        """The level place's plan with the hand pointing `heading` over the spot, on the model alone (it runs in a
        forked worker too: no ROS): the carry (through `route`'s points first, level_path.through), the line down, the
        approach, the back-out, every sample checked.
        Refused with the reason if any part doesn't plan. A namespace of the pieces _place_level logs and runs."""
        legs = level_path.through(model, chair, q0, route)
        height, knots = level_path.carry(model, chair, legs[-1][-1] if legs else q0, spot, table_z, heading)
        legs.append(knots)
        knots = [q for leg in legs for q in leg]
        carry = level_path.timed_legs(q0, legs, model, speed)
        s_carry = level_path.check_samples(model, chair, carry, up, table_z, "carry", speed)
        # The lip is at the fingertips, below the tool frame by the hand's pitch: the tool-frame heights the
        # line down and the lowering use (table_z + BOWL_DEPTH where the bottom meets the table) move up by it
        table_tool = table_z + level_path.tip_drop(model, knots[-1])
        floor_z = table_tool + max(plan.BOWL_DEPTH - plan.PRESS_BELOW, plan.MIN_TOOL_HEIGHT)
        line = level_path.descent_line(model, chair, knots[-1], floor_z)
        if not plan.reaches(line, table_tool):
            raise plan.Refused(plan.reach_refusal(line, table_tool, spot) + " -- nothing moved")
        approach, descent = plan.split_approach(line, table_tool, self.cfg["lower_from"])
        appr, s_appr = None, None
        if approach:  # through every point of the searched line, not only split_approach's 4 cm waypoints
            k = len(line[0]) - len(descent[0])
            approach = [("approach'", qq) for qq in line[1][1:k]] + [("approach", line[1][k])]
            appr = level_path.timed(knots[-1], [qq for _, qq in approach], model, speed)[0]
            s_appr = level_path.check_samples(
                model, chair, appr, up, table_z, "approach", speed, min_bottom=None, vertical=True
            )
        slow = (None, descent[1], np.zeros_like(descent[1]))  # the lowering is slow (lower_speed): no speed check
        s_line = level_path.check_samples(
            model, chair, slow, up, table_z, "line down", speed, min_bottom=None, vertical=True
        )
        q_meet = plan.hold_point(descent[1], descent[0], table_tool + plan.BOWL_DEPTH)
        q_meet = np.asarray(descent[1][-1] if q_meet is None else q_meet, dtype=float)
        back, s_back = self._plan_back_out(model, q_meet, table_z)
        return SimpleNamespace(
            height=height,
            knots=knots,
            carry=carry,
            s_carry=s_carry,
            table_tool=table_tool,
            floor_z=floor_z,
            line=line,
            approach=approach,
            descent=descent,
            appr=appr,
            s_appr=s_appr,
            s_line=s_line,
            back=back,
            s_back=s_back,
        )

    def _check_carry_joints(self, moves, log):
        """Dry run: cuRobo plans each joint leg of the carrying motion (nothing moves), from the
        measured joints and then each planned one."""
        names = [n for n, _ in moves]
        start = self.arm.raw_joints()
        for k, q in enumerate(_unwrap_from(start, [q for _, q in moves])):
            try:
                res = self.arm.plan_to_joints(q, start)
            except ArmError as e:
                raise plan.Refused(
                    f"cuRobo check of {names[k]}: " + plan.explain_failure(f"{type(e).__name__}: {e}", [names[k]])
                ) from e
            if not res.success:
                why = plan.explain_failure(f"leg {k + 1}/{len(names)}: {res.message}", names)
                raise plan.Refused(f"DRY RUN, cuRobo check: {why}")
            log(f"cuRobo check: {names[k]} plans in joint space ({res.planning_time:.2f} s)")
            start = q

    def _carry_separately(self, model, moves, ctx, log):
        """blend false: each move on its own, as on 2026-10-29 (adjust on move_joints, the rest
        go_to_ee_pose level)."""
        for name, q in moves:
            ctx.progress(name, 0.0)
            if name.startswith("adjust"):
                # a small turn in place: our checked joint move (cuRobo swung the hand sideways and back
                # for it, 2026-10-08)
                ok = self.arm.move_joints([q], speed_scale=self.cfg["adjust_speed_scale"])
            elif name == "transit-reconfigure":
                # to these exact joints: the posture whose line down reaches the table
                log(f"-> {name} (go_to_joint_config, speed x{self.cfg['go_to_speed_scale']})")
                (q,) = _unwrap_from(self.arm.raw_joints(), [q])
                ok = self.arm.go_to_joint_config(q, name, speed_scale=self.cfg["go_to_speed_scale"])
            else:
                T = model.fk(q)
                log(f"-> {name} (go_to_ee_pose, level, speed x{self.cfg['go_to_speed_scale']})")
                ok = self.arm.go_to_ee_pose(
                    T[:3, 3],
                    Rotation.from_matrix(T[:3, :3]).as_quat(),
                    name,
                    speed_scale=self.cfg["go_to_speed_scale"],
                    orientation_hold=HOLD_LEVEL,
                )
            if not ok:
                where = {name: model.fk(q)[:3, 3]}
                raise plan.Refused("STOPPED: " + plan.explain_failure(self.arm.last_error, [name], where))

    def _check_carry(self, waypoints, log):
        """Dry run: cuRobo plans each leg of the carrying motion on its own (nothing moves), from our
        IK joints at the leg before, so a target in the chair's volumes or out of reach is refused
        before anything moves. The real motion plans them again from where the arm is."""
        names = [w["name"] for w in waypoints]
        where = {w["name"]: w["pos"] for w in waypoints}
        starts = _unwrap_from(self.arm.raw_joints(), [w["q"] for w in waypoints])
        start = self.arm.raw_joints()
        for k, w in enumerate(waypoints):
            joints = w.get("joints") or (k == 0 and self.cfg["adjust_mode"] == "joints")
            try:
                if joints:
                    res = self.arm.plan_to_joints(starts[k], start)
                else:
                    hold = HOLD_LEVEL if w["hold"] == "level" else HOLD_NONE
                    res = self.arm.plan_to_pose(w["pos"], w["quat"], start, hold)
            except ArmError as e:
                raise plan.Refused(
                    f"cuRobo check of {w['name']}: " + plan.explain_failure(f"{type(e).__name__}: {e}", [w["name"]])
                ) from e
            if not res.success:
                why = plan.explain_failure(f"leg {k + 1}/{len(names)}: {res.message}", names, where)
                raise plan.Refused(f"DRY RUN, cuRobo check: {why}")
            log(f"cuRobo check: {w['name']} plans ({res.planning_time:.2f} s)")
            start = starts[k]

    def _check_contact_zone(self, model, descent, table_z, log, q_approach=None, q_retreat=None):
        """cuRobo plans (nothing moves) to the ends of the approach (from `q_approach`, if it runs on
        move_joints), the line down and the retreat, which run on move_joints and so are never checked
        against the chair's collision volumes otherwise."""
        if not self.cfg["curobo_check"]:
            log("curobo_check is off: the approach, the line down and the retreat are NOT checked against the chair")
            return
        for label, q_from, q_to in plan.contact_zone_checks(model, descent, table_z, q_approach, q_retreat):
            try:
                res = self.arm.plan_to_joints(q_to, q_from)
            except ArmError as e:
                raise plan.Refused(
                    f"cuRobo check of {label}: " + plan.explain_failure(f"{type(e).__name__}: {e}", [label])
                ) from e
            if not res.success and "VALIDATION_FAILED" in str(res.message):
                # cuRobo validates its trajectory only once it has accepted both ends as clear (a colliding
                # end fails earlier, INVALID_START/GOAL_STATE_WORLD_COLLISION), and the move runs on
                # move_joints, not this trajectory: a rejected trajectory (flatbot 2026-11-12, the retreat:
                # J2 acceleration 25.3-25.5 > 25.0, every time) says nothing about the chair
                log(
                    f"cuRobo check: the end of {label} is clear of the chair's collision volumes (cuRobo's own "
                    f"trajectory for it failed its validation, not used: {res.message})"
                )
                continue
            if not res.success:
                where = {label: model.fk(q_to)[:3, 3]}
                raise plan.Refused(
                    f"cuRobo check of {label} (nothing moved): " + plan.explain_failure(res.message, [label], where)
                )
            log(f"cuRobo check: the end of {label} is clear of the chair's collision volumes")

    def _check_tool_frame(self, model, q, log):
        reported = np.asarray(self.arm.get_state()["ee_pos"][:3], dtype=float)
        modelled = model.fk(q)[:3, 3]
        off = float(np.linalg.norm(reported - modelled))
        log(
            f"tool frame: arm says {np.round(reported, 3).tolist()}, "
            f"model {np.round(modelled, 3).tolist()} ({off * 100:.1f} cm apart)"
        )
        if off > self.cfg["tool_frame_tol"]:
            raise plan.Refused(
                f"the arm reports its tool frame at {np.round(reported, 3).tolist()} m, the model at "
                f"{np.round(modelled, 3).tolist()}: {off * 100:.1f} cm apart (tool_frame_tol "
                f"{self.cfg['tool_frame_tol'] * 100:.1f} cm). Next: check the driver's tool configuration (Robotiq "
                "2F-85) and that /arm/robot_description is this robot's"
            )

    def _spot(self, params, log):
        given = [k for k in ("x", "y", "table_z") if k in params]
        if given and len(given) < 3:
            raise plan.Refused("give all of x, y and table_z, or none (the marked spot)")
        if given:
            return np.array([params["x"], params["y"]], dtype=float), float(params["table_z"])
        spot = self._load(
            "spot.json", "no marked spot: run mark with the fingertips on the target, or give x, y, table_z"
        )
        age = (time.time() - spot["time"]) / 60
        log(f"marked spot ({age:.0f} min old): x={spot['x']:.3f} y={spot['y']:.3f}, table z {spot['table_z']:.3f}")
        if age > self.cfg["max_spot_age_min"]:
            raise plan.Refused(
                f"the marked spot is {age:.0f} min old -- the chair or table may have moved; mark it again"
            )
        return np.array([spot["x"], spot["y"]], dtype=float), float(spot["table_z"])

    def _describe(self, model, moves, descent, table_z, log):
        steps = []
        for name, q in moves:
            T = model.fk(q)
            steps.append(dict(name=name, tool=np.round(T[:3, 3], 3).tolist(), above_table=round(T[2, 3] - table_z, 3)))
            log(
                f"{name:10s} tool {np.round(T[:3, 3], 3).tolist()}  {(T[2, 3] - table_z) * 100:5.1f} cm above the table"
            )
        zs = descent[0]
        log(
            f"lower      one move (~{self.cfg['lower_speed'] * 100:g} cm/s at the table) from z={zs[0]:.3f} "
            f"down to at most {zs[-1]:.3f} "
            f"({(zs[0] - zs[-1]) * 100:.0f} cm), stopping when it feels the table"
        )
        steps.append(dict(name="lower", from_z=round(float(zs[0]), 3), to_z=round(float(zs[-1]), 3)))
        return steps

    def _save(self, name, record):
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            (self.state_dir / name).write_text(json.dumps(record, indent=2))
        except OSError as e:
            raise plan.Refused(f"can't save {name} in {self.state_dir} ({e}) -- set state_dir") from e

    def _load(self, name, missing):
        path = self.state_dir / name
        if not path.exists():
            raise plan.Refused(missing)
        record = json.loads(path.read_text())
        saved = float(record.get("time", 0.0))
        if saved < float(self.cfg["state_valid_after"]):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(saved))
            raise plan.Refused(
                f"{path} was saved {when}, before the arm moved on the chair "
                f"(state_valid_after={self.cfg['state_valid_after']:.0f}) -- "
                + (
                    "run mark again"
                    if name == "spot.json"
                    else "put the arm at a start position and run reset with save"
                )
            )
        return record


def main():
    run(Capability)


if __name__ == "__main__":
    main()
