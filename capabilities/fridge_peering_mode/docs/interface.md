# Fridge Peering Mode — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** TODO
**Tier:** experimental

## What it does

Shelf view of an open fridge (`docs/shelf_view.md` is the spec; terms as in the repo's
`GLOSSARY.md`). One action, **Look Inside Fridge** (`look_inside_fridge`), offered on a selected
fridge:

1. **Base.** The wheelchair base goes to `SHARED` (`base_shared`): the joystick stops driving the
   chair and is this node's.
1. **Fridge front.** odom3d's fridge box gives the fridge's front plane (`fridge_front_frame`). Up to
   `front_hold_frames` estimates are averaged and that front is **held** for the whole run: the
   scan, the row views, the item filter and cuRobo's fridge boxes all use it.
1. **Scan.** The arm moves the wrist camera, level, to one **overview** in front of the fridge: the
   first of `scan_overview_standoffs_m` far enough back to see the shelves (`scan_overview_span_m`
   of the front's height, all its width) that cuRobo can plan. SAM 3 (`item_prompts`: food
   container, cup, mug, can; `item_prompt_classes` names each prompt's class: a mug is a cup)
   finds the items in one detect. When no overview plans, one view per `scan_heights`. Each mask on
   the wrist depth (the median of `scan_depth_frames` frames) gives an item's 3D centre, bottom
   height and size in `arm_mount`. Items in front of the held front (the door's bins) or outside the
   fridge body are not items. The feed shows a scanning animation meanwhile. Nothing found:
   "Nothing to grab in the fridge", then exit.
1. **Rows.** Items whose bottoms lie within `row_gap_m` of each other share a row; rows top to
   bottom, items left to right as the user sees them. The first row shown is the one closest to the
   arm, its middle item selected.
1. **Choosing.** The feed shows every item of the row boxed, the selected one highlighted, "Row 1
   of 2" and joystick hints; the panel shows **Grab**, **Exit** and **Stop**. Each label says the
   grab the item gets: "cup: blue handle" only for the drinking cup (a blue handle seen beside it
   in the scan image, handle_label.py), "cup" for any other. A flick left/right moves the
   selection; up/down moves to the next row; a tap on an item's box on the feed selects it. With `row_views: "pan"` (the default) the
   arm stays still: the feed is the scan image that shows the row best, cropped round the row and
   centred on the selected item (at most `pan_max_zoom`), and each flick only changes the crop.
   With `pan_live` (the default) it is the live wrist frame instead, the row's boxes and the crop
   reprojected on it every frame from the camera's pose at the frame's stamp, so a twitch shows; the
   scan image when the frame or its TF is over `feed_live_max_age_s` (1 s) old or a box leaves the
   frame. With `row_views: "move"` every row's view
   (camera level, centred on its items, far enough back to fit them) is planned right after the
   scan and a row change executes it; a row that can't be planned is skipped ("Can't reach the
   bottom row"), and each row reached is detected again (an item not seen again is dropped).
   Holding the stick past the last item in any direction for `exit_hold_s` exits, with a countdown
   on the feed.
1. **Grab** (panel): grab_mode "grasp", the item is grabbed (a can by grab_container's
   `grab_can`, a cup by its handle with the drinking task's grasp, a food container by microwave_grab's take-out; "Grab" below) and held lifted in the
   fridge; grab_mode "view", the camera moves level and centred on it, `grab_standoff_m` from its
   face. Refused before anything moved ("Can't reach the cup"): choose again. The run ends there,
   the arm holding, the base released to `IDLE` (the joystick does not
   drive). The item is in the result and on `~/selected_item` (latched). The action is
   `sticky_followup`: the fridge stays selected for the drinking task's grab.
1. **Exit** (an edge held, the panel's Exit, nothing to grab): the arm goes to the driver's
   `home_preset` (planned). Once the stick has been centred for `centred_s` ("Let go of the joystick
   to drive" on the feed), the base is released and sent `ENABLE`: the joystick drives again.
1. **Stop** (the panel's Stop, a cancel, an e-stop, the base leaving `SHARED`): the arm holds where it
   is, the base is released to `IDLE`, and driving is NOT re-enabled.

Every move is planned by cuRobo with the fridge's carcass, its cabinet and the open door with its
bins in its world (`obstacles`: boxes on the held front, cleared when the run ends) and run by
the driver as planned. Only a start inside cuRobo's joint-limit margin is first turned out of it by
a small direct joint move (`unwind_limits`), not collision-checked.

The arm moves only with `allow_execute:=true` on the node; otherwise the action is offered greyed
out and refused. Someone stands at the e-stop whenever `allow_execute` is on. Progress goes to the
orchestrator at least every `progress_period_s` (it cancels a run silent for 120 s).

Without the UI (standalone, the twin), `~/ui_button` (`std_msgs/String`: `grab`, `exit` or `stop`)
does what the panel's buttons do.

A grab refused or failed at the item's pre-look holds the arm there: the feed and the panel say
why in one line with the fix, and the panel offers `retry`, `adjust` (the stick drives the chair,
then Retry) and `back_out` (also on `~/ui_button`; a tap on the item is Retry, the stick forward
Adjust, held sideways Back out). Every refusal or failure writes `/tmp/fpm_fail/<stamp>_<item>/`
(`reason.txt`/`.json`, `wrist.png`, `scan.json`/`.png`, `state.json`, `paths.json`,
`strategy.json`, `log.txt`); the newest 50 are kept.

## Publishes

| Topic                                | Type                                           | Rate                              | Meaning                                                                                                                                                                       |
| ------------------------------------ | ---------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/fridge_peering_mode/status`        | `std_msgs/String`                              | 1 Hz                              | Health topic (the engine's JSON status)                                                                                                                                       |
| `/fridge_peering_mode/selected_item` | `rammp_perception_interfaces/ObjectDetections` | per Grab (latched)                | The grabbed item: one object, `pose` its 3D box's centre in `arm.frame` (axes x into the fridge, y left, z up), `size` its extents, `box` on the wrist image at the grab pose |
| `/tf`                                | `tf2_msgs/TFMessage`                           | `front_tf_hz` while fresh         | `arm.frame` → `fridge_front_frame`: the live fridge front                                                                                                                     |
| `/rammp/drive_command`               | `rammp_base_interfaces/DriveCommand`           | 2 Hz until answered (best effort) | `REQUEST_SHARED` at the start, `REQUEST_DISABLE` at the end, `REQUEST_ENABLE` on an exit's hand-back                                                                          |

The wrist feed goes to the UI bridge's overlay topic through `ctx.publish_overlay_image`.

## Subscribes

| Topic                                            | Type                                           | Required           | Meaning                                                                                               |
| ------------------------------------------------ | ---------------------------------------------- | ------------------ | ----------------------------------------------------------------------------------------------------- |
| `/tf`, `/tf_static`                              | `tf2_msgs/TFMessage`                           | yes                | The arm, the wrist camera (`camera_frame`) and the scene camera frames                                |
| `/rammp/mib/status`                              | `rammp_base_interfaces/MibStatus`              | with `base_shared` | The base's state (best effort)                                                                        |
| `/base/control_status`                           | `rammp_common_interfaces/ControlStatus`        | with `base_shared` | Whether the base is still this node's (generation, owner)                                             |
| `/rammp/joystick/xy_twist`                       | `rammp_peripheral_interfaces/XYTwist`          | yes                | The HMI joystick (`joystick_topic`, best effort, 30 Hz while `SHARED`): `x` (right) and `y` (up) only |
| `/perception/object_detections`                  | `rammp_perception_interfaces/ObjectDetections` | yes                | odom3d's tracked objects with 3D boxes (`front_detections_topic`): the fridge front                   |
| `/wrist_camera/color/image_raw`                  | `sensor_msgs/Image`                            | yes                | The wrist feed (`wrist_color_topic`), and SAM 3's image                                               |
| `/wrist_camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image`                            | yes                | Wrist depth aligned to colour: the items in 3D                                                        |
| `/wrist_camera/color/camera_info`                | `sensor_msgs/CameraInfo`                       | yes                | Wrist intrinsics                                                                                      |
| `/fridge_peering_mode/ui_button`                 | `std_msgs/String`                              | no                 | `grab`, `exit`, `stop`, `retry`, `adjust` or `back_out`: the panel's buttons without the UI           |

It calls SAM 3's `rammp_perception_interfaces/srv/Detect` (`sam3_service`) on `wrist_color_topic`,
cuRobo through `self.arm` (plan, update_scene), the driver's `go_to_preset` and trajectory action,
and with `base_shared` `/base/acquire_control` and `/base/release_control`
(`rammp_common_interfaces/srv/AcquireControl`, `ReleaseControl`).

## Orchestrator interface

Served under `/fridge_peering_mode/`, types from `rammp_orchestrator_interfaces`:

| Name                                  | Type                   | Meaning                                       |
| ------------------------------------- | ---------------------- | --------------------------------------------- |
| `/fridge_peering_mode/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/fridge_peering_mode/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/fridge_peering_mode/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/fridge_peering_mode/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action                                                                      | Params | Result payload                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --------------------------------------------------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `look_inside_fridge` ("Look Inside Fridge", `sticky_followup`, on `fridge`) | none   | `ended` (`grab` or `exit`), `why` (`grab`; `edge_left`/`_right`/`_up`/`_down`, `exit_button`, `nothing_found`, `nothing_left`, `unreachable`), `rows`, `items`, `seconds`, `scan_s`, `first_row_s` (start to the first row shown), `row_moves` (s from each flick to the arm moving), `dropped` (rows not reachable), `front` (the held front: origin, normal, width, height in `arm_mount`). Grab: `selected_item` (`item_id`, `cls`, `score`, `center`, `size` (depth, width, height), `depth`, `lateral`, `height`, `bottom`, `box`, `stamp_ns`), `grab` (`camera_position`/`_quat`, `tool_position`/`_quat`, `wrist_box`). Exit: `driving` (`enabled`, or why not) |

Error codes: `bad_params`, `execution_disabled`, `base_not_shared`, `no_fridge` (no fridge front from
odom3d), `no_tf`, `refused` (a plan or motion refused: the message says why), `estopped`,
`control_taken`, `stream_closed`, `arm_error`. All are recoverable; each leaves the arm holding.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until the orchestrator
is up. `perception_classes: [fridge]`; the `fridge` capability claims the same class.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A deployment sets one
per robot with an `overrides:` entry in its profile. Write floats with a decimal point. The node
checks them at startup and refuses to start on a bad one.

| Name               | Default | Meaning                                                   |
| ------------------ | ------- | --------------------------------------------------------- |
| `use_orchestrator` | `true`  | `false` runs standalone: no registration, drive it by CLI |
| `mock`             | `false` | `true` skips hardware (the mock alternative sets it)      |

| Name            | Default |
| --------------- | ------- |
| `allow_execute` | `false` |

The wheelchair base (base_shared.py): with base_shared, the run puts it in SHARED first -- the joystick is then this node's and the chair stays still. Not SHARED within base_enter_timeout_s (s): base_shared_required refuses the run, else it runs, warned. Losing it mid-run (e-stop, another node's grant, MibStatus older than base_status_timeout_s) ends the run with the arm holding. Exit hands driving back (release, then ENABLE once the stick is centred) within base_hand_back_timeout_s, else leaves the base IDLE. base_profile: the DriveCommand's profile (0 = LOW; nothing here drives the base).

| Name                       | Default                 |
| -------------------------- | ----------------------- |
| `base_shared`              | `true`                  |
| `base_shared_required`     | `true`                  |
| `base_owner_id`            | `"fridge_peering_mode"` |
| `base_enter_timeout_s`     | `3.0`                   |
| `base_status_timeout_s`    | `1.5`                   |
| `base_hand_back_timeout_s` | `5.0`                   |
| `base_profile`             | `0`                     |

Frames: /ee_state reports driver_ee_frame (the flange); camera_frame (the wrist camera's optical frame, rigid to it) is what is placed, level and upright. up_axis of up_frame is world up; scene_forward_axis of base_frame the robot's forward (the fridge front's normal).

| Name                  | Default                              |
| --------------------- | ------------------------------------ |
| `base_frame`          | `"arm_mount"`                        |
| `driver_ee_frame`     | `"arm_end_effector_link"`            |
| `camera_frame`        | `"wrist_camera_color_optical_frame"` |
| `static_tf_timeout_s` | `5.0`                                |
| `up_frame`            | `"arm_mount"`                        |
| `up_axis`             | `"+z"`                               |
| `scene_forward_axis`  | `"+x"`                               |

The fridge front (fridge_front.py): odom3d's (rammp-perception/odom3d) tracked 3D box of the best front_class object (has_pose, score >= front_min_score) on front_detections_topic, its front plane: level normal front_normal ("robot_forward": scene_forward_axis of base_frame; "box_face": the box's level face axis nearest it; "from_arm"), at the box's near extent along it, moved front_offset_m (m, + = into the fridge). Published as TF front_frame (parent arm.frame, z INTO the fridge, y down) at front_tf_hz while at most front_max_age_s (s) old. With front_source odom3d_unsafe, a run averages up to front_hold_frames estimates seen within front_hold_wait_s (s) and holds that; otherwise odom3d's fridge is only reported beside the measured front.

| Name                     | Default                           |
| ------------------------ | --------------------------------- |
| `front_detections_topic` | `"/perception/object_detections"` |
| `front_class`            | `"fridge"`                        |
| `front_min_score`        | `0.3`                             |
| `front_normal`           | `"robot_forward"`                 |
| `front_offset_m`         | `0.0`                             |
| `front_lateral_offset_m` | `0.0`                             |
| `front_fixed`            | `false`                           |
| `front_fixed_origin_m`   | `[0.0, 0.0, 0.0]`                 |
| `front_fixed_size_m`     | `[0.0, 0.0]`                      |
| `front_frame`            | `"fridge_front_frame"`            |
| `front_tf_hz`            | `10.0`                            |
| `front_max_age_s`        | `5.0`                             |
| `front_hold_frames`      | `5`                               |
| `front_hold_wait_s`      | `3.0`                             |

The front a run holds (front_measure.py). front_source "sam3_checked": one SAM 3 Detect on scene_color_topic with the fridge, door and interior prompts, lifted with the registered depth (scene_depth_topic) of its stamp: the door taken out, the 5th percentile of the fridge's points along forward (door closed: its face + front_door_face_ahead_m, m), cross-checked by the level plane facing the robot (the cabinet's face frame) in front_check_frames depth frames, looked for only round SAM 3's fridge and never on its door (yaw within front_check_yaw_deg of forward, deg) + front_check_plane_ahead_m (m); more than front_max_disagreement_m (m) apart refuses the run with nothing moved; a depth check that finds the face in too few frames is a warning in the report (12-08 night: within 15 cm is enough to find the items). The front's normal is forward; its width and height the fridge's fridge_width_m x fridge_height_m (m, the ARCTIC CHEF's body, taped). Its lateral centre: door open, the middle of the opening's rim (the interior's outline cast onto the front plane, both sides, where the body's face is seen beside it); door closed, the middle of the door's face edges. It is checked by the body's outer edge on the side away from the door (door open) or by each door edge (closed), + or - fridge_width_m / 2; a gap over front_max_lateral_disagreement_m (m), or no check, is a warning in the report, not a refusal; no lateral centre at all refuses. Of several door detections only the best may take back the fridge's pixels in its box. The report (`front.measured` in the result) has `lateral_m`, `lateral_from` (`opening`, `door`), `lateral_checks_m`, `lateral_gap_mm`, `edges_m` and `odom3d_lateral_m`. "odom3d_unsafe": odom3d's box front as before (85-417 mm toward the robot on the chair: only for a fridge the arm can't reach).

| Name                               | Default                             |
| ---------------------------------- | ----------------------------------- |
| `front_source`                     | `"sam3_checked"`                    |
| `scene_color_topic`                | `"/scene_camera/color/image_raw"`   |
| `scene_depth_topic`                | `"/scene_camera/depth/image_raw"`   |
| `scene_camera_info_topic`          | `"/scene_camera/color/camera_info"` |
| `front_fridge_prompt`              | `"refrigerator"`                    |
| `front_door_prompt`                | `"refrigerator door"`               |
| `front_interior_prompt`            | `"refrigerator interior"`           |
| `front_door_face_ahead_m`          | `0.0505`                            |
| `front_check_plane_ahead_m`        | `0.055`                             |
| `front_check_frames`               | `15`                                |
| `front_check_yaw_deg`              | `5.0`                               |
| `front_max_disagreement_m`         | `0.15`                              |
| `front_max_lateral_disagreement_m` | `0.15`                              |
| `front_live_confirm`               | `true`                              |
| `fridge_width_m`                   | `0.4477`                            |
| `fridge_height_m`                  | `0.8262`                            |

The wrist camera (depth ALIGNED TO COLOUR) and SAM 3 (sam3_service, Detect). The feed: the wrist colour image with everything drawn on it (the demo's UI toolkit, shared/ramms_ui_tools), on the UI at ui_overlay_hz (0: none), drawn in a worker process (feed_draw_worker; false: in the engine's process, where its frames waited on the engine's busy threads: 50-60 ms, spikes of 400 ms), with gold sparkles along the edges the scan line passes (feed_scan_sparkles; drawn only in the worker).

| Name                      | Default                                            |
| ------------------------- | -------------------------------------------------- |
| `sam3_service`            | `"/perception/sam3/detect"`                        |
| `wrist_color_topic`       | `"/wrist_camera/color/image_raw"`                  |
| `wrist_depth_topic`       | `"/wrist_camera/aligned_depth_to_color/image_raw"` |
| `wrist_camera_info_topic` | `"/wrist_camera/color/camera_info"`                |
| `ui_overlay_hz`           | `24.0`                                             |
| `ui_overlay_aspect`       | `1.0`                                              |
| `ui_overlay_height_px`    | `720`                                              |
| `feed_draw_worker`        | `true`                                             |
| `feed_scan_sparkles`      | `true`                                             |

Items (items.py): SAM 3's item_prompts above item_sam3_threshold, each prompt's detections of the item class at the same place in item_prompt_classes (shown on the feed and in the result); each mask eroded item_mask_erode_px, its depth (the median of the scan_depth_frames frames nearest the image) within item_depth_range_m (m). An item's face must be item_min_depth_m (m) behind the held front (in front of it: the door's bins), its centre within item_outside_margin_m (m) of the body's sides, top and bottom; two closer than item_merge_m (m) are one. A can is item_can_diameter_m (m) wide and deep (its axis half that behind its measured face) and at least item_can_min_height_m (m) tall above its measured bottom: the mask's erosion and grazing edges read it smaller. Rows: bottoms within row_gap_m (m) of each other.

| Name                    | Default                                   |
| ----------------------- | ----------------------------------------- |
| `item_prompts`          | `["food container", "cup", "mug", "can"]` |
| `item_prompt_classes`   | `["food container", "cup", "cup", "can"]` |
| `scan_depth_frames`     | `3`                                       |
| `item_sam3_threshold`   | `0.4`                                     |
| `item_mask_erode_px`    | `2`                                       |
| `item_depth_range_m`    | `[0.1, 1.2]`                              |
| `item_min_depth_m`      | `0.0`                                     |
| `item_outside_margin_m` | `0.05`                                    |
| `item_merge_m`          | `0.05`                                    |
| `item_can_diameter_m`   | `0.066`                                   |
| `item_can_min_height_m` | `0.115`                                   |
| `row_gap_m`             | `0.08`                                    |

The look-at scan, scan_mode "lookat" (the default): the scan is ONE view. The wrist camera stays where it is (or moves at most lookat_max_shift_m when cuRobo can't plan the pure rotation) and turns to look at the fridge, upright; one SAM 3 detect there, its phases' times logged in one line. lookat_target "ahead" (the default): the fridge square with the chair, the wrist looking straight along the chair's forward axis from where it is (shifted lookat_ahead_offset_m, + = left), at the held front's depth and height, so no fridge pose's lateral (the open door pulls it toward the hinge) sets the aim. "auto": the held front's centre (the opening's) with front_fixed; otherwise the orchestrator's last_pose of the goal's instance (odom3d's box, biased toward the open door), put in arm_mount by TF, and the held front's centre without one; "front" and "orchestrator" force one. A plan turning any joint more than lookat_max_joint_deg is rejected and the next candidate tried. Speed: planned at lookat_speed x arm.go_to_speed_scale, run so its largest joint peaks at lookat_joint_speed_rad_s (0 keeps the planned pace; logged). Every other free cuRobo move (go-to, home, the approach's intermediate, the take-out's approach and exit, the cup's move to its pre-grasp) runs at curobo_speed_scale of its planned speed (0.6, the microwave capability's CUROBO_SPEED; arm.go_to_speed_scale, 0.3, before); the look-at's reverse home at the look-at's own pace. Exit: within lookat_home_tol_deg (every joint) of where the look-at ended, a tiny move onto it, then the look-at trajectory in reverse; otherwise, or when that fails, the home preset, then the camera lookat_backoff_m straight back out of the fridge and the preset again. Needs row_views "pan". scan_mode "views": the overview / per-height views below. grab_execute false: Grab plans the grab view and logs it; the arm does not move. lookat_level: the wrist camera's horizon kept level through the look-at and its reverse (level.py: the goal joints by a local IK from where the arm is, planned by cuRobo, then J7 turned at each waypoint to cancel the camera's roll; the roll before and after logged); cuRobo's HOLD_LEVEL can't do it (it pins the tool's whole tilt, and the look-at pitches the camera). lookat_cache (lookat_cache.py; the guarded, levelled look-at of approach_enabled): the look-at's trajectory is kept on the node, and the next look-at sends it again with no goal ranking and no cuRobo plan when it is still the same look-at: the arm within lookat_home_tol_deg and move_guard's 0.03 rad of its start on every joint, the target and the camera's start within lookat_cache_tol_m of the kept ones, its end camera within lookat_cache_tol_m of the same candidate with its optical axis within lookat_cache_tol_deg of the target, every fridge box's corners within lookat_cache_tol_m of where they were when cuRobo planned it (under cuRobo's 2 cm world padding), the tool's cylinder clear of this run's boxes, and the move guard's body check passing its whole path. Any check failing: the full look-at, as without it; one log line says which. lookat_early (lookat_early.py; Alex 12-09): with a kept look-at whose start checks pass (the arm at its start, the same speed, no joint past lookat_max_joint_deg), the move guard's body check of its path runs and the trajectory is sent as soon as the front's depth frames are captured, while the front's SAM 3 still works. The front, once measured, checks it before the scan uses it: the fridge's boxes at once in the node, then every lookat_cache check above in the scan. A disagreement holds it (the driver stops the trajectory where it is), takes the arm back to its start by a guarded cuRobo plan and runs the full look-at. SAM 3's frame stamped after the frames the move was sent on: held and the front measured again with the arm still. A failure, a refusal or a cancel holds it where it is.

| Name                       | Default    |
| -------------------------- | ---------- |
| `scan_mode`                | `"lookat"` |
| `lookat_max_shift_m`       | `0.1`      |
| `lookat_speed`             | `0.5`      |
| `lookat_joint_speed_rad_s` | `0.6`      |
| `curobo_speed_scale`       | `0.6`      |
| `lookat_max_joint_deg`     | `90.0`     |
| `lookat_target`            | `"ahead"`  |
| `lookat_ahead_offset_m`    | `0.0`      |
| `lookat_home_tol_deg`      | `3.0`      |
| `lookat_backoff_m`         | `0.1`      |
| `lookat_level`             | `true`     |
| `lookat_cache`             | `true`     |
| `lookat_early`             | `true`     |
| `lookat_cache_tol_m`       | `0.01`     |
| `lookat_cache_tol_deg`     | `2.0`      |
| `grab_execute`             | `true`     |

The scan, scan_mode "views" (poses.py, pan.py): first one overview, the camera at scan_across (a fraction across from the left as seen from the robot) and scan_overview_down (a fraction down from the top), at the first of scan_overview_standoffs_m (m in front of the held front) from which it sees the front's width and scan_overview_span_m (m) of its height (the shelves) at scan_overview_inset_m (m) behind it. No overview that plans: one view per scan_heights (fractions down from the top) at scan_standoffs_m (m). Where cuRobo can't plan a view, every scan_height_offsets_m (m, + = up) with every standoff, in order. scan_settle_s (s) still before each SAM 3 detect (and each re-detect).

| Name                        | Default                  |
| --------------------------- | ------------------------ |
| `scan_overview_standoffs_m` | `[0.45, 0.5, 0.55, 0.6]` |
| `scan_overview_span_m`      | `0.5`                    |
| `scan_overview_inset_m`     | `0.05`                   |
| `scan_overview_down`        | `0.5`                    |
| `scan_heights`              | `[0.3, 0.7]`             |
| `scan_across`               | `0.6`                    |
| `scan_standoffs_m`          | `[0.1, 0.2]`             |
| `scan_height_offsets_m`     | `[0.0, 0.1, -0.1]`       |
| `scan_settle_s`             | `0.3`                    |

A row's view, row_views "pan" (the arm stays still, a flick only changes the part of the scan image shown): the scan image that shows the row best, cropped to the image's aspect round the row's items with pan_margin (a fraction of the image's width) round them, at most pan_max_zoom times zoomed in, centred on the selected item; pan_live: the live wrist image instead, the boxes and the crop reprojected on it every frame (the camera's pose at the frame's stamp), the scan image when the newest frame TF has a pose for is over feed_live_max_age_s (s) old or a box leaves it (back to live after 2 fresh frames in a row). pan_twitch (scan_mode "lookat"): on each selection the arm turns the camera toward the item (30% of the way, at most pan_twitch_max_deg, level) at pan_twitch_speed (deg/s) and holds it there while the feed pans; each item's goal is precomputed after the scan and checked once by cuRobo, a newer selection cancels the move in flight, and home and grab first return the arm to the look-at's end (twitch.py). row_views "move" (the arm moves for each row): level, centred on its items, between view_standoffs_m (m) from the nearest item's face, far enough to fit them all with view_margin_m (m) round them. Grab: the camera level and centred on the selected item, grab_standoff_m (m) from its face. Exit: the driver's preset home_preset (scan_mode "lookat": the look-at in reverse first, then the preset unless every joint is within home_tol_deg of home_joints_rad, a copy of rammp-deployments' arm_presets.yaml presets.home; empty: always the preset; with approach_enabled, cuRobo's plan_to_joints to home_joints_rad, body-checked, instead of the preset, which the driver plans unseen: docs/shelf_view.md). lookat_seed_joints_rad: with approach_enabled, the look-at's local IK also starts from these joints and from home_joints_rad, J1 held, so its goal stays on the arm's branch, clear of the armrest (a look-at that cleared the bracket by 80 mm; empty: none). redetect ("move" only): each row reached is detected again; a known item with no detection within redetect_match_m (m) is dropped.

| Name                     | Default                                                       |
| ------------------------ | ------------------------------------------------------------- |
| `row_views`              | `"pan"`                                                       |
| `pan_max_zoom`           | `2.0`                                                         |
| `pan_margin`             | `0.05`                                                        |
| `pan_live`               | `true`                                                        |
| `feed_live_max_age_s`    | `1.0`                                                         |
| `pan_twitch`             | `true`                                                        |
| `pan_twitch_max_deg`     | `4.0`                                                         |
| `pan_twitch_speed`       | `15.0`                                                        |
| `view_standoffs_m`       | `[0.2, 0.45]`                                                 |
| `view_margin_m`          | `0.03`                                                        |
| `grab_standoff_m`        | `0.3`                                                         |
| `home_preset`            | `"home"`                                                      |
| `home_joints_rad`        | `[0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785]` |
| `home_tol_deg`           | `2.0`                                                         |
| `home_at_start`          | `true`                                                        |
| `lookat_seed_joints_rad` | `[0.5271, -1.9565, 3.2638, -2.1817, -0.0855, -1.2287, 1.494]` |
| `redetect`               | `true`                                                        |
| `redetect_match_m`       | `0.06`                                                        |

The joystick (gestures.py): rammp_peripheral_interfaces/XYTwist on joystick_topic (best effort), x (+ = right) and y (+ = up); a sample older than joystick_timeout_s (s) is none. A step fires when the dominant axis crosses flick_fire and re-arms under flick_rearm; held exit_hold_s (s) toward a side with no next item, it exits; driving is handed back once the stick has been within centred_max of centre for centred_s (s).

| Name                 | Default                      |
| -------------------- | ---------------------------- |
| `joystick_topic`     | `"/rammp/joystick/xy_twist"` |
| `joystick_timeout_s` | `0.25`                       |
| `flick_fire`         | `0.5`                        |
| `flick_rearm`        | `0.2`                        |
| `exit_hold_s`        | `1.5`                        |
| `centred_max`        | `0.05`                       |
| `centred_s`          | `0.5`                        |

Progress to the orchestrator at least this often (s; it cancels a run silent for 120 s).

| Name                | Default |
| ------------------- | ------- |
| `progress_period_s` | `5.0`   |

A move whose start is inside cuRobo's joint-limit margin (START_IN_LIMIT_MARGIN) is retried once after turning only those joints unwind_extra_rad (rad) past the margin, by a slow direct joint trajectory (not collision-checked; refused if it needs > unwind_max_rad).

| Name               | Default |
| ------------------ | ------- |
| `unwind_limits`    | `true`  |
| `unwind_extra_rad` | `0.05`  |
| `unwind_max_rad`   | `0.25`  |

CuRobo plans every move round the fridge (obstacles.py): boxes on the held front for the body's carcass, open at the front, the cabinet round it and the open door with its bins. Sizes (m) from demo-twin ws11-fridge/scene/fridge_cabinet.yaml (ARCTIC CHEF in its cabinet): body depth without the door (taped), wall (estimated), the cabinet's gap to the body (taped: (cavity 0.5112 - door 0.4477) / 2), its wall (taped), its rail this far above the body (estimated), its face frame this far in front of the body (door slab + inset, estimated). The door: hinge on this side as seen from the robot, open this far (deg, 0 = closed), its width (taped), depth with the bins (estimated), slab in front of the body when closed (taped) and the hinge pin this far behind the slab's face (taped). For the 12-09 demo the door is modelled folded flat back (`door_open_deg` 180; 95 was its measured opening), and `model_door` false leaves the door out of the model and `model_shelves` false leaves the measured shelves out (Alex: the rows refused grasps in free space). `approach_direct` (the grab pipeline, docs/grab-pipeline-spec.md): Grab sends the item's move out on the route planned and body-checked after the scan (routes.py), its strategy grasps (strategies/); false: the corridor approach below. The back wall is measured at the look-at (the deepest dense surface of the wrist depth inside the opening, outside the items' masks, on its near side) and logged beside the model's; more than 2 cm from it, the measured one (at most 8 cm from the model) is used for every box from then on (the aim, the line, the grab, the way back). Whichever wall is in use, the grab moves it back behind the selected item's back + 1 cm, at most 8 cm behind the model's; logged. It never moves the wall for the gripper: when a can's open gripper at the push's end (measured on its meshes along the fridge's normal) would come nearer the wall than 1.5 cm, the grasp is pulled back along the approach (`grab_can_depth_m` less, at least -0.01: the pads on the can's axis); nearer than that allows, refused; logged.

`cavity_shadow` (cavity_fit.py, cavity_shadow.py; off): the fridge's interior fitted to the wrist depth as a box, beside the run and read by nothing. Only the shape is assumed (upright walls, the side walls parallel, the back wall square to them); the yaw, the back wall and the width are fitted from above in the arm's frame: a ray that ends on a wall supports the box, a ray that passes through one contradicts it. A thread takes the scanner's depth at `cavity_shadow_hz` while the camera looks into the fridge the front describes, uses a frame only when the camera has moved since the last one it used, logs the box with what it stands on (a side wall counts only when seen at 20 deg or steeper: the stereo depth puts a grazing wall 15-35 mm inside where it is) and its difference from the model the run moves on (the front, `obstacle_body_depth_m`, `obstacle_wall_m`, `fridge_width_m`), and records a track and one depth frame a second (at most 60) under `cavity_shadow_dir`/<start time> ("": no record) for tools/cavity_replay.py. It restarts when the front moves or the rays contradict the box; an error in it is logged once and stays in it.

| Name                       | Default             |
| -------------------------- | ------------------- |
| `obstacles`                | `true`              |
| `obstacle_body_depth_m`    | `0.3683`            |
| `obstacle_wall_m`          | `0.04`              |
| `obstacle_cabinet_gap_m`   | `0.0318`            |
| `obstacle_cabinet_wall_m`  | `0.0476`            |
| `obstacle_cabinet_top_m`   | `0.06`              |
| `obstacle_cabinet_front_m` | `0.0545`            |
| `door_hinge_side`          | `"left"`            |
| `door_open_deg`            | `180.0`             |
| `approach_direct`          | `true`              |
| `cavity_shadow`            | `false`             |
| `cavity_shadow_hz`         | `5.0`               |
| `cavity_shadow_dir`        | `"/tmp/fpm_cavity"` |
| `model_shelves`            | `false`             |
| `model_door`               | `false`             |
| `arm_left_wall_y_m`        | `0.30`              |
| `door_width_m`             | `0.4477`            |
| `door_depth_m`             | `0.10668`           |
| `door_slab_m`              | `0.0445`            |
| `door_pin_behind_face_m`   | `0.019`             |

Approach and retreat (approach.py, base_follow.py; docs/shelf_view.md "Approach and retreat"). Off by default; the arm and the chair move only with allow_execute.

| Name                              | Default        | Meaning                                                                                                                                                                                                                                                                                                                               |
| --------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `approach_enabled`                | `true`         | Grab starts an approach (docs/shelf_view.md, "Approach and retreat") instead of the planned move in front of the item                                                                                                                                                                                                                 |
| `approach_chair`                  | `true`         | the chair phase: the stick drives the chair (forward / back) with the gripper held in the room (needs the base held in SHARED). False: no chair motion at all; the grab runs straight from the intermediate (it must reach from there) and the arm comes back by the grab's own joints reversed, then the line's                      |
| `approach_speed_mps`              | `0.1`          | the gripper's speed to the intermediate (by itself), and the retreat's at full stick (m/s, at most 0.15)                                                                                                                                                                                                                              |
| `approach_accel_mps2`             | `0.3`          | its acceleration (m/s²)                                                                                                                                                                                                                                                                                                               |
| `approach_deadzone`               | `0.15`         | stick y under this: no motion (the chair, or the retreat)                                                                                                                                                                                                                                                                             |
| `approach_start_out_m`            | `0.15`         | the intermediate ends with the tool this far in front of the front                                                                                                                                                                                                                                                                    |
| `approach_pregrasp_m`             | `0.1`          | unused by the revised flow (the stick-driven allocation's pre-grasp)                                                                                                                                                                                                                                                                  |
| `approach_height_offset_m`        | `0.0`          | unused by the revised flow                                                                                                                                                                                                                                                                                                            |
| `approach_grab_ready_m`           | `0.03`         | Grab is offered with the tool within this of the intermediate, the chair in the window and still                                                                                                                                                                                                                                      |
| `approach_clear_m`                | `0.08`         | pulling back, the chair reverses once the tool is this far out of the front                                                                                                                                                                                                                                                           |
| `approach_reach_handoff_m`        | `0.6`          | the intermediate ends no further than this level distance from the arm's base axis                                                                                                                                                                                                                                                    |
| `approach_reach_max_m`            | `0.68`         | the arm never reaches further                                                                                                                                                                                                                                                                                                         |
| `approach_blend_m`                | `0.05`         | unused by the revised flow (the stick-driven allocation)                                                                                                                                                                                                                                                                              |
| `approach_base_speed_mps`         | `0.15`         | the chair's speed at most backing out (m/s, at most 0.15) until the item is clear; the drive-in follows the stick as in ENABLED, capped at 0.15 m/s; chair_fence.py caps both further near the stop                                                                                                                                   |
| `approach_base_accel_mps2`        | `0.08`         | the chair's commanded ramp (m/s²)                                                                                                                                                                                                                                                                                                     |
| `approach_drive_limits`           | `false`        | the drive-in's 0.15 m/s cap, slow-down and stops (pre-grasp distance, short of contact) and the back-out's cap; false: the stick drives the chair as in normal operation (the back-out turning and forward too), the user stops it, Grab offered once still within the grab's reach                                                   |
| `approach_auto_grab`              | `true`         | one Grab press (the menu's): the drive-in grabs by itself once the chair is driven into the grab's window and stopped; the panel and the feed say how far forward (a live gauge) and how far at most                                                                                                                                  |
| `approach_grab_range_m`           | `0.05`         | the grab's window depth (m): from the pre-grasp distance (or short of contact) this far back, never short of where the grab reaches                                                                                                                                                                                                   |
| `approach_base_max_m`             | `0.40`         | the chair never drives further than this from where it started                                                                                                                                                                                                                                                                        |
| `approach_trim_margin_m`          | `0.03`         | unused by the revised flow (the chair goes anywhere in shelf_grab.can_reach's window)                                                                                                                                                                                                                                                 |
| `approach_chair_margin_m`         | `0.08`         | the chair's footprint kept this far off the cabinet and the open door                                                                                                                                                                                                                                                                 |
| `approach_chair_boxes_m`          | gen_1_5's      | the chair's footprint: 6 numbers per box (x0, x1, y0, y1, z0, z1) in arm.frame                                                                                                                                                                                                                                                        |
| `approach_max_yaw_deg`            | `15.0`         | the chair may not drive when turned further than this from the fridge's front                                                                                                                                                                                                                                                         |
| `approach_track_stop_m`           | `0.03`         | the tool this far off its reference stops the approach                                                                                                                                                                                                                                                                                |
| `approach_force_stop_n`           | `12.0`         | the tool's force this far off its start stops it                                                                                                                                                                                                                                                                                      |
| `approach_max_joint_turn_deg`     | `120.0`        | any joint turned this far in one approach stops it                                                                                                                                                                                                                                                                                    |
| `approach_corridor_clear_m`       | `0.02`         | the arm's least clearance to the fridge's boxes (the door included) over the intermediate and the fold, checked before anything moves                                                                                                                                                                                                 |
| `approach_exit_speed_mps`         | `0.05`         | the automatic back-out after an exit or a refusal                                                                                                                                                                                                                                                                                     |
| `approach_retreat_clear_m`        | `0.1`          | the retreat with the chair: the held item and the fingertips this far out of the front (odometry) before the carry starts, without stopping                                                                                                                                                                                           |
| `carry_speed_mps`                 | `0.2`          | the carry home's tool speed (m/s) with a can or a food container (Alex 12-09, a trial; 0.10 before); its joints at most 0.65 rad/s. Logged with each carry, with the share of its time each limit binds                                                                                                                               |
| `carry_speed_cup_mps`             | `0.2`          | the same for the drinking cup (0.15 if it sloshes); its joints at most 0.4 rad/s                                                                                                                                                                                                                                                      |
| `carry_accel_mps2`                | `0.35`         | the carry's tool acceleration cap (m/s^2): trapezoid ramps from rest, to rest and wherever the binding limit changes                                                                                                                                                                                                                  |
| `approach_forearm_box_m`          | gen_1_5's      | the user's near forearm and hand on the armrest (cuRobo's person layer has no arms): centre x, y, z, size x, y, z per box (m, arm_mount); every approach and grab move keeps `approach_forearm_goal_min_m` off it, or, starting nearer, its start's distance less 5 mm. Default 37 x 9 x 8 cm at (-0.327, -0.0175, 0.388), the twin's |
| `approach_forearm_goal_min_m`     | `0.045`        | the user's forearm's floor (m), the one forearm knob: no move comes nearer, no goal is nearer; a move starting nearer comes no nearer than its start less 5 mm. The look-at's goals at least 1 cm past it rank by camera shift, then joint travel; the chosen goal's distance is logged                                               |
| `approach_route_fast_mps`         | `0.16`         | the move out's tool speed (m/s) where the arm is 25 cm or more from the person and the forearm; linear from 0.12 at 15 cm. The last 15 cm onto the item at most 0.10 whatever this is. Logged with each route. At most 0.16 (Alex 12-09: the microwave capability's `arm.cart_speed`)                                                 |
| `approach_route_fast_joint_rad_s` | `0.85`         | the move out's joint speed (rad/s) on the same ramp, from 0.4 at 15 cm; 0.4 the last 15 cm onto the item. At most 0.85 (the microwave's `arm.joint_speed`)                                                                                                                                                                            |
| `approach_base_frame`             | `"base_link"`  | the chair's frame (its forward axis: the chair's travel)                                                                                                                                                                                                                                                                              |
| `approach_odom_topic`             | `"/base/odom"` | the chair's odometry                                                                                                                                                                                                                                                                                                                  |

Grab (`shelf_grab.py`), grab_mode "grasp" (the default): a can is grabbed by grab_container's `grab_can`
(PR #142: cuRobo to the pre-grasp as a joint goal, a streamed straight push with a 12 N stop, the fingers rolled for a
side grip, a gentle bounded close, a streamed raise), a food container by microwave_grab's take-out (PR #146: cuRobo to
a pre-grasp on the line in, the gripper set on the way, the straight line in under position control (#146's validated
Gen 1.5 setting), the close over and under the brim, a short lift), with the shelf standing in for the oven's glass. Both end holding the item lifted in the fridge,
for the joystick's retreat: neither goes home. grab_mode "view": the camera stops level in front of the item,
`grab_standoff_m` from its face. `grab_execute` false: the grab is planned and logged, nothing moves.

Grab ready (`shelf_grab.can_reach`): the grasp point within `grab_reach_min_m` .. `grab_reach_max_m` (m, level) of the
arm's base, and room over the item to lift it. A can: the tool `grab_can_depth_m` (m) along the approach (#142's,
80 deg from vertical along the fridge's normal) and `grab_can_lateral_m` (m) to its left of the item's centre (`grab_can_scene_offset_m`, in, left, up of the front in m, moves the can and the fridge's model together instead: Alex's float correction, 12-09 run 16);
(+: past its axis) raised `grab_raise_m` (m, at most 0.02: enough to leave the shelf), refused with less room than
that plus `grab_headroom_margin_m` (m) under the shelf over it, or a raise under `grab_min_raise_m` (m). The push in is
guarded: the tool's force more than `grab_palm_contact_n` (N) off its start within the push's last 3 cm is the palm on
the can, taken as arrived (the stream stops, the gripper closes); #142's 12 N stop before that is a failure. The push
and raise are checked against the gripper's true size (its collision meshes' convex hulls, the arm's links as cuRobo's spheres
without their buffer; within 0.1 mm of the twin) with 1 cm to the fridge's boxes; cuRobo's planned move to the pre-grasp keeps its 3 cm. A food container: the tool `grab_brim_height_m` (m) over its shelf (an item more than
`grab_brim_tol_m` shorter is refused), `grab_container_depth_m` (m) along the line in from its face, the hand pitched
`grab_container_pitch_deg` nose-down, the gripper at `grab_container_grip_open`, the pre-grasp
`grab_container_reach_in_m` (m) back, lifted `grab_container_lift_m` (m). A close to `grab_container_empty_grip` or
more (0 open .. 1 closed; the twin's empty close reads 0.983, #146's hardware close on its 3.8 mm brim 0.935) is a miss:
the gripper reopens to `grab_container_grip_open`, nothing is lifted, and the grab backs out and ends `grab_failed`. Its
lines in the fridge kept
`grab_container_clear_min_m` (m) off the fridge's and the shelves' boxes in PyBullet, with the fingers at `grab_container_grip_open` and closed, then at the opening the gripper reports at the pre-grasp, as #146's cavity take-out checks them (the brim at 6 cm and the 20 deg pitch leave 9 mm at 0.5; fully open, the lower fingertip would be 5.7 mm into the shelf). The shelf under the item and the
one over it are boxes `grab_shelf_thickness_m` (m) thick; in cuRobo's world each is moved `grab_curobo_shelf_clear_m`
(m) away from the item (cuRobo's gripper spheres reach past the hull). A can's pre-grasp is #142's IK solution nearest
the arm's joints (where the approach left it), with J2 at most `grab_pre_j2_max_deg` (deg) instead of #142's -40, and
within #142's 100 deg of every joint; it is solved in a process of its own and refused after `grab_ik_timeout_s` (s). The
same process follows #142's push and raise from it as joint paths (its `route_check`): when J6 comes within
`grab_min_wrist_deg` (deg) of 0, the wrist singularity of the driver's Cartesian `ee_twist`, the push and the raise follow
those joints on `joint_velocity` (#142's checked mode) instead, if J5 and J7 swing at most `grab_wrist_swing_max_deg`
(deg) along them; otherwise the grab is refused before anything moves. The raise is cut to the highest (1 cm steps)
that keeps J4 at least `grab_min_elbow_deg` (deg) from straight all along (the arm stretched: the elbow singularity),
and refused under `grab_min_raise_m`. A can is grasped `grab_can_height_frac` (0.6) of its height above its bottom (the
shelf), or at the lowest height up to 0.7 (1 % steps, no IK) where the gripper fixed on the tool clears the pre-grasp search's own checks on it (its true size on the push, its cuRobo spheres 3 cm off cuRobo's boxes at a pre-grasp); the shelf boxes are built from the lower of the scan's and the last look's bottom.
The last look (`refine_item`, at Grab ready, the chair still): one wrist SAM 3 Detect with its depth; the item is the
nearest of its class (or a synonym: cup / mug / coffee cup / drink cup, can / soda can / drink can) within
`grab_refine_tol_m` (m) of where it was expected, else the grab is refused, nothing moved, with where the item should
have been on the image logged. Before it the camera is turned to look at the item (one planned move, reversed on the
way back). Every last look is saved to `grab_refine_debug_dir` ("" saves nothing): the frame with its detections and
the expected box, .png and .json.

A grab refused or failed at the pre-look recovers by itself first when `grab_recover_auto` is true (`recovery.py`,
`grab_recovery.py`; each way at most once in a grab, so nothing loops), saying in one line what happened and what the
robot does about it, and writing its decisions beside the failure's bundle (`recovery.json`): the item off where the
scan put it or not seen: one wrist look; one item of its class near the spot (the drinking cup: one with a blue handle
first) is grabbed where it is, several are numbered on the live feed for a tap or the stick (Pick on screen), none
moves the wrist camera to the best of a few views round the pre-look (ranked by how much of the item each is expected
to see: in the frame, not through a shelf, a wall or another item, not grazing; checked against the fridge, the items
and the user while the arm moves out) and looks once more. No pre-grasp from here: the chair's drive nearest 0 that the
strategy's reach model accepts (within the chair's room), driven with the drive-in (forward) or the stick (back), then
the grasp with no press. A close on nothing (`grab_container_empty_grip`, the can's too): reopened, its path reversed,
one look and one grasp more. A move out the body check refuses: the next of the route's variants, planned and checked
before Grab. Then the hold: Retry, Adjust, Back out (and Pick on screen; Carry home with an item in the fingers). Back
out with the gripper empty returns to choosing, not home. `false`: the hold at once.

A cup is the RAMMP drinking task's cup (the white tumbler with black straps, a blue handle and a bent straw), grasped by
its handle with the drinking task's own code (`rammp_drinking` 40697ba, run as a library: `cup_grab.py`). Its model:
the window's centre `grab_cup_handle_above_bottom_m` (m) over its bottom and its top, the straw's,
`grab_cup_height_m` (m) over it; the defaults are the cup in use as rammp-drinking `docs/snorlax-site.md` measured it
on 12-07 (0.058; 0.170, drinking's `drinking.mug.height_m`: the rim 0.144, the straw's end 0.164, plus 6 mm). Staging:
the cup on the top shelf, its axis 6-10 cm right of the fridge's centre, its handle pointing left as the user
sees it (its window facing the arm), the door open 95 deg. rammp-feeding's CAD cup (the twin's: 0.150, 0.270) needs
the fridge's floor and `grab_cup_reach_min_m` 0.82 instead (`docs/shelf_view.md`, "The cup"). At the last look one wrist SAM 3 Detect on drinking's handle prompts (`blue handle`, ...);
masks that are not 3-15 cm from the cup's axis are dropped (the blue bowl), the rest go to drinking's `handle.find`. The
handle's window must be turned within `grab_cup_turn_ok_deg` (deg, + anticlockwise from above) of facing the arm and
the cup to its right, else the grab is refused ("turn the cup so its handle points left"); no handle seen is refused
too (no can grasp for a cup). Drinking's pick, its own functions on this arm (`rammp_drinking/actions.py` at 40697ba), with
Snorlax's 12-07 site values: the fingers closed to 0.9, a cuRobo plan to 14.5 cm in front of the window (not to 20 cm
above it and straight down: the shelf over the cup), into the window at 0.04 m/s until the closed fingertips are 3 cm
off the handle's face, then at 0.010 m/s under the arm's force estimate (2.5 N back along the way in or across it
stops and backs out), the fingers opened to 0.0 at 0.2 speed and force so their outer faces lock on the window's posts,
drinking's seat bands judging where they stop (0.49-0.545 seated; otherwise closed and opened again in place up to 3
times, then 4 mm deeper or shallower, at most 3 depths and 8 mm; still not seated, they close, back out and the grab
fails), then straight up `grab_cup_lift_m` (m, at least `grab_raise_m`) at 0.08 m/s and drinking's held check. Grab ready: its
grasp point `grab_cup_reach_min_m` .. `grab_cup_reach_max_m` (m, level) from the arm's base, the gripper beside the
handle 1 cm clear of the open door's bins (or the left wall), and at least `grab_cup_height_m` + `grab_cup_lift_m` +
`grab_headroom_margin_m` (0.20 m) from the cup's shelf to the next one. Before the chair drives in, its window is
narrowed to where the grab itself finds a way in (`cup_grab.chair_stop`: `feasible` with the handle where the scan's
cup puts it, the lines at true size, cuRobo's goal test at pre in its spheres and the body check; the deepest depth
from the window's in 5 cm steps back); where none has one the approach is refused, with "move the cup N cm to the
right" when the cup moved right would have one. The grab tests every arm shape's pre in cuRobo's spheres before
planning to it. The panel's note names the reason: the staging hint, the user's forearm (its boxes only, not the arm's
forearm link), the user or the seat, or "Can't reach past the fridge's door". The cup's box in the checks: its axis from the
handle seen, its bottom the scan's, its body to the scan's top and the straw on to `grab_cup_height_m`. The lines are checked at true size with 1 cm to the fridge and
the shelves and no contact with the cup; the cuRobo plan and the lines against the user before anything moves.
`grab_cup_scene_offset_m` (m: up, left, out of the window, in the handle's frame) is the cup's float-demo correction
(`tools/float_offset.py`): the handle drinking's finder measured, the cup's box and the fridge's model all move by it
before the grasp is planned, as `grab_can_scene_offset_m` moves the can's scene. In the grab pipeline
(`strategies/cup.py`) the move ends `grab_cup_look_back_m` (m) further out than drinking's pre on the handle where the
scan's cup puts it, the tool already in the grasp's level orientation; the wrist camera looks there, the arm still.
A plain cup (no blue handle seen) is grabbed as a can (the can's strategy, label "cup") when its width across the
fridge is at most the can's 6.6 cm plus `grab_cup_as_can_extra_m` (m); a wider one gets no Grab button, and the scan's
log says why.

The grab pipeline's food container (`strategies/container.py`, not yet the Grab button's route): the pipeline's move
ends on the look, the wrist camera `grab_container_look_back_m` (m, level) out of the fridge from the brim's centre as
the scan placed it and `grab_container_look_up_m` (m) over it, lower when the shelf over the container would cut the
sight line to the brim's far edge (grab_container's view pose, `scene.view_pose`, with those two numbers).
grab_container's node finds the brim there (its YOLO brim detector and ring fit, through a `detect_brim` action proposed
to it; nothing moves). The brim point nearest the gripper, moved `grab_container_brim_offset_m` (m: in, left, up of the
front; a float demo's correction), is grabbed by grab_container's hybrid route (`grasp.grab`), its pre-grasp solved and
its push and raise checked as the can's are; a close to `grab_container_empty_grip` or more reopens the gripper before
the raise and fails the grab.

| Name                             | Default                   |
| -------------------------------- | ------------------------- |
| `grab_mode`                      | `grasp`                   |
| `grab_reach_min_m`               | `0.7`                     |
| `grab_reach_max_m`               | `1.15`                    |
| `grab_can_depth_m`               | `0.015`                   |
| `grab_can_lateral_m`             | `0.0`                     |
| `grab_min_raise_m`               | `0.01`                    |
| `grab_raise_m`                   | `0.015`                   |
| `grab_palm_contact_n`            | `5.0`                     |
| `grab_headroom_margin_m`         | `0.01`                    |
| `grab_shelf_thickness_m`         | `0.02`                    |
| `grab_curobo_shelf_clear_m`      | `0.02`                    |
| `grab_brim_height_m`             | `0.060`                   |
| `grab_brim_tol_m`                | `0.04`                    |
| `grab_container_depth_m`         | `-0.025`                  |
| `grab_container_pitch_deg`       | `20.0`                    |
| `grab_container_grip_open`       | `0.5`                     |
| `grab_container_reach_in_m`      | `0.3`                     |
| `grab_container_lift_m`          | `0.02`                    |
| `grab_container_clear_min_m`     | `0.005`                   |
| `grab_container_empty_grip`      | `0.97`                    |
| `grab_pre_j2_max_deg`            | `20.0`                    |
| `grab_ik_timeout_s`              | `30.0`                    |
| `grab_refine_tol_m`              | `0.05`                    |
| `grab_refine_debug_dir`          | `"/tmp/fpm_refine"`       |
| `grab_recover_auto`              | `true`                    |
| `grab_min_wrist_deg`             | `10.0`                    |
| `grab_wrist_swing_max_deg`       | `30.0`                    |
| `grab_min_elbow_deg`             | `20.0`                    |
| `grab_can_height_frac`           | `0.6`                     |
| `grab_cup_lift_m`                | `0.02`                    |
| `grab_cup_turn_ok_deg`           | `[-5.0, 35.0]`            |
| `grab_cup_reach_min_m`           | `0.6`                     |
| `grab_cup_reach_max_m`           | `1.1`                     |
| `grab_cup_handle_above_bottom_m` | `0.058`                   |
| `grab_cup_height_m`              | `0.17`                    |
| `grab_cup_scene_offset_m`        | `[0.008, -0.011, -0.005]` |
| `grab_cup_look_back_m`           | `0.05`                    |
| `grab_cup_as_can_extra_m`        | `0.01`                    |
| `grab_container_brim_offset_m`   | `[0.0, 0.0, 0.0]`         |
| `grab_container_look_back_m`     | `0.3`                     |
| `grab_container_look_up_m`       | `0.15`                    |

`self.arm` reads its `arm.*` parameters (listed in the fragment) once at startup and refuses
changes afterwards.
