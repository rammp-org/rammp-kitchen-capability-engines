# Fridge Peering Mode — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** TODO
**Tier:** experimental

## What it does

Looks inside an open fridge with the wrist camera and takes objects out of it.

`peer` gets the wrist camera in front of the fridge in up to three steps, then hands the camera to
the user's joystick:

1. **Scene homing.** With odom3d running, the arm moves the wrist camera `scene_front_standoff_m`
   in front of the fridge's front plane (`fridge_front_frame`), at `scene_box_point` across its
   face (1/4 from the right, halfway down, by default). Without it, the scene camera's fridge box
   and depth place a point in the fridge, and the camera goes `scene_standoff_m` in front of that.
2. **Fridge TF.** It waits for the plane detector's `fridge_frame` (the back wall, +z into it).
   Found: it homes again on the wall, then joystick teleop slides the camera over the wall.
   Not found: a search teleop lets the user nudge the camera until the detector finds the wall,
   then it homes on it by itself.
3. **Teleop.** Only the stick's `x` and `y` move the camera (right moves it right, forward moves it
   up the wall); its twist and buttons are not read. It runs until
   `max_teleop_s` or a cancel.

`take_out` takes the object a label names (SAM 3 on the wrist camera) out of the fridge and brings
the arm back to where it started. Inside the fridge every motion is level, parallel to the
shelves: height and hand orientation change only in a corridor `corridor_clearance_m` in front of
the fridge's front plane (without one: the back wall, `fridge_frame` or the last `peer`'s, plus
`fridge_depth_m` + `corridor_clearance_m`).

**The fridge front.** odom3d (`ghcr.io/rammp-org/rammp-perception/odom3d`) republishes the scene
segmenter's objects with a tracked 3D box each, axis-aligned in `odom`. From the fridge's box this
node computes the fridge's front plane: level, its normal along `front_normal` (by default the
robot's forward axis: the fridge faces the robot), at the box's near extent. With more
than one fridge track, a visible one is used before an occluded one, then the highest score; the
track's id (`fridge_<n>`) plays no part, and a switch is logged with every candidate. It publishes it as TF
`fridge_front_frame` (parent `arm.frame`; z into the fridge, y down, x to the right as seen from
the robot) while the estimate is at most `front_max_age_s` old. An open door the segmenter counts
as fridge moves the plane toward the robot: the safe side.
Every line is planned on the arm model before anything moves.

**The wheelchair base.** Every action that reads the stick (`peer` with teleop) or moves the arm
(`execute`) first puts the base in `SHARED` (`base_shared`): it acquires `/base/acquire_control`
and asks the MIB for `SHARED` on `/rammp/drive_command` until `/rammp/mib/status` says so. In
`SHARED` the joystick no longer drives the chair, and this node sends no `TwistSetpoint`, so the
chair stays still. If the base leaves `SHARED` mid-action (e-stop, revoke, another node's
grant, the MIB going quiet), the action ends with `base_not_shared` and the arm holding. After
every action the node releases the base (to `IDLE`): the user re-enables driving from the
joystick. If the base can't be made `SHARED`, the action is refused before anything moves
(`base_shared_required`).

Nothing is collision-checked. The arm moves only with `allow_execute:=true` on the node AND
`execute: true` in the goal; otherwise a goal is a dry run that plans and reports. Someone stands
at the e-stop whenever `allow_execute` is on.

## Publishes

| Topic | Type | Rate | Meaning |
| ----- | ---- | ---- | ------- |
| `/fridge_peering_mode/status` | `std_msgs/String` | 1 Hz | Health topic (the engine's JSON status) |
| `/tf` | `tf2_msgs/TFMessage` | `front_tf_hz` while fresh | `arm.frame` → `fridge_front_frame`: the fridge's front plane |
| `/rammp/drive_command` | `rammp_base_interfaces/DriveCommand` | 2 Hz until answered (best effort) | `REQUEST_SHARED` at an action's start, `REQUEST_DISABLE` at its end |
| `/fridge_peering_mode/goal_pose` | `geometry_msgs/PoseStamped` | per homing (latched) | The last homing goal, tool frame in `arm.frame` |
| `/fridge_peering_mode/commanded_twist` | `geometry_msgs/TwistStamped` | `rate_hz` while teleop runs | What teleop streams (or would stream, in a dry run) |
| `/fridge_peering_mode/servo_target` | `geometry_msgs/PoseStamped` | `rate_hz` while teleop runs | The servo's target for `ee_link` |
| `/fridge_peering_mode/followed_plane` | `geometry_msgs/PoseStamped` | `rate_hz` while teleop runs | The followed wall (or the search frame) |
| `/fridge_peering_mode/take_out_grasp` | `geometry_msgs/PoseStamped` | per take_out (latched) | The planned grasp, tool frame |
| `/fridge_peering_mode/take_out_object` | `geometry_msgs/PoseStamped` | per take_out (latched) | The located object's centre |

## Subscribes

| Topic | Type | Required | Meaning |
| ----- | ---- | -------- | ------- |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | yes | `fridge_frame` from the plane detector; the arm and camera frames |
| `/rammp/mib/status` | `rammp_base_interfaces/MibStatus` | with `base_shared` | The base's state (best effort): `SHARED` while an action runs |
| `/base/control_status` | `rammp_common_interfaces/ControlStatus` | with `base_shared` | Whether the base is still this node's (generation, owner) |
| `/rammp/joystick/xy_twist` | `rammp_peripheral_interfaces/XYTwist` | for teleop | The joystick (`joystick_topic`, best effort): its `x` (right) and `y` (forward) only; resent faster than `joystick_timeout_s` |
| `/perception/object_detections` | `rammp_perception_interfaces/ObjectDetections` | for the fridge front, scene homing | odom3d's tracked objects with 3D boxes (`front_detections_topic`); without odom3d, the segmenter's boxes and masks (`scene_detections_topic`) |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image` | for scene homing | Scene depth, ALIGNED TO COLOUR |
| `/scene_camera/color/camera_info` | `sensor_msgs/CameraInfo` | for scene homing | Scene intrinsics |
| `/wrist_camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | for take_out | Wrist depth aligned to colour |
| `/wrist_camera/color/camera_info` | `sensor_msgs/CameraInfo` | for take_out | Wrist intrinsics |

With `base_shared` it calls `/base/acquire_control` and `/base/release_control`
(`rammp_common_interfaces/srv/AcquireControl`, `ReleaseControl`). `take_out` also calls SAM 3's `rammp_perception_interfaces/srv/Detect` (`sam3_service`) on
`wrist_color_topic`.

## Orchestrator interface

Served under `/fridge_peering_mode/`, types from `rammp_orchestrator_interfaces`:

| Name | Type | Meaning |
| ---- | ---- | ------- |
| `/fridge_peering_mode/activate` | `srv/Activate` | Which actions are available for the selection |
| `/fridge_peering_mode/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback |
| `/fridge_peering_mode/control` | `srv/Control` | Pause, resume, cancel the running action |
| `/fridge_peering_mode/hibernate` | `srv/Hibernate` | Drop the selection |

| Action | Params | Result payload |
| ------ | ------ | -------------- |
| `peer` | `execute` (bool, false), `speed` (0..1, 1.0: scales the homing moves), `teleop` (bool, true; false: stop after homing), `max_teleop_s` (s or null) | `executed`, `note`, `ended` (`max_teleop_s`, `homed`, `scene_homed`), `scene_homed`, `homes`, `searches`, `teleop_s` |
| `take_out` | `label` (string, required: SAM 3's prompt), `execute` (bool, false), `speed` (0..1, 1.0: scales `take_speed`) | `executed`, `note`, `plan` (object, grasp, corridor, approach waypoints); executed: `gripper`, `end_off_cm` |

Error codes: `bad_params`, `base_not_shared`, `no_tf`, `no_fridge`, `refused` (a plan, motion or check refused: the
message says why), `estopped`, `control_taken`, `stream_closed`, `arm_error`. All are recoverable.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until the orchestrator
is up. `perception_classes: [fridge]`; the `fridge` capability claims the same class.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A deployment sets one
per robot with an `overrides:` entry in its profile. Write floats with a decimal point. The node
checks them at startup and refuses to start on a bad one.

| Name | Default | Meaning |
| ---- | ------- | ------- |
| `use_orchestrator` | `true` | `false` runs standalone: no registration, drive it by CLI |
| `mock` | `false` | `true` skips hardware (the mock alternative sets it) |

| Name | Default |
| ---- | ------- |
| `allow_execute` | `false` |

The wheelchair base (base_shared.py): with base_shared, every action that reads the stick (peer with teleop) or moves the arm (execute) puts it in SHARED first -- the joystick is then this node's and the chair stays still -- and releases it after, to IDLE (the user re-enables driving from the joystick). Not SHARED within base_enter_timeout_s (s): base_shared_required refuses the action, else it runs, warned. Losing it mid-action (e-stop, another node's grant, MibStatus older than base_status_timeout_s) ends the action with the arm holding. base_profile: the DriveCommand's profile (0 = LOW; nothing here drives the base).

| Name | Default |
| ---- | ------- |
| `base_shared` | `true` |
| `base_shared_required` | `true` |
| `base_owner_id` | `"fridge_peering_mode"` |
| `base_enter_timeout_s` | `3.0` |
| `base_status_timeout_s` | `1.5` |
| `base_profile` | `0` |

Teleop streams ee_twist at rate_hz; the driver closes the session after stream_timeout_s with no setpoint (> 1 / rate_hz).

| Name | Default |
| ---- | ------- |
| `rate_hz` | `50.0` |
| `stream_timeout_s` | `0.2` |

The plane detector publishes base_frame -> fridge_frame, +z INTO the back wall. A fridge frame whose +z points toward the arm is refused (verify_fridge_z), never silently flipped.

| Name | Default |
| ---- | ------- |
| `base_frame` | `"arm_mount"` |
| `fridge_frame` | `"fridge_frame"` |
| `verify_fridge_z` | `true` |

/ee_state reports driver_ee_frame (the flange, the driver's --ee-frame); ee_link is what is put at the standoff, limited and oriented, rigid to it. arm_tool_frame is 0.120 m past the flange.

| Name | Default |
| ---- | ------- |
| `driver_ee_frame` | `"arm_end_effector_link"` |
| `ee_link` | `"arm_tool_frame"` |
| `static_tf_timeout_s` | `5.0` |

The camera: optical_axis of ee_link looks along fridge +z; with roll_deg 0 roll_reference_ee_axis lines up with roll_reference_fridge_axis (+-x or +-y); roll_deg turns it about the optical axis.

| Name | Default |
| ---- | ------- |
| `optical_axis` | `"+z"` |
| `roll_reference_ee_axis` | `"+x"` |
| `roll_reference_fridge_axis` | `"+x"` |
| `roll_deg` | `180.0` |

World up (up_axis of up_frame): the stick's u = left / v = up, and the fridge axes rebuilt while following. Must match the plane detector's fixed_frame +z (a mismatch is warned about at homing).

| Name | Default |
| ---- | ------- |
| `up_frame` | `"arm_mount"` |
| `up_axis` | `"+z"` |

The standoff: ee_link standoff_distance back from the wall (m), offset along fridge x / y (m). Homing waits up to fridge_tf_wait_s for a fridge TF measured follow_settle_s after the arm last moved. CHECK: the detector drops depth closer than its min_range (0.20 m) to the CAMERA; closer than that, following holds its plane.

| Name | Default |
| ---- | ------- |
| `fridge_tf_wait_s` | `5.0` |
| `standoff_distance` | `0.4` |
| `offset_x` | `0.0` |
| `offset_y` | `0.0` |

No usable fridge TF within fridge_tf_wait_s: with teleop, search -- the stick moves ee_link within +-search_range_m (m) of where it was, its orientation held (u = left, v = up, standoff = forward / back, level), so the detector gets another view. It homes by itself once a fridge TF is measured with the arm still. false: fail with no_fridge (as teleop: false always does).

| Name | Default |
| ---- | ------- |
| `search_when_no_fridge` | `true` |
| `search_range_m` | `0.15` |

The fridge front (fridge_front.py): odom3d's (rammp-perception/odom3d) tracked 3D box of the best front_class object (has_pose, score >= front_min_score) on front_detections_topic, its front plane: level normal front_normal ("robot_forward": scene_forward_axis of base_frame; "box_face": the box's level face axis nearest it; "from_arm"), at the box's near extent along it, moved front_offset_m (m, + = into the fridge). Published as TF front_frame (parent arm.frame, z INTO the fridge, y down) at front_tf_hz while at most front_max_age_s (s) old; scene homing and take_out's corridor use it while it is that fresh.

| Name | Default |
| ---- | ------- |
| `front_detections_topic` | `"/perception/object_detections"` |
| `front_class` | `"fridge"` |
| `front_min_score` | `0.3` |
| `front_normal` | `"robot_forward"` |
| `front_offset_m` | `0.0` |
| `front_frame` | `"fridge_front_frame"` |
| `front_tf_hz` | `10.0` |
| `front_max_age_s` | `5.0` |

Scene homing, first (scene_homing). scene_source: "front" (the fridge front: ee_link scene_front_standoff_m in front of it, at scene_box_point -- fractions across from the left / down from the top as seen from the robot -- on its face), "box_depth" (below) or "auto" (the front when there is one within scene_wait_s, else the box + depth).

| Name | Default |
| ---- | ------- |
| `scene_homing` | `true` |
| `scene_source` | `"auto"` |
| `scene_front_standoff_m` | `0.05` |

When cuRobo can't plan that goal (e.g. IK_FAIL: in the seat / person boxes, or out of reach), these are planned, nothing moving, in order -- every height offset (m, + = up) with every standoff (m) -- and the first that plans is used.

| Name | Default |
| ---- | ------- |
| `scene_front_height_offsets_m` | `[0.0, 0.1, 0.2, -0.1]` |
| `scene_front_standoffs_m` | `[0.05, 0.1, 0.2]` |
| `scene_box_point` | `[0.75, 0.5]` |

Box_depth: the scene camera's scene_class box (scene_detections_topic) and depth (scene_depth_topic, ALIGNED TO COLOUR) place a point at scene_box_point (0.75 = 1/4 from the box's right border), its depth the scene_depth_percentile of the fridge's mask pixels within scene_window_frac x the box around it (scene_depth_range_m, at least scene_min_samples; with odom3d there are no masks: the whole window), the median of scene_frames detections within scene_wait_s. ee_link goes scene_standoff_m in front of it, the camera looking along scene_approach (level): "robot_forward" (scene_forward_axis of base_frame), "camera_ray" (from the scene camera through the point) or "from_arm" (from the arm base through it). Skipped, with a warning, when it finds nothing or cannot plan.

| Name | Default |
| ---- | ------- |
| `scene_detections_topic` | `"/perception/object_detections"` |
| `scene_depth_topic` | `"/scene_camera/depth/image_rect_raw"` |
| `scene_camera_info_topic` | `"/scene_camera/color/camera_info"` |
| `scene_class` | `"fridge"` |
| `scene_min_score` | `0.5` |
| `scene_window_frac` | `0.1` |
| `scene_depth_percentile` | `50.0` |
| `scene_depth_range_m` | `[0.3, 3.0]` |
| `scene_min_samples` | `30` |
| `scene_frames` | `5` |
| `scene_wait_s` | `3.0` |
| `scene_standoff_m` | `0.4` |
| `scene_approach` | `"robot_forward"` |
| `scene_forward_axis` | `"+x"` |

A go_to whose start is inside cuRobo's joint-limit margin (START_IN_LIMIT_MARGIN) is retried once after turning only those joints unwind_extra_rad (rad) past the margin, by a slow direct joint trajectory (not collision-checked; refused if it needs > unwind_max_rad).

| Name | Default |
| ---- | ------- |
| `unwind_limits` | `true` |
| `unwind_extra_rad` | `0.05` |
| `unwind_max_rad` | `0.25` |

Take_out: SAM 3 (sam3_service) on the wrist colour image, its mask on the wrist depth (ALIGNED TO COLOUR) eroded take_mask_erode_px, within take_depth_range_m; take_frames consecutive detections within take_agree_m (m) of each other, within take_timeout_s.

| Name | Default |
| ---- | ------- |
| `sam3_service` | `"/perception/sam3/detect"` |
| `wrist_color_topic` | `"/wrist_camera/color/image_raw"` |
| `wrist_depth_topic` | `"/wrist_camera/aligned_depth_to_color/image_raw"` |
| `wrist_camera_info_topic` | `"/wrist_camera/color/camera_info"` |
| `take_sam3_threshold` | `0.4` |
| `take_mask_erode_px` | `2` |
| `take_depth_range_m` | `[0.1, 1.2]` |
| `take_frames` | `3` |
| `take_agree_m` | `0.02` |
| `take_timeout_s` | `20.0` |

The grasp (m): ee_link grasp_depth_m past the object's front surface along the level line of sight and grasp_up_m above its centre; the pre-grasp pregrasp_m back from it; after the close, up lift_m. Lines at take_speed (m/s peak) x the goal's speed. Refused for an object wider than grip_max_width_m across the approach or a grasp further than take_max_reach_m. A start with J4 / J6 within take_guard_margin_deg of move_cartesian's guards is turned back first the corridor (take_out.py, step 3): motions inside the fridge are level; height changes only in front of the shelves, fridge_depth_m (m, back wall to the shelves' front edges) + corridor_clearance_m in front of the back wall. The wall: a fridge_frame seen within take_fridge_tf_wait_s (s), else the last peer's (up to take_fridge_plane_max_age_s old), else (warned) corridor_back_m (m) behind the start pose. MEASURE fridge_depth_m on the fridge.

| Name | Default |
| ---- | ------- |
| `fridge_depth_m` | `0.45` |
| `corridor_clearance_m` | `0.05` |
| `corridor_back_m` | `0.15` |
| `take_fridge_tf_wait_s` | `1.0` |
| `take_fridge_plane_max_age_s` | `300.0` |
| `grasp_depth_m` | `0.03` |
| `grasp_up_m` | `0.0` |
| `pregrasp_m` | `0.12` |
| `lift_m` | `0.02` |
| `take_speed` | `0.06` |
| `take_max_reach_m` | `0.6` |
| `take_guard_margin_deg` | `3.0` |

The gripper: 0 open .. 1 closed. Opened to grip_open, closed at grip_force; closed past grip_empty_above = nothing in it (it opens and backs out). 2F-85: 0.085 m wide open.

| Name | Default |
| ---- | ------- |
| `grip_open` | `0.0` |
| `grip_force` | `0.5` |
| `grip_empty_above` | `0.97` |
| `grip_max_width_m` | `0.085` |

The axes ee_twist setpoints are in (the driver: arm_mount).

| Name | Default |
| ---- | ------- |
| `twist_frame` | `"arm_mount"` |

The servo: full stick slides the target at max_speed (m/s) over the wall (the stick has no standoff axis); v = v_ff + kp_lin * error, w = w_ff + kp_ang * error (1/s), capped at max_lin (m/s) and max_ang (rad/s).

| Name | Default |
| ---- | ------- |
| `max_speed` | `0.08` |
| `kp_lin` | `2.0` |
| `kp_ang` | `2.0` |
| `max_lin` | `0.12` |
| `max_ang` | `0.4` |

The target may lead the arm by max_lead_m; past lead_slowdown_m it slows, smoothly, to 0 there.

| Name | Default |
| ---- | ------- |
| `max_lead_m` | `0.05` |
| `lead_slowdown_m` | `0.02` |

The target's limits (m, for the ee_link origin): u (+ = left) and v (+ = up) from the homing plane origin, and the distance from the wall, which must contain standoff_distance.

| Name | Default |
| ---- | ------- |
| `u_limits` | `[-0.35, 0.35]` |
| `v_limits` | `[-0.3, 0.3]` |
| `standoff_limits` | `[0.08, 0.45]` |

Following the detector's re-estimates of the wall: "off" (the plane homing used), "idle" (only with the stick at neutral, estimates ignored until follow_settle_s after it moved) or "continuous" (pair with the detector's max_joint_velocity motion gate). The fridge does not move, so the plane is converged on, never tracked: gated against homing (follow_max_tilt_deg, follow_max_shift_m) and the followed plane (follow_max_step_*), deadbanded, then a critically damped filter (follow_w0, rad/s) capped at follow_max_rate_deg_s and follow_max_shift_rate (m/s).

| Name | Default |
| ---- | ------- |
| `follow_mode` | `"continuous"` |
| `follow_settle_s` | `0.5` |
| `follow_stale_s` | `2.0` |
| `follow_w0` | `2.0` |
| `follow_max_rate_deg_s` | `4.0` |
| `follow_max_shift_rate` | `0.02` |
| `follow_deadband_deg` | `1.0` |
| `follow_deadband_m` | `0.005` |
| `follow_max_tilt_deg` | `15.0` |
| `follow_max_shift_m` | `0.05` |
| `follow_max_step_deg` | `5.0` |
| `follow_max_step_m` | `0.03` |

The joystick: rammp_peripheral_interfaces/XYTwist on joystick_topic (best effort), its x (+ = right) and y (+ = forward) only -- twist and buttons are not read. The camera moves u (+ = left) = stick_signs[0] * x and v (+ = up) = stick_signs[1] * y: stick right moves it right, forward moves it up. The joystick applies its own deadzones; deadzone (radial) adds one, then expo shapes the stick's magnitude (1 = linear).

| Name | Default |
| ---- | ------- |
| `joystick_topic` | `"/rammp/joystick/xy_twist"` |
| `stick_signs` | `[-1.0, 1.0]` |
| `deadzone` | `0.0` |
| `expo` | `2.0` |

Older than this is not used (s): the joystick holds the target (> its resend period), the fridge TF is not followed (<= 0 disables; a static TF is exempt), /ee_state sends a zero twist.

| Name | Default |
| ---- | ------- |
| `joystick_timeout_s` | `0.25` |
| `fridge_tf_timeout_s` | `1.0` |
| `ee_state_timeout_s` | `0.2` |

`self.arm` reads its `arm.*` parameters (listed in the fragment) once at startup and refuses
changes afterwards.
