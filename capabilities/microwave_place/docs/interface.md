# Microwave Place — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @seanliyucheng
**Tier:** experimental

## What it does

Puts the container the gripper is already holding (after `grab_container`) into the open microwave (`place`). It finds
the microwave's opening with the scene camera (the known-size opening fitted to SAM3's cavity mask and the depth of the
oven's front face). From where Get Ready for Microwave (`get_ready`) leaves the arm, right of the open door, it plans
straight lines over to the opening, in and down, and runs them as one streamed motion; the container's touch on the
turntable ends it. Then it opens the gripper part way and streams out (back and 1 cm up, a curve) and home. Every leg is checked on the arm model,
with the held container in the hand, against the oven, the chair and its user, and everything more than 2 cm left of
the start, where the open door is. Without it the microwave demo has no way to put the food in.

It also takes the container out (`take_out`). SAM3 finds the whole tupperware mask on the wrist
image, with no rim query. It averages the 50 nearest locally consistent masked depths per frame, then the
points from three consecutive frames with pairwise container-mask IoU at least 0.85. Each point
uses TF at its depth timestamp. A failed detection or mask disagreement resets the streak.
The grasp offsets and local insertion/lift are retained. Both approach and exit use cuRobo.

## Publishes

| Topic                     | Type              | Rate | Meaning                                                                                                   |
| ------------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/microwave_place/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

The `/microwave_place/sam3_overlay` debug topic (`sensor_msgs/Image`, RGB8) is advertised while the capability runs and updates during
take-out detection. Cyan shows the container mask, yellow dots show its 50 nearest filtered
valid depth samples, and a banner shows the score and sample count. The original color header
is preserved. No rim masks or rim query are used.

## Subscribes

| Topic                                | Type                                           | Required | Meaning                                                                                                                 |
| ------------------------------------ | ---------------------------------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------- |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | yes      | The scene camera's pose in `arm_mount`                                                                                  |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes      | Depth aligned to color, paired with SAM3's frame                                                                        |
| `/scene_camera/color/image_raw`      | `sensor_msgs/Image`                            | no       | The run bag (`record_bag`); SAM3's node reads its own                                                                   |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes      | Intrinsics                                                                                                              |
| `/perception/object_detections_3d`   | `rammp_perception_interfaces/ObjectDetections` | no       | Declared for the locate topics; not used                                                                                |
| `/base/odom`                         | `nav_msgs/Odometry`                            | no       | The live line-up's test that the chair has stopped (read during a place only; without it, camera fits over six seconds) |
| `/wrist_camera/color/image_raw`      | `sensor_msgs/Image`                            | take_out | The frame used for whole-container detection                                                                            |
| `/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | take_out | Depth aligned to color                                                                                                  |
| `/wrist_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | take_out | Intrinsics                                                                                                              |

It also calls `/perception/sam3/detect` (`rammp_perception_interfaces/srv/Detect`, prompt "inside of
microwave" on `/scene_camera/color/image_raw`; for take_out, `container_prompt` on
`/wrist_camera/color/image_raw`). Through `self.arm` it also uses the arm driver and
the cuRobo planner: for place, only the way home (`plan_to_joints`, and `blend` to chain it to the pull-out); for get_ready, `plan_to_pose` with `HOLD_LEVEL` or
`plan_to_joints`; no hold for take-out approach and `HOLD_FIXED` for exit. The planner keeps its robot collision scene.
Place streams on the driver's `joint_velocity` controller.
Take-out executes the returned approach trajectory with the driver's `execute_joint_trajectory`; insertion/lift keep local IK and insertion impedance.
Exit is preplanned before approach and replanned from the measured lifted joints, with no local fallback.
The planner deployment supplies the robot collision scene.

## Orchestrator interface

The UI is offered three one-press actions (`availability()` returns only these; the orchestrator sends no
params). Each runs a whole action with fixed params under `capability_ui.RunUI` (`shared/capability_ui`):

| Action id                 | Button                          | Offered on a tap of                                 | Runs                            |
| ------------------------- | ------------------------------- | --------------------------------------------------- | ------------------------------- |
| `grab_from_microwave`     | "Grab from Microwave"           | the tupperware: `food_container` / `food container` | `take_out` `{"execute": true}`  |
| `get_ready_for_microwave` | "Get Ready for Microwave"       | `microwave`                                         | `get_ready` `{"execute": true}` |
| `place_in_microwave`      | "Place Tupperware in Microwave" | `microwave`                                         | `place` `{"execute": true}`     |

The capability's `perception_classes` is `["microwave", "food_container", "food container"]` ("food container"
is the scene segmenter's class; "food_container" the same without its space, for a selection typed by hand). Each
UI action's own `perception_classes` picks where it is offered: a fridge tap offers nothing from this capability.
The grab runs `take_out` from `take_home_joints`, wherever that viewing pose looks (the microwave by default).
`place`, `get_ready` and `take_out` (including `"site": "fridge"`) stay callable directly (dry runs, CLI) but are not offered
to the UI.

`ui_test_mode` is an explicit no-motion test switch, not a placement dry-run. It permits only the mapped
`place_in_microwave` UI action when `allow_execute` is false, and that action returns before recording, detection,
planning or hardware commands with `executed: false`, `placed: false`, and `ui_test_only: true`. The UI shows
test-only progress and completion text. Other UI actions, including retrieval, remain disabled; never use this mode
for placement.

Every UI action, in `execute()`:

- `allow_execute` false (not mock): offered as not available ("Arm motion is off."); run anyway, a "not started" notice with Done, then `execution_disabled` (recoverable).
  Nothing moves.
- While it runs: one progress panel with **Stop** (sent once; re-sent only if the bridge dropped it, so it no
  longer flashes). Stop cancels the engine's own run, as the orchestrator's cancel does: `self.arm` stops the
  motion in flight and the next `ctx.checkpoint()` raises `Cancelled`. A "Stopped" notice then says what the
  hand was left holding (from the run's last progress phase, e.g. "The hand is holding the container in the
  microwave.").
- A recoverable failure (`refused`, `microwave_not_found`, `container_not_found`, `home_failed`, `recording`): the reason, with the same action again (button `retry`, labelled Grab / Get Ready / Place) and Stop. A
  tap re-runs it from the start (fresh run bag, detection and plan). These are checks that refused before the
  arm started on the take-out or place proper (HOME may have moved).
- `stopped` (its message starts `STOPPED`: anything once the arm has started on the place or the take-out proper; the
  node prefixes any refusal from `run_place` / `run_take_out` that doesn't already), `arm_error` (an e-stop, control
  taken), neither recoverable, or any other error: a "failed" notice with the reason and what the hand holds, Done only,
  never retried.
- Success: a Done notice. Mock: "Mock: ... No arm motion."
- The question whether to try again is waited on for at most 90 s (the orchestrator cancels an action that reports no
  progress for 120 s), then the failure is returned.
- Every final notice is waited on for at most 60 s before `execute()` returns or raises. An orchestrator
  cancel shows nothing more (the orchestrator has taken the UI back). Without a UI session nothing waits: the
  error is returned.

The engine uses the direct UI bridge API (`ctx.update_user_panel()` / `ctx.poll_ui_event()`).
`ui_bridge_node_name` (default `ui_bridge_node`) selects `/ui_bridge_node/request_user_input` and its `/update`
service. JSON shapes are documented in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

### take_out from the fridge (direct goals): the collision gap

`take_out` with `"site": "fridge"` is the microwave take-out with the fridge's settings:
`fridge_take_home_joints` (viewing pose), `fridge_grasp_up`, `fridge_reach_in`;
its messages name the fridge. Its only collision-checked leg is cuRobo's approach, and the planner's robot scene has **no fridge cabinet,
shelves or open door**. The reach in, lift and back-out are not checked against anything. The fridge capability models the door
(`fridge/world.py`, from the door file `door.json` its open saves in its own `data_dir`), but that is not
available here: the door file lives in the fridge container's `/fridge_data` (not mounted in this one), its
positions are in `arm_mount` as of the open and go stale if the wheelchair moves after it (the fridge's close
corrects for that with logic of its own), and the model's code is in the fridge package, which this image
doesn't have. Its cabinet box would also contain the container being grasped, so only the door slab and handle
could be added. Until that is done and tried, an **executing** fridge take-out (UI or direct) is refused unless
`fridge_accept_unmodeled_door:=true`, for attended runs only with a clear straight path. Dry runs are not gated.
`fridge_take_home_joints` defaults to the fridge capability's start pose (`fridge/constants.py`
`START_JOINTS_DEG`, in radians), the only recorded fridge-facing pose; it has not been tried as a take-out
viewing pose.

`arm.service_call_s` is 30 seconds in the microwave launch file and deployment
fragments. The launch argument `service_call_s` overrides this value. The executable
uses the shared engine default of 10 seconds when run without a parameter file.

Served under `/microwave_place/`, types from `rammp_orchestrator_interfaces`:

| Name                                                                | Default                                          | Meaning                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allow_execute`                                                     | `false`                                          | `true` lets `execute` goals move the arm (attended runs only)                                                                                                                                                                                |
| `ui_test_mode`                                                      | `false`                                          | Only tests the `place_in_microwave` UI route; reports no placement and sends no hardware commands                                                                                                                                            |
| `mock_fail_repeat`                                                  | `1`                                              | Mock: each canned failure this many times before it succeeds (0: always succeeds)                                                                                                                                                            |
| `state_dir`                                                         | `/config/microwave_place`                        | The run bags (`record_bag`) and the debug files (`debug_files`)                                                                                                                                                                              |
| `frames`                                                            | `3`                                              | Locate: this many consecutive detected frames must agree                                                                                                                                                                                     |
| `agree_m`, `agree_deg`                                              | `0.02`, `3.0`                                    | ... within this of their median                                                                                                                                                                                                              |
| `timeout_s`                                                         | `10.0`                                           | Locate: give up after this (s)                                                                                                                                                                                                               |
| `scene_offset_m`                                                    | `[0, 0, 0]`; fragment `[0, 0, -0.038]` (gen_1_5) | Added to the located opening and its glass (m, `arm_mount` x, y, z). Per robot: its scene camera's calibration error, and how low the place goes in. gen_1_5's puts the gripper's top 5 cm under the top edge of the opening the camera sees |
| `above`                                                             | `0.09`                                           | The tool over the glass at the end of the line in (m)                                                                                                                                                                                        |
| `closer`                                                            | `0.0`                                            | The spot this far back from the turntable's middle toward the opening, along the oven's axis (m)                                                                                                                                             |
| `heading_offsets_deg`                                               | `[0, 5, -5, 10, -10]`                            | The hand's headings off the oven's axis (+ = left), tried in order                                                                                                                                                                           |
| `insert_out_m`, `pre_insert_back_m`                                 | `[0.03]`, `0.15`                                 | The pre-insert pose: the container's box this far outside the oven's outer front, tried in order with every heading, and this much further back (m)                                                                                          |
| `max_left_m`                                                        | `0.02`                                           | The place moves the hand at most this far to the oven's left of where it starts (m)                                                                                                                                                          |
| `touch_below_m`, `touch_n`                                          | `0.03`, `6.0`                                    | The lowering goes on this far (m) under where the container should meet the glass; the tool's force this far (N) off what it was as the lowering began ends it                                                                               |
| `home_joints`, `home_speed_scale`                                   | gen_1_5's home preset, `0.5`                     | After the place: the joints the arm goes home to (rad), at this much of cuRobo's speed                                                                                                                                                       |
| `plan_deadline_s`                                                   | `5.0`                                            | The search for a way in takes at most this long (s), then refuses with why                                                                                                                                                                   |
| `clear_min`                                                         | `0.005`                                          | Every arm and gripper link and the held container from the oven, the chair and its user, and what is left of the start, on every leg (m)                                                                                                     |
| `tilt_max_deg`                                                      | `2.0`                                            | The hand's tilt vs the start, on the place's way in                                                                                                                                                                                          |
| `insert_speed`                                                      | `0.16`                                           | take_out: peak speed of its lines (m/s)                                                                                                                                                                                                      |
| `lowering_speed`                                                    | `0.015`                                          | The lowering's steady speed (m/s): the container meets the glass at it. Over 0.03 is refused                                                                                                                                                 |
| `stream_speed`                                                      | `0.15`                                           | The place's streamed lines over and in, and Get Ready's pull back (m/s, average)                                                                                                                                                             |
| `pull_out_speed`                                                    | `0.075`                                          | The open hand's way out of the oven (m/s, average; 1.9 x it at its fastest). Over 0.15 is refused                                                                                                                                            |
| `settle_s`                                                          | `0.2`                                            | take_out: held in impedance at the start of its last stretch in (s)                                                                                                                                                                          |
| `impedance_torque_limit`                                            | the driver's `rammp_arm.IMPEDANCE`               | take_out: its joint impedance's torque limits                                                                                                                                                                                                |
| `tip_past_tool`                                                     | `0.05955`                                        | Closed fingertips past the tool frame (m): the 2F-85 alone, so the sensor puck (which moves the tool frame) doesn't change it. Was `flange_to_tip` 0.17955 = 0.120 + this, without the puck                                                  |
| `planner_config`                                                    | `/config/robot/curobo/planner.yaml`              | The active planner's config: the chair's and its user's collision boxes. The read-only robot config mount is required                                                                                                                        |
| `microwave_panel_width_m`, `microwave_border_m`, `microwave_wall_m` | `0.127`, `0.0254`, `0.02`                        | The oven's shell around the cavity (m)                                                                                                                                                                                                       |
| `dock_check`                                                        | `true`; fragment `false`                         | Refuse outside the dock zone, with how to move the chair; false: recorded only, and the place's own checks refuse what doesn't fit                                                                                                           |
| `dock_line_up_s`                                                    | `0.0`                                            | With `dock_check`: the live line-up's time limit (s: the instruction follows the chair, then "Ready. Put the container in?"); 0: refuse once with how to move the chair                                                                      |
| `dock_back_up_m`                                                    | `0.17` (fragment)                                | m, the live line-up asks for the chair to back up this far beyond the zone's far depth before a sideways move of more than 15 cm (then turn, sideways, closer); 0 disables                                                                   |
| `dock_depth_m`, `dock_lateral_m`, `dock_yaw_deg`                    | `[0.85, 0.95]`, `[-0.30, -0.05]`, `[-5, 5]`      | The dock zone: the located mouth's centre x and y in `arm_mount` (m; + lateral = left of the arm) and the oven's inward heading (deg); the same numbers as `microwave_grab`                                                                  |
| `depth_topic`, `camera_info_topic`, `detections_topic`              | the scene camera's                               | Locate's topics (the 3D detections are not used)                                                                                                                                                                                             |
| `take_approach_speed_scale`                                         | `0.3`                                            | take_out: fraction of planned approach speed, finite and in (0, 1\]                                                                                                                                                                          |
| `fridge_take_home_joints`                                           | the fridge start pose (rad)                      | take_out site fridge: the viewing pose, arm_joint_1..7 (rad). Default: fridge `START_JOINTS_DEG`; untried as a take-out pose                                                                                                                 |
| `fridge_grasp_up`, `fridge_reach_in`                                | `0.035`, `0.30`                                  | take_out site fridge: `grasp_up` and `reach_in` (m); the microwave's values, untuned for the fridge                                                                                                                                          |
| `fridge_accept_unmodeled_door`                                      | `false`                                          | Lets an executing fridge take-out run although nothing it plans knows the fridge or its open door (attended runs only)                                                                                                                       |
| `wrist_topics`                                                      | the wrist camera's colour, depth, camera_info    | take_out: the camera the rim is found on                                                                                                                                                                                                     |
| `container_prompt`, `sam3_threshold`                                | the container with its blue sleeve; `0.5`        | take_out: SAM3's prompts and score threshold                                                                                                                                                                                                 |
| `rim_frames`, `rim_mask_iou`, `rim_timeout_s`                       | `3`, `0.85`, `60.0`                              | take_out: historical parameter names; consecutive whole-container masks must overlap this much (IoU), at most this long (s)                                                                                                                  |
| `grasp_depth`, `grasp_up`                                           | `0.0`, `0.035`                                   | take_out: the tool frame this far along the hand's heading (- = short of it) and above the rim point (m)                                                                                                                                     |
| `reach_in`                                                          | `0.30`                                           | take_out: the pre-grasp pose this far back from the grasp (m)                                                                                                                                                                                |
| `grip_open`                                                         | `0.0`                                            | take_out: the gripper's opening for the reach in (0 = fully open)                                                                                                                                                                            |
| `impedance_in`, `impedance_speed`                                   | `0.10`, `0.08`                                   | take_out: the last this far (m) of the line in in joint impedance, at this peak speed (m/s)                                                                                                                                                  |
| `take_impedance_kq`, `take_impedance_zeta`                          | `[400]*4 + [200]*3`, `0.7`                       | take_out: that joint impedance (torque limits: `impedance_torque_limit`)                                                                                                                                                                     |
| `take_lift`                                                         | `0.03`                                           | take_out: straight up this far after the close (m)                                                                                                                                                                                           |

The capability engine itself also reads `use_orchestrator` (default `true`; `false` runs standalone: no
registration, drive it by CLI) and `mock` (default `false`; `true` skips hardware, the mock alternative
sets it).

`self.arm` reads the `arm.*` parameters once at startup; they are listed with their defaults in the real
fragment and described in the example capability's interface page.

## Hardware

The Kinova Gen3 arm with the Robotiq 2F-85 gripper, the scene camera (place) and the wrist camera
(take_out), through the arm driver, the
cuRobo planner and rammp-perception's SAM3 node. No devices of its own.

## Alternatives

| id                     | What it is                                                                         |
| ---------------------- | ---------------------------------------------------------------------------------- |
| `microwave_place_real` | The module proper                                                                  |
| `microwave_place_mock` | Same interface, no hardware — for developing against this module without owning it |

The take-out grasp target is 5 cm deeper along the approach heading than before
(`grasp_depth: 0.0`). `reach_in: 0.30` keeps the pre-grasp pose unchanged and
extends the straight insertion by 5 cm (30 cm total); the last 10 cm remains in impedance.

Depth filtering uses masked 5x5 neighborhoods: require at least five valid neighbors and
reject samples farther from the local median than max(1 cm, 3 x 1.4826 x MAD).
Then average the nearest 50 surviving samples per frame, refusing fewer than 50.
The existing three-frame pairwise mask-IoU agreement and frame-point averaging remain unchanged.
The overlay displays exactly the filtered samples used by the estimator.

## Take-out starting home

`take_home_joints` stores seven joint angles in radians in arm_joint_1..7 order,
captured from the viewing pose on 2026-11-11. Executing take-out first uses cuRobo
to reach this configuration before starting wrist detection (unless already within
1 degree per joint). It uses `take_approach_speed_scale` and the confirmed flatbot
collision world. This home step leaves the gripper unchanged. A dry run refuses
when off-home because it cannot observe the future camera view without moving.
The explicit `allow_execute` and goal `execute` gates apply to this move too.

## Per-run recording

`record_bag` defaults to `false`. When on, it records place, take-out, dry runs and mock runs. Each
accepted action creates `state_dir/runs/<action>_<UTC timestamp>_<unique id>/bag`
(sqlite3 ROS 2 bag) and a sibling `run.json`. The existing `state_dir` volume keeps
these across container restarts. A successful result includes `bag_path` and
`recording_errors`; failed runs log their bag path before behavior begins.

| Parameter      | Default | Meaning                                                                                                                                         |
| -------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `record_bag`   | `false` | Record each action; startup failure refuses before motion                                                                                       |
| `debug_files`  | `false` | Write the plans (`plans/`, `last_plan.json`) and the last dock check (`last_dock.json`) to `state_dir`; a failed write is logged, never refuses |
| `bag_frame_hz` | `1.0`   | Maximum synchronized camera sets per second                                                                                                     |
| `bag_state_hz` | `25.0`  | Maximum joint, tool and gripper messages per second per topic                                                                                   |

Take-out records its configured wrist color image, color calibration and aligned
depth together (timestamps within 50 ms), plus the SAM3 overlay at `bag_frame_hz`.
Place records the scene color, calibration and depth it uses. Images retain their
original header timestamps and encodings, including raw depth units. These are
sampled observations, not every exact frame consumed by SAM3.

The bag also subscribes to `/joint_states`, `/ee_state`, `/gripper_state`, `/tf`
(up to 10 Hz per transform group), `/tf_static`, `/arm/robot_description`,
`/diagnostics` (1 Hz; errors unthrottled), and `/rosout` (this node's logs and all
nodes' warnings/errors, unthrottled). Missing publishers produce empty topics,
without blocking the run. Static-topic QoS is stored for replay. Recorder
subscriptions belong to the action and do not remain active while idle.

The bag-only `/microwave_place/run_event` topic stores start settings and the final
result or exception. `run.json` also stores message counts and any recording I/O
errors. Failures include a synchronous error log and traceback; cancellation and
exceptions close the bag just like success. Startup recording errors refuse the
action; later recording errors are reported without interrupting arm cleanup.
SIGKILL, power loss, or disk failure can still prevent a clean final bag.

Inspect using `ros2 bag info <bag_path>` or open the bag directory in Foxglove.

## Take-out withdrawal

After the 3 cm vertical lift, local IK generates a fixed-heading, level straight
retreat to pre-grasp x/y at the measured lifted height, then stops. The local
path is previewed before approach, insertion and lift, and regenerated from
measured joints before retreat. This preserves the tested insertion/lift/retreat
geometry. These local paths are not collision-checked against the cuRobo world;
HOME and approach still use cuRobo with the configured collision layers.

A fully closed gripper reading does not establish an empty grasp and does not
block lifting or retreat. Finger motion and insufficient closure still refuse.
Run results report `exit_collision_checked: false` and record the actual arm
states. The experimental cuRobo exit helpers and `take_exit_speed_scale` /
`take_pullback_m` settings are retained but are not used for removal.
