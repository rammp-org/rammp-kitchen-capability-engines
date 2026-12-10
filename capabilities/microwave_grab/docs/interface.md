# Microwave Place — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @seanliyucheng
**Tier:** experimental

## What it does

Puts the container the gripper is already holding (after `grab_container`) into the open microwave. It
finds the microwave's opening with the scene camera (the known-size opening fitted to SAM3's cavity mask,
checked with depth), models the microwave's body as one obstacle box, tries side shifts and hand headings
until one the arm can reach passes, plans a side shift and cuRobo's level transit to in front of the
opening (both checked against the box on the arm model) and a straight line in, and runs the three as one
position-control motion. It lowers the container onto the turntable glass in impedance until the glass
stops it, opens the gripper part way in place, pitches the hand 10 deg nose-down so the container slides
off the fingers, and backs out level with the hand tilted. Nothing from the line in on is
collision-checked. Without it the microwave demo has no way to put the food in.

It also takes the container out (`take_out`). SAM3 finds the whole tupperware mask on the wrist
image, with no rim query. It averages the 50 nearest locally consistent masked depths per frame, then the
points from three consecutive frames with pairwise container-mask IoU at least 0.85. Each point
uses TF at its depth timestamp. A failed detection or mask disagreement resets the streak.
The grasp offsets and local insertion/lift are retained. Both approach and exit use cuRobo.

## Publishes

| Topic                    | Type              | Rate | Meaning                                                                                                   |
| ------------------------ | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/microwave_grab/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

The `/microwave_grab/sam3_overlay` debug topic (`sensor_msgs/Image`, RGB8) is advertised while the capability runs and updates during
take-out detection. Cyan shows the selected container or brim mask, yellow dots show its 50 nearest filtered
valid depth samples, and a banner shows the score and sample count. The original color header
is preserved.

## Subscribes

| Topic                                | Type                                           | Required | Meaning                                          |
| ------------------------------------ | ---------------------------------------------- | -------- | ------------------------------------------------ |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | yes      | The scene camera's pose in `arm_mount`           |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes      | Depth aligned to color, paired with SAM3's frame |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes      | Intrinsics                                       |
| `/perception/object_detections_3d`   | `rammp_perception_interfaces/ObjectDetections` | no       | Declared for the locate topics; not used         |
| `/wrist_camera/color/image_raw`      | `sensor_msgs/Image`                            | take_out | The frame used for container detection           |
| `/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | take_out | Depth aligned to color                           |
| `/wrist_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | take_out | Intrinsics                                       |
| `/base/odom`                         | `nav_msgs/Odometry`                            | take_out | Dock line-up stillness; the drive-out's travel   |
| `/rammp/joystick/xy_twist`           | `rammp_peripheral_interfaces/XYTwist`          | take_out | The drive-out's stick (broadcast in SHARED)      |
| `/rammp/mib/status`                  | `rammp_base_interfaces/MibStatus`              | take_out | The drive-out: the MIB's mode and drive profile  |

It also calls `/perception/sam3/detect` (`rammp_perception_interfaces/srv/Detect`, prompts "inside of
microwave" and "microwave" on `/scene_camera/color/image_raw`; for take_out with `container_detector: sam3`, `container_prompt` on
`/wrist_camera/color/image_raw`). Through `self.arm` it also uses the arm driver and
the cuRobo planner (`plan_to_pose` with `HOLD_LEVEL` for place, no hold for take-out approach and `HOLD_FIXED` for exit,
and `set_obstacles` for task-owned boxes). The planner keeps its robot collision scene.
Take-out executes the returned approach trajectory with the driver's `execute_joint_trajectory`; insertion/lift keep local IK and insertion impedance.
Exit is preplanned before approach and replanned from the measured lifted joints, with no local fallback.
The planner deployment supplies the robot collision scene.

## Orchestrator interface

The UI is offered one action (`availability()` returns only `retrieve`; the orchestrator sends no
params). It runs the whole grab with fixed params under `capability_ui.RunUI` (`shared/capability_ui`):

| Action id  | Button            | Offered on a tap of        | Runs                           |
| ---------- | ----------------- | -------------------------- | ------------------------------ |
| `retrieve` | "Grab Tupperware" | the microwave: `microwave` | `take_out` `{"execute": true}` |

The capability's `perception_classes` is `["microwave"]`, the scene segmenter's class: the oven is always in the scene
camera's view, the tupperware inside it is not. Each UI action's own `perception_classes` picks where it is offered:
tupperware and fridge taps offer nothing from this capability.
The grab runs `take_out` from `take_home_joints`, wherever that viewing pose looks (the microwave by default).
`place` and `take_out` (including `"site": "fridge"`) stay callable directly (dry runs, CLI) but are not offered
to the UI.

Every UI action, in `execute()`:

- `allow_execute` false (not mock): a "not started" notice with Done, then `execution_disabled` (recoverable).
  Nothing moves.
- While it runs: one progress panel with **Stop** (sent once; re-sent only if the bridge dropped it, so it no
  longer flashes). Stop cancels the engine's own run, as the orchestrator's cancel does: `self.arm` stops the
  motion in flight and the next `ctx.checkpoint()` raises `Cancelled`. A "Stopped" notice then says what the
  hand was left holding (from the run's last progress phase, e.g. "The hand is holding the container in the
  microwave.").
- A recoverable refusal (`refused`, `home_failed`, `recording`) whose message does **not** start with
  `STOPPED`: the reason, with the same action again (button `retry`, labelled Grab Tupperware) and Stop. A
  tap re-runs it from the start (fresh run bag, detection and plan). These are checks that refused before the
  arm started on the take-out or place proper (HOME may have moved).
- A refusal starting `STOPPED` (anything once the arm has started on the place or the take-out proper: the
  node prefixes any refusal from `run_place` / `run_take_out` that doesn't already), any other error, or an
  exception (e-stop, control taken): a "failed" notice with the reason and what the hand holds, Done only,
  never retried.
- Success: a Done notice. Mock: "Mock: ... No arm motion."
- Every final notice is waited on for at most 60 s before `execute()` returns or raises. An orchestrator
  cancel shows nothing more (the orchestrator has taken the UI back). Without a UI session nothing waits: the
  error is returned.

The engine uses the direct UI bridge API (`ctx.update_user_panel()` / `ctx.poll_ui_event()`).
`ui_bridge_node_name` (default `ui_bridge_node`) selects `/ui_bridge_node/request_user_input` and its `/update`
service. JSON shapes are documented in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

### Microwave take-out docking

With the cavity model enabled, an out-of-zone fit starts live guidance before
any arm move or planner request. The panel shows one instruction at a time
while new scene fits arrive. Once inside and steady, it shows “Ready. Take out
the container?” with **Take out** and **Stop**. A fresh steady fit is required
after confirmation. Standalone goals use the same checks and proceed
automatically after the dock is steady. An initial steady fit
inside the zone proceeds directly. Both executing goals and dry runs check
the dock. Live line-up uses fresh `/base/odom` velocity readings together
with camera fit agreement. With no odometry after two seconds, or after a
stale reading, it falls back to at least three consecutive fits spanning
six seconds, including the confirmation fit. Motion during confirmation
prevents the take-out from continuing. The recurring fit budget and
freshness window adapt to the observed fit period.

For a lateral miss over 15 cm, the deployment guide asks the operator to
back up 17 cm beyond the far depth bound before turning or moving sideways.
Stop after each instruction so the guide can use a fresh fit. Set
`dock_back_up_m` to zero to disable the retreat instruction.

Set `dock_line_up_s` to zero for a recoverable one-shot refusal. A time limit
also returns a recoverable refusal with the last guidance. Inside the zone,
a planner refusal includes the planning cause and gives no chair instruction.

The three bounds come from the deployment fragment. The node logs (and with `debug_files` saves)
`last_dock.json` with the pose, signed margins and instruction even with the
check disabled. A verified saved scene uses its saved geometry and the
one-shot check. Use a fresh fit after moving the chair. A legacy
obstacles-only saved scene has no dock pose to check.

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

Served under `/microwave_grab/`, types from `rammp_orchestrator_interfaces`:

| Name                                                       | Default                                       | Meaning                                                                                                                                                                            |
| ---------------------------------------------------------- | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allow_execute`                                            | `false`                                       | `true` lets `execute` goals move the arm (attended runs only)                                                                                                                      |
| `dock_check`                                               | `true`                                        | Refuse microwave take-out outside the dock zone, including dry runs. Disable to record guidance and continue.                                                                      |
| `dock_line_up_s`                                           | `20.0`                                        | Time budget in seconds for live docking. Set to zero for a one-shot refusal.                                                                                                       |
| `dock_back_up_m`                                           | `0.17` (fragment)                             | Extra depth beyond the far bound before moving sideways if over 15 cm out. Zero disables.                                                                                          |
| `dock_depth_m`                                             | deployment fragment                           | Inclusive \[min, max\] for opening centre x in arm_mount (m).                                                                                                                      |
| `dock_lateral_m`                                           | deployment fragment                           | Inclusive \[min, max\] for opening centre y in arm_mount (m), positive to the left.                                                                                                |
| `dock_yaw_deg`                                             | deployment fragment                           | Inclusive \[min, max\] for the inward axis heading in arm_mount (deg), positive toward +y.                                                                                         |
| `state_dir`                                                | `/config/microwave_grab`                      | Plans and the descent recordings                                                                                                                                                   |
| `debug_files`                                              | `false`                                       | With true, the diagnostic files: `plans/`, `last_plan.json`, `descents/`, `last_*.json`. Off: only `plans/first_insertion_latest.json` and the diagnostic actions' files           |
| `frames`                                                   | `3`                                           | Locate: most of this many consecutive detected frames must agree                                                                                                                   |
| `agree_m`, `agree_deg`                                     | `0.01`, `2.0`                                 | ... within this of their median                                                                                                                                                    |
| `timeout_s`                                                | `20.0`                                        | Locate (with the "microwave" frame): give up after this (s)                                                                                                                        |
| `microwave_prompt`                                         | `"microwave"`                                 | SAM3's prompt for the oven's outside (the obstacle)                                                                                                                                |
| `above`                                                    | `0.055`                                       | The tool over the glass at the end of the line in (m)                                                                                                                              |
| `closer`                                                   | `0.02`                                        | The spot this far back from the turntable's middle toward the opening, along the oven's axis (m); the pre-insert pose moves with it                                                |
| `side_shifts_cm`                                           | `[3, -3, 6, -6, 9, -9]`                       | The hand moved this far level to its left (- = right) before the transit, tried in order                                                                                           |
| `heading_offsets_deg`                                      | `[0.0]`                                       | The hand's headings off the oven's axis (+ = left), tried in order with each side shift                                                                                            |
| `clear_min`                                                | `0.01`                                        | The side shift and the transit: every arm and gripper link from the microwave box (m)                                                                                              |
| `tilt_max_deg`                                             | `2.0`                                         | The hand's tilt vs the start, on the transit and the lines                                                                                                                         |
| `insert_speed`                                             | `0.16`                                        | Peak speed of the approach (side shift + transit + line in, one motion) and the back-out (m/s)                                                                                     |
| `lower_speed`                                              | `0.12`                                        | The lowering's speed where the glass should be (m/s; contact tuned at it)                                                                                                          |
| `vz_stop`, `hold_press`, `settle_s`, `early_stop`          | `-0.01`, `0.003`, `0.2`, `0.03`               | The lowering's contact test and hold                                                                                                                                               |
| `impedance_kq`, `impedance_zeta`, `impedance_torque_limit` | the driver's `rammp_arm.IMPEDANCE`            | Joint impedance for the lowering, the gripper opening and the release tilt                                                                                                         |
| `flange_to_tip`                                            | `0.17955`                                     | Flange face to the closed fingertips (m)                                                                                                                                           |
| `depth_topic`, `camera_info_topic`, `detections_topic`     | the scene camera's                            | Locate's topics (the 3D detections are not used)                                                                                                                                   |
| `take_approach_speed_scale`                                | `0.3`                                         | take_out: fraction of planned approach speed, finite and in (0, 1\]                                                                                                                |
| `fridge_take_home_joints`                                  | the fridge start pose (rad)                   | take_out site fridge: the viewing pose, arm_joint_1..7 (rad). Default: fridge `START_JOINTS_DEG`; untried as a take-out pose                                                       |
| `fridge_grasp_up`, `fridge_reach_in`                       | `0.035`, `0.30`                               | take_out site fridge: `grasp_up` and `reach_in` (m); the microwave's values, untuned for the fridge                                                                                |
| `fridge_accept_unmodeled_door`                             | `false`                                       | Lets an executing fridge take-out run although nothing it plans knows the fridge or its open door (attended runs only)                                                             |
| `wrist_topics`                                             | the wrist camera's colour, depth, camera_info | take_out: the camera the rim is found on                                                                                                                                           |
| `container_detector`, `brim_model_path`                    | `sam3`, empty                                 | take_out uses SAM3 or `brim_yolo` (confidence cutoff 0.50). An empty path selects the installed weights.                                                                           |
| `brim_engine_dir`                                          | `/config/microwave_grab/engines`              | `brim_yolo` runs the TensorRT engine built from the weights into this directory (README, "Brim detector TensorRT engine"), else the weights on torch; empty: torch                 |
| `container_prompt`, `sam3_threshold`                       | the container with its blue sleeve; `0.5`     | take_out: SAM3's prompts and score threshold                                                                                                                                       |
| `rim_frames`, `rim_mask_iou`, `rim_timeout_s`              | `3`, `0.85`, `60.0`                           | take_out: historical parameter names; consecutive masks must overlap this much (IoU), at most this long (s)                                                                        |
| `grasp_depth`, `grasp_up`                                  | `0.0`, `0.035`                                | take_out: the tool frame this far along the hand's heading (- = short of it) and above the rim point (m)                                                                           |
| `reach_in`                                                 | `0.30`                                        | take_out: the pre-grasp pose this far back from the grasp (m)                                                                                                                      |
| `grip_open`                                                | `0.0`                                         | take_out: the gripper's opening for the reach in (0 = fully open)                                                                                                                  |
| `impedance_in`, `impedance_speed`                          | `0.10`, `0.08`                                | take_out: the last this far (m) of the line in in joint impedance, at this peak speed (m/s); `impedance_in` 0: one line all the way to the grasp in position control, no impedance |
| `take_impedance_kq`, `take_impedance_zeta`                 | `[400]*7`, `0.7`                              | take_out: that joint impedance (torque limits: `impedance_torque_limit`)                                                                                                           |
| `cavity_brim_height_m`                                     | `0.059`                                       | Fitted-cavity grasp target height above the turntable glass (m).                                                                                                                   |
| `cavity_pitch_deg`                                         | `20.0`                                        | Fitted-cavity insertion pitch, positive nose-down (deg).                                                                                                                           |
| `cavity_lift`                                              | `0.024`                                       | Nominal fitted-cavity rise after close (m). The measured-start lift limits rise above the grasp target.                                                                            |
| `cavity_lift_pitch_deg`                                    | `-14.0`                                       | Relative fitted-cavity lift pitch in degrees, negative nose-up.                                                                                                                    |
| `take_lift`                                                | `0.03`                                        | take_out: straight up this far after the close (m)                                                                                                                                 |
| `take_lift_speed`                                          | `0.05`                                        | take_out: that raise's peak speed (m/s)                                                                                                                                            |
| `drive_out`                                                | `true`                                        | Microwave take-out with a fitted cavity: after the lift the user backs the chair out on the joystick and the arm goes home ("Take-out drive-out"); false: the arm's own withdrawal |
| `drive_out_clear_m`                                        | `0.15`                                        | The drive-out's trigger: the held container and the fingertips this far outside the mouth (m)                                                                                      |
| `drive_out_accel_mps2`, `drive_out_disagree_m`             | `0.5`, `0.10`                                 | The chair's travel: the commanded twists' model acceleration (m/s²); odometry and commands further apart than this (m) stop the chair                                              |
| `drive_out_person_clear_m`                                 | `0.10`                                        | The drive-out's return home: every point of its path at least this far from the user's boxes (m)                                                                                   |
| `joystick_topic`, `joystick_timeout_s`                     | `/rammp/joystick/xy_twist`, `0.25`            | The chair's stick for the drive-out; a sample older than this (s) is none                                                                                                          |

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

| id                    | What it is                                                                         |
| --------------------- | ---------------------------------------------------------------------------------- |
| `microwave_grab_real` | The module proper                                                                  |
| `microwave_grab_mock` | Same interface, no hardware — for developing against this module without owning it |

The take-out grasp target is 5 cm deeper along the approach heading than before
(`grasp_depth: 0.0`). `reach_in: 0.30` keeps the pre-grasp pose unchanged and
extends the straight insertion by 5 cm (30 cm total); the last 10 cm remains in impedance.

Depth filtering uses masked 5x5 neighborhoods: require at least five valid neighbors and
reject samples farther from the local median than max(1 cm, 3 x 1.4826 x MAD).
Then average the nearest 50 surviving samples per frame, refusing fewer than 50.
The existing three-frame pairwise mask-IoU agreement and frame-point averaging remain unchanged.
The overlay displays exactly the filtered samples used by the estimator.

## `release_and_back_out`

Direct `ExecuteAction` goal with `{"execute": false}` for a dry run or
`{"execute": true}` for an attended recovery. The action requires a recorded
fitted-cavity insertion or pre-lift stop in this node process, with the
measured hand inside the cavity. Keep the chair and door fixed. With the hand
open, recovery keeps its measured aperture and requires an accepted position
hold before the checked reversal. Verify container support before releasing a
closed grasp. For a closed grasp, the dry run returns the initial opening sweep, the target
and a predicted reverse line from the recorded pre-close joints. Execution first
opens enough to increase the fingertip gap by roughly 3 mm. It waits for the
arm to settle and only opens to the recorded insertion aperture if the
measured pose and predicted reverse line clear the recorded cavity and door.
It then checks the reverse line from the measured open-hand pose and returns
to the saved pre-grasp in position control. A refusal before opening
preserves the held state. Opening or starting the reverse motion consumes the recovery state. On a
refusal or cancel the arm remains where it stopped.

## Take-out starting home

`take_home_joints` stores the reference wrist view as seven angles in radians
in arm_joint_1..7 order. Optional `take_home_dock_m` stores the reference mouth
centre as `[depth_m, lateral_m]` in arm_mount. When a fitted cavity is available,
take-out translates the view by the mouth's horizontal offset and checks the
new joints against their limits and the true-size cavity and door geometry.
For offsets over 0.15 m or when a check fails, it uses the reference view.

Before wrist detection, executing take-out uses cuRobo to reach the selected
configuration if the arm is more than 1° per joint from it. The move uses
`take_approach_speed_scale` and keeps the gripper unchanged. A dry run requires
the arm already at the selected view. The `allow_execute` and goal `execute`
gates apply to this move.

## Validated Gen 1.5 test settings

The real and mock alternative fragments override the node defaults with the attended
2026-12-08 motion configuration. The fragments now use shared SAM3 instead of the
YOLO detector used in that test; retrieval with SAM3 needs an attended pass. These
values are setup-specific and need validation on another robot or microwave installation.

| Parameter                                            | Fragment value                | Purpose                                                                               |
| ---------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------- |
| `container_detector`                                 | `sam3`                        | Shared SAM3 perception; brim YOLO requires idle-memory measurements before deployment |
| `dock_depth_m`                                       | `[0.85, 0.95]`                | Opening centre ahead of arm_mount, m                                                  |
| `dock_lateral_m`                                     | `[-0.30, -0.05]`              | Opening centre right of arm_mount, m                                                  |
| `dock_yaw_deg`                                       | `[-5.0, 5.0]`                 | Dock yaw limits, deg                                                                  |
| `dock_line_up_s`                                     | `0.0`                         | One-shot alignment refusal                                                            |
| `timeout_s`                                          | `45.0`                        | Cavity-fit timeout, s                                                                 |
| `cavity_height_offset_m`                             | `-0.021`                      | Lower the fitted microwave by 21 mm                                                   |
| `cavity_brim_height_m`                               | `0.060`                       | Grasp tool height above modeled glass, m                                              |
| `cavity_grasp_depth`                                 | `-0.025`                      | Grasp target 25 mm short of detected brim front                                       |
| `impedance_in`                                       | `0.0`                         | Entire insertion in position control                                                  |
| `take_approach_speed_scale`, `take_exit_speed_scale` | `0.6`                         | Fractions of planned speed                                                            |
| `take_home_joints`                                   | Seven angles in the fragments | Fixed tested wrist viewing pose, radians                                              |
| `take_home_dock_m`                                   | Unset                         | Disable automatic view shifting with cavity-fit jitter                                |

The fixed viewing pose is reached only after the live cavity and door obstacles are
loaded into the planner. A dry run requires the arm already at that view. The real
fragment keeps execution disabled by default, and normal orchestrator wiring remains
unchanged. Temporary robot-specific test launchers and recordings are not shipped.

### Hardware evidence and limits

Attended Gen 1.5 tests on 2026-12-08 completed viewing, detection, insertion, gripper
closure, lift, withdrawal and level carry near home with position-only insertion and
a 60 mm grasp height. Initial tests used `cavity_grasp_depth: -0.015`; the final tested
setting was `-0.025`. The latest full run is recorded as
`take_out_20261208T233852_700213Z_544a3cc3` and returned `returned: true`, with gripper
closure 0.935. That run does not independently verify grasp success; visual operator
confirmation is still required. An earlier full retrieval was visually confirmed.

The approach now attaches its gripper target to the accepted arm trajectory rather
than returning on an opening threshold that a fully open gripper already satisfies.
The requested pre-insertion aperture of 0.50 was reached on the arm. Its measured
aperture and the local collision gates still run before insertion.

The session also exposed failures that remain relevant:

- Dock-boundary refusals, including 5.017 degrees of yaw against a 5-degree limit.
- A -0.035 m grasp trial withdrew successfully but left joint 6 at its position limit;
  the carry and subsequent viewing move were refused until the arm was moved clear.
- A lift was halted by ownership revocation. The recording shows the owner changing
  from `arm_panel` to none without an active e-stop flag; the caller is unknown.
- One level carry was refused at 2.23 degrees of planned tilt against the 2-degree
  limit. The shared tolerance was not relaxed.

A refused final carry currently leaves the arm at the withdrawal endpoint and returns
`returned: false`, while the action still reports success. A successful result alone
therefore does not prove the carry completed. The held container volume is not included
in the local collision checks. The door angle is assumed to be 90 degrees, not freshly
measured on each run. No claim of demo-ready status follows from these tests.

## Per-run recording

`record_bag` defaults to `false`. With `true`, for place, take-out, dry runs and mock runs, each
accepted action creates `state_dir/runs/<action>_<UTC timestamp>_<unique id>/bag`
(sqlite3 ROS 2 bag) and a sibling `run.json`. The existing `state_dir` volume keeps
these across container restarts. A successful result includes `bag_path` and
`recording_errors`; failed runs log their bag path before behavior begins.

| Parameter      | Default | Meaning                                                       |
| -------------- | ------- | ------------------------------------------------------------- |
| `record_bag`   | `false` | Record each action; startup failure refuses before motion     |
| `bag_frame_hz` | `1.0`   | Maximum synchronized camera sets per second                   |
| `bag_state_hz` | `25.0`  | Maximum joint, tool and gripper messages per second per topic |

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

The bag-only `/microwave_grab/run_event` topic stores start settings and the final
result or exception. `run.json` also stores message counts and any recording I/O
errors. Failures include a synchronous error log and traceback; cancellation and
exceptions close the bag just like success. Startup recording errors refuse the
action; later recording errors are reported without interrupting arm cleanup.
SIGKILL, power loss, or disk failure can still prevent a clean final bag.

Inspect using `ros2 bag info <bag_path>` or open the bag directory in Foxglove.

## Take-out withdrawal

After lifting, local IK plans a fixed-heading, level withdrawal. With a fitted
cavity, the tool pitches 14° nose-up over a nominal 24 mm rise to raise the
far edge of the held container. Planning from measured joints shortens the
rise to as little as 10 mm to account for an elevated grasp. The withdrawal distance uses the brim point and holder
diameter to clear the mouth. The path is checked before approach, insertion and
lift. The one checked from the end of the measured-start lift runs when the arm
stops there (0.1 deg); otherwise it is regenerated from measured joints. Local paths use true-size
microwave clearance checks. HOME and approach use cuRobo's collision layers.

With `take_return_joints` set (seven joints, rad: the driver's home preset), the microwave take-out ends with a
level carry to near home: `go_to_ee_pose(..., orientation_hold=HOLD_LEVEL)` to the pose with the arm in those
joints 1-4 and the wrist turned to the tilt the hand left the oven with (the hand pointing where the preset's
does), the oven still in the planner's world
(the held container is not). The result's `returned` says whether it got there; refused, the arm holds the
container where the withdrawal left it and the action still succeeds. Unset: no carry.

## Take-out drive-out

With `drive_out` (the default) a microwave take-out with a fitted cavity ends with the chair, not the arm
(`drive_out.py`, after fridge_peering_mode's "wheels first" retreat, PR #153). The engine declares `"base"`, so
the orchestrator grants it the base; it drives it through `self.base` in SHARED and never calls a control service.

1. Just before the lift, SHARED is asked for in the background: the stick stops driving the chair, which stands
   still, and the MIB broadcasts the stick on `/rammp/joystick/xy_twist`.
1. After the lift the arm holds its joints (the driver holds them, nothing is streamed) and rides with the chair.
   The panel says "Back up with the joystick" with a bar filling as the container comes out. The stick's pull back
   drives the chair backward as in ENABLED (the same speed for the same stick on the MIB's active profile, no cap);
   its turn and its push forward are ignored while the arm is out in front.
1. When the held container's far edge (the wrist camera's brim point plus one holder diameter, fixed in the tool
   frame at the grasp) and the fingertips are `drive_out_clear_m` outside the mouth the scene camera measured, the
   arm goes back to the joints it had when the goal began, level (cuRobo `HOLD_LEVEL`, the wrist turned to keep the
   container's tilt), without stopping the chair. Before it is sent, the oven's boxes in cuRobo's world are moved
   by the chair's travel and the plan is checked to keep `drive_out_person_clear_m` from the user's boxes
   (`body_check.py`). Refused: the arm holds the container where it is.
1. Once the arm's move is over and the stick has been centred 0.5 s, driving is handed back (ENABLED). With the arm
   home the stick drives fully in between.

How far out the container is: FK of the measured joints against the mouth, minus the chair's backward travel. The
travel is the smaller of the odometry's forward speed integrated (never its pose, whose heading drifts) and the
commanded twists through `drive_out_accel_mps2`; a gap over `drive_out_disagree_m` stops the chair. The result's
`drive_out` records both, the depth at the start and whether the arm got home.

The arm withdraws by itself as before when the chair can't be driven: SHARED refused, no joystick within 1 s, or
the oven more than 30° off the chair's axis. Stop, a cancel, a failure or an e-stop stop the chair (zero twists,
then IDLE) and the arm where it is, the gripper holding.

A fully closed gripper reading does not establish an empty grasp and does not
block lifting or retreat. Finger motion and insufficient closure still refuse.
Run results record the actual arm states and whether local exit clearance was checked.

## Microwave retrieval collision model

Before HOME or approach, real `take_out` goals segment the cavity with SAM3's
`inside of microwave` prompt and the body with a separate `microwave` request.
The known-size cavity fit supplies the gravity-aligned frame. Exterior-front
mask depths supply the surrounding rectangle, excluding the open door and
interior points. Four wall boxes plus a back leave the cavity empty; the right
wall includes the control panel. This uses the measured cavity depth and a
configurable back-wall thickness, rather than inferring hidden walls from depth.

The finite left-door slab uses the microwave opener's saved `hinge`,
`closed_normal`, `closed_grasp_pos`, `door_z`, and its optional model dimensions.
It uses the same default grasp-to-face offset (6.7 cm), free edge beyond grasp
(6 cm), thickness (4 cm), and height padding (2 cm per side) as the existing
model. It does not include a separate protruding door-handle obstacle.
The slab opens outward at a configured **90 degrees**. That angle is an
assumption, not a visual measurement; the actual door must match it.
Missing, malformed, or spatially inconsistent geometry refuses before HOME.
Reopen/re-detect after moving the wheelchair or microwave: the saved coordinates
are in `arm_mount`, not an appliance-fixed frame.

The opener defaults to `/microwave_data/door.json`. Its real fragment mounts
host `/tmp/microwave_data` there. The grab real fragment mounts that same directory
read-only. Override these mappings together if the deployment uses another path.
Native launch also accepts `door_geometry_file:=...`.

With `debug_files` the node saves the geometry in `state_dir/last_microwave_scene.json`. It sends
the shell and door boxes to cuRobo before HOME. The planner retains the robot
collision scene. The boxes stay in place for the take-out, with bounded cleanup
on success, failure or cancellation. The orchestrator also resets cuRobo on exit.

HOME and approach are cuRobo-planned against the model. Local insertion, lift,
and withdrawal keep their existing IK geometry and impedance behavior, with
additional dense PyBullet checks of the arm and both gripper extremes against
the same boxes. Checks run during initial planning and on measured-state
replans. A check measures only the links within 5 cm of a box (the same
smallest distance as the full 0.5 m query wherever anything is nearer, in a
third of the time), and logs "nothing within 50 mm" for a path that stays
farther. They check nominal trajectories; they do not guarantee clearance under
tracking error or impedance deflection. **The held container is not modelled.**
Direct fridge goals retain their earlier behavior and do not use this scene.
Mock mode skips geometry acquisition and arm access.

| Parameter             | Default                     | Meaning                                              |
| --------------------- | --------------------------- | ---------------------------------------------------- |
| `door_geometry_file`  | `/microwave_data/door.json` | Opener's saved geometry, mounted read-only           |
| `door_open_angle_deg` | `90.0`                      | Assumed outward opening at the left hinge            |
| `door_alignment_m`    | `0.08`                      | Maximum saved/live front and left-hinge disagreement |
| `door_alignment_deg`  | `10.0`                      | Maximum saved/live front-normal disagreement         |
| `microwave_wall_m`    | `0.02`                      | Model back-wall thickness, metres                    |

`take_clear_min` (default `0.005` m, 5 mm) gates the local grab arm/gripper paths.
`clear_min` remains 0.01 m for the copied direct placement behavior.
New parameter defaults are listed in both deployment fragments.

Validation so far uses offline synthetic geometry and mocked lifecycle/planning
checks. This model has not been validated on the robot or in a live cuRobo run.

### Local collision checks for staged grasp actions

`planner_config` (default `/config/robot/curobo/planner.yaml`) supplies the persistent
layer geometry for the PyBullet checks used by `move_to_grasp` and `finish_grasp`.
The capability reads this robot configuration locally. cuRobo manages its own robot
collision scene and receives only the added microwave boxes.

These actions require a deliberately staged legacy insertion and
`cavity_model: false`. A stopped cavity-model take-out may be holding the
container inside the oven. The staged actions refuse that state and require
operator assistance.

### Cavity-registered door and retrieval HOME

The door's saved handle-to-hinge span and height supply its dimensions. Its
collision pose is registered to the live body's left outer edge and exterior
front plane in the cavity frame, with its height centered on the live exterior.
The saved pose is still checked for gross disagreement; registration
does not relax those checks. The opening angle remains an assumed 90 degrees.
The hinge edge is a geometric approximation, not a newly detected physical pivot.

Exterior bounds use the largest image-connected front-depth component, closing
small stereo holes before selection. The numeric bounds use only measured points,
with 0.1/99.9 percentiles to retain the narrow surround. Disconnected mask regions
at similar depth no longer enlarge the body or shift the door hinge. Any surrounding wall thinner than 5 mm refuses the
model rather than accepting a nearly missing wall or shrinking the cavity.

`take_home_joints` in the real and mock fragments uses the fixed Gen 1.5 viewing
pose tested on 2026-12-08, overriding the historical node default. This is a saved per-setup pose, not the robot's
current joints captured anew on every grab. Repositioning the robot still needs
model reinspection and a suitable viewing configuration.

### Fixed exterior dimensions for microwave retrieval

Retrieval now uses only the live cavity fit; it does not request an exterior
microwave segmentation. In the cavity frame, the control panel is 0.127 m
(5 inches) wide, starting at the cavity's right edge. Top and bottom borders
are each 0.0254 m (1 inch). The left and back walls retain `microwave_wall_m`
(default 0.02 m). The known cavity depth and front recess remain unchanged.
The door is anchored to this fixed surround's left front edge, with saved door
width/height and assumed 90-degree opening. These dimensions replace the earlier
live exterior-fit descriptions for retrieval; the copied direct place behavior
is unchanged.

| Parameter                 | Default  | Meaning                         |
| ------------------------- | -------- | ------------------------------- |
| `microwave_panel_width_m` | `0.127`  | Right-side control panel width  |
| `microwave_border_m`      | `0.0254` | Top and bottom border thickness |

### Detection-verified retrieval HOME

The real and mock fragments use the Gen 1.5 viewing configuration tested on
2026-12-08, superseding the earlier 2026-11-18 detection pose. The node's own default
remains historical; supply the fragment parameters when launching natively. A fixed
view avoids requesting a new arm pose for small cavity-fit changes. A successful
detection alone does not establish that a retrieval path is collision-free.

### Door inner edge at the cavity boundary

At the assumed 90-degree opening, the door slab's rightmost surface is aligned
with the cavity rectangle's left edge. All 4 cm of door thickness extend to the
left, outside the opening. The slab still extends outward from the exterior
front plane and keeps the saved width and height. This supersedes the previous
outer-surround hinge anchor. Local grab clearance remains 5 mm; this is a model
placement change, not a reduction in collision checking.

### Closest-point diagnostics

Each path check records millimetre clearance to three decimal places, the sampled
joints, gripper extreme, link/obstacle pair and the closest surface points in
`arm_mount`. With `debug_files`, `state_dir/last_clearance.json` stores the most recent checked path
minimum (or the first threshold violation); `last_clearance_refusal.json` retains
the most recent clearance refusal. The surface
points can be projected onto the camera image or inspected as a 3D segment. They
are model-space distances, not measured physical clearances. Insertion/lift/retreat
remain locally generated paths checked against the microwave boxes; the held
container is still not modelled.

### Validation still required

Before deploying `brim_yolo`, measure and report its idle CPU/GPU memory alongside
`grab_container`; this engine loads a separate copy. Shared SAM3 remains the fragment default.

The fragments use `impedance_in: 0.0`. Before enabling impedance insertion, verify on
an attended arm that cancellation holds the measured joints safely and determine
whether the driver stays in impedance. `exit_impedance` cannot submit its POSITION
hold after cancellation, and `ArmInterface.end_action` only cancels goals and closes
streams. If the driver remains compliant, add and validate the position hold in a
separate shared-arm change before enabling this mode.

The 20 s optional line-up budget leaves more of the orchestrator's 120 s for motion,
but does not guarantee retrieval finishes within 120 s. Validate total duration on
the deployment; previously measured retrievals ranged from 27 to 135 s.
