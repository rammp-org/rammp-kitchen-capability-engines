# Button Press Capability — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @EvuhLi
**Tier:** experimental

## What it does

Presses one button on the microwave's control panel with the Kinova arm. Its action
`press_button` finds the microwave (scene camera first, then the wrist camera's button model),
stages in front of the panel with a cuRobo move, re-detects the button from about 25 cm, plans and
gates every straight leg in a kinematic sim, then goes to a pre-press spot, presses by touch (the
driver's `ee_twist` stream, stopped by the wrist torques), and returns to where the arm started.
The UI is offered two actions: Start, and "Choose a button to press", where the user picks the button on the
touchscreen at the staging pose (below). It is activated when the user selects a `microwave`. Without it, no kitchen task can start the
microwave.

**The arm moves only with `allow_execute: true`.** Otherwise every action is a dry run: detect,
plan and gate, nothing commanded, and the result says `dry_run: true`.

A run that fails its own checks (a detection, a refused leg, a press that felt nothing) or a cuRobo plan
refused before anything moved goes back to where it started first: straight out from the panel when
close to it, then cuRobo to the start joints. A cuRobo move refused because a joint sits at its limit
turns that joint off it and tries once more. A motion the driver fails (an e-stop, control lost, a
tracking abort), a cancel, or bad arm state leaves the arm holding where it stopped, and the action
ends there. The approach, the press
and the return are not pausable: a cancel during them can leave the fingertip at the panel.

## Publishes

| Topic                       | Type                        | Rate            | Meaning                                                                                                   |
| --------------------------- | --------------------------- | --------------- | --------------------------------------------------------------------------------------------------------- |
| `/button_press/status`      | `std_msgs/String`           | 1 Hz            | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |
| `/button_press/target_pose` | `geometry_msgs/PoseStamped` | once per action | The planned pre-press tool pose, for viewing                                                              |

Choosing on the screen, it also publishes the engine overlay camera through the engine (`ctx.publish_overlay_image`,
the UI bridge's shared overlay topic, 720 x 720 at up to 20 Hz) from the staging pose to the end of the run, and
shows and hides it (`ctx.set_overlay_visible`).

Through `self.arm` it uses the arm driver's state topics, `/execute_joint_trajectory`,
`/go_to_ee_pose`, the `ee_twist` stream and `/setpoint/gripper`, only while an action runs.

## Subscribes

Only while an action runs; the scene camera and the detections only during the first look.

| Topic                                                                                                                 | Type                                               | Required | Meaning                                             |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | -------- | --------------------------------------------------- |
| `/tf`, `/tf_static`                                                                                                   | `tf2_msgs/TFMessage`                               | yes      | Arm and camera mounts into `arm_mount`              |
| `/wrist_camera/color/{image_raw,camera_info}`                                                                         | `Image`, `CameraInfo`                              | yes      | Dome detection                                      |
| `/wrist_camera/<depth_topic>`                                                                                         | `sensor_msgs/Image`                                | yes      | Depth **aligned to colour**                         |
| `/scene_camera/color/{image_raw,camera_info}`, `/scene_camera/<scene_depth_topic>`, `/scene_camera/depth/camera_info` | `Image`, `CameraInfo`                              | no       | First look; without it the wrist camera looks first |
| `/perception/object_detections`                                                                                       | `rammp_perception_interfaces/msg/ObjectDetections` | no       | The scene segmenter's microwave narrows the search  |

## Orchestrator interface

Served under `/button_press/`, types from `rammp_orchestrator_interfaces`:

| Name                           | Type                   | Meaning                                       |
| ------------------------------ | ---------------------- | --------------------------------------------- |
| `/button_press/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/button_press/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/button_press/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/button_press/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action         | Params                                                                                                                                                                                                                                                                                                                                   | Result payload                                                                                     |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `press_button` | `target` (`start_30s` default, `timer_clock`, `stop_eco`, `power_level`, `wgt_time_defrost`), `presses` (0–10, default 1; 0 = go to the spot and back), `no_return` (default false), `choose_on_screen` (default false: the user picks the button at the staging pose; `target` is where staging aims, and what is pressed without a UI) | `{"dry_run", "pressed", "returned", "target", "moved", "log_file"}` (`target`: the button pressed) |
| `press_start`  | none from the UI (the count is asked on the panel); standalone, `presses` (default 1)                                                                                                                                                                                                                                                    | the same                                                                                           |
| `press_chosen` | none: one press of the button the user picks on the screen (below)                                                                                                                                                                                                                                                                       | the same                                                                                           |

A failed action's `error_code` is `<step>_failed`, the step being `preflight`, `detect`, `stage`,
`redetect`, `choose` (no choice in 10 minutes; the arm goes back to the start), `plan`, `approach`, `press` or
`return`; the node's log says why ("HOLDING HERE": the
arm holds where it stopped). After a failure in `approach`, `press` or `return` the fingertip may
be at the panel, so those are never `recoverable`: a retry could press the button again, and a
cuRobo move starting at the panel could hit the microwave (cuRobo's world has it, padded, so it may
also refuse to plan from there). The same goes for a
cancel during those steps. Move the arm clear by hand before the next action.

```bash
make action CAP=button_press ACTION=press_button PARAMS='{"target": "start_30s"}'
```

`availability()` offers the UI only the registered actions (`press_start`, `press_chosen`); `press_button` stays
callable directly (`make action`, a goal), unchanged.

### The UI's one-button actions

Each presses one button, then returns the arm to where it started (`node.py` `UI_ACTIONS`). Of these only
`press_start` is registered for now (`UI_OFFERED`, 2026-12-08, with `press_chosen`): the pitched press and its aim
are set up for START. The others are a line in `UI_OFFERED` away:

| Action              | `target`           | Panel name  |
| ------------------- | ------------------ | ----------- |
| `press_start`       | `start_30s`        | Start       |
| `press_power`       | `power_level`      | Power       |
| `press_timer_clock` | `timer_clock`      | Timer/Clock |
| `press_defrost`     | `wgt_time_defrost` | Defrost     |
| `press_stop_eco`    | `stop_eco`         | Stop/Eco    |

Panels (`capability_ui.RunUI`, `shared/capability_ui`), all with **Stop**:

1. With `allow_execute` false it shows "Press <name>: not started" with Done and fails
   `execution_disabled` (recoverable). It never dry-runs from the UI.
1. "How many presses of <name>?" with 1–5. Stop cancels the action, nothing moved. No answer in
   10 minutes: a notice, then `no_answer` (recoverable). Standalone (no UI session) nothing is
   asked: the goal's `presses`, 1 by default.
1. The progress panel: each step in words and a bar. Its **Stop cancels the action as the
   orchestrator's cancel does**: `self.arm` stops the motion in flight (not only between steps)
   and the arm holds where it is. A "Stopped" notice follows with Done; stopped in `approach`,
   `press` or `return` it adds that the fingertip may be at the panel.
1. "Pressed <name> n times." with Done, or the error with Done.

A failure before the fingertip reaches the panel that is `recoverable` (a refused check in
`preflight` … `plan`) shows its reason with a "Press <name>" button to run the same press again
(same count) and Stop. A failure in `approach`, `press` or `return`, a driver failure
(`MotionFailed`, e.g. an e-stop), an `ArmError` or a bug is shown with Done only, never retried. Every
final notice waits up to 60 s for Done before the action returns.

A failure panel says what happened, where the arm is and what to do (`ui_text.py`). Where the arm is
comes from the run itself: if the arm is at its start joints (`Run.at_home()`: every joint within
1 deg of the joints read in preflight, read from `/joint_states` only) it says "The arm is back where
it started."; otherwise it says by step: nothing moved (`preflight`, `detect`), holding where it stopped,
or, in `approach`, `press` or `return`, that the fingertip may be at the buttons, with "move the arm
clear" as the next step.

The panels go to the UI bridge through the engine's `ctx.update_user_panel()` / `ctx.poll_ui_event()`.
`ui_bridge_node_name` (default `ui_bridge_node`) selects `/ui_bridge_node/request_user_input` and its
`/update` service. JSON shapes are in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

### Choosing the button on the screen (`press_chosen`, `choose_on_screen`)

README: Choosing the button on the screen has the pictures. The run is the same up to the re-detect at the staging
pose; then, the arm holding still (step `choose`):

1. The engine overlay camera shows the wrist image framed on the five domes, each a translucent blue disc with its
   name (Power, Defrost, Timer, Stop/Eco, Start 30s); title "Tap a button to press". The panel asks "Which button
   should the arm press?" with the five as buttons and Stop.
1. A tap on a disc, its name, or within 5 mm of its edge picks the nearest dome (yellow); a tap on nothing says
   "No button there" and changes nothing. The panel asks "Press <name>?" with Press, Choose another and Stop.
1. Press plans and runs the press for that dome. The overlay keeps the picture of the choice with the chosen dome
   and the step in words, and is hidden when the run ends (done, failed, stopped or cancelled).

`press_chosen` asks no count (one press) and names the button on its panels once it is picked. Stop while choosing
cancels the action (the arm holds at staging); no choice in 10 minutes fails `choose` (recoverable; the arm goes back
to the start). With no UI session the run presses `target` and never waits; with a panel but no overlay, the five
panel buttons only. The dome's name is Stop/Eco, never "Stop", so it can't be mistaken for the panel's Stop. Mock
and offline only so far: not run on the arm or RammpUI.

### The user's panel (`press_button`)

Run by the orchestrator, `press_button` shows a panel on the UI (`ui_panel.py`, through the engine's
`ctx.update_user_panel` / `ctx.poll_ui_event`): the current step in words, a progress bar, a pause
control on the pausable steps, and a **Stop** button. A dry run says so on the panel.

Stop ends the action as a cancel does: its status is cancelled and the arm holds where it is. It is
read at the run's checkpoints (between moves, in the press's own waits, and while paused), so a move
already sent to the driver finishes first. It is not an e-stop.

Standalone (`use_orchestrator:=false`) there is no session token and nothing is shown.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment (flatbot's values). A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy passes them as a
params file.

| Name                  | Default (fragment)             | Meaning                                                                                                                                            |
| --------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_orchestrator`    | `true`                         | `false` runs standalone: no registration, drive it by CLI                                                                                          |
| `mock`                | `false`                        | `true` skips hardware (the mock alternative sets it)                                                                                               |
| `ui_bridge_node_name` | `ui_bridge_node`               | The UI bridge node the panels go to (`/<name>/request_user_input`)                                                                                 |
| `allow_execute`       | `false`                        | `true` lets the action move the arm. Attended runs only                                                                                            |
| `mount_rpy_deg`       | `[0.0, 30.0, 0.0]`             | The arm base's orientation in `arm_mount` (the robot's `mount.yaml`)                                                                               |
| `camera_frame`        | `""`                           | Wrist camera optical frame; `""` = the colour image's own `frame_id`                                                                               |
| `camera_ns`           | `/wrist_camera`                | Wrist camera namespace                                                                                                                             |
| `depth_topic`         | `depth/image_rect_raw`         | Wrist depth under `camera_ns`, aligned to colour                                                                                                   |
| `far`                 | `scene`                        | First look: `scene` (scene camera, falls back to wrist) or `wrist`                                                                                 |
| `scene_ns`            | `/scene_camera`                | Scene camera namespace                                                                                                                             |
| `scene_depth_topic`   | `depth/image_rect_raw`         | Scene depth under `scene_ns`                                                                                                                       |
| `detections`          | `true`                         | Narrow the scene search to the segmenter's microwave box                                                                                           |
| `prepress_aim_mm`     | `[7.0, -11.0]`                 | The pre-press spot this far off the button's detected centre, x right / y up (mm): gen_1_5's, one fingertip's top edge on the button (README)      |
| `log_dir`             | `""`                           | A folder per action here: `run.jsonl`, `console.log`, `bag/`; `""` = none, nothing written (debug: `/button_press_data`)                           |
| `button_engine_dir`   | `/config/button_press/engines` | The button model's TensorRT engine is read from here; none there: the node builds it (~6 min, torch meanwhile). `""` = the weights on torch        |
| `record_bag`          | `false`                        | With `log_dir`, a rosbag of each run in its folder (`bag.py`): cameras at `bag_frame_hz`, arm state 10 Hz, WARN+ logs, tf. Skipped under 2 GB free |
| `bag_frame_hz`        | `1.0`                          | Camera frames a second in the rosbag                                                                                                               |

**Collision checking** (`collision.py`): every panel estimate (the first look, the re-detect at
staging) models the microwave and its counter as boxes. Execute runs load them into cuRobo's world
(`self.arm.set_obstacles`) before any long move, and a long move is refused without them; the
the action clears them as it ends, cancelled or not. The approach and the straight lead-in to staging are checked on
the driver's model, closed gripper, at least 0.5 cm from every box (dry runs too). The press
strokes, the way back from the button and the straight retreats are not. The microwave's depth and
the counter's reach are guesses (`MICROWAVE_DEPTH_M`, `COUNTER_OUT_M`): measure them. The door
handle is not modelled.

The pre-press spot is computed (README: The pre-press spot): `prepress_aim_mm` is its only per-rig
correction. A per-rig constant that is not a parameter yet: the scene finder's
`FACE_CORNER_TO_START_MM` (refine with `tools/scene_offset_from_logs.py` from run logs).

`self.arm` reads these `arm.*` parameters once at startup and refuses changes
afterwards. They are set per robot like any other. The fragment sets
`arm.go_to_track_m` to 0.05: the long cuRobo moves only need to end near their goal.

| Name                           | Default                                            | Meaning                                                    |
| ------------------------------ | -------------------------------------------------- | ---------------------------------------------------------- |
| `arm.dt`                       | `0.02`                                             | Trajectory sample spacing (s)                              |
| `arm.joint_speed`              | `0.85`                                             | Peak joint speed of joint moves (rad/s)                    |
| `arm.cart_speed`               | `0.16`                                             | Peak tool speed of Cartesian paths (m/s)                   |
| `arm.contact_joint_speed`      | `0.5`                                              | Peak joint speed of contact moves (rad/s)                  |
| `arm.contact_cart_speed`       | `0.09`                                             | Peak tool speed of contact moves (m/s)                     |
| `arm.min_duration_s`           | `1.0`                                              | Shortest trajectory duration (s)                           |
| `arm.cart_step_m`              | `0.02`                                             | Longest Cartesian step before IK (m)                       |
| `arm.cart_step_deg`            | `5.0`                                              | Largest Cartesian turn per step before IK (deg)            |
| `arm.rot_equiv_m`              | `0.15`                                             | Travel a 1 rad turn counts as when timing a path (m)       |
| `arm.max_knot_jump_deg`        | `20.0`                                             | Largest joint change between Cartesian knots (deg)         |
| `arm.path_tol_rad`             | `0.15`                                             | Per-joint tracking tolerance of trajectories (rad)         |
| `arm.gripper_force`            | `0.5`                                              | Default gripper force (0..1)                               |
| `arm.gripper_speed`            | `0.5`                                              | Default gripper speed (0..1)                               |
| `arm.frame`                    | `"arm_mount"`                                      | Frame of go_to_ee_pose goals and /ee_state                 |
| `arm.sender_id`                | the engine id (RammpArm standalone: `"microwave"`) | sender_id on goals (the engine id under the engine)        |
| `arm.go_to_speed_scale`        | `0.3`                                              | speed_scale of go_to goals (0.01..1)                       |
| `arm.go_to_timeout_s`          | `120.0`                                            | go_to planning plus execution limit (s)                    |
| `arm.go_to_track_m`            | `0.05`                                             | go_to_ee_pose: largest tool error at the end (m)           |
| `arm.go_to_track_deg`          | `2.0`                                              | go_to_joint_config: largest end joint error (deg)          |
| `arm.max_ik_err`               | `0.02`                                             | IK position error above which a pose is unreachable (m)    |
| `arm.max_step_jump_deg`        | `20.0`                                             | Largest joint change of a planned step (deg)               |
| `arm.max_continuous_delta_deg` | `170.0`                                            | Largest short-way step of a free joint (deg)               |
| `arm.keep_out_err`             | `9.0`                                              | IK error reported for a keep-out solution (m)              |
| `arm.ik_max_iterations`        | `200`                                              | PyBullet IK iterations per solve                           |
| `arm.clearance_query_m`        | `0.5`                                              | clearance() ignores bodies farther than this (m)           |
| `arm.fingertip_open_rad`       | `0.0`                                              | Sim finger joint angle with the gripper open (rad)         |
| `arm.finger_closed_rad`        | `0.7`                                              | Sim finger joint angle with the gripper closed (rad)       |
| `arm.state_wait_s`             | `10.0`                                             | First arm call: wait for the driver's state (s)            |
| `arm.state_stale_s`            | `0.5`                                              | Motion state older than this is an error (s)               |
| `arm.diagnostics_stale_s`      | `3.0`                                              | /diagnostics older than this is an error (s)               |
| `arm.goal_accept_s`            | `5.0`                                              | Wait for the driver to accept or reject a goal (s)         |
| `arm.result_margin_s`          | `30.0`                                             | A trajectory's result may come this long after its end (s) |
| `arm.poll_s`                   | `0.01`                                             | Poll period of a running motion (s)                        |
| `arm.cancel_settle_s`          | `0.4`                                              | Wait for a cancelled goal to settle (s)                    |
| `arm.halt_status_wait_s`       | `0.2`                                              | After a HALTED goal, wait for an e-stop status (s)         |
| `arm.planner_wait_s`           | `5.0`                                              | Wait for the cuRobo planner's action server (s)            |
| `arm.go_to_settle_s`           | `0.3`                                              | After a go_to goal, let the state catch up (s)             |
| `arm.gripper_period_s`         | `0.02`                                             | gripper() setpoint period (s)                              |
| `arm.gripper_moved`            | `0.002`                                            | gripper(): position change that counts as moving (0..1)    |
| `arm.gripper_judge_after_s`    | `0.5`                                              | gripper(): judge the fingers still only after (s)          |
| `arm.gripper_still_s`          | `0.3`                                              | gripper(): still this long means settled (s)               |
| `arm.plan_timeout_s`           | `30.0`                                             | Wait for a cuRobo plan (s)                                 |
| `arm.service_wait_s`           | `5.0`                                              | Wait for a service server to come up (s)                   |
| `arm.service_call_s`           | `10.0`                                             | Wait for a service's answer (s)                            |
| `arm.stream_timeout_s`         | `0.1`                                              | stream(): default setpoint timeout of a session (s)        |
| `arm.publisher_match_s`        | `1.0`                                              | Wait for a new publisher to reach the driver (s)           |
| `arm.close_stream_wait_s`      | `1.0`                                              | Wait for /close_stream's answer (s)                        |
| `arm.mock_joints`              | `[0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]`        | Mock mode: the joints it starts at (rad, J1..J7)           |
| `arm.mock_urdf`                | `""`                                               | Mock mode: the URDF file make_sim() loads (empty: none)    |

## Hardware

No devices of its own: it reaches the arm, the gripper and both cameras through their drivers'
topics. It needs the arm with a closed 2F-85 gripper (preflight closes an open one on an execute
run), a wrist RGB-D camera with depth aligned to colour (from ~22 cm), and optionally a fixed scene
camera seeing the microwave's front.

**Per robot:** the camera mounts in tf (rammp-deployments `transforms/`), `mount_rpy_deg`, and the
pre-press offset measured on that robot against those mounts.

## Alternatives

| id                  | What it is                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------ |
| `button_press_real` | The module proper                                                                          |
| `button_press_mock` | Same interface, no hardware — every action succeeds at once as a dry run, nothing is moved |
