# Microwave Place — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @seanliyucheng
**Tier:** experimental

## What it does

Puts the container the gripper is already holding (after `grab_container`) into the open microwave. It
finds the microwave's opening with the scene camera (the known-size opening fitted to SAM3's cavity mask,
checked with depth), models its body from the scene mask and uses the shared `door_common` collision model
from the microwave's `door.json` for its open door and body. It tries side shifts and hand headings until
one the arm can reach passes, plans a side shift and cuRobo's level transit to in front of the opening
(checked against those boxes) and a straight line in, and runs the three as one position-control motion.
The solid body box is not used to check the cavity insertion, and this model does not check the turntable or
interior clearance. It lowers the container onto the turntable glass in impedance until the glass
stops it, opens the gripper part way in place, pitches the hand 10 deg nose-down so the container slides
off the fingers, and backs out level with the hand tilted. Nothing from the line in on is
collision-checked. Without it the microwave demo has no way to put the food in.

## Publishes

| Topic                     | Type              | Rate | Meaning                                                                                                   |
| ------------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/microwave_place/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

| Topic                                | Type                                           | Required | Meaning                                          |
| ------------------------------------ | ---------------------------------------------- | -------- | ------------------------------------------------ |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | yes      | The scene camera's pose in `arm_mount`           |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes      | Depth aligned to color, paired with SAM3's frame |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes      | Intrinsics                                       |
| `/perception/object_detections_3d`   | `rammp_perception_interfaces/ObjectDetections` | no       | Declared for the locate topics; not used         |

It also calls `/perception/sam3/detect` (`rammp_perception_interfaces/srv/Detect`, prompts "inside of
microwave" and "microwave" on `/scene_camera/color/image_raw`). Through `self.arm` it also uses the arm driver
and the cuRobo planner (`plan_to_pose` with `HOLD_LEVEL`, and `set_obstacles` for task-owned boxes). The
planner deployment supplies the robot collision scene.

## Orchestrator interface

The UI is offered one one-press action (`availability()` returns only it; the orchestrator sends no params). It
runs a whole action with fixed params under `capability_ui.RunUI` (`shared/capability_ui`):

| Action id            | Button                          | Offered on a tap of | Runs                        |
| -------------------- | ------------------------------- | ------------------- | --------------------------- |
| `place_in_microwave` | "Place Tupperware in Microwave" | `microwave`         | `place` `{"execute": true}` |

The capability's `perception_classes` is `["microwave"]`. Grab Tupperware (taking the container out) is
`microwave_grab`'s: a tupperware or fridge tap offers nothing from this capability. `place` stays callable
directly (dry runs, CLI) but is not offered to the UI.

`ui_test_mode` is an explicit no-motion test switch, not a placement dry-run. It permits only the mapped
`place_in_microwave` UI action when `allow_execute` is false, and that action returns before recording, detection,
planning or hardware commands with `executed: false`, `placed: false`, and `ui_test_only: true`. The UI shows
test-only progress and completion text. Never use this mode for placement.

Every UI action, in `execute()`:

- `allow_execute` false (not mock): a "not started" notice with Done, then `execution_disabled` (recoverable).
  Nothing moves.
- While it runs: one progress panel with **Stop** (sent once; re-sent only if the bridge dropped it, so it no
  longer flashes). Stop cancels the engine's own run, as the orchestrator's cancel does: `self.arm` stops the
  motion in flight and the next `ctx.checkpoint()` raises `Cancelled`. A "Stopped" notice then says what the
  hand was left holding (from the run's last progress phase, e.g. "The hand is holding the container in the
  microwave.").
- A recoverable refusal (`refused`, `recording`) whose message does **not** start with `STOPPED`: the reason,
  with the same action again (button `retry`, labelled Place) and Stop. A tap re-runs it from the start (fresh
  run bag, detection and plan). These are checks that refused before the arm started on the place proper.
- A refusal starting `STOPPED` (anything once the arm has started on the place proper: the node prefixes any
  refusal from `run_place` that doesn't already), any other error, or an exception (e-stop, control taken): a
  "failed" notice with the reason and what the hand holds, Done only, never retried.
- Success: a Done notice. Mock: "Mock: ... No arm motion."
- Every final notice is waited on for at most 60 s before `execute()` returns or raises. An orchestrator
  cancel shows nothing more (the orchestrator has taken the UI back). Without a UI session nothing waits: the
  error is returned.

The engine uses the direct UI bridge API (`ctx.update_user_panel()` / `ctx.poll_ui_event()`).
`ui_bridge_node_name` (default `ui_bridge_node`) selects `/ui_bridge_node/request_user_input` and its `/update`
service. JSON shapes are documented in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

`arm.service_call_s` is 30 seconds in the microwave launch file and deployment
fragments. The launch argument `service_call_s` overrides this value. The executable
uses the shared engine default of 10 seconds when run without a parameter file.

Served under `/microwave_place/`, types from `rammp_orchestrator_interfaces`:

| Name                                                       | Default                            | Meaning                                                                                                                                                                                     |
| ---------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allow_execute`                                            | `false`                            | `true` lets `execute` goals move the arm (attended runs only)                                                                                                                               |
| `ui_test_mode`                                             | `false`                            | Only tests the `place_in_microwave` UI route; reports no placement and sends no hardware commands                                                                                           |
| `state_dir`                                                | `/config/microwave_place`          | Plans and the descent recordings                                                                                                                                                            |
| `frames`                                                   | `3`                                | Locate: this many consecutive detected frames must agree                                                                                                                                    |
| `agree_m`, `agree_deg`                                     | `0.01`, `2.0`                      | ... within this of their median                                                                                                                                                             |
| `timeout_s`                                                | `20.0`                             | Locate (with the "microwave" frame): give up after this (s)                                                                                                                                 |
| `microwave_prompt`                                         | `"microwave"`                      | SAM3's prompt for the oven's outside (the obstacle)                                                                                                                                         |
| `above`                                                    | `0.075`                            | The tool over the glass at the end of the line in (m)                                                                                                                                       |
| `descent_m`                                                | `0.20`                             | m, the line down is aimed this far below the target; the contact stop ends it (0: down to 2 cm over the glass)                                                                              |
| `closer`                                                   | `0.02`                             | The spot this far back from the turntable's middle toward the opening, along the oven's axis (m); the pre-insert pose moves with it                                                         |
| `side_shifts_cm`                                           | `[3, -3, 6, -6, 9, -9]`            | The hand moved this far level to its left (- = right) before the transit, tried in order                                                                                                    |
| `heading_offsets_deg`                                      | `[0.0]`                            | The hand's headings off the oven's axis (+ = left), tried in order with each side shift                                                                                                     |
| `clear_min`                                                | `0.01`                             | The side shift and the transit: every arm and gripper link from the microwave box (m)                                                                                                       |
| `tilt_max_deg`                                             | `2.0`                              | The hand's tilt vs the start, on the transit and the lines                                                                                                                                  |
| `insert_speed`                                             | `0.16`                             | Peak speed of the approach (side shift + transit + line in, one motion) and the back-out (m/s)                                                                                              |
| `lower_speed`                                              | `0.12`                             | The lowering's speed where the glass should be (m/s; contact tuned at it)                                                                                                                   |
| `vz_stop`, `hold_press`, `settle_s`, `early_stop`          | `-0.01`, `0.003`, `0.2`, `0.03`    | The lowering's contact test and hold                                                                                                                                                        |
| `impedance_kq`, `impedance_zeta`, `impedance_torque_limit` | the driver's `rammp_arm.IMPEDANCE` | Joint impedance for the lowering, the gripper opening and the release tilt                                                                                                                  |
| `tip_past_tool`                                            | `0.05955`                          | Closed fingertips past the tool frame (m): the 2F-85 alone, so the sensor puck (which moves the tool frame) doesn't change it. Was `flange_to_tip` 0.17955 = 0.120 + this, without the puck |
| `door_data_dir`                                            | `/microwave_data`                  | Shared with the microwave capability; contains its `door.json` record                                                                                                                       |
| `use_door_model`                                           | `true`                             | false: the side shift and transit are checked against the scene's microwave box only, without `door.json`                                                                                   |
| `depth_topic`, `camera_info_topic`, `detections_topic`     | the scene camera's                 | Locate's topics (the 3D detections are not used)                                                                                                                                            |

The capability engine itself also reads `use_orchestrator` (default `true`; `false` runs standalone: no
registration, drive it by CLI) and `mock` (default `false`; `true` skips hardware, the mock alternative
sets it).

`self.arm` reads the `arm.*` parameters once at startup; they are listed with their defaults in the real
fragment and described in the example capability's interface page.

## Hardware

The Kinova Gen3 arm with the Robotiq 2F-85 gripper and the scene camera, through the arm driver, the
cuRobo planner and rammp-perception's SAM3 node. No devices of its own.

## Alternatives

| id                     | What it is                                                                         |
| ---------------------- | ---------------------------------------------------------------------------------- |
| `microwave_place_real` | The module proper                                                                  |
| `microwave_place_mock` | Same interface, no hardware — for developing against this module without owning it |

## Per-run recording

`record_bag` defaults to `false`. When on, it records place, dry runs and mock runs. Each
accepted action creates `state_dir/runs/<action>_<UTC timestamp>_<unique id>/bag`
(sqlite3 ROS 2 bag) and a sibling `run.json`. The existing `state_dir` volume keeps
these across container restarts. A successful result includes `bag_path` and
`recording_errors`; failed runs log their bag path before behavior begins.

| Parameter      | Default | Meaning                                                                                                                             |
| -------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `record_bag`   | `false` | Record each action; startup failure refuses before motion                                                                           |
| `debug_files`  | `false` | Write the plans (`plans/`, `last_plan.json`) and descent CSVs (`descents/`) to `state_dir`; a failed write is logged, never refuses |
| `bag_frame_hz` | `1.0`   | Maximum synchronized camera sets per second                                                                                         |
| `bag_state_hz` | `25.0`  | Maximum joint, tool and gripper messages per second per topic                                                                       |

It records the scene color, calibration and depth it uses. Images retain their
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
