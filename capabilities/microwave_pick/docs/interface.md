# Microwave Pick — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @SwapnilPande
**Tier:** experimental

## What it does

Pick up from microwave: the pick the driver lines up. The arm reaches out in front of the chair with the gripper
open, at the height of the container's brim in the microwave (`manual_pick_joints`, a cuRobo joint move). The driver
drives the chair until the brim is between the fingers, then taps Grab: the gripper closes on the brim (as the
take-out's close) and the hand rises straight up 2 cm, so the container clears the turntable. The arm stays there
holding it; the driver backs out. Nothing is seen at the grasp: the close runs only at the ready pose, and the lift
only after a close that stopped on something.

Before the reach, the scene camera locates the microwave's opening once (microwave_grab's `microwave_detection`) and
fixes it in odom. If the reach would put the hand on the microwave, the UI shows a floor box (ramms_ui_tools) until
the chair has backed up far enough; otherwise it asks "Is the path clear?". While the driver lines up, the UI shows
the wrist camera's feed.

It is its own engine, beside microwave_grab: it offers only Pick up from microwave, and microwave_grab keeps Grab
Tupperware (the seen take-out). The two share microwave_grab's modules, not a node.

## Publishes

| Topic                    | Type              | Rate | Meaning                                                                                                   |
| ------------------------ | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/microwave_pick/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

| Topic                                | Type                     | Required          | Meaning                                                        |
| ------------------------------------ | ------------------------ | ----------------- | -------------------------------------------------------------- |
| `/scene_camera/color/image_raw`      | `sensor_msgs/Image`      | for the floor box | SAM3's input for the opening; the floor box is drawn on it     |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`      | for the floor box | Depth for the opening's fit                                    |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo` | for the floor box | Intrinsics                                                     |
| `/wrist_camera/color/image_raw`      | `sensor_msgs/Image`      | no                | The feed on the UI while the driver lines up                   |
| `/base/odom`                         | `nav_msgs/Odometry`      | for the floor box | The chair's motion after the one locate                        |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`     | yes               | arm_mount, odom, base_link, the camera                         |
| arm driver state                     | (self.arm)               | yes               | `/joint_states`, `/ee_state`, `/gripper_state`, `/diagnostics` |

## Orchestrator interface

Served under `/microwave_pick/`, types from `rammp_orchestrator_interfaces`:

| Name                             | Type                   | Meaning                                       |
| -------------------------------- | ---------------------- | --------------------------------------------- |
| `/microwave_pick/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/microwave_pick/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/microwave_pick/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/microwave_pick/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action                       | Params                    | Result payload                                                   |
| ---------------------------- | ------------------------- | ---------------------------------------------------------------- |
| `manual_pick_from_microwave` | none (UI: microwave tap)  | `pick_close`'s                                                   |
| `pick_ready`                 | `execute` (default false) | `{"executed", "off_deg", "note"}`                                |
| `pick_close`                 | `execute` (default false) | `{"executed", "gripper", "lift_m", "note"}` (dry run: `off_deg`) |

Only `manual_pick_from_microwave` is offered on a tap; the other two are direct goals. The arm moves only with
`allow_execute` true and `"execute": true` in the goal.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file.

| Name                            | Default                                                        | Meaning                                                                              |
| ------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `use_orchestrator`              | `true`                                                         | `false` runs standalone: no registration, drive it by CLI                            |
| `mock`                          | `false`                                                        | `true` skips hardware (the mock alternative sets it)                                 |
| `ui_bridge_node_name`           | `"ui_bridge_node"`                                             | Node name of the `rammp_ui_bridge` instance the panels talk to                       |
| `allow_execute`                 | `false`                                                        | The arm moves only with this true and `execute` in the goal                          |
| `flange_to_tip`                 | `0.17955`                                                      | Flange face to the closed fingertips (m)                                             |
| `grip_open`                     | `0.0`                                                          | Gripper opening for the reach (0 open .. 1 closed)                                   |
| `manual_pick_joints`            | `[0.1624, 0.2947, -2.7847, -1.4292, -2.5210, -0.6276, 2.4066]` | The ready pose (rad): open hand in front of the chair at the brim's height (gen_1_5) |
| `manual_pick_speed_scale`       | `0.3`                                                          | cuRobo's move to the ready pose                                                      |
| `manual_pick_lift_m`            | `0.02`                                                         | Straight up after the close (m, at most 0.05)                                        |
| `manual_pick_back_up`           | `true`                                                         | The floor box before the reach                                                       |
| `manual_pick_clear_m`           | `0.12`                                                         | The opening's centre at least this far in front of the ready pose's tool (m)         |
| `manual_pick_back_up_timeout_s` | `300.0`                                                        | The floor box waits this long (s), then refuses (nothing moved)                      |
| `depth_topic`                   | `/scene_camera/depth/image_rect_raw`                           | The locate's depth                                                                   |
| `camera_info_topic`             | `/scene_camera/color/camera_info`                              | The locate's intrinsics                                                              |
| `detections_topic`              | `/perception/object_detections_3d`                             | Passed to the locate (unused by it)                                                  |
| `frames`, `timeout_s`           | `3`, `45.0`                                                    | The locate: agreeing frames, time limit (s)                                          |
| `agree_m`, `agree_deg`          | `0.01`, `2.0`                                                  | The locate: frame agreement                                                          |
| `wrist_color_topic`             | `/wrist_camera/color/image_raw`                                | The feed while the driver lines up                                                   |

`self.arm` reads these `arm.*` parameters once at startup and refuses changes
afterwards. They are set per robot like any other; `arm.mock_urdf` names the
URDF `make_sim()` loads in mock runs (the real driver supplies its own).
`arm.sender_id` is the one left out of the real fragment: its default is the
engine id, so each capability sends its goals under its own name.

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
| `arm.go_to_track_m`            | `0.01`                                             | go_to_ee_pose: largest tool error at the end (m)           |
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
| `arm.service_call_s`           | `30.0`                                             | Wait for a service's answer (s)                            |
| `arm.stream_timeout_s`         | `0.1`                                              | stream(): default setpoint timeout of a session (s)        |
| `arm.publisher_match_s`        | `1.0`                                              | Wait for a new publisher to reach the driver (s)           |
| `arm.close_stream_wait_s`      | `1.0`                                              | Wait for /close_stream's answer (s)                        |
| `arm.mock_joints`              | `[0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]`        | Mock mode: the joints it starts at (rad, J1..J7)           |
| `arm.mock_urdf`                | `""`                                               | Mock mode: the URDF file make_sim() loads (empty: none)    |

## Hardware

The arm and gripper (through the arm driver) and the scene and wrist cameras (through their drivers); no devices
of its own.

## Alternatives

| id                    | What it is                                                                         |
| --------------------- | ---------------------------------------------------------------------------------- |
| `microwave_pick_real` | The module proper                                                                  |
| `microwave_pick_mock` | Same interface, no hardware — for developing against this module without owning it |
