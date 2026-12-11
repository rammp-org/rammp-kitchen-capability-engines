# manual_close Capability — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @SwapnilPande
**Tier:** experimental

## What it does

Closes the microwave or fridge door by hand. The touchscreen first asks
whether the path in front of the chair is clear; on **Path is clear**, cuRobo
takes the arm to a fixed joint pose out in front of the chair (a joint-space
plan, executed in position control at `speed_scale`). There it holds still
while the user drives the chair so the arm pushes the door shut, then backs
away from the door and taps **Closed**. The door is reported closed
(`opened: false` on the tapped object) and cuRobo takes the arm to its `home`
preset, also at `speed_scale`; the action then ends successfully.

Each appliance has its own action, offered only when that appliance is tapped:
`microwave_manual_close` goes to `microwave_joints` (microwave_place's
`drive_in_joints`, the "Get Ready for Microwave" pose of #209: the hand level at
x 0.75, y -0.15, z 0.33 m in `arm_mount`), `fridge_manual_close` to
`fridge_joints` (the same pose by default).

Nothing is seen or measured: the user confirms the path is clear and decides
when the door is shut.

**Contact stop.** The driver watches the external torque on every joint, also
while the arm holds still, and its default profile
(`[16, 16, 12, 12, 4, 4, 4]` N.m) trips on a door push: the arm floats and
refuses every goal until `/clear_faults`. So from the arm's arrival until the
action ends, through the push and the move home, the engine raises the
thresholds to `contact_thresholds` (`/set_contact_thresholds`, the shared
`door_common.contact` helper) and puts the driver's default back however the
action ends. The move out runs on the default. cuRobo knows the chair and its user only, not the
appliance or its door. The base is not claimed: the user drives it with the
joystick throughout.

**How it ends.**

- Closed, then home: success.
- Stop on either question or during a move: cancelled. Nothing has moved if it
  came on the path question; otherwise the arm holds where it is. A Stop while
  waiting for Closed says how to bring the arm home: back away from the door,
  run Close Door Manually again, tap Path is clear (the arm is sent to the pose
  it is already at), then Closed. A
  Stop as a move ends is still a cancel, not a success.
- A move that fails (no plan, a fault): `stopped`. If it is the move home, the
  door has already been reported closed.
- No tap within 10 minutes on either question: `no_answer` (recoverable).
- Standalone (`use_orchestrator:=false`, no UI): no questions; the arm goes out
  and the action ends there, without going home.

Under the orchestrator a question is always waited on, never skipped: a panel
whose UI goal has ended is re-sent (a failed update to a still-open panel is
not yet, #213).

## Publishes

| Topic                  | Type              | Rate | Meaning                                                                                                   |
| ---------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/manual_close/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

| Topic             | Type                                    | Required | Meaning                                                            |
| ----------------- | --------------------------------------- | -------- | ------------------------------------------------------------------ |
| `/joint_states`   | `sensor_msgs/JointState`                | yes      | The arm's joints: `self.arm` checks a move reached its target      |
| `/ee_state`       | `rammp_arm_interfaces/EeState`          | yes      | The tool's state: `self.arm` waits for it before the first move    |
| `/gripper_state`  | `rammp_arm_interfaces/GripperState`     | yes      | The gripper's state: `self.arm` waits for it before the first move |
| `/control_status` | `rammp_common_interfaces/ControlStatus` | yes      | The driver's control status: tells an e-stop from other halts      |

## Orchestrator interface

Served under `/manual_close/`, types from `rammp_orchestrator_interfaces`:

| Name                           | Type                   | Meaning                                       |
| ------------------------------ | ---------------------- | --------------------------------------------- |
| `/manual_close/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/manual_close/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/manual_close/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/manual_close/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action                   | Params | Result payload                                                                    |
| ------------------------ | ------ | --------------------------------------------------------------------------------- |
| `microwave_manual_close` | none   | `{"closed": true, "home": true}` (standalone: `{"closed": false, "home": false}`) |
| `fridge_manual_close`    | none   | as above                                                                          |

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file.

| Name                  | Default                     | Meaning                                                                                                                                                                                               |
| --------------------- | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_orchestrator`    | `true`                      | `false` runs standalone: no registration, drive it by CLI                                                                                                                                             |
| `mock`                | `false`                     | `true` skips hardware (the mock alternative sets it)                                                                                                                                                  |
| `microwave_joints`    | #209's `drive_in_joints`    | `microwave_manual_close`'s pose (rad, J1..J7). Per robot and microwave                                                                                                                                |
| `fridge_joints`       | the same pose               | `fridge_manual_close`'s pose (rad, J1..J7). Per robot and fridge                                                                                                                                      |
| `speed_scale`         | `0.3`                       | cuRobo's speed_scale out to the pose and home (0.01..1)                                                                                                                                               |
| `contact_thresholds`  | `[30, 30, 22, 22, 9, 9, 9]` | The arm driver's contact stop (N.m, joints 1..7) from the arm's arrival until the action ends, then the driver's default again. The deployed `contact_thresholds_ceiling`: a value over it is refused |
| `ui_bridge_node_name` | `"ui_bridge_node"`          | Node name of the `rammp_ui_bridge` instance `ctx.update_user_panel()`/`ctx.poll_ui_event()`/`ctx.publish_overlay_image()`/`ctx.set_overlay_visible()` talk to                                         |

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
| `arm.service_call_s`           | `10.0`                                             | Wait for a service's answer (s)                            |
| `arm.stream_timeout_s`         | `0.1`                                              | stream(): default setpoint timeout of a session (s)        |
| `arm.publisher_match_s`        | `1.0`                                              | Wait for a new publisher to reach the driver (s)           |
| `arm.close_stream_wait_s`      | `1.0`                                              | Wait for /close_stream's answer (s)                        |
| `arm.mock_joints`              | `[0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]`        | Mock mode: the joints it starts at (rad, J1..J7)           |
| `arm.mock_urdf`                | `""`                                               | Mock mode: the URDF file make_sim() loads (empty: none)    |

## Hardware

The arm (`self.arm`). No devices of its own.

## Alternatives

| id                  | What it is                                                                         |
| ------------------- | ---------------------------------------------------------------------------------- |
| `manual_close_real` | The module proper                                                                  |
| `manual_close_mock` | Same interface, no hardware — for developing against this module without owning it |
