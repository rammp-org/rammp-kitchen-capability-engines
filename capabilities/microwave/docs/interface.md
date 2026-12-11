# Microwave Capability — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @dhyi-svg
**Tier:** experimental

## What it does

Opens and closes the microwave door with the Kinova arm. On an `open` goal it finds the handle from the
wrist camera (the scene camera's door → door-plane fit → the vertical bar sticking out of it, and the hinge
edge), grasps the handle squared to the door, swings the door open (the largest swing, 75 down
to 45°, whose whole arc passes the sim gates), lets go and pushes the door further open by
replaying the user's push-open demo relative to the door. Every leg is planned and sim-gated
before anything moves; a failed check stops the run with the arm holding where it is. One check
runs later, to save the wait: cuRobo's plans for the push-open are asked while the arm goes to the
line-up point in front of the handle. If they fail, the arm stops there, the gripper open and off
the handle, and the open is planned again from there with every check done before it moves on. A
closed gripper opens during the move to the view pose. Without it, no kitchen task can put anything
in the microwave.

**The arm moves only if the node runs with `allow_execute: true` and the goal sets
`execute`.** Otherwise every goal is a dry run: detect, plan and gate, nothing commanded.

The open saves the door's geometry (`<data_dir>/door.json`) for the close. That is the only
file a run writes unless `debug_files` is `true`: then every run is logged to
`<data_dir>/runs/<time>_open/` (events, every trajectory sent, arm state at 25 Hz, camera
frames, the node's `console.log`, a dry run's `plan.json`) and every detection frame to
`<data_dir>/detections/`.
Every open and close also logs where the chair stood relative to the microwave, and with
`debug_files` appends it to `<data_dir>/placements.jsonl`, with the run's name and outcome
(`microwave/placement.py`):
the arm base's distance out from the door at the handle, how far to the right of the handle
(seen facing the microwave), its height and its turn from square. The open takes it from its
detection, the close from the door file. A later step can guide the user back to a placement
that worked.

## Contact thresholds

The arm driver stops a goal as "unexpected contact" once a joint's estimated external torque
passes its threshold. Its default is `[16, 16, 12, 12, 4, 4, 4]` N·m for joints 1..7, and the
door loads the wrist past that. While it is in contact with the door the node raises the
thresholds through `/set_contact_thresholds` (`PROFILE_CUSTOM`). It asks for `PROFILE_DEFAULT`
again when the contact ends and when the action ends, whether that finished, failed or was
cancelled. If the default does not come back, the node logs an error and asks again when the
next action starts. Every other move runs on the default.

| Action  | Raised                                                                                                | Thresholds (N·m)                                        | Chosen from                                                                                                                                                                                                                                                                                        |
| ------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `open`  | From just before the gripper closes on the handle until it lets go. The push-open runs on the default | `open_contact_thresholds`: `[16, 16, 12, 12, 7, 7, 4]`  | Six opens on 2026-11-19. Joint 6 peaked at 5.8 as the gripper closed and 3.4 from then until it let go, joint 5 at 3.3, joints 1–4 at 3.6, 8.6, 6.7 and 5.2, joint 7 at 0.8                                                                                                                        |
| `close` | The streamed push: down, sweep, seat and back-off                                                     | `close_contact_thresholds`: `[16, 16, 12, 12, 7, 8, 4]` | One close on 2026-12-08, which the driver stopped in the seat with joint 6 at 7. At the stop joint 6 was at 7.7 and joint 4 at 8.6, the other joints under half their thresholds. Joint 6's motor was at 8.5 of the stream's 9 N·m torque limit, so the seat can load joint 6 to about 7.8 at most |

The measured peaks are the driver's observer replayed over each run's joint states at about
23 Hz; the driver's own 1 kHz monitor can see higher ones. The driver's
`contact_thresholds_ceiling` is 7 on joints 5 and 6 by default. The open's joints 5 and 6 and
the close's joint 5 are at it. The close's joint 6 is over it, so the arm driver has to be
started with its ceiling at 8 or more on joint 6 (`contact_thresholds_ceiling`, in the
deployment's manifest). The driver refuses all seven values when one is above its ceiling, and
a request it refuses or doesn't answer never stops the action: it runs on the thresholds the
driver has, which for a refused close is the default.
An open that ends with the hand on the handle (one that failed there, or one with `push_open`
false) has the default back while the door still loads the wrist. The driver's contact stop
also watches a still arm: if that load is over the default, the arm stops on contact and
needs `/clear_faults` before the gripper can open.

## Publishes

| Topic               | Type              | Rate | Meaning                                                                                                   |
| ------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/microwave/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

| Topic                                | Type                                           | Required      | Meaning                                                                                             |
| ------------------------------------ | ---------------------------------------------- | ------------- | --------------------------------------------------------------------------------------------------- |
| `/wrist_camera/color/image_raw`      | `sensor_msgs/Image`                            | yes           | Handle detection (`color_topic`)                                                                    |
| `/wrist_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes           | Intrinsics (`camera_info_topic`)                                                                    |
| `/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes           | Depth **aligned to colour** (`depth_topic`)                                                         |
| `/scene_camera/color/image_raw`      | `sensor_msgs/Image`                            | without boxer | `open`: places the view pose (`scene_color_topic`)                                                  |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | without boxer | Scene camera intrinsics (`scene_camera_info_topic`)                                                 |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | without boxer | Scene depth, **aligned to colour** (`scene_depth_topic`)                                            |
| `/perception/object_detections`      | `rammp_perception_interfaces/ObjectDetections` | without boxer | The scene segmenter's (RF-DETR's) 2D `box_class` box on the scene camera (`scene_detections_topic`) |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | yes           | Camera pose in `arm.frame` (hand-eye calib)                                                         |

The camera subscriptions (and boxer's `box_topic`, when set) exist only while an `open` runs (the
`close` plans from the door file and has none, so its run log has no camera frames);
the engine destroys them when it ends. `self.arm` subscribes to the arm driver's state topics
the same way.

## Orchestrator interface

Served under `/microwave/`, types from `rammp_orchestrator_interfaces`:

| Name                        | Type                   | Meaning                                       |
| --------------------------- | ---------------------- | --------------------------------------------- |
| `/microwave/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/microwave/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/microwave/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/microwave/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action  | Params                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Result payload                                                             |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `open`  | `execute` (bool, default false), `swing_deg` (45–75; default 50 with the push-open, else 75), `push_open` (bool, default true), `speed` ((0, 1\], default 1.0: scales every arm motion), `view_only` (bool, default false: stop at the view pose). The open always goes to the view pose in front of the microwave first -- placed by boxer's box, or without boxer by the scene camera's view of the door -- and detects the handle from there; a dry run stops before it unless the arm is already there (`view_only` with `execute` first) | `{"executed": bool, "note": str, "runs_dir": str, "holding_handle": bool}` |
| `close` | `execute`, `speed` as above, `from_view_pose` (bool, default false: to the open's view pose first), plus the close's settings in `close_door.CLOSE_DEFAULTS` (below)                                                                                                                                                                                                                                                                                                                                                                          | `{"executed": bool, "note": str, "runs_dir": str, "holding_handle": bool}` |

From the moment `open` closes the gripper on the handle until the push-open lets go of it, its progress is
reported `pausable: false`: a pause or cancel there would leave the hand holding the door. If the open stops in
that stretch, the error says the hand is still on the handle and `holding_handle` is true (a cancelled action can't
move the arm, so the node logs it); release it with `python3 -m microwave.open_door --release --execute`. An open
with `push_open: false` ends holding the handle by design.

`close` reaches over the open door's top to its outer side, the gripper closing on the way and pointing down (tilted so the
wrist leans back), and pushes the door shut: down beside the door, a sweep that carries it nearly shut, then a slow
seat straight into the closed face that ends on force, then back off and to the driver's `home` preset (the
shut door, the body and the wall beside it in cuRobo's world). The wall is the kitchen's cabinet side, as the wrist
camera's depth placed it on 12-08: 8 cm out from the microwave's hinge side, from 5 cm behind the door's face back
past the microwave's back (`close_door.WALL_*`); the open's move home has it in cuRobo's world too. The lines are tracked on a joint-velocity impedance stream
(as the fridge's `close_base`); the move above the door is one cuRobo joint move, planned with the open door in its world
(through three points of the checked way where cuRobo has no such move). The whole plan is checked
on the arm's model before anything moves (`close_door.py`), in a forked process of its own, as the open's plan
search; the streamed lines are checked there against the chair's keep-out too (the stream doesn't check them), so a
candidate that grazes the chair or its user gives way to the next. The way down passes the open door with the
gripper's and its camera's boxes 1.5 cm clear of it (`HAND_CLEAR_M`), laid out 2-3 cm off beyond them (`HAND_PRE_M`);
the seat goes on 8 cm past the deeper of the door file's face and the hinge pivot's (`EXT_M`, `seat_face`); an empty hand pushes 4.5-6.5 cm under the door's top (`PUSH_ZS_BELOW_TOP_M`: the door files' tops agree, their bottoms don't) with the wrist camera 2 cm or more over it (`CAMERA_ABOVE_TOP_M`; placed from the middle of 12-10's short-measured doors, the camera pushed the door in the twin); on the
stream, a joint that would pass `QD_MAX` slows every joint by the same factor, so the hand stays on its line (12-10 on
the arm: clipped joint by joint from a near-straight elbow, it left the way down by 4-5 cm). It needs the door file
the open saved, and the door not moved since. Its settings:

| Setting        | Default  | Meaning                                                                          |
| -------------- | -------- | -------------------------------------------------------------------------------- |
| `push_force_n` | `20.0`   | The seat ends once the hand's force rises past this (the door against its frame) |
| `push_z`       | searched | Height of the push (m, arm_mount)                                                |
| `door_deg`     | the file | How far the door is open now (deg)                                               |
| `holding`      | unset    | The hand holds a container: keep it level (below). Unset: decided at the start   |

With `holding` unset, the close takes the hand as holding a container when the world state names what the gripper
holds, else (the world state's `gripper.holding` is null by default, and microwave_grab doesn't set it) when the
fingers are closed past 0.2 and their line is within 25 deg of vertical (microwave_grab's level carry; the view pose
and the close's own push read 86-89 deg). Holding, the container is never tipped further
than it was carried: the arm lifts straight up, levelling it on the way, and turns the hand only about the vertical.
The container pushes the door (it must meet the door before the hand or the wrist camera at every door angle). It
pushes the shut door 16-19 cm in from the handle, 3 cm or more off it on the seat. The sweep and seat are slower, the gripper is left as it is, and the moves over the door and back run exactly the
checked levelled path (one timed joint trajectory each, not planned again by cuRobo), checked against the
chair's keep-out while planning, so a heading that grazes the armrest gives way to the next. It plans from where the arm is
(never from the view pose) and ends level over where it started, not at home.

Failures: `refused` (a check failed; the message says which and the arm holds), `stopped`
(a motion stopped short), `bad_params`. On an executed success `open` marks the object `opened`
and `close` clears that record (it does not write it closed: nothing measures whether the door
latched, so watch it). The UI's **Open Microwave Door** is refused only while the record says
open, and **Close Microwave Door** only while it says closed (`manual_close` writes that when the
user confirms the door shut); with no record both are offered.

The close plans from `<data_dir>/door.json` while that holds an open door. When it does not (no
open since the files were cleared, a door opened by hand, a close already run) and
`close_default_door` names a file, the close plans from that one: a copy of the `door.json` an
open wrote with the chair at the line-up's spot. The file is in arm_mount, so it is only right
while the chair stands where it stood for that open. To make one: line the chair up, run **Open
Microwave Door**, and copy `<data_dir>/door.json` before anything closes the door.

The kept file's door angle is the angle of the open it was copied from, not the door's now:
nothing measures the door before such a close. It assumes the door is fully open, and a door that
is shut or part open still gets the whole push. So before the UI's close plans from the kept
file it asks "Is the microwave door fully open?" (**Door Is Fully Open**, or Stop); with no
answer it is refused (`door_not_confirmed`) and nothing moves. A direct `close` (no UI) asks
nothing.

A kept-file close runs no line-up (`ui_close_line_up`): the floor box is placed from the open's
`door.json` and the chair's odometry pose saved in it, and the kept file's pose is from another
run's odometry. Park the chair by eye where the open's line-up puts it. The kept file is only
read, never written; everything that writes or moves a door file works on `door.json`.

`open_door` and `close_door` are the UI actions **Open Microwave Door** and **Close Microwave Door**.
Each runs the whole `open` or `close` from one press, with no params and no intermediate prompts: `open` with
`execute` and `push_open` (set explicitly: the direct `open` defaults it off; the open ends at the view pose); `close`
with `execute` (the node's `UI_ACTIONS`), starting from where the arm is (home, after an open; `from_view_pose`
true goes to the view pose first). It requests execution;
`allow_execute` must be true on hardware. Panels come from the shared `capability_ui.RunUI`, their wording from
`microwave/ui_text.py`. While the arm moves the panel has **Stop**; during an open its text follows the hand: "the arm
is moving", then "the hand has the handle and is swinging the door open" once the gripper has closed on the handle,
then "... let go of the handle and is pushing the door further open" (the close's text stays "the arm is moving").
Stop cancels the run as the orchestrator's cancel does (the motion stops, the arm holds), then a
"Stopped" notice with **Done** says whether the hand may be on the handle (during an open after the grasp: it is; let
go of it before anything else). A recoverable failure before the hand is on the handle (a check refused, nothing past
it moved) shows its reason with the same button and **Stop**; retry waits for an explicit tap. A failure with the hand
still on the handle, or an unrecoverable one, is shown with Done only and not retried. A success shows its message
and the action ends at once, without waiting for Done. Every wait is bounded: Done at
most `NOTICE_TIMEOUT_S` (60 s; the result stands either way), a retry question at most `PROMPT_TIMEOUT_S` (600 s; then
the refusal is returned as it is). An orchestrator cancel shows nothing more, whatever the run raises: the
orchestrator has taken the UI back. A panel is re-sent only if the bridge dropped it. The UI is offered only the UI
actions (`availability`); the direct `open` / `close` dry-run/execute API is unchanged.

The engine uses the direct UI bridge API (`ctx.update_user_panel()` / `ctx.poll_ui_event()`; README, "UI (`ctx`)"),
including the orchestrator-pushed execution token. `ui_bridge_node_name` (default `ui_bridge_node`) selects the bridge. No UI session means no panel; a
recoverable failure then returns as it is. JSON shapes are in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file.

| Name                      | Default                              | Meaning                                                                                                                                                                     |
| ------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_orchestrator`        | `true`                               | `false` runs standalone: no registration, drive it by CLI                                                                                                                   |
| `mock`                    | `false`                              | `true` skips hardware (the mock alternative sets it)                                                                                                                        |
| `allow_execute`           | `false`                              | `true` lets execute goals move the arm. Attended runs only                                                                                                                  |
| `ui_bridge_node_name`     | `ui_bridge_node`                     | The UI bridge the UI buttons' panels go to (`/<name>/request_user_input`)                                                                                                   |
| `data_dir`                | `/microwave_data`                    | Door file, grasp record, run logs, detection frames (a host volume)                                                                                                         |
| `close_default_door`      | `""`                                 | A kept door file the close plans from when `data_dir`'s has no open door (see `close` above). Empty: the close refuses then                                                 |
| `debug_files`             | `false`                              | Write the run logs, detection frames, `console.log`, dry-run `plan.json` and `placements.jsonl`. Off: only `door.json`                                                      |
| `color_topic`             | `/wrist_camera/color/image_raw`      | Wrist colour image                                                                                                                                                          |
| `camera_info_topic`       | `/wrist_camera/color/camera_info`    | Wrist camera intrinsics                                                                                                                                                     |
| `depth_topic`             | `/wrist_camera/depth/image_rect_raw` | Wrist depth, aligned to colour (D405, OAK); the D435i needs `/wrist_camera/aligned_depth_to_color/image_raw`                                                                |
| `camera_frame`            | `""`                                 | Camera optical frame; `""` = the colour image's frame_id                                                                                                                    |
| `scene_color_topic`       | `/scene_camera/color/image_raw`      | Scene camera colour: without boxer, the door plane inside the scene segmenter's microwave box places the view pose and the wrist detection's crop                           |
| `scene_camera_info_topic` | `/scene_camera/color/camera_info`    | Scene camera intrinsics                                                                                                                                                     |
| `scene_depth_topic`       | `/scene_camera/depth/image_rect_raw` | Scene camera depth, aligned to colour                                                                                                                                       |
| `scene_detections_topic`  | `/perception/object_detections`      | The scene segmenter's 2D boxes on the scene camera: the door is looked for inside its `box_class` box                                                                       |
| `box_topic`               | `""`                                 | boxer's 3D boxes (`/perception/object_detections_3d`): view pose + crop to the microwave's box. `""` = the scene camera places the view pose and the crop                   |
| `box_class`               | `microwave`                          | The `perception_class` of the box to use                                                                                                                                    |
| `view_dists`              | `[0.30, 0.25, 0.35, 0.40]`           | View pose: camera distances out from the box's front face (m), in order                                                                                                     |
| `view_heights`            | `[0.15, 0.20, 0.10, 0.25, 0.05]`     | View pose: camera heights above the box's middle (m), in order                                                                                                              |
| `view_sides`              | `[0.10, 0.15, 0.05, 0.0]`            | View pose: offsets along the face away from the user (+y, m), tried first                                                                                                   |
| `max_reach_m`             | `0.90`                               | How far out (m, arm base to the tool point, 12 cm past the flange) any goal and the swing may reach; the Gen3 is rated to 902 mm, and past ~0.90 the arm nears full stretch |
| `grasp_max_reach_m`       | `0.915`                              | How far out (m, arm base to the grasp point) the grasp may be: the farthest point of the open, since the handle swings toward the arm. Raise it together with `max_reach_m` |
| `plan_workers`            | `8`                                  | Forked processes the open's plan search (grasp tilts, arm configurations, swings) runs in; `1` searches in the node's own process. The plan picked is the same              |
| `record_bag`              | `false`                              | Record a rosbag into each run's folder (skipped with under 5 GB free)                                                                                                       |
| `bag_frame_hz`            | `0.5`                                | Camera frames a second in the bag, both cameras (~75 MB a minute)                                                                                                           |
| `bag_max_mb`              | `300.0`                              | Past this the bag takes no more frames (TF still)                                                                                                                           |
| `wrist_infra*_topic`      | `""`                                 | The wrist stereo pair (infra1/2 image + info) in the bag; any `""`: not recorded                                                                                            |
| `*_contact_thresholds`    | `[16, 16, 12, 12, 7, 7, 4]`          | The arm driver's contact thresholds (N·m, joints 1..7) for `open_` and `close_`; `close_` has 8 on joint 6 (see Contact thresholds)                                         |

Per-rig constants that are not parameters yet, in `microwave/constants.py`: the park pose
(`PARK_JOINTS`, hand-placed on the Jetson rig 2026-10-07), the grasp corrections (`GRIP_EXT`,
`GRASP_X_ADJUST`, `VERTICAL_CORR`) and the hinge corrections (`HINGE_BEHIND_FACE`,
`HINGE_PAST_EDGE`). `GRASP_PITCHES_DEG` is `door_common.open_door`'s -- 14° first for that rig's
tilted base.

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

No devices of its own: it reaches the arm, the gripper and the wrist camera through their
drivers' topics. It needs the arm with a 2F-85 gripper, a wrist RGB-D camera with depth aligned
to colour, and a calibrated camera tf (hand-eye) into `arm.frame`. The real alternative still takes the
GPU (`runtime: nvidia`, the `rammp-cuda` image), chosen for the YOLO handle detector, which is gone; nothing needs it now.

## Alternatives

| id               | What it is                                                                         |
| ---------------- | ---------------------------------------------------------------------------------- |
| `microwave_real` | The module proper                                                                  |
| `microwave_mock` | Same interface, no hardware — for developing against this module without owning it |
