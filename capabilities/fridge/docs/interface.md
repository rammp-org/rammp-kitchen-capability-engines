# Fridge Capability — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @dhyi-svg
**Tier:** experimental

## What it does

Opens and closes the fridge door with the Kinova arm. On an `open` goal it finds the handle with SAM 3
on the wrist camera (`detect_camera`, `handle_source`). With `door_normal: handle_model`, it measures the door's yaw
from depth beside the handle mask and registers the printed handle model (`RAMMP.Fridge.Handle5.STL`) at that yaw.
Two looks must agree within 3°. It grasps the handle
from the side (`grasp: side`): the hand slides in along the door from the hinge side,
20° off its face, one finger between the bar and the door, level or tilted up to 40° nose-up or
nose-down (the first tilt whose whole open plans, level first); `grasp: front` grasps it squared to the
door instead, fingers across the bar. Either grasps at the middle of the bar, or `grasp_offset_m` above
or below it. Before pulling, the action checks that the fingers stopped at a gap consistent with the bar.
An empty close triggers one retreat, fresh wrist look and replanned grasp. It refuses if the retry cannot confirm a
grasp. The gripper opens with the hand still after the pull stops. With `grasp: auto` (the default) and no explicit pull angle, the push-open shares
20 s across front (45°, 50°, 55°, 60°), side (60°), and adaptive side (60°, 50°, 40°, 30°).
With the standard policy, a shorter handoff requires a checked push from the current dock. The `grasp: front` override defaults
to 60°, and `grasp: side` keeps the descending adaptive pull. Then, in one motion, it backs
straight off the handle, goes round the door's free edge and pushes the door on to
90° with the side of the hand, coming to rest exactly there (its last 10° slow, at any `speed`), steps 10 cm off it and, in the same motion, turns to face into the fridge in front
of its middle (if the arm can reach that). If the push needs the wheelchair moved first, the goal stops after the
back-off and its result (`note`) and feedback say how far; an `open` goal with `chair_moved` then
pushes. With `push_open: false` it pulls 90° instead, lets go the same way and goes round the door's
free edge to its inner side, facing the fridge, always ending upright. A `close` goal pushes the door
to about 45° with the hand (which may hold a container, never tilted) and it swings shut by itself.
Everything is planned before anything moves; a failed plan or check stops the run with the arm
holding where it is. Without it, no kitchen task can reach anything in the fridge.

**The arm moves only if the node runs with `allow_execute: true` and the goal sets
`execute`.** Otherwise every goal is a dry run: detect, plan and gate, nothing commanded.

**The base moves only if, in addition, the goal sets `drive_base`.** Both actions take
`drive_base` (bool, default false) and `base_speed` (m/s, default 0.05, at most `base_max_speed`). With it, an
executing goal drives the wheelchair moves the plan needs itself (`self.base`: TwistSetpoint
velocities, MIB in AUTONOMOUS on the `low` profile), closed loop on `/base/odom`, a fixed distance
of at most `base_max_distance` straight along the chair's heading, ending within `base_tolerance`, and goes on in
the same goal: no `chair_moved` goal (sending both is refused). A move that stops part way (wrong way, further than
asked, timeout, arm e-stop, joystick touch, stale odometry) fails the goal with error code `base_stopped`, the base
commanded still and the arm holding. Without it the chair is moved by hand, as below.

**Planning: cuRobo plans every motion.** Each motion is a few cuRobo legs to tool poses
(`planning.py`), each against its own collision world: the cabinet, the door at its angle and the
handle (`world.py`), written to `planner_world_dir` and loaded into the planner with `set_world`,
plus the planner's own wheelchair layers (scene camera included). A leg onto or along the door leaves
out what the hand touches (the handle and the door round the hand) and is solved along its exact line
or arc by local IK. The push-open's push is checked step by step against the door where it then is:
its front 2.5 cm and edges always, its inner part except round the hand. cuRobo picks the arm's configuration for every pose, with its joint
limits; if no grasp's swing plans from the configuration it picks, the line-up is planned again from
other configurations (elbow turned, wrist flipped). cuRobo's blend joins each motion's legs into one
trajectory, cutting the corners between them, which the driver runs. The swing and everything after
the release run under the driver's stiffest joint impedance. Each search (the whole plan before
anything moves, and each re-plan after the arm or the base has moved) has `PLAN_BUDGET_S` (240 s: an exhaustive push-open search took up to 117 s in sim);
past it, it refuses. The time spent detecting, moving or driving never counts against it. If the swing
stops short, the gripper is not opened afterwards. The robot's own planner world is put back when the
action ends.

The open saves the door's geometry (`<data_dir>/door.json`) for the close; every run is logged
to `<data_dir>/runs/<time>_open/` (events, every trajectory sent, arm state at 25 Hz, camera
frames, everything the node logged during it in `console.log`, and a rosbag in `bag/` unless
`record_bag` is off) and every detection frame to `<data_dir>/detections/`.

The open's planning tries the grasps that worked before first and uses the first whole open that plans
(`fridge/proven.py`): each grasp whose open planned, and again once its swing finished on the arm, is recorded in
`<data_dir>/proven_opens.json` (its tilt, line-up, hand lag, and where the handle was), and the grasps that planned in
the test logs (`PROVEN_SEEDS` in `constants.py`) follow those. Every other grasp is still tried after them. Delete the
file to start the order afresh (a new fridge or mount).

The demo-fridge model includes the support cabinet in the arm planning world and the chair clearance check. The
`body_width_m` and `body_height_m` defaults are 0.4826 m and 0.8382 m. The support shares the body footprint
and begins at `support_floor_z_m` (−0.502 m in Gen1.5 `arm_mount`). Set `support_height_m` from the support
cabinet (0.50 m for the demo) or to 0 for a fridge on the floor.

### Gen1.5 fixture A docking

Set `docking_enabled` on a verified Gen1.5 configuration. An executed `open` with `drive_base: true`
and `base_moves: true` locates the closed fridge with fresh scene RGB-D and checks the route from
the parked Fridge arm pose. A selected wrist feed can supply a stationary fallback and confirms the
final pose before arm planning. The target handle is 0.825 m forward and 0.235 m right of the mount,
with the inward normal at −14° relative to chair forward. The position and heading tolerances are
2.5 cm and 2°. Set `docking_target_handle_xy` and `docking_target_yaw_deg` for a measured alternate dock.
Set `hinge_side: right` for a right-hinged fixture. Both `guided_docking_enabled` (checked manual steering
instructions in the Open panel) and `open_scene_fallback_enabled` (fixed-base scene look after wrist refusal)
default to false. Keep `open_wrist_relook_enabled` false until the scene extrinsics are verified. The
alternate wrist moves use the closed-door model from the scene camera. With `execute: false`, the arm plans from the current parking pose and the base stays still.

With guided docking enabled, set `guided_parking_instruction` to directions to a surveyed floor mark.
The Go to Fridge and Open Fridge Door (wheelchair drives) panels ask the user to park and stop there
before launching the action. On left-hinge fixture A, use the E mark with the axle 0.97 m from the
closed front, 0.65 m along the front from the hinge toward the handle, and 14° toward the hinge from
square. Enable `docking_enabled` for the robot to fine-correct directly after parking. Leave the instruction
empty on installations without a verified mark.

Raw autonomous docking checks fresh scene depth from the verified parked arm before the first
handle look. On the Gen1.5 cabinet-height fixture, a front clearance below 34 cm triggers a
straight reverse toward 43 cm of occupied-footprint clearance. The arm envelope can also
trigger or lengthen the reverse when its projection is within 16 cm of the front plane,
including a margin for the protruding handle. The reverse is capped at 29 cm and observes the configured base travel limit. The chair, occupant and arm move as a
unit, and the arm must hold its parked joints during the reverse. The check uses visible
depth points and the calibrated boxes. The scene camera faces forward, so the space behind
the chair must be clear before sending the goal. After stopping, the action takes a fresh
look. With `open_wrist_relook_enabled`, it can use checked raised wrist views after a
failed look, then parks the arm again before continuing to dock.

Docking defaults to `docking_max_linear_speed: 0.05` m/s and `docking_max_yaw_speed: 0.12` rad/s.
The settings accept up to 0.15 m/s and 0.30 rad/s respectively. Translation also observes the
goal's `base_speed` and the configured `base_max_speed`. Docking reserves up to 0.35 m and 180°
of cumulative motion and permits three corrections. After a successful close-arrival reverse,
the correction travel budget increases by up to 25 cm, with each leg capped by
`base_max_distance`. Raw autonomous docking can also try a checked straight final approach
or a longer retreat before turning. It uses `docking_axle_to_mount_xy` for the turning center and
`docking_odom_to_axle_xy` for the published odometry origin. A dock-enabled open can plan a
checked straight handoff after a shorter pull. The handoff releases and backs off the gripper before
the base moves. The push is replanned after checking the displacement and heading. Confirm the
route, including the space beside and behind the chair, before sending an executing goal.

Set `profile: fast` on an `open` goal for a default arm goal speed of 0.7,
contact caps of 0.135 m/s and 0.75 rad/s, and the short re-entry route.
Explicit `speed` and `short_reentry` goal values override their profile defaults.
On an autonomous docking open, the fast profile previews a complete plan from the scene
look and favors its grasp when replanning from wrist geometry. If the planner verifies
clearance against the swept appliance and chair layers in time, the arm can move toward
a ready pose during the terminal docking leg. A further docking correction first parks
the arm on the checked reverse path.

Set `profile: hook` on an `open` goal to try the checked stationary hook pull with
the fast profile's speed defaults. The hook preflight has up to 12 s. If it
declines before motion, the fast pull and push gets its usual planning budget.
The hook uses partial finger closure and checks the arm's measured external
wrench late in the pull. If the wrench cannot confirm retention, the arm stops
before release. Determine the door's position before commanding another motion.

Set `short_reentry: true` on an `open` goal to let the in-place push try a waypoint 8 cm beyond
the free edge before the usual 16 cm waypoint. The planner checks both against the open door.

## Publishes

| Topic            | Type              | Rate | Meaning                                                                                                   |
| ---------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/fridge/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

| Topic                                                                                                                                                | Type                                           | Required | Meaning                                                                                                                                          |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/wrist_camera/color/image_raw`                                                                                                                      | `sensor_msgs/Image`                            | yes      | Handle detection (`color_topic`)                                                                                                                 |
| `/wrist_camera/color/camera_info`                                                                                                                    | `sensor_msgs/CameraInfo`                       | yes      | Intrinsics (`camera_info_topic`)                                                                                                                 |
| `/wrist_camera/depth/image_rect_raw`                                                                                                                 | `sensor_msgs/Image`                            | yes      | Depth **aligned to colour** (`depth_topic`; the OAK and D405 publish it aligned, a D435i needs `/wrist_camera/aligned_depth_to_color/image_raw`) |
| `/tf`, `/tf_static`                                                                                                                                  | `tf2_msgs/TFMessage`                           | yes      | Camera pose in `arm.frame` (hand-eye calib)                                                                                                      |
| `/scene_camera/color/image_raw`, `/scene_camera/color/camera_info`, `/scene_camera/depth/image_rect_raw`                                             | `sensor_msgs/Image`, `CameraInfo`              | no       | Recorded into the run's rosbag only (`scene_*_topic`)                                                                                            |
| `/wrist_camera/infra1/image_rect_raw`, `/wrist_camera/infra1/camera_info`, `/wrist_camera/infra2/image_rect_raw`, `/wrist_camera/infra2/camera_info` | `sensor_msgs/Image`, `CameraInfo`              | no       | The wrist camera's rectified stereo pair, recorded into the run's rosbag only (`wrist_infra*_topic`), for running FoundationStereo on later      |
| `/perception/object_detections_3d`                                                                                                                   | `rammp_perception_interfaces/ObjectDetections` | no       | boxer's 3D boxes, recorded into the run's rosbag only (`boxes_topic`)                                                                            |

Fast autonomous docking uses the arm driver's `/open_stream` and `/close_stream` services,
publishes `rammp_arm_interfaces/JointSetpoint` on `/setpoint/joint_position`, and subscribes to
`rammp_arm_interfaces/StreamStatus` on `/stream_status` while streaming.

The camera subscriptions exist only while an action runs; the engine destroys them when it ends.
`self.arm` subscribes to the arm driver's state topics the same way. The SAM 3 client
(`handle_source: sam3`) is made once and lives as long as the node.

## Orchestrator interface

Served under `/fridge/`, types from `rammp_orchestrator_interfaces`:

| Name                      | Type                                         | Meaning                                                               |
| ------------------------- | -------------------------------------------- | --------------------------------------------------------------------- |
| `/fridge/activate`        | `srv/Activate`                               | Which actions are available for the selection                         |
| `/fridge/execute_action`  | `action/ExecuteAction`                       | Run an action; progress as feedback                                   |
| `/fridge/control`         | `srv/Control`                                | Pause, resume, cancel the running action                              |
| `/fridge/hibernate`       | `srv/Hibernate`                              | Drop the selection                                                    |
| `/fridge/acquire_control` | `rammp_common_interfaces/srv/AcquireControl` | The orchestrator pushes the execution's token (UI panels, `self.arm`) |
| `/fridge/release_control` | `rammp_common_interfaces/srv/ReleaseControl` | Drops it                                                              |

| Action        | Params                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Result payload                                     |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `go_to_start` | `execute` as above, `speed` ((0, 1\], default 1.0)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | `{"executed": bool, "note": str}`                  |
| `open`        | `execute` (bool, default false), `speed` ((0, 1\], default 1.0: scales every arm motion), `swing_deg` (30–110, at most 85 with the push; an explicit angle is used exactly or the plan refuses. When omitted, the side grasp with push tries 30°, 40°, 50° and 60°. The front grasp with push defaults to 60°, and a pull without push defaults to 90°), `push_open` (bool, default true), `grasp_offset_m` (m, default 0: grasp this far above the middle of the handle bar, below if negative; refused beyond ±(`handle_length_m`/2 − 3 cm)), `release_only` (bool, default false: let go and back off the handle, after a stopped run), `chair_moved` (bool, default false: after the push-open asked for a wheelchair move and it was made, only the push), `base_moves` (bool, default true: false plans the open with no wheelchair move at all -- the push from where the chair stands, or it refuses; the placement advice then leaves out the 6 sim cells that need the move: handle (0.65, −0.15), (0.65, −0.10), (0.65, −0.05), (0.70, −0.15), (0.75, −0.25), (0.90, −0.10)), `save_door` (bool, default false: a dry run that plans OK also writes the door file as the planned open would leave it, for testing the close) | `{"executed": bool, "note": str, "runs_dir": str}` |
| `close`       | `execute` as above, `speed` (default 0.7: at least that, or the swing doesn't carry the door shut), plus the settings below                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | `{"executed": bool, "note": str, "runs_dir": str}` |

`close` needs the door file the open saved (an executed open, or a dry run with `save_door`). The gripper is never touched (it may hold a container).
The door is where the door file says. The close routes to a push start behind the open door, tried at several
distances from the hinge (furthest first), heights over the whole door and hand turns about vertical, then pushes
round the hinge until whatever part of the hand or the container touches first has the door at `close_to_deg`.
Holding the container, the hand never tilts: every planned configuration keeps its roll and pitch within 2° of where
it starts, or the close refuses before moving. The container is a 6.5 in sphere carried with the hand (its centre
`CONTAINER_CENTRE_TOOL_M` along the tool axis); the close checks it against the door and cabinet itself (cuRobo
doesn't see it) and lets it push. The close carries it exactly when the gripper reads closed at its start
(`CLOSE_HOLDING_GRIPPER`, 0.2); the open never does. With an empty hand the hand may also be tipped down.

| Setting        | Default   | Meaning                                                                                                                               |
| -------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `chair_back`   | unset     | Wheelchair move first (m, + back, - forward); unset: the smallest that plans, up to 35 cm. `0`: none                                  |
| `chair_moved`  | `false`   | The wheelchair has been moved as the plan said. Required to execute with a move; a dry run plans as if                                |
| `close_to_deg` | `45.0`    | Swing the door shut until it is open this far (deg); it swings shut by itself from there                                              |
| `door_deg`     | door file | How far the door is open now (deg). Give it if the door was moved by hand                                                             |
| `push_radius`  | searched  | The tool's distance from the hinge in the push (m). Default: the door's length less each of `CLOSE_RADII_FROM_EDGE_M`, furthest first |
| `push_z`       | searched  | Height of the push (m); refused outside the door. Default: every height within it, nearest the hand first                             |
| `relocalize`   | `true`    | Re-detect the fridge first: the door file carried by the wheelchair's move since the open, measured by the wrist camera (below)       |
| `retreat_dist` | `0.20`    | Back straight out up to this far after the push (m)                                                                                   |

Re-detection (`relocalize.py`): when an executed open ends, the wrist camera's depth of the fridge is kept next to the
door file (`door_ref.npz`). The close aligns a new frame to it (x, y and a turn about vertical, no guess needed: up to
`RELOC_SEARCH_M` and `RELOC_SEARCH_YAW_DEG`), logs the move it found, and plans against the door file carried by it, so
a wheelchair moved by hand (by any amount, or not as the plan asked) is accounted for. With `chair_moved` the measured
move replaces the planned one. A fit that doesn't line up (`RELOC_MIN_INLIER_FRAC`, `RELOC_MAX_MEDIAN_M`) refuses;
without a reference (no executed open since, or a dry run's door file) it says so and plans as before. SAM 3's mask of
`RELOC_SAM3_PROMPTS` keeps only the fridge's pixels when the service answers. Tuned offline on depth only (11-13): the
move back and the turn to ~1 cm and ~1-2 deg; sideways less sure (1-7 cm between views of an unmoved chair).

Open accepts `search_alternate_placements` (bool, default false) on dry runs. A failed live
preflight returns `open_no_motion` with `executed: false`, a reason, failure counts, and
candidate diagnostics in the result payload. The payload includes a signed base-angle hint
when the measured yaw is outside the placement window. Positive is left viewed from above.
The slab must clear the padded person, seat and platform for the whole planned pull and push,
including the final position. A blocked sweep returns `open_no_motion` with `executed: false`,
`reason: door_sweep_blocked`, the obstacle name and an `operator_hint`. When a single-axis
chair shift clears the sweep, `fridge_shift_m` gives its effect on the fridge in arm_mount
coordinates. Retry preflight after repositioning.

On the 30° mount, mount the planner's robot configuration read-only in the fridge container
and set `planner_sweep_config` to its planner YAML (default `/config/robot/curobo/planner.yaml`).
Open refuses if the required layers cannot be loaded. On the level mount the sweep uses the
same stand-in box as the arm planner.

A start collision returns `start_staging_required` with any named blocker and penetration
reported by the planner, plus the outcome of a bounded joint-space staging request. The open
commands no motion in either case.

Other failures include `refused` (a check failed; the message says which and the arm holds), `stopped`
(a motion stopped short), `bad_params`. On an executed success it marks the object `opened`
(true after `open`, false after `close`). Nothing measures whether the door shut: watch it.

### UI buttons

The UI is offered only these (`availability`); `go_to_start` / `open` / `close` stay callable directly. One press runs
the whole action (`UI_ACTIONS` in `node.py`), executing: `allow_execute` must be true on hardware (else a panel says
it is off). Panels go through the UI bridge (`ctx.update_user_panel()`; JSON in `docs/UI_JSON_SCHEMA.md`), made by
the shared `capability_ui.RunUI`.

| Action id             | Button                                | Runs                                               |
| --------------------- | ------------------------------------- | -------------------------------------------------- |
| `go_to_start_ui`      | Go to Fridge                          | `go_to_start` (to `start_joints_deg`), speed 0.7   |
| `open_door_ui`        | Open Fridge Door                      | `open`, speed 0.7; a wheelchair move is asked for  |
| `open_door_drive_ui`  | Open Fridge Door (wheelchair drives)  | `open`, speed 0.7, `drive_base` at 0.03 m/s        |
| `close_door_ui`       | Close Fridge Door                     | `close`, speed 0.7; a wheelchair move is asked for |
| `close_door_drive_ui` | Close Fridge Door (wheelchair drives) | `close`, speed 0.7, `drive_base` at 0.03 m/s       |

Pre- and post-conditions on the door, kept in the orchestrator's object state for the fridge (`opened`):

- **Pre:** the open buttons are available only while the door is closed (`opened` false), the close buttons only while
  it is open (`opened` true); otherwise they are offered unavailable with the reason ("The fridge door is already
  open." / "... closed."). With no record yet (no executed open or close since the orchestrator started) both are
  available. Go to Fridge has no condition. The direct actions (`open`, `close`) are not checked.
- **Post:** an executed open or close that finished writes `opened` true or false. A dry run, a refusal, a stop, a
  failure or an open still waiting on its push writes nothing, so a run that stopped part way leaves the record as it
  was.

Panels, in order:

- While it runs: what it is doing, with **Stop**. Stop cancels the goal as the orchestrator's cancel does: the arm
  (and a driving base) stops and holds, then "Stopped. The arm is holding still where it was." with **Done**; after
  an open it adds that the hand may be on the handle (let go with `release_only`), after a drive that the wheelchair
  has moved. The goal ends `Cancelled`.
- While the base drives the wheelchair (the "(wheelchair drives)" buttons): "The wheelchair is driving itself straight
  back, away from the fridge, about N cm. Press Stop to stop it." with **Stop**, then the action's own text again.
- A wheelchair move (the open's push, or the close's planned move; not on the driving buttons): "Move your wheelchair
  straight back, away from the fridge, about N cm, without turning it. Then press Continue ..." with **Continue**
  (runs the rest with `chair_moved`) and **Stop**.
- A recoverable refusal (`refused`, the hand not on the handle): the reason and the same button to try again, and
  **Stop**.
- The end: done ("Fridge door opened." ...; in mock "Mock: ... No arm motion.") or failed ("Couldn't ...", the reason
  in plain words; after an open that stopped short or refused holding the handle, "The hand may still be holding the
  handle."), with
  **Done**. The full message stays in the log.

Done waits at most `UI_NOTICE_TIMEOUT_S` (30 s) and a question `UI_PROMPT_TIMEOUT_S` (600 s; then `no_answer`):
the goal keeps the arm, gripper and base meanwhile. **Stop** at a question cancels the goal (`Cancelled`), as Stop
while moving does. A dropped panel is sent again. With no UI session (no token) nothing is shown or waited for, and a move or retry ends the goal as the
direct action would.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## Before a run

- **Start pose.** Send `go_to_start` first: it moves the arm to the fridge start pose
  (`start_joints_deg`, the start of the 11-12 open that executed through) by cuRobo's collision-free joint-space plan from
  where the arm is, against the robot's planner world (the wheelchair and occupant layers; on the
  level mount the chair stand-in). The fridge isn't in that world (nothing has detected it yet): keep
  the arm's way there clear of it. Already within 2° on every joint, nothing moves; the gripper is
  untouched. Then place the wheelchair so the wrist camera points at the closed door, roughly
  square-on, 50–60 cm from it, with the handle in view and the door filling most of the image.
- **Placement.** The open prints where the wheelchair should go, from a sim sweep (`MOUNTS`'
  `placement_cells`: a guide, the plan decides): the nearest point of the region that planned, no move
  under 2 cm along an axis (two detections of one placement differ by 1–3 cm). The live placement has an
  8 s planning budget after detection. To verify alternate translations, send a dry run with
  `search_alternate_placements: true`. It has a separate 30 s budget shared by the alternate
  placements. On the level mount (dojo), at the placement
  that passed (handle x 0.50–0.56, y −0.45 to −0.39), a 90° door's free edge is ~10 cm in front of the arm's base, so the hand passes right beside the base (~0.67 m
  up) and sweeps across in front of it. The sim has no wheelchair or person in it: keep that space
  clear.
- **Measure** a new fridge: the `*_m` parameters below. A wrong hinge drags the door or the fridge
  during the swing.
- **Watch where the fingers close:** `GRIP_EXT` was set from a measurement on 2026-11-09 (the
  fingertips 3 cm past the bar's front on a level grasp). If the fingers hit the door or close short
  of the bar, change it (bigger = shorter).

How to run it on the arm: [TESTING.md](TESTING.md).

## Known limits

- **The wheelchair is the planner's own model.** On the 30° mount the wheelchair, seat and occupant
  are the cuRobo planner's collision layers for flatbot, in every world it plans in; the fridge's
  pushed world only adds the fridge (the layers include the scene camera). Their measurements are best guesses apart
  from the arm's mount, and cuRobo plans nothing from a start pose inside them: the 2026-11-04 runs'
  start sits 3–10 cm inside the armrest and torso, 2026-11-06's 8–17 mm inside the armrest. The open
  refuses at once, naming the boxes; start from a pose outside them (the web app's Fridge pose is).
  Which layer set the planner runs matters: on 2026-11-09 flatbot's planner ran the set from before
  `rammp-deployments` #156 (11-07, the arm 8 in further forward on the chair), whose occupant's lap
  reaches 20 cm further forward, where the forearm passes during the pull; most of that day's swings
  were refused against it. The console's world summary says which: `seat 11` boxes (with
  `armrest_arm_0`/`_1`) is the older set, `seat 10` the #156 one.
  The arm's own collision spheres (flatbot's `curobo/robot.yaml`) decide how close it may come: the
  file's 47 spheres reach 16–65 mm past the arm's meshes and miss parts of them (up to 2.5 cm at the
  finger tips); a 197-sphere fit to the meshes (≤ 12 mm past them) gets within about a centimetre of the
  old PyBullet planner's reach next to the occupant's lap.
- **The door's direction** (`door_normal: handle_model`) needs depth on both the handle and the adjacent door. The
  2026-11-16 wrist recordings show that a repeatable handle-only fit can settle on the wrong yaw. The two-camera
  check in [TESTING.md](TESTING.md) gates execution when calibration or surface depth is in doubt.
- **The 30° mount is sim-checked only.** Set `mount_tilt_deg: 30`. The planning runs in `arm_mount`,
  which is level on every robot; the parameter sets the reach limits and placement advice. All
  hardware runs were on a level arm. On the 30° model the 90° open and the close plan with the
  fridge ~14–22 cm further from the arm than on the level one. The 60° pull + push-open plans
  with the handle at its 2026-11-01 height (~0.31 m above the arm base) because the 30° mount
  pushes from 10 cm above the handle and lets the grasp tilt up to 45° (`MOUNTS[30]`). With the
  level arm's values (10 cm below, up to 25°) it plans almost nowhere at that height.
- **The wheelchair is moved by a person** unless the goal sets `drive_base`. An action can't
  prompt, so `chair_moved` stands in for the old script's prompt. `drive_base` uses `self.base`
  (the engine's drive base interface), so `required_resources` lists `base`. It has not yet run on
  the base.
- **`handle_source: sam3` is unmeasured here.** Its grasp offsets were never measured on this
  fridge: re-measure before using it. Depth stays the code's default; TESTING.md runs SAM 3, which
  found the handle where depth didn't on 2026-11-04.
- **A glossy door's depth can be its reflection.** On 2026-11-04 the black door read 0.9–1.1 m
  everywhere behind a handle at 0.5 m. The handle then comes from its own depth, but no door plane
  fits it and the open refuses ("no door plane fits the handle"). A matte surface on the door
  around the handle fixes it.
- **The push-open does not keep the door open.** Its one hardware run (2026-10-24) finished its
  trajectory and the door swung shut.
- **The close has hit the handle.** On 2026-10-24 the hand shut the door by hitting the handle, not
  the door face, and carried on with the planned swing after the door had shut.
- **The close has hit the wheelchair.** Before any keep-out, a close ran the arm into the back of
  the chair (2026-10-24). It has not been run on the arm since.
- **The container is not in cuRobo's collision model.** The close checks it itself as a 6.5 in sphere at
  the fingertips (the push start, the route there, the push); its real shape and grip were not measured.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file.

| Name                                                                                             | Default                                                                                                                                              | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `use_orchestrator`                                                                               | `true`                                                                                                                                               | `false` runs standalone: no registration, drive it by CLI                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `mock`                                                                                           | `false`                                                                                                                                              | `true` skips hardware (the mock alternative sets it)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `ui_bridge_node_name`                                                                            | `ui_bridge_node`                                                                                                                                     | The UI bridge node the UI buttons' panels go to (`/<name>/request_user_input`)                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `allow_execute`                                                                                  | `false`                                                                                                                                              | `true` lets execute goals move the arm. Attended runs only                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `data_dir`                                                                                       | `/fridge_data`                                                                                                                                       | Door file, grasp record, run logs, detection frames (a host volume)                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `color_topic`                                                                                    | `/wrist_camera/color/image_raw`                                                                                                                      | Wrist colour image                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `camera_info_topic`                                                                              | `/wrist_camera/color/camera_info`                                                                                                                    | Wrist camera intrinsics                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `depth_topic`                                                                                    | `/wrist_camera/depth/image_rect_raw`                                                                                                                 | Wrist depth, aligned to colour (flatbot's OAK, the D405); a D435i needs `/wrist_camera/aligned_depth_to_color/image_raw`                                                                                                                                                                                                                                                                                                                                                                                                             |
| `mount_tilt_deg`                                                                                 | `0`                                                                                                                                                  | The arm's forward lean in its mount: `0` (dojo) or `30` (flatbot, gen_1_5)                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `grasp`                                                                                          | `auto`                                                                                                                                               | The open's grasp: `auto` (default push-open policy), `side` (in along the door from the hinge side, one finger behind the bar, tilts -40 to 40 deg: `side_grasp.py`) or `front` (fingers across the bar, straight in). Picks the placement advice (`MOUNTS`)                                                                                                                                                                                                                                                                         |
| `camera_frame`                                                                                   | `""`                                                                                                                                                 | Camera optical frame; `""` = the colour image's frame_id                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `detect_camera`                                                                                  | `wrist`                                                                                                                                              | Which camera finds the handle and measures the door: `scene` (the `scene_*_topic` topics) or `wrist` (`color_topic`, ...)                                                                                                                                                                                                                                                                                                                                                                                                            |
| `handle_source`                                                                                  | `sam3`                                                                                                                                               | `sam3` (SAM 3's handle mask) or `depth` (the vertical bar sticking out of the door)                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `sam3_service`                                                                                   | `/perception/sam3/detect`                                                                                                                            | SAM 3's Detect service (`handle_source: sam3`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `sam3_prompts`                                                                                   | `[handle, door handle, black handle]`                                                                                                                | SAM 3 text prompts. The handle-model detector fits up to three distinct proposals with plausible metric dimensions and ranks the accepted fits by inlier support.                                                                                                                                                                                                                                                                                                                                                                    |
| `sam3_threshold`                                                                                 | `0.3`                                                                                                                                                | SAM 3 score threshold                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `handle_centre_to_face_m`                                                                        | `0.070`                                                                                                                                              | Middle of the handle bar to the door's front surface, perpendicular to it (m). Still the STL's bar middle: set from the 11-06 measurements once the camera's handle point is measured (TESTING.md)                                                                                                                                                                                                                                                                                                                                   |
| `pin_behind_face_m`                                                                              | `-0.021`                                                                                                                                             | Door's front surface to the hinge pin's axis, perpendicular to it (m). Only its sum with `handle_centre_to_face_m` is used (the hinge's depth from the handle point); the new fridge's from the swing's arc fit 11-19, negative because it also absorbs where the camera's handle point sits on the bar                                                                                                                                                                                                                              |
| `hinge_along_door_m`                                                                             | `0.374`                                                                                                                                              | Handle bar centre line to the hinge pin's axis, along the door at handle height (m). The new fridge's from the swing's arc fit 11-19                                                                                                                                                                                                                                                                                                                                                                                                 |
| `door_width_m`                                                                                   | `0.44958`                                                                                                                                            | Hinge-side edge to free edge, measured at the door's top (m)                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `door_depth_m`                                                                                   | `0.10668`                                                                                                                                            | Front face to the innermost point of its inside, bins and shelves included (m)                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `door_above_handle_m`                                                                            | `0.381`                                                                                                                                              | Middle of the handle bar up to the door's top (m)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `door_below_handle_m`                                                                            | `0.3937`                                                                                                                                             | Middle of the handle bar down to the door's bottom (m)                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `handle_length_m`                                                                                | `0.2032`                                                                                                                                             | The handle bar's grippable straight length between its mounts (m): 8 in, measured 11-06                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `body_depth_m`                                                                                   | `0.35052`                                                                                                                                            | Cabinet behind the door slab (m): 18 in overall less the door slab; the support cabinet takes the same footprint                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `chair_keep_out_behind_m`                                                                        | `0.381`                                                                                                                                              | Level mount only (no wheelchair layers in its planner): a box in the fridge's world everything more than this behind the arm base, on its right (m)                                                                                                                                                                                                                                                                                                                                                                                  |
| `planner_world_dir`                                                                              | `/rammp_planner_worlds`                                                                                                                              | Where the node writes the fridge's collision world for cuRobo: a host directory the planner container mounts too                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `planner_world_dir_in_planner`                                                                   | `""`                                                                                                                                                 | The same directory as the planner sees it (`""`: the same path)                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `planner_base_layers`                                                                            | `[/config/robot/curobo/layer_mebot_floor.yaml]`                                                                                                      | Layer files (as the planner sees them) every pushed world lists again: the robot world's own (a pushed world replaces it)                                                                                                                                                                                                                                                                                                                                                                                                            |
| `planner_restore_world`                                                                          | `world.yaml`                                                                                                                                         | The planner world put back when each action ends (resolved next to the planner's config)                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `chair_back_dir`                                                                                 | `[1.0, 0.0]`                                                                                                                                         | Which way moving the chair back moves the fridge in the arm's frame (x, y): forward = +x                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `start_joints_deg`                                                                               | `[103.04, -30.7, -169.63, -123.05, 101.64, 110.04, 2.5]`                                                                                             | `go_to_start`'s pose: the arm's joints J1..J7 (deg). The start of the first open that executed through (11-12, run 20261112_194816_open)                                                                                                                                                                                                                                                                                                                                                                                             |
| `door_normal`                                                                                    | `handle_model`                                                                                                                                       | How each look measures the door's direction: `handle_model` (door-surface yaw checked against the printed handle model, `door_normal.py`), `handle` (the bar and its plate), `plane` (a door-plane fit over the whole image), `square` (**testing only**: the door taken as square to the arm). `handle_model` and `handle` need `handle_source: sam3`                                                                                                                                                                               |
| `record_bag`                                                                                     | `true`                                                                                                                                               | Every run also records a rosbag into its run folder: the wrist (and scene) camera's colour, depth and intrinsics `bag_frame_hz` times a second, boxer's boxes, all of `/tf_static` and `/tf` at 5 Hz (~75 MB a minute a camera). Skipped with under 2 GB free                                                                                                                                                                                                                                                                        |
| `bag_frame_hz`                                                                                   | `1.0`                                                                                                                                                | Wrist camera frames a second in the run's rosbag (the camera runs at 15)                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `scene_color_topic`, `scene_camera_info_topic`, `scene_depth_topic`                              | `/scene_camera/color/image_raw`, `/scene_camera/color/camera_info`, `/scene_camera/depth/image_rect_raw`                                             | The scene camera's frames, recorded into the run's rosbag at `bag_frame_hz` too (doubles its size). Any `""`: not recorded                                                                                                                                                                                                                                                                                                                                                                                                           |
| `wrist_infra1_topic`, `wrist_infra1_info_topic`, `wrist_infra2_topic`, `wrist_infra2_info_topic` | `/wrist_camera/infra1/image_rect_raw`, `/wrist_camera/infra1/camera_info`, `/wrist_camera/infra2/image_rect_raw`, `/wrist_camera/infra2/camera_info` | The wrist camera's rectified stereo pair, both images and camera_infos recorded as one set at `bag_frame_hz` (~30 MB a minute more at 1), to run a learned stereo matcher (FoundationStereo) on the same views as its depth later. The wrist OAK publishes them only with `depth.i_left_rect_publish_topic` and `depth.i_right_rect_publish_topic` true (`docs/TESTING.md`). It names its left mono `infra2`: read which image is left from the camera_infos (the right one's `P[0][3]` is `-fx * baseline`). Any `""`: not recorded |
| `boxes_topic`                                                                                    | `/perception/object_detections_3d`                                                                                                                   | boxer's 3D boxes, recorded into the run's rosbag at `bag_frame_hz`. `""`: not recorded                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `base_max_speed`                                                                                 | `0.15`                                                                                                                                               | drive_base: the most a goal's `base_speed` may be (m/s)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `base_max_distance`                                                                              | `0.35`                                                                                                                                               | drive_base: the longest wheelchair move it drives (m)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `base_tolerance`                                                                                 | `0.01`                                                                                                                                               | drive_base: how close to the distance the move must end, and how far past it or the wrong way it may go (m)                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `base_timeout_margin`                                                                            | `5.0`                                                                                                                                                | drive_base: a move taking longer than distance / `base_speed` + this (s) is stopped                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `base_profile`                                                                                   | `low`                                                                                                                                                | drive_base: the MIB's drive profile while it drives (`low`, `normal`, `high`)                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

Per-rig constants that are not parameters yet, in `fridge/constants.py`: the grasp corrections
(`GRIP_EXT`, `GRASP_X_ADJUST`, `VERTICAL_CORR`), the handle gates and the routes round the door. Per mount
(`MOUNTS`): the reach limits, the placement window, the push-open's hand height (`PUSH_OPEN_DZ_M`) and the grasp's
nose-down tilts (`GRASP_PITCHES_DEG`, 15–45° only: under 15° the fingers don't grip the bar firmly enough): on the
level arm 15° and 25°, on the 30° mount 15°, 30° and 45°.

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
to colour, and a calibrated camera tf (hand-eye) into `arm.frame`. It needs no GPU.

## Alternatives

| id            | What it is                                                                         |
| ------------- | ---------------------------------------------------------------------------------- |
| `fridge_real` | The module proper                                                                  |
| `fridge_mock` | Same interface, no hardware — for developing against this module without owning it |

### Open detection and motion diagnostics

Door-plane fitting tries the next supported plane when the strongest candidate
fails geometric checks. On the frozen Nov 16 frames this accepts 32 of 32
views in both mask modes, up from 31, with the original 31 fits identical.
The archived integration kitchen search tied at 35/36 guided and 27/36 raw.
The shared detector skips the 0.5 s retry sleep after a terminal failed attempt.
Earlier retries retain their original delay.

`open_timing_enabled` defaults to false. Enable it to add stage diagnostics
under `timing` to Open results and Open error payloads.
`open_early_empty_view_switch` defaults to false. Enable it to end the first
look after three consecutive synchronized empty SAM replies, allowing a
configured alternative view to start sooner.

On ROS Humble, action-scoped subscriptions omit the automatic incompatible-QoS
warning callback to avoid destruction races. Subscription QoS and matching
remain the same.

`open_step_through` defaults to false. In commissioning mode use the parked
**Open Fridge Door** button. The chair stays parked and speed is 0.2. The UI
requires confirmation before the look, approach, gripper close, pull, release
and post-release motion. A missing answer or Stop ends the action at the
current phase. A failed grasp check holds for attended recovery. Use the site
recovery procedure if the hand is at the bar. Keep wrist re-look motion off.
