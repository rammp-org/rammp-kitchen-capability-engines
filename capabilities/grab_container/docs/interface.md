# Grab Container Capability — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @seshk944
**Tier:** experimental

## What it does

Grabs the food container (the tupperware) with a side pinch of its flat brim,
lifts it a little and brings it back to the `home` preset, holding it.

The container's coarse position comes from the orchestrator: its world state's
record of the tapped container at the activate before the goal (perception's
tracked 3D box, `last_pose` in `pose_frame_id`), the box's centre taken into
`arm.frame` by tf. With it the run starts at the view, from wherever the arm
is. It is used only when the container was last visible within 3 s
(`last_seen`). Otherwise (a direct goal with no selection, the container
hidden, an orchestrator that sends no pose) and on every retry from the UI,
the run starts with the first two steps below and finds the container itself.
`grab`:

1. **Home** (only without the orchestrator's position): moves to the driver's `home` preset
   (`go_to_preset`); a dry run plans from where the arm is.
   The gripper is empty here, so the move does not hold the tool level (`HOLD_NONE`).
1. **Locate** (only without the orchestrator's position): the scene segmenter's `food container` mask
   (`/perception/object_detections_raw`) and the scene camera's depth give a coarse
   position in `arm.frame`.
1. **Route check:** before an executing streamed grab leaves home, cuRobo checks
   the scene-point grasp pose and the view plan, sampled joint continuations for the
   approach and raise, and a level-hold plan back to the home tool position. The
   configured heading is tried first, then angles on the arm's side of the chair and
   farther around the rim. After wrist detection, the approach IK favors the Gen3 elbow-up rest
   posture to keep the forearm above the work surface. A route with at least 20° from joint 6 to zero through the
   streamed moves is preferred. If no route passes, the arm holds at home. The search reports a
   `route` step per heading and shares one 90 s deadline across its planner calls.
   With `approach_free_space` (off by default) the candidates are the angles the table's free space
   leaves (see [Approach angle](#approach-angle)), not the fixed order above.
1. **View:** the wrist camera moves 15 cm back along the approach and 25 cm above
   the container, looking at it. The image is turned upright for the detector,
   which was trained on upright views.
1. **Grasp:** the brim's outer edge facing the approach comes from the ring detector, or
   (opt-in, `grasp_source: gpd`) from GPD first, the ring detector when GPD finds no grasp
   (see [Grasp point](#grasp-point)).
   Ring detector: YOLO segments the brim, and a circle fit of the mask's outline on
   the brim's plane gives its outer edge. 5 new frames must each fit the brim's
   radius (8.43 cm, within 5 mm; the outline within 6 mm rms of its circle) and agree on the edge to 12 mm (the
   chair shakes with a person in it). The grasp point
   is `grasp_around_deg` round the brim from the point nearest the arm's base
   (off it, the elbow stays clear of joint 4's limit), 5 mm short of the edge;
   the gripper reaches radially, tilted 10 degrees down. The view and the grasp
   use the same approach yaw, from the container's coarse position. It opens
   the gripper part way (0.35: fully open, the lower finger would reach below the
   counter; before it moves, but on `hybrid` as it sets off for the pre-grasp), goes into the grasp by the goal's `route` (the node's `default_route` when the goal has none, as
   the UI's tap does), closes, and raises:
   - `streamed` (default): one move from the view into the grasp. With the route check
     enabled, the stream follows the accepted joint trajectory on `joint_velocity` using
     feed-forward velocity and proportional joint tracking.
     With the check disabled, the stream sends tool twists on `ee_twist`. The tool point follows view -> pre-grasp (10 cm back) ->
     grasp with the pre-grasp corner rounded by a circular arc of
     `approach_radius_m` (shrunk to fit; the last 4 cm at least come straight in
     along the approach), timed by one min-jerk profile; the gripper turns to the
     grasp's orientation by the end of the arc. The raise is a streamed straight
     line, the gripper's orientation unchanged. The route is rechecked from the
     measured view joints after the wrist detector locates the brim, before opening
     and streaming. The session closes and the driver holds on a 12 N change in
     measured force or a tool tracking error of 15 mm or 10 degrees. Checked streams
     also stop if any joint differs from its accepted reference by more than 4 degrees
     and log the largest joint errors at the end of each leg.
   - `planned`: one cuRobo motion (`self.arm.go_to_ee_poses`): from the view, past
     the pre-grasp (its corner cut by up to 2 cm, no stop), and in to the rim with
     the gripper's orientation held (`HOLD_FIXED`), then a cuRobo raise turning the
     gripper level with the world. It needs a world without the counter: with it,
     cuRobo refuses the grasp (the fingers are inside its padding).
   - `hybrid`: cuRobo to the pre-grasp, then streamed in and up, so the moves near the table are straight lines:
     - **View joints.** When cuRobo's view (`view_joints`) has the shoulder forward (J2 above -15 degrees), the
       view is solved again in the grabbing shape, the shoulder back, nearest where the arm is; a solution more than
       100 degrees off on any joint is refused (the arm swung through the table on one, 2026-12-09).
     - **Pre-grasp.** 8 cm back along the approach, its joints the IK solution nearest the view's
       (`nearest_pre`: seeds round the arm's joints, inside cuRobo's limits less its 0.1 rad margin, J2 at most -40
       degrees), at most 100 degrees on any joint from the view; cuRobo plans the move to them as a joint goal. A
       pose goal let cuRobo take another IK solution, and the wrist swung J5 and J7 ~180 degrees right before the
       push. With no such pre-grasp at 8 cm it tries 6 and 4 cm. When the detected brim point has none, or cuRobo
       or the floor (below) refuses its plan, the other points round the brim are tried (`brim_points`: every 15
       degrees up to 90 either side, nearest the hand first), all of them if need be, with no time limit. Their IK is
       solved in one batch while cuRobo plans the detected point, and one whose push or lift goes under the floor is
       dropped without asking cuRobo. None: it holds at the view, the gripper as it was.
     - **Fingers.** They go to 0.35 as the arm sets off for the pre-grasp, which ends once they have stopped too. The
       first 1.5 s of that move is checked over the floor with them where they were as well: wider open they hang lower.
     - **Push.** A streamed straight line into the grasp (`ee_twist`), no turn, the 12 N force stop on: the one leg
       that can touch what cuRobo's world lacks (the container, the counter, a fork holder).
     - **Raise.** Streamed 15 cm straight up with the tool as it gripped (the container stays as it sat; cuRobo's
       planned raise swung 4.7 cm sideways and turned 10 degrees to level the gripper), at 5 cm/s on average (3 s),
       its force stop at 20 N (the held container's weight and the chair's shake
       read 11-13 N). A stop holds the grip where it stopped. `stream_speed_scale` scales it too: the node refuses
       to start with a scale that takes any streamed move over 5 cm/s (`STREAM_MAX_MPS`; the approach at 3x, 6 cm/s,
       tripped the tracking stop), so at most 1.0.
1. **Return:** once the container is raised, back to the driver's `home` preset
   (`go_to_preset`, `orientation_hold=HOLD_LEVEL`): the gripper keeps the tilt it
   lifted the container at, so the container stays as level as it was on the
   table, and the arm ends near the preset's joints (joints 1-4 within the
   planner's 20 degrees), not on them. cuRobo doesn't model the held container.
   Not raised: no return. Refused by the driver mid-move: the arm holds where it
   is, and `returned` is `false`. Refused by the planner (`PLANNING_FAILED`, e.g.
   `PRESET_SHAPE` with the container held level): 8 cm straight back along the
   approach on the stream (`backed_off`), then cuRobo to the first of
   `CARRY_POSES` it plans (`carried_to`): off the counter's edge beside the user's
   knee, ~13 cm above the lap, held level. None planned: it holds where the
   back-off ended.

## The floor

cuRobo's world has no table, so its paths may dip through it. The table is not modelled; instead no path may take the
hand below a height (`grab_container/floor.py`). cuRobo's plan is replayed on the driver's arm model (a sample every 2
degrees at most) before it runs, and exactly that plan runs. Too low: nothing moves.

- **The height.** Until the wrist camera has found the brim: the middle of the container the scene camera sees, which
  stands on the table. From then on: the lowest point the hand has at the pick-up itself.
- **What is checked.** The hand from 0.30 m out in front of the arm's mount, with the container's base once it is held;
  the rest of the arm only from 0.20 m before the container (nearer, an ordinary grab drops the elbow below the table's
  height, in front of the table).
- **Which moves.** Every route: the move to the view. `hybrid` also: the move to the pre-grasp, the push, the raise and
  the carry after a refused return. The return home is planned inside the driver, so it can't be checked first: the
  measured arm is watched, and the move is cancelled once it is under the floor and going down.
- **Not checked:** home at the start, the streamed back-off, and the `streamed` and `planned` routes past the view.
  The height is only as good as the detection.

![The wrist camera's frames with the old point (red X, on the inner edge) and the
fitted brim (cyan) and its outer edge (green); a rejected partial view; and the
two points' jitter over 157 still frames](ring_detection.jpg)

## Approach angle

With `approach_free_space` (off by default: it needs odom3d, which the daily profile does not
run), the route check's candidate angles round the brim come
from the table's free space (`grab_container/free_space.py`). The numbers below are the defaults of the
`free_space_*` parameters (table below):

1. An executing grab goes home first (`free_space_from_home`), and reads a `table_clear` received
   after it got there: an arm parked low over the table hides it from the scene camera and reads
   as an obstacle. A dry run reads it where the arm is.
1. odom3d's `/perception/table_clear` (each table's top as a "table clear" and a "table" mask,
   with the table's box) is cast onto the table's top plane in `arm.frame`, in 2 cm cells.
1. For each angle in `approach_sweep_deg` (by `approach_step_deg`, the farthest from 0 first),
   the corridor the gripper sweeps low over the table, from the brim's edge 25 cm back along the
   approach (the hand and the wrist behind the pinch point at the pre-grasp), 12 cm wide, without
   the container and its margin, must be free all along: a single blocked or off point refuses
   that angle. A
   point is free when it is on clear table; or unseen within 16 cm of the container's centre
   (the scene camera's blind spot round the container, which the gripper reaches into anyway);
   or not clear within 14.4 cm of its centre (the container's own footprint, with odom3d's margin
   and depth noise); or off the table on the arm's side: outside the table's box (odom3d's turned
   box, in `table_clear`), past its near edge (the side the arm's base is past; off a corner of
   the table, the side it is farther past) and within that side's length (where the arm comes
   from, over the edge nearest the chair). The table's other sides, its end beside a cabinet
   say, never count. The edge is measured along the
   box's own axis. Unseen table inside the box, behind something standing at the edge, is not over
   it; only the 6 cm just inside a facing side is, except within 12 cm of that side's ends:
   odom3d leaves the counter's last few cm before its front edge out of the top (gen_1_5's
   microwave counter, 18 placements: with 2 cm, 14 had a free heading over -45..+45; with 6 cm, 16).
   odom3d (rammp-org/rammp-perception#36) also leaves the robot's own links well above the table
   out of `table_clear`; a hand parked low over it still counts, hence home first.
1. Anything else is blocked, never assumed free: what stands on the table, the table's far part
   the camera does not see, and past the table's breadth on either side (a wall, a fridge or a
   microwave beside the counter).
1. The free angles, in that order, are the route check's candidates; it takes the first that
   passes reach and the joint-6 margin, as above.

No `table_clear` (odom3d down), no clear table, or no free angle refuses the grab at home, before
the view; the log gives each angle's share of clear corridor (`free space: +90° 41%, +75° 97%, ...`).
The result's `free_space` lists every angle's `free_fraction`, `free`, and the shares of its
corridor that are `clear`, `blind`, `near`, `blocked` and `off`.

## Grasp point

`grasp_source: gpd` (opt-in; the default is `ring` until attended runs confirm GPD on the
black-brim tupperware) finds the brim's edge with GPD (Grasp Pose Detection,
[atenpas/gpd](https://github.com/atenpas/gpd), built into the image with `gpd/gpd.patch`;
`grab_container/gpd.py`):

1. Three new wrist frames from the view, merged into one cloud in `arm.frame`.
1. Cropped to the container: within 15 cm of its coarse position, above the table (the median
   height just outside the crop), the largest connected group of points (1 cm voxels), which
   drops the gripper's own fingers in the camera's view.
1. GPD samples grasps of a Robotiq 2F-85 (85 mm stroke, 40 mm fingers, 22 mm pads) round the
   cloud's points within 2 cm of the gripper's plane, its approach within 20 degrees of the
   approach's heading. The gripper's plane is the vertical plane through the tool at the view,
   along the approach's heading: the plane view, pre-grasp and grasp share.
1. Of GPD's grasps, the coplanar ones are kept (within 1.5 cm of the plane, approach and closing
   in it to 10 and 12 degrees), nearest along the heading first (the brim's near edge, not its
   far side or an insert), then the most level. GPD's classifier scores these side pinches of a
   thin brim low or negative, so its score only breaks ties.
1. The grasp's brim edge, the nearest of the cloud's points between its fingers in the plane,
   is the grasp point. It is the same quantity the ring detector gives: the same offsets
   (`grasp_offset_m`, `grasp_depth_m`), tilt and finger roll make the pose.

When GPD finds no coplanar grasp (or fails, or is not installed), the ring detector runs, and
the result's `grasp_source` says which gave the point. `grasp_source: ring` runs the ring
detector only. GPD runs on the CPU for 1-3 s at the view (`gpd_threads`, which also caps its
OpenMP threads). The YOLO detector stays loaded from the node's start (it is GPD's fallback);
it is read only when the ring detector runs.

The YOLO detector loads in the background from the node's start, so detection takes
about 0.6 s, the first time too. Every move but the streamed ones is a cuRobo move through `self.arm`,
in stiff position control or, with `impedance`, on the driver's joint impedance
controller: the free-space moves at `arm.go_to_speed_scale` (0.8 in the real
fragment), the approach at 0.6. The approach needs an arm driver with
`/go_to_ee_poses`, which blends its legs.
`park` sends the arm to the scan pose by a direct joint move, which works when
cuRobo refuses the start state; it is not collision-checked. A failed check
stops the action with the arm holding where it is. It is activated when the
user selects the tupperware (`food container`, the scene segmenter's class, or
`food_container`), where the UI offers one button, "Grab from Table"
(see [UI](#ui)).

Ported from the tupperware grasp in `dhyi-svg/feeding-deployment@8f5a3352`
(`rammp_grasp_tupperware/`).

The arm moves only when the node runs with `allow_execute: true` and the goal
sets `execute`; otherwise every goal is a dry run (`grab` locates the container and
plans the view move; `park` reports the move) and nothing moves.

## Publishes

| Topic                    | Type              | Rate | Meaning                                                                                                   |
| ------------------------ | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/grab_container/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

Only while `grab` runs (the scene topics for the locate step, read only when the run has no position from
the orchestrator); `self.arm` also subscribes to the arm driver's state then.
The orchestrator's position needs tf for `arm.frame` \<- its `pose_frame_id` (the scene camera's frame).
Under `grab_from_table` they are made by its first try and kept for its retries, until the action ends.

| Topic                                | Type                                           | Required | Meaning                               |
| ------------------------------------ | ---------------------------------------------- | -------- | ------------------------------------- |
| `/wrist_camera/color/image_raw`      | `sensor_msgs/Image`                            | yes      | Colour, for the ring detector         |
| `/wrist_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes      | Intrinsics                            |
| `/wrist_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes      | Depth aligned to colour               |
| `/scene_camera/color/image_raw`      | `sensor_msgs/Image`                            | yes      | Scene colour (the detections' pixels) |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | yes      | Scene intrinsics                      |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | yes      | Scene depth aligned to colour         |
| `/perception/object_detections_raw`  | `rammp_perception_interfaces/ObjectDetections` | yes      | The scene segmenter's masks           |
| `/perception/table_clear`            | `rammp_perception_interfaces/ObjectDetections` | yes      | The table's free space (odom3d)       |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | yes      | `arm.frame` \<- `camera_frame`        |

## Orchestrator interface

Served under `/grab_container/`, types from `rammp_orchestrator_interfaces`:

| Name                             | Type                   | Meaning                                       |
| -------------------------------- | ---------------------- | --------------------------------------------- |
| `/grab_container/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/grab_container/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/grab_container/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/grab_container/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

| Action | Params                                                                                                                                                                                                                                | Result payload                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `grab` | `execute`, `impedance` (bools, default `false`); `route` (`"streamed"`, `"planned"` or `"hybrid"`, default the node's `default_route`); `approach_radius_m` (default `0.1`); `grasp_source` (`"gpd"` or `"ring"`, default the node's) | `{"executed", "route", "container", "container_point", "view_pose", "grasp_point", "approach", "grasp_source", "gpd", "ring", "raised", "returned", "note"}`, in m; `streamed` adds `approach_path`, `approach_stream`, `raise_stream`; `hybrid` those too, and `around_deg`, `floor`, `grasp_rotation` (where round the brim it took hold, the floor, the hand there), and `backed_off`, `carried_to` after a refused return |
| `park` | `execute` (bool, default `false`)                                                                                                                                                                                                     | `{"executed", "note"}`                                                                                                                                                                                                                                                                                                                                                                                                        |

`grab_from_table` (the UI's button, no params) runs `grab` with `{"execute": true}`
and returns its result; see [UI](#ui).

`grasp_source` is what gave the grasp point: `gpd`, `ring` or `mock`. `gpd` is GPD's evidence:
`points`, `table_z`, `candidates`, `selected`, `coplanar`, the chosen grasp's `score`, `width_m`,
`off_plane_m`, `approach_elev_deg`, and `time_s`; or `{"failed": why}` when the ring detector took
over; `null` when it did not run. `ring` (`null` when GPD gave the point) is the ring detection's evidence: `radius`, `spread_m` (the frames' agreement),
`fit_rms_m`, `conf` (YOLO's lowest) and `rejected` (frames left out, and why).

A failed check fails the action with `refused` (recoverable); the arm holds where it is.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## UI

The UI is offered a single one-press action (`availability()` returns only it;
the orchestrator sends no params), and only while the world state's gripper
holds nothing (`gripper.holding`, box_opening's own gate): refused, with a
reason, where it already holds a container, until that one is let go
elsewhere (`place_container`, `microwave_place`). It runs `grab` with fixed
params under `capability_ui.RunUI` (`shared/capability_ui`); the panels'
words are in `grab_container/ui_text.py`.

| Action id         | Button            | Offered on a tap of                                 | Runs                       |
| ----------------- | ----------------- | --------------------------------------------------- | -------------------------- |
| `grab_from_table` | "Grab from Table" | the tupperware: `food_container` / `food container` | `grab` `{"execute": true}` |

`grab` and `park` stay callable directly (dry runs, `impedance`, CLI) but are
not offered to the UI. On the demo the tupperware's "Grab Tupperware" button is
`microwave_place`'s `retrieve`; with both capabilities up, a tupperware tap
shows both buttons.

In `execute()`:

- `allow_execute` false (not mock): a "not started" notice with Done, then
  `execution_disabled` (recoverable). Nothing moves.
- While it runs: a progress panel with **Stop** that names each step as `grab`
  reports it (home and locate when it finds the container itself, then view, detect, opening (not on `hybrid`), approach,
  closing, raise, return).
  Stop cancels the engine's own run, as the orchestrator's cancel does:
  `self.arm` stops the motion in flight and raises `Cancelled`. A "Stopped"
  notice then says what the hand was left holding (from the last step, e.g.
  "The gripper was closing on the brim: it may be holding the tupperware.").
- A `refused` failure before the hand reaches for the brim (home, locate, view
  or detect): the reason in plain words, with the grab again (button `retry`,
  labelled Grab) and Stop. A tap re-runs it from home, finding the container
  with the scene camera. The question waits at
  most 90 s (`UI_PROMPT_TIMEOUT_S`); no answer ends the action with the refusal.
- A failure from the open gripper's approach on, any other error, or an
  exception (e-stop, control taken, the detector's weights): a "failed" notice
  with the reason and what the hand holds, Done only, never retried.
- Success: a Done notice ("The gripper closed on the tupperware's brim, lifted
  it and brought it back to the start position. Check by eye ..."; `grab`
  doesn't check the grip, and the notice says so when the lift or the return
  didn't run). Mock: "Mock: ... No arm motion."

While the brim is in the fingers the world state's gripper says so: `holding`
is the selected `instance_id` from the grip that closed on it (mock and real
alike) until a capability that lets it go clears it (`place_container`,
`place_mug`, `microwave_place` and `microwave_grab`'s place, each as its gripper
opens; `go_home`'s Open gripper); a cancel or a stop right after
leaves it said, since it is written as the grip closes, not at the run's end.
A standalone/direct goal (never activated by the orchestrator: no selected
instance) writes nothing.

- Every final notice is waited on for at most 60 s before `execute()` returns
  or raises. Before each wait for a tap, a `ctx.progress` (phase `ui`) tells
  the orchestrator the action is alive: `feat/orchestrator` cancels an action
  silent for 120 s and resets that clock on each progress report. An orchestrator cancel shows nothing more (the orchestrator has
  taken the UI back). Without a UI session nothing waits: the error is
  returned.

The engine uses the direct UI bridge API (`ctx.update_user_panel()` /
`ctx.poll_ui_event()`). `ui_bridge_node_name` (default `ui_bridge_node`) selects
`/ui_bridge_node/request_user_input` and its `/update` service. JSON shapes are
documented in [UI_JSON_SCHEMA.md](../../../docs/UI_JSON_SCHEMA.md).

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file.

| Name                           | Default                                | Meaning                                                                                                                                                  |
| ------------------------------ | -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_orchestrator`             | `true`                                 | `false` runs standalone: no registration, drive it by CLI                                                                                                |
| `mock`                         | `false`                                | `true` skips hardware (the mock alternative sets it)                                                                                                     |
| `ui_bridge_node_name`          | `"ui_bridge_node"`                     | The UI bridge node the panels talk to (declared by the engine)                                                                                           |
| `allow_execute`                | `false`                                | `false`: every goal is a dry run, whatever it asks; the UI's grab is refused                                                                             |
| `model_path`                   | the image's weights (`models/`)        | YOLO segmentation weights with the `grabber` class                                                                                                       |
| `model_engine_dir`             | `""`                                   | The detector's TensorRT engine is read from here; none there: the node builds it (~6 min, torch meanwhile). `""` = the weights on torch                  |
| `color_topic`                  | `"/wrist_camera/color/image_raw"`      | Colour image                                                                                                                                             |
| `camera_info_topic`            | `"/wrist_camera/color/camera_info"`    | Its intrinsics                                                                                                                                           |
| `depth_topic`                  | `"/wrist_camera/depth/image_rect_raw"` | Depth aligned to colour (mm)                                                                                                                             |
| `camera_frame`                 | `""`                                   | The camera's tf frame; `""` = the colour image's frame_id                                                                                                |
| `detections_topic`             | `"/perception/object_detections_raw"`  | The scene segmenter's detections, with masks (odom3d's tracked `/perception/object_detections` has none)                                                 |
| `scene_color_topic`            | `"/scene_camera/color/image_raw"`      | Scene camera colour                                                                                                                                      |
| `scene_camera_info_topic`      | `"/scene_camera/color/camera_info"`    | Its intrinsics                                                                                                                                           |
| `scene_depth_topic`            | `"/scene_camera/depth/image_rect_raw"` | Scene depth aligned to colour (mm)                                                                                                                       |
| `grasp_depth_m`                | `-0.005`                               | Grasp point along the approach from the brim's outer edge (m; negative: short of it)                                                                     |
| `grasp_offset_m`               | `[-0.008, 0.0, -0.021]`                | The grasp target's nudge off the detected edge (m, arm frame): the wrist camera's calibration error at the view                                          |
| `grasp_around_deg`             | `-45.0`                                | Where round the brim to grasp: degrees from the point nearest the arm's base, counter-clockwise from above; the gripper reaches radially                 |
| `check_streamed_route`         | `true`                                 | Set false to opt out of whole-route preflight for executing streamed grabs                                                                               |
| `default_route`                | `"streamed"`                           | The route a goal without `route` takes (the UI's tap sends none): `streamed`, `planned` or `hybrid`                                                      |
| `approach_free_space`          | `false`                                | The route check's candidate angles from the table's free space ([Approach angle](#approach-angle)); `false`: its own order from `grasp_around_deg`       |
| `approach_sweep_deg`           | `[0.0, 90.0]`                          | The angles round the brim tried (negative: clockwise, toward the arm's side), the farthest from 0 first                                                  |
| `approach_step_deg`            | `15.0`                                 | Their step                                                                                                                                               |
| `table_clear_topic`            | `"/perception/table_clear"`            | odom3d's table free space                                                                                                                                |
| `free_space_from_home`         | `true`                                 | An executing grab goes home before reading the free space, and uses a `table_clear` from after it got there; `false`: read where the arm is              |
| `free_space_corridor_length_m` | `0.25`                                 | The corridor each angle needs free, back from the brim's edge along the approach (m)                                                                     |
| `free_space_corridor_width_m`  | `0.12`                                 | Its width across the approach (m)                                                                                                                        |
| `free_space_free_fraction`     | `1.0`                                  | Its share that must be free: all of it                                                                                                                   |
| `free_space_blind_spot_m`      | `0.1643`                               | Unseen table this close to the container's centre is free: the scene camera's blind spot (m)                                                             |
| `free_space_own_red_m`         | `0.1443`                               | Not-clear table this close to it is the container's own footprint (m)                                                                                    |
| `free_space_edge_band_m`       | `0.06`                                 | Unseen table this far inside the table box's near side counts as over the edge (m)                                                                       |
| `free_space_edge_end_m`        | `0.12`                                 | ... except this close to that side's ends: a cabinet or a post beside the table (m)                                                                      |
| `stream_speed_scale`           | `1.0`                                  | The streamed approach's and raise's speeds (3 and 1.5 cm/s on average; hybrid 3 and 5) and the approach's turning rate (0.15 rad/s) x this, in (0, 1.0\] |
| `detect_frames`                | `5`                                    | New frames whose brim edges must agree                                                                                                                   |
| `grasp_source`                 | `"ring"`                               | `ring`: the ring detector; `gpd` (opt-in): GPD in the gripper's plane, the ring detector when it finds no grasp. A goal's `grasp_source` overrides it    |
| `gpd_threads`                  | `4`                                    | GPD's CPU threads, for the 1-3 s it runs at the view                                                                                                     |
| `impedance_gains`              | `"default"`                            | The driver's impedance profile for `impedance` goals: default, soft, medium, stiff                                                                       |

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

The arm and gripper (through the arm driver), the wrist camera, and the GPU for
the detector (`runtime: nvidia`). The detector's weights ship in the image
(`models/`, the default `model_path`). With `model_engine_dir` set (the
fragment's `/config/grab_container/engines`, a mounted directory) the detector
runs as a TensorRT FP16 engine: the node builds it there the first time it
starts on a robot (about 6 minutes on an AGX Orin, grabs run the weights on
torch meanwhile; `ros2 run grab_container build_brim_engine` builds it ahead)
and loads it from then on. It is the engine `microwave_grab` builds from the
same weights, file name included.

## Alternatives

| id                    | What it is                                                                         |
| --------------------- | ---------------------------------------------------------------------------------- |
| `grab_container_real` | The module proper                                                                  |
| `grab_container_mock` | Same interface, no hardware — for developing against this module without owning it |
