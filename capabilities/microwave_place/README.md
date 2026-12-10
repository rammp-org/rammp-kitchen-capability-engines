# microwave_place

Put the tupperware the gripper is already holding (after `grab_container`) into the open microwave
(`place`), and take it out again (`take_out`).

- `microwave_place/microwave_detection.py`: where the microwave is and where the container goes, from the
  **scene camera** (not the wrist camera: the held container blocks its view).
- `microwave_place/place_motion.py`: `place`: planning, checking and running the arm; `left_wall.py`: what it may not
  go left of; `stream.py`: its streamed motions, the force watched.
- `microwave_place/ready.py`: `get_ready`: the arm to where `place` starts.
- `microwave_place/fit_worker.py`, `plan_worker.py`: the fit and the place's search, each in a process of its own (a
  running action's camera and arm-state threads make the same Python three times slower in the node's).
- `microwave_place/rim_detection.py`: `take_out`: where the container's rim is, from the **wrist camera**
  (`grab_container`'s SAM3 rim detection).
- `microwave_place/take_out.py`: `take_out`: planning and running the arm.
- `microwave_place/microwave_place_node.py`: the `CapabilityEngine` action server: parameters, the actions, the plan and
  state files.

## Finding the spot: `microwave_detection.py`

`fit_interior(depth_m, K, world_T_cam, cavity_mask)` places this microwave's opening, a rectangle of
known size standing upright, from one scene-camera frame. It assumes nothing about where the oven
stands or which way it faces; only that it is upright and has the tape-measured dimensions in the
constants block at the top of `microwave_detection.py`. It returns, in `arm_mount` (gravity-aligned, metres):

- `point`: where the container goes: centred in the opening, half-way from the frame around the
  opening to the back wall, on the turntable glass;
- `insertion_axis` (horizontal, into the oven) and `lateral_axis_left`;
- `opening_corners`: the opening rectangle, in the plane of the frame around it;
- `floor_z`; `pins` and `fit` (the overlap and the depth checks' numbers); `edges` (empty).

How it works:

1. **The cavity mask.** SAM3, prompted with "inside of microwave", masks everything seen through the
   opening: every piece of the mask is kept and its holes are filled (at least 400 px).
1. **The rectangle, by best overlap.** The opening's four unknowns (where the middle of its bottom
   edge is, and its turn about vertical) are fitted so the projected 30.48 x 19.05 cm upright
   rectangle overlaps the mask best (intersection over union), from several starting turns (-60 to
   60 deg in 15 deg steps about facing the camera, the rectangle on the ray through the mask's middle
   at the distance its image height gives). The best overlap must be at least 0.7. Nothing picks edges
   or sides: whatever stands in front of part of the opening only takes that part out of the mask.
1. **The front face above the opening, from depth.** The mask's outline gives the oven's turn poorly (3 to 5 deg
   off: the opening is 70 px wide, and the control panel, proud of the frame, hides its right side). The oven's front
   face just above the opening spans its whole width, so depth there gives the turn and the frame plane: of the
   depth points up to 3.5 cm above the opening (leaving out 8 cm at the hinge end, where the open door's depth smears
   in), seen from above, the straight line most lie within 3 mm of. At least 120 points, spread over 15 cm, within
   12 deg of the mask's turn; otherwise the frame is **not detected**: nothing stands in for it. Only the opening's
   place across and up is then fitted to the mask again (at least 0.7 overlap). `fit` reports `rim_points` and
   `mask_yaw_deg`. On eight parked chairs, against the closed door's front, the turn was -1.2 deg off on average and
   -3.0 at worst (the mask and the control panel's face: -2.4 and -4.5).
1. **Depth checks the fit.** The camera must be in front of the opening; at least 90% of what is
   seen through it (the mask 1.5 cm in from its edge, at least 50 depth points) must lie between 1 cm
   and the oven's depth plus 3 cm behind the fitted plane; and when the frame around the opening has
   at least 50 depth points (a ring just outside the mask, leaving out points more than 5 cm in front
   of the plane, such as the arm), where most of them lie must be within 1.5 cm of the plane.
1. **The point** follows from the dimensions: centred sideways, `DEPTH / 2` behind the frame plane,
   `FLOOR` above the opening's bottom edge.

Any check that fails raises `NotDetected` with the reason. Nothing is filled in.

`locate(...)` runs it on the live camera inside an action (`SceneCamera`). It detects continuously: each round it
asks SAM3 (`/perception/sam3/detect`) for the cavity on the next color frame, pairs the mask with the depth of the
same stamp (the per-pixel median of the last four depth frames up to it), and fits it with the camera pose from TF at
that stamp; the next call is sent before the current frame is fitted. Frames that are not detected are skipped. It
stops at the first `frames` consecutive detected frames whose points all lie within `agree_m` of their median and
whose insertion axes all lie within `agree_deg` of their median heading, and uses the fit of the one nearest the
median heading. None within `timeout_s`, or no cavity at all in the first four frames (the door is shut): it raises
`NotLocated` with the reasons. `scene_offset_m` then moves the opening and its glass: this robot's scene camera's
calibration error, and how low the place goes in.

| Input                             | Where it comes from                                                                           |
| --------------------------------- | --------------------------------------------------------------------------------------------- |
| `cavity_mask`                     | rammp-perception's `sam3` node, `/perception/sam3/detect`, on `/scene_camera/color/image_raw` |
| `depth_m` (aligned to color), `K` | the scene camera: `/scene_camera/depth/image_rect_raw`, `/scene_camera/color/camera_info`     |
| `world_T_cam`                     | TF: the scene camera's optical frame in `arm_mount`, at the frame's stamp                     |

The dimensions are tape-measured: opening 30.48 x 19.05 cm (12 x 7.5 in), frame to back wall 30.48
cm, side walls flush with the opening, turntable glass 1.59 cm (5/8 in) above the opening's bottom
edge and 17.46 cm below the ceiling, frame 2.86 cm behind the control panel's face.

## The place: `place_motion.py`

The place starts where **Get Ready for Microwave** leaves the arm (`ready.py`): the hand straight ahead of the chair,
right of the open door. From there it only goes right and in. That rule stands in for a model of the open door, whose
angle is not observed and whose assumed box blocked every way in: everything more than `max_left_m` (2 cm) left of
where the arm, the hand and the container are at the start is off limits (`left_wall.py`), whatever the chair's angle
to the oven. A spot computed further left (a detection a little off) is not chased: the hand goes 2 cm left at most
and straight in from there (`straight_in`).

Every move is a straight line planned here, with the arm model's own IK: cuRobo plans nothing until the empty hand is
out. Nothing is compliant: in joint impedance the arm sagged 2.7 cm as it entered.

1. **Locate** the opening (above).
1. **Dock check** (`dock_check`): the located mouth against the dock zone (`dock_zone.py`, the same as
   `microwave_grab`). Off in the fragment: the result is only logged (and, with `debug_files` on, in `state_dir/last_dock.json`), and the place's own
   checks refuse what doesn't fit. On: outside the zone the place refuses with how to move the chair, or, with
   `dock_line_up_s` > 0, lines the chair up live (`dock_guide.py`): one instruction on the panel per fit, then
   "Ready. Put the container in?" once the mouth is inside and the chair has stopped (`/base/odom`).
1. **Plan** (`search_place`, at most `plan_deadline_s`, in `plan_worker`'s process). The **target** is the container's
   middle over the turntable's, the tool `above` over the glass, raised or refused so that the hand and the container
   clear the glass and the ceiling. For each of `heading_offsets_deg` off the oven's axis, and each reach (the
   pre-insert pose straight in front of the target, where the hand already is if that is far enough out, else the
   container 3 cm out of the oven's front plus `pre_insert_back_m`, or 25, 20, 15 cm): **over**, straight from the start to
   the pre-insert pose, turning evenly on the way; straight **in**; straight **down**; **let go**; and straight **back
   out**. The first whose every check passes runs. None: refused, with the commonest reasons. A dry run stops here.
1. **Checks**, on the arm model, at at most 0.5 deg of joint motion apart, every leg: the arm, the gripper and the held
   container (its true size, level and as it sags in the fingers) at least `clear_min` from the oven's inside and
   front, the wall left of the start, and the chair and its user (the planner's own boxes); the arm from itself; the
   hand's tilt within `tilt_max_deg`. Only the lowering and the release may touch the glass.
1. **Run** (`run_place`): over, in and down as **one streamed motion** (`stream.py`: joint velocities at 100 Hz
   following exactly the checked joints), rounding the corners as much as the checks allow, at `stream_speed`; the
   lowering steady at `lowering_speed` (1.5 cm/s). The force is watched all the way: more than 12 N off stops it,
   holding the container. From the end of the line in, `touch_n` (6 N) is the container on the glass: that ends the
   lowering, up to `touch_below_m` under where the glass was seen.
1. **Release** (`release_and_back_out`): the gripper opens to 0.5 while cuRobo plans the way to `home_joints` from
   where the pull-out will end. Then **out** (`pull_out`): back all the way and up 1 cm over the first 12 cm, a curve
   that keeps the lower finger off the glass without lifting under the container's brim first, at `pull_out_speed`
   (7.5 cm/s on average); and **home**, chained by cuRobo's blend into one streamed motion, the force watched all the way
   (12 N, 20 N once the hand is out of the oven). The way home is held to the oven, the door's side and the chair too; refused (or no plan in 5 s),
   the hand stops in front of the opening; the log says why and the panel that it did.

**What a stop leaves.** A Stop, a cancel, a force or a tracking error closes the stream: the driver holds the arm where
it is, and the message says whether the hand holds the container. Nothing backs the arm out by itself. Pressing Get
Ready for Microwave then first brings the hand straight back out (`pull_back`, streamed, 12 N).

**The slot.** The cavity is 17.5 cm from the glass to the ceiling. As `grab_container` leaves the hand (10 deg
nose-down, fingers stacked), the gripper's hull reaches 7.3 cm above the tool frame; a level container hangs 5.9 cm
under it and a sagging one 8.6 cm. So the tool must be 8.6 to 10.2 cm over the glass on the line in: `above` is 0.09.

**Why the gripper opens only to 0.5.** The fingers stand vertically. Fully open they span about 15.5 cm
of the 17.5 cm between the glass and the ceiling: 1.0 cm each side at best. Opened to 0.5 (0.4 rad)
they leave about 2 cm free on each side of the container's wall.

### Get Ready for Microwave: `ready.py`

Every joint to `START_JOINTS`, the gripper not touched, planned and checked by cuRobo before anything moves. With the
hand held as after a grab, the container stays level: cuRobo `HOLD_LEVEL` to the start's place (refused if it would
tip more than 2 deg), then every joint the last few degrees. With the hand turned some other way (the wrist rolled at
home), cuRobo straight to the joints, which tips whatever is held. With the hand more than 4 cm further out
in front than at the start, where it may be inside the microwave, the arm first comes straight back to there.

## The take-out: `rim_detection.py`, `take_out.py`

`take_out` starts from the take-out start pose: the arm in front of the open oven, the hand pointing into
it, the wrist camera looking at the tupperware from about 0.4-0.5 m, the gripper open. It uses neither the
scene camera nor a model of the oven: the grasp comes from the whole-container mask and filtered wrist depth, the line in
from the hand's own heading.

1. **Detect** (`rim_detection.detect_container`; the filename is historical). SAM3 queries
   `container_prompt` once on the wrist color image and selects the highest-scoring container mask.
   There is no rim query or rim-shape filter. The existing `rim_frames` (default 3), `rim_mask_iou`
   (0.85) and `rim_timeout_s` (60 s) parameter names are retained for deployment compatibility.
   Every container mask must agree with every earlier mask in the consecutive-frame streak.
   Disagreement or a failed detection resets that streak. Within each mask, average the 50
   nearest locally consistent valid depth pixels (finite and strictly between 0.2 and 2 m), transformed into
   `arm_mount` at the depth timestamp. Then average those per-frame points over the three frames.
   This preserves the previous two-stage averaging, without adding a point-distance agreement gate.
   Defaults use zero heading offset and a 3.5 cm upward tool offset from that averaged point.
1. **Grasp pose** (`take_out.grasp_pose`). The hand's level heading at the start is the line in's
   direction. The hand is turned 90 deg about its own axis, the way that points the line between the
   fingers (tool x) straight up, so the fingers come in above and below the brim, and levelled. The
   tool frame's target is `grasp_depth` along the heading and `grasp_up` above the averaged container point; the
   pre-grasp pose is `reach_in` back from it along the heading (30 cm by default).
   The tool frame is about 6 cm behind the fingertips; offsets are tuned for this container.
1. **Plan** (`plan_take_out`). cuRobo plans against the robot scene. It plans from the measured start joints to the pre-grasp pose, including the hand's turn, with
   orientation free in transit. The approach can curve; only its endpoint must match the pre-grasp.
   From its endpoint, local IK plans the straight insertion and lift. cuRobo then preplans
   the exit from that nominal lifted configuration before any motion is allowed.
   A **dry run** stops here and saves the cuRobo samples, timing and velocities alongside those
   Cartesian paths in `state_dir/plans/take_out_*.json` (with `debug_files` on). A planner failure refuses without a local
   IK fallback.
1. **Execute**. Set the gripper to `grip_open`, execute the exact cuRobo trajectory through the
   driver's `execute_joint_trajectory` in position control, at `take_approach_speed_scale` (default
   0.3 of planned speed), and stop at pre-grasp. Check the measured pre-grasp position and full
   orientation (1 cm / 2 deg), then rebuild the Cartesian paths from the measured joints. The
   insertion up to `impedance_in` short of grasp uses the existing local IK and position control,
   timed at `insert_speed`; the arm then settles in joint impedance (`take_impedance_kq`,
   `take_impedance_zeta`, `impedance_torque_limit`) for `settle_s` and does the rest of the line in
   at `impedance_speed` peak.
   It must end within 3 cm of the target. Impedance is switched off (`exit_impedance`: the position
   setpoint on the measured joints, so nothing jumps) before the gripper closes, whatever happened.
   Then, in position control: the gripper closes with `grab_container`'s force and is checked (the
   fingers stopped, closed past 0.6, not to 1.0 = on nothing; otherwise it stops in the oven without
   lifting), and the hand goes straight up `take_lift`. The exit is replanned with cuRobo
   from the measured lifted joints, then executed with its original samples and timing.

Compliance is used only where the open fingers go over the brim; everything carrying the container is
stiff (the place's soft gains let the arm sag ~5 cm under it). The library runs one trajectory goal at a
time, so the switch into impedance is a short stop. The cuRobo approach and exit are
collision-checked against the planner's robot scene. Local insertion and lift follow their IK paths.

The wrist camera's stereo returns nothing nearer than about 0.22 m. Start with a clear
view of the container and enough locally consistent depth samples inside its mask.

## Actions

The UI is offered three one-press actions, each running a whole action with fixed params (details in
[docs/interface.md](docs/interface.md), "Orchestrator interface"):

- `grab_from_microwave`, **Grab from Microwave** (on a tap of the tupperware, class `food_container` or
  `food container`): `take_out` from `take_home_joints`, executing;
- `get_ready_for_microwave`, **Get Ready for Microwave** (on a microwave tap): `get_ready`, executing;
- `place_in_microwave`, **Place Tupperware in Microwave** (on a microwave tap): `place`, executing.

A fridge tap offers nothing from this capability. `take_out` with `"site": "fridge"` (the fridge's viewing pose,
grasp height and line-in length) remains a direct goal, refused when executing unless
`fridge_accept_unmodeled_door:=true`: nothing it plans knows the fridge, its shelves or its open door.

Each shows one progress panel with Stop (`capability_ui.RunUI`); Stop cancels the run and the motion in flight, and
the "Stopped" notice says what the hand holds. A recoverable refusal before the arm started on the place or take-out
proper offers the action again; a failure once it started (`STOPPED ...`) is shown with Done only. The node must
still run with `allow_execute:=true` for a hardware run; `mock:=true` exercises the panels without arm motion.
`place` and `take_out` remain available for direct execution and dry runs.

This uses `ctx.update_user_panel()` / `ctx.poll_ui_event()` from the
`feat/engine_update` counter example. Run with the orchestrator and UI bridge,
which must grant the same execution token to the engine, arm and bridge. The UI
interface package is pinned in the Dockerfile; native builds need
`rammp_ui_bridge_interfaces` and `capability_ui` (`shared/capability_ui`) in their workspace.
`ui_bridge_node_name` defaults to `ui_bridge_node`. Without a UI session nothing waits for a tap: a refusal is
returned as the recoverable error it is.

```bash
make action CAP=microwave_place ACTION=grab_from_microwave
```

For the four-terminal Unreal panel demo, keep the UI bridge and orchestrator
commands. In interactive perception enter `add food_container_1 food_container`, and
replace the counter launch with:

```bash
ros2 launch microwave_place microwave_place.launch.py mock:=true state_dir:="$HOME/.microwave_place"
```

Select **food_container_1 → Grab from Microwave** in Unreal. Mock mode
shows completion without planning or moving the arm; it does not simulate HOME
planning failure. Real retrieval requires the arm driver, cuRobo, wrist camera,
TF and SAM3 stack in addition to these four demo terminals.

The launch file and deployment fragments set `arm.service_call_s` to 30 seconds.
The launch argument `service_call_s` overrides this setting. Cancellation remains
available during the wait.

| Action      | Params            | What it does                                                                                                      |
| ----------- | ----------------- | ----------------------------------------------------------------------------------------------------------------- |
| `get_ready` | `execute` (false) | Plans the held container to where the place starts; with `execute`, goes there                                    |
| `place`     | `execute` (false) | Locates the oven, plans and checks the whole place and returns it; with `execute`, runs it                        |
| `take_out`  | `execute` (false) | Finds the container grasp point from the wrist camera, plans the take-out and returns it; with `execute`, runs it |

A refusal fails the goal with error code `refused` (recoverable).

## Running it standalone

The arm moves only if the node runs with `allow_execute:=true` **and** the goal sets `execute`.
Otherwise every goal is a dry run: it detects, plans and checks, and returns the plan. It needs
SAM3 (rammp-perception) and cuRobo with the robot collision scene loaded.

```bash
# natively (colcon), or in the image with `make run CAP=microwave_place STANDALONE=1`
ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false
make action CAP=microwave_place ACTION=place                          # dry run
```

On the arm, attended, someone on the e-stop:

```bash
ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false allow_execute:=true \
  state_dir:=$HOME/.microwave_place
make action CAP=microwave_place ACTION=place PARAMS='{"execute": true}'
make action CAP=microwave_place ACTION=take_out PARAMS='{"execute": true}'   # from the take-out start pose
```

## Parameters

All are ROS parameters, with this robot's values in `rammp-alternative.yaml`, listed in
[docs/interface.md](docs/interface.md).

## SAM3 debug view

In Foxglove, add an Image panel on `/microwave_place/sam3_overlay` during a planning-only
`take_out` goal (`execute: false`, `allow_execute: false`). Cyan shows the whole container mask;
yellow dots mark its 50 nearest locally consistent depth samples. The banner shows the score and sample count.
The image preserves the source color header. The topic stays advertised while idle, retaining
the latest image with transient-local durability. In Foxglove use automatic or transient-local
durability to receive the retained image after detection finishes. No rim query or frozen-query topic is used.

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

## Shared geometry: `shared/microwave_common`

The hollow microwave's boxes, the true-size held container, straight-line IK and the route check come from
`microwave_common`. `microwave_grab` still has copies of its own. The planner's config must be at `planner_config`
(default `/config/robot/curobo/planner.yaml`): the place reads the chair's and its user's boxes from it.
