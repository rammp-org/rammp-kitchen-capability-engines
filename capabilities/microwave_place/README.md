# microwave_place

Put the tupperware the gripper is already holding (after `grab_container`) into the open microwave
(`place`), and take it out again (`take_out`).

- `microwave_place/microwave_detection.py`: where the microwave is and where the container goes, from the
  **scene camera** (not the wrist camera: the held container blocks its view).
- `microwave_place/place_motion.py`: planning, checking and running the arm: Walter Hsieh's
  `place_container` motion (arm model, impedance lowering), with the transit, the straight lines and the
  release the microwave needs.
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
1. **The control panel's face, from depth.** The mask's outline gives the oven's turn and the frame's
   depth poorly: the control panel, 3.8 cm right of the opening and 1.9 cm (`RECESS`) proud of the
   frame, hides the opening's right side from the scene camera on the chair's right (on the robot's
   frames of 2026-12-06 the mask alone was 2 to 6 deg off). Where depth sees the panel's face (at
   least 150 points on one upright plane, 4.8 to 11 cm right of the fitted opening and within 12 deg
   of its turn), that plane gives the turn and, `RECESS` behind it, the frame plane; only the
   opening's place across and up is then fitted to the mask. Both fits leave the part of the opening
   the panel's edge hides out of the projected rectangle. Without the face the mask's fit stands,
   and the frame's depth (next step) decides whether it is good enough. `fit` reports `panel_points`
   (`None`: not used) and `mask_yaw_deg`.
1. **Depth checks the fit.** The camera must be in front of the opening; at least 90% of what is
   seen through it (the mask 1.5 cm in from its edge, at least 50 depth points) must lie between 1 cm
   and the oven's depth plus 3 cm behind the fitted plane; and when the frame around the opening has
   at least 50 depth points (a ring just outside the mask, leaving out points more than 5 cm in front
   of the plane, such as the arm), their median must be within 1.5 cm of the plane (with the panel's
   face it was within 0.6 cm on every robot frame; a mask-only fit that is centimetres off, as seen
   from far to the side, is refused here).
1. **The point** follows from the dimensions: centred sideways, `DEPTH / 2` behind the frame plane,
   `FLOOR` above the opening's bottom edge.

Any check that fails raises `NotDetected` with the reason. Nothing is filled in.

`locate(...)` runs it on the live camera inside an action (`SceneCamera`). It first gets one frame of
SAM3's "microwave" mask (`microwave_prompt`), with its depth and camera pose, in a call of its own
(SAM3's label image holds one object per pixel, and the cavity lies inside the oven); that frame is
used for the obstacle. Then it detects continuously: each round it asks SAM3
(`/perception/sam3/detect`) for the cavity on the next color frame, pairs the mask with the depth
frame of the same stamp, and fits it with the camera pose from TF at that stamp; the next call is sent
before the current frame is fitted. Frames that are not detected are skipped. It stops at the first
`frames` consecutive detected frames whose points all lie within `agree_m` of their median and whose
insertion axes all lie within `agree_deg` of their median heading, and uses the fit of the one nearest
the median point. None within `timeout_s`: it raises `NotLocated` with the reasons.

| Input                             | Where it comes from                                                                           |
| --------------------------------- | --------------------------------------------------------------------------------------------- |
| `cavity_mask`, "microwave" mask   | rammp-perception's `sam3` node, `/perception/sam3/detect`, on `/scene_camera/color/image_raw` |
| `depth_m` (aligned to color), `K` | the scene camera: `/scene_camera/depth/image_rect_raw`, `/scene_camera/color/camera_info`     |
| `world_T_cam`                     | TF: the scene camera's optical frame in `arm_mount`, at the frame's stamp                     |

The dimensions are tape-measured: opening 30.48 x 19.05 cm (12 x 7.5 in), frame to back wall 30.48
cm, side walls flush with the opening, turntable glass 1.59 cm (5/8 in) above the opening's bottom
edge and 17.46 cm below the ceiling, frame 2.86 cm behind the control panel's face.

## The place: `place_motion.py`

`place_motion.py` keeps Walter Hsieh's `place_container` motion (`plan.py` and `lower.py`, from
WalterHsieh0713/rammp-kitchen-capability-engines `feature/7-place-container`): his arm model and the
impedance lowering with the contact stop and hold. The model's IK uses PyBullet's analytic Jacobian of
the tool frame. It adds the microwave: the obstacle, the side-shift and heading search, the checks on
the arm model, the release, and running the checked plan (`run_place`).

The held tupperware (17 cm across) is planned as an 18 x 18 x 10 cm box, level, its centre
`CONTAINER_REACH` (about 10.2 cm) ahead of the tool frame along the hand's level heading, at the tool's
height. It is used only to place the target (the box's centre over the spot: `closer` back from the
turntable's middle toward the opening, along the oven's axis) and the pre-insert pose (the whole box 3
cm out of the oven's front; it moves with the spot). For the collision check the container is modelled
at true size (`Held`: the body under the brim, the brim and the lid as cylinders, the brim at the tool's
height), twice: level, and sagging 11.3 deg nose-down about the fingers' pads, as it settled in the
MuJoCo twin when held by the brim alone (not measured on the robot). The hand keeps the tilt it has at
the start until the release.

**The slot.** The cavity is 17.5 cm from the glass to the ceiling. As `grab_container` leaves the hand
(10 deg nose-down, fingers stacked), the gripper's hull reaches 7.3 cm above the tool frame; a level
container hangs 5.9 cm under it and a sagging one 8.6 cm. So the tool must be 8.6 to 10.2 cm over the
glass on the line in for both to clear: `above` is 0.09 (the upper finger 1.2 cm under the top of the
mouth, the level container 3.1 cm and the sagging one 0.4 cm over the glass).

1. **Locate** the opening (above). Nothing is checked before it: not the arm's state, the gripper or
   the tool frame.
1. **Dock check**: the located mouth's centre and the oven's inward heading, in `arm_mount`, against
   `dock_depth_m` / `dock_lateral_m` / `dock_yaw_deg` (`dock_zone.py`, the same as `microwave_grab`).
   Outside the zone nothing is planned and the arm holds still while the chair is **lined up live**
   (`dock_guide.py`, `_line_up_dock`: `microwave_grab`'s loop, copied): every new fit updates one
   instruction on the panel ("Move the chair to the right, about 60 cm", rounded to 5 cm above 20 cm;
   "Turn the chair to the left, about 10 deg"; "Hold still, checking"), and once the mouth is inside the
   zone and the chair has stopped, "Ready. Put the container in?" with a Put in button. Stopped is read
   from `/base/odom` (a read-only subscription for the action), also during the final fit; with no
   odometry after two seconds, or a stale reading, it is at least three consecutive fits over six seconds
   that agree. Fit deadlines and how long a fit stays fresh follow the detector's observed period (2 to
   3.5 s a fit on the robot); a frame the detector could not pair with its depth counts as a camera
   fault only after three such windows. With the mouth more than 15 cm to the side the instructions
   come in a fixed order, one per stop of the chair: "Move the chair back" until the mouth is
   `dock_back_up_m` (0.17 m) beyond the zone's far depth, then the turn, then the sideways move, then
   closer, because the open door and the held container cross if the chair goes straight across. The
   place then continues on a fresh fit taken after the press (without a panel: as soon as it is ready),
   and only if that fit is inside the zone and agrees with the one confirmed. A chair that starts
   inside goes straight on. After `dock_line_up_s` (120 s) it refuses, recoverably, with the last
   instruction; `dock_line_up_s: 0` refuses once with the instruction instead of lining up;
   `dock_check: false` only records the dock (`state_dir/last_dock.json`).
1. **Obstacles** (`cavity_model`, default): the shell, glass, back and open door
   are built in the live cavity frame. The door's size is this microwave's
   (`collision_world.DOOR`: 33.3 cm handle to hinge, 25.4 cm tall); no `door.json`
   is read. The shared `microwave_common` package uses PR 146's hollow geometry:
   true-size boxes for local checks and a hollow cuRobo world corrected for its
   padding and oversized gripper spheres. `planner_config` must match the active
   planner and robot YAML. The deprecated `door_sweep_m` adds no virtual obstacles
   in cavity mode. With `cavity_model: false`, the older outside-transit model is retained.
1. **Search**: try the configured stand-off/shift/heading candidates, shortening
   the reach to 25, 20 and 15 cm as needed, as in PR 146. Each candidate is solved
   afresh. The measured starting hand pitch is kept unless `pitch_up_deg` changes
   it. The carrying height band includes the hand hull and both level and sagging
   container extents; a target below it is raised, or refused if it cannot fit.
   cuRobo plans the outside transit with `HOLD_LEVEL`, then local IK solves a
   straight insertion. Every candidate must pass the full route check before motion.
1. **Check**: dense true-size checks cover the arm, gripper and held container
   against the same cavity and door. Both payload envelopes must clear the glass
   during transit/insertion. Only lowering and release allow floor contact; the
   empty straight back-out checks the floor again. Joint-travel, tilt and
   Cartesian endpoint bounds also remain enforced. A dry run saves the plan and
   attempts in `state_dir`, without commanding the robot.
1. **Execute**: send checked samples through `execute_joint_trajectory`. Run the
   side shift, replan cuRobo transit from measured joints, then regenerate straight
   insertion from the measured pre-insert pose. Recheck each regenerated path.
   Lower in joint impedance to the release height (`CONTAINER_BELOW` plus
   `release_above_m` above the glass); contact may stop it early. The contact
   monitor and descent recording stay specific to place. Check the contact hold
   and finger opening range, open part way, check and execute release tilt from
   measured joints, return to position control, and solve/check the empty straight
   back-out from the measured released pose. A refusal keeps the gripper in its
   current state and stops the sequence. Execution timing can differ from the
   nominal dry plan because each phase is planned from feedback.

**Why the gripper opens only to 0.5.** The fingers stand vertically. Fully open they span about 15.5 cm
of the 17.5 cm between the glass and the ceiling: 1.0 cm each side at best. Opened to 0.5 (0.4 rad)
they leave about 2 cm free on each side of the container's wall.

A faulted arm makes the driver reject the approach: the place stops there, nothing moved, and says so;
clear the fault and re-run.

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
   Cartesian paths in `state_dir/plans/take_out_*.json`. A planner failure refuses without a local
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

The UI is offered two one-press actions, each running a whole action with fixed params (details in
[docs/interface.md](docs/interface.md), "Orchestrator interface"):

- `retrieve`, **Grab Tupperware** (on a tap of the tupperware, class `food_container` or `food container`):
  `take_out` from `take_home_joints`, executing;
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
make action CAP=microwave_place ACTION=retrieve
```

For the four-terminal Unreal panel demo, keep the UI bridge and orchestrator
commands. In interactive perception enter `add food_container_1 food_container`, and
replace the counter launch with:

```bash
ros2 launch microwave_place microwave_place.launch.py mock:=true state_dir:="$HOME/.microwave_place"
```

Select **food_container_1 → Grab Tupperware** in Unreal. Mock mode
shows completion without planning or moving the arm; it does not simulate HOME
planning failure. Real retrieval requires the arm driver, cuRobo, wrist camera,
TF and SAM3 stack in addition to these four demo terminals.

The launch file and deployment fragments set `arm.service_call_s` to 30 seconds.
The launch argument `service_call_s` overrides this setting. Cancellation remains
available during the wait.

| Action     | Params            | What it does                                                                                                      |
| ---------- | ----------------- | ----------------------------------------------------------------------------------------------------------------- |
| `place`    | `execute` (false) | Locates the oven, plans and checks the whole place and returns it; with `execute`, runs it                        |
| `take_out` | `execute` (false) | Finds the container grasp point from the wrist camera, plans the take-out and returns it; with `execute`, runs it |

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

All are ROS parameters, with their defaults in `rammp-alternative.yaml`:

| Parameter                                                           | Default                                     | Meaning                                                                                                                                                                                                                           |
| ------------------------------------------------------------------- | ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allow_execute`                                                     | false                                       | true lets `execute` goals move the arm (attended runs only)                                                                                                                                                                       |
| `ui_test_mode`                                                      | false                                       | only the `place_in_microwave` UI route; reports a test-only result without planning or commanding hardware                                                                                                                        |
| `frames`                                                            | 3                                           | locate: this many consecutive detected frames must agree                                                                                                                                                                          |
| `agree_m`, `agree_deg`                                              | 0.01, 2.0                                   | ... within this of their median                                                                                                                                                                                                   |
| `timeout_s`                                                         | 20.0                                        | locate (with the "microwave" frame): give up after this                                                                                                                                                                           |
| `microwave_prompt`                                                  | "microwave"                                 | SAM3's prompt for the oven's outside                                                                                                                                                                                              |
| `depth_topic`, `camera_info_topic`, `detections_topic`              | the scene camera's                          | locate's topics (the 3D detections are not used)                                                                                                                                                                                  |
| `above`                                                             | 0.09                                        | m, the tool over the glass at the end of the line in                                                                                                                                                                              |
| `descent_m`                                                         | 0.20                                        | m, the line down is aimed this far below the target; the contact stop ends it (0: down to 2 cm over the glass)                                                                                                                    |
| `release_above_m`                                                   | 0.01                                        | m, the lowering ends with the container's base (5.9 cm under the tool) this far over the glass and lets go there; the contact stop only ends it early. \< 0: lower until the contact stop (`descent_m`)                           |
| `pitch_up_deg`                                                      | 0.0                                         | deg, the hand pitched this far nose-up before the transit and until the release, so a sagging container clears the glass on the line in; 0: the hand as the grasp left it                                                         |
| `closer`                                                            | 0.035                                       | m, the spot this far back from the turntable's middle toward the opening (the pre-insert pose moves with it)                                                                                                                      |
| `side_shifts_cm`                                                    | 3, -3, 6, -6, 9, -9                         | the hand moved this far level to its left before the transit, tried in order                                                                                                                                                      |
| `heading_offsets_deg`                                               | 0                                           | the hand's headings off the oven's axis (+ = left), tried with each side shift                                                                                                                                                    |
| `insert_out_m`                                                      | 0.03                                        | m, the pre-insert pose's stand-offs: the box this far outside the outer front (- = in the mouth), tried in order, each with every side shift and heading                                                                          |
| `clear_min`                                                         | 0.01                                        | m, every arm and gripper link from the microwave box (side shift, transit); with `cavity_model` every leg, and the held container                                                                                                 |
| `tilt_max_deg`                                                      | 2.0                                         | the hand's tilt vs the start (side shift, transit, line in, line down)                                                                                                                                                            |
| `insert_speed`                                                      | 0.16                                        | m/s, the peak speed of the approach (side shift, transit and line in, with measured-state checks) and the back-out                                                                                                                |
| `lower_speed`                                                       | 0.12                                        | m/s, the lowering where the glass should be (contact tuned at it)                                                                                                                                                                 |
| `vz_stop`, `hold_press`, `settle_s`, `early_stop`                   | -0.01, 0.003, 0.2, 0.03                     | the lowering's contact test and hold                                                                                                                                                                                              |
| `impedance_kq`, `impedance_zeta`, `impedance_torque_limit`          | the driver's `rammp_arm.IMPEDANCE`          | joint impedance for the lowering, the gripper opening and the release tilt                                                                                                                                                        |
| `tip_past_tool`                                                     | 0.05955                                     | Closed fingertips past the tool frame (m): the 2F-85 alone, so the sensor puck (which moves the tool frame) doesn't change it. Was `flange_to_tip` 0.17955 = 0.120 + this, without the puck                                       |
| `door_data_dir`                                                     | `/microwave_data`                           | Shared with the microwave capability; contains its `door.json` record                                                                                                                                                             |
| `use_door_model`                                                    | true                                        | false: the side shift and transit are checked against the scene's microwave box only, without `door.json`                                                                                                                         |
| `cavity_model`                                                      | true                                        | the hollow cavity and the open door from the fit at true size, every leg checked with the held container (`collision_world`, `check_route`); false: the scene's microwave box and `door.json`'s door model, the first motion only |
| `door_open_deg`                                                     | 90.0                                        | `cavity_model`: the door's opening angle (assumed, not observed)                                                                                                                                                                  |
| `door_sweep_m`                                                      | 0.0                                         | Deprecated compatibility setting; cavity mode uses only physical shell and door boxes                                                                                                                                             |
| `microwave_panel_width_m`, `microwave_border_m`, `microwave_wall_m` | 0.127, 0.0254, 0.02                         | `cavity_model`: the oven's shell around the cavity (m): the control panel right of it, the border over and under it, the walls                                                                                                    |
| `dock_check`                                                        | true                                        | refuse outside the dock zone, with how to move the chair; false: recorded only                                                                                                                                                    |
| `dock_line_up_s`                                                    | 120.0                                       | s, the live line-up's time limit; 0: refuse once with how to move the chair                                                                                                                                                       |
| `dock_back_up_m`                                                    | 0.17 (fragment; 0.0 in the node)            | m, the line-up backs the chair up this far beyond the zone's far depth before a sideways move of more than 15 cm; 0: largest miss first                                                                                           |
| `dock_depth_m`, `dock_lateral_m`, `dock_yaw_deg`                    | 0.80 to 0.90, 0.30 to 0.40, -5 to 5         | the dock zone: the located mouth's centre x and y (m, `arm_mount`; + lateral = left of the arm) and the oven's inward heading (deg); the same numbers as `microwave_grab`                                                         |
| `state_dir`                                                         | /config/microwave_place                     | plans and the descent recordings                                                                                                                                                                                                  |
| `take_approach_speed_scale`                                         | `0.3`                                       | take_out: fraction of cuRobo approach speed, finite and in (0, 1\]                                                                                                                                                                |
| `wrist_topics`                                                      | the wrist camera's colour, depth, info      | take_out: the camera the rim is found on                                                                                                                                                                                          |
| `container_prompt`, `rim_prompt`                                    | the container with its blue sleeve; its rim | take_out: SAM3's prompts                                                                                                                                                                                                          |
| `sam3_threshold`                                                    | 0.5                                         | take_out: SAM3's score threshold                                                                                                                                                                                                  |
| `rim_frames`, `rim_mask_iou`, `rim_timeout_s`                       | 3, 0.85, 60.0                               | take_out: consecutive frames whose masks overlap this much, at most this long                                                                                                                                                     |
| `grasp_depth`, `grasp_up`                                           | -0.05, 0.035                                | take_out: the tool frame this far (m) along the heading (- = short of it) and above the rim point                                                                                                                                 |
| `reach_in`                                                          | 0.25                                        | take_out: the pre-grasp pose this far back (m): the line in's length                                                                                                                                                              |
| `grip_open`                                                         | 0.0                                         | take_out: the gripper's opening for the reach in (0 = fully open)                                                                                                                                                                 |
| `impedance_in`, `impedance_speed`                                   | 0.10, 0.08                                  | take_out: the last this far (m) of the line in in joint impedance, at this peak speed (m/s)                                                                                                                                       |
| `take_impedance_kq`, `take_impedance_zeta`                          | 400 x 4, 200 x 3; 0.7                       | take_out: that joint impedance (the driver caps kq at 400)                                                                                                                                                                        |
| `take_lift`                                                         | 0.03                                        | take_out: straight up this far (m) after the close                                                                                                                                                                                |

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

`record_bag` defaults to `true` for place, take-out, dry runs and mock runs. Each
accepted action creates `state_dir/runs/<action>_<UTC timestamp>_<unique id>/bag`
(sqlite3 ROS 2 bag) and a sibling `run.json`. The existing `state_dir` volume keeps
these across container restarts. A successful result includes `bag_path` and
`recording_errors`; failed runs log their bag path before behavior begins.

| Parameter      | Default | Meaning                                                       |
| -------------- | ------- | ------------------------------------------------------------- |
| `record_bag`   | `true`  | Record each action; startup failure refuses before motion     |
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

## Shared grab/place cavity planner

The cavity mode uses `shared/microwave_common`: PR 146's hollow microwave model,
planner padding correction, gripper sphere compensation, straight IK and driver
trajectory timing, extended with PR 137's true-size level and sagging container.
Place solves new inbound paths at the measured hand pitch; it does not reverse a
grab trajectory. It searches the configured reach and shorter 25/20/15 cm reaches.
The carrying height band includes the payload base and upper extent as well as
the hand hull. A too-low insertion is raised within that band or refused.

The driver executes checked joint samples. Transit uses cuRobo `HOLD_LEVEL`;
insertion and empty back-out are straight IK. Execution replans at measured
phase boundaries and checks regenerated descent, contact hold, opening, tilt and
back-out paths. The lowering/open/tilt contact sequence remains place-specific.
Floor boxes are excluded only for these contact/release motions, not for the
carrying insertion. The active planner YAML and robot YAML must be available at
`planner_config` (default `/config/robot/curobo/planner.yaml`).

Carrying, the hand is closed, so cuRobo's open-finger spheres overreach it by about
5 cm below and 6 cm above; the compensated floor and ceiling move by that much
(`cavity_boxes` keeps every slab solid for it). cuRobo can't carry the container,
so the transit's world also gets `carry_keepout` boxes around the microwave's
outside: over the top by how far the container hangs below the tool, and 10 cm
beside the side walls, reaching 15 cm in front of the opening's face. Without
them cuRobo swung the container over the control panel's corner in the twin.
A fourth keep-out, `carry_door`, grows the open door for the transit (4 cm each face, 10 cm past
its free edge toward the chair, taller by the container's hang). Every carrying leg is still checked with the
container at true size.

The true-size checks include the wrist camera (OAK-D) as a box on the gripper's base link: cuRobo's spheres
carry it, the driver's URDF has no collision geometry for it. With the tool at the carrying height the camera
rides above the opening, in front of the face, so `closer` defaults to 0.035 m (the reach-in stops with the
camera 1 cm off the face), and the release tilt is the largest of 10, 7, 5 or 3 deg whose tilt and back-out
clear it (chosen at planning, the same one run on the arm; 5 deg in every twin park on 2026-12-10).

This refactor is not hardware validation. The carrying motion inside the cavity
must pass an attended arm run before either capability is considered validated.

Placement docking now matches PR 146's validated Gen 1.5 grab settings: opening
0.85–0.95 m ahead, 0.05–0.30 m right, yaw within ±5°, with docking checks enabled
and a one-shot check (`dock_line_up_s: 0.0`, `dock_back_up_m: 0.17`).

`pre_insert_back_m` (default `0.15` m) moves every pre-insert candidate farther
out along its insertion heading, including shorter stand-off candidates. The
final placement target and hand orientation stay fixed; the straight insertion
length grows by the same amount.

Transit joint travel is logged but has no capability-level total-travel cutoff.
Physical joint-angle limits, trajectory validation and collision checks remain active.
