# microwave_grab

Independent copy of `microwave_place` for developing microwave container retrieval.
The original package is unchanged. This first copy retains the placement code,
shared motion helpers and full test suite so that behavior is preserved while
retrieval is developed separately. It has no dependency on the `microwave_place`
Python package.

The ROS package, node and engine id are `microwave_grab`. Its topics use
`/microwave_grab/` and its default state directory is `/config/microwave_grab`.
The UI action `pick_from_microwave` (Pick From Microwave) executes `take_out`; direct `take_out`
goals support dry runs. The placement action remains available only through direct goals, with no placement UI button.

```bash
colcon build --packages-up-to microwave_grab
ros2 launch microwave_grab microwave_grab.launch.py use_orchestrator:=false mock:=true
make build CAP=microwave_grab
make smoke CAP=microwave_grab
make action CAP=microwave_grab ACTION=pick_from_microwave
make action CAP=microwave_grab ACTION=take_out PARAMS='{"execute": false}'
```

The copied implementation and configuration are documented below.

## Gen 1.5 retrieval configuration (2026-12-08)

The real and mock fragments now carry the settings used in attended retrieval tests:
YOLO brim segmentation through TensorRT, a 60 mm grasp height over the fitted glass,
a -21 mm cavity-height correction, and position-only insertion. The grasp target is
25 mm short of the detected brim front (`cavity_grasp_depth: -0.025`), 10 mm shallower
than the earlier -15 mm setting.

The wrist viewing pose is fixed to the tested Gen 1.5 configuration; `take_home_dock_m`
is unset. Cavity detection and the grasp plan remain live on each run. Docking is a
one-shot check with the opening 0.85-0.95 m ahead, 0.05-0.30 m right, and within 5 degrees
of square. The cavity-fit timeout is 45 s. See [interface.md](docs/interface.md#validated-gen-15-test-settings)
for the settings and hardware results.

These are capability-fragment defaults, not an update to `rammp-deployments`. The real
fragment keeps `allow_execute: false`; attended tests must explicitly enable it and
send an executing goal. The hardware tests ran standalone. A native launch without
these fragment parameters still uses the node's own defaults.

## Docking for microwave take-out

With the cavity model and dock check enabled, take-out checks the scene-camera
fit before asking the arm to move or sending obstacles to the planner. A chair
already inside the zone on the first steady fit proceeds directly.

**On the touchscreen (Pick From Microwave), outside the zone, the floor box
shows where to park** (`dock_line_up.py`, `ui_line_up`, on by default). It is
ramms_ui_tools' floor box, as the microwave opener's line-up and the manual
pick's back-up use: the scene camera with a yellow box on the floor where the
chair should stand, a map from above, and the moves in words. The opening is
fixed in odom from a one-frame first fit (the box shows about 3 s after the
press, not after a 3-frame fit); after that only the chair's odometry moves
the chair against the box, so the picture follows the driving without waiting
for SAM3. The words steer the opening to the capability's own target, 0.955 m
ahead and 10 cm right of arm_mount, square (`dock_zone.TARGET`), but parked
means anywhere in the zone the take-out planned from in the twin
(`dock_zone.ZONE`: 0.925–1.0 m ahead, 5–25 cm right, ±5°; ParkModel's
region, as the fridge open's), and the box drawn covers that zone. Parked, the
panel offers **Take out**. While the box is up, a one-frame scene fit is taken
in the background each time the chair stops somewhere new
(`dock_line_up.Prefetch`), so a press goes on at once with the fit taken where
the chair now is; only if the chair moved since does it take one frame then
(about 3 s). The take-out goes on if that fit is inside the zone; otherwise the
box is fixed again from it and the guide goes on. On 12-11 the press waited for
a 3-frame fit (10 s) and was refused for odometry jitter, twice. Not parked,
the same button reads **Take out anyway**, as the other guides' "Open anyway":
a press goes on from the fit wherever the chair is, and the take-out's own
planning and clearance checks refuse before moving if it can't be done from
there. The check after a press runs under the Stop watcher, so Stop works
there too (on 12-11 a Stop then was lost). It gives up after `line_up_timeout_s` (300 s) with nothing moved.

**The joystick drives while it shows.** The engine declares the base and asks
for its manual mode (`self.base.request_mode("manual")`) before the box shows,
also before the manual pick's back-up: the orchestrator puts the base in IDLE
after every action, so a retry after a refusal would otherwise find the chair
unable to drive. Nothing in this engine drives the base.

Without the floor box (no UI session, `ui_line_up: false`, or no odom TF), the
older text guide runs for `dock_line_up_s`: the panel updates its instruction
while you drive, for example “Move the chair to the right, about 50 cm.”, then
asks “Ready. Take out the container?” Live line-up reads `/base/odom` to
confirm the chair has stopped, including during the final fit. If odometry is
missing or stale, the guide checks at least three consecutive camera fits over
at least six seconds for motion.

For a lateral miss over 15 cm, the deployment guide asks the operator to
back up 17 cm beyond the far depth bound before turning or moving sideways.
Stop after each instruction so the guide can use a fresh fit. Set
`dock_back_up_m` to zero to disable the retreat instruction.

A standalone goal logs the same instructions and proceeds automatically after
the dock is inside and steady, followed by a fresh fit, for `dock_line_up_s`
(node default 20 s). Set `dock_line_up_s` to `0.0` for a recoverable one-shot
refusal there, or set `dock_check` to `false` to record the pose and advice and
continue. The deployment fragments supply the three bounds. Set them as double
arrays for a standalone real run.

The capability records the pose, signed margins and guidance in the log,
`last_dock.json` (with `debug_files`) and the run record (with `record_bag`). A planner refusal inside the zone says
“The chair is in the zone; the planner refused” and includes the cause.

## Copied capability reference

Put the tupperware the gripper is already holding (after `grab_container`) into the open microwave
(`place`), and take it out again (`take_out`).

- `microwave_grab/microwave_detection.py`: where the microwave is and where the container goes, from the
  **scene camera** (not the wrist camera: the held container blocks its view).
- `microwave_grab/place_motion.py`: planning, checking and running the arm: Walter Hsieh's
  `place_container` motion (arm model, impedance lowering), with the transit, the straight lines and the
  release the microwave needs.
- `microwave_grab/rim_detection.py`: `take_out`: where the container's rim is, from the **wrist camera**
  (`grab_container`'s SAM3 rim detection).
- `microwave_grab/take_out.py`: `take_out`: planning and running the arm.
- `microwave_grab/microwave_grab_node.py`: the `CapabilityEngine` action server: parameters, the actions, the plan and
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
1. **Depth checks the fit.** The camera must be in front of the opening; at least 90% of what is
   seen through it (the mask 1.5 cm in from its edge, at least 50 depth points) must lie between 1 cm
   and the oven's depth plus 3 cm behind the fitted plane; and when the frame around the opening has
   at least 50 depth points (a ring just outside the mask, leaving out points more than 5 cm in front
   of the plane, such as the arm), their median must be within 1.5 cm of the plane.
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
`frames` consecutive detected frames of which most lie within `agree_m` of their median point and
`agree_deg` of their median heading. The others are dropped as outliers, and it uses the fit of the
remaining frame nearest the median heading. During the live line-up, where the chair may be moving, every
frame must agree. None within `timeout_s`: it raises `NotLocated` with the reasons.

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
cm out of the oven's front; it moves with the spot); it is not collision-checked. The hand keeps the
tilt it has at the start until the release.

1. **Locate** the opening (above). Nothing is checked before it: not the arm's state, the gripper or
   the tool frame.
1. **Obstacle**: the microwave's body as one box, aligned with the oven, from the "microwave" mask's
   depth: from its outer front (the control panel's face) back, spanning the 2nd to 98th percentile of
   the mask's depth points at or behind that front and near the located opening (within 50 cm across
   its middle, 70 cm behind its plane, 15 cm below and 50 cm above its bottom edge; at least 200
   points). The open door, in front of the front, is not in the box. cuRobo receives the same box through
   `set_obstacles`. Only the side shift and cuRobo's transit to the
   pre-insert pose are checked against it; from the line in on, nothing is collision-checked.
1. **Search**: each of `side_shifts_cm` in turn (3, -3, 6, -6, 9, -9 cm), each with every offset of
   `heading_offsets_deg` (default only 0). The side shift moves the hand straight and level to its
   left (- = right), orientation kept. The hand's heading is the oven's axis turned by the offset (+ to
   the left). The target puts the box's centre over the spot, the tool `above` over the glass; the
   pre-insert pose is back along the heading until the whole box is 3 cm outside the outer front. The
   first shift and heading that pass every stage win: the side shift (`clear_min` from the box, tilt),
   IK at the target and at the pre-insert pose, the straight line in, cuRobo's level transit
   (`plan_to_pose`, `HOLD_LEVEL`) from the shifted pose to the pre-insert pose (refused if it swings
   any joint more than 120 deg in total: cuRobo's pose goal can end in another arm posture), and the
   check below. Every attempt is logged and returned with the stage and reason it failed.
1. **Check** (on the arm model; joint steps of at most 1 deg on the transit and 0.5 deg on the lines,
   the short way round): the side shift and the transit keep every arm and gripper link at least
   `clear_min` from the microwave box (clearance is computed at the first and last sample and wherever
   the joint motion since the last computed one could have moved some point more than that clearance's
   margin over `clear_min`, from each joint's radius; the samples skipped are clear by that bound); the
   tilt stays within `tilt_max_deg` of the start on the side shift, the transit, the line in and the
   line down; cuRobo's end is on the pre-insert pose and the line in stays on its line and ends on the
   target (1 cm, 2 deg); the line down must reach 1 cm below where the box's bottom meets the glass.
   From where the box's bottom meets the glass on the line down (where the model has the lowering
   stop), the release is planned: the hand pitched `RELEASE_TILT_DEG` (10 deg) nose-down about the
   tool frame, and from there the level line back out along the heading to above the pre-insert pose's
   x, y at that height, the hand's orientation kept (only that it stays on its line is checked); none
   of it is collision-checked. A **dry run** stops here and returns the plan (target, pre-insert, side
   shift, heading, the transit's clearance, tilt, joint changes and travel, the approach's duration,
   the line down, attempts); with `debug_files` it is written to `state_dir/plans/` and `state_dir/last_plan.json`.
1. **Execute** (only with `execute`): the arm must be ready to command (`not_ready()`) and within 1 deg
   of the plan's start. The side shift, cuRobo's transit and the line in run as planned and checked in
   **one** position-control motion (`approach_knots`), with no stop or check between them. It is timed
   by `pose_lengths`: each segment counts as the tool's travel, the hand's turn x `ROT_LENGTH`, or the
   largest joint change x `ROT_LENGTH` (0.25 m per rad), whichever is longest, so at the default
   `insert_speed` peak nothing turns faster than about 37 deg/s. Only its end is checked: within 1 cm /
   2 deg of the target. The line down is the checked one when the arm is within `REUSE_TOL_DEG` (0.3
   deg) of it, otherwise planned again from where the arm is (its tilt checked). Then Walter's
   lowering: settle in joint impedance for `settle_s`, down until the glass stops it (the lower finger
   touches about 1.3 cm before the box does), hold `hold_press` below the contact. The descent passes
   where the glass should be at about `lower_speed`, and contact counts only while the commanded speed
   is at least 0.75 x the smaller of `lower_speed` and the descent's own peak speed; the descent is
   recorded to `state_dir/descents/` (with `debug_files`). Then the release: the gripper opened to `RELEASE_OPEN` (0.5) in
   place, still in impedance; the hand pitched `RELEASE_TILT_DEG` nose-down about the tool frame in
   impedance (planned from the measured joints, at `TILT_SPEED_SCALE` of the arm's joint speed) so the
   container slides off the fingers; a stop; out of impedance; and, in position control, the level line
   back out with the hand kept tilted, to above the pre-insert pose's x, y at that height, outside the
   opening (its end checked within 1 cm).

**Why the gripper opens only to 0.5.** The fingers stand vertically. Fully open they span about 15.5 cm
of the 17.5 cm between the glass and the ceiling: 1.0 cm each side at best. Opened to 0.5 (0.4 rad)
they leave about 2 cm free on each side of the container's wall.

A faulted arm makes the driver reject the approach: the place stops there, nothing moved, and says so;
clear the fault and re-run.

## The take-out: `rim_detection.py`, `take_out.py`

`take_out` starts from the take-out start pose: the arm in front of the open oven, the hand pointing into
it, the wrist camera looking at the tupperware from about 0.4-0.5 m, the gripper open. It uses neither the
scene camera nor a model of the oven: the grasp comes from the detected mask and filtered wrist depth, the line in
from the hand's own heading.

1. **Detect** (`rim_detection.detect_container`; the filename is historical) with grab_container's
   fine-tuned brim YOLO segmentation, always: `container_detector` is ignored (a deployment's `sam3` logs a
   warning at start-up). SAM3 found no container on the wrist view on 12-10, and its whole-container mask gives no
   brim height. YOLO runs on upright RGB-D pairs and selects the highest-scoring brim above
   the 0.50 cutoff. `rim_frames` (3), `rim_mask_iou` (0.85) and `rim_timeout_s` (20 s) apply; 25 frames in a row
   without a brim end the look sooner, and a brim height that disagrees drops the oldest frames of the streak, not
   all of them. YOLO needs the GPU (`runtime: nvidia`): 0.13 s per frame on the Orin's GPU, 3.2 s on its CPU
   (12-10). The node logs the device and the time per frame when it warms the model at start-up, and warns on the CPU.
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
1. **Plan** (`plan_take_out`). cuRobo plans against the robot scene and the microwave boxes on microwave take-out. It plans from the measured start joints to the pre-grasp pose, including the hand's turn, with
   orientation free in transit. The approach can curve; only its endpoint must match the pre-grasp.
   From its endpoint, local IK plans the straight insertion and lift. cuRobo then preplans
   the exit from that nominal lifted configuration before any motion is allowed.
   A **dry run** stops here and saves the cuRobo samples, timing and velocities alongside those
   Cartesian paths in `state_dir/plans/take_out_*.json` (with `debug_files`). A planner failure refuses without a local
   IK fallback.
1. **Execute**. Send the gripper to `grip_open` and, while it opens, execute the exact cuRobo
   trajectory through the driver's `execute_joint_trajectory` in position control, at
   `take_approach_speed_scale` (default 0.3 of planned speed; this deployment sets 0.6), and stop at
   pre-grasp. The opening is measured there, and the line in, lift and withdrawal are checked again at
   it before anything enters the oven. The gripper opens before the approach instead when the approach
   does not clear with the fingers at their widest on the way. When the arm stops within 0.1 deg of the
   approach plan's last joints, the Cartesian paths planned and checked from them run as they are.
   Otherwise the measured pre-grasp position and full orientation are checked (1 cm / 2 deg) and the
   paths are rebuilt from the measured joints. The
   insertion up to `impedance_in` short of grasp uses the existing local IK and position control,
   timed at `insert_speed`; the arm then does the rest of the line in in joint impedance
   (`take_impedance_kq`, `take_impedance_zeta`, `impedance_torque_limit`) at `impedance_speed` peak:
   that goal switches the mode, with no hold before it.
   It must end within 3 cm of the target. Impedance is switched off (`exit_impedance`: the position
   setpoint on the measured joints, so nothing jumps) before the gripper closes, whatever happened.
   If the driver does not take that position goal the take-out stops there with the gripper open.
   Then, in position control: the gripper closes with `grab_container`'s force and is checked (the
   fingers stopped, closed past 0.6, not to 1.0 = on nothing; otherwise it stops in the oven without
   lifting), and the hand goes straight up `take_lift`. The exit is replanned with cuRobo
   from the measured lifted joints, then executed with its original samples and timing.

Compliance is used only where the open fingers go over the brim; everything carrying the container is
stiff (the place's soft gains let the arm sag ~5 cm under it). The library runs one trajectory goal at a
time, so the switch into impedance is a short stop. The cuRobo approach and exit are
collision-checked against the planner's robot scene. Microwave take-out adds shell and door boxes and checks local paths as described below.

The wrist camera's stereo returns nothing nearer than about 0.22 m. Start with a clear
view of the container and enough locally consistent depth samples inside its mask.

## Actions

The UI is offered one action, running the whole grab with fixed params (details in
[docs/interface.md](docs/interface.md), "Orchestrator interface"):

- `pick_from_microwave`, **Pick From Microwave** (on a tap of the microwave, class `microwave`):
  `take_out` from `take_home_joints`, executing.

A microwave or fridge tap offers nothing from this capability. `take_out` with `"site": "fridge"` (the fridge's viewing pose,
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
make action CAP=microwave_grab ACTION=pick_from_microwave
```

For the four-terminal Unreal panel demo, keep the UI bridge and orchestrator
commands. In interactive perception enter `add microwave_1 microwave`, and
replace the counter launch with:

```bash
ros2 launch microwave_grab microwave_grab.launch.py mock:=true state_dir:="$HOME/.microwave_grab"
```

Select **microwave_1 → Pick From Microwave** in Unreal. Mock mode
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
# natively (colcon), or in the image with `make run CAP=microwave_grab STANDALONE=1`
ros2 launch microwave_grab microwave_grab.launch.py use_orchestrator:=false
make action CAP=microwave_grab ACTION=place                          # dry run
```

On the arm, attended, someone on the e-stop:

```bash
ros2 launch microwave_grab microwave_grab.launch.py use_orchestrator:=false allow_execute:=true \
  state_dir:=$HOME/.microwave_grab
make action CAP=microwave_grab ACTION=place PARAMS='{"execute": true}'
make action CAP=microwave_grab ACTION=take_out PARAMS='{"execute": true}'   # from the take-out start pose
```

## Parameters

All are ROS parameters, with their defaults in `rammp-alternative.yaml`:

| Parameter                                                  | Default                                      | Meaning                                                                                                                                                                            |
| ---------------------------------------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allow_execute`                                            | false                                        | true lets `execute` goals move the arm (attended runs only)                                                                                                                        |
| `dock_check`                                               | `true`                                       | Refuse take-out outside the zone. Disable to record guidance and continue.                                                                                                         |
| `ui_line_up`                                               | `true`                                       | Outside the zone, the touchscreen's floor box shows where to park while the joystick drives (base: manual).                                                                        |
| `line_up_timeout_s`                                        | `300.0`                                      | The floor box gives up after this long (s), nothing moved.                                                                                                                         |
| `dock_line_up_s`                                           | `20.0`                                       | The text guide's time budget (s), without the floor box. Zero: a one-shot refusal there.                                                                                           |
| `dock_back_up_m`                                           | `0.17` (fragment)                            | Extra depth beyond the far bound before moving sideways if over 15 cm out. Zero disables.                                                                                          |
| `dock_depth_m`                                             | ignored (warned if set)                      | The dock zone is built in: `dock_zone.ZONE`, opening centre ahead of arm_mount.                                                                                                    |
| `dock_lateral_m`                                           | ignored (warned if set)                      | The dock zone is built in: `dock_zone.ZONE`, opening centre left of arm_mount.                                                                                                     |
| `dock_yaw_deg`                                             | ignored (warned if set)                      | The dock zone is built in: `dock_zone.ZONE`, inward heading in arm_mount.                                                                                                          |
| `frames`                                                   | 3                                            | locate: most of this many consecutive detected frames must agree                                                                                                                   |
| `agree_m`, `agree_deg`                                     | 0.01, 2.0                                    | ... within this of their median                                                                                                                                                    |
| `timeout_s`                                                | 20.0                                         | locate (with the "microwave" frame): give up after this                                                                                                                            |
| `microwave_prompt`                                         | "microwave"                                  | SAM3's prompt for the oven's outside                                                                                                                                               |
| `depth_topic`, `camera_info_topic`, `detections_topic`     | the scene camera's                           | locate's topics (the 3D detections are not used)                                                                                                                                   |
| `above`                                                    | 0.055                                        | m, the tool over the glass at the end of the line in                                                                                                                               |
| `closer`                                                   | 0.02                                         | m, the spot this far back from the turntable's middle toward the opening (the pre-insert pose moves with it)                                                                       |
| `side_shifts_cm`                                           | 3, -3, 6, -6, 9, -9                          | the hand moved this far level to its left before the transit, tried in order                                                                                                       |
| `heading_offsets_deg`                                      | 0                                            | the hand's headings off the oven's axis (+ = left), tried with each side shift                                                                                                     |
| `clear_min`                                                | 0.01                                         | m, every arm and gripper link from the microwave box (side shift, transit)                                                                                                         |
| `tilt_max_deg`                                             | 2.0                                          | the hand's tilt vs the start (side shift, transit, line in, line down)                                                                                                             |
| `insert_speed`                                             | 0.16                                         | m/s, the peak speed of the approach (side shift + transit + line in, one motion) and the back-out                                                                                  |
| `lower_speed`                                              | 0.12                                         | m/s, the lowering where the glass should be (contact tuned at it)                                                                                                                  |
| `vz_stop`, `hold_press`, `settle_s`, `early_stop`          | -0.01, 0.003, 0.2, 0.03                      | the lowering's contact test and hold                                                                                                                                               |
| `impedance_kq`, `impedance_zeta`, `impedance_torque_limit` | the driver's `rammp_arm.IMPEDANCE`           | joint impedance for the lowering, the gripper opening and the release tilt                                                                                                         |
| `flange_to_tip`                                            | 0.17955                                      | flange face to the closed fingertips (m)                                                                                                                                           |
| `state_dir`                                                | /config/microwave_grab                       | plans, the descent recordings and each action's run record (`runs/`, Per-run recording)                                                                                            |
| `debug_files`                                              | false                                        | true: the diagnostic files (`plans/`, `last_*.json`, `descents/`); false: only those an action reads back                                                                          |
| `take_approach_speed_scale`                                | `0.3`                                        | take_out: fraction of cuRobo approach speed, finite and in (0, 1\]                                                                                                                 |
| `wrist_topics`                                             | the wrist camera's colour, depth, info       | take_out: the camera the rim is found on                                                                                                                                           |
| `container_detector`, `brim_model_path`                    | `brim_yolo`, empty                           | ignored: the take-out always uses the brim model (it measures the brim's height); optional path to its weights                                                                     |
| `brim_engine_dir`                                          | `/config/microwave_grab/engines`             | `brim_yolo` runs the TensorRT engine built from the weights into this directory (see below), else the weights on torch; empty: torch                                               |
| `container_prompt`                                         | food container together with its blue sleeve | take_out: SAM3 prompt                                                                                                                                                              |
| `sam3_threshold`                                           | 0.5                                          | take_out: SAM3's score threshold                                                                                                                                                   |
| `rim_frames`, `rim_mask_iou`, `rim_timeout_s`              | 3, 0.85, 20.0                                | take_out: consecutive frames whose masks overlap this much, at most this long; 25 frames in a row without a brim end it sooner                                                     |
| `grasp_depth`, `grasp_up`                                  | -0.05, 0.035                                 | take_out: the tool frame this far (m) along the heading (- = short of it) and above the rim point                                                                                  |
| `reach_in`                                                 | 0.25                                         | take_out: the pre-grasp pose this far back (m): the line in's length                                                                                                               |
| `grip_open`                                                | 0.0                                          | take_out: the gripper's opening for the reach in (0 = fully open)                                                                                                                  |
| `impedance_in`, `impedance_speed`                          | 0.10, 0.08                                   | take_out: the last this far (m) of the line in in joint impedance, at this peak speed (m/s); `impedance_in` 0: one line all the way to the grasp in position control, no impedance |
| `take_impedance_kq`, `take_impedance_zeta`                 | 400 x 7; 0.7                                 | take_out: that joint impedance (the driver caps kq at 400)                                                                                                                         |
| `take_lift`                                                | 0.03                                         | take_out: straight up this far (m) after the close                                                                                                                                 |
| `take_lift_speed`                                          | 0.05                                         | take_out: that raise's peak speed (m/s); its nose-up turn is timed with it                                                                                                         |

## Brim detector TensorRT engine

`brim_yolo` runs a TensorRT FP16 engine of the brim weights when one is in `brim_engine_dir`, and the weights
on torch when there is none (the log says which). An engine is specific to the machine's GPU and the TensorRT
version, so it is not in the image: build it once per robot, with the node's container running and
`brim_engine_dir` on a mounted directory (the default is under `state_dir`):

```bash
docker exec <container> bash -c 'source /module_ws/install/setup.bash && ros2 run microwave_grab build_brim_engine'
```

It takes about 6 minutes on an AGX Orin and loads the GPU while it runs, so do it ahead of a session, not during
one. The file name carries the weights' hash and the TensorRT and Ultralytics versions: after new weights or a
new image the node runs on torch again until the engine is rebuilt. The container needs the NVIDIA runtime for
either path; without it the weights run on the CPU (seconds per frame on the robot).

With `brim_yolo` the node loads the model and runs one image through it when it starts (not in mock), and logs
`brim YOLO: loaded, and one image through it, in N s`: about 40 s on an AGX Orin, which the first take-out after
a start otherwise spends waiting at the view. A take-out that starts meanwhile waits for it.

## Wrist detection debug view

In Foxglove, add an Image panel on `/microwave_grab/sam3_overlay` during a planning-only
`take_out` goal (`execute: false`, `allow_execute: false`). Cyan shows the container or brim mask;
yellow dots mark its 50 nearest locally consistent depth samples. The banner shows the score and sample count.
The image preserves the source color header. The topic stays advertised while idle, retaining
the latest image with transient-local durability. In Foxglove use automatic or transient-local
durability to receive the retained image after detection finishes.

The take-out grasp target is 5 cm deeper along the approach heading than before
(`grasp_depth: 0.0`). `reach_in: 0.30` keeps the pre-grasp pose unchanged and
extends the straight insertion by 5 cm (30 cm total); the last 10 cm remains in impedance.

Depth filtering uses masked 5x5 neighborhoods: require at least five valid neighbors and
reject samples farther from the local median than max(1 cm, 3 x 1.4826 x MAD).
Then average the nearest 50 surviving samples per frame, refusing fewer than 50.
The existing three-frame pairwise mask-IoU agreement and frame-point averaging remain unchanged.
The overlay displays exactly the filtered samples used by the estimator.

## The grasp on the UI

A Pick From Microwave press shows the wrist camera on the UI's overlay from the look
at the view pose until the take-out ends (`grasp_view.py`, `grasp_view: true`).
It draws the container's outline (the measured brim points, `brim_yolo` only),
then the planned grasp: the 2F-85 at the grasp pose with its fingertips at the
reach in's opening, a crosshair on the grasp point and an arrow along the line
in. Each frame is projected with the wrist camera's pose at its stamp and turned
upright as the hand rolls; from the lift on only the title shows. Read-only:
nothing it draws changes the detection, the plan or a command.

## Fitted-cavity grasp and lift

For take-out with the fitted cavity, the tool goes to the brim's height the
wrist camera measures (`cavity_brim_source: measured`, `brim_yolo` only): the
median arm_mount height of every brim-mask pixel that passes the depth check
(`rim_detection.brim_height`, as grab_container's ring fit takes it), each frame
of the agreeing streak within 1 cm of their median, plus `cavity_brim_offset_m`.
On the 12-06 wrist frames (7 take-outs, 0.73 m away) the brim mask had depth on
about 85% of its pixels and a frame's height varied by under 1 mm. Without a
measurement (SAM3, too little depth) or with `cavity_brim_source: model`, the
tool goes to `cavity_brim_height_m` above the fitted glass, as before. Either
height must be within `cavity_brim_tol` of that model height. Before that,
the cavity model is moved to the glass the wrist camera measures round the
container (`rim_detection.glass_height`: the lowest dense layer of depth within
one brim width of the brim mask, 3 cm or more under the brim), superseding
`cavity_height_offset_m`; more than `cavity_glass_tol` (5 cm) from the scene
fit is refused. On 12-11 the wrist put the glass 1.6 cm above the robot's
offset fit (0.2344 m against 0.2184 m) and the brim 8.5 cm above the glass, so
the model's brim was 4.1 cm off and the take-out refused; anchored, the brim is
2.5 cm off and the grasp is accepted (`data` replay of that run). A brim just
outside the band where the hand fits puts the tool at the band's edge when the
brim still sits 1 cm inside the fingertips there (`tool_minus_brim_m`). The wrist point
provides the horizontal grasp location. The
`cavity_pitch_deg` parameter sets nose-down insertion pitch. After close,
`cavity_lift_pitch_deg` sets the relative nose-up turn during the rise. A lift
that misses the clearance check is tried 5 mm lower each time, down to 1 cm
(`take_out._checked_lift`): with 12-11's 8.5 cm brim the 2.4 cm lift brought a
finger 4.95 mm from the ceiling. The
lift is planned again from the measured joints where the reach in stopped,
and checked against the cavity, while the fingers close (with them at the
reach in's opening and closed); if the close moved the arm more than 0.1 deg,
or that plan was refused, it is planned again after the close. The deployment fragments use 16°
nose-down for insertion, a 64 mm target height and a 22° nose-up lift
rotation.

## Take-out starting home

`take_home_joints` stores seven joint angles in radians in arm_joint_1..7 order.
The deployment fragments set this wrist view at the reference dock (0.85 m,
+0.35 m, 0°). The near brim of a centred holder is about 0.74 m along the
calibrated wrist camera's optical axis there.

When `take_home_dock_m` is set and a live cavity fit is available, take-out
uses the fitted mouth's horizontal offset from the reference dock to translate
the view in arm_mount. The camera keeps its reference height and orientation.
The reference joints are used for offsets over 15 cm or when the translated
goal fails local IK, the joint-limit margin, or the true-size cavity and door
clearance check.

Executing take-out uses cuRobo to reach the selected configuration before wrist
detection when the arm is more than 1° per joint from it. The move uses
`take_approach_speed_scale` and the configured planner collision world and
leaves the gripper position unchanged. A dry run refuses off-home because
it needs the wrist observation from the viewing configuration. The
`allow_execute` and goal `execute` gates apply to the home move.

## Back out after a refused lift

`release_and_back_out` is a direct action for an operator when a fitted-cavity
take-out stops with the hand still inside. Keep the chair, door and oven where
they were at the take-out. If the hand is holding the container, confirm that
the glass supports it. An interrupted insertion with the hand open uses the
same checked reverse line with its measured aperture. It requires the driver
to accept a position hold at the current joints before starting the return. The check uses that
run's recorded obstacle geometry and insertion path. Run the action with
`execute: false` to inspect the reverse route and modeled clearances. With
`execute: true` and `allow_execute` enabled, it checks the opening sweep,
makes a checked small opening to free the brim, waits for the arm to settle,
and measures the joints again. From there it checks opening to the recorded
insertion aperture and the reverse route. It re-plans from the measured
open-hand pose before driving to the saved pre-grasp. The stopped state is
held for the lifetime of the node and is consumed when recovery starts opening
the hand or driving the reverse route. For a closed grasp, the dry route uses
the recorded pre-close joints to predict the unloaded pose.

## Per-run recording

`record_bag` defaults to `false` (both fragments too: no recording on the robot's disk in a demo). With `true`, for place, take-out, dry runs and mock runs, each
accepted action (each press of the UI's Pick From Microwave too) creates
`state_dir/runs/<action>_<UTC timestamp>_<unique id>/`. The existing `state_dir` volume
keeps it across container restarts. A successful result includes `bag_path` and
`recording_errors`; failed runs log their bag path before behavior begins.

| Path       | Contents                                                                                                                                                               |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bag/`     | sqlite3 ROS 2 bag (below)                                                                                                                                              |
| `run.json` | params, the node's config, status (succeeded, failed, cancelled), result or error and traceback, message counts, bag size, SAM3 frames caught, files, recording errors |
| `inputs/`  | copied at the start: `door.json` (take-out) and the planner config's directory (`planner.yaml`, `robot.yaml`, layers, `world.yaml`)                                    |
| `files/`   | numbered in save order: every state file the run saved (plans, `last_clearance*.json`, ...) and its detections, JSON with large arrays in a sibling `.npz`             |

`files/` holds, for a take-out: `cavity_locate` (the scene camera's cavity fit and the
frame it used: depth in metres, SAM3's mask, K, camera pose), `last_microwave_scene`
(the true-size boxes sent to the planner), `container` (the wrist
detection: point, per-frame points and depths, mask IoU, rejections, the measured brim
height and its outline, and every agreeing frame's mask, depth in metres and camera pose
with the wrist K, so the height can be recomputed offline), `cavity_grasp` (the
grasp-height record also logged as "cavity grasp: ...", with `brim_source`),
`last_cavity_obstacles` (the compensated cavity that replaces them in the planner),
`grasp` (the grasp pose, pre-grasp and fingertip opening the UI's grasp view draws, to
re-draw it on the bag's wrist frames), then the plan and
clearance records as `_save` writes them. A refusal keeps everything saved up to it.

| Parameter      | Default | Meaning                                                                  |
| -------------- | ------- | ------------------------------------------------------------------------ |
| `record_bag`   | `false` | Record each action; startup failure refuses before motion                |
| `bag_frame_hz` | `1.0`   | Maximum synchronized camera sets per second, per camera                  |
| `bag_state_hz` | `25.0`  | Maximum joint, tool, gripper and gripper-command messages per second     |
| `bag_max_mb`   | `500.0` | Camera sets and overlays stop at this bag size; state, TF and logs don't |

Take-out records the wrist camera (color, calibration, aligned depth, timestamps within
50 ms) and the scene camera (SAM3's color topic, calibration, depth: the cavity fit's
input) at `bag_frame_hz` each, every SAM3 overlay, and for each overlay the wrist set
SAM3 segmented (the overlay carries its frame's stamp; kept in a ~2 s buffer). Place
records the scene camera. Images keep their original header timestamps and encodings,
raw depth units included. SAM3 itself is a service, so its requests and responses are
not in the bag: the cavity's mask is in `files/`, the container's as the overlay.

The bag also subscribes to `/joint_states`, `/ee_state`, `/gripper_state`,
`/setpoint/gripper` (all at `bag_state_hz`), `/tf` (up to 10 Hz per transform group),
`/tf_static`, `/arm/robot_description`, `/control_status`, `/stream_status`, the goal
status of `/execute_joint_trajectory`, `/go_to_joint_config` and `/go_to_joint_configs`,
`/microwave_grab/status` (the run's phases), `/diagnostics` (1 Hz; errors unthrottled),
and `/rosout` (this node's logs and all nodes' warnings/errors, unthrottled). Missing
publishers produce empty topics, without blocking the run. Static-topic QoS is stored
for replay. Recorder subscriptions belong to the action and do not remain active while
idle.

Size: 640x400 color plus depth is ~1.3 MB a set, so ~2.6 MB/s with both cameras at
1 Hz; a 60-90 s take-out comes to ~160-250 MB (measured 5.4 MB/s in a live DDS test
with an overlay every 0.7 s, far more than a real detection makes), capped by
`bag_max_mb`. Side files are a few MB (the cavity frame's `.npz` is the largest).

The bag-only `/microwave_grab/run_event` topic stores start settings, every saved
file, the cap if reached, and the final result or exception. Failures include a
synchronous error log and traceback; cancellation and exceptions close the bag just
like success. Startup recording errors refuse the action; later
recording errors (bag or side files) are reported in `run.json` without interrupting
the run or arm cleanup. SIGKILL, power loss, or disk failure can still prevent a clean
final bag.

Inspect using `ros2 bag info <bag_path>` or open the bag directory in Foxglove.

## Take-out withdrawal

After the lift, local IK generates a fixed-heading, level withdrawal.
With a fitted cavity, the wrist pitches 14° nose-up over a nominal 24 mm rise
to lift the far edge of a container held by its front brim. The rise shortens
to as little as 10 mm if the measured grasp starts above the planned grasp.
The withdrawal travels
at least far enough for the measured brim's entire diameter to clear the mouth.
The path is checked before approach,
insertion and lift. The one checked from the end of the measured-start lift runs
when the arm stops there (0.1 deg); otherwise it is regenerated from the measured
joints before retreat. The
local clearance gate uses true-size microwave boxes. HOME and approach use
cuRobo with the configured collision layers.

With `take_return_joints` set (the driver's home preset, in joints), the
microwave take-out then carries the container to near home: `go_to_ee_pose`
with `HOLD_LEVEL`, so the hand keeps the tilt it left the oven with, planned
by cuRobo with the oven and its open door still in the planner's world. The
held container is not in that world. The goal is the arm in the preset's
joints 1-4 with the wrist turned to that tilt, the hand pointing where the
preset's does (on gen_1_5 the tool ends 10 cm above the preset's). `go_to_preset("home")` with
`HOLD_LEVEL` is refused from the take-out's end (`PRESET_SHAPE`): the hand
holds the brim on edge and nearly level, the preset's hand points down, and
the preset's tool position at the held tilt needs another arm shape. A
refused return is not a failure: the arm holds the container where the
withdrawal left it and the result carries `returned: false`.

A fully closed gripper reading does not establish an empty grasp and does not
block lifting or retreat. Finger motion and insufficient closure still refuse.
Run results record the actual arm states and whether local exit clearance was
checked. The local gate checks the arm and fingers. The brim estimate sets the
withdrawal distance.

## Microwave retrieval collision model

Before HOME or approach, real `take_out` goals segment the cavity with SAM3's
`inside of microwave` prompt and the body with a separate `microwave` request.
The known-size cavity fit supplies the gravity-aligned frame. Exterior-front
mask depths supply the surrounding rectangle, excluding the open door and
interior points. The top and two side boxes leave the cavity, bottom and back open; the right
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

### Live cavity anchoring for the retrieval door

The open-door collision box is positioned and oriented from the live cavity left/front
edge. Saved hinge coordinates, front normal and height position no longer gate live
registration. Saved relative handle-to-hinge span still supplies the door width; saved
height extent and thickness supply its dimensions. The saved opening-angle check is
retained. The door file is read-only, and cavity depth validation is unchanged.

### Cavity frame depth tolerance

The surrounding frame median depth may disagree with the fitted opening plane by
up to 0.05 m (5 cm). Mask overlap, interior depth and multi-frame agreement checks
remain unchanged. This changes model acceptance, not a motion clearance margin.

### Cavity insertion

With a fitted cavity, take-out first tries the deep stand-off: the pre-grasp 5 cm in front of the
microwave's front face (`MOUTH_STAND_OFF_M`), so cuRobo's approach does the travel and the straight line
in runs only through the opening. Then the fixed one that worked last time, then the configured stand-off
and the shorter 25, 20 and 15 cm in descending order. It selects the first complete
approach, insertion, lift and withdrawal that passes planning and clearance.
The two insertion segments use local straight-line IK by default. They run as
planned when the arm stops where the approach plan ends (0.1 deg) and are
replanned from measured pre-grasp joints otherwise. The final segment runs in impedance.
Set the goal's `straight_insertion` to false to request fixed-orientation cuRobo
insertion. Both modes check orientation and true-size microwave clearance.

The retrieval microwave model includes only the top, left side, right/control-panel side and open door. Bottom and back are excluded. The previous hardware run used a planner configuration that exempted four microwave boxes from padding. The new prefixed boxes use the running planner's padding.

## Validated staged grasp and 30% full run (2026-11-20)

The attended full run completed detection, approach, first insertion, straight final insertion,
close, 2 cm lift, and straight retreat. Targets used a -0.020 m height offset relative to the
node's configured grasp_up (0.035 m on the running Jetson), giving 0.015 m above the detected
container point. The speed scale was capped at 0.3 for approach, both insertion segments,
lift, and retreat; gripper speed/force retain their configured settings.

```bash
ros2 action send_goal --feedback /microwave_grab/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  '{"engine_id":"microwave_grab","action_id":"take_out","params_json":"{\"execute\":true,\"straight_insertion\":true,\"use_saved_scene\":true,\"motion_speed_scale\":0.3,\"height_offset_m\":-0.020}"}'
```

These options must be supplied explicitly for the validated sequence. Omit
`stop_after_first_insertion` for the complete task; set it true for the earlier staged stop.
The node's take_lift default is 0.02 m. Normal take-out uses fresh microwave
fitting and the configured collision model.

`use_saved_scene` reads `state_dir/grasp_reached_scene.json`. After verifying a scene, save
its `last_microwave_scene.json` metadata under that name. Legacy records can still read
their referenced geometry files locally.
Use it only while the microwave, open door, wheelchair and arm mounting are unchanged.
Fresh container detection still runs. Fresh microwave fitting differed by approximately
34 degrees in this session despite the operator confirming no scene movement; that fitting
issue remains unresolved. The held container is not represented in collision checks.

Successful recording:
`/config/microwave_grab/runs/take_out_20261121T024516_571143Z_da02cf13`.
