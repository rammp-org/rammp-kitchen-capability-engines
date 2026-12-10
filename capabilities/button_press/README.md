# `button_press` — the microwave button press

The autonomous button press from `feeding_deployment/button_press/` (branch `button-task`; read
its `README.md` for how detection and the panel frame work), ported from the Cornell arm RPC
(`ArmInterfaceClient` / `arm_server.py`) to RAMMP's arm driver, as a capability engine: one
action, `press_button`, run by `capability_engine.CapabilityEngine` and moving the arm through
`self.arm`. Interface (action, parameters, topics): [`docs/interface.md`](docs/interface.md).

**Status (2026-11-01):** ported to `CapabilityEngine`; the offline tests pass, including
`PressArm` on the real `self.arm` beside `capability_engine`'s fake driver. **Not yet run on the
arm as an engine.** Before the port, as a script on the HERL bench: live detection and dry runs
passed, and an attended 1.0 cm push along the normal from the hand-placed pre-press spot clicked
start_30s; the full sequence had not run.

## Running it

```bash
ros2 launch button_press button_press.launch.py use_orchestrator:=false                  # dry runs only
ros2 launch button_press button_press.launch.py use_orchestrator:=false mock:=true       # no hardware
make action CAP=button_press ACTION=press_button PARAMS='{"target": "start_30s"}'
```

**The arm moves only with the `allow_execute` parameter true** (the fragment's default is
false); otherwise every action is a dry run: detect, plan and gate every leg, move nothing. A dry
run that needs staging stops after gating the staging goal, because the press is planned from the
re-detect there. Someone stands at the e-stop whenever `allow_execute` is on. The first motion:
`{"presses": 0, "no_return": true}`, attended, before any press.

How a run ends: back at the start joints, also when it fails its own checks (straight out from the panel
first when close to it; a press its own checks stopped goes back to the pre-press spot before that). A
motion the driver fails (an e-stop, control taken, a tracking abort), a cancel, or bad arm state leaves
the arm holding where it stopped. The
approach, press and return report `pausable: false`.

## The pre-press spot (computed)

Since 2026-11-09 the pre-press spot is computed, not hand-measured: the tool straight in along the panel
normal, the closed fingertips `STANDOFF_M` (2 cm) in front of the button's detected centre
(`prepress_pose` in `press_button.py`). The fingertip is `FINGERTIP_PAST_TOOL_M` = 4.1 cm past the Kinova
tool frame, measured on flatbot (2026-11-06). The hand-measured constants it replaces
(`PREPRESS_EE_OFFSET_M` / `PREPRESS_EE_QUAT_PANEL`, in git history) absorbed each rig's camera bias and put
the fingertip cm into the panel on another rig.

How well it lands rests on the wrist camera's mount in tf (flatbot's `cameras.yaml` is hand-measured):
an error in depth is taken up by the contact press (it goes in until it feels the button, up to 3 cm),
one sideways is not (the domes are ~2 cm apart). Check it with `{"presses": 0, "no_return": true}`:
if the fingertips stop off the button's centre, set `prepress_aim_mm` to the correction (x right, y up,
mm, seen from the front) and run again. `check_fingertip` still refuses any spot whose fingertip is less
than 1 cm in front of the fitted plane.

### Pitched press (gen_1_5, 2026-12-08)

The motions are not built straight in any more: `motion_frame` tilts the panel frame
`PRESS_PITCH_DOWN_DEG` (15) about the panel's x axis, so staging, the pre-press spot, the press stroke
and the back-out all run along an axis that points out of the panel and up. The tool looks down at the
buttons and presses diagonally down into the panel, the top edge of the closed fingertips leading. The
collision boxes and `check_fingertip` keep the measured panel frame. Why: with the chair docked at the
microwave the straight press has no IK closer than about 0.90 m from the button (base x). At 30 deg the
arm reached it from 0.85 m and pressed START once, then missed it twice; 15 deg has not pressed yet
(one try, no IK for staging with the button at 0.78 m).

`prepress_aim_mm` defaults to `[7, -11]` for it: the closed 2F-85 has a gap between its fingertips, so a
centred press pushes nothing (7 mm right puts the left fingertip on the button), and 11 mm down puts
the fingertips' top edge on the button's centre line. The touch comes 29-31 mm into the stroke on this
arm (20 modelled), so `CONTACT_MAX_TOUCH_M` is 4 cm.

## Scene camera far stage

The first look (`far: scene`, the default) uses the fixed **scene camera** (Orbbec Gemini 336L,
`/scene_camera`), not the wrist camera, so the arm may start anywhere: facing away, at HOME, wherever
the last task left it. `scene_finder.py` finds the cream Comfee's **front** by geometry (a vertical
plane of the front's size, standing on a surface, facing the arm, with the dark door window on the
left and the control strip on the right; cream as a confirmation) (narrowed to the scene segmenter's `microwave` box on `/perception/object_detections` when it has one) and places the button by a stored
offset from the front's bottom-right corner. From ~1.2 m it is good to a few cm: **staging only**.
cuRobo takes the arm straight to the pre-press pose + `SCENE_STAGE_OUT_M` (15 cm), the wrist-turn
limit lifted for that one move, and the wrist camera's dome detection there plans the press, exactly
as before.

Since 2026-12-08 the button model also looks at each scene frame (`button_model.scene_button`): it runs
on a crop round the finder's button, enlarged twice, and its pixel for the target goes onto the finder's
front plane. When it finds the button in every fitted frame that replaces the stored offset; one miss
keeps the stored offset for all. On gen_1_5 the two agree within a pixel, and the scene estimate was
still 4-8 cm to the side of the wrist camera's: the two cameras' mounts disagree. Until the scene
camera is calibrated `SCENE_TO_WRIST_M` (-5.5 cm y, -2.3 cm z, base frame, from three runs) is added to
the model's estimate, which then is not pulled toward the arm (`SCENE_NORMAL_CORRECTION_M`, 9 cm:
gen_1_5's depth is right within about 1 cm); staging stands 9 cm further out in its place. With it
the wrist look found the button 2.3-2.6 cm from the scene estimate, about 12 cm before.

- **Needs** the `scene_camera` node and its tf (`base_link -> scene_camera_*`), which box-opening's
  launch publishes from its `config/camera_scene.yaml`. This package reads that tf as published and
  changes nothing of box-opening's. This package's own sheppy manifest has no scene camera: run the
  bench profile that has it.
- **Falls back** to the wrist camera (domes, then the display) whenever the scene camera finds
  nothing usable: no frames, no tf, fewer than 4 of 5 frames agreeing within 2 cm / 5 deg, two
  microwave-like fronts, or no front passing the gates (a partly hidden one fails the size gate;
  "arm in the way?" when the tool stands in front of it). Every reason is printed and logged.
  `far: wrist` is the behaviour before 2026-10-14.
- **Constants** (`scene_finder.py`): `FRONT_W_M` / `FRONT_H_M` are what the finder measured on the
  HERL microwave (tape-measure to confirm). `FACE_CORNER_TO_START_MM` started from the button's
  pixel in the scene image; after a few staged runs, `python3 tools/scene_offset_from_logs.py`
  prints the median of what the wrist camera actually found.
- **Logs**: `panel_frame_scene` (the front, the frames used, rejected frames' reasons),
  `scene_fallback`, `staging_redetect` (now with `source` and `moved_cm`: the scene-vs-wrist distance,
  which is how calibration drift shows up), and `abort` (every abort's reason, for all runs).
- If the wrist camera finds no domes at the staging pose, the run holds there and names the scene
  calibration or the corner offset as the likely cause.
- **Not covered**: a front turned away from the scene camera, a front hidden by the fridge door
  (recorded as `tools/frames/scene/neg_fridge_door_open_*`), other microwave models, the door
  handle (cuRobo's world has the microwave and counter as boxes from the scene estimate, good to a
  few cm: still watch the staging move).
- **Tests**: `test/test_scene_finder.py` ray-casts a box model of the microwave (moved, turned,
  wrong size, no window, grey, two of them, hidden, floating, facing away) and runs the recorded
  scene frames in `tools/frames/scene/` (`record_scene_frames.py LABEL`; `neg_*` = must find nothing).

## Wrist look: the button model

At the staging pose (and for a first look from the wrist camera) the five domes come from a learned
model, `button_model.py`: a YOLO pose model with one object, the button block, and five keypoints, the
dome centres. Its keypoints are the candidates of `dome_pattern.fit_layout` (3-over-2 layout, pitch,
one depth), which refuses a wrong answer and gives the fit the panel plane and the press are built
from. It replaces `dome_pattern.detect`'s ring search, which on gen_1_5 (2026-12-08) found the buttons
in 2 of 46 still looks and fitted the door handle in 16. Weights, training data and results:
[`models/`](models/README.md) and [`training/`](training/README.md).

The model runs on the GPU (`runtime: nvidia` in the fragment). It runs a TensorRT FP16 engine when one
is in `button_engine_dir`, and the weights on torch when there is none (the log says which). An engine
is specific to the machine's GPU and the TensorRT version, so it is not in the image: the node builds
it into the mounted directory when it starts without one (about 6 minutes on an AGX Orin, the GPU shared
with everything else; presses meanwhile use the weights on torch), then switches to it. The engine is
kept for every later start. To build it by hand instead:

```bash
docker exec <container> bash -c 'source /module_ws/install/setup.bash && ros2 run button_press build_button_engine'
```

The file name carries the weights' hash and the TensorRT and Ultralytics versions: after new weights or
a new image the node runs on torch until the engine is rebuilt. The node loads the model when it starts.

## Choosing the button on the screen

`press_chosen` (the UI's "Choose a button to press"), or `press_button` with `choose_on_screen: true`, lets the user
pick which of the five buttons the arm presses, on the touchscreen, after the arm has staged in front of them. The
motion sequence is unchanged; the choice only changes which dome the pre-press spot is built on.

![Choosing on the screen: the five domes, a tap between them (nothing there), Start 30s picked, Defrost picked by a tap just beside it, Press, the press](docs/img/choose-on-screen.gif)

1. The run looks, stages and re-detects the domes exactly as before (staging aims at `target`, Start by default).
1. At the staging pose the arm holds still (a new step, `choose`). The wrist image goes to the engine overlay camera
   (`ctx.publish_overlay_image`), framed on the five domes, each a translucent blue disc with its name; the panel asks
   "Which button should the arm press?" and offers the five as buttons too, for anyone who can't tap precisely.
1. A tap on a disc, or its name, or within 5 mm of a disc's edge (or a fingertip, 32 px of the 720 px frame), picks
   the nearest dome: it turns yellow and the panel asks "Press Start 30s?" with Press, Choose another and Stop. A tap
   on nothing says "No button there" and moves nothing.
1. Press: the press is planned for that dome and runs as always (plan, approach, press, return). The overlay keeps the
   picture the choice was made on, the chosen dome alone, and the step in words; it is hidden when the run ends,
   however it ends.

How a tap becomes a target: RammpUI reports the tap in pixels of its own view of our frame; the frame's layout (bands,
crop, scale) maps it to the wrist image's pixels (`dome_choice.map_tap`). The five dome pixels of the staging
measurement (each the median over the frames that agreed) fit the 3-over-2 layout as a 2D affine map, so the tap is
measured on the panel in dome pitches, also at a slant (`Domes.hit`). The chosen dome's 3D point is its pixel's ray on
the panel plane fitted in that same measurement (`measure_panel_frame_domes` keeps all five), and the collision boxes
are moved with it (`press_button.choose_button`). No new detection, no new camera look.

| Choose                                          | A tap on nothing                            | Picked                                              | Pressing                                            |
| ----------------------------------------------- | ------------------------------------------- | --------------------------------------------------- | --------------------------------------------------- |
| ![choose](docs/img/choose-on-screen-choose.png) | ![miss](docs/img/choose-on-screen-miss.png) | ![selected](docs/img/choose-on-screen-selected.png) | ![pressing](docs/img/choose-on-screen-pressing.png) |

The images are offline renders (`tools/preview_dome_choice.py`) on a drawn stand-in for the wrist image, in a drawn
mock of RammpUI's screen; not the robot or RammpUI.

- **Stop** while choosing cancels the action: the arm holds at the staging pose, as for any cancel. **No choice** in
  10 minutes fails the step (`choose_failed`, recoverable) and the arm goes back to where it started, as for any
  failed check before the panel. While waiting, the run re-sends its progress every 20 s (the orchestrator cancels a
  run silent for 120 s).
- **No UI** (standalone, no session token): the run presses `target`, as before, and never waits. The overlay can't be
  shown, or the image has no `ramms_ui_tools`: the panel's five buttons only.
- **Drawn off the engine's process**: by `ramms_ui_tools` (rammp-org/ramms-demo-ui-tools, pinned in the Dockerfile)
  in a worker process the node starts with the first choosing run and keeps; in the engine's process each frame
  waits for the GIL behind the engine's threads (the toolkit's `docs/performance.md`). The feed takes the wrist
  camera's frames from the run's own subscription (`Perception.on`), at 20 Hz.
- **Not yet run on the arm or RammpUI.** Taps, the overlay and the panel are tested against fakes, the picture
  offline. The aim (`prepress_aim_mm`) is START's; the other four buttons have not been pressed with it.
- **Dry runs** that stage stop before the choice (the press is planned only after it), as they stop before the
  re-detect today.

## What changed from `button-task`

| Old (`ArmInterfaceClient`)                       | Now (`PressArm` on `self.arm`, `press_arm.py`)                                                                                                      |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_state()["position"]`                        | `/joint_states` (best effort; `joint_1..7`, wrapped to ±π)                                                                                          |
| `get_state()["ee_pos"]` (Kortex tool pose)       | `/ee_state` + 0.134 m along the flange z (`/ee_state` is the flange, `end_effector_link`; 0.120 before the sensor puck)                             |
| `get_state()["gripper_pos"]`                     | `/gripper_state.position` (0 open … 1 closed)                                                                                                       |
| `get_arm_state()` (`SERVOING_READY`)             | `/control_status` (e-stop, arbitration, owner) + `/diagnostics` (`Arm` task)                                                                        |
| `get_speed()` low/medium                         | none. Each leg is timed here: min-jerk, peak 6 cm/s tool (12 cm/s to the pre-press spot), 0.35 rad/s per joint                                      |
| `CartesianTrajectoryCommand` (Kortex's own IK)   | `execute_joint_trajectory`: **the exact joint solutions the sim gates checked**, 20 ms samples, driver-side `path_tolerance` 0.15 rad               |
| full `FeedingDeploymentPyBulletSimulator` for IK | `urdf/gen3_tool_frame_kinematic.urdf` alone (same chain, same `tool_frame`; FK/IK identical to the full sim, tested); loads in 10 ms instead of 2 s |
| camera `/camera/...`, frame `arm_base_link`      | `/wrist_camera/...` (`camera_ns`), frame `arm_mount`                                                                                                |
| `feeding_deployment.ros2.calibration_tf`         | the deployment's camera mounts in tf (rammp-deployments `static_tf`)                                                                                |

Unchanged: `dome_pattern.py`, `panel_frame.py`, `geometry.py` are copies (only the import path
differs). The detection (but for the wrist look's dome finder, above), panel
frame, staging and planning in `press_button.py`, and every existing gate: IK error ≤ 5 mm,
orientation ≤ 1°, joint step ≤ 10°, reach ≤ 1.2 m, tool height 0–1.2 m above the arm base (a table guard; widened 2026-10-13), wrist turn ≤ 45° (the 40 cm move cap was removed 2026-10-12),
press ≤ 3 cm, final position within 1 cm (approach and press; staging, bail and back-to-start within 5 cm since 2026-10-12).

**New refusals** (none of them loosen anything):

- **Joint limits:** J2/J4/J6 must stay 2° inside the driver URDF's limits. Kortex used to do
  the IK; now our solutions go to the driver as they are. Raw PyBullet IK does return
  out-of-range J4.
- **Fingertip clearance:** see above.
- **Tool-frame check at preflight:** sim FK at the live joints must match `/ee_state` + 0.12 m
  to within 5 mm. If the driver ever reports a different frame, the pre-press offset would be
  silently wrong, so the run refuses.
- **Start drift:** a leg is refused if the arm moved more than 0.5° since it was planned.
- **Arbitration:** none here. The engine never calls `/acquire_control` or `/release_control`;
  the orchestrator owns control, and `self.arm` refuses to command an arm that must not be.

**Long moves (staging, back to start, bail)** always go through the driver's `go_to_ee_pose`, but never starting at the panel: back to start and a bail from the approach first back straight out `RETREAT_OUT_M` (15 cm) along the panel normal, and an aborted press stroke goes straight back to the pre-press spot (2026-10-14: cuRobo's return from 2 cm in front of the button swept the gripper into the microwave). Then
cuRobo plans from the measured joints and the driver
executes. The target is `tool_frame` in `base_link`, the same frame as `ee_pose()`. What that gives up:
the path can't be previewed or gated before it runs (only the goal's reach and z band are checked,
and a dry run checks only the goal). These moves run at `self.arm`'s
`CUROBO_SPEED_SCALE` (0.6; the deployment's `arm.go_to_speed_scale` is 0.3, and 1.0 before the port): on
2026-10-14 a 51 cm staging move from HOME took 1.2 s at full speed and hit the microwave. Since then
cuRobo's world has the microwave and its counter (`collision.py`, from each panel estimate; the
wheelchair and user are the planner config's own layers on flatbot), and the approach and the straight
lead-in are clearance-checked against the same boxes (docs/interface.md, Collision checking). The approach and the press
never use `go_to_ee_pose` (its path is not a straight line). The only gripper command is preflight's close on an execute run (never in a dry run, never opened).

## Still to check on hardware

- The camera on the wrist: the local manifest says D435i (serial 140122079014, 2026-10-07),
  RAMMP's December manifest says D405. The detector's ~22 cm minimum range and depth behaviour
  were tuned on rchi-cpu-5's camera.
- The calibration on this box is Capybara's (copied 2026-10-07). Touch-checked to ~2 cm for
  the door handle, never for buttons.
- The first motion: `{"presses": 0, "no_return": true}`, attended, before any press: the computed
  pre-press spot (above) is untested on any rig.
