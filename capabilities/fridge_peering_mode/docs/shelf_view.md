# Shelf view: spec (2026-12-08)

Agreed with Alex in a design session on 12-07/12-08. Terms are defined in the repo's `GLOSSARY.md` (shelf view, item,
scan, row, selected item, grab, exit); use them in code, logs and UI text. Demo: 2026-12-11, pencils down 12-10 AM.

## What the user experiences

1. The fridge door is already open (opened by `fridge_hook` or by hand). The user selects the fridge on the scene
   camera view and taps **Look Inside Fridge**.
1. The joystick stops driving the chair (base in SHARED). The arm moves the wrist camera in front of the fridge and
   **scans**: the feed shows the wrist camera with a simple "scanning the fridge" animation. SAM 3 finds every item
   (food containers, cups, cans), each is placed in 3D, and the items are sorted into **rows**.
1. The view goes to the row closest to the arm, with one item **selected** (highlighted). The feed shows every item's
   box, the selection, "Row 1 of 2" and joystick hints. The touchscreen panel shows **Grab** and **Exit** (and Stop).
1. The HMI joystick is a coarse selector: a flick left/right moves the selection to the next item in the row; a flick
   up/down moves to the next row (the view changes). Holding the stick past the last item in any direction (left of
   the leftmost, up past the top row, ...) for 1.5 s **exits**, with a countdown on the feed.
1. **Grab** (the pilot taps it): the arm moves so the camera is level and centred on the selected item at a set
   distance; shelf view ends there with the arm holding, the chair still and the joystick not driving. The drinking
   task's grab starts from that pose (not our code). The fridge stays selected in the orchestrator.
1. **Exit** (hold past an edge, the Exit button, or nothing found by the scan): the arm goes straight back to its home
   pose by a planned move; then the base is released, and once the stick has been centred for 0.5 s the joystick goes
   back to driving (the feed says "Let go of the joystick to drive" while waiting).
1. **Stop** (panel Stop, a cancel, an e-stop, losing SHARED): the arm holds where it is, the base is released to IDLE,
   driving is NOT re-enabled.

## Requirements

- **R1 latency:** a joystick flick starts the arm moving (or the view changing) in under 0.5 s.
- **R2 scan time:** the user is never sat in front of the fridge for ~30 s. Target: Look Inside Fridge to first row
  shown in under 10 s, measured.
- **R3 proof of concept:** 4 items on 2 shelves (2 food containers, a cup, a can) works end to end in the twin, then
  on the robot.
- **R4 never trapped:** exit by joystick alone always works (the pilot cannot press the stick button or rely on the
  touchscreen for exit).
- **R5 safe handback:** driving is re-enabled only after the arm is home and the stick has been centred 0.5 s (the
  MIB does not check the stick on a node's ENABLE: a held stick would drive the chair at once).
- **R6 no orchestrator timeout:** progress at least every 10 s (the orchestrator cancels a run silent for 120 s).
  Every loop that waits on the stick (choosing, the let-go wait, the approach's drive-in, the retreat's wheels-back
  and carry) sends its own progress at least every 5 s, saying where it is (`test_stick_progress.py`); the node's
  heartbeat re-sends the last progress during a blocking move.

## Decisions

| Topic             | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base for the code | PR #136's `fridge_peering_mode` (odom3d fridge front, base_shared.py, wrist_feed.py) + the twin fixes (tool offset, fridge/door obstacles in cuRobo via `set_obstacles`) + current `dev`. Branch `feature/11-shelf-view`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Fridge plane      | odom3d's fridge front, averaged over several frames when shelf view starts and then held fixed for the whole run (obstacles, views, item filtering all use the held front). No plane detector / `fridge_frame`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Items             | SAM 3 prompts for food container, cup, mug, can, each mapped to an item class (a mug is a cup; prompt words and classes are params). One Detect with all prompts finds what single-prompt calls find (abra/snorlax, 12-08); `cup` alone misses a black mug. Mask + wrist depth (aligned to colour, median of ~3 frames) gives each item's 3D centre, bottom height and size in `arm_mount`. Items outside the fridge body (in front of the held front, i.e. the door bins) are ignored.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Rows              | Group items by bottom height; items within `row_gap_m` (0.08) of each other share a row. Rows ordered top to bottom; items in a row left to right as the user sees them. Rows come from items, so there are no empty rows.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| First row         | The row closest to the arm.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Selection         | Exactly one selected item while a row is shown. Left/right only move the highlight and, with the digital pan, re-centre the crop on it (no arm motion).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Row views         | **(b) digital pan is the default** (`row_views: pan`), decided on the abra/snorlax timing of 12-08 (`rammp-demo-evidence/2026-12-08-shelf-view-timing/`): flick to arm moving with a plan per flick 813 / 1225 ms median / p90 (`go_to_ee_pose`), 649 / 975 ms (`go_to_joint_config`); a trajectory planned after the scan and only executed 157 / 400 ms, valid only while the arm sits exactly at a stored row pose; a crop of a stored frame ~100 / 167 ms. Rule: if a flick can't start the arm moving in under 0.5 s, take a good wrist image and pan within it. The scan is one overview (camera level, far enough back to see both shelves: 640x400 at 77.5 x 53.3 deg covers 1.61 d x 1.00 d at standoff d), one SAM 3 Detect, ~4-5 s; one view per row (~8 s) only when no overview plans. While choosing the arm is still: each row is shown in the scan image that shows it best, cropped to the image's aspect round the row (at most 3x zoom: items recognisable, labels not) and centred on the selected item; the boxes come from the scan's detect, no tracking. With `pan_live` the live frame is shown instead, the boxes and the crop reprojected on it every frame (the camera's pose at the frame's stamp), so the twitches show; the scan image when the frame or its TF is over `feed_live_max_age_s` (1 s: an old live frame with its own pose is self-consistent, the photo jumps by the twitch angle) old or a box leaves the frame, live again after 2 fresh frames in a row. Grab and exit are still planned moves. (a) arm moves stays behind the same interface (`row_views: move`): every row's view (camera level, centred on its items, at a standoff that fits them) and the row-to-row trajectories are planned right after the scan, so a flick only executes. |
| Pan twitch        | **On for the demo** (`pan_twitch: true`, Alex 12-08): on each selection the arm turns the wrist camera toward the item (30% of the way, at most `pan_twitch_max_deg` 4 deg, at `pan_twitch_speed` 15 deg/s, level) and holds it there; each goal precomputed after the look-at scan and checked once by cuRobo. With `pan_live` the feed shows the turn (the boxes and the crop reprojected every frame). Nothing moves with `allow_execute: false` (the action is refused).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Gestures          | Trigger on the push, not the release: a step fires when the dominant axis crosses 0.5; re-armed when the stick is back under 0.2. No auto-repeat. Pushing toward a side with no next item starts the exit countdown; 1.5 s held there exits; letting go cancels it. All thresholds are params.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Grab              | One button, "Grab". 12-08 evening (Alex): grab_mode "grasp", the default, grabs the item with the code that grabs it elsewhere (shelf_grab.py): a can or cup by #142's grab_can, a food container by #146's take-out, held lifted in the fridge for the joystick retreat (no home). 12-08 night, the chair: the can and the low cup were refused from the look-at, the nearest pre-grasp 122 / 126 deg away, after 44 / 47 s. The look-at (J1 12, J2 -106 deg) is folded back over the chair; every pre-grasp with #142's J2 \<= -40 has the shoulder swung round (J1 about 143, J5/J6 117-136 deg off), whatever the seed, stand-off or finger roll (offline on gen_1_5, `test_shelf_grab_libs.py`). The approach's straight line out of the look-at keeps its branch and lifts J2 to -47..-12: from there #142's cap still costs 89-116 deg, without it 24-50 deg, so `grab_pre_j2_max_deg` is 20 for the fridge. The 44 s was the GIL: #142's IK gives it up at every LAPACK call and the node's executor threads keep it (0.6 s alone, 46 s beside one busy Python thread), so the IK runs in a process of its own. grab_mode "view", the earlier design: planned move: camera level, centred on the selected item, `grab_standoff_m` (0.30) from its front. Ends with success; the selected item (class, 3D pose and size in `arm_mount`, wrist box, stamp, held fridge front) is in the action result and on a latched topic `~/selected_item`. The action is `sticky_followup` so the fridge stays selected.                                                                                                                   |
| Exit              | Planned move to the home preset with the fridge obstacles; release the base; ENABLE driving once the stick is centred 0.5 s.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| UI                | The engine draws everything on the wrist feed it publishes (boxes, highlight, class labels, row label, hints, exit countdown, scanning animation, messages). The panel (capability_ui RunUI) carries Grab, Exit and Stop. The UI action is explicit: "Look Inside Fridge" with fixed params (no "a goal without execute executes" hack, commit 9873ab8).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Old paths         | `take_out` and free joystick teleop are not offered on the UI. Keep `peer` callable from the CLI only if it costs nothing; delete what the new flow does not use.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Reach             | If views are hard to plan, the fix is parking the chair further right/back, not loosening obstacles.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

## Edge cases

- Scan finds nothing: say "Nothing to grab in the fridge", then exit.
- A row can't be planned (arm moves only): skip it, say "Can't reach the bottom row" (or which).
- The grab view of the selected item can't be planned: nothing moves, say "Can't reach the cup", the user chooses
  again.
- An item missing on a re-detect: drop it, select its neighbour; a row that empties disappears.
- Base lost mid-run (user disabled from the HMI, e-stop): arm holds; no ENABLE.

## Done when

- Offline tests cover rows, gestures, item filtering, annotations and the exit/grab/stop state transitions.
- In the twin (gengar): 4 items on 2 shelves; scripted gestures drive a full session: scan, navigate every item,
  grab; and separately exit by holding past each edge, Exit button, Stop. Measured: scan time, flick-to-motion
  latency, min clearance; rendered video of each.
- On abra's RammpUI against the twin: the feed annotations, Grab/Exit/Stop work.
- `make check`, `make lint`, `make test-arm` pass. Deployment params listed for `rammp-deployments`.

## Approach and retreat (design, 2026-12-08, revised after the chair runs)

Alex, 12-08 (revised): on Grab, the gripper goes from its look pose in a straight line toward the
item and stops in front of the fridge (the intermediate). Then the chair is driven in shared mode:
the stick drives the wheels as usual, forward and back only, while the arm keeps the gripper still
in the room using odometry, so the arm folds back as the chair closes in. Once the grab reaches
the item, a last look refines the grasp point and the grab runs from there. The retreat backs the
item out with the stick. All of this is behind `approach_enabled`, which defaults to false.

The first version (the stick moving the gripper along a line, the chair joining near the arm's
reach, a cuRobo move to the line's start) was refused on the chair: the grab, planned from a
pre-grasp the arm reached in a different posture, found "no pre-grasp within 100 deg of the
view's joints" after 45 s. The revised flow keeps the arm in the look pose's posture branch: one
straight line from it, then only the chair moves.

The code is in `approach.py` (pure), `base_follow.py` (the loop and the views wrapper) and short
hooks in `node.py` and `shelf_view._grab`.

### Prior art, and why not the existing code

- **`fridge` / `fridge_hook` `base_close.py`** (on the chair 12-02/12-03): the base drives forward
  while a 100 Hz arm stream holds the hand on a line fixed in the room. It runs on a smoothed base
  pose (`BaseEstimate`: the commanded speed, lagged and pulled onto odometry), not raw odometry,
  because raw odometry made the hand surge and lurch. **Reused:** `BaseEstimate` (copied, with its
  heading pulled 5x faster, see below), its anchoring math (the line fixed in odom through the
  base pose; each tick the line is put back in `arm_mount`) and its stops. **Gap:** its hand speed
  and base trapezoid run on a schedule, not a stick; it never goes back; it runs in AUTONOMOUS,
  which a joystick touch ends.
- **`grab_container` `stream.py`** (#140, gen_1_5): streams a tool-point line on the driver's
  `ee_twist` with a P term on `/ee_state`, the flange twist moved from the tool point
  (`v_flange = v_tool - w x r`), and stops on tracking and force. **Reused:** the controller
  choice, the gains' order of magnitude, the flange conversion and the 12 N stop.
- **The old free teleop** (`streaming.py`, removed in 3f58e8d): `ee_twist` at 50 Hz from the
  stick, with a radial dead zone and a 0.2 s stream timeout. It had no line and no base.
- **The base:** `self.base` (`capability_engine/base.py`) drives through `send_twist`, but only
  for an engine that declares `"base"`, and it sends an all-zero token. Shelf view already holds
  the base in SHARED through `base_shared.SharedBase` (with `/base/acquire_control`'s token). In
  SHARED the MIB drives on twists only and the joystick commands nothing (RAMMP-mib-fw
  `mib_system.cpp`), which is what the approach needs. AUTONOMOUS would end at the first stick
  touch. The orchestrator's `MOVE_BASE` has only a mock engine. `dock_guide` (#146) only reads
  `/base/odom`. MIB: the LOW profile caps the chair at 0.35 m/s and 0.5 m/s²; a twist lapses after
  300 ms.
- **Nothing found** that is joystick-driven and base-compensated. The searches that hit GitHub's
  code-search rate limit (kinova-gen3-driver, rammp-curobo) are unchecked.

### 1. The intermediate

- **The line** (`approach.intermediate_line`): from where the tool is at the look pose, straight
  toward the grasp point (`shelf_grab.grasp_point`; the item's centre for other grab modes). The
  look pose's orientation is held, so there is no IK re-posture.

- **It ends** with the tool `approach_start_out_m` (0.15 m) in front of the held front, or at
  `approach_reach_handoff_m` (0.60 m) from the arm's base axis if that comes first. If the tool is
  already there, the line is empty and the chair does the rest.

- **The move:** one `ee_twist` stream runs it by itself at `approach_speed_mps` (0.10 m/s, 0.3
  m/s²), the tool point under a P term on `/ee_state`. Exit, or the stick held sideways, stops it
  and backs out.

- **When the line can't be followed** (the sim's IK loses it, a low item: the elbow folds to its
  limit): ONE planned move to the same intermediate pose instead, the level look-at's pattern
  (`level.plan_lookat`: a local IK goal from the arm's joints, `plan_to_joints`, J7 turned per
  waypoint so the camera doesn't roll; cuRobo's own IK only without a local goal; not HOLD_LEVEL,
  which refuses the pitched start). The 180-degree guard, the fold check seeded at its joints,
  and the way back is a planned move to the look-at's joints. The log says which path was used.

- **Replayed on gen_1_5 (12-08 chair, the levelled look-at end from home):** the can's 40 cm line
  is followable; its intermediate is 70 deg from the look-at end (J6 -73 to -3) and #142's
  pre-grasp 65 deg from there. The low cup's line breaks at 27%, and there is no IK at all for
  its intermediate (0.60, 0.06, 0.20 m, the tool pitched 24 deg down) with or without the J2
  cap: refused, nothing moved. With the grasp's own orientation an intermediate exists 125 deg
  away, but #142's pre-grasp from it is 148-157 deg: the low shelf needs another look pose.

### 2. The chair

- **The stick drives the chair** (`Follower.chair_only`). The stick's y, past a 0.15 dead zone,
  sets the chair's speed up to `approach_base_speed_mps` (0.08 m/s), ramped at 0.08 m/s². Turning
  is ignored. The twist goes out at 20 Hz on `/base/setpoint/twist` with SharedBase's token: in
  SHARED the MIB drives on twists only and the joystick itself commands nothing. A stick input
  reaches the chair on the next 50 ms twist (R1: 42-62 ms in the offline check).
- **The gripper is held in the room.** The intermediate pose is fixed in `odom` through the
  chair's pose when the phase starts. Each 10 ms tick puts it back in `arm_mount` with the chair's
  estimated pose (`BaseEstimate` from `base_close`: the commanded speed lagged by the chair's
  response and pulled onto odometry, its heading pulled 5x faster with a turn-rate feed-forward).
  The arm's twist is the room's motion past the arm, fed forward, plus 3/s times the tool's error.
  So as the chair closes in, the arm folds back along the chair's forward axis.
- **The window** (`approach.chair_window` on `shelf_grab.can_reach`, the arm's base moved `b`
  along the chair's forward axis, 1 cm steps):
  - `b_need`: the least `b` at which the grab reaches the item. Until then the screen says "Drive
    forward"; from there, with the chair still, "Grab ready".
  - `b_max`: the chair never goes past the last `b` that keeps the item in reach (the near side:
    the grab needs room to fold), its room, or `approach_base_max_m` (0.15). It brakes in time:
    its speed is capped by the distance left and its lag. At `b_max` the screen says "Can't get
    closer".
  - No `b` works: refused before anything moves, with `can_reach`'s reason.
- **The chair's room** (`approach.chair_room`): its footprint, `approach_chair_boxes_m` (gen_1_5's
  boxes from `base_close`; the footrest reaches x 0.27 in `arm_mount`), is kept
  `approach_chair_margin_m` (0.08) off the cabinet's face frame and the open door's footprint,
  both built from the obstacle parameters. At the measured fridge the cabinet leaves 0.43 m, and
  the door (hinge on the left) is clear of the chair's side. A chair turned more than
  `approach_max_yaw_deg` (15) from the front may not drive at all.
- **Pull back** at the start (the chair home): back to the look pose, choosing again.

### Collision safety without planning per input

- **Checked once, before anything moves,** on the shared sim (`base_follow.SimCorridor`, the
  fridge's boxes from `obstacles.fridge_boxes` including the open door), seeded at the look pose's
  joints:
  - the intermediate (`approach.corridor`): IK every 2 cm along the line, each step continuous and
    within the 180-deg guard;
  - the fold (`approach.fold_check`): the tool held at the intermediate while the chair closes in
    up to `b_max`, IK every 2 cm of `b`, each against the fridge's boxes moved `b` toward the arm.
    Every configuration needs `approach_corridor_clear_m` (0.02 m) from every box, the door
    included, so the forearm stays clear of the door. A failure refuses the grab; nothing has moved.
- **At run time** the stream stops (the arm holds, the chair gets zero twists) when the tool is 3
  cm off its reference, on a 12 N force change, when a joint has turned
  `approach_max_joint_turn_deg` (120) in one stream (summed wrapped steps), or when `/ee_state` or
  odometry goes stale.
- **Not modelled:** the shelves inside the fridge. The line stops outside the front.

### 3. The last look, and 4. the grab

- **Grab** (offered once "Grab ready"): the held front and the item are moved by the chair's
  travel, as the arm now sees them. Then the wrapped views' `refine_item(item)` (the grab
  branch's: a fresh wrist SAM 3 detection with depth, the class and position checked) returns
  the refined item or `None`. Then the views' `grab(item)` (`shelf_grab.grab_selected`, #142's
  can or #146's take-out) plans from the current pose.
- **A refusal** (the last look or the grab; nothing moved): the chair reverses home by itself,
  then the arm streams back along the line to the look pose, and the pilot chooses again.
- **The grab** ends holding the item, lifted, in the fridge. Then the retreat.

### Retreat after the grab

- **Wheels first** (`approach_chair` true, `base_follow.retreat`). After the lift the arm is held
  still: no stream, no compensation, the driver holding its joints. Pulling the stick back
  reverses the chair at up to `approach_base_speed_mps` (0.15 m/s), and it stops as soon as the
  stick is let go (`_wheels_back`). The stick's turn and forward do nothing here.
- **Out:** odometry moves the held front with the chair. Once the held item and the fingertips
  (`approach.held_depth`: the tool point, the item's half depth and `FINGER_M` past it) are
  `approach_retreat_clear_m` (0.10 m) outside the front, the carry starts on that tick, without
  stopping the chair.
- **The carry** (`_carry`): the stick drives the chair exactly as in ENABLED, forwarded in SHARED
  (`approach.stick_twist` on the MIB's active profile: the same speeds and turning, no extra cap;
  Alex: "let the user drive gently if they want"). At the same time the arm goes to the home preset
  holding the item's tilt (`go_to_preset`, `HOLD_LEVEL`) with the fridge's and the door's boxes
  dropped from cuRobo's world; the seat and user layers stay. Driving is handed back (ENABLE)
  once the arm's move has ended and the stick has been centred `CARRY_CENTRED_S` (0.5 s). The
  chair is never stopped just to switch.
- **Exit during the carry:** logged only. `go_to_preset` can't be stopped short of a cancel, so
  the arm finishes its move while the chair keeps following the stick. A cancel stops the chair
  (and the arm's move); losing SHARED stops the chair.
- **Arm only** (`approach_chair` false, the default): the grab's own recorded joints reversed
  (`approach.grab_return`: the raise down to `grab_raise_m` over the grasp, holding the item,
  then the push and the move to the pre-grasp with that lift kept inside the fridge), the aim
  reversed, then the line or the planned move back to the look-at. Shelf view's exit then goes
  home. No Cartesian stream on the way back.
- **Exits before the grab** with the chair: the chair reverses on the stick first with the arm
  frozen (the same `_wheels_back`, braking to stop where it started), then the arm goes back by
  its reversed joint paths.
- **The end:** the run ends `grab`, with `grab.approach`, `grab.chair_moved_m` and
  `grab.retreat` (`wheels_m`, `clear_m`, `carried`) in the result. Carried, shelf view doesn't go
  home again.

### Exit, cancel and stop, at every stage

| Stage                           | Exit (held sideways 1.5 s, or the Exit button)                                         | Stop, cancel, e-stop, lost SHARED, any stop above                                                           |
| ------------------------------- | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| The check (nothing moved)       | the pilot is back to choosing                                                          | the arm holds where it is                                                                                   |
| To the intermediate (by itself) | stops, backs along the line to the look pose at 0.05 m/s, then home and hand-back      | the stream closes (the driver holds the measured pose); no hand-back                                        |
| The chair phase                 | the chair reverses home by itself, the arm back to the look pose, then home, hand-back | zero twists at once (5x), and the MIB stops the chair 300 ms after the last twist; then the release to IDLE |
| Pulled back with the chair home | back to the look pose; choosing again                                                  | as above                                                                                                    |
| The last look and the grab      | as for the grab routine                                                                | its own contract: the arm holds, the gripper as it was                                                      |
| Retreat with the item           | the chair backs on the stick; in the carry, logged only (the arm finishes its move)    | as above                                                                                                    |

Every way out of the loop zeroes the chair before anything else (`finally`). The stream's exit
then holds the arm. Driving is handed back only after an exit, with the arm home and the stick
centred.

### What the UI shows

- **To the intermediate:** "Cup: moving to it", the hint "hold \< or > to exit", Exit.
- **The chair phase:** "Cup: drive up to it"; the banner "Drive forward", "Grab ready" or "Can't
  get closer to the cup"; hints "^ drive forward", "v back", "hold \< or > to exit". The panel
  shows Exit, and Grab once ready.
- **The grab:** "Cup: reaching in", "Cup: closing on it", "Cup: lifting it".
- **The retreat:** "Cup: backing out", "Pull the joystick back to back the chair out with the
  cup", then "Cup: carrying" while the arm comes home. Arm only: "Cup: bringing it out".
- **No item boxes while the chair moves:** they are placed in `arm_mount`, and the chair moving
  would put them off.

### Open decisions

1. **How the chair is driven.**
   - Options: through SharedBase's token on `/base/setpoint/twist` (built: the base is already
     this node's in SHARED), or through `self.base` with `"base"` in `required_resources`
     (REVIEW_RULES A2).
   - The second changes what the orchestrator grants for every shelf-view run and sends an
     all-zero token. Its effect on the hand-back is unverified.
1. **The panel's first button.** "Grab" now starts the approach, and Grab again (when ready)
   grabs. Should the first one be called "Approach"?
1. **The intermediate's speed.** It runs by itself at 0.10 m/s, not held on the stick. Exit stops
   it. Recommendation: keep it automatic for the demo (the pilot picked the item; the line ends
   outside the fridge and is checked).
1. **The retreat's corridor checks the hand, not the item in it.** A tall container lifted 2-3 cm
   could catch the shelf over it on the way out. Recommendation: the retreat line at the lift's
   height is enough for the demo items; model the item as a box on the hand if a tall one is
   chosen.
1. **The chair's footprint** on the demo chair: gen_1_5's boxes, including the pilot's feet,
   until measured.
