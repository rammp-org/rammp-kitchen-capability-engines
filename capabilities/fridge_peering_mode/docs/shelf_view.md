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

## Decisions

| Topic             | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base for the code | PR #136's `fridge_peering_mode` (odom3d fridge front, base_shared.py, wrist_feed.py) + the twin fixes (tool offset, fridge/door obstacles in cuRobo via `set_obstacles`) + current `dev`. Branch `feature/11-shelf-view`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Fridge plane      | odom3d's fridge front, averaged over several frames when shelf view starts and then held fixed for the whole run (obstacles, views, item filtering all use the held front). No plane detector / `fridge_frame`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Items             | SAM 3 prompts for food container, cup, mug, can, each mapped to an item class (a mug is a cup; prompt words and classes are params). One Detect with all prompts finds what single-prompt calls find (abra/snorlax, 12-08); `cup` alone misses a black mug. Mask + wrist depth (aligned to colour, median of ~3 frames) gives each item's 3D centre, bottom height and size in `arm_mount`. Items outside the fridge body (in front of the held front, i.e. the door bins) are ignored.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Rows              | Group items by bottom height; items within `row_gap_m` (0.08) of each other share a row. Rows ordered top to bottom; items in a row left to right as the user sees them. Rows come from items, so there are no empty rows.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| First row         | The row closest to the arm.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Selection         | Exactly one selected item while a row is shown. Left/right only move the highlight and, with the digital pan, re-centre the crop on it (no arm motion).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Row views         | **(b) digital pan is the default** (`row_views: pan`), decided on the abra/snorlax timing of 12-08 (`rammp-demo-evidence/2026-12-08-shelf-view-timing/`): flick to arm moving with a plan per flick 813 / 1225 ms median / p90 (`go_to_ee_pose`), 649 / 975 ms (`go_to_joint_config`); a trajectory planned after the scan and only executed 157 / 400 ms, valid only while the arm sits exactly at a stored row pose; a crop of a stored frame ~100 / 167 ms. Rule: if a flick can't start the arm moving in under 0.5 s, take a good wrist image and pan within it. The scan is one overview (camera level, far enough back to see both shelves: 640x400 at 77.5 x 53.3 deg covers 1.61 d x 1.00 d at standoff d), one SAM 3 Detect, ~4-5 s; one view per row (~8 s) only when no overview plans. While choosing the arm is still: each row is shown in the scan image that shows it best, cropped to the image's aspect round the row (at most 3x zoom: items recognisable, labels not) and centred on the selected item; the boxes come from the scan's detect, no tracking. The live frame, cropped the same way, is shown while the camera is where that image was taken. Grab and exit are still planned moves. (a) arm moves stays behind the same interface (`row_views: move`): every row's view (camera level, centred on its items, at a standoff that fits them) and the row-to-row trajectories are planned right after the scan, so a flick only executes. |
| Gestures          | Trigger on the push, not the release: a step fires when the dominant axis crosses 0.5; re-armed when the stick is back under 0.2. No auto-repeat. Pushing toward a side with no next item starts the exit countdown; 1.5 s held there exits; letting go cancels it. All thresholds are params.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Grab              | One button, "Grab". 12-08 evening (Alex): grab_mode "grasp", the default, grabs the item with the code that grabs it elsewhere (shelf_grab.py): a can or cup by #142's grab_can, a food container by #146's take-out, held lifted in the fridge for the joystick retreat (no home). grab_mode "view", the earlier design: planned move: camera level, centred on the selected item, `grab_standoff_m` (0.30) from its front. Ends with success; the selected item (class, 3D pose and size in `arm_mount`, wrist box, stamp, held fridge front) is in the action result and on a latched topic `~/selected_item`. The action is `sticky_followup` so the fridge stays selected.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Exit              | Planned move to the home preset with the fridge obstacles; release the base; ENABLE driving once the stick is centred 0.5 s.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| UI                | The engine draws everything on the wrist feed it publishes (boxes, highlight, class labels, row label, hints, exit countdown, scanning animation, messages). The panel (capability_ui RunUI) carries Grab, Exit and Stop. The UI action is explicit: "Look Inside Fridge" with fixed params (no "a goal without execute executes" hack, commit 9873ab8).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Old paths         | `take_out` and free joystick teleop are not offered on the UI. Keep `peer` callable from the CLI only if it costs nothing; delete what the new flow does not use.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Reach             | If views are hard to plan, the fix is parking the chair further right/back, not loosening obstacles.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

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

## Approach and retreat (design, 2026-12-08)

Alex, 12-08: the pilot picks an item, the gripper goes onto a straight line to it, and the joystick
moves the gripper along that line, toward or away. Near the arm's reach the chair drives forward
and the arm is corrected by odometry. When the gripper is close, Grab fires the grab routine. The
retreat is the same thing in reverse. Behind `approach_enabled`, which defaults to false. The code
is in `approach.py` (pure), `base_follow.py` (the loop and the views wrapper) and a short hook in
`node.py` and `shelf_view._grab`.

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

### The line

- **Where:** through the selected item's grasp point (its centre's lateral position and height,
  plus `approach_height_offset_m`, at its face). It runs along the **chair's forward axis**
  (`base_link` x, level, from TF `approach_base_frame` -> `arm_mount`), not along the fridge's
  normal. With the chair driving straight, the arm then moves along the line and never across
  it, so every arm configuration the approach can need lies on one line in `arm_mount`. Refused
  when the chair is turned more than `approach_max_yaw_deg` (15) from the front: "line it up
  square".
- **Its ends:** it starts with the tool `approach_start_out_m` (0.15 m) in front of the held
  front, or nearer the arm if that point is past the hand-off reach, so the arm alone can get
  there. It ends at the pre-grasp, `approach_pregrasp_m` (0.10 m) in front of the item's face.
  At the measured fridge (front at x 0.835) it runs from x 0.58 to 0.89-1.04 m, so 31-46 cm long.
- **Fixed in the room:** once the arm is at the line's start and still, the line and the tool's
  orientation are fixed in `odom` through the chair's pose. Each tick puts them back in
  `arm_mount` with the chair's estimated pose. The chair moving carries the arm, not the line.
- **The tool's orientation** is held: the wrist camera level and looking along the line (the
  same rotation as Grab's view), so the item stays centred in the feed.

### Streaming along it

- A single `ee_twist` stream for the whole approach. It ticks every 10 ms and the twist feeds
  back on `/ee_state`, so a stick input moves the arm on the next tick with no planning (R1; 18-31
  ms in the offline check).
- The stick's y sets the line speed: past a 0.15 dead zone, rescaled up to `approach_speed_mps`
  (0.10 m/s) at full stick, accelerating at 0.3 m/s². x is not used for motion. A stick pushed
  more sideways than forward commands no motion, and held sideways for 1.5 s it exits.
- The twist is the reference's speed along the line, plus the room's motion past the arm (the
  chair's speed and its turn rate at the target), plus 3/s x the tool's error. The reference
  never runs more than 2 cm ahead of the measured tool.
- **Why the heading is pulled 5x faster than in `base_close`:** with its 1.5 s heading lag, a
  chair drifting 3 deg put the gripper 3 cm off the line, about 1.2 m ahead of `base_link`. With
  0.3 s plus the turn-rate feed-forward it stays under 6 mm (unit test, worst-case drift).

### Collision safety without planning per input

- **When Grab is tapped,** cuRobo plans one move to the line's start, with the fridge's boxes.
  The plan is not run yet.
- **Then the corridor is checked once,** on the shared sim, seeded at that plan's end. IK runs
  every 2 cm along the line, checking for continuity and the 180-deg guard, up to
  `approach_reach_max_m`. For each of those configurations, the clearance to the fridge's boxes
  (`obstacles.fridge_boxes`) is checked with the boxes moved `b` toward the arm, for every chair
  travel `b` in 2 cm steps up to the chair's trim (the grab's reach window, below).
- **Every split is covered:** any arm/chair split of a point on the line is a checked pair, so
  approaching, retreating and any allocation in between stay inside the checked corridor. It
  needs at least `approach_corridor_clear_m` (0.02 m; cuRobo's padding is not in the sim).
- **If the check fails,** nothing has moved, the pilot sees "Can't reach the cup" and chooses
  again. If it passes, the planned move runs (`_execute`, with the 180-deg path guard).
- **At run time:** the stream stops (the arm holds, the chair gets zero twists) when the tool is
  3 cm off its reference, on a 12 N force change, when a joint has turned 120 deg in the
  approach, or when `/ee_state` or odometry goes stale.
- **Not modelled:** the shelves inside the fridge. The line runs at the item's centre height, and
  `approach_height_offset_m` lifts it.

### The hand-off to the chair: a trim

- **The window:** the grab routines (`shelf_grab.py`: #142's `grab_can`, #146's take-out) plan
  their own way to their pre-grasp. They reach an item whose grasp point is 0.70-1.15 m from the
  arm (`grab_reach_min_m`, `grab_reach_max_m`; nearer than 0.70 m the elbow can't fold for a level
  grasp).

- **What IK found** (12-08, 27 spots in the measured fridge): from the scan's park, most items are
  in reach. The back row needs the chair 5-10 cm closer. The low and middle shelves fall out of
  reach on the near side once the chair is 5-25 cm closer.

- **So the chair only trims** (`approach.chair_trim` on `shelf_grab.can_reach`, with the arm's
  base moved `b` along the chair's forward axis):

  - Already in reach: the chair never moves.
  - Too far: it drives the least `b` that brings the item in, plus `approach_trim_margin_m`
    (0.03). It never goes past the last `b` that keeps it in, past its room, or past
    `approach_base_max_m` (0.15).
  - No `b` works: refused before anything moves, with `can_reach`'s reason.

- **When the chair moves:** the tool's level distance from the arm's base axis is "near max
  range".

  - In the last `approach_blend_m` (0.05) before `approach_reach_handoff_m` (0.60 m), the chair
    starts, scaled up with the distance.
  - From there the tool goes only as fast as the chair carries it. The arm holds in `arm_mount`,
    so the chair's start-up lag stalls the gripper instead of overextending the arm.
  - Once the chair has its trim, the arm alone again, up to `approach_reach_max_m` (0.68 m).
  - At the corridor's end with the trim still short, pushing on drives the chair the rest while
    the tool holds still in the room (the arm draws back).

- **Chair speed:** up to `approach_base_speed_mps` (0.08 m/s; `base_close` ran at 0.10), ramped at
  0.08 m/s². The twist is sent at 20 Hz with SharedBase's token. The chair brakes in time: its
  speed is capped by the distance it has left and by its lag.

- **What else stops the chair:** its footprint, `approach_chair_boxes_m` (gen_1_5's boxes from
  `base_close`; the footrest reaches x 0.27 in `arm_mount`, the chair spans y -0.64 to 0.06), is
  kept `approach_chair_margin_m` (0.08) off two footprints, both built from the obstacle
  parameters:

  - the cabinet: its face frame `obstacle_cabinet_front_m` in front of the body;
  - the open door: its hinge is on the left as seen from the robot and it is open 95 deg, so its
    free edge stands out toward the robot on the left. At the measured fridge it covers y 0.19 to
    0.33 and x 0.36 to 0.81.

  The chair clears the door's side, and the cabinet leaves it 0.43 m, far more than any trim.
  With the hinge on the right, the door stands on the chair's side and the room drops to nothing
  (unit test).

- **The door and the forearm:** #146's take-out passes the forearm 3-5 mm from the door box in the
  fake-planner check. The corridor check's 2 cm (`approach_corridor_clear_m`) covers the whole arm
  against the door box on every arm/chair split of the line. It refuses a line that passes closer
  before anything moves.

### Grab

- **When it's offered:** Grab is on the panel and "Grab ready" is on the feed once all three hold:
  - the tool is within `approach_grab_ready_m` (0.03) of the corridor's end (the pre-grasp, or as
    far as the arm and the trim take it);
  - the chair has its trim;
  - the chair is still.
- **What it does:** the wrapped views' Grab (`shelf_grab.grab_selected`, the other branch's) runs
  with the held front and the item moved by the chair's trim, as the arm now sees them.
  - The front stays moved for cuRobo's boxes until the chair is home.
  - The grab ends holding the item, lifted, in the fridge (neither routine goes home).
  - A refusal (nothing moved) backs the gripper out by itself, and the pilot chooses again.

### Retreat after the grab

- **Built.** After the lift, the retreat line runs from where the hand is, back along the chair's
  forward axis, to `approach_start_out_m` in front of the front, the hand's orientation held
  (`approach.back_line`).
- **It is checked first** like the approach (`approach.corridor_back`): IK from the arm's joints
  back to the line's start, every arm/chair split with the chair between its trim and home. The
  sim checks the hand; the item is not modelled.
- **Pulling back:** the arm alone backs the item out until the tool is `approach_clear_m` (0.08)
  out of the front. Then the chair reverses at up to 0.08 m/s with the arm holding, until it is
  back where it started (1 cm). Then the arm alone again, to the line's start.
- **Exit:** held sideways 1.5 s, it backs out by itself at 0.05 m/s.
- **The end:** shelf view goes home with the item (a planned move, the fridge's boxes where the
  chair now has them) and hands driving back once the stick has been centred for 0.5 s (R5). The
  run ends `grab`, with `grab.approach`, `grab.chair_moved_m` and `grab.retreat` in the result.

### Exit, cancel and stop, at every stage

| Stage                              | Exit (held sideways 1.5 s, or the Exit button)                                               | Stop, cancel, e-stop, lost SHARED, any stop above                                                           |
| ---------------------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Line check (nothing moved)         | the pilot is back to choosing                                                                | the arm holds where it is                                                                                   |
| Move to the line's start (planned) | as for any planned move: Exit waits for it                                                   | the driver cancels the move; the arm holds                                                                  |
| Approaching, the arm alone         | backs out by itself at 0.05 m/s along the line, back to the look-at, then home and hand-back | the stream closes (the driver holds the measured pose); no hand-back                                        |
| Approaching, the chair moving      | as above: the chair reverses to where it started first                                       | zero twists at once (5x), and the MIB stops the chair 300 ms after the last twist; then the release to IDLE |
| Pulled all the way back            | back to the look-at; choosing again                                                          | as above                                                                                                    |
| At the pre-grasp, Grab offered     | as above                                                                                     | as above                                                                                                    |
| The grab (#142 / #146)             | as for the grab routine                                                                      | its own contract: the arm holds, the gripper as it was                                                      |
| Retreat with the item              | backs out by itself, the chair home, then home and hand-back                                 | as above                                                                                                    |

Every way out of the loop zeroes the chair before anything else (`finally`). The stream's exit
then holds the arm. Driving is handed back only after an exit, with the arm home and the stick
centred.

### What the UI shows

- **The feed:** the title "Cup: 18 cm to go"; on the way out, "Cup: 12 cm to bring out".
- **Banners:** "Chair moving forward", "Chair backing up", "Can't get closer to the cup" and
  "Grab ready".
- **Hints:** "^ closer", "v back", "hold \< or > to exit"; the exit countdown is in the band.
- **No item boxes while approaching:** the boxes are placed in `arm_mount`, and the chair moving
  would put them off.
- **The panel:** "Push the joystick to move to the cup, pull it to back out", with Exit (and
  Stop). Once ready it says "Grab ready: press Grab to pick up the cup", with Grab and Exit. After
  the grab: "Pull the joystick to bring the cup out", with Exit.

### Open decisions

1. **How the chair is driven.**
   - Options: through SharedBase's token on `/base/setpoint/twist` (built: the base is already
     this node's in SHARED), or through `self.base` with `"base"` in `required_resources`
     (REVIEW_RULES A2).
   - The second changes what the orchestrator grants for every shelf-view run and sends an
     all-zero token. Its effect on the hand-back is unverified.
1. **The panel's first button.** "Grab" now starts the approach, and Grab again (when ready)
   grabs. Should the first one be called "Approach"?
1. **The retreat's corridor checks the hand, not the item in it.** A tall container lifted 2-3 cm
   could catch the shelf over it on the way out. Recommendation: the retreat line at the lift's
   height is enough for the demo items; model the item as a box on the hand if a tall one is
   chosen.
1. **The chair's footprint** on the demo chair: gen_1_5's boxes, including the pilot's feet,
   until measured.
