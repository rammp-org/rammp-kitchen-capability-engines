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

| Topic             | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base for the code | PR #136's `fridge_peering_mode` (odom3d fridge front, base_shared.py, wrist_feed.py) + the twin fixes (tool offset, fridge/door obstacles in cuRobo via `set_obstacles`) + current `dev`. Branch `feature/11-shelf-view`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Fridge plane      | odom3d's fridge front, averaged over several frames when shelf view starts and then held fixed for the whole run (obstacles, views, item filtering all use the held front). No plane detector / `fridge_frame`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Items             | SAM 3 prompts for food container, cup, mug, can, each mapped to an item class (a mug is a cup; prompt words and classes are params). One Detect with all prompts finds what single-prompt calls find (abra/snorlax, 12-08); `cup` alone misses a black mug. Mask + wrist depth (aligned to colour, median of ~3 frames) gives each item's 3D centre, bottom height and size in `arm_mount`. Items outside the fridge body (in front of the held front, i.e. the door bins) are ignored.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Rows              | Group items by bottom height; items within `row_gap_m` (0.08) of each other share a row. Rows ordered top to bottom; items in a row left to right as the user sees them. Rows come from items, so there are no empty rows.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| First row         | The row closest to the arm.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Selection         | Exactly one selected item while a row is shown. Left/right only move the highlight and, with the digital pan, re-centre the crop on it (no arm motion).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Row views         | **(b) digital pan is the default** (`row_views: pan`), decided on the abra/snorlax timing of 12-08 (`rammp-demo-evidence/2026-12-08-shelf-view-timing/`): flick to arm moving with a plan per flick 813 / 1225 ms median / p90 (`go_to_ee_pose`), 649 / 975 ms (`go_to_joint_config`); a trajectory planned after the scan and only executed 157 / 400 ms, valid only while the arm sits exactly at a stored row pose; a crop of a stored frame ~100 / 167 ms. Rule: if a flick can't start the arm moving in under 0.5 s, take a good wrist image and pan within it. The scan is one overview (camera level, far enough back to see both shelves: 640x400 at 77.5 x 53.3 deg covers 1.61 d x 1.00 d at standoff d), one SAM 3 Detect, ~4-5 s; one view per row (~8 s) only when no overview plans. While choosing the arm is still: each row is shown in the scan image that shows it best, cropped to the image's aspect round the row (at most 3x zoom: items recognisable, labels not) and centred on the selected item; the boxes come from the scan's detect, no tracking. With `pan_live` the live frame is shown instead, the boxes and the crop reprojected on it every frame (the camera's pose at the frame's stamp), so the twitches show; the scan image when the frame or its TF is over `feed_live_max_age_s` (1 s: an old live frame with its own pose is self-consistent, the photo jumps by the twitch angle) old or a box leaves the frame, live again after 2 fresh frames in a row. Grab and exit are still planned moves. (a) arm moves stays behind the same interface (`row_views: move`): every row's view (camera level, centred on its items, at a standoff that fits them) and the row-to-row trajectories are planned right after the scan, so a flick only executes. |
| Pan twitch        | **On for the demo** (`pan_twitch: true`, Alex 12-08): on each selection the arm turns the wrist camera toward the item (30% of the way, at most `pan_twitch_max_deg` 4 deg, at `pan_twitch_speed` 15 deg/s, level) and holds it there; each goal precomputed after the look-at scan and checked once by cuRobo. With `pan_live` the feed shows the turn (the boxes and the crop reprojected every frame). Nothing moves with `allow_execute: false` (the action is refused).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Gestures          | Trigger on the push, not the release: a step fires when the dominant axis crosses 0.5; re-armed when the stick is back under 0.2. No auto-repeat. Pushing toward a side with no next item starts the exit countdown; 1.5 s held there exits; letting go cancels it. All thresholds are params.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Grab              | One button, "Grab". 12-08 evening (Alex): grab_mode "grasp", the default, grabs the item with the code that grabs it elsewhere (shelf_grab.py): a can or cup by #142's grab_can, a food container by #146's take-out, held lifted in the fridge for the joystick retreat (no home). 12-08 night, the chair: the can and the low cup were refused from the look-at, the nearest pre-grasp 122 / 126 deg away, after 44 / 47 s. The look-at (J1 12, J2 -106 deg) is folded back over the chair; every pre-grasp with #142's J2 \<= -40 has the shoulder swung round (J1 about 143, J5/J6 117-136 deg off), whatever the seed, stand-off or finger roll (offline on gen_1_5, `test_shelf_grab_libs.py`). The approach's straight line out of the look-at keeps its branch and lifts J2 to -47..-12: from there #142's cap still costs 89-116 deg, without it 24-50 deg, so `grab_pre_j2_max_deg` is 20 for the fridge. The 44 s was the GIL: #142's IK gives it up at every LAPACK call and the node's executor threads keep it (0.6 s alone, 46 s beside one busy Python thread), so the IK runs in a process of its own. grab_mode "view", the earlier design: planned move: camera level, centred on the selected item, `grab_standoff_m` (0.30) from its front. Ends with success; the selected item (class, 3D pose and size in `arm_mount`, wrist box, stamp, held fridge front) is in the action result and on a latched topic `~/selected_item`. The action is `sticky_followup` so the fridge stays selected.                                                                                                                                                                                                                                                                                |
| Exit              | Planned move to the home preset with the fridge obstacles; release the base; ENABLE driving once the stick is centred 0.5 s.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| UI                | The engine draws everything on the wrist feed it publishes (boxes, highlight, class labels, row label, hints, exit countdown, scanning animation, messages). The panel (capability_ui RunUI) carries Grab, Exit and Stop. The UI action is explicit: "Look Inside Fridge" with fixed params (no "a goal without execute executes" hack, commit 9873ab8).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Old paths         | `take_out` and free joystick teleop are not offered on the UI. Keep `peer` callable from the CLI only if it costs nothing; delete what the new flow does not use.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Reach             | If views are hard to plan, the fix is parking the chair further right/back, not loosening obstacles.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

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
the stick drives the wheels as usual, forward and back only. After the chair run that evening
(the arm folding back toward the user), the arm rides with the chair, its joints held, and the
chair stops by itself with the gripper at the pre-grasp distance. A last look refines the grasp
point and the grab runs from there. The retreat backs the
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

- **The move:** ONE joint trajectory runs it by itself: the joints the sim's IK gave every 2 cm
  of the line (the corridor check's, unwrapped: each free-spinning joint the short way from the
  last), linear in joints between them, min-jerk along the line with the tool at most
  `approach_speed_mps` (0.10 m/s) and no joint past 0.5 rad/s (`base_follow.line_joint_path`).
  What the checks saw is what the arm runs: a5edf33's `ee_twist` stream of the same line took
  the elbow its own way (half_arm_2 2.5 cm from the forearm box where the check saw 5.2 cm, and
  J5 and J7 26 deg off at the end). Exit, or the stick held sideways, stops it where it is
  (the driver's monitor) and it backs out along the same joints (`base_follow.back_along`).

- **When the line can't be followed** (the sim's IK loses it, a low item: the elbow folds to its
  limit; or it passes over the user's forearm): ONE move to the same intermediate pose instead,
  to the joints of a local IK goal on the look-at's branch, by the first of these that clears
  the fridge, the seat, the person and the forearm on the sim every 2 deg: cuRobo's
  `plan_to_joints` (it has no forearm), else the clearest of `base_follow.joint_paths` (a joint
  line, or some joints first, then the rest: J2 and J6 first kept the twin's elbow 5.2 cm off the
  forearm, as at the look-at, where the line passed at 2.4). None: refused, nothing moved, "Can't
  reach without passing over your arm" on the panel. Before 12-08 it was ONE planned move to the
  same intermediate pose, the level look-at's pattern
  (`level.plan_lookat`: a local IK goal from the arm's joints, `plan_to_joints`, J7 turned per
  waypoint so the camera doesn't roll; never cuRobo's own IK: no local goal refuses; not
  HOLD_LEVEL, which refuses the pitched start). The 180-degree guard, the ride check seeded at its
  joints,
  and the way back is a planned move to the look-at's joints. The log says which path was used.

- **Replayed on gen_1_5 (12-08 chair, the levelled look-at end from home):** the can's 40 cm line
  is followable; its intermediate is 70 deg from the look-at end (J6 -73 to -3) and #142's
  pre-grasp 65 deg from there. The low cup's line breaks at 27%, and there is no IK at all for
  its intermediate (0.60, 0.06, 0.20 m, the tool pitched 24 deg down) with or without the J2
  cap: refused, nothing moved. With the grasp's own orientation an intermediate exists 125 deg
  away, but #142's pre-grasp from it is 148-157 deg: the low shelf needs another look pose.

### 2. The chair

- **The arm rides with the chair** (`ApproachViews.drive_in`, chair 12-08). After the
  intermediate the arm holds its joints: no stream and no odometry compensation, the driver
  holding them. The gripper moves toward the item as the user drives. (Before 12-08 the gripper
  was held fixed in the room, so the arm folded back toward the user as the chair closed in.)
- **The stick drives the chair as in ENABLED** (`approach.ChairDrive`): `approach.stick_twist`
  on the MIB's active profile, the same speed for the same stick (LOW: full stick 0.35 m/s),
  capped at 0.15 m/s near the fridge. Turning is ignored: the corridor is checked straight ahead.
  The twist goes out at 20 Hz on `/base/setpoint/twist` with SharedBase's token: in SHARED the MIB
  drives on twists only and the joystick itself commands nothing.
- **Where it stops** (the chair's travel `b` from where the drive-in started): at `b_ready`, the
  gripper `approach_pregrasp_m` (0.10 m) from the grasp point (`approach.pregrasp_b`), where #142's
  pre-grasp starts; or nearer, as the limits below allow. Then #142's planned move to the
  pre-grasp covers the rest (logged: "N cm short of the pre-grasp distance").
  - The grab's window (`approach.chair_window` on `shelf_grab.can_reach`: the item no nearer the
    arm than the grab reaches) and the chair's room, at most `approach_base_max_m` (0.40).
  - Contact: where the arm, its joints held, comes within `approach_corridor_clear_m` of the
    fridge's boxes (`approach.ride_check` on the sim, 1 cm steps, to 3 cm past where it stops;
    the user and the seat by the body check's distances, below), or where the grab's planner
    would refuse to start from the held joints (`shelf_grab.start_check`: cuRobo's spheres
    `world_padding` (0.02 m) off the boxes the grab gives it, cuRobo's own start test, the
    shelves under and over the item included; the spheres reach up to ~5 cm past the gripper's hull, twin 12-08: the hull 49 mm
    over the shelf, cuRobo's start 15 mm into it). There `chair_fence.allowed_speed` caps the speed by the
    distance left, its lag (odometry's age and the twist in flight) and `MARGIN_COLLISION_M`, so
    it stops short even if the twist is its last. Under that clamp `chair_fence.ramp_speed`
    slows the command down ahead of it, so the chair eases into the stop instead of being cut
    from full speed to 0 (the twin 12-08: cut at 23 cm, stopped 5 cm short).
  - Stopped at either while the stick is held forward, it stays stopped (no creeping on). Let
    go and pushed again, it may creep a little closer: each twist is still safe as the last.
    Pulled back, it brakes to stop where the drive-in started; pulled back there: back to the
    look pose, choosing again.
- **"Grab ready"** once the chair is within `approach_grab_ready_m` (3 cm) of where it stops, or
  has stopped at either stop, with the grab reaching from there (`b_need` on) and the chair still;
  the panel adds how much closer a new push may get, if any. Until then the screen says "Drive
  forward: N cm"; stopped short of where the grab reaches, "Stopped short of the cup" (a new push
  may get N cm closer) or "Can't get closer".
- **Refused before anything moves** when the grab reaches the item only with the chair past the
  pre-grasp distance, or the arm riding in would meet the fridge first; the log says which.
- **A hard stop** (chair 12-08: the chair drove 21 cm against a 15 cm limit). Both stops clamp
  the commanded speed with `chair_fence.allowed_speed` on raw odometry: the chair stops short of
  them even if the twist is its last (odometry's age, the MIB's pipeline, 0.3 s of wheel lag, the
  300 ms twist timeout, braking at 0.4 m/s²). On the MIB's LOW model (`test_approach.py`, from
  `test_chair_fence.py`) at full stick it stops 1.2-1.4 cm short of the pre-grasp distance, and
  never past it whenever the node's twists stop.
- **The chair's room** (`approach.chair_room`): its footprint, `approach_chair_boxes_m` (gen_1_5's
  boxes from `base_close`; the footrest reaches x 0.27 in `arm_mount`), is kept
  `approach_chair_margin_m` (0.08) off the cabinet's face frame and the open door's footprint,
  both built from the obstacle parameters. A chair turned more than `approach_max_yaw_deg` (15)
  from the front may not drive at all.
- **Stops** (the chair zeroed, the arm holding, the run ends): stale odometry, losing SHARED, a
  force change on the gripper over `approach_force_stop_n` (12 N: it met something), a joint
  moving more than 0.5 deg, a cancel.
- **The aim before the last look** is only a small turn by the arm chain's local IK (at most 10
  deg of camera and 12 deg of any joint, one min-jerk joint move), or none. Never a cuRobo plan or
  cuRobo's own IK: on the chair 12-08 the aim from a folded arm (J4 at -142 deg) fell back to
  cuRobo's IK and came close to the user.

### Collision safety without planning per input

- **Checked once, before anything moves,** on the shared sim (`base_follow.SimCorridor`, the
  fridge's boxes from `obstacles.fridge_boxes` including the open door), seeded at the look pose's
  joints:
  - the intermediate (`approach.corridor`): IK every 2 cm along the line, each step continuous and
    within the 180-deg guard;
  - the ride (`approach.ride_check`): the line's end joints held while the chair closes in, every
    1 cm of `b`, against the fridge's boxes moved `b` toward the arm, and in cuRobo's spheres
    against the grab's own world (`shelf_grab.start_check`), so the chair never stops where the
    grab's first plan would be refused.
    Every configuration needs `approach_corridor_clear_m` (0.02 m) from every box, the door
    included. A failure refuses the grab; nothing has moved.
- **Every arm move is body-checked** (`move_guard`: the session runs on a `GuardedArm`). Its whole
  joint path, at least every 2 deg, must keep every link past the shoulder 10 cm from the user's
  boxes as written (`body_layers.PERSON_CLEAR_M`; home is 10.6 cm from the lap, 8.6 from the
  padded lap), 1 cm from the seat's boxes as cuRobo pads them, and `approach_forearm_goal_min_m` (4.5 cm)
  from the user's near forearm and hand (`approach_forearm_box_m`: 37 x 9 x 8 cm on the near
  armrest pad, as the twin measures it; cuRobo's person layer has no arms). That floor is the
  one rule: every move keeps it, and so every goal (the look-at, the aim, the intermediate, the
  pre-grasp, the carry, home) is at least that far; a move that starts nearer (where the arm is,
  which the user has accepted) comes no nearer than its start less 5 mm. A near goal makes no
  allowance of its own (64df8af's look-at candidate 5, J1 held: 1.9 cm from the forearm), and a
  look-at further off never makes later moves harder (twin a11a104: the look-at 8.2 cm off made
  the elbow-up paths to the intermediate need 7.7 cm, and they were refused at 7.5). Twin 12-08 chair repro: the line out passed the elbow 2.4 cm over
  it, and its reverse the same. Too close: refused, nothing
  sent. The intermediate's line, the aim, cuRobo's plan to #142's pre-grasp (a candidate too close
  is passed over), #142's push and raise (their predicted joints; a stream opens only after its
  prediction passed), the back-outs and the carry are all checked. The pre-grasp's elbow decides
  whether the line after it clears the lap (half_arm_1 turns with J1 toward it), so the pre-grasp
  is chosen for the whole line, not just the move to it: the can's candidates (`pick_pre`, up to
  10 per stand-off) by the guard's measure of the pre-grasp, the push and the raise, those under
  the rules dropped before any plan, the rest from the most clearance (twin run 27, 229d2a3: the
  nearest three leaned to 9.7-9.9 cm, the next 11.1); the take-out's (`BodyAwareApproach`)
  by #146's own line in, lift and withdrawal from cuRobo's IK goal, else from other elbows of the
  same pose (twin run 28, 7e6f540: the goal 10.8 cm off, the line in 9.6). The take-out's
  planned paths are checked by the guard's rules before anything moves. Every move is logged with its
  kind (stream, plan, aim, back-out, relief, line), start and end joints and least distance to the
  user, so a run can be replayed. `go_to_ee_pose(s)`, `go_to_preset` and other moves the driver
  plans unseen are refused. A plan from cuRobo's own IK (`plan_to_pose`) is checked like any
  other, whole, as it is sent, and logged "(cuRobo IK goal, checked)": nothing moves unchecked.
  The guard covers the whole session from the look-at on (`ApproachViews` wraps the views' arm
  when it is made). The look-at's goals stay on the start's elbow branch (`Level.goals`): the
  local IK with J1 held where the arm has it (weight 1000, a null-space pull 0.1), from the start,
  from `home_joints_rad` and from `lookat_seed_joints_rad` (the c904d3b look-at, 80 mm from the
  armrest bracket), then the plain local IK; a goal too near the user, or under 4.5 cm from the
  forearm, is dropped before it is planned. Every candidate's goals are ranked together: those at least 1 cm past the
  forearm's floor (5.5 cm) by the least camera shift (to the cm: twin runs 31 and 33, one park,
  ranked candidates 4 and 6, both 0.05 m, in opposite orders), then the least joint travel (the
  forearm further off does not rank); the rest after them, the furthest from the forearm first. The
  chosen goal's distance to the forearm is logged. For each in turn, the first path that passes
  the body check is run, exactly as checked: cuRobo's `plan_to_joints` to it, else a joint path
  to it clear of the fridge's boxes; then cuRobo's own IK's plan at each candidate. Twin 64df8af:
  the plain local IK swung J1 from 27 to about 10 deg for all 13 candidates, half_arm_2 39.5 mm
  inside the armrest bracket, all refused. Twin a11a104 ranked by the forearm alone and took
  candidate 10 (the camera 10 cm to the hinge side, 8.2 cm from the forearm): the line to can_1
  passed the door at 1.0 cm and every planned move came within 2 cm of it. Now (gen_1_5,
  `test_body_layers.py`): candidate 4 (5 cm shift, J1 held, 22 deg), 6.9 cm from the forearm and
  57 mm from the bracket; candidate 0's goals are 4.6 and 5.3 cm from the forearm; candidates 1,
  3, 5 and 7 (1.4 to 3.9 cm) are dropped. From candidate 4 the line to can_1 is clear and passes
  the guard. Should the line and every planned move to the intermediate, or the ride with the
  chair, still be refused for the fridge's boxes, the arm goes back once, by a checked joint plan,
  to the best-ranked goal of another candidate no more shifted (a tie included: twin run 28,
  candidates 4 and 6 both 0.05 m, the ride from 4's line refused at the door, 6's line clear in
  run 26) and the approach starts again from there (logged). Before that, at Grab, before
  anything moves (with the chair driving in): the line and the ride are checked on the sim from
  this look-at and from each tied one, and the arm goes first, once, to the one the chair goes
  deepest from (by 1 cm or more), since the look-at is chosen before any item is known and the
  ride's depth decides how far the pre-grasp move reaches back toward the lap (twin run 33:
  candidate 4's ride stopped at the door with the chair 16.1 cm in and every pre-grasp was 9.5 to
  9.8 cm from the lap; run 31, candidate 6 at the same park, 28.1 cm). The pan twitches are checked; home is cuRobo's `plan_to_joints` to `home_joints_rad`, checked, instead of the
  driver's preset; the back-off is to a local IK goal. Every path is checked with its
  free-spinning joints stepping the short way from point to point, as the driver turns them, and a
  step near half a turn (over 170 deg) is refused (twin c904d3b: the sim's IK gave the line's end
  J3 as +3.0149 for -3.2683, and the check swept J3 +330 deg through the person).
- **At run time** the move to the intermediate stops (the arm holds) on a 12 N force change
  (then 0.5 s of it back), when `/ee_state` goes stale or SHARED is lost, or when the driver
  aborts it; a path turning a joint more than `approach_max_joint_turn_deg` (120) is refused
  before it is sent.
- **Not modelled:** the shelves inside the fridge. The line stops outside the front.

### 3. The last look, and 4. the grab

- **Grab** (offered once "Grab ready"): the held front and the item are moved by the chair's
  travel, as the arm now sees them. Then the wrapped views' `refine_item(item)` (the grab
  branch's: a fresh wrist SAM 3 detection with depth, the class and position checked) returns
  the refined item or `None`. Then the views' `grab(item)` (`shelf_grab.grab_selected`, #142's
  can or #146's take-out) plans from the current pose.
- **A refusal** (the last look or the grab; nothing moved): the chair reverses home by itself,
  then the arm goes back along the line's joints to the look pose, and the pilot chooses again.
- **The grab** ends holding the item, lifted, in the fridge. Then the retreat.

### The cup (12-08 night)

Alex: the cup is the drinking task's (a white tumbler with black straps, a blue handle and a bent straw), grasped by its
handle with the drinking task's own code, from shelf view's own look and wrist camera; after the grab it is held like
a can (the retreat, then the carry to home's tool point). `cup_grab.py` runs `rammp_drinking` (40697ba) as a library:
its `handle.find` on one SAM 3 segmentation with its handle prompts at the last look (masks off a ring 3-15 cm round
the selected cup dropped: the blue bowl), its `grasp_poses` with Snorlax's site values, and (12-09, Alex: "the same
offsets and the same motion as the rammp-drinking task, the motion that fully captures the handle") its pick's own
steps on our arm (`actions._insert`, `_open_in_handle`, `_seat`, `_reseat`, `_seat_fail`, `_lift_still`,
`check_held`, pick_up's hold loop): a cuRobo plan to drinking's pre (14.5 cm in front of the window; drinking's 20 cm
hover over it and the straight down are left out: the shelf over it), into the window fast to 3 cm short of the
handle's face and then at 10 mm/s under the arm's force estimate (2.5 N stops it and backs out), the fingers opened to
0.0 slowly (their outer faces lock on the window's posts), the seat judged by drinking's bands and retried as drinking
retries it (closed and opened in place, then 4 mm deeper or shallower), straight up `grab_cup_lift_m` (not drinking's
0.30 m). Each line is planned by our dense IK and checked against the fridge, the shelves, the cup and the user as it is
sent (`cup_grab._DrinkArm`). A cup with no handle seen is refused (no can grasp for a cup).

**The cup's heights**: the cup in use as rammp-drinking's `docs/snorlax-site.md` measured it on 12-07 (the wrist
camera's depth, over the table): the rim 0.144 m, the handle frame's top bar 0.111-0.128 m, the window's centre 0.058 m
and 0.0853 m left of the axis, the window 107 x 64 mm, the bent straw's end 0.164 m and 0.123 m out from the axis. The
defaults: `grab_cup_handle_above_bottom_m` 0.058, `grab_cup_height_m` 0.170 (drinking's own `drinking.mug.height_m`:
the straw's end plus 6 mm). The grasp follows the handle as drinking's finder sees it; the heights set Grab ready's
room over the cup, its grasp point before the look and the cup's box in the checks (its body to the scan's top, at
least the top bar; the straw a box on to `grab_cup_height_m`, 0.127 m out on the side away from the handle). Each grab
logs the window's height it measured over the scan's bottom next to the parameter.

**Staging** (Alex, 12-08 night; 3.5 cm moved to 6 cm after the twin's first cup run): the cup on the **top shelf**,
its axis **6-10 cm right of the fridge's centre**, its **handle pointing left** as the user sees it (the window facing
the arm), turned at most 5 deg clockwise or 35 deg anticlockwise (seen from above) from that, the door open 95 deg; at
least 0.20 m from its shelf to the next one. The chair stops where the grab finds a way in (`cup_grab.chair_stop`).

**Twin 12-08 (f316e0a), the cup 3.5 cm right, the chair 31 cm in:** handle.find placed the window (SAM 3 0.90, yaw
-0); three arm shapes were cuRobo's GRAPH_FAIL, the goal on the door, the fourth had the forearm 66 mm in the door.
3.5 cm was the true-size edge alone (10 mm at about 3.4 cm), and the chair as deep as it rode. Re-measured with the
grab's own checks (`cup_grab.feasible`: its 27 seeds and 12 nearest shapes, the true-size lines, cuRobo's goal test in
its spheres with its 20 mm padding, the body check), the cup 12 cm behind the face; the reach is the grasp point's
level distance from the arm's base:

| The cup's axis, right of centre | Reach 0.95-0.80 (chair 0-15 cm) | 0.75 (20 cm)     | 0.70 (25 cm) | 0.65 (30 cm)       |
| ------------------------------- | ------------------------------- | ---------------- | ------------ | ------------------ |
| 2 cm                            | refused: the door               | refused          | refused      | refused            |
| 3.5 cm                          | refused: cuRobo's goal, -3 mm   | refused (cuRobo) | refused      | refused            |
| 5 cm                            | refused: cuRobo's goal, 12/20   | refused (cuRobo) | refused      | refused            |
| 6 cm                            | fits                            | fits             | fits         | refused: door, lap |
| 8 cm                            | fits                            | refused: lap     | refused: lap | refused            |
| 10 cm                           | fits to 0.85; 0.80 the lap      | fits             | refused      | refused            |

So: 6 cm right, and the chair no deeper than about 25 cm; `chair_stop` finds that depth on the real front. The window's
height the twin measured (0.046 m over the scan's bottom, against 0.058) is the scan's bottom reading 12 mm high: the
grasp follows handle.find's window, so it moves nothing; the cup's box starts 12 mm high and the shelf box under it
too (the shelf from the lower of the scan's and the last look's bottom): 12 mm less room under the gripper, which
stays 35-45 mm off it in the checks (45-56 mm offline). Only the log's number and that margin change.

Why, measured offline (gen_1_5, the 2F-85's and the arm's meshes in PyBullet, drinking's grasp poses; the chair's
12-08 front, 0.45 x 0.84 m, the door hinged left, the top shelf 0.095 m over the front's centre (0.285 m to the
ceiling), the floor 0.38 m under it; the drive-in 10-30 cm; 1 cm from the fridge, no contact with the cup, 10 cm from
the user's boxes):

| Case (the 12-07 cup)                                    | Result                                                                           |
| ------------------------------------------------------- | -------------------------------------------------------------------------------- |
| fridge floor, door 95 deg (every drive-in, depth, side) | refused: every arm shape clear of the user has the forearm 2-17 cm in the door   |
| fridge floor, door folded flat (180 deg)                | fits with the cup at or right of centre; 6 cm left: the gripper in the left wall |
| top shelf, door 95 deg, cup 6 cm right of centre        | fits: 35 mm from the door's bins at yaw 0                                        |
| top shelf, door 95 deg, cup at the centre or left       | refused: the gripper beside the handle 23-76 mm into the door's bins             |
| handle yaw (top shelf, 6 cm right, 20 cm drive-in)      | fits +35 to -5 deg; -10: 5 mm from the door; -15 and beyond: 3-11 cm into it     |
| room from the cup's shelf to the next one               | 0.20 m: 0.170 lifted 2 cm with 1 cm to spare; the arm's top then 1.6 cm under it |

**The CAD cup (an alternative, the twin's).** rammp-feeding's CAD (`sim/assets/cad`, `cup_body_upright`,
`cup_holder_upright`, `cup_straw_bracket_upright`) is another cup (snorlax-site.md: the black tumbler's). Measured
from the meshes: radius 0.037 at the bottom to 0.0444 under the lid, the lid 0.205 m, the straw's top 0.270 m and its
end 0.127 m out, the window 0.098-0.206 m (its centre 0.150 m), 107 x 64 mm, 0.0853 m left of the axis, the top bar to
0.217 m. For it set `grab_cup_handle_above_bottom_m` 0.150, `grab_cup_height_m` 0.270 and `grab_cup_reach_min_m` 0.82,
and stage it on the **floor**, at least 6 cm right of centre, handle left, door 95 deg. The same checks (the reach is
the grasp point's level distance from the arm's base; the straw a box):

| Case (the CAD cup)                                | Result                                                                                                   |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| top shelf, any side or reach                      | refused: the straw lifted 2 cm is 5 mm into the ceiling; the arm is 13 mm under it                       |
| floor, door 95 deg, 6-9 cm right, reach 0.83-0.95 | fits: 35 mm (6 cm right) and 65 mm (9 cm right) from the door                                            |
| floor, door 95 deg, 6 cm right, reach 0.81        | refused: the wrist 7 mm into the door; at reach 0.79 61 mm, 0.75 130 mm                                  |
| floor, door 95 deg, 3 cm right (reach 0.85)       | refused: 6 mm from the door on the way out; at the centre 20 mm into it                                  |
| floor, door folded flat (180 deg)                 | fits at the centre (reach 0.65-0.85) and 6 cm right (0.75-0.85); 6 cm left: the gripper in the left wall |
| handle yaw (floor, 6 cm right, reach 0.85)        | fits +35 to -5 deg; -10: 0 mm from the door; -15: 35 mm into it, -20: 70 mm                              |
| room from the cup's shelf to the next one         | at least 0.30 m: the straw's top (0.270 m) lifted 2 cm with 1 cm to spare                                |

Not yet run: the twin, the arm.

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
  Alex: "let the user drive gently if they want"). At the same time the arm takes the item to
  home's tool point, level (`_carry_move`). The tool goes there on a straight line, turning about
  the vertical, with its tilt as now at every knot (`level_carry`: the arm chain's local IK from
  knot to knot, a knot every 5 mm and 1 deg). Turns of 0, -15, +15, -30 ... 180 deg are tried in
  that order, and the first path that passes the body check runs. Else the joint line to one of
  those goals, if the item stays within 10 deg of its tilt and the line passes. Neither: the arm
  holds the item where it is. Keeping the tool pointing into the fridge, as before, put the wrist
  beside the user at home's tool point (twin park sweep 7e6f540: torso -3.9 cm; run 33: forearm
  1.9 cm). Offline from the same starts, a turn of -75 and -15 deg toward the arm's side clears
  (person 10.8 and 10.5 cm, forearm 7.6 cm, tilt 0.0 deg; `test_carry_libs.py`). cuRobo's
  `plan_to_joints` is no longer tried: it holds no tilt. When the carry is refused, shelf view's
  home still runs. It is body-checked but not levelled, and it logs how far the item will be
  tilted at home (86 deg from those starts). Driving is handed back (ENABLE)
  once the arm's move has ended and the stick has been centred `CARRY_CENTRED_S` (0.5 s). The
  chair is never stopped just to switch.
- **Exit during the carry:** logged only. The arm's move can't be stopped short of a cancel, so
  the arm finishes it while the chair keeps following the stick. A cancel stops the chair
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

| Stage                           | Exit (held sideways 1.5 s, or the Exit button)                                                  | Stop, cancel, e-stop, lost SHARED, any stop above                                                           |
| ------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| The check (nothing moved)       | the pilot is back to choosing                                                                   | the arm holds where it is                                                                                   |
| To the intermediate (by itself) | stops where it is, backs along its joints to the look pose at 0.05 m/s, then home and hand-back | the trajectory is cancelled (the driver stops and holds the arm); no hand-back                              |
| The drive-in                    | the chair reverses home by itself, the arm back to the look pose, then home, hand-back          | zero twists at once (5x), and the MIB stops the chair 300 ms after the last twist; then the release to IDLE |
| Pulled back with the chair home | back to the look pose; choosing again                                                           | as above                                                                                                    |
| The last look and the grab      | as for the grab routine                                                                         | its own contract: the arm holds, the gripper as it was                                                      |
| Retreat with the item           | the chair backs on the stick; in the carry, logged only (the arm finishes its move)             | as above                                                                                                    |

Every way out of the loop zeroes the chair before anything else (`finally`). A cancelled
trajectory leaves the driver holding the arm. Driving is handed back only after an exit, with the arm home and the stick
centred.

### What the UI shows

- **To the intermediate:** "Cup: moving to it", the hint "hold \< or > to exit", Exit.
- **The drive-in:** "Cup: drive up to it"; the banner "Drive forward: N cm", "Grab ready",
  "Stopped short of the cup" or "Can't get closer to the cup"; hints "^ drive forward", "v back", "hold \< or > to exit". The panel
  shows Exit, and Grab once ready.
- **The grab:** "Cup: reaching in", "Cup: closing on it", "Cup: lifting it".
- **The retreat:** "Cup: backing out", "Pull the joystick back to back the chair out with the
  cup", then "Cup: carrying" while the arm comes home. Arm only: "Cup: bringing it out".
- **A refusal:** back to choosing, the reason on the feed and the panel for 5 s
  (`Settings.refusal_s`): "Can't reach without passing over your arm" (the user's forearm),
  "Can't reach without coming too close to you" (the person or the seat), else "Can't reach the
  cup"; the full reason is logged and in `grab_why`.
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
