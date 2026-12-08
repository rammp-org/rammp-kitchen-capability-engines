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

| Topic             | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base for the code | PR #136's `fridge_peering_mode` (odom3d fridge front, base_shared.py, wrist_feed.py) + the twin fixes (tool offset, fridge/door obstacles in cuRobo via `set_obstacles`) + current `dev`. Branch `feature/11-shelf-view`.                                                                                                                                                                                                                               |
| Fridge plane      | odom3d's fridge front, averaged over several frames when shelf view starts and then held fixed for the whole run (obstacles, views, item filtering all use the held front). No plane detector / `fridge_frame`.                                                                                                                                                                                                                                         |
| Items             | SAM 3 prompts for food container, cup, can (prompt words are params). Mask + wrist depth (aligned to colour) gives each item's 3D centre, bottom height and size in `arm_mount`. Items outside the fridge body (in front of the held front, i.e. the door bins) are ignored.                                                                                                                                                                            |
| Rows              | Group items by bottom height; items within `row_gap_m` (0.08) of each other share a row. Rows ordered top to bottom; items in a row left to right as the user sees them. Rows come from items, so there are no empty rows.                                                                                                                                                                                                                              |
| First row         | The row closest to the arm.                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Selection         | Exactly one selected item while a row is shown. Left/right only move the highlight (no arm motion) unless the item is outside the current view.                                                                                                                                                                                                                                                                                                         |
| Row views         | Camera level, at the row's height, centred on the row's items, at a standoff that fits them; planned (cuRobo, with the fridge/door obstacles). The mechanism behind a row change is behind one interface: (a) arm moves, all row-to-row plans computed right after the scan so a flick only executes; (b) digital pan/zoom within one wrist image per row. Which one ships depends on the abra timing results (R1). Build (a) first, keep (b) possible. |
| Gestures          | Trigger on the push, not the release: a step fires when the dominant axis crosses 0.5; re-armed when the stick is back under 0.2. No auto-repeat. Pushing toward a side with no next item starts the exit countdown; 1.5 s held there exits; letting go cancels it. All thresholds are params.                                                                                                                                                          |
| Grab              | One button, "Grab". Planned move: camera level, centred on the selected item, `grab_standoff_m` (0.30) from its front. Ends with success; the selected item (class, 3D pose and size in `arm_mount`, wrist box, stamp, held fridge front) is in the action result and on a latched topic `~/selected_item`. The action is `sticky_followup` so the fridge stays selected.                                                                               |
| Exit              | Planned move to the home preset with the fridge obstacles; release the base; ENABLE driving once the stick is centred 0.5 s.                                                                                                                                                                                                                                                                                                                            |
| UI                | The engine draws everything on the wrist feed it publishes (boxes, highlight, class labels, row label, hints, exit countdown, scanning animation, messages). The panel (capability_ui RunUI) carries Grab, Exit and Stop. The UI action is explicit: "Look Inside Fridge" with fixed params (no "a goal without execute executes" hack, commit 9873ab8).                                                                                                |
| Old paths         | `take_out` and free joystick teleop are not offered on the UI. Keep `peer` callable from the CLI only if it costs nothing; delete what the new flow does not use.                                                                                                                                                                                                                                                                                       |
| Reach             | If views are hard to plan, the fix is parking the chair further right/back, not loosening obstacles.                                                                                                                                                                                                                                                                                                                                                    |

## Edge cases

- Scan finds nothing: say "Nothing to grab in the fridge", then exit.
- A row can't be planned: skip it, say "Can't reach the bottom row" (or which).
- An item missing on a re-detect: drop it, select its neighbour; a row that empties disappears.
- Base lost mid-run (user disabled from the HMI, e-stop): arm holds; no ENABLE.

## Done when

- Offline tests cover rows, gestures, item filtering, annotations and the exit/grab/stop state transitions.
- In the twin (gengar): 4 items on 2 shelves; scripted gestures drive a full session: scan, navigate every item,
  grab; and separately exit by holding past each edge, Exit button, Stop. Measured: scan time, flick-to-motion
  latency, min clearance; rendered video of each.
- On abra's RammpUI against the twin: the feed annotations, Grab/Exit/Stop work.
- `make check`, `make lint`, `make test-arm` pass. Deployment params listed for `rammp-deployments`.
