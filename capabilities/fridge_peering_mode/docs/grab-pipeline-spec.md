# Shelf view: one grab pipeline for every item (spec, 2026-12-09)

Alex's decisions after the 2026-12-09 robot session on snorlax. Base branch:
`feature/11-grab-pipeline` (local, from `feature/11-shelf-view-dev`). Every workstream below
branches from it, works in its own git worktree, and never moves the robot.

## What exists today (the base branch)

- Shelf view: look-at scan (SAM 3), the fridge front measured by SAM 3 and a depth plane, items
  as 3D boxes, the joystick picks an item, Grab runs `ApproachViews.grab` (`base_follow.py`).
- The can (`approach_direct`): a guided route recorded from Alex's hand-guided float demo
  (`DIRECT_PATH_Q`, 83 knots, arm frame) replayed with the chain's local IK, rolled level, to a
  stand-off in front of the can; it now ends on #142's own pre-grasp (`shelf_grab.can_pre_pose`)
  and #142's pre-grasp IK search is skipped (`presolve_here`). Then #142's streamed push, close,
  raise; straight out; level carry; home. If the can is past the route's reach, the chair's
  drive-in brings it in range (`_direct_drive`). Robot result: runs 17 and 24 grabbed and brought
  the can home.
- The float-demo correction: `grab_can_scene_offset_m` (in, left, up of the fridge front) moves the
  whole camera scene (the can AND the fridge model) for the can's grab, not the grasp alone.
- The cup: `cup_grab.py` (rammp-drinking's handle finder and grasp poses) via the old corridor
  approach (`_session`), slow. The container: `TAKE_OUT` route (microwave_grab's take-out).
- Collision model: fridge carcass and cabinet only. Shelves off (`model_shelves`), door off
  (`model_door`), per Alex: model only what has been seen to cause a collision.
- Debug: every scan writes its model and wrist still to `/tmp/fpm_model/<stamp>.json/.png`;
  `~/claude-scratch/shelf-view/render_model.py <stem> <out.png>` draws it.

## The pipeline (all three items, the same four steps)

1. **Instant move out.** On Grab the arm starts moving at once (target: first motion within
   200 ms of the press) from the fridge look to an extended pose in front of the fridge, the
   *pre-look pose*. No planning search at press time: a small, fixed set of joint-space routes
   (the guided route and its variants per shelf row and lateral bin), body-checked once and
   cached at scan time or at node start. If no cached route reaches the item's pre-look pose, step
   2's drive prompt runs before anything moves.
1. **Warm the item strategy while moving.** As soon as the move starts, the item's grasp strategy
   prepares in parallel: models loaded, wrist frames segmented as the camera approaches, the
   pre-grasp solved. If the pre-look pose can't be reached from where the chair is, the user drives
   (forward or back) with a guide on the feed: how far, which way, and where the chair should end
   relative to the fridge (ramms_ui_tools `parking` / `guides`; the existing `ChairDrive` and its
   fences do the stopping).
1. **The item's strategy picks it up.** Each strategy turns a detection into a grasp point plus a
   per-item offset learned from a float demonstration (see "Float offsets"):
   - **Can** (have it): the can's mask/box centre at `grab_can_height_frac`, plus
     `grab_can_scene_offset_m`; #142's push, close, raise.
   - **Drinking cup** (blue handle): rammp-drinking's handle centre and face normal
     (`rammp_drinking.handle.find`, already in `cup_grab.py`), plus a float-demo offset in the
     handle's frame; drinking's insert, open-to-lock, lift.
   - **Food container**: grab_container's fine-tuned YOLO brim detector (`grasp.detect_ring`,
     the `grabber` class; ultralytics on the Jetson GPU, see `grab_container/docs/interface.md`)
     finds the brim; take the brim point closest to the gripper, plus a float-demo offset;
     grab_container's own grasp from there.
1. **Back off with the user driving.** The moment the gripper closes on the item, hand the stick
   to the user (SHARED base, as the carry already does) and show on the feed how far they still
   have to back up before the arm homes; home starts by itself once the chair is far enough out
   (the fridge front clear of the arm's way home).

## Cross-cutting requirements

- Stop is immediate in every step (`ctx.checkpoint()` in every loop; no search without one).
- No step may refuse on a model margin the robot has shown to be wrong. Each refusal message says
  what to do (drive N cm, turn the cup, ...).
- Everything that moves the arm goes through the move guard (person 10 cm, seat 1 cm, forearm).
- Float offsets: a reusable tool, not ad hoc scripts: record `/joint_states` while the user floats
  the gripper to where the grasp should be (fault mode floats the arm on snorlax), compare with
  the strategy's planned grasp pose, write the offset to the item's parameter. The can's numbers:
  `[0.0, -0.023, -0.021]`. The cup's demonstration is in bag `jog4` (snorlax `/tmp/jogw/jog4`,
  `/tmp/jogw/jog4.npz`); its end pose was 4 cm short of, 4 cm left of and 15 cm above the mug's
  centre, and whether that pose is the pre-grasp or the grasp is still Alex's call.

## Workstreams

| WS  | Owner           | Branch / worktree                                                  | Scope                                                                                          |
| --- | --------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| A   | UI agent        | `feature/11-grab-pipeline-ui`, `~/code-stuff/fpm-ui`               | Adopt ramms-demo-ui-tools; tap a mask to select; correct labels; the drive and back-off guides |
| B   | pipeline agent  | `feature/11-grab-pipeline-core`, `~/code-stuff/fpm-core`           | Steps 1, 2 and 4, the strategy interface, the can on it; carry and back-out speed              |
| C   | cup agent       | `feature/11-grab-pipeline-cup`, `~/code-stuff/fpm-cup2`            | The cup strategy and the float-offset tool                                                     |
| D   | container agent | `feature/11-grab-pipeline-container`, `~/code-stuff/fpm-container` | The container strategy on the YOLO brim detector                                               |

### The strategy interface (B owns it; C and D build against it)

`fridge_peering_mode/strategies/__init__.py`:

```python
class GraspStrategy(Protocol):
    route: str                        # shelf_grab.CAN / CUP / TAKE_OUT
    def warm(self, item, front, cfg, wrist) -> None: ...      # step 2, in a thread; idempotent
    def pre_look(self, item, front, cfg) -> np.ndarray: ...   # the tool pose (4x4, arm frame) the move ends on
    def grasp(self, item, front, cfg, arm, ctx, log) -> dict: # step 3 from the pre-look pose;
        ...                                                   # GrabRefused if nothing moved
```

`wrist` gives the newest wrist colour/depth frame and its camera pose. C and D write
`strategies/cup.py` and `strategies/container.py` with offline tests (stored frames, fake arm);
B wires the registry and the can (`strategies/can.py`, today's `_direct` split up).

### A: UI

- Bring the shelf view feed onto `ramms_ui_tools` (`rammp-org/ramms-demo-ui-tools`, main): its
  style guide (`docs/STYLE_GUIDE.md`, Lexend, the colour roles), `boxes` for labels, `progress`,
  `guides`, and its feed process (`feedproc.FeedProcess`, `tune_malloc`): the feed's draw is
  50-60 ms median with 400 ms spikes today. Keep `annotate.py`'s frame layout unless the toolkit
  replaces it. Merge `feature/11-shelf-view-sparkles` (c0aebdf) if it still fits.
- Tap a mask to select an item (`taps`, example 01; `image_tapped` events reach engines through
  capability_engine on dev). Joystick selection stays.
- Labels say the grab an item gets, and only the real drinking cup reads "cup: blue handle": a
  blue handle found next to it at scan time (cheap colour check or SAM 3 "blue handle" prompt on
  the scan image, associated in 3D as `cup_grab` does). Other cups/mugs read "cup".
- The step-2 drive guide and the step-4 back-off guide as widgets B can call
  (`show_drive(target_m, now_m)`, `show_backoff(remaining_m)`).

### B: pipeline core

- Step 1: the route cache, the instant start, the in-front pose per item; measure press-to-motion.
- Step 2: warm the strategy in a thread during the move; the drive prompt via A's widget.
- Step 4: back-off on the stick right after close, then home; fix the level carry's J4-limit
  failure (15 s search then an unlevelled home in runs 17 and 24) and the 26 s back-out after a
  refusal.
- Port today's hot-patched behaviour into tests: scene offset, wall check, drive-in, presolve_here,
  Stop in the cup's search, `model_shelves`/`model_door`.

### C: cup

- `strategies/cup.py` on `cup_grab`'s handle finder; the offset in the handle's frame.
- `tools/float_offset.py`: bag or live `/joint_states` + the planned pose -> the offset, for any
  item.
- Fold in `feature/11-shelf-view-cup-drinking` (25a672c, drinking's own pick steps) if it fits.

### D: container

- How fridge_peering_mode runs the brim detector: a call into grab_container's node (service or
  action) is preferred over shipping ultralytics/CUDA in this image; justify the choice.
- Brim point closest to the gripper; grasp from it with grab_container's own grasp code; the offset.

## Rules for every agent

- Read the repo's `AGENTS.md`, `CONTRIBUTING.md` and the global CLAUDE.md rules (prior art first,
  explicit model on sub-agents).
- Never touch snorlax or any robot: offline tests and the twin only. No pushes, no PRs: commit on
  your branch; the lead integrates.
- Don't edit teammates' packages (grab_container, microwave_grab, rammp-drinking); call them.
- `make check` and `make lint` must pass on your branch; tests for what you add.
