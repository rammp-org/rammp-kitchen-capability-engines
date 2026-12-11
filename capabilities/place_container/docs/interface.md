# Place Container — Interface

**Rung:** ad-hoc (declared by this module, not standardized)
**Owner:** @WalterHsieh0713
**Tier:** experimental

## What it does

Puts the food container, already gripped by its lip, down at a spot on the table and lets go.
It squares the hand (level, pointing 5° down), carries the container over to above the spot,
takes it quickly straight down to just above the table (`lower_from`), lowers the last few cm along
a straight line in the driver's joint impedance mode until the table stops it, holds a light press
while the gripper opens, then, still in impedance and slowly, takes the open hand 1 cm down
(`release_drop`) and backs it out (straight back, or, where the elbow runs out of room close to the
arm, a short way back and then a 60° turn of the hand about the wrist, seen from above, that swings
the fingertips off the lip), ending by the container; `reset` takes it back to the start (the UI's
one tap runs it). `return_mode` blended makes the back-out and the way back to the start ONE blended
cuRobo motion instead (not the default: on flatbot cuRobo rejected its own plan of the short retreat). Every run is recorded (a rosbag and a run.json). The spot is
given in `arm_mount` (x, y, table height), marked by touching it with the fingertips (`mark`), or
tapped on the UI (`place_here`): the scene camera's view of the table gets a grid of free spots
(below, "On the user's UI"). Without one of them, the container stays in the hand after the grasp. Ported from RAMMP-table, where `mark` → `place` put it on a marked sticky note on the
flatbot (2026-10-26).

## Publishes

| Topic                     | Type              | Rate | Meaning                                                                                                   |
| ------------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------- |
| `/place_container/status` | `std_msgs/String` | 1 Hz | Health topic: JSON `state` (idle/executing/paused), `action`, `instance_id`, `mode`, `registered`, `mock` |

## Subscribes

Only during an action (the engine's action-scoped subscriptions), besides the arm driver's state through `self.arm`:

| Topic                                | Type                                           | Required                   | Meaning                                                                                                                 |
| ------------------------------------ | ---------------------------------------------- | -------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `/scene_camera/depth/image_rect_raw` | `sensor_msgs/Image`                            | for `place_here`'s spots   | `scene_depth_topic`: depth aligned to the colour image (the OAK's, `frame_id` the colour optical frame)                 |
| `/scene_camera/color/camera_info`    | `sensor_msgs/CameraInfo`                       | for `place_here`'s spots   | `scene_info_topic`: K of the colour image the UI shows; the spots' boxes are in its pixels                              |
| `/perception/object_detections_raw`  | `rammp_perception_interfaces/ObjectDetections` | for `place_here`'s spots   | `detections_topic`: the scene segmenter's `table` mask and the other objects' masks (odom3d's topic has no masks)       |
| `/perception/table_clear`            | `rammp_perception_interfaces/ObjectDetections` | no                         | `table_clear_topic`: odom3d's clear part of each table's top, as masks; the picture's table comes from it first         |
| `/tf`, `/tf_static`                  | `tf2_msgs/TFMessage`                           | for `place_here`'s spots   | the scene camera's colour optical frame in `arm_mount`                                                                  |
| `/scene_camera/color/image_raw`      | `sensor_msgs/Image`                            | for `place_here`'s picture | `scene_color_topic`: the colours of the picker's picture (`picker_view`); also into the run's bag (`bag_camera_topics`) |

## Orchestrator interface

Served under `/place_container/`, types from `rammp_orchestrator_interfaces`:

| Name                              | Type                   | Meaning                                       |
| --------------------------------- | ---------------------- | --------------------------------------------- |
| `/place_container/activate`       | `srv/Activate`         | Which actions are available for the selection |
| `/place_container/execute_action` | `action/ExecuteAction` | Run an action; progress as feedback           |
| `/place_container/control`        | `srv/Control`          | Pause, resume, cancel the running action      |
| `/place_container/hibernate`      | `srv/Hibernate`        | Drop the selection                            |

Every action is a dry run (plan and check, nothing moves) unless the node runs with
`allow_execute: true` and the goal sets `execute: true`.

| Action       | Params                                                                                                                   | Result payload                                        |
| ------------ | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| `place_here` | — (the UI's tap-to-place: pick a spot, then for real, back to the start, then home); `x`, `y`, `table_z` skip the picker | `{"executed", "recording", "spot", "bag_path"}`       |
| `place`      | `execute`; `x`, `y`, `table_z` (m, arm_mount; all or none = the marked spot); `allow_empty_gripper`                      | `{"executed", "plan"}` or `{"executed", "recording"}` |
| `mark`       | —                                                                                                                        | `{"spot": [x, y], "table_z"}`                         |
| `retreat`    | `execute`                                                                                                                | `{"executed", "to"}`                                  |
| `reset`      | `execute`, `save` (save the current joints as the start), `empty` (no tilt check), `big_turn`                            | `{"executed", "plan"}` or `{"saved"}`                 |

Progress phases of `place`: `carry` (`carry_targets` level, the default: however the start holds the
container is the reference -- no squaring, no check of the start pose; straight to above the spot at
the lowest height that plans, the container's bottom at least 10 cm over the table, the hand only
turning about vertical, the arm's spare joint keeping the elbow clear of the chair and its user; every
timed sample of the carry, the straight approach and the line down checked for the container's tilt
from the start, clearance from the padded chair and user boxes, height, joint limits and jumps, and
exactly those trajectories run; `joints`: one blended cuRobo motion through the planned joints, its
path not checked), `lower`, `open`, `retreat`. `reset` with `big_turn` (empty hand only) lets a joint turn
more than 120° on the way back, to recover from a different arm posture. A failed
check ends the action with `refused` (recoverable) and the reason: what happened, where (m in
`arm_mount`), what to do next, then the driver's or cuRobo's own words. An error of the arm driver
itself ends it with the error's name (`StateTimeout`, `ControlTaken`, ...), also recoverable; after contact the arm is left holding in
impedance, before it in position control.

## On the user's UI

The UI offers this engine when the user taps a **table** (`perception_classes`), with one action:
**Place Container on Table** (`place_here`; `availability()` hides the others, which with the UI's
empty params would only dry-run). It is tap-to-place, on the shared `capability_ui.RunUI` (Stop on
every panel, but not for the first 1.5 s of a look at the table, the arm still: a second tap on the button
that started the look would land on it; Stop cancels the engine's own run, as the orchestrator's cancel does):

1. **Spots.** The scene camera's newest depth frame (`spots.py`, `scene.py`): every pixel into
   `arm_mount` (the colour optical frame's pose, from tf). The table is the scene segmenter's
   `table` mask when the frame has one, else a RANSAC plane fit to the depth in a height band
   (`table_z_range`) around the reach; not the tapped instance's id (on the robot that comes from a
   hand-typed list). A grid every `spot_step` (9 cm), anchored at `arm_mount`'s origin, is kept where
   the spot is within `reach` of the base axis, the table (as the camera sees it from above, 2 cm
   cells, small depth gaps filled) is under the container's whole footprint (`BOWL_RADIUS + LIP_WIDTH`, 8.7 cm) plus `spot_edge_margin`, and nothing is within the footprint plus
   `spot_clearance`: no depth 1.5-40 cm above the table, no mask of another detected object (a flat
   plate only shows in its mask). The hand and the container it holds (around the tool frame) are not
   obstacles.
1. **Picker.** "Tap where to put the container, then press Place here.", the spots as tappable
   `objects` (`source: "scene"`, each its grid cell's box in the colour image), buttons **Place
   here**, **Use marked spot** (only with a `spot.json` that `place` would accept: saved after
   `state_valid_after`, younger than `max_spot_age_min`), Stop. A tap highlights the spot
   (`selected_instance_id`); Place here without a tap asks again. No spots: why (camera not ready, no
   table, nothing free in reach, the camera disagrees with the arm, below), **Look again**, Use marked
   spot. Before the scene camera is calibrated (no tf from it to `arm_mount`, or a placeholder one
   that shows the table tilted or at the wrong height) the panel says the robot doesn't know where the
   camera is or that its calibration is off, and offers Use marked spot; with no marked spot it says to
   press Stop and have the operator `mark` one with the arm, then tap the table again (the engine runs
   one action at a time; `ui.no_spot_message`).
1. **Plans kept within the action.** The level place's hand search keeps, within one action, the directions it
   has planned for a spot from the arm's joints (`_LevelMemo`). A later search of the same spot (to 1e-9 m), table
   height, directions and speed, with the arm within `MEMO_REUSE_DEG` (0.1 deg) of those joints, takes them in
   order and plans only the rest; cuRobo's checks run as before. With `reach_filter_greedy` the offered spot, and
   a tap that snaps to it, is exactly the one the reach filter's dry run planned, so Place here there plans
   nothing again.
1. **Place.** At the tapped spot's x, y and `table_z` = a plane fitted to the table's depth within
   10 cm of it, plus `table_z_bias` (1 cm). Erring high is safe: the approach ends `lower_from` above
   that height, and the impedance descent goes on to 6 cm below where the container should meet it
   and stops on contact; a table found several cm too high (the hand lags its command in impedance)
   ends with "went down ... without stopping on anything", nothing let go (`lower.py`). A table
   found too low is the dangerous way: it would be met during the fast approach or while contact is
   still ignored. Then reset back to the start (`return_mode` legacy) as before, and from there to the driver's
   `home` preset (cuRobo). The panel shows each
   phase with a progress bar and Stop.
1. **End.** Done: "The container is on the table and the arm is home." (or that it found no way home). Stop: "Stopped.
   The arm is holding still where it was." and where the container was left (still in the hand
   before the gripper opened, on the table after). A refusal before anything moved goes back to the
   picker with the reason; a failure after the arm moved ("STOPPED ...") is shown with Done and ends
   the action. With `allow_execute` false: a refusal notice, nothing moves (mock excepted).

**The camera against the arm.** Every spot comes from the scene camera's mount on the chair (tf),
so a calibration error moves the spot. Two checks refuse to offer spots: the table looks tilted by
more than `max_table_tilt_deg` (a level table seen tilted means the mount's rotation is off), and,
with a valid marked spot, the camera's table height there differs from the fingertips' by more than
`table_check_tol`. On the recorded flatbot runs of 2026-11-12 (`~/.place_container/runs/place_*`,
the mount then `arm_mount` -> `scene_camera` at `[0.305, -0.608, 0.400]`) the table looked 9.5-10.8° tilted
and 9-10 cm above the marked table at the spot: the camera points about 10° further down than its tf
says. Tap-to-place offers no spots there until the scene camera is calibrated (rammp-calibration);
Use marked spot still works.

Standalone (no orchestrator, so no session token) there is no panel: `place_here` places at the
marked spot (mock: the first free spot), or at goal params `x`, `y`, `table_z`. The other actions
show their phases and any error on the panel as before (`ui.py`): a failure with its full reason
and an OK button, waited for (at most `ui_error_wait_s`) before the action ends.

In mock (`mock: true`), the picker shows spots on a made-up table (`spots.synthetic_scene`: a level
table, a cup and a microwave, seen from a camera by the chair), and `place` and `place_here` walk
through their phases on the panel, 1 s each, without hardware; `mock_fail` (a phase: `carry`,
`lower`, `open` or `return`; a goal param, or the node parameter for a run started from the UI) ends
it there with a refusal, to try the error panel.

## Recorded runs

With `record_bag` on (off by default), every action run writes `<state_dir>/runs/<action>_<UTC time>_<id>/` (on flatbot
`~/.place_container/runs/`): `bag/` (sqlite3) with `/joint_states`, `/ee_state`, `/gripper_state` at
`bag_state_hz`, `/tf`, `/tf_static`, `/arm/robot_description`, `/diagnostics`, `/rosout` (this node's
whole log, other nodes' warnings and errors), the scene camera's colour, camera_info and depth at
`bag_frame_hz` (`bag_camera`), and `/place_container/run_event` (JSON: started, each phase, the
outcome); and `run.json`: the params, the config, succeeded / failed / cancelled, the error and its
traceback, the message counts. A recording that can't start refuses the action before anything
moves. The result payload carries `bag_path`. (`bag.py`, adapted from microwave_place's RunBag.)

## Collision volumes

On flatbot the cuRobo planner composes the chair's platform, seat and occupant volumes
(rammp-deployments `config/robots/flatbot/curobo/`) into every world; this capability sets no
world of its own. Run it with the `flatbot` profile, not `flatbot_empty_world`. The table, the
container and anything on the table are NOT in that world.

On 2026-11-07 the arm moved 8 in (0.2032 m) forward on the chair (rammp-deployments #156). A spot
or start position saved before then is refused (`state_valid_after`): `mark` and `reset` with
`save` again.

Registers with `/rammp_orchestrator/register_engine` on startup, retrying until
the orchestrator is up.

## Parameters

ROS parameters, declared with defaults under `params:` in the real fragment. A
deployment sets one per robot with an `overrides:` entry in its profile; sheppy
passes them as a params file. The defaults are the flatbot's (2026-10-26; speeds, settle and
contact arming 2026-11-10).

| Name                     | Default                                      | Meaning                                                                                                                                                                                                                                                                 |
| ------------------------ | -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_orchestrator`       | `true`                                       | `false` runs standalone: no registration, drive it by CLI                                                                                                                                                                                                               |
| `mock`                   | `false`                                      | `true` skips hardware (the mock alternative sets it)                                                                                                                                                                                                                    |
| `allow_execute`          | `false`                                      | The arm moves only with this and `execute`; attended runs only                                                                                                                                                                                                          |
| `tip_past_tool`          | `0.05955`                                    | Closed fingertips past the tool frame (m): the 2F-85 alone, so the sensor puck (which moves the tool frame) doesn't change it. Was `flange_to_tip` 0.17955 = 0.120 + this, without the puck                                                                             |
| `pitch_deg`              | `5.0`                                        | The hand points this many deg down while placing                                                                                                                                                                                                                        |
| `vz_stop`                | `-0.0125`                                    | Contact: the hand's z velocity back up to this (m/s, + up); -0.5 x `lower_speed`                                                                                                                                                                                        |
| `hold_press`             | `0.003`                                      | The hold after contact, this far below the contact point (m)                                                                                                                                                                                                            |
| `release_drop`           | `0.01`                                       | After the gripper opens, the hand goes this far straight down before backing out, which then doesn't lift (m); 0 = off                                                                                                                                                  |
| `settle_s`               | `0.0`                                        | Held in impedance at the start this long before going down (s); 0 = no pause                                                                                                                                                                                            |
| `contact_ignore_m`       | `0.08`                                       | Contact is ignored for the descent's first this-many m (the arm's sag and catch-up); at most up to 1 cm above where the table should be                                                                                                                                 |
| `contact_fz_rise`        | `5.0`                                        | Contact also when the wrist force fz rises this many N over its free-air value (taken after the sag); 0 = off                                                                                                                                                           |
| `early_stop`             | `0.06`                                       | Contact more than this above where the bottom meets the table: held, not let go (m); 6 cm for gen_1_5's tilt                                                                                                                                                            |
| `impedance_kq`           | `[80.0, 80.0, 80.0, 80.0, 30.0, 30.0, 30.0]` | Joint stiffness of every impedance move, J1..J7                                                                                                                                                                                                                         |
| `impedance_zeta`         | `0.5`                                        | Damping ratio of every impedance move                                                                                                                                                                                                                                   |
| `impedance_torque_limit` | `[39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]`    | Torque limit of every impedance move (Nm), J1..J7                                                                                                                                                                                                                       |
| `lower_from`             | `0.06`                                       | The slow impedance lowering starts this far above where the container's bottom meets the table; the carry goes straight down to there (m)                                                                                                                               |
| `lower_speed`            | `0.025`                                      | The hand's speed where the table should be (m/s): the contact test's speed. Up to `arm.cart_speed` / 1.5; the contact thresholds scale with it, `vz_stop` must stay above -0.75 x it                                                                                    |
| `go_to_speed_scale`      | `0.6`                                        | speed_scale of the carrying moves and the reset (3x RAMMP-table's)                                                                                                                                                                                                      |
| `blend`                  | `true`                                       | adjust -> lift -> transit as one blended cuRobo motion; `false` = separate moves as on 2026-10-29                                                                                                                                                                       |
| `adjust_mode`            | `"pose"`                                     | With `blend`: `pose` = the squaring turn is the motion's first target; `joints` = a joint move to our checked joints first                                                                                                                                              |
| `carry_targets`          | `"level"`                                    | `level` = straight to above the spot from however the start holds the container, then down (see `carry` above); with `blend`: `joints` = through our planned joints; `pose` = hand poses, cuRobo picks the joints                                                       |
| `adjust_speed_scale`     | `1.0`                                        | speed_scale of the squaring turn (2x)                                                                                                                                                                                                                                   |
| `retreat_speed`          | `0.10`                                       | The retreat's peak fingertip speed (m/s)                                                                                                                                                                                                                                |
| `back_out_back_m`        | `0.03`                                       | The level place's back-out: this far straight back off the lip as the gripper opens (m)                                                                                                                                                                                 |
| `back_out_up_m`          | `0.05`                                       | ... then this far straight up (m). Longer back folds the elbow: J4's limit closer than ~0.87 m                                                                                                                                                                          |
| `hand_angles_deg`        | `[-30.0, -15.0, ...]`                        | Hand directions over the spot, tried in order (deg; 0 forward, - toward the arm's right), then straight out; first that plans                                                                                                                                           |
| `plan_workers`           | `2`                                          | The level place searches its hand directions in this many forked processes at once (copies of the model, no ROS callbacks), cuRobo's check of each in order: the same hand as one at a time. 0 = in the node's own process                                              |
| `reset_speed_scale`      | `1.0`                                        | speed_scale of reset's joint moves with `reset_mode` legacy (2x)                                                                                                                                                                                                        |
| `reset_mode`             | `"curobo"`                                   | `curobo`: reset is one cuRobo motion around the chair; `legacy`: the old impedance joint moves                                                                                                                                                                          |
| `blend_radius_near`      | `0.03`                                       | blend_radius near the table or the container, which cuRobo doesn't know (m)                                                                                                                                                                                             |
| `blend_radius_far`       | `0.05`                                       | blend_radius at the carrying height (m)                                                                                                                                                                                                                                 |
| `curobo_check`           | `true`                                       | cuRobo checks the ends of the line down and the retreat against the chair's volumes first                                                                                                                                                                               |
| `reach`                  | `[0.7, 1.1]`                                 | Spot distance from the arm base axis with the full descent (m); kinematics only, re-measure with the chair volumes                                                                                                                                                      |
| `allow_reconfigure`      | `false`                                      | Switch to another arm posture where the line down can't reach the table in this one                                                                                                                                                                                     |
| `max_adjust_deg`         | `15.0`                                       | Largest squaring turn (deg)                                                                                                                                                                                                                                             |
| `max_spot_age_min`       | `30.0`                                       | A marked spot older than this is refused (min)                                                                                                                                                                                                                          |
| `tool_frame_tol`         | `0.015`                                      | The arm's tool frame vs the model's (m)                                                                                                                                                                                                                                 |
| `state_dir`              | `"/config/place_container"`                  | Where the marked spot, start position and descent recordings are kept                                                                                                                                                                                                   |
| `state_valid_after`      | `1794074180.0`                               | A spot or start position saved before this (unix s) is refused: when the arm moved on the chair                                                                                                                                                                         |
| `ui_error_wait_s`        | `60.0`                                       | A failure waits this long for the OK on the UI panel before the action ends with it (s); 0 = don't wait                                                                                                                                                                 |
| `return_mode`            | `"legacy"`                                   | After letting go: `legacy` = the slow separate moves, ending by the container; `blended` = drop, back out and back to the start as one impedance cuRobo motion                                                                                                          |
| `return_speed_scale`     | `0.3`                                        | speed_scale of that motion's legs by the container; the way up and over goes at `go_to_speed_scale`                                                                                                                                                                     |
| `record_bag`             | `false`                                      | A rosbag + run.json for every action run in `<state_dir>/runs/`                                                                                                                                                                                                         |
| `debug_files`            | `false`                                      | Each place's descent CSV in `<state_dir>/descents/` (the result's `recording`; `""` when off). The spot and start position are kept either way                                                                                                                          |
| `bag_state_hz`           | `25.0`                                       | Arm state messages per second in the bag                                                                                                                                                                                                                                |
| `bag_frame_hz`           | `1.0`                                        | Scene camera frames per second in the bag                                                                                                                                                                                                                               |
| `bag_camera`             | `true`                                       | Record the scene camera (`bag_camera_topics`: colour, camera_info, depth) for context                                                                                                                                                                                   |
| `mock_fail`              | `""`                                         | Mock only: place fails at this phase (`carry`, `lower`, `open`, `return`), to try the UI's error panel                                                                                                                                                                  |
| `scene_depth_topic`      | `"/scene_camera/depth/image_rect_raw"`       | `place_here`: the scene camera's depth, aligned to colour                                                                                                                                                                                                               |
| `scene_info_topic`       | `"/scene_camera/color/camera_info"`          | `place_here`: the colour camera_info (the UI's scene pixels)                                                                                                                                                                                                            |
| `detections_topic`       | `"/perception/object_detections_raw"`        | `place_here`: the scene segmenter with its masks (the table's, other objects'); `""` = the plane fit to depth only                                                                                                                                                      |
| `table_clear_topic`      | `"/perception/table_clear"`                  | `place_here`: the picture's table first from odom3d's `table_clear`: the clear part of the top, the rest of it (2 cm round what stands on it) table the container can't go on. The segmenter's when it isn't published or gives no spot; `""` = the segmenter's first   |
| `picker_view`            | `true`                                       | `place_here`: the picker as a picture on the UI's overlay feed (`table_view.py`): the table as a coloured point cloud from above at an angle, where the container fits green, its outline at the spot with the most room; `false` = tappable spots on the camera image  |
| `reach_filter`           | `true`                                       | `place_here`'s picture: green only where the place plans from the arm's current pose (the place's own dry run, cuRobo off; Place here still checks the chosen spot in full)                                                                                             |
| `reach_filter_greedy`    | `true`                                       | check the free spots nearest the arm first and stop at the first that plans: the green is that spot and the place goes exactly there; `false` = checks spread over the green, each free cell taking the answer of the nearest check within 8 cm                         |
| `reach_filter_greedy_s`  | `60.0`                                       | greedy: at most this long a look (s); nothing planned by then, no spot offered                                                                                                                                                                                          |
| `reach_filter_budget_s`  | `25.0`                                       | spread: at most this long a look (s); free spots not checked in time are not green                                                                                                                                                                                      |
| `preferred_spot`         | `[0.0, 0.0]`                                 | greedy: `[x, y]` (m, arm_mount) where the container should ideally go: checked first if free, else the free cell nearest it, then the free spots nearest it; `[0.0, 0.0]` = none (nearest the arm first). Only the same place on the table if the chair parks as it did |
| `scene_color_topic`      | `"/scene_camera/color/image_raw"`            | `place_here`: the scene camera's colour, for the picture                                                                                                                                                                                                                |
| `view_frames`            | `5`                                          | `place_here`: frames (each with the table's mask) fused for the picture                                                                                                                                                                                                 |
| `table_sam3_prompt`      | `"table top"`                                | `place_here`: when neither odom3d's nor the segmenter's table gives a spot (no table mask, e.g. a counter seen edge-on, or a bad one), the picture again from SAM3's masks of this prompt, asked only then; `""` = no fallback                                          |
| `sam3_service`           | `"/perception/sam3/detect"`                  | `place_here`: SAM3's `rammp_perception_interfaces/srv/Detect` for that fallback (~0.65 s a frame)                                                                                                                                                                       |
| `sam3_score_min`         | `0.5`                                        | `place_here`: SAM3's masks below this score are left out                                                                                                                                                                                                                |
| `scene_wait_s`           | `3.0`                                        | `place_here`: wait this long for the camera's depth, camera_info and tf (s)                                                                                                                                                                                             |
| `place_map`              | `""`                                         | `place_here`: the picker from a preplanned map (`place_map.py`, below): a directory (`map.npz`, `plans/`) by name in `<state_dir>/maps/` or a path (`counter_gen15` on gen_1_5). Refused if it can't be read; `""` = the picture picker (`picker_view`)                 |
| `place_map_plan_tol_deg` | `0.1`                                        | map picker: the picked spot's stored plan runs as it is with every joint within this of the map's start (deg)                                                                                                                                                           |
| `place_map_lineup_deg`   | `3.0`                                        | map picker: within this, a joint move to the map's start (its samples checked as the plan's) goes first; further, the arm goes to the map's start first (deg)                                                                                                           |
| `place_map_start_speed`  | `0.3`                                        | map picker: the speed of going to the map's start, of cuRobo's speed                                                                                                                                                                                                    |
| `place_map_hz`           | `3.0`                                        | map picker: the live picture's frames a second                                                                                                                                                                                                                          |
| `place_map_frames`       | `5`                                          | map picker: the table is measured from this many frames together, once, and held while the user picks; again at Place here                                                                                                                                              |
| `place_map_max_tilt_deg` | `5.0`                                        | map picker: a table seen more tilted than this can't be picked on (deg)                                                                                                                                                                                                 |
| `spot_step`              | `0.09`                                       | `place_here`: the offered spots this far apart (m)                                                                                                                                                                                                                      |
| `spot_edge_margin`       | `0.03`                                       | `place_here`: table seen this far past the container's footprint (m)                                                                                                                                                                                                    |
| `spot_clearance`         | `0.03`                                       | `place_here`: nothing on the table closer to the footprint than this (m)                                                                                                                                                                                                |
| `table_z_bias`           | `0.01`                                       | `place_here`: the table height from the camera is raised by this (m); the descent stops on contact, so high is safe                                                                                                                                                     |
| `max_table_tilt_deg`     | `3.0`                                        | `place_here`: a table that looks more tilted than this to the camera = its mount is off, no spots (deg)                                                                                                                                                                 |
| `table_check_tol`        | `0.03`                                       | `place_here`: with a marked spot, the camera's table height there this far from the arm's = no spots (m)                                                                                                                                                                |
| `table_z_range`          | `[-0.10, 0.50]`                              | `place_here`: where a table may be (m, arm_mount z), for the plane fit without a table mask                                                                                                                                                                             |
| `ui_bridge_node_name`    | `"ui_bridge_node"`                           | The UI bridge node the panel talks to (declared by the engine)                                                                                                                                                                                                          |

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

The arm and gripper (through the arm driver). No devices of its own; `place_here` reads the scene
camera (depth, camera_info), odom3d's `table_clear` and the scene segmenter that the deployment
runs, and calls SAM3 (`/perception/sam3/detect`) for the table's mask when neither has one.

## Alternatives

| id                     | What it is                                                                         |
| ---------------------- | ---------------------------------------------------------------------------------- |
| `place_container_real` | The module proper                                                                  |
| `place_container_mock` | Same interface, no hardware — for developing against this module without owning it |

### The picture picker's free space (`table_view.py`)

- **The table and what stands on it:** a depth point is on the table within a tolerance that grows with its range from the camera, as odom3d's `table_clear` has it: 1.2 cm near, plus 0.1 × (range − 0.6 m)², at most 5 cm. A point is something standing on the table only above 1.5 times that, or 1.5 cm, whichever is more. From the chair, the scene camera's depth on a bare table bands by ±3 cm at 1 m; with a fixed 1.5 cm, those bands made most of a bare table look taken. The price: farther than about 1.1 m from the camera, an object lower than about 6 cm is seen only through its detection mask or odom3d's taken part.
- **Unseen table inside it:** table cells the camera has no depth for, enclosed by the table (or by the table and what stands on it: the shadow behind an object, a patch where the depth drops out), count as table. What stands on it stays an obstacle; past the table's edges stays unseen.
- **Where the arm can put it down (`reach_filter`):** after a grab on gen_1_5, most of the table the camera called free could not be placed on from where the grab leaves the arm (J4's limit in the carry, the descent's reach, the person's collision boxes). The filter runs the place's own dry run (`_place`, cuRobo off) at sample spots of the green, logging each spot and why it was refused, and marks them on the picture (green dot: plans; red cross: refused; grey: not checked in time).

### The map picker (`place_map.py`, `tools/preplan.py`)

With `place_map` set (off by default: a stack sets it to a map in its state directory; mock runs keep the picture
picker), `place_here` doesn't look for
free space and plan while the user waits. The place's planning was run offline, once, at every spot of a grid over
the counter.

- **The map:** `tools/preplan.py` runs the level place's own planning (`_plan_level_sim`: carry, approach, the line
  down, the back-out; every timed sample checked against the padded chair and user boxes, joint limits, speeds and
  the container's tilt) from one start pose (the joints the grab leaves the arm in) at one table height, at every
  spot of a 2 cm grid, hand directions in `hand_angles_deg` order. It writes `map.npz` (each spot: plans or not,
  the hand that planned, why not; and what the plans were made with: `speed`, the `go_to_speed_scale` it was run
  with, `--speed`, required; `chair_id`, the chair and user boxes; `urdf_id`, the arm model's joints and collision
  shapes) and `plans/<i>.pkl.xz`, each plan exactly as it was checked. `counter_gen15`:
  x 0.40-1.30 m, y -0.80-0.70 m (`arm_mount`), `table_z` 0.193, 2227 of 3496 spots plan; 164 MB, so it lives in
  the state directory, not the image. The tool's docstring has the command.
- **More spots (`tools/preplan_routes.py`):** most spots that fail do because a joint runs into its limit on the
  straight carry. For those, the carry may go through one to three points over the table first (`route`), each leg a
  straight line searched and checked as the straight carry is, the arm at rest where two legs meet. A map's own
  spots and plans are kept as they are. `counter_gen15_routes`: 2825 spots, 598 of them by a route.
- **The picture:** the scene camera's colour image, refreshed `place_map_hz` times a second, cropped to the map's
  area. When the picker opens, `place_map_frames` frames together (each pixel's median depth) give a plane near the
  map's table height, and the table's outline on it: where the depth is at that height and the picture has the
  table's colour (a lap or a laptop beside the table is at its height too), made convex, so gaps and things on it
  take nothing off it. That is held while the user picks: only the image is live. The map's planned spots where the table
  is under the container's footprint plus `spot_edge_margin` are in full colour, the rest dimmed. A tilted
  table (`place_map_max_tilt_deg`), one whose colour can't be found, or one not at the map's height means the camera or the counter isn't the one the map
  was planned for: no spot can be picked, and the text says why. **What stands on the table is not checked**, by
  design: the user picks the spot, and only the robot's own collisions are checked. A spot on top of a cup shows as
  pickable. Only the last `lower_from` (6 cm) over the table stops on contact: the way down to there is in position
  control and does not feel what it meets, so the picker asks for a clear spot. No new picture for 2 s: no spot can
  be picked until one comes. The arm's
  collisions are the map's (the chair, the person) and cuRobo's at Place here.
- **Speed:** Place Container runs its motions 1.5 x as fast as the speed parameters say (`SPEED_UP` in `node.py`; at most
  the arm's full speed); Place Drink doesn't. The stored plans are still matched on `go_to_speed_scale`.
- **A tap** on the picture (or the scene camera's own image) meets the fitted plane and snaps to the nearest
  pickable spot; the container's outline is drawn there. Place here measures the table again; if it or the
  chair has moved (the picture shifted, the table's height, its outline), the user is asked to tap again.
- **The place** runs the spot's stored plan with no planning when the arm is within `place_map_plan_tol_deg` of the
  map's start and the map was made with the node's own `go_to_speed_scale`, chair and user boxes, arm model (the
  driver's URDF, compared by `urdf_id`) and `tip_past_tool`, `pitch_deg`, `lower_from`, `back_out_back_m` and
  `back_out_up_m`; anything else, or a map from before the first three were recorded, is planned live (one from
  before the others: taken as planned with their defaults). So is a spot whose plan can't be read, one of a map
  replaced on disk since the node loaded it. A joint that reads whole turns from the map's start runs the plan that
  many turns on.
  Within `place_map_lineup_deg`, a minimum-jerk joint move to the start, checked like the plan, goes
  in front of it as one trajectory. Further, the arm goes to the map's start first: cuRobo plans the hand there with the
  container held level (`HOLD_LEVEL`), then the joints to the map's own. A container held at another angle than the map's
  start holds it tips by the difference in that last part (22 deg from the microwave's manual pick-up, 2026-12-10): the
  log says how much. cuRobo's collision check is the only one on this motion. Where cuRobo has no such way, the spot is
  planned from where the arm is. Refused, nothing moved, if the container is low and far out (it may be in the microwave).
  cuRobo's end check runs as for any place; a stored plan that passed it once is not asked again for the rest of
  the node's life (nothing is kept across restarts: the planner's volumes may have changed). The descent onto the
  table
  is the impedance lowering with contact detection, as before.
