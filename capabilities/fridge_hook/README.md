# Fridge hook open

This experimental alternative opens the fridge with one pull. The hand grasps
the bar from the front and pivots about it as the door swings. The existing
`fridge` capability pulls partway, releases, goes around the door, and pushes
it open. The hook package uses the same `fridge` engine id.

The touchscreen has two buttons, one press each:

| Button id    | Label | What it runs                                                         |
| ------------ | ----- | -------------------------------------------------------------------- |
| `open_door`  | Open  | `go_to_start` at speed 1, then `open`, in the one press              |
| `close_door` | Close | `close_base`: empty hand, or holding the container (its level close) |

The hook open keeps the wheelchair still, so it has one button and no driving
variant. A direct `open` with `drive_base` true is still accepted.

The open looks for the handle from the start pose, so the button goes there
first; there is no separate button for it. `go_to_start` stays a direct goal,
and a direct `open` still plans from wherever the arm is. In commissioning
(`open_step_through`) the button does not move to the start pose by itself.

The move to the start pose and the hook open's way home run as fast as the
approach to the handle: cuRobo's full speed (`speed_scale` 1) at any `speed` of
0.7 or more, slower below it.

Both closes from `fridge` are available. `close` pushes the door most of the
way shut with the arm. `close_base` looks with the scene camera, reaches round
the door's free edge and pushes it shut while the base drives forward (its
goal settings are `base_close.SETTINGS`). cuRobo plans the reach with the
door, as that look saw it, in its world; the back-off and the move home are
planned without it. When the planner rejects its own reach-round plan
(`LIBRARY_VALIDATION_FAILED`) before the arm has moved, close_base plans it
once more (`base_close.reach_round`). After the push the arm always goes
home (`base_close._go_home`). The hand backs straight out along the cabinet
front's normal until the tool point is `HOME_CLEAR_M` (23 cm) off the front,
measured from the shut door's box, not from where the push ended; then cuRobo
plans home round that box (the shut door and its handle, built from the look).
If it refuses because the arm's start sits inside the box (12-10 robot: 11 mm),
the box is slid back by that depth plus 1.5 cm (up to 4 cm), or the hand backs
5 cm further, and home is asked again, up to 4 times; then once without the
box, the hand by then well clear of the handle. An abort or an e-stop on the way
still fails the goal (`arm_not_home`). The microwave's close backs off its door
for the same refusal. On its button, a close that doesn't end on the shut door
is shown as a failure. The push ends on the shut door when the hand meets it
(contact), when its line runs out past the seat, or when a force stop or a
stall comes with the hand's furthest point within 3 cm of the seat
(`base_close.seated`, the result's `seated` and `seat_gap_m`). Once the door is
shut, a back-off or a move home that stops short (an e-stop, lost control, an
aborted move) fails the goal with `arm_not_home`, not recoverable, so nothing
goes on as if the arm were home; the touchscreen's notice says the door shut
and the arm needs checking. Each press opens the scene camera's image and
camera-info subscriptions once (`scene_taps.py`), for every try's floor box and
planning view.

What the hand holds picks how the door is closed. The gripper's reading at the
start of the close decides: closed past `CLOSE_HOLDING_GRIPPER` (0.2) means the
hand holds the container. With the container, `close` flicks the door. It plans
and checks exactly what the holding close always did: the container is level
and carried clear, the route goes to a push start behind the door, the push
runs round the hinge until the door is at 45°, and the hand backs out. Only the
push leg changes: it runs at `CLOSE_FLICK_SCALE` of its full speed instead of
the contact cap, so the door coasts shut after the hand stops. That is the
Nov 5 holding close, which peaked at 0.29 m/s hand speed at speed 0.7. The
flick speed scales with the goal's `speed` below `CLOSE_SPEED`. With an empty
hand, `close` pushes at the contact cap, as before.

Holding, the push leg also keeps the container off the handle. The handle box
(40 cm tall: the 33 cm bar, `handle_length_m`, plus its mounts) sweeps a ring
round the hinge as the door turns. A push start whose container would enter
that ring, at the start or anywhere along the sweep, is refused, and the push
is tried once more without drawing in before it is. On December 9 a close
planned a push start 10 cm in from the free edge, beside the handle; the
container pressed the handle from about 89° to 46° and the hand dropped it.
That start is now refused.

`close` plans the same closes and checks the same things, in less time:

- A preferred push start is checked as the search checks each one, then planned
  first, with its route and back-out first. If it plans, the search over every
  other push start is skipped; if not, the search runs as before. The
  preference is the push start an earlier plan of this close took (`close_pick`
  in the door file: the plan once the wheelchair has moved, the re-plan after
  `drive_base` drives, and the `chair_moved` goal after the dry run that asked
  for the move). Otherwise it comes from the close plan library
  (`close_library`).
- The close plan library (`close_library.jsonl`) holds offline dry-run closes
  of the twin's door at each place a parked chair puts it relative to the arm,
  for the flick and the empty push. It records the push start and the back-out
  that planned there. The close looks up the door as it will plan it (after any
  wheelchair move) and takes the push start the nearest doors used. The library
  is used only when built with the deployed planner config, mount, chair
  direction and close search constants; otherwise the close plans as before.
  The packaged one holds 1008 dry runs on the gen 1.5 planner config, with the
  container kept off the handle (12-09): the hinge over x 0.85–1.20 m and y
  0.05–0.45 m in 5 cm steps, door yaw −10° to 8° in 3° steps, the chair not
  moved, holding and empty. 82 of the 504 holding runs planned and 498 of the
  504 empty ones. A change to a search constant, or to a check the search makes
  (`CLOSE_SEARCH_REVISION`), needs a new sweep (a test checks it).
- Each wheelchair move's start is checked as the arm held still (`_stationary`,
  about 10 ms) in that move's world. A start cuRobo rejects rules the move out
  before its push-start search.
- The close plan library also orders the wheelchair moves. Moves whose door
  the library saw plan nearby (within 4 cm) are searched first. A move whose
  door had at least two recorded neighbours, all refused, is left out (the log
  names it). With the library before the handle check (12-08), over 648
  recorded runs this rule never left out a move that planned, and on the 36
  twin positions that need a move, holding the container, it planned 4 more
  and cut the median from 28 s to 10 s (22 positions). Not yet measured with
  the 12-09 library.

A close that can't plan refuses before searching in two cases:

- **The door is already at or under `close_to_deg` (45°).** This is checked
  against the door file, or the goal's `door_deg`. There is nothing to swing
  shut, or the angle is wrong. An open that stops part way leaves the door file
  with the last angle it saved. On December 8 on the chair, an open lost the bar
  near 92°, the file kept the 8° from its seal pull, and two closes searched
  every push start at every wheelchair move for 49 s each before refusing. The
  refusal names `door_deg`: send it with how far the door is open.
- **The arm's start collides with the chair, the user or the floor.** These are
  cuRobo's own layers, checked without the fridge. They move with the
  wheelchair, so no move clears them. On the same day the hand, holding the
  container, started 13 mm into the user's torso layer. With an empty hand the
  refusal suggests `go_to_start`. Holding the container it doesn't: that joint
  move has no level hold and would tip the container.
- The door-clearance geometry the search computes for every push start is
  batched over the door's boxes and the contact bisection's points. Its values
  are the same as computing them one at a time. IK is the faster one in
  `kinematics.py`.

The log lists each wheelchair move tried and its time.

A search that can't plan gives up sooner:

- A push start's route round the free edge is not tried after the straight
  route failed in a way the route round never fixed in any recorded sweep:
  cuRobo's graph search finding no route (0 of 1146), the push with a joint
  near its limit (0 of 209), or a route cuRobo can't retime (0 of 19).
- The container is checked on each leg of cuRobo's route as it is planned, so a
  route that already carries it into the door doesn't have its push leg planned
  too. The verdict is the same as checking the whole route afterwards.
- The whole search, over every wheelchair move, stops at `close_plan_s` (40 s, as the hook open's preflight)
  and refuses with the moves it tried, nothing moved. Before, only the
  planner's 240 s budget bounded it, past the orchestrator's 120 s action
  limit. The re-plan after `drive_base` drives has the same limit.

Offline (this Jetson, real cuRobo, the twin's door), these cut the cuRobo
requests of a refusal by 63% (the slowest refusal 52 s to 28 s) and the slowest
plan from 74 s to 37 s, with the same verdicts and wheelchair moves.

The push-start search (`search_starts`: the geometry and IK of every push
start, all CPU) runs in a forked process of its own, as the microwave's plan
search does. In the node it shares Python's interpreter with the callbacks of
everything the node takes in during a close: the run's rosbag of both cameras,
`/tf`, the base's odometry and the arm's state. The December 9 closes on the
chair spent about 30 s in that search before their first cuRobo request.
Offline, the same search (the same 702 + 26 push starts) took 6.2 s alone, 10.9
s beside that load (345 messages a second, the sizes and rates in that run's
rosbag) and 6.6 s forked beside it. While it runs, the node checks the
action's cancel and the search's time limits every 50 ms and kills the worker
on either. The worker never calls the action's checkpoint: it reads the ROS
goal handle, which a forked copy of the node must not touch.

The wheelchair may be moved by hand between the open and the close, which moves
the fridge in the arm's frame. Before it plans, the close measures that move with
the scene camera and carries the door file by it (`relocalize.py`, goal setting
`relocalize`, default true). When an executed open ends it keeps one scene frame.
At the close, both frames get `close_base`'s look: vertical planes, the open door
and the cabinet front. The move between the two looks, taken in the fridge's own
frame, is laid onto the door file. The scene camera's tf is several degrees off
the arm's (December 9: its cabinet front 9–11° turned from the door file's), and
that error drops out of a move measured this way. The two looks run in forked
children at once, about 2.5 s offline. A move over 0.8 m or 20°, or a door angle
changed by more than 15°, is refused.

Until December 9 the close re-detected the fridge with the wrist camera, SAM 3
and ICP. Holding the container, the wrist sees the container. On December 9 at
20:13 it put the fridge 14 cm sideways and 6° turned when the chair hadn't
moved, and the close planned against the wrong door. It also took 14–27 s. The
orchestrator's fridge box isn't used to crop the look: the open door swings
outside it, and cropping to it cut the cabinet front and gave a wrong move.

An executed close logs how long the arm stood still from the goal to its first
motion (the base's drive or the arm's), and where that time went: the
scene look, the plan search and the rest (`still 12.3 s from the goal until the arm moves: ...`).

A close that stops short (a driver error, the e-stop, a force limit) says where
it stopped, in its log and in the action's error (`close_stop` in the payload):

- **On the route**, before the hand reached the door: the door is as it was.
  Sending the close again plans from where the arm is.
- **During the push**, with the hand at the door: the door is part way shut.
  The door file keeps the angle the open saved. That is the most the door can
  be open, since the close only pushes it shut, so a close sent again plans
  round behind it from where the arm is. If that close refuses because the
  arm's start is blocked, move the arm back off the door first, keeping the
  container upright.
- **Backing out**, after the push: the door was pushed to 45° and swings shut.
  The door file records that, so a close sent again has nothing to push and
  refuses at once.

`close_base`'s holding close (unused by the button, below): holding the
container, it keeps the
hand's tilt all the way (`HOLD_LEVEL`), so the container stays upright. The
hand is only turned about vertical, smallest turn first. Turns where the hand
meets the door before the container are tried first; otherwise the container
pushes, as the flick lets it. The line is aimed so that whatever meets the
door as it shuts, hand or container, does so mid-span (`HOLD_SEAT_R_M`). That
is where the empty hand seats it. The line ends where the door shuts, so the
door seats at the slow seat speed and inside the contact window
(`HOLD_CONTACT_WITHIN_M`). Aiming the tool there, as the empty hand does, put
the container 5–13 cm from the hinge in the twin. There, the hinge's friction
alone took more than the 12 N force stop, and the door shut up to 6 cm before
the planned seat. A turn whose line can't meet the door at least
`HOLD_SEAT_MIN_R_M` (15 cm) out from the hinge is refused. After a stop, once
odometry shows the base still, the hand holds still on the arm rather than
tracking its room position through the base estimate, which is still settling.
In the twin, that settling pushed the container 2 mm on into the shut door. A
turn is used only if, over the whole push, the arm's links stay clear of the
door and the container stays clear of the cabinet front beside the door, and of
the door too when the hand pushes. cuRobo doesn't see the container, so
`base_close.py` checks it itself. The reach-round is two level legs
(`plan_to_pose`, blended), checked for the container and the tilt, then run
as planned. After the push, the hand backs off with its orientation held and
the arm stays there: no preset home, whose joint move would tip the
container. Force through the container is bounded by the push's stops (it
holds at `hold_force_n`, 8 N, and stops at `force_stop_n`, 12 N), but the grip
on the container has not been tested under that load. Holding, the 8 N hold
counts only in the last `HOLD_CONTACT_WITHIN_M` (15 cm) before the seat: in
the twin the container's first touch on the open door read over 8 N for 2-3
ticks and ended two pushes there.

Holding, `close_base` also keeps the container off the handle. The look finds
the door's planes but not its handle, so the handle is fixed numbers: the close's
handle ring on the 12-09 door file, `HOLD_HANDLE_SPAN_M` (0.34–0.405 m from the
hinge axis) and `HOLD_HANDLE_Z_M` (z 0.154–0.555 m in `arm_mount`). The push is
raised so the container's bottom passes `HOLD_HANDLE_CLEAR_M` (3 cm) over the
handle's top, and a turn whose container comes nearer the handle than that, in
the push or on the reach-round, is refused. On 12-09 a container that met the
bar's side swung the door from 89° to 46° on the bar and came out of the hand.
Offline at the 12-09 door's height (216 chair positions, no wheelchair move
searched), the clearance trades region for margin: 1.27 cm planned 78, 3 cm
planned 50, and 5 cm planned 14, its push at 0.725 m, 1 cm under the door's
top. At 3 cm the push starts at z 0.70–0.71 m. If the handle or the chair's
height changes, update both constants.

**Close** is the one close button, and it moves the arm and the
wheelchair base together. It runs `close_base`, always as the empty-hand close
(the 12-02 close), and the line-up guides to the empty hand's target. Neither
the gripper nor the orchestrator's world state is read: on 12-10 an open ended
with the fingers shut on nothing, and the close, going by the gripper, planned
a container that wasn't there and refused; and the world state's
`gripper.holding` isn't kept (microwave_grab doesn't write it, place_container
doesn't clear it). The holding close stays in `base_close`, unused. Until
12-09 the button ran the flick (`close`) while holding. Offline at the 12-09
door's height, both with the 3 cm handle clearance and the chair not moved, the
flick planned from 35 of 216 chair positions and 1 of 13 recorded parks;
`close_base` planned from 50 and 3, in 4.0 s median and 9.3 s at worst against
the flick's 19.7 s and 35.8 s (wall time of the whole search). They cover different positions: 13 plan with
both, and the flick reaches more of the far side, where `close_base` finds no
push start (`data/close_speed/runs/close_robot`). The flick stays available as
a direct goal and still picks its strategy by the gripper. A close's result has `close_strategy`
(`flick` or `push`). As before, a close writes nothing to the world state: the
door's seal isn't measured, and the close never touches the gripper.

Where the chair stands decides whether `close_base` plans, and the place is
different with the container in the hand. With `ui_close_line_up` on, **Close
Fridge Door** first guides the person there on the scene camera, before
anything moves (`close_line_up.py`, the microwave's floor box from #173). It
takes `close_base`'s own look (the open door's plane and the cabinet front)
until two looks agree, which fixes the fridge in odom; then only the wheel
odometry moves the box, as in the microwave's guide. It doesn't look again once
the chair stands still (`RELOOK`): in the twin, a look from near the holding
target sometimes took the fridge's inside wall for the door and put the hinge
up to 7.6 cm off, where the first look had it within 3 cm.

The box on the floor is gen_1_5's chair (centred on base_link, as in the
microwave's guide) where `arm_mount` sees the hinge at `close_line_up.TARGETS`,
grown by the tolerance, and the words steer to it. It is drawn with the open's
floor box (`floor_box.py`, #215). The guide counts the chair as parked (green)
wherever `close_base` planned on the bench, not only inside the box: every
bench position within 5 cm and 4° of the fridge as the chair sees it must have
planned, with bench positions on both sides of it on every axis
(`close_line_up.PlannedRegion`, the sweeps in `close_line_up_region.jsonl`).
That accepts about 3.3 times as many places as the box empty-handed (2.1 times
holding). None of the region's places is a refused bench position. Checked on
240 random places the region accepted, benched afresh: empty, 105 of 106
planned, the one refusal cuRobo's own post-check, which planned 4 of 4 times
when benched again (`base_close.reach_round` now plans it once more); holding,
101 of 103, the 2 refusals pushes meeting the door 8 cm from the hinge. Those
benches are in the region too. Once parked, the chair stays parked while a point 2 cm and 2°
nearer the target still is. The person presses **Close the door**, or **Close
anyway** at any time; `close_base` then looks and plans from wherever the chair
is. After 3 looks that found no open door, the panel says the camera can't see
it. The guide waits up to 3 s for the chair's odometry: the press's scene
camera brings a new TF buffer, and it gets `odom -> base_link` only with the
next `/tf`.

With `ui_planning_view` on (the default, and the open's switch too), a close on
the touchscreen shows what `close_base` checks before the arm moves
(`close_view.py`, on the shared `door_common.ui_view`). The overlay is the live
scene camera. On it are drawn the open door's free edge (a ring) and each route
checked, from the hand round the free edge to the pre-push and along the push
line. A refused route fades out in grey with its reason, and the chosen one
turns solid blue. A "From above" card shows the same routes with the door, and
the panel's text and bar follow the steps (Look, Plan, Close). With the
container in the hand, each turn of the hand is one option, and its route is the
planner's own reach-round. The overlay comes down as the arm starts to reach
round. A refused close leaves its last picture up beside the failure notice.

The targets put the hinge 0.96 m ahead and 0.05 m left of `arm_mount` with the
cabinet front square (empty hand), and 1.06 m ahead, 0.07 m right, with the
front turned 4° (holding). Each is the middle of the region where `close_base`
planned on the bench, on the 12-09 door with the merged code: 462 of 703 chair
positions planned empty-handed, 219 of 605 holding. The tolerance is one per
hand (`close_line_up_tolerance_empty` and `_holding`: along, across, yaw). Every
bench position inside it planned: 80 of 80 inside ±10 cm, ±12 cm, ±8° empty,
and 30 of 30 inside ±8 cm, ±10 cm, ±8° holding. The bench is the twin's door at the 12-09
door's height, not the robot's fridge: on 12-10 at 10 pm the holding close
refused on the robot from a place the bench plans from. The three
12-10
hardware `close_base` runs that reached the door had the chair within 10 cm and
8° of the empty target; the two that refused had it 25 cm too close.

Select `fridge: fridge_hook` under `selections` in a Sheppy profile that
includes the orchestrator, UI bridge, wrist RGB-D, SAM 3, arm and planner.
The deployments profile `gen_1_5_fridge_hook` selects it with the touchscreen.
Start one fridge engine per ROS domain. The image uses `allow_execute: false`
by default. For an attended run with someone at the e-stop, enable
`allow_execute` in Sheppy's parameter panel. Send `open` with no goal
options with the arm at the start pose, or press **Open**.

The fragment's defaults are the gen_1_5 chair's: the 30° mount
(`mount_tilt_deg`), its start pose (`start_joints_deg`) and the kitchenette
fridge with the extended handle (`handle_length_m` and the hinge and door
dimensions). Another cell overrides those in its profile.

The arm looks twice, fits the bar and door in the arm mount frame, and checks
the full sweep against the planner's collision world. It closes firmly and
pulls through the seal to 8°. Expect a stop of about a second while the jaws
open 3 mm and close with a light squeeze. The arm pulls the rest of the way
under joint impedance, then releases and backs off. A cancel stops the
motion. If a stop leaves the hand on the bar, an attended
`open` with `{"release_only": true, "execute": true}` requests release
and a planned straight withdrawal from the settled arm pose.

| Parameter                                        | Default and purpose                                                                                                                     |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `open_profile` / `open_hook_fallback`            | `hook` / `false`. A hook plan that fails is refused before motion.                                                                      |
| `grasp` / `open_hook_tilt_deg`                   | `front` / `5`. Approach across the bar, tilted 5° nose-down.                                                                            |
| `open_hook_firm_deg` / `open_hook_relax_force_n` | `8.0` / `13.0`. Pause at 8° and loosen only below the force limit in newtons.                                                           |
| `open_hook_let_go`                               | `true`. A failure after the jaws close on the bar lets go and backs off. `false`: stop.                                                 |
| `open_hook_force`                                | `0.02`. Gripper force setting after the seal breaks.                                                                                    |
| `open_grasp_deeper_m` / `open_hook_lineup_m`     | `0.02` / `0.08`. Grasp 20 mm deeper and line up 8 cm out.                                                                               |
| `open_hook_lags_deg`                             | `[55, 45]`. Try those end angles between the hand and door in order.                                                                    |
| `open_hook_approach_plan_s`                      | `4.0`. The approach's cuRobo plan is given up after this long; the hook refuses.                                                        |
| `open_hook_library_refuse`                       | `false`. `true` refuses at once where the library's near handles all refused.                                                           |
| `open_jaws_on_approach`                          | `true`. Closed jaws open while the approach runs; it stops 6 cm out if they are not open by then.                                       |
| `open_pull_kq` / `open_pull_zeta`                | Stiffness 400 for joints 1–4, 60 for the wrist, damping ratio `1.5`.                                                                    |
| `open_grasp_offset_m`                            | `0.10`. Grasp 10 cm above the middle of the bar.                                                                                        |
| `open_speed`                                     | `0.5`. Default trajectory speed scale.                                                                                                  |
| `close_speed`                                    | `0.7`. Speed scale of a `close` goal with no `speed` (sent directly).                                                                   |
| `open_contact_thresholds`                        | `[24, 24, 18, 18, 7, 7, 7]`. The driver's contact thresholds (N·m) while an open is on the door.                                        |
| `close_contact_thresholds`                       | `[16, 16, 12, 12, 6, 6, 4]`. The same for the close's arm motion.                                                                       |
| `close_base_contact_thresholds`                  | `[16, 16, 12, 12, 6, 6, 4]`. The same for `close_base`'s push and back-off.                                                             |
| `open_base_moves`                                | `false`. The open plans no wheelchair move.                                                                                             |
| `open_hook_home_preset` / `cabinet_bay_file`     | `home` / empty. After the back-off the arm goes to the `home` preset; the standard collision world.                                     |
| `open_hook_home_ahead`                           | `true`. The way to that preset is planned while the arm backs off, then run; else `go_to_preset`.                                       |
| `open_hook_hold_before_release`                  | `false`. `true` holds the measured joints before the jaws open. Not cleared for use on the arm (below).                                 |
| `look_from_scene`                                | `false`. `true` lets `go_to_start` choose the look pose from the scene camera's view of the handle.                                     |
| `look_standoff_m` / `look_height_m`              | `0.45` / `0.20`. Where that look puts the wrist camera: out from the handle and above it, in metres.                                    |
| `open_swing_checks`                              | `local`. The swing's door checks in the node, with cuRobo's spheres and test. `pose`: a request each.                                   |
| `open_hook_library`                              | `packaged`. The plan library that orders the lags and seeds the approach. `""`: none.                                                   |
| `close_library`                                  | `packaged`. The close's plan library, which orders its push starts and back-outs. `""`: none.                                           |
| `close_plan_s`                                   | `40.0`. The close's search time limit (s): past it, it refuses with the moves it tried. `0`: none.                                      |
| `open_fresh_start_frame`                         | `false`. `true` saves a start frame captured after the goal, not the camera's last from before.                                         |
| `planner_poll_s`                                 | `0.0` (= `arm.poll_s`). How often a planner request polls for its answer, in seconds, up to 0.05.                                       |
| `planner_fork_local_legs`                        | `true`. The node's own IK and door checks in a forked child, clear of its other threads.                                                |
| `detect_fork_fit`                                | `true`. Each look's handle fit in a forked child, clear of the node's other threads.                                                    |
| `record_bag`                                     | `false`. `true` records a rosbag of the cameras and TF into each run's folder under `data_dir/runs`.                                    |
| `ui_planning_view`                               | `true`. The open and `close_base` from the UI show their routes on the camera until the arm moves.                                      |
| `ui_close_line_up`                               | `true`. **Close** first guides the chair to where the close plans (floor box). `false`: none.                                           |
| `close_line_up_tolerance_empty` / `_holding`     | `[0.10, 0.12, 8.0]` / `[0.08, 0.10, 8.0]`. The box round the target (along m, across m, yaw deg); parked is wherever the bench planned. |
| `debug_files`                                    | `false`. `true` writes each run's log, console, frames and `close_base` plan. Off: only state files.                                    |
| `open_execute` / `allow_execute`                 | `true` / `false`. A default goal requests motion. The deployment gate makes it a dry run until enabled.                                 |

On December 1, 2026, the hook took 27–39 s from goal to result at speed scales
0.3–0.7, with 6–12 s of planning and about 4.5 s of pulling. The
pull-then-push open took 124 s that day. Speed 1.0 did not improve on 0.7.
On December 6, 2026, on the gen_1_5 chair, two pulls at 0.6 stopped on the
driver's contact stop with the door near 30° and two at 0.5 completed.
On December 8, on the fragment's defaults, two opens completed with the door
at 94° and 93°, one stopped on a gripper reading of zero taken as a lost
grip (the grip check now skips it) and two were refused in planning.

The hook pull watches its grip only until the door, judged from the hand, is
70° open (`HOOK_GRIP_CHECK_UNTIL_DEG` in `open_door.py`). A loose bar after that
is logged and doesn't stop the pull or fail the open: on December 9 and 10 the
jaws loosened at 82°, 84° and 94°, with the door most of the way open. A grasp
that misses the bar backs out through the line-up to the start pose before the
open refuses, so the arm is ready for another try.
In the earlier tilt comparison, 25° completed 4 of 5 pulls at 0.05 and 0
of 3 at 0.02. At 5° and 0.02, one pull was attempted and completed. These
are small samples.

An executed open raises the arm driver's contact thresholds to
`open_contact_thresholds` through `/set_contact_thresholds` once the hand is
at the handle, before the gripper closes. It asks for the driver's default,
`[16, 16, 12, 12, 4, 4, 4]` N·m, when the back-off or the push-open that
follows the pull is over, and when the action ends, whether it finished,
failed or was cancelled. The look, the approach and a grasp retry's retreat
run on the default. `release_only` and the push after a wheelchair move raise
them for the whole action. What follows the pull stays raised to its end: a
push-open's wheelchair move, a pull-only open's moves round the door, and the
move to `open_hook_home_preset` when that is set. If the default does not
come back, the node logs an error and asks again when the next action starts.
An open that stops with the hand on the handle has the default back while the
door may still load the wrist. The driver's contact stop also watches a still
arm: if that load is over the default, the arm stops on contact and needs
`/clear_faults` before `release_only` can open the gripper. The values are the
driver's loose profile, which the open used on December 6. With the driver's
observer replayed over that day's four pulls (joint states at about 23 Hz),
the two that finished, at speed 0.5, peaked at 5.3 N·m on joint 5 and 5.5 on
joint 6, and the two that stopped, at 0.6, did so as joint 6 passed 6. Joints
1–4 peaked at 8.8, 7.6, 6.7 and 7.4, and joint 7 at 0.9. On December 8, on
`[16, 16, 12, 12, 7, 7, 4]` and with the grasp 3 cm deep, joint 3 stopped an
open at 12.09 N·m against 12 as the jaws closed on the bar; the two opens that
completed that day ran on the loose profile at 0.5. Joints 5 and 6 at 7 on top
of the loose profile would cover both days and has not been run.
The close's arm motion runs on `close_contact_thresholds`,
the default with joints 5 and 6 at the 6 N·m the loose profile gave them:
over two closes that day no joint passed 3.4 N·m, and joint 6 reached 1.4.
That motion is one joined trajectory, so its moves to the push start are
raised as well.
`close_base` has not been recorded. Its push and the back-off off the door
run on `close_base_contact_thresholds`, the same values; the reach around the
door before it and the move home after it run on the default.

With `open_hook_hold_before_release` on, the node sends one 0.1 s position
trajectory at the joints it has just measured before the hook's jaws open, so
the wrist does not go back to the planned stop when the bar lets it go. It
opens no streaming session. It sends the hold only when the joint reading is
under 0.1 s old and no joint moves faster than 3°/s. If the driver rejects the
goal, nothing was sent and the jaws open as they do with the option off. If the
driver accepts the hold and it then fails, or the arm ends more than 0.2° from
those joints, or the reading that confirms it is stale, the run stops with the
jaws closed and the door file kept. Recover with `release_only`. This option
is not cleared for use on the arm. It has been measured in simulation only,
and when the driver halts with a failed feedback read it can command joints it
cached at the end of the pull while the bar is gripped. Keep it `false` until
the driver's halt path is fixed.

The bar slipped at 39° with the original grip. With 12 mm of extra depth
the bar still slid to the fingertips near the end of two pulls. Added depth of
16 mm reduced closure drift to 0.013 and 20 mm reduced it to 0.009. The
20 mm default is the current bound. A deeper setting may need a higher
bound. Raising
the pull damping ratio to 1.5 reduced joint 5's peak tracking error from
17.5° to 11.6°. At 5° tilt, joint 7's peak error dropped from 15.3° to 3.4°
and finger creep disappeared in the test run. The approach at 0° did not
plan. A 0.9° replan threshold at the regrasp shortened the stop from about
5 s to 1.2 s. The withdrawal plan starts from the joints after they settle.

The handle needs to be about 0.75–0.80 m in front of the arm mount. Closer
poses can hit the elbow joint limit. A 13 mm change in a handle reading
turned a workable plan into a refusal. Hand rotation about the bar follows a
fixed schedule. At the final parking position, grasping at the middle
hit the elbow limit and 2 cm higher worked. Grasps more than about 5 cm
above the middle can lose the bar.

The final attended run succeeded in 39 s at speed 0.6. It pulled to 94°,
backed off in position control with 0.0 cm measured end error, and reached
the optional `home` preset within 0.01°. Position-controlled back-off ran
twice on the arm and the home move ran once. Keep `home` off by default. It
needs the Gen1.5 armrest model and exact joint-space planning from
rammp-org/rammp-deployments#216 and rammp-org/rammp-deployments#217. With
the older seat model the preset collides and the driver can fall back to a
different arm configuration. The raised lag cap has yet to complete on the
arm. Cabinet-aware geometry was checked in simulation and ships off. The
firm-to-light jaw check was relaxed from 0.002 to 0.01. That change and the
port await independent review.

Sheppy leaves the running node in place when only the image behind
`:dev` changes. Recreate the node to pick up that image. On the chair,
three address changes on the `eno1` interface interrupted DDS discovery.
Each required restarting the deployment stack.

## Tests

Run `make test` for the fragment and UI checks and `make test-arm` for the
planning and motion tests in the Humble test image. Tests that use the local
WS11 recordings skip unless `FRIDGE_HOOK_REPLAY_ROOT` points to a read-only
mount of the original source tree inside that container. Use
`ARM_TEST_DOCKER_ARGS` to pass the mount and environment variable.
