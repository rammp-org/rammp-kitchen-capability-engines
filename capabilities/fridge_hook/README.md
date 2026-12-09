# Fridge hook open

This experimental alternative opens the fridge with one pull. The hand grasps
the bar from the front and pivots about it as the door swings. The existing
`fridge` capability pulls partway, releases, goes around the door, and pushes
it open. The hook package uses the same `fridge` engine id.

The touchscreen has three buttons, one press each:

| Button id                 | Label                            | What it runs                                            |
| ------------------------- | -------------------------------- | ------------------------------------------------------- |
| `open_door`               | Open Fridge                      | `go_to_start` at speed 1, then `open`, in the one press |
| `close_door`              | Close Fridge Door                | `close`, at `close_speed`                               |
| `close_door_with_driving` | Close Fridge Door (with driving) | `close_base`, at its default settings                   |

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
planned without it. On its button, a close that ends anywhere other than on
the seated door is shown as a failure.

Select `fridge: fridge_hook` under `selections` in a Sheppy profile that
includes the orchestrator, UI bridge, wrist RGB-D, SAM 3, arm and planner.
The deployments profile `gen_1_5_fridge_hook` selects it with the touchscreen.
Start one fridge engine per ROS domain. The image uses `allow_execute: false`
by default. For an attended run with someone at the e-stop, enable
`allow_execute` in Sheppy's parameter panel. Send `open` with no goal
options with the arm at the start pose, or press **Open Fridge**.

The fragment's defaults are the gen_1_5 chair's: the 30° mount
(`mount_tilt_deg`), its start pose (`start_joints_deg`) and the kitchenette
fridge with the extended handle (`handle_length_m` and the hinge and door
dimensions). Another cell overrides those in its profile.

The image also carries a learned handle detector (`handle_model.py`, weights
and results in [`models/`](models/README.md)) and the TensorRT stack to run
it on the GPU. The node does not use it yet. Build its engine once per robot
with `ros2 run fridge_hook build_handle_engine`; it is kept in
`/fridge_data/engines`.

The arm looks twice, fits the bar and door in the arm mount frame, and checks
the full sweep against the planner's collision world. It closes firmly and
pulls through the seal to 8°. Expect a stop of about a second while the jaws
open 3 mm and close with a light squeeze. The arm pulls the rest of the way
under joint impedance, then releases and backs off. A cancel stops the
motion. If a stop leaves the hand on the bar, an attended
`open` with `{"release_only": true, "execute": true}` requests release
and a planned straight withdrawal from the settled arm pose.

| Parameter                                        | Default and purpose                                                                                     |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `open_profile` / `open_hook_fallback`            | `hook` / `false`. A hook plan that fails is refused before motion.                                      |
| `grasp` / `open_hook_tilt_deg`                   | `front` / `5`. Approach across the bar, tilted 5° nose-down.                                            |
| `open_hook_firm_deg` / `open_hook_relax_force_n` | `8.0` / `13.0`. Pause at 8° and loosen only below the force limit in newtons.                           |
| `open_hook_let_go`                               | `true`. A failure after the jaws close on the bar lets go and backs off. `false`: stop.                 |
| `open_hook_force`                                | `0.02`. Gripper force setting after the seal breaks.                                                    |
| `open_grasp_deeper_m` / `open_hook_lineup_m`     | `0.02` / `0.08`. Grasp 20 mm deeper and line up 8 cm out.                                               |
| `open_hook_lags_deg`                             | `[55, 45]`. Try those end angles between the hand and door in order.                                    |
| `open_hook_approach_plan_s`                      | `4.0`. The approach's cuRobo plan is given up after this long; the hook refuses.                        |
| `open_hook_library_refuse`                       | `false`. `true` refuses at once where the library's near handles all refused.                           |
| `open_jaws_on_approach`                          | `true`. Closed jaws open while the approach runs; it stops 6 cm out if they are not open by then.       |
| `open_pull_kq` / `open_pull_zeta`                | Stiffness 400 for joints 1–4, 60 for the wrist, damping ratio `1.5`.                                    |
| `open_grasp_offset_m`                            | `0.10`. Grasp 10 cm above the middle of the bar.                                                        |
| `open_speed`                                     | `0.5`. Default trajectory speed scale.                                                                  |
| `close_speed`                                    | `0.7`. Speed scale of a close whose goal has no `speed` (the UI's Close buttons).                       |
| `open_contact_thresholds`                        | `[24, 24, 18, 18, 7, 7, 7]`. The driver's contact thresholds (N·m) while an open is on the door.        |
| `close_contact_thresholds`                       | `[16, 16, 12, 12, 6, 6, 4]`. The same for the close's arm motion.                                       |
| `close_base_contact_thresholds`                  | `[16, 16, 12, 12, 6, 6, 4]`. The same for `close_base`'s push and back-off.                             |
| `open_base_moves`                                | `false`. The open plans no wheelchair move.                                                             |
| `open_hook_home_preset` / `cabinet_bay_file`     | `home` / empty. After the back-off the arm goes to the `home` preset; the standard collision world.     |
| `open_hook_home_ahead`                           | `true`. The way to that preset is planned while the arm backs off, then run; else `go_to_preset`.       |
| `open_hook_hold_before_release`                  | `false`. `true` holds the measured joints before the jaws open. Not cleared for use on the arm (below). |
| `look_from_scene`                                | `false`. `true` lets `go_to_start` choose the look pose from the scene camera's view of the handle.     |
| `look_standoff_m` / `look_height_m`              | `0.45` / `0.20`. Where that look puts the wrist camera: out from the handle and above it, in metres.    |
| `open_swing_checks`                              | `local`. The swing's door checks in the node, with cuRobo's spheres and test. `pose`: a request each.   |
| `open_hook_library`                              | `packaged`. The plan library that orders the lags and seeds the approach. `""`: none.                   |
| `open_fresh_start_frame`                         | `false`. `true` saves a start frame captured after the goal, not the camera's last from before.         |
| `planner_poll_s`                                 | `0.0` (= `arm.poll_s`). How often a planner request polls for its answer, in seconds, up to 0.05.       |
| `planner_fork_local_legs`                        | `true`. The node's own IK and door checks in a forked child, clear of its other threads.                |
| `detect_fork_fit`                                | `true`. Each look's handle fit in a forked child, clear of the node's other threads.                    |
| `open_execute` / `allow_execute`                 | `true` / `false`. A default goal requests motion. The deployment gate makes it a dry run until enabled. |

On December 1, 2026, the hook took 27–39 s from goal to result at speed scales
0.3–0.7, with 6–12 s of planning and about 4.5 s of pulling. The
pull-then-push open took 124 s that day. Speed 1.0 did not improve on 0.7.
On December 6, 2026, on the gen_1_5 chair, two pulls at 0.6 stopped on the
driver's contact stop with the door near 30° and two at 0.5 completed.
On December 8, on the fragment's defaults, two opens completed with the door
at 94° and 93°, one stopped on a gripper reading of zero taken as a lost
grip (the grip check now skips it) and two were refused in planning.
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
