# Fridge

Opens and closes the fridge door. Actions: `go_to_start`, `open`, `close`,
`close_base` (close with the arm and the wheelchair base together), and the
touchscreen buttons.

`open_profile` picks how the door opens. Set it per robot in the Sheppy
profile's params for the fridge:

| `open_profile`   | How the door opens                                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------- |
| `hook` (default) | One pull. The hand grasps the bar from the front and pivots about it as the door swings.                      |
| `standard`       | The push-open: pull partway (front grasp first, then side, `grasp: auto`), release, reach round, push to 90°. |
| `fast`           | The push-open with an early release, the short re-entry and feedback-settled replans.                         |

The `open_hook_*`, `open_grasp_deeper_m`, `open_grasp_offset_m` and
`open_pull_*` parameters tune the hook only. `standard` and `fast` keep the
push-open's tested grasp depth, grasp height and pull gains, so changing
`open_profile` alone switches the strategy. A goal's `profile` overrides it
for that goal.

Run the engine in a Sheppy profile that includes the orchestrator, UI bridge,
wrist and scene RGB-D, SAM 3, arm and planner. Start one fridge engine per
ROS domain. The image uses `allow_execute: false` by default. For an
attended run with someone at the e-stop, enable `allow_execute` in Sheppy's
parameter panel. Send `open` with no goal options or press **Open Fridge
Door** after **Go to Fridge**. `close_base` looks with the scene camera,
reaches round the door's free edge and pushes it shut while the base drives
forward (its goal settings are `base_close.SETTINGS`).

## The hook open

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
| `grasp` / `open_hook_tilt_deg`                   | `auto` (the push-open's) / `5`. The hook approaches across the bar, tilted 5° nose-down.                |
| `open_hook_firm_deg` / `open_hook_relax_force_n` | `8.0` / `13.0`. Pause at 8° and loosen only below the force limit in newtons.                           |
| `open_hook_force`                                | `0.02`. Gripper force setting after the seal breaks.                                                    |
| `open_grasp_deeper_m` / `open_hook_lineup_m`     | `0.02` / `0.08`. Grasp 20 mm deeper and line up 8 cm out.                                               |
| `open_hook_lags_deg`                             | `[65, 60, 55, 45]`. Try those end angles between the hand and door in order.                            |
| `open_pull_kq` / `open_pull_zeta`                | Stiffness 400 for joints 1–4, 60 for the wrist, damping ratio `1.5`.                                    |
| `open_grasp_offset_m`                            | `0.02`. Grasp 2 cm above the middle of the bar.                                                         |
| `open_speed`                                     | `0.6`. Default trajectory speed scale.                                                                  |
| `open_base_moves` / `base_max_distance`          | `false` / `0.0`. Keep the wheelchair stationary.                                                        |
| `open_hook_home_preset` / `cabinet_bay_file`     | Empty strings. Leave the arm at the withdrawn pose and use the standard collision world.                |
| `open_hook_hold_before_release`                  | `false`. `true` holds the measured joints before the jaws open. Not cleared for use on the arm (below). |
| `look_from_scene`                                | `false`. `true` lets `go_to_start` choose the look pose from the scene camera's view of the handle.     |
| `look_standoff_m` / `look_height_m`              | `0.45` / `0.20`. Where that look puts the wrist camera: out from the handle and above it, in metres.    |
| `open_swing_checks`                              | `pose`. `stretch` sends the swing's door checks that share a door world to cuRobo as one request.       |
| `open_fresh_start_frame`                         | `false`. `true` saves a start frame captured after the goal, not the camera's last from before.         |
| `planner_poll_s`                                 | `0.0` (= `arm.poll_s`). How often a planner request polls for its answer, in seconds, up to 0.05.       |
| `open_execute` / `allow_execute`                 | `true` / `false`. A default goal requests motion. The deployment gate makes it a dry run until enabled. |
| `mock_fail_repeat`                               | `1`. The mock raises each of its open/close failures this many times in turn, then succeeds. `0`: off.  |

On December 1, 2026, the hook took 27–39 s from goal to result at speed scales
0.3–0.7, with 6–12 s of planning and about 4.5 s of pulling. The
pull-then-push open took 124 s that day. Speed 1.0 did not improve on 0.7.
In the earlier tilt comparison, 25° completed 4 of 5 pulls at 0.05 and 0
of 3 at 0.02. At 5° and 0.02, one pull was attempted and completed. These
are small samples.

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
WS11 recordings skip unless `FRIDGE_REPLAY_ROOT` points to a read-only
mount of the original source tree inside that container. Use
`ARM_TEST_DOCKER_ARGS` to pass the mount and environment variable.
