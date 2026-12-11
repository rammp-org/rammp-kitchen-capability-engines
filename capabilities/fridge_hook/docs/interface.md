# Fridge hook interface

The ROS node and engine ID are both `fridge`. Send
`rammp_orchestrator_interfaces/action/ExecuteAction` to
`/fridge/execute_action` in standalone mode, or dispatch the same actions
through the orchestrator.

| Action        | Goal options                                                                                                                    |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `go_to_start` | `execute` and `speed`. The joint target is `start_joints_deg`, or a scene-camera look pose with `look_from_scene`.              |
| `open`        | Omit goal options to use the profile's hook defaults. Set `execute: false` for a dry run or `release_only: true` for recovery.  |
| `close`       | `execute` and `speed`. Uses the door geometry saved by the open. Holding the container (gripper closed), the push is the flick. |

The touchscreen has one open button, **Open Fridge**: it moves to the start
pose and opens with the wheelchair still. There is no wheelchair-drive open
button. There is one close button, **Close Fridge Door**: it runs `close_base`,
which reads the gripper and, holding the container, runs its level close.
With `ui_close_line_up` on, that button first shows the scene camera with a
box on the floor where the close plans (empty-handed or holding), until the
person presses Close the door or Close anyway.

The fragment lists the topics and the ROS parameters accepted from Sheppy.
The node reads aligned wrist RGB-D, queries SAM 3, and looks up the stamped
camera transform into the arm mount. The close and `close_base` read the scene
camera's aligned RGB-D: the close measures the wheelchair's move since the open
with it. It uses the arm-driver and cuRobo
interfaces through the capability engine. Its live diagnostics are optional.
See the [README](../README.md) for the default settings and recovery behavior.
