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

The engine registers the existing fridge UI entries. With base motion off,
use **Go to Fridge** and **Open Fridge Door**. The wheelchair-drive entries
request base motion explicitly and are refused by this configuration.

The fragment lists the topics and the ROS parameters accepted from Sheppy.
The node reads aligned wrist RGB-D, queries SAM 3, and looks up the stamped
camera transform into the arm mount. It uses the arm-driver and cuRobo
interfaces through the capability engine. Its live diagnostics are optional.
See the [README](../README.md) for the default settings and recovery behavior.
