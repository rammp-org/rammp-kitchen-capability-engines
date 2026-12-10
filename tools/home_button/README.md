# Home and gripper buttons

Two round buttons floating over the touchscreen app, up whenever its magnifier is: Home above the
magnifier, the gripper above the eye. A tap asks the orchestrator to run an action of the
[`go_home`](../../capabilities/go_home/docs/interface.md) engine; nothing here commands the arm.

- **Home** sends the arm home and leaves the gripper as it is. While the arm moves it is Stop.
- **The gripper's** says what a tap does, OPEN or CLOSE.
- Both are dimmed, and a tap does nothing, while a task runs.

| File                       | Where it runs                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------- |
| `button.py`                | The robot's computer, on the app's X display: the windows. Python, Tk and libX11 only |
| `link.py`, `link_state.py` | The `go_home` image: between the windows (a local socket) and ROS                     |
| `draw.py`                  | A Mac, once: draws `img/`. `img/magnifier.png` is what `button.py` looks for          |

It needs the `go_home` engine running and an orchestrator with `objectless_actions`. On the robot's
computer, with the robot's DDS options from the deployment manifest:

```bash
tools/home_button/start.sh <go_home image> -e ROS_DOMAIN_ID=0 -e CYCLONEDDS_URI=... -v ...
tools/home_button/start.sh stop
```
