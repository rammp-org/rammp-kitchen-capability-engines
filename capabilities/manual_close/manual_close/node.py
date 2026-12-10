"""Close the microwave or fridge door by hand: the arm holds still out in front of the chair, the user drives the
chair so the arm pushes the door shut, then taps Closed.

    microwave_manual_close  cuRobo takes the arm to microwave_joints (microwave_place's drive_in_joints, #209)
    fridge_manual_close     the same, to fridge_joints

Each action shows only on its own appliance. Nothing is seen and nothing is measured: the user decides the door is
shut. The arm stays where it is when the action ends.

    ros2 launch manual_close manual_close.launch.py use_orchestrator:=false mock:=true
    make action CAP=manual_close ACTION=microwave_manual_close
"""

import math
import time

from capability_engine import Action, CapabilityEngine, EngineError, run
from capability_engine.driver_state import ArmError
from capability_ui import PROMPT_TIMEOUT_S, STOP, RunUI, cancel_own_run

# microwave_place's drive_in_joints (#209, gen_1_5): the hand out in front of the chair at x 0.75, y -0.15, z 0.33 m in
# arm_mount, level.
READY_JOINTS = [0.31241, 0.06458, -2.87107, -2.19911, 0.47124, 1.35438, -0.50265]
PARAMS = {
    "microwave_joints": READY_JOINTS,
    "fridge_joints": READY_JOINTS,
    "speed_scale": 0.3,  # of cuRobo's speed, on the way out
}
CLOSED = {"button_id": "closed", "label": "Closed"}
BEAT_S = 20.0  # ctx.progress while the user drives: the orchestrator cancels a run silent for 120 s
# action id: (appliance, its joints parameter)
DOORS = {
    "microwave_manual_close": ("microwave", "microwave_joints"),
    "fridge_manual_close": ("fridge", "fridge_joints"),
}


class Capability(CapabilityEngine):
    display_name = "Manual close"
    perception_classes = ["microwave", "fridge"]
    required_resources = ["arm"]  # not the base: the user drives the chair during the action
    actions = [
        Action(action_id, "Close Door Manually", perception_classes=[appliance])
        for action_id, (appliance, _) in DOORS.items()
    ]

    def __init__(self):
        super().__init__("manual_close")
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}

    def execute(self, action_id, params, ctx):
        appliance, joints_name = DOORS[action_id]
        joints = [float(q) for q in self.cfg[joints_name]]
        if len(joints) != 7 or not all(math.isfinite(q) for q in joints):
            raise EngineError(
                "bad_params",
                f"{joints_name} must be seven joint angles in radians -- nothing moved",
            )
        ui = RunUI(ctx, f"Close {appliance}", cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        ctx.progress("move", 0.0, f"arm to {joints_name}", pausable=False)
        try:
            ui.motion("Moving the arm out in front of the chair.", lambda: self._move(joints, joints_name))
        except EngineError as error:
            ui.error(f"The arm stopped before it was in place: {error}.")
            raise
        return self._wait_closed(appliance, ui, ctx)

    def _move(self, joints, joints_name):
        try:
            if self.arm.go_to_joint_config(joints, joints_name, speed_scale=self.cfg["speed_scale"]):
                return
            why = self.arm.last_error
        except ArmError as error:
            why = str(error)
        raise EngineError("stopped", f"the arm did not reach {joints_name}: {why}")

    def _wait_closed(self, appliance, ui, ctx):
        """Closed ends the action; Stop cancels it (RunUI raises). Standalone (no UI) it ends at once."""
        door = f"{appliance} door"
        if not ui.send(
            f"Drive the chair so the arm pushes the {door} shut. Tap Closed once it is closed.",
            [CLOSED, STOP],
        ):
            self.get_logger().info("no UI: ending with the arm in place")
            return {"closed": False, "ui": False}
        start = time.monotonic()
        while time.monotonic() - start < PROMPT_TIMEOUT_S:
            ctx.progress("wait", 100.0, "waiting for Closed on the UI", pausable=False)
            if ui._wait({CLOSED["button_id"]}, BEAT_S) == CLOSED["button_id"]:  # Stop raises (ui's own cancel)
                ctx.update_object(self.instance_id, opened=False)
                self.get_logger().info(f"{door} closed by the user")
                return {"closed": True, "ui": True}
        ui.error(f"No Closed tap in {PROMPT_TIMEOUT_S / 60:.0f} minutes. The arm is still out in front of the chair.")
        raise EngineError(
            "no_answer",
            f"no Closed within {PROMPT_TIMEOUT_S:.0f} s; the arm is still out",
            recoverable=True,
        )


def main():
    run(Capability)


if __name__ == "__main__":
    main()
