"""Close the microwave or fridge door by hand: the arm holds still out in front of the chair, the user drives the
chair so the arm pushes the door shut, then taps Closed and the arm goes home.

    microwave_manual_close  cuRobo takes the arm to microwave_joints (microwave_place's drive_in_joints, #209)
    fridge_manual_close     the same, to fridge_joints

Each action shows only on its own appliance. Nothing is seen and nothing is measured: the user confirms the path in
front of the chair is clear before the arm goes out, and decides when the door is shut.

The driver's contact stop watches the still arm too, and its default profile trips on a door push. So from the arm's
arrival until the action ends (the push and the move home), the thresholds are raised to contact_thresholds; the
driver's default comes back however the action ends.

    ros2 launch manual_close manual_close.launch.py use_orchestrator:=false mock:=true
    make action CAP=manual_close ACTION=microwave_manual_close
"""

import math
import time

from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_engine.driver_state import ArmError
from capability_ui import PROMPT_TIMEOUT_S, STOP, STOPPED_MESSAGE, RunUI, cancel_own_run
from door_common.contact import ContactThresholds, parameter

# microwave_place's drive_in_joints (#209, gen_1_5): the hand out in front of the chair at x 0.75, y -0.15, z 0.33 m in
# arm_mount, level.
READY_JOINTS = [0.31241, 0.06458, -2.87107, -2.19911, 0.47124, 1.35438, -0.50265]
PARAMS = {
    "microwave_joints": READY_JOINTS,
    "fridge_joints": READY_JOINTS,
    "speed_scale": 0.3,  # of cuRobo's speed, out and home
    # N.m, joints 1..7: the driver's contact stop while the user pushes the door with the arm, and on the way home.
    # The deployed contact_thresholds_ceiling (rammp-deployments #343); the driver refuses a value over its ceiling.
    "contact_thresholds": [30.0, 30.0, 22.0, 22.0, 9.0, 9.0, 9.0],
}
CLEAR = {"button_id": "clear", "label": "Path is clear"}
CLOSED = {"button_id": "closed", "label": "Closed"}
STILL_OUT = (
    "The arm is out in front of the chair. To bring it home, back away from the door, run Close Door Manually again, "
    "tap Path is clear, then Closed."
)
BEAT_S = 20.0  # ctx.progress while waiting on the user: the orchestrator cancels a run silent for 120 s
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
        self.cfg["contact_thresholds"] = parameter("contact_thresholds", self.cfg["contact_thresholds"])
        self._contact = ContactThresholds(self, self.arm)

    def execute(self, action_id, params, ctx):
        appliance, joints_name = DOORS[action_id]
        joints = [float(q) for q in self.cfg[joints_name]]
        if len(joints) != 7 or not all(math.isfinite(q) for q in joints):
            raise EngineError(
                "bad_params",
                f"{joints_name} must be seven joint angles in radians -- nothing moved",
            )
        ui = RunUI(ctx, f"Close {appliance}", cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        self._contact.restore()  # asks only if the default did not come back when the last action ended
        if self.orchestrated:
            self._ask(
                ui, ctx, "The arm will reach out in front of the chair. Is the path clear?", CLEAR, "Nothing moved."
            )
        self._move(
            ui, ctx, "Moving the arm out in front of the chair.", lambda: self._go_to_joints(joints, joints_name)
        )
        if not self.orchestrated:  # no UI to tap Closed on
            self.get_logger().info("standalone: ending with the arm out in front of the chair")
            return {"closed": False, "home": False}
        with self._contact.during(self.cfg["contact_thresholds"]):
            return self._push_and_home(appliance, ui, ctx)

    def _push_and_home(self, appliance, ui, ctx):
        door = f"{appliance} door"
        try:
            self._ask(
                ui,
                ctx,
                f"Drive the chair so the arm pushes the {door} shut. Then back away from the door and tap Closed: "
                "the arm goes home.",
                CLOSED,
                STILL_OUT,
            )
        except Cancelled:
            if ui.user_stopped:  # RunUI.ask's Stop shows nothing: say where the arm is and how to bring it home
                ui.notice(f"{STOPPED_MESSAGE} {STILL_OUT}", title=f"{ui.title}: stopped", style="warning")
            raise
        ctx.update_object(self.instance_id, opened=False)
        self.get_logger().info(f"{door} closed by the user")
        self._move(ui, ctx, "Door closed. The arm is going home.", self._go_home)
        return {"closed": True, "home": True}

    def _ask(self, ui, ctx, message, button, left):
        """`message` with `button` and Stop, until `button` is tapped. Stop cancels the action (RunUI raises); no tap
        in PROMPT_TIMEOUT_S fails it, saying what the arm was `left` like. A panel whose UI goal ended is re-sent."""
        ui.send(message, [button, STOP])
        start = time.monotonic()
        while time.monotonic() - start < PROMPT_TIMEOUT_S:
            ctx.progress("wait", 100.0, f"waiting for {button['label']} on the UI", pausable=False)
            if ui._wait({button["button_id"]}, BEAT_S) == button["button_id"]:
                return
        ui.error(f"No {button['label']} tap in {PROMPT_TIMEOUT_S / 60:.0f} minutes. {left}")
        raise EngineError(
            "no_answer", f"no {button['label']} within {PROMPT_TIMEOUT_S:.0f} s. {left}", recoverable=True
        )

    def _move(self, ui, ctx, message, go):
        """`go()` under the Stop panel; True from it or EngineError("stopped"), shown on the UI."""
        try:
            ui.motion(message, lambda: self._reached(ctx, go))
        except EngineError as error:
            ui.error(f"The arm stopped: {error}.")
            raise

    def _reached(self, ctx, go):
        try:
            if go():
                ctx.checkpoint()  # a Stop as the move ended (self.arm checks only until then) is a cancel, not success
                return
            why = self.arm.last_error or "the driver gave no reason"
        except ArmError as error:
            why = str(error)
        raise EngineError("stopped", why)

    def _go_to_joints(self, joints, joints_name):
        return self.arm.go_to_joint_config(joints, joints_name, speed_scale=self.cfg["speed_scale"])

    def _go_home(self):
        return self.arm.go_to_preset("home", speed_scale=self.cfg["speed_scale"])


def main():
    run(Capability)


if __name__ == "__main__":
    main()
