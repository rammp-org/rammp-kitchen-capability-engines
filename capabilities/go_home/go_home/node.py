"""The touchscreen's Home and gripper buttons (tools/home_button).

Home: the driver's `home` preset, the gripper left as it is. Open, Close: the gripper alone, the
arm still. They are about no object, so no perception class is claimed; the orchestrator runs them
without a selection.
"""

from capability_ui import RunUI, cancel_own_run

from capability_engine import Action, CapabilityEngine, EngineError, run
from go_home.motion import HomeFailed, close_gripper, go_home, home_news, open_gripper


class Capability(CapabilityEngine):
    display_name = "Go Home"
    perception_classes = []
    required_resources = ["arm", "gripper"]
    state_reads = ["gripper", "system_status"]
    state_writes = ["gripper", "system_status"]
    actions = [
        Action("home", "Home"),
        Action("open_gripper", "Open gripper"),
        Action("close_gripper", "Close gripper"),
    ]

    def __init__(self):
        super().__init__("go_home")
        self.declare_parameter("allow_execute", False)
        self.declare_parameter("speed_scale", 0.2)

    def execute(self, action_id, params, ctx):
        if params:
            raise EngineError("bad_params", f"{action_id} takes no params")
        title = "Home" if action_id == "home" else "Gripper"
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        if not self.mock and not self.get_parameter("allow_execute").value:
            ui.refuse("This button is turned off on this robot. Ask the operator to turn it on.")
            raise EngineError("not_allowed", "allow_execute is off")
        step = {"home": self._home, "open_gripper": self._open, "close_gripper": self._close}
        try:
            if action_id == "home":
                news = ui.motion("The arm is going home. Press Stop to stop it.", step[action_id])
            else:  # over in a second: no panel unless it fails
                news = step[action_id]()
            if news and self.orchestrated and not ctx.write_world_state(**news):
                raise EngineError("state_not_saved", "Done, but the screen was not told.", True)
        except HomeFailed as error:
            if not ui.user_stopped:
                ui.error(str(error), title="Couldn't get home" if action_id == "home" else None)
            raise EngineError(error.code, str(error), recoverable=True) from error
        return {}

    def _home(self):
        news = home_news(self.world_state_snapshot)
        go_home(self.arm, self.get_parameter("speed_scale").value)
        return news

    def _open(self):
        open_gripper(self.arm)
        return {"gripper": {"holding": None}}

    def _close(self):
        close_gripper(self.arm)


def main():
    run(Capability)


if __name__ == "__main__":
    main()
