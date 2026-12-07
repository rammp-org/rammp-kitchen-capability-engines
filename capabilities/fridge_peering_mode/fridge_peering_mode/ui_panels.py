"""What the touchscreen shows while an action runs: one panel, with Stop, that follows the run.

The sessions already say what they are doing through ctx.progress(phase, pct, message). Narrated
wraps the action's ctx so each of those also updates the panel (capability_ui.RunUI.moving), in
the user's words (panel_text) instead of the log's. Nothing here commands the arm.
"""

from capability_ui import sentence

START = "Getting ready to look inside the fridge. The arm may move."
BASE = "Taking over the joystick: the wheelchair will not drive until this ends."
DONE = "Done. The arm is holding still."


def panel_text(phase: str, message: str = "") -> str:
    """The panel's message for a ctx.progress(phase, ..., message)."""
    message = str(message or "")
    if "SHARED" in message:
        return BASE
    if phase == "scene_homing":
        return "Finding the fridge and moving the wrist camera in front of it. The arm may move."
    if phase == "homing":
        return "Looking for the fridge's back wall to line the camera up with it."
    if phase == "unwind":
        return "Turning the arm away from a joint limit first: the arm is moving."
    if phase == "searching":
        if message.startswith("fridge detected"):
            return "Fridge found. Let go of the joystick: the arm moves in front of it by itself."
        return (
            "In front of the fridge. Its back wall isn't detected yet: move the joystick to look "
            "around."
        )
    if phase == "teleop":
        return "Move the joystick to look around. Let go to hold the camera still."
    if phase in ("detect", "plan", "grasp"):  # take_out: its own messages read well
        return sentence(message)
    return START


class Narrated:
    """The action's ctx, with every progress() also shown on the UI panel."""

    def __init__(self, ctx, ui, dry_run: bool):
        self._ctx = ctx
        self._ui = ui
        self._prefix = "DRY RUN, the arm will not move. " if dry_run else ""
        self._shown = None

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, pct, message="", pausable=True):
        self._ctx.progress(phase, pct, message, pausable)
        text = self._prefix + panel_text(phase, message)
        if text != self._shown:  # re-sending an open panel redraws it on the UI
            self._shown = text
            self._ui.moving(text)
