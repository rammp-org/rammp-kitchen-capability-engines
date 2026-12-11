"""The microwave close's words and cues for the chair's planning view (door_common.ui_view, the node's
`ui_planning_view`), as fridge_hook's close_view.py for close_base: while the close plans, the UI's camera overlay is
the live scene camera with every candidate the search checks drawn on it (the way above the door, then down, the sweep
and the seat; close_door.try_points) and a "From above" card, until the arm starts to move.

The door is the one the close plans on, from the world state's microwave (scene_door; close_door.view_door: the open
door's handle is the ring, its hinge-to-handle line the card's door). Its search runs in a process of its own
(close_door.plan_apart), which sends each candidate back as it checks it; a candidate that fails is said to the view
alone ("close: option declined"), the one that passes ends the search with the close's plan line. The scene camera's
subscriptions are the view's own (`scope`), closed as soon as the picture comes down:
none of them runs while the arm streams its push."""

import re
import threading
from dataclasses import replace

from door_common.ui_view import Script, UiView

PLANNING_STAGE, REACHING_STAGE = 3, 6
STAGES = (
    (PLANNING_STAGE, r"^close: planning the push"),
    (REACHING_STAGE, r"^close: reaching above the door"),
    (7, r"^close: (down|sweep|seat) ended"),
    (8, r"^close: back-off ended"),
)
STEPS_CARD = ("Door", "Plan", "Close")


def steps(holding):
    """The panel's text, phase and percent at each stage; holding: with the container in the hand."""
    held = " with the container in the hand" if holding else ""
    return {
        PLANNING_STAGE: (
            f"Working out a safe way to push the microwave door shut{held} (checking option {{n}}). "
            "The arm is holding still.",
            "Planning",
            25.0,
        ),
        REACHING_STAGE: (f"Reaching above the microwave door{held}.", "Reaching", 45.0),
        7: (f"Pushing the microwave door shut{held}.", "Closing", 65.0),
        8: ("Moving the arm back.", "Moving away", 90.0),
    }


def door_line(det):
    """The open door from above: its hinge to the handle (close_door.view_door)."""
    return det["hinge"], det["handle"]


def script(holding=False):
    """The close's Script."""
    return Script(
        stages=STAGES,
        steps=steps(holding),
        planning=(PLANNING_STAGE,),
        planned=("Found a way to push the door shut. The arm is about to move.", "Planning", 40.0),
        hide_at=REACHING_STAGE,
        refused=re.compile(r"^close: option declined"),
        chosen=re.compile(r"^close: .*push \d+ cm from the hinge"),
        door_line=door_line,
    )


class CloseView(UiView):
    """The shared view with the close's words on the card, and its own scope for the scene camera, closed (on the
    action's thread) once the picture comes down or the view ends."""

    scope = None

    def say(self, line):
        super().say(line)
        if not self.before_handle and threading.get_ident() == self._owner:
            self.close_scope()

    def end(self, failed=False):
        super().end(failed)
        self.close_scope()

    def close_scope(self):
        scope, self.scope = self.scope, None
        if scope is not None:
            try:
                scope.close()
            except Exception as e:  # noqa: BLE001 -- the view never stops a close
                self._oops("closing the camera", e)

    def overlay(self, T_cam_S=None, K=None, size=None, now=None):
        from ramms_ui_tools.progress import Checklist

        shown = super().overlay(T_cam_S, K, size, now)
        return replace(
            shown,
            layers=tuple(
                replace(layer, steps=STEPS_CARD) if isinstance(layer, Checklist) else layer for layer in shown.layers
            ),
        )


def view(ui, holding=False, log=None):
    """The close's planning view."""
    return CloseView(ui, script(holding), log=log)
