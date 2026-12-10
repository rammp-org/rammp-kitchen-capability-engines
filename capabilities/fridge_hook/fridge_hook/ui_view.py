"""The fridge open's words and cues for the chair's planning view (door_common.ui_view, the node's
`ui_planning_view`): its steps (stage_viz.STAGES), the lines that end an option of its search, its door from above."""

import re

from door_common.ui_view import Script, UiView

from .stage_viz import STAGES, door_geometry

LOOKING = ("Looking for the fridge handle. The arm is holding still.", "Looking", 10.0)
PLANNING = (
    "Found the handle. Working out a safe way to open the door (checking option {n}). The arm is holding still.",
    "Planning",
    25.0,
)
PLANNED = ("Found a way to open the door. The arm is about to move.", "Planning", 40.0)
STEPS = {
    1: LOOKING,
    2: LOOKING,
    3: PLANNING,
    4: PLANNING,
    5: PLANNING,
    6: ("Reaching for the handle.", "Reaching", 45.0),
    7: ("Gripping the handle.", "Gripping", 55.0),
    8: ("Pulling the door open.", "Opening", 65.0),
    9: ("Letting go of the handle.", "Letting go", 80.0),
    10: ("Moving the hand away from the door.", "Moving away", 88.0),
    11: ("Moving the arm back.", "Moving away", 95.0),
}
APPROACH = 6  # from here the arm moves: the planning picture is taken down


def script(measured, hinge_direction=1):
    """The fridge's Script. `measured`: the node's MEASURED parameters; `hinge_direction`: 1 hinge on the left."""

    def door_line(det):
        door = door_geometry(det["handle"], det["normal"], measured, hinge_direction)
        return door["hinge"], door["hinge"] - door["along"] * door["width"]

    return Script(
        stages=tuple((index, pattern) for index, _, pattern in STAGES),
        steps=STEPS,
        planning=(3, 4, 5),
        planned=PLANNED,
        hide_at=APPROACH,
        refused=re.compile(r"declined|candidate rejected"),
        chosen=re.compile(r"preflight selected|^\s*plan: "),
        door_line=door_line,
    )


def view(ui, measured, hinge_direction=1, log=None):
    """The fridge open's UiView."""
    return UiView(ui, script(measured, hinge_direction), log=log)
