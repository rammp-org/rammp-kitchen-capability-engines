"""The microwave open's words and cues for the chair's planning view (door_common.ui_view, the node's
`ui_planning_view`).

The open looks from the view pose, then searches the tilts in worker processes (a tilt with no swing that fits is
an option refused; their plans are not this process's to draw), then, once "planned in" is said, goes to the
line-up while cuRobo is asked for the push-open after the swing: each push-open option it can't plan is refused, and
"chosen:" ends the search. The plans drawn are self.arm's (watch_arm): the way to the line-up, then each push-open
option from the swing's end, joined to it by the swing about the hinge. The Stop panel's own words take over once the
hand has the handle (node._PanelCtx)."""

import re

import numpy as np
from door_common.ui_view import Script, UiView, arc

LOOKING = ("Looking for the microwave handle.", "Looking", 10.0)
PLANNING = (
    "Found the handle. Working out a safe way to open the door (checking option {n}). The arm is holding still.",
    "Planning",
    25.0,
)
CHECKING = ("Found a way to the handle. Checking the rest of the open (option {n}).", "Planning", 30.0)
PLANNED = ("Found a way to open the door. Reaching for the handle.", "Planning", 40.0)
GRASP = 5  # the hand takes the handle: the planning picture comes down
STAGES = (
    (1, r"===== OPEN"),
    (3, r"detections agree to"),
    (4, r"^planned in [\d.]+ s"),  # also the prefix: the options start again from 1
    (GRASP, r"^grasp: "),
    (6, r"to the '\w+' preset|back off the door, to '\w+'"),
)
STEPS = {
    1: LOOKING,
    3: PLANNING,
    4: CHECKING,
    GRASP: ("Gripping the handle.", "Gripping", 45.0),
    6: ("Moving the arm back.", "Moving away", 95.0),
}
DOOR_PAST_HANDLE_M = 0.03  # the door's free edge, this far past the handle from the hinge


def door_line(det):
    """The closed door from above: the hinge, and its free edge just past the handle. None without a hinge."""
    hinge = det.get("hinge")
    if hinge is None:
        return None
    hinge, handle = np.asarray(hinge, float), np.asarray(det["handle"], float)
    out = (handle - hinge)[:2]
    edge = hinge[:2] + out * (1 + DOOR_PAST_HANDLE_M / max(float(np.linalg.norm(out)), 1e-6))
    return hinge, np.r_[edge, hinge[2]]


def join(way_in_end, first, det):
    """From the line-up to where a push-open option starts: in to the handle, then the swing about the hinge."""
    if det is None or det.get("hinge") is None:
        return []
    handle = np.asarray(det["handle"], float)
    return [handle, *arc(handle, first, det["hinge"])]


SCRIPT = Script(
    stages=STAGES,
    steps=STEPS,
    planning=(3, 4),
    planned=PLANNED,
    hide_at=GRASP,
    # a tilt with no swing that fits; a push-open variant one of whose moves can't be run (_plan_push_open's line)
    refused=re.compile(r"^\s*tilt +\d+ deg: .* -> (?!swing \d+ deg fits)|^\s*push-open, .+: '[^']+': "),
    chosen=re.compile(r"^chosen: "),
    zoom=0.7,  # the wrist camera's view pose sees the wall above the microwave: closer in round the handle
    door_line=door_line,
    prefix=re.compile(r"^planned in [\d.]+ s"),
    join=join,
)


def view(ui, log=None):
    """The microwave open's UiView."""
    return UiView(ui, SCRIPT, log=log)
