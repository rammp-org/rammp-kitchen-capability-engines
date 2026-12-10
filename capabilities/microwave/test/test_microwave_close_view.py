"""microwave.close_view over door_common.ui_view: what the UI shows while the close plans. Runs on numpy and the UI
tools alone: a fake RunUI and scope, the close's own lines (close_door.run's, a 12-10 twin close's plan line)."""

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ramms_ui_tools")

from door_common import ui_layers as ul  # noqa: E402

from microwave import close_view as cv  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DET = {
    "handle": np.array([0.70, 0.25, 0.33]),
    "normal": np.array([0.2, 1.0, 0.0]),
    "hinge": np.array([0.68, 0.08, 0.33]),
}
PLANNING = "close: planning the push from the door file (door open 100 deg)"
CHOSEN = (
    "close: door file from 2026-12-10 05:01:55, 10.9 h ago; door open 100 deg, hinge [0.678 0.081], handle 33 cm out;"
    " push 21 cm from the hinge at z 0.402, hand tilted 30 deg (toward 0); above [0.492 0.232 0.57 ] -> down to"
    " [0.492 0.232 0.402] -> sweep to [ 0.581 -0.128  0.402] -> seat to [ 0.701 -0.132  0.402]"
)
REACHING = "close: reaching above the door"


class FakeUI:
    def __init__(self):
        self.panels, self.overlay = [], []

    def moving(self, text, pct=None, phase=""):
        self.panels.append((text, pct, phase))

    def show_overlay(self):
        self.overlay.append(True)

    def hide_overlay(self):
        self.overlay.append(False)


class Scope:
    closed = 0

    def close(self):
        self.closed += 1


def _path(y):
    return [[0.3, 0.0, 0.5], [0.49, y, 0.57], [0.49, y, 0.40], [0.58, -0.13, 0.40], [0.70, -0.13, 0.40]]


def _planned(holding=False):
    ui, scope = FakeUI(), Scope()
    view = cv.view(ui, holding)
    view.scope = scope
    view.begin()  # no engine: no live feed, the layers and the panel only
    view.say(PLANNING)
    view.on_look(None, "door file", 1, DET, None)
    view.leg(_path(0.30), False)
    view.say("close: option declined: the way above the door: J4 at its limit")
    view.leg(_path(0.23), True)
    view.say(CHOSEN)
    return ui, scope, view


def test_the_close_shows_each_candidate_then_the_chosen_one():
    ui, scope, view = _planned()
    assert view.routes.chosen and len(view.routes.closed) == 2  # one refused, one chosen
    previews = [layer for layer in view.overlay(None, None).layers if isinstance(layer, ul.FromAbove)]
    assert [state for _, state in previews[0].paths] == [ul.ACCEPTED]
    assert previews[0].door is not None
    texts = [t for t, _, _ in ui.panels]
    assert texts[0].startswith("Working out a safe way to push the microwave door shut (checking option 1)")
    assert any("option 2" in t for t in texts) and texts[-1].startswith("Found a way to push the door shut")
    assert ui.overlay == [True] and scope.closed == 0  # up while it plans


def test_the_picture_and_the_camera_go_once_the_arm_moves():
    ui, scope, view = _planned(holding=True)
    view.say(REACHING)
    assert ui.overlay == [True, False] and scope.closed == 1
    assert ui.panels[-1][0] == "Reaching above the microwave door with the container in the hand."
    view.end()
    assert scope.closed == 1  # closed once


def test_a_refused_close_closes_its_camera_and_keeps_its_last_picture():
    view, scope = cv.view(FakeUI()), Scope()
    view.scope = scope
    view.begin()
    view.say(PLANNING)
    view.on_look(None, "door file", 1, DET, None)
    view.leg(_path(0.30), False)
    view.say("close: option declined: the hand would reach the door first")
    view.end(failed=True)
    assert scope.closed == 1 and view.ui.overlay == [True]  # left up beside the failure notice


def test_the_card_says_the_close_s_steps():
    _, _, view = _planned()
    (checklist,) = (layer for layer in view.overlay(None, None).layers if type(layer).__name__ == "Checklist")
    assert tuple(checklist.steps) == cv.STEPS_CARD


def test_the_close_says_the_lines_the_view_follows():
    """close_door.run says the stage lines the script waits for, and its plan line matches `chosen`."""
    src = (ROOT / "capabilities/microwave/microwave/close_door.py").read_text()
    assert 'say(f"close: planning the push from the door file' in src
    assert 'say("close: reaching above the door")' in src
    assert 'view.say(f"close: option declined: {why}")' in src
    script = cv.script()
    assert script.stage_of(PLANNING) == cv.PLANNING_STAGE and script.stage_of(REACHING) == cv.REACHING_STAGE
    assert script.chosen.search(CHOSEN) and not script.chosen.search(PLANNING)
    assert script.refused.search("close: option declined: x")
    assert re.search(r"f\" push \{100 \* p\['u'\]:\.0f\} cm from the hinge", src)
