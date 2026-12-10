import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from link_state import ENGINE, button_states  # noqa: E402

OPEN, SHUT, HOLDING = (0.01, 9.9), (0.99, 9.9), (0.35, 9.9)
OFF = ("off", "off")


def says(state, when=9.5, registered=True, action=""):
    return (json.dumps({"state": state, "registered": registered, "action": action}), when)


IDLE = {ENGINE: says("idle")}


@pytest.mark.parametrize(
    "heard, grip, shown",
    [
        ({}, OPEN, OFF),
        (IDLE, OPEN, ("ready", "close")),
        (IDLE, SHUT, ("ready", "open")),
        (IDLE, HOLDING, ("ready", "open")),
        (IDLE, None, ("ready", "off")),
        (IDLE, (0.01, 5.0), ("ready", "off")),
        ({ENGINE: says("idle", registered=False)}, OPEN, OFF),
        ({ENGINE: says("idle", when=1.0)}, OPEN, OFF),
        ({ENGINE: says("executing", action="home")}, OPEN, ("moving", "off")),
        ({ENGINE: says("executing", action="open_gripper")}, SHUT, ("off", "busy")),
        ({**IDLE, "/microwave/status": says("executing")}, OPEN, OFF),
        ({**IDLE, "/microwave/status": says("paused")}, OPEN, OFF),
        ({**IDLE, "/microwave/status": says("executing", when=1.0)}, OPEN, ("ready", "close")),
        ({**IDLE, "/a/status": ("hi", 9.9), "/b/status": ("[1]", 9.9)}, OPEN, ("ready", "close")),
    ],
)
def test_button_states(heard, grip, shown):
    assert button_states(heard, grip, now=10.0) == shown
