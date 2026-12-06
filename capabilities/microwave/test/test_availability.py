"""Offline tests of microwave's availability() opened-state gate: no ROS or hardware, the node's own availability()
loaded with `ast` against capability_engine's real default availability() (perception_classes filtering), as
grab_container's test_grab_container_ui_flow.py does for its gripper-holding gate.

    uv run --no-project --with pytest python3 -m pytest -q capabilities/microwave/test/test_availability.py
"""

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave/microwave/node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

GLOBALS = {"UI_ACTIONS", "UI_TITLE", "UI_DONE", "COMMON"}
METHODS = {"availability"}


def engine_class(name, methods=None, **scope):
    tree = ast.parse((ROOT / "capability_engine/capability_engine/engine.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    if methods is not None:
        cls.bases = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "engine.py", "exec"), scope)
    return scope[name]


EngineError = engine_class("EngineError")
Action = engine_class("Action", dataclass=dataclass, field=field)
ActionAvailability = lambda action_id, available, reason="": SimpleNamespace(  # noqa: E731
    action_id=action_id, available=available, reason=reason
)
# the engine's own availability(): an action whose perception_classes don't include the tapped class is left out
Base = engine_class("CapabilityEngine", {"availability"}, ActionAvailability=ActionAvailability)


@pytest.fixture
def scope():
    """microwave's UI globals and Capability (only availability() and its class attributes) on the engine's base."""
    tree = ast.parse(NODE.read_text())
    body = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in GLOBALS for t in n.targets):
            body.append(n)
        elif isinstance(n, ast.ClassDef) and n.name == "Capability":
            n.bases = [ast.Name(id="Base", ctx=ast.Load())]
            n.body = [
                m
                for m in n.body
                if (isinstance(m, ast.FunctionDef) and m.name in METHODS)
                or (isinstance(m, ast.Assign) and getattr(m.targets[0], "id", "") in ("actions", "perception_classes"))
            ]
            body.append(n)
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    out = {
        "Base": Base,
        "Action": Action,
        "ActionAvailability": ActionAvailability,
        "close_door": SimpleNamespace(CLOSE_DEFAULTS={}),
        "_schema": lambda default: {"type": "boolean", "default": default},
    }
    exec(compile(module, str(NODE), "exec"), out)
    return out


def _node(scope):
    return scope["Capability"]()


def _world(opened=None, holding=None, bypass=False):
    objects = {} if opened is None else {"obj": {"perception_class": "microwave", "opened": opened}}
    world = {"objects": objects, "world_state_checking_bypass": bypass}
    if holding is not None:
        world["gripper"] = {"holding": holding}
    return world


def test_a_never_touched_microwave_offers_only_open(scope):
    node = _node(scope)
    offered = {a.action_id: a.available for a in node.availability("obj", _world())}
    assert offered == {"open_door_ui": True, "close_door_ui": False}


def test_once_opened_close_is_offered_and_open_is_refused(scope):
    node = _node(scope)
    offered = {a.action_id: (a.available, a.reason) for a in node.availability("obj", _world(opened=True))}
    assert offered["open_door_ui"] == (False, "the microwave door is already open")
    assert offered["close_door_ui"][0] is True and offered["close_door_ui"][1] == ""


def test_once_closed_again_open_is_offered_and_close_is_refused(scope):
    node = _node(scope)
    offered = {a.action_id: (a.available, a.reason) for a in node.availability("obj", _world(opened=False))}
    assert offered["open_door_ui"] == (True, "")
    assert offered["close_door_ui"] == (False, "the microwave door is already closed")


def test_both_actions_are_still_offered_not_omitted(scope):
    """Refused (available=False with a reason), not left out of the list entirely -- still applies to this
    object, box_opening's own pattern (the UI shows the button, greyed out, not hidden)."""
    node = _node(scope)
    offered = node.availability("obj", _world(opened=True))
    assert {a.action_id for a in offered} == {"open_door_ui", "close_door_ui"}


def test_open_is_refused_while_the_gripper_holds_anything_but_close_never_checks_it(scope):
    """rammp-kitchen-capability-engines#86: closing with food already placed inside is fine, so close has no
    gripper check; open does."""
    node = _node(scope)
    offered = {
        a.action_id: (a.available, a.reason) for a in node.availability("obj", _world(opened=False, holding="fd1"))
    }
    assert offered["open_door_ui"] == (False, "the gripper holds fd1: empty it before opening the door")
    offered = {a.action_id: a.available for a in node.availability("obj", _world(opened=True, holding="fd1"))}
    assert offered["close_door_ui"] is True


def test_world_state_checking_bypass_defaults_true_and_ignores_opened_and_gripper(scope):
    node = _node(scope)
    world = {"objects": {"obj": {"perception_class": "microwave", "opened": True}}, "gripper": {"holding": "fd1"}}
    offered = {a.action_id: a.available for a in node.availability("obj", world)}
    assert offered == {"open_door_ui": True, "close_door_ui": True}
