"""Offline tests of microwave's availability() offered actions (always both):
no ROS or hardware, the node's own availability()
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


def _world(opened=None):
    objects = {} if opened is None else {"obj": {"perception_class": "microwave", "opened": opened}}
    return {"objects": objects}


@pytest.mark.parametrize("opened", [None, True, False])
def test_open_and_close_are_always_offered_whatever_the_world_state_says(scope, opened):
    """Not stateful (12-11, the user): a door opened by hand, or an orchestrator restarted since the open, must still
    be closable, and an open door may be opened again."""
    node = _node(scope)
    offered = {a.action_id: (a.available, a.reason) for a in node.availability("obj", _world(opened=opened))}
    assert offered == {"open_door": (True, ""), "close_door": (True, "")}
