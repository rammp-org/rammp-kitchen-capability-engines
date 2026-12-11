"""A UI goal's attempts share one camera each: a retry inside the goal must not add subscriptions that
live until the goal ends (the cameras' own are the action's: create_action_subscription)."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

NODE = Path(__file__).resolve().parents[1] / "microwave_grab" / "microwave_grab_node.py"


def load():
    tree = ast.parse(NODE.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_goal_camera")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_ui_goal"]
    scope = {}
    exec(compile(ast.Module(body=[helper, cls], type_ignores=[]), str(NODE), "exec"), scope)
    return scope["_goal_camera"], scope["Capability"]


def test_a_direct_action_builds_a_camera_each_time():
    goal_camera, _ = load()
    node, made = SimpleNamespace(), []
    for _ in range(2):
        goal_camera(node, ("wrist", "/color"), lambda: made.append(object()) or made[-1])
    assert len(made) == 2


def test_a_ui_goals_attempts_share_a_camera_and_the_goal_drops_it():
    goal_camera, cls = load()
    node, made, seen = cls(), [], []

    def make():
        made.append(object())
        return made[-1]

    def ui_run(ui_id, ctx):
        for _ in range(3):  # three attempts of one goal
            seen.append(goal_camera(node, ("wrist", "/color"), make))
        seen.append(goal_camera(node, ("scene", "/depth"), make))  # another camera: its own
        return {"executed": True}

    node._ui_run = ui_run
    assert node._ui_goal("pick_from_microwave", None) == {"executed": True}
    assert len(made) == 2 and seen[0] is seen[1] is seen[2] and seen[3] is not seen[0]
    assert node._goal_cameras is None  # nothing kept between goals
    node._ui_goal("pick_from_microwave", None)
    assert len(made) == 4  # the next goal builds its own


def test_a_camera_that_could_not_be_built_is_not_kept_and_a_failed_goal_drops_its_cameras():
    goal_camera, cls = load()
    node, calls = cls(), []

    def make():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("SAM3 service not available")
        return "camera"

    def ui_run(ui_id, ctx):
        with pytest.raises(RuntimeError):
            goal_camera(node, ("scene",), make)
        assert goal_camera(node, ("scene",), make) == "camera"
        raise ValueError("the goal failed")

    node._ui_run = ui_run
    with pytest.raises(ValueError):
        node._ui_goal("pick_from_microwave", None)
    assert len(calls) == 2 and node._goal_cameras is None
