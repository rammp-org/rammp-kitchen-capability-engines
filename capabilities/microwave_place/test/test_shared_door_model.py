"""Focused tests for wiring the recorded microwave door into shared collision helpers."""

import ast
import json
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave_place/microwave_place/microwave_place_node.py"
COMMON = ROOT / "shared/door_common/door_common/common.py"


class Refused(Exception):
    pass


class ArmRefused(Exception):
    pass


def function(path, name, scope):
    tree = ast.parse(path.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), scope)
    return scope[name]


def test_recorded_open_angle_drives_shared_door_boxes(tmp_path):
    record = {
        "door_open_deg": 51.0,
        "open_sign": -1.0,
        "closed_normal": [1.0, 0.0, 0.0],
        "closed_grasp_pos": [0.2, 0.3, 0.5],
        "hinge": [0.1, 0.3, 0.5],
    }
    path = tmp_path / "door.json"
    path.write_text(json.dumps(record))
    calls = {}

    class DoorFrame:
        def __init__(self, door, sign):
            calls["frame"] = (door, sign)

        def bodies_point(self, angle):
            calls["angle"] = angle
            return [0.4, 0.2, 0.5]

    boxes = [
        ("door", (0.1, 0.2, 0.3), (0.02, 0.3, 0.25), 0.5),
        ("microwave body", (0.1, 0.2, 0.3), (0.2, 0.3, 0.25), 0.0),
    ]

    def door_model_boxes(door, open_grasp_pos):
        calls["model"] = (door, open_grasp_pos)
        return boxes, {"open_deg": 51.0}

    common = SimpleNamespace(DoorFrame=DoorFrame, door_model_boxes=door_model_boxes)
    scope = {"json": json, "place_motion": SimpleNamespace(Refused=Refused)}
    shared_model = function(NODE, "_shared_door_model", scope)
    _, open_grasp_pos, actual_boxes, info = shared_model(path, common)

    assert calls["frame"] == (record, -1.0)
    assert calls["angle"] == 51.0
    assert calls["model"] == (record, open_grasp_pos)
    assert actual_boxes == boxes
    assert info["open_deg"] == 51.0


def test_scene_box_and_shared_door_boxes_form_planner_obstacles():
    scene_boxes = [
        {
            "name": "microwave",
            "position": [0.4, 0.5, 0.6],
            "dims": [0.8, 0.4, 0.5],
            "rpy_deg": [0.0, 0.0, 30.0],
        }
    ]
    door_boxes = [
        ("door", (0.1, 0.2, 0.3), (0.02, 0.3, 0.25), 0.5),
        ("microwave body", (0.2, 0.3, 0.4), (0.2, 0.3, 0.25), 0.0),
    ]
    scope = {"np": np, "json": json, "place_motion": SimpleNamespace(Refused=Refused)}
    scene_converter = function(NODE, "_shared_curobo_boxes", scope)
    obstacle_fn = function(
        COMMON,
        "door_obstacles",
        {
            "np": np,
            "re": re,
            "DOOR_BOX_PAD_M": 0.015,
        },
    )
    boxes = obstacle_fn(scene_converter(scene_boxes, door_boxes))

    assert [box["name"] for box in boxes] == [
        "door_model_microwave",
        "door_model_door",
        "door_model_microwave_body",
    ]
    np.testing.assert_allclose(boxes[0]["dims"], [0.83, 0.43, 0.53])
    assert boxes[1]["dims"] == [0.07, 0.63, 0.53]
    assert obstacle_fn([("bad", [0, 0, 0], [0, 1, 1], 0)])[0]["dims"][0] == 0


@pytest.mark.parametrize("reply", [(True, "accepted"), (False, "duplicate"), RuntimeError("update unanswered")])
def test_door_obstacle_lifecycle(reply):
    scope = {
        "contextmanager": contextmanager,
        "time": SimpleNamespace(monotonic=lambda: 21.0),
        "OBSTACLE_CLEAR_S": 3.0,
        "DOOR_BOX_PAD_M": 0.015,
        "door_obstacles": Mock(return_value=[{"name": "door_model_door"}]),
        "say": Mock(),
    }
    function(COMMON, "planner_obstacles", scope)
    door_in_curobo = function(COMMON, "door_in_curobo", scope)
    arm = SimpleNamespace(set_obstacles=Mock(side_effect=[reply, (True, "cleared")]))
    boxes = [("door", [0, 0, 0], [1, 1, 1], 0)]

    if isinstance(reply, Exception):
        with pytest.raises(RuntimeError, match="unanswered"):
            with door_in_curobo(arm, boxes, "transit"):
                pytest.fail("an unanswered request must stop planning")
    else:
        with door_in_curobo(arm, boxes, "transit") as accepted:
            assert accepted is reply[0]
            assert arm.set_obstacles.call_count == 1
    assert arm.set_obstacles.call_args_list == [
        call([{"name": "door_model_door"}]),
        call([], even_if_cancelled=True, deadline=24.0),
    ]


@pytest.mark.parametrize("reply", [(False, "duplicate"), ArmRefused("update unanswered")])
def test_place_refusal_stops_before_planning(reply):
    scope = {
        "ArmRefused": ArmRefused,
        "ExitStack": ExitStack,
        "contextmanager": contextmanager,
        "time": SimpleNamespace(monotonic=lambda: 9.0),
        "OBSTACLE_CLEAR_S": 3.0,
        "say": Mock(),
    }
    planner_obstacles = function(COMMON, "planner_obstacles", scope)
    tree = ast.parse(NODE.read_text())
    capability = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "Capability")
    place = next(item for item in capability.body if isinstance(item, ast.FunctionDef) and item.name == "_place")
    motion = SimpleNamespace(Refused=Refused, Checker=Mock(), search_place=Mock())
    scope.update(
        np=np, place_motion=motion, door_common=SimpleNamespace(planner_obstacles=planner_obstacles), HOLDING_MIN=0.05
    )
    function(NODE, "_place_obstacles", scope)
    exec(compile(ast.Module(body=[place], type_ignores=[]), str(NODE), "exec"), scope)
    arm = Mock()
    arm.raw_joints.return_value = [0] * 7
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)  # holding the container
    arm.set_obstacles.side_effect = [reply, (True, "cleared")]
    box = {"name": "microwave", "position": [0, 0, 1], "dims": [1, 1, 1]}
    node = SimpleNamespace(cfg={}, arm=arm, _oven_obstacles=Mock(return_value=(None, None, [box], [box], {}, "now")))

    with pytest.raises(Refused, match="update unanswered" if isinstance(reply, ArmRefused) else "duplicate"):
        scope["_place"](node, Mock(), True, Mock(), Mock())

    motion.Checker.assert_not_called()
    motion.search_place.assert_not_called()
    assert arm.set_obstacles.call_args_list == [
        call([{**box, "name": "microwave_place_microwave"}]),
        call([], even_if_cancelled=True, deadline=12.0),
    ]


def test_missing_open_angle_refuses_shared_model(tmp_path):
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"closed_normal": [1, 0, 0]}))
    scope = {"json": json, "place_motion": SimpleNamespace(Refused=Refused)}
    shared_model = function(NODE, "_shared_door_model", scope)

    with pytest.raises(Refused, match="no door_open_deg"):
        shared_model(path, SimpleNamespace())


def test_place_uses_shared_pybullet_and_curobo_helpers():
    tree = ast.parse(NODE.read_text())
    capability = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "Capability")
    place = next(item for item in capability.body if isinstance(item, ast.FunctionDef) and item.name == "_place")
    calls = {
        node.func.attr
        for node in ast.walk(place)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert {"add_door_model", "door_in_curobo", "search_place"} <= calls
    assert any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "door_loaded"
        for node in ast.walk(place)
    )
