"""The door's boxes in cuRobo's world for a block: set, and cleared again however it ends."""

import ast
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "shared/door_common/door_common/common.py"


def function(path, name, scope):
    tree = ast.parse(path.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), scope)
    return scope[name]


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


def test_door_obstacles_are_the_boxes_padded_a_flat_one_left_flat():
    obstacles = function(COMMON, "door_obstacles", {"np": np, "re": re, "DOOR_BOX_PAD_M": 0.015})
    boxes = obstacles(
        [
            ("door", (0.1, 0.2, 0.3), (0.02, 0.3, 0.25), 0.5),
            ("microwave body", (0.2, 0.3, 0.4), (0.2, 0.3, 0.25), 0.0),
        ]
    )
    assert [box["name"] for box in boxes] == ["door_model_door", "door_model_microwave_body"]
    assert boxes[0]["dims"] == pytest.approx([0.07, 0.63, 0.53])
    assert obstacles([("bad", [0, 0, 0], [0, 1, 1], 0)])[0]["dims"][0] == 0
