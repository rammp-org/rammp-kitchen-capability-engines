"""The chair's pose saved for the close's floor box at the open's grasp (node._before_grasp, _save_chair_pose).
The node's methods are loaded through `ast` (no ROS node)."""

import ast
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave/microwave/node.py"


def _capability(methods, **scope):
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases, cls.decorator_list = [], []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    scope = {"math": math, "json": json, **scope}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(NODE), "exec"), scope)
    return scope["Capability"]


class _Door:
    """door_common.common's door file and say(), in memory."""

    def __init__(self, door=None):
        self.door, self.said = dict(door or {}), []
        self.DOOR_FILE = SimpleNamespace(exists=lambda: bool(self.door), read_text=lambda: json.dumps(self.door))

    def save_door_geometry(self, **kw):
        self.door.update(kw)

    def say(self, text):
        self.said.append(text)


class _Buffer:
    def __init__(self, x, y, yaw):
        self.t = None if x is None else (x, y, yaw)

    def lookup_transform(self, target, source, _time):
        assert (target, source) == ("odom", "base_link")
        if self.t is None:
            raise LookupError("no odom")
        x, y, yaw = self.t
        q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        return SimpleNamespace(transform=SimpleNamespace(translation=SimpleNamespace(x=x, y=y, z=0.0), rotation=q))


@pytest.fixture(autouse=True)
def _rclpy_time(monkeypatch):
    if "rclpy.time" not in sys.modules:  # off ROS: the lookup's Time() only
        rclpy = types.ModuleType("rclpy")
        rclpy.time = types.ModuleType("rclpy.time")
        rclpy.time.Time = lambda: None
        monkeypatch.setitem(sys.modules, "rclpy", rclpy)
        monkeypatch.setitem(sys.modules, "rclpy.time", rclpy.time)


def _node(dc):
    Cap = _capability({"_before_grasp", "_save_chair_pose"}, dc=dc)
    node = Cap()
    node.raised = []
    node._contact = SimpleNamespace(raise_to=node.raised.append)
    node.cfg = {"open_contact_thresholds": [1.0] * 7}
    node.get_logger = lambda: SimpleNamespace(warning=node.raised.append, info=node.raised.append)
    return node


def test_the_grasp_saves_where_the_chair_stands():
    dc = _Door({"closed_handle": [0.7, -0.2, 0.3]})
    node = _node(dc)
    node._before_grasp(_Buffer(1.0, 2.0, 0.5))
    assert dc.door["chair_in_odom"] == pytest.approx([1.0, 2.0, 0.5])
    assert node.raised == [[1.0] * 7]  # the grasp's thresholds, as before


def test_no_odom_saves_none_so_an_older_pose_cant_linger():
    dc = _Door({"chair_in_odom": [9.0, 9.0, 0.0]})
    node = _node(dc)
    node._before_grasp(_Buffer(None, None, None))
    assert dc.door["chair_in_odom"] is None
    assert node.raised == [[1.0] * 7]


def test_a_failed_save_never_stops_the_grasp():
    dc = _Door()
    dc.save_door_geometry = lambda **kw: 1 / 0
    node = _node(dc)
    node._before_grasp(_Buffer(1.0, 2.0, 0.5))
    assert node.raised[-1] == [1.0] * 7  # warned, then the thresholds all the same
