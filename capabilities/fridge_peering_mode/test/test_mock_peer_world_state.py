"""Offline test of _mock_peer's world-state write (rammp-kitchen-capability-engines#86): a
successful mock pick writes gripper.holding to the tapped object's instance id, same as the real
FoodPicker.run() does. No ROS, camera or cv2/cv_bridge: node._mock_peer, node._mock_wait and
node._mock_wait_for_tap are loaded through `ast`, as test_mock_fail_repeat.py does for fridge's
_execute/_mock_outcome; `_mock_frame` (cv2/cv_bridge/self.get_clock()) is stubbed out instead of
loaded, since the mock flow's own frame content is not under test here.

    python3 -m pytest -q capabilities/fridge_peering_mode/test/test_mock_peer_world_state.py
"""

import ast
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/fridge_peering_mode/fridge_peering_mode/node.py"


def load(path, names, methods, **scope):
    tree = ast.parse(path.read_text())
    body = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)
    ]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    body.append(cls)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.fixture
def scope():
    return load(
        NODE,
        {"MOCK_LOOK_S", "MOCK_PICK_S", "MOCK_TAP_HEARTBEAT_S", "MOCK_OBJECTS"},
        {"_mock_peer", "_mock_wait", "_mock_wait_for_tap"},
        time=time,
    )


class FakeCtx:
    def __init__(self):
        self.written = []
        self.panels = []
        self._event = None
        self._lock = threading.Lock()

    def set_overlay_visible(self, visible):
        pass

    def publish_overlay_image(self, image):
        pass

    def progress(self, phase, pct, message="", pausable=True):
        pass

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.panels.append(panel_json)

    def checkpoint(self):
        pass

    def poll_ui_event(self):
        with self._lock:
            event, self._event = self._event, None
            return event

    def tap_object(self, instance_id):
        with self._lock:
            self._event = {"type": "object_tapped", "instance_id": instance_id}

    def write_world_state(self, **updates):
        self.written.append(updates)
        return True


def node(scope):
    n = scope["Capability"]()
    n._mock_frame = Mock(return_value="FAKE_FRAME")
    return n


def test_mock_peer_writes_gripper_holding_the_tapped_food(scope, monkeypatch):
    monkeypatch.setitem(scope, "MOCK_LOOK_S", 0.0)
    monkeypatch.setitem(scope, "MOCK_PICK_S", 0.0)
    n, ctx = node(scope), FakeCtx()

    def tap_soon():
        time.sleep(0.01)
        ctx.tap_object("mock_food_1")

    threading.Thread(target=tap_soon).start()
    result = n._mock_peer(ctx)

    assert result["ended"] == "picked"
    assert result["pick"]["instance_id"] == "mock_food_1"
    assert ctx.written == [{"gripper": {"holding": "mock_food_1"}}]


def test_mock_peer_writes_gripper_holding_the_tapped_drink(scope, monkeypatch):
    """Not keyed off food-vs-drink: the drink-placeholder grasp (food_pick._plan_drink_grasp) is
    the real path's TODO, but the world-state write here is generic by instance id already."""
    monkeypatch.setitem(scope, "MOCK_LOOK_S", 0.0)
    monkeypatch.setitem(scope, "MOCK_PICK_S", 0.0)
    n, ctx = node(scope), FakeCtx()

    def tap_soon():
        time.sleep(0.01)
        ctx.tap_object("mock_drink_1")

    threading.Thread(target=tap_soon).start()
    result = n._mock_peer(ctx)

    assert result["pick"]["instance_id"] == "mock_drink_1"
    assert ctx.written == [{"gripper": {"holding": "mock_drink_1"}}]
