"""open_door.chair_moved: the door the scene camera saw, carried with the chair when it drives at the view pose (the
line-up). 12-10: without it the wrist detection cropped to where the door was before the drive and found no door."""

import math
from types import SimpleNamespace

import numpy as np
from door_common import common as dc

from microwave import open_door as od


def _T(x, y, yaw):
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:2, 3] = [x, y]
    return T


def test_the_door_moves_with_the_chair(monkeypatch):
    door = {"normal": [-1.0, 0.0, 0.0], "door_mid": [0.98, -0.05], "door_z": (0.24, 0.44), "width": 0.47}
    box = od._door_box(door, 0.9)
    cam = SimpleNamespace(fixed_box=box)
    monkeypatch.setattr(dc, "camera", lambda: cam)
    face = np.array([0.98, -0.05, 0.34])
    monkeypatch.setattr(od, "SCENE_DOOR", dict(t=0.0, face=face, n=np.array([-1.0, 0.0, 0.0]), box=box, p_view=None))
    before, after = _T(0.0, 0.0, 0.0), _T(0.24, 0.0, math.radians(5))  # drove 24 cm forward, turned 5 deg left
    od.chair_moved(np.linalg.inv(after) @ before)
    world = before @ np.r_[box["center"], 1.0]  # where the box is (odom): unchanged by the drive
    assert np.allclose(after @ np.r_[cam.fixed_box["center"], 1.0], world)
    assert np.allclose(after[:3, :3] @ cam.fixed_box["R"], box["R"])
    assert np.allclose(after @ np.r_[od.SCENE_DOOR["face"], 1.0], before @ np.r_[face, 1.0])
    assert np.allclose(od.SCENE_DOOR["box"]["center"], cam.fixed_box["center"])
