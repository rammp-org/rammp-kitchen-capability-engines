"""The raised wrist re-look's scene obstacle must convert to a planner CollisionBox (mobile v5.3, raw search 005)."""

import numpy as np
from capability_engine.arm_messages import _collision_box

from fridge_hook import arrival


def test_relook_obstacle_converts_with_numpy_plane(monkeypatch):
    monkeypatch.setattr(arrival, "depth_points", lambda frame: np.zeros((1, 3)))
    monkeypatch.setattr(arrival, "front_plane", lambda points: (np.array([0.96, -0.28]), np.float64(0.71)))
    (obstacle,) = arrival.relook_obstacle(frame={})
    box = _collision_box(obstacle)
    assert [box.pose.position.x, box.pose.position.y, box.pose.position.z] == obstacle["position"]
    assert not any(isinstance(x, np.generic) for x in obstacle["position"] + obstacle["rpy_deg"])
