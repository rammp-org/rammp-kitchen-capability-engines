"""obstacles.py's boxes, offline (numpy only). From the repo root:

uv run --no-project --with numpy --with pytest python3 -m pytest -q \
    capabilities/fridge_peering_mode/test
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "fpm_obstacles", Path(__file__).parents[1] / "fridge_peering_mode" / "obstacles.py"
)
ob = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ob)

CFG = {
    "obstacles": True,
    "obstacle_body_depth_m": 0.3683,
    "obstacle_wall_m": 0.04,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    "door_open_deg": 95.0,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
}
# the twin's nominal front (run t5's log): arm_mount x forward, y left, z up
ORIGIN, W, H = np.array([0.813, 0.178, 0.284]), 0.45, 0.83


def front(normal=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), origin=ORIGIN):
    n, up = np.asarray(normal, float), np.asarray(up, float)
    # fridge_front.front_from_box's R: plane_follow.detector_rotation(n, up), whose column 1 is down
    R = np.column_stack([np.cross(up, n) * -1.0, -up, n])
    return dict(origin=np.asarray(origin, float), R=R, normal=n, width=W, height=H, depth=0.37)


def rot(rpy):
    r, p, y = (math.radians(v) for v in rpy)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx  # scipy from_euler("xyz"): extrinsic x, then y, then z


def corners(box):
    R, c, d = rot(box["rpy_deg"]), np.array(box["position"]), np.array(box["dims"]) / 2
    return np.array(
        [c + R @ (d * s) for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)]
    )


def inside(box, p):
    R, c, d = rot(box["rpy_deg"]), np.array(box["position"]), np.array(box["dims"]) / 2
    return bool(np.all(np.abs(R.T @ (np.asarray(p) - c)) <= d + 1e-9))


def by_name(boxes):
    return {b["name"].removeprefix(ob.PREFIX): b for b in boxes}


def test_ten_boxes_named_and_positive():
    boxes = by_name(ob.fridge_boxes(front(), CFG))
    carcass = {"left_wall", "right_wall", "top", "bottom", "back"}
    cabinet = {"cabinet_left", "cabinet_right", "cabinet_top", "cabinet_floor"}
    assert set(boxes) == carcass | cabinet | {"door"}
    for b in boxes.values():
        assert all(d > 0 for d in b["dims"])


def test_closed_door_covers_the_opening_in_front_of_the_body():
    door = by_name(ob.fridge_boxes(front(), dict(CFG, door_open_deg=0.0)))["door"]
    c = corners(door)
    assert c[:, 0].min() == pytest.approx(ORIGIN[0] - 0.0445, abs=1e-4)  # the slab's face
    assert c[:, 0].max() == pytest.approx(ORIGIN[0] - 0.0445 + 0.10668, abs=1e-4)  # the bins inside
    assert c[:, 1].max() == pytest.approx(ORIGIN[1] + W / 2, abs=1e-4)  # from the hinge (left) ...
    assert c[:, 1].min() == pytest.approx(ORIGIN[1] + W / 2 - 0.4477, abs=1e-4)  # ... across
    assert c[:, 2].min() == pytest.approx(ORIGIN[2] - H / 2, abs=1e-4)


def test_door_open_90_left_points_at_the_robot_bins_inward():
    door = by_name(ob.fridge_boxes(front(), dict(CFG, door_open_deg=90.0)))["door"]
    c = corners(door)
    pin = ORIGIN + np.array([-(0.0445 - 0.019), W / 2, 0.0])
    assert c[:, 0].max() == pytest.approx(pin[0], abs=1e-4)
    assert c[:, 0].min() == pytest.approx(pin[0] - 0.4477, abs=1e-4)  # free edge toward the robot
    assert c[:, 1].max() == pytest.approx(pin[1] + 0.019, abs=1e-4)  # outer face, left
    assert c[:, 1].min() == pytest.approx(pin[1] + 0.019 - 0.10668, abs=1e-4)  # bins, inward


def test_hinge_right_mirrors_left():
    left = by_name(ob.fridge_boxes(front(), CFG))["door"]
    right = by_name(ob.fridge_boxes(front(), dict(CFG, door_hinge_side="right")))["door"]
    cl, cr = corners(left), corners(right)
    mirror = cr.copy()
    mirror[:, 1] = 2 * ORIGIN[1] - mirror[:, 1]
    key = lambda a: np.round(a, 5).tolist()  # noqa: E731
    assert sorted(key(cl)) == sorted(key(mirror))


def test_opening_and_robot_side_free_walls_solid():
    boxes = ob.fridge_boxes(front(), CFG)
    free = [
        ORIGIN + [0.05, 0.0, 0.0],
        ORIGIN + [0.30, 0.10, 0.30],
        ORIGIN + [-0.10, -0.10, 0.0],
        ORIGIN + [-0.30, 0.0, 0.0],
    ]  # inside the opening, deep inside, in front, the arm's side
    for p in free:
        assert not any(inside(b, p) for b in boxes), p
    named = by_name(boxes)
    assert inside(named["left_wall"], ORIGIN + [0.1, W / 2 - 0.01, 0.0])
    assert inside(named["right_wall"], ORIGIN + [0.1, -W / 2 + 0.01, 0.0])
    assert inside(named["cabinet_right"], ORIGIN + [-0.03, -W / 2 - 0.05, 0.0])  # its face frame
    # in front of the body's own wall (where the closed door seals) and in the gap to the cabinet
    for p in (ORIGIN + [-0.02, -W / 2 + 0.02, 0.0], ORIGIN + [-0.02, -W / 2 - 0.02, 0.0]):
        assert not any(inside(b, p) for b in boxes), p
    assert inside(named["back"], ORIGIN + [0.36, 0.0, 0.0])
    # door at 95 deg: just past perpendicular, its middle in front of the left side
    door = named["door"]
    assert inside(door, ORIGIN + [-0.25, W / 2 - 0.04, 0.0])


def test_rpy_round_trip_on_a_tilted_front():
    up = np.array([0.05, -0.03, 1.0])
    up /= np.linalg.norm(up)
    n = np.array([0.9, 0.3, 0.0])
    n -= (n @ up) * up
    n /= np.linalg.norm(n)
    f = front(n, up)
    for b in ob.fridge_boxes(f, CFG):
        R = rot(b["rpy_deg"])
        assert abs(R[:, 2] @ up) == pytest.approx(1.0, abs=1e-5)  # every box upright with the front
    walls = by_name(ob.fridge_boxes(f, CFG))
    assert rot(walls["back"]["rpy_deg"])[:, 0] == pytest.approx(n, abs=1e-5)


def test_problems():
    assert ob.problems(CFG) == []
    bad = dict(CFG, door_hinge_side="top", door_open_deg=200.0, obstacle_wall_m=0.0)
    out = " ".join(ob.problems(bad))
    assert "door_hinge_side" in out and "door_open_deg" in out and "obstacle_wall_m" in out
