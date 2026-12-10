"""Check the displayed chair moves by changing the chair's frame in the room."""

import importlib.util
import itertools
import re
from math import cos, radians, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("dock_zone", Path(__file__).parents[1] / "microwave_place/dock_zone.py")
dock_zone = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dock_zone)

PROVISIONAL = ((0.84, 0.94), (-0.30, -0.20), (-5, 5))


def rotation(yaw):
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return np.array([[c, -s], [s, c]])


def fit_at(depth, lateral, yaw):
    r = rotation(yaw)
    corners = []
    for side, height in ((-1, 0.21), (1, 0.21), (1, 0.406), (-1, 0.406)):
        xy = np.array([depth, lateral]) + r @ [0, side * 0.15]
        corners.append([*xy, height])
    return dict(opening_corners=corners, insertion_axis=[*r[:, 0], 0])


def apply_instruction(fit, instruction):
    """Apply the actual rounded words. Start with arm_mount coincident with the room axes."""
    step = int(re.search(r"about (\d+) ", instruction)[1])
    # Physical drive axle from the two wheel centres in the recorded platform layer.
    pivot = np.mean([[-0.11595, 0.01970], [-0.11595, -0.58835]], axis=0)
    yaw, translation = 0, np.zeros(2)
    if instruction.startswith("Turn"):
        yaw = step if "left" in instruction else -step
        translation = pivot - rotation(yaw) @ pivot
    else:
        direction = instruction.split(",")[0].removeprefix("Move the chair ")
        translation = (
            step
            / 100
            * np.array({"back": [-1, 0], "closer": [1, 0], "to the left": [0, 1], "to the right": [0, -1]}[direction])
        )
    inverse = rotation(yaw).T
    corners = [[*(inverse @ (np.asarray(point[:2]) - translation)), point[2]] for point in fit["opening_corners"]]
    return dict(opening_corners=corners, insertion_axis=[*(inverse @ fit["insertion_axis"][:2]), 0])


def miss(record):
    return np.linalg.norm(
        [max(0, -margin) / (hi - lo) for margin, (lo, hi) in zip(record["margins"].values(), PROVISIONAL, strict=True)]
    )


def test_advice_reduces_normalized_miss_when_applied_as_a_rigid_chair_move():
    poses = list(itertools.product((0.75, 0.89, 1.02), (-0.38, -0.25, -0.12), (-20, 0, 20)))
    poses += [(0.807, -0.234, -6.5), (0.790, -0.252, 1.2)]
    for pose in poses:
        fit = fit_at(*pose)
        before = dock_zone.assess(dock_zone.pose_from_fit(fit), PROVISIONAL)
        if before["inside"]:
            assert before["advice"] is None
            continue
        after_pose = dock_zone.pose_from_fit(apply_instruction(fit, before["advice"]))
        after = dock_zone.assess(after_pose, PROVISIONAL)
        assert after["inside"] or miss(after) < miss(before), (pose, before, after)
        if "turn_shift_m" in before:
            assert list(before["turn_shift_m"].values()) == pytest.approx(np.subtract(after_pose[:2], pose[:2]))


def test_dock_coordinates_and_inclusive_bounds():
    assert dock_zone.pose_from_fit(fit_at(0.807, -0.234, -6.5)) == pytest.approx((0.807, -0.234, -6.5))
    record = dock_zone.assess((0.84, -0.30, 5), PROVISIONAL)
    assert record["inside"] and record["advice"] is None
    assert list(record["margins"].values()) == [0, 0, 0]


@pytest.mark.parametrize(
    ("pose", "advice"),
    [
        ((0.807, -0.234, -6.5), "Move the chair back, about 8 cm"),
        ((0.790, -0.252, 1.2), "Move the chair back, about 10 cm"),
        ((0.89, -0.25, 12), "Turn the chair to the left, about 5 deg"),
        ((0.89, -0.25, -12), "Turn the chair to the right, about 5 deg"),
    ],
)
def test_instruction_aims_for_centre(pose, advice):
    assert dock_zone.assess(pose, PROVISIONAL)["advice"] == advice


@pytest.mark.parametrize("pair", [None, [0], [1, 1], [2, 1], [0, float("inf")]])
def test_invalid_bounds(pair):
    with pytest.raises(ValueError, match="dock_depth_m"):
        dock_zone.assess((0.89, -0.25, 0), (pair, *PROVISIONAL[1:]))


def node_method(name, scope):
    """One method of the node's Capability class, without importing ROS."""
    import ast

    node = Path(__file__).parents[1] / "microwave_place/microwave_place_node.py"
    capability = next(n for n in ast.parse(node.read_text()).body if getattr(n, "name", None) == "Capability")
    method = next(n for n in capability.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(node), "exec"), scope)
    return scope[name]


class EngineError(Exception):
    def __init__(self, error_code, message="", recoverable=False, *, payload=None):
        super().__init__(message)
        self.error_code, self.recoverable, self.payload = error_code, recoverable, payload


@pytest.mark.parametrize(
    ("pose", "enabled", "advice"),
    [
        ((0.807, -0.234, -6.5), True, "Move the chair back, about 8 cm"),
        ((0.807, -0.234, -6.5), False, None),
        ((0.89, -0.25, 0.0), True, None),
    ],
)
def test_place_refuses_outside_the_zone_with_the_chair_move(pose, enabled, advice):
    import json

    check = node_method("_check_dock", {"dock_zone": dock_zone, "json": json, "EngineError": EngineError})
    saved = {}
    cfg = dict(zip(("dock_depth_m", "dock_lateral_m", "dock_yaw_deg"), PROVISIONAL, strict=True), dock_check=enabled)
    node = SimpleNamespace(cfg=cfg, _save=saved.__setitem__)
    record = node_method("_record_dock", {"json": json})
    node._record_dock = lambda *args: record(node, *args)
    if advice:
        with pytest.raises(EngineError, match=advice) as refused:
            check(node, fit_at(*pose), lambda text: None)
        assert refused.value.error_code == "refused" and refused.value.recoverable
        assert refused.value.payload["suggestions"] == [advice]
    else:
        check(node, fit_at(*pose), lambda text: None)
    said = []
    check(node, fit_at(*pose), said.append, refuse=False)  # the live line-up's, at every fit
    assert said == []
    assert saved["last_dock.json"]["check_enabled"] is enabled
    assert saved["last_dock.json"]["pose"]["depth_m"] == pytest.approx(pose[0])
