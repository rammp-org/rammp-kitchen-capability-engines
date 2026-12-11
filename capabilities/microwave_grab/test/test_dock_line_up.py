"""The floor box's geometry (dock_line_up.DockSpot): its goal puts the opening at the target, the box stays inside the
dock zone, and odometry carries the opening as the chair drives."""

import math

import numpy as np
import pytest

pytest.importorskip("ramms_ui_tools")

from ramms_ui_tools.parking import PARKED, Pose2D  # noqa: E402

from microwave_grab import dock_line_up, dock_zone  # noqa: E402
from microwave_grab.back_up import _T  # noqa: E402

BOUNDS = [(0.90, 0.95), (-0.30, -0.05), (-5.0, 5.0)]  # the deployment's zone (rammp-alternative.yaml)
T_BASE_ARM = _T(0.10, -0.28, 0.0)  # arm_mount in base_link (offset, as on the chair: right of centre)
T_BASE_ARM[2, 3] = 0.6


def _fit(depth, lateral, yaw_deg):
    """A fit whose opening's centre is (depth, lateral) in arm_mount, heading yaw_deg inward."""
    h = math.radians(yaw_deg)
    across = np.array([-math.sin(h), math.cos(h)]) * 0.15
    c = np.array([depth, lateral])
    corners = [[*(c + s * across), 0.3] for s in (-1, 1)] + [[*(c + s * across), 0.5] for s in (1, -1)]
    return {"opening_corners": corners, "insertion_axis": [math.cos(h), math.sin(h), 0.0]}


CHAIR = Pose2D(2.0, 1.0, 0.3)  # where the fit was taken


def _spot(depth=1.10, lateral=0.10, yaw_deg=8.0, chair=CHAIR, target=None):
    T_odom_base = _T(chair.x, chair.y, chair.yaw)
    return dock_line_up.DockSpot(_fit(depth, lateral, yaw_deg), T_odom_base @ T_BASE_ARM, T_BASE_ARM, BOUNDS, target)


def test_the_chair_where_the_fit_was_taken_sees_the_fit():
    spot = _spot()
    assert np.allclose(spot.opening_pose(Pose2D(2.0, 1.0, 0.3)), (1.10, 0.10, 8.0), atol=1e-9)
    assert not spot.assess(Pose2D(2.0, 1.0, 0.3))["inside"]


def test_the_goal_puts_the_opening_at_the_zones_centre():
    spot = _spot()
    assert np.allclose(spot.opening_pose(spot.goal), (0.925, -0.175, 0.0), atol=1e-9)
    assert spot.assess(spot.goal)["inside"]


def test_a_target_in_the_zone_is_steered_to():
    spot = _spot(target=[0.93, -0.25, 2.0])
    assert np.allclose(spot.opening_pose(spot.goal), (0.93, -0.25, 2.0), atol=1e-9)


def test_a_target_outside_the_zone_falls_back_to_its_centre():
    said = []
    spot = dock_line_up.DockSpot(
        _fit(1.10, 0.10, 8.0), T_BASE_ARM, T_BASE_ARM, BOUNDS, [0.80, -0.175, 0.0], warn=said.append
    )
    assert spot.target == pytest.approx((0.925, -0.175, 0.0))
    assert "outside the dock zone" in said[0]


def test_the_box_is_inside_the_zone():
    tol = dock_line_up.tolerance_for(BOUNDS, (0.925, -0.175, 0.0))
    assert tol.along == pytest.approx(0.8 * 0.025)
    assert tol.across == pytest.approx(0.8 * 0.125)
    assert tol.yaw_deg == pytest.approx(0.8 * 5.0)
    spot = _spot()
    g = spot.goal
    # the chair moved to each edge of the box along the microwave's heading and across it stays in the zone
    out = spot.opening.yaw + math.pi
    for along, across in ((tol.along, 0), (-tol.along, 0), (0, tol.across), (0, -tol.across)):
        dx = along * math.cos(out) - across * math.sin(out)
        dy = along * math.sin(out) + across * math.cos(out)
        assert spot.assess(Pose2D(g.x + dx * 0.99, g.y + dy * 0.99, g.yaw))["inside"]


def test_parked_at_the_goal_after_settling():
    clock = [0.0]
    spot = _spot()
    spot.clock = lambda: clock[0]
    state = None
    for _ in range(40):
        state = spot.update(spot.goal).state
        clock[0] += 0.05
    assert state == PARKED
    far = spot.update(Pose2D(2.0, 1.0, 0.3))
    assert far.state != PARKED


def test_refix_moves_the_goal_with_a_fresh_fit():
    spot = _spot()
    chair = spot.goal
    # a fresh fit from the goal says the opening is 3 cm deeper than odometry predicted: the goal moves 3 cm closer
    T_odom_arm = _T(chair.x, chair.y, chair.yaw) @ T_BASE_ARM
    spot.refix(_fit(0.955, -0.175, 0.0), T_odom_arm)
    assert spot.opening_pose(chair)[0] == pytest.approx(0.955)
    assert np.allclose(spot.opening_pose(spot.goal), (0.925, -0.175, 0.0), atol=1e-9)
    assert math.hypot(spot.goal.x - chair.x, spot.goal.y - chair.y) == pytest.approx(0.03, abs=1e-6)


def test_dock_zone_axes_match():
    assert dock_zone.AXES == ("depth_m", "lateral_m", "yaw_deg")


def test_the_built_in_target_sits_inside_the_built_in_zone_with_room_round_it():
    assert dock_zone.assess(dock_zone.TARGET, dock_zone.ZONE)["inside"]
    tol = dock_line_up.tolerance_for(dock_zone.ZONE, dock_zone.TARGET)
    assert tol.along >= 0.02 and tol.across >= 0.03 and tol.yaw_deg >= 3.0
