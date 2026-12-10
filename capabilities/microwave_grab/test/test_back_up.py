"""back_up.py off the robot: the opening fixed in odom from one fit, how far back the chair must go, the box it is
told to drive into, and the words. Skipped without ramms_ui_tools (the image has it)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools.lineup import box_sentence, floorbox_overlay
    from ramms_ui_tools.parking import NO_POSE, PARKED, Pose2D

    from microwave_grab import back_up as B
except ImportError:  # no ramms_ui_tools
    B = None

pytestmark = pytest.mark.skipif(B is None, reason="ramms_ui_tools not installed")

TOOL = (0.83, -0.19)  # the pick pose's tool in arm_mount (gen_1_5, 2026-12-10)
T_BASE_ARM = np.eye(4)


def _fit(x, y=-0.15, heading_deg=0.0):
    """A cavity fit (arm_mount): the opening's centre at (x, y), its inward heading."""
    h = math.radians(heading_deg)
    n, left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    c = np.array([x, y])
    corners = [[*(c + s * 0.15 * left), z] for s, z in ((1, 0.25), (-1, 0.25), (-1, 0.44), (1, 0.44))]
    return {"opening_corners": corners, "insertion_axis": [n[0], n[1], 0.0]}


def _clearance(x, clear_m=0.12, T_odom_arm=None, heading_deg=0.0):
    t = [0.0]
    c = B.Clearance(
        _fit(x, heading_deg=heading_deg),
        np.eye(4) if T_odom_arm is None else T_odom_arm,
        T_BASE_ARM,
        TOOL,
        clear_m,
        clock=lambda: t[0],
    )
    return c, t


def test_clear_is_the_opening_in_front_of_the_tool():
    c, _ = _clearance(1.00)
    assert c.clear(Pose2D(0.0, 0.0, 0.0)) == pytest.approx(0.17)
    assert c.short(Pose2D(0.0, 0.0, 0.0)) == pytest.approx(-0.05)  # clear: nothing shown


def test_too_close_it_must_back_up_the_difference():
    c, _ = _clearance(0.90)
    chair = Pose2D(0.0, 0.0, 0.0)
    assert c.short(chair) == pytest.approx(0.05)
    assert c.short(Pose2D(-0.05, 0.0, 0.0)) == pytest.approx(0.0)  # 5 cm back: just clear


def test_only_odometry_moves_it():
    T = np.eye(4)
    T[:2, 3] = (2.0, 1.0)  # the chair was elsewhere in odom when it looked
    c, _ = _clearance(0.90, T_odom_arm=T)
    assert (c.opening.x, c.opening.y) == pytest.approx((2.90, 0.85))
    assert c.short(Pose2D(2.0, 1.0, 0.0)) == pytest.approx(0.05)


def test_the_box_is_straight_back_and_it_parks_there():
    c, t = _clearance(0.90)
    assert (c.goal.x, c.goal.y, c.goal.yaw) == pytest.approx((-0.05 - B.SLACK_M / 2, 0.0, 0.0))
    assert c.update(Pose2D(0.0, 0.0, 0.0)).state not in (PARKED,)
    for _ in range(20):
        t[0] += 0.1
        p = c.update(c.goal)
    assert p.state == PARKED
    assert c.short(c.goal) < 0
    text, _ = box_sentence(p, B.APPLIANCE, B.BUTTON, B.ANYWAY)
    assert text == "Parked at the microwave. Press Reach out."
    pickle.dumps(floorbox_overlay(p, None, appliance=B.APPLIANCE, button=B.BUTTON))  # the feed's worker process


def test_turned_microwave_backs_up_along_its_heading():
    c, _ = _clearance(0.90, heading_deg=20.0)
    out = math.radians(200.0)
    back = c.short(c.chair_at_fit) + B.SLACK_M / 2
    assert (c.goal.x, c.goal.y) == pytest.approx((back * math.cos(out), back * math.sin(out)))


def test_no_odometry_is_no_pose():
    c, _ = _clearance(0.90)
    assert c.update(None).state == NO_POSE


def test_no_ui_session_refuses_at_once(monkeypatch):
    pytest.importorskip("rclpy")
    from types import SimpleNamespace

    from ramms_ui_tools import ros as uiros

    feed = SimpleNamespace(source=None, set_overlay=lambda f: None, start=lambda: None, stop=lambda: None)
    monkeypatch.setattr(uiros, "overlay_feed", lambda ctx, **k: feed)
    monkeypatch.setattr(uiros, "subscribe_camera", lambda engine, feed, topic: None)
    engine = SimpleNamespace(create_action_subscription=lambda *a: None, get_logger=lambda: None)
    ui = SimpleNamespace(show_overlay=lambda: False, hide_overlay=lambda: False, send=lambda *a, **k: False)
    c, _ = _clearance(0.90)
    with pytest.raises(B.NoUI):
        B.run(
            engine,
            SimpleNamespace(progress=lambda *a, **k: None),
            ui,
            lambda *a: None,
            lambda: Pose2D(0.0, 0.0, 0.0),
            c,
            {"camera_info_topic": "/info"},
            "/color",
            300.0,
            print,
        )
