"""The floor box's geometry (dock_line_up.DockSpot): its goal puts the opening at the target, parked means
anywhere in the dock zone, and odometry carries the opening as the chair drives."""

import math
from unittest.mock import Mock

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


def _chair_seeing(spot, depth, lateral, yaw_deg):
    """The chair (base_link in odom) from which the opening sits at (depth, lateral, yaw_deg) in arm_mount."""
    T_odom_arm = spot.T_odom_opening @ np.linalg.inv(_T(depth, lateral, math.radians(yaw_deg)))
    T = T_odom_arm @ np.linalg.inv(spot.T_base_arm)
    return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def _settle(spot, chair, clock, n=40):
    state = None
    for _ in range(n):
        state = spot.update(chair).state
        clock[0] += 0.05
    return state


@pytest.mark.parametrize("corner", [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1), (0, 1, 0), (1, 0, 1)])
def test_parked_anywhere_in_the_zone_not_only_at_the_goal(corner):
    clock = [0.0]
    spot = _spot()
    spot.clock = lambda: clock[0]
    pose = [lo + 0.002 if k == 0 else hi - 0.002 for (lo, hi), k in zip(BOUNDS, corner, strict=True)]
    assert _settle(spot, _chair_seeing(spot, *pose), clock) == PARKED


def test_out_of_the_zone_is_not_parked_and_the_hysteresis_holds_a_parked_chair():
    clock = [0.0]
    spot = _spot()
    spot.clock = lambda: clock[0]
    (d0, _), (l0, l1), _ = BOUNDS
    assert _settle(spot, _chair_seeing(spot, d0 - 0.02, (l0 + l1) / 2, 0.0), clock) != PARKED
    assert _settle(spot, _chair_seeing(spot, d0 + 0.01, (l0 + l1) / 2, 0.0), clock) == PARKED
    # 5 mm out of the zone after parking: still parked (EXIT); 3 cm out: not
    assert _settle(spot, _chair_seeing(spot, d0 - 0.005, (l0 + l1) / 2, 0.0), clock, 5) == PARKED
    assert _settle(spot, _chair_seeing(spot, d0 - 0.03, (l0 + l1) / 2, 0.0), clock) != PARKED


def test_the_drawn_box_spans_the_zone():
    spot = _spot()
    sl = dock_line_up.zone_slack(BOUNDS, spot.target)
    g = spot.goal
    for ahead in sl.ahead:  # the chair moved to the box's front and back edge sees the opening at the zone's bounds
        chair = Pose2D(g.x + ahead * math.cos(g.yaw), g.y + ahead * math.sin(g.yaw), g.yaw)
        assert min(abs(spot.opening_pose(chair)[0] - b) for b in BOUNDS[0]) < 1e-9
    for left in sl.left:
        chair = Pose2D(g.x - left * math.sin(g.yaw), g.y + left * math.cos(g.yaw), g.yaw)
        assert min(abs(spot.opening_pose(chair)[1] - b) for b in BOUNDS[1]) < 1e-9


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
    (d0, d1), (l0, l1), (y0, y1) = dock_zone.ZONE
    assert d1 - d0 >= 0.07 and l1 - l0 >= 0.20 and y1 - y0 >= 10.0  # what the chair has to hit, not a 2 cm box


class _Feed:
    source = None

    def set_overlay(self, fn):
        self.fn = fn

    def start(self):
        pass

    def stop(self):
        pass


class _UI:
    """Presses the go button on the `press_on`-th wait; records what the panel offered."""

    def __init__(self, press_on):
        self.sent, self.waits, self.press_on = [], 0, press_on

    def send(self, text, buttons):
        self.sent.append((text, [b["label"] for b in buttons]))
        return True

    def _wait(self, ids, timeout):
        self.waits += 1
        return dock_line_up.BUTTON_ID if self.waits == self.press_on else None

    def moving(self, text):
        self.sent.append((text, ["Stop"]))
        self.watching = True

    def quiet(self):
        self.watching = False

    def show_overlay(self):
        pass

    def hide_overlay(self):
        pass


def _run(monkeypatch, spot, chair, press_on=3):
    from ramms_ui_tools import ros as uiros

    monkeypatch.setattr(uiros, "overlay_feed", lambda *a, **k: _Feed())
    monkeypatch.setattr(uiros, "subscribe_camera", lambda *a, **k: None)
    monkeypatch.setattr(dock_line_up, "PANEL_MIN_S", 0.0)  # every change of state re-sends the panel

    class Engine:
        def create_action_subscription(self, *a, **k):
            pass

        def get_logger(self):
            return None

    class Ctx:
        def progress(self, *a, **k):
            pass

    asked = []

    def confirm(anyway):
        asked.append(anyway)
        return ("go", anyway), None, None

    ui = _UI(press_on)
    out = dock_line_up.run(
        Engine(),
        Ctx(),
        ui,
        lambda *a: None,
        lambda: chair,
        spot,
        {"camera_info_topic": "/i"},
        "/c",
        60.0,
        confirm,
        lambda *_: None,
    )
    return out, asked, ui


def test_take_out_anyway_is_offered_and_goes_on_when_not_parked(monkeypatch):
    pytest.importorskip("rclpy")
    spot = _spot()
    out, asked, ui = _run(monkeypatch, spot, Pose2D(2.0, 1.0, 0.3))  # where the fit was: far out of the zone
    assert asked == [True] and out == ("go", True)
    assert dock_line_up.ANYWAY in ui.sent[0][1] and "Stop" in ui.sent[0][1]


def test_a_parked_press_takes_out_without_anyway(monkeypatch):
    pytest.importorskip("rclpy")
    clock = [0.0]
    spot = _spot()

    def tick():
        clock[0] += 0.5
        return clock[0]

    spot.clock = tick  # each loop half a second: settled by the third
    out, asked, ui = _run(monkeypatch, spot, spot.goal, press_on=5)
    assert asked == [False]
    assert any(dock_line_up.BUTTON in labels for _, labels in ui.sent)


def test_the_check_after_take_out_runs_under_the_stop_watcher(monkeypatch):
    """12-11: Stop during the check after Take out did nothing (a plain panel's Stop is read only after it): the check
    now runs under ui.moving (the Stop watcher), quiet again once it returns."""
    spot = _spot()
    seen = {}

    def confirm(anyway):
        seen["watching"] = ui.watching
        return (dict(fit=1), dict(inside=True)), None, None

    ui = _UI(1)
    ui.watching = False

    class Engine:
        def create_action_subscription(self, *a, **k):
            pass

        def get_logger(self):
            return Mock()

    class Ctx:
        def progress(self, *a, **k):
            pass

    from ramms_ui_tools import ros as uiros

    monkeypatch.setattr(uiros, "overlay_feed", lambda *a, **k: _Feed())
    monkeypatch.setattr(uiros, "subscribe_camera", lambda *a, **k: None)
    chair = dock_line_up.Pose2D(0.0, 0.0, 0.0)
    dock_line_up.run(
        Engine(),
        Ctx(),
        ui,
        lambda *a: None,
        lambda: chair,
        spot,
        dict(camera_info_topic="i"),
        "c",
        5.0,
        confirm,
        Mock(),
    )
    assert seen["watching"] is True
    assert ui.watching is False
    assert (dock_line_up.CHECKING, ["Stop"]) in ui.sent


def test_prefetch_keeps_a_fit_only_where_the_chair_still_is():
    """A fit taken in the background stands for the chair's spot until it moves FRESH_M / FRESH_DEG; one taken while
    the chair moved is dropped."""
    import time as _time

    poses = [dock_line_up.Pose2D(0.0, 0.0, 0.0)]
    calls = []

    def fit():
        calls.append(poses[0])
        return dict(fit=len(calls))

    p = dock_line_up.Prefetch(fit, lambda: poses[0], Mock(), idle_s=0.01)
    p.start()
    try:
        deadline = _time.monotonic() + 5.0
        while p.fits < 1 and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert p.fresh(dock_line_up.Pose2D(0.005, 0.0, 0.0)) == dict(fit=1)  # within FRESH_M
        assert p.fresh(dock_line_up.Pose2D(0.05, 0.0, 0.0)) is None  # moved since
        _time.sleep(0.1)
        assert len(calls) == 1  # still: no second fit
        poses[0] = dock_line_up.Pose2D(0.10, 0.0, 0.0)  # the chair stops somewhere new
        while p.fits < 2 and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert p.fresh(poses[0]) == dict(fit=2)
        p.pause()
        n = len(calls)
        poses[0] = dock_line_up.Pose2D(0.30, 0.0, 0.0)
        _time.sleep(0.1)
        assert len(calls) == n  # paused: none starts beside the press's own fit
    finally:
        p.stop()


def test_prefetch_drops_a_fit_taken_while_the_chair_moved():
    import itertools
    import time as _time

    xs = itertools.count()
    p = dock_line_up.Prefetch(
        lambda: dict(fit=1), lambda: dock_line_up.Pose2D(0.1 * next(xs), 0.0, 0.0), Mock(), idle_s=0.01
    )
    p.start()
    _time.sleep(0.2)
    p.stop()
    assert p.fits == 0  # every fit spanned a 10 cm move: none kept
