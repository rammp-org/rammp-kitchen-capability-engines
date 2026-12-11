"""Unit tests for live drive-up fridge model tracking & user confirmation (front_live.py)."""

from __future__ import annotations

import math
import time
import types

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs capability_engine/rammp_arm when not installed
from fridge_peering_mode import front_live as fl


def _front(origin=(1.0, 0.0, 0.3)):
    return {
        "origin": np.array(origin, dtype=float),
        "normal": np.array([1.0, 0.0, 0.0], dtype=float),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float),
        "width": 0.45,
        "height": 0.83,
        "depth": 0.45,
    }


def _axes():
    return (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )


def test_shift_front_odom_forward_drive_moves_fridge_closer():
    f0 = _front((1.20, 0.05, 0.30))
    o0 = fl.OdomPose(1, x=0.0, y=0.0, yaw=0.0)
    o1 = fl.OdomPose(2, x=0.35, y=0.0, yaw=0.0)
    f1 = fl.shift_front_odom(f0, o0, o1)
    np.testing.assert_allclose(f1["origin"], [0.85, 0.05, 0.30], atol=1e-6)
    np.testing.assert_allclose(f1["normal"], [1.0, 0.0, 0.0], atol=1e-6)


def test_shift_front_odom_yaw_turn_rotates_fridge_opposite():
    f0 = _front((1.0, 0.0, 0.30))
    o0 = fl.OdomPose(1, x=0.0, y=0.0, yaw=0.0)
    o1 = fl.OdomPose(2, x=0.0, y=0.0, yaw=math.radians(90.0))  # chair turned 90 deg left
    f1 = fl.shift_front_odom(f0, o0, o1)
    # Fridge that was straight ahead is now to the robot's right (-y)
    np.testing.assert_allclose(f1["origin"], [0.0, -1.0, 0.30], atol=1e-6)
    np.testing.assert_allclose(f1["normal"], [0.0, -1.0, 0.0], atol=1e-6)


class _FakeOdom:
    def __init__(self, pose):
        self.pose = pose

    def latest(self):
        return self.pose

    def at(self, _stamp_ns):
        return self.pose


class _FakeUI:
    def __init__(self):
        self.panels = []
        self.stopped = False

    def quiet(self):
        pass

    def send(self, msg, buttons=(), title=None, **_kw):
        self.panels.append((title, msg, [b["button_id"] for b in buttons]))

    def _stop(self):
        self.stopped = True


class _FakeFeed:
    def __init__(self):
        self.fronts = []
        self.msgs = []

    def set_front(self, front):
        self.fronts.append(front)

    def say(self, msg, title=""):
        self.msgs.append((title, msg))


class _FakeLog:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(("info", m))

    def warning(self, m):
        self.lines.append(("warn", m))


def test_drive_confirm_retries_while_driving_and_skips_refine_when_settled():
    odom = _FakeOdom(fl.OdomPose(100, x=0.0, y=0.0, yaw=0.0, v_lin=0.0, v_ang=0.0))
    ui, feed, log = _FakeUI(), _FakeFeed(), _FakeLog()
    events = []
    calls = {"n": 0, "base": 0}

    orig_send = ui.send

    def send_and_confirm(msg, buttons=(), title=None, **kw):
        orig_send(msg, buttons=buttons, title=title, **kw)
        if any(b["button_id"] == "confirm" for b in buttons) and not events:
            events.append({"type": "button", "button_id": "confirm"})

    ui.send = send_and_confirm

    def measure_once(moving=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("sides not in view yet")
        return _front((0.85, 0.0, 0.30)), {"sam3_m": 0.85}, 100

    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        cancelled=lambda: False,
        poll_ui_event=lambda: events.pop(0) if events else None,
    )

    def enter_base():
        calls["base"] += 1

    front, report = fl.run_drive_confirm(
        ctx=ctx,
        ui=ui,
        feed=feed,
        axes=_axes(),
        odom=odom,
        measure_once=measure_once,
        enter_base=enter_base,
        log=log,
        sleep=lambda _dt: time.sleep(0.01),
    )
    assert front is not None and report["sam3_m"] == 0.85
    assert calls["base"] == 1
    assert any("confirm" in btns for _, _, btns in ui.panels)
    assert len(feed.fronts) >= 1


def test_drive_confirm_refines_when_confirmed_while_moving():
    odom = _FakeOdom(fl.OdomPose(100, x=0.0, y=0.0, yaw=0.0, v_lin=0.20, v_ang=0.0))
    ui, feed, log = _FakeUI(), _FakeFeed(), _FakeLog()
    events = []
    seen_moving = []

    orig_send = ui.send

    def send_and_confirm(msg, buttons=(), title=None, **kw):
        orig_send(msg, buttons=buttons, title=title, **kw)
        if any(b["button_id"] == "confirm" for b in buttons) and not events:
            events.append({"type": "button", "button_id": "confirm"})

    ui.send = send_and_confirm

    def measure_once(moving=False):
        seen_moving.append(moving)
        if len(seen_moving) == 1:
            return _front((1.05, 0.0, 0.30)), {"pass": "moving"}, 100
        return _front((0.82, 0.0, 0.30)), {"pass": "stationary_refine"}, 200

    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        cancelled=lambda: False,
        poll_ui_event=lambda: events.pop(0) if events else None,
    )

    def enter_base():
        # Chair stopped once SHARED engaged
        odom.pose = fl.OdomPose(200, x=0.23, y=0.0, yaw=0.0, v_lin=0.0, v_ang=0.0)

    front, report = fl.run_drive_confirm(
        ctx=ctx,
        ui=ui,
        feed=feed,
        axes=_axes(),
        odom=odom,
        measure_once=measure_once,
        enter_base=enter_base,
        log=log,
        sleep=lambda _dt: time.sleep(0.01),
    )
    assert report["pass"] == "stationary_refine"
    assert pytest.approx(front["origin"][0], abs=1e-4) == 0.82
    assert seen_moving[-1] is False


def test_drive_confirm_cancel_never_enters_base():
    odom = _FakeOdom(fl.OdomPose(100, x=0.0, y=0.0, yaw=0.0))
    ui, feed, log = _FakeUI(), _FakeFeed(), _FakeLog()
    base_entered = []
    events = [{"type": "button", "button_id": "exit"}]

    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        cancelled=lambda: False,
        poll_ui_event=lambda: events.pop(0) if events else None,
    )
    front, report = fl.run_drive_confirm(
        ctx=ctx,
        ui=ui,
        feed=feed,
        axes=_axes(),
        odom=odom,
        measure_once=lambda moving=False: (_front(), {}, 100),
        enter_base=lambda: base_entered.append(True),
        log=log,
        sleep=lambda _dt: None,
    )
    assert front is None and report is None
    assert base_entered == []


def test_drive_confirm_updates_and_clears_lateral_align_guide():
    odom = _FakeOdom(fl.OdomPose(100, x=0.0, y=0.0, yaw=0.0))
    ui, feed, log = _FakeUI(), _FakeFeed(), _FakeLog()
    guides = []
    feed.set_guide = guides.append
    events = []
    orig_send = ui.send

    def send_and_confirm(msg, buttons=(), title=None, **kw):
        orig_send(msg, buttons=buttons, title=title, **kw)
        if any(b["button_id"] == "confirm" for b in buttons) and not events:
            events.append({"type": "button", "button_id": "confirm"})

    ui.send = send_and_confirm
    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        cancelled=lambda: False,
        poll_ui_event=lambda: events.pop(0) if events else None,
    )
    front, _ = fl.run_drive_confirm(
        ctx=ctx,
        ui=ui,
        feed=feed,
        axes=_axes(),
        odom=odom,
        measure_once=lambda moving=False: (_front((1.12, -0.17, 0.30)), {}, 100),
        enter_base=lambda: None,
        log=log,
        sleep=lambda _dt: time.sleep(0.01),
    )
    assert front is not None
    non_none = [g for g in guides if g is not None]
    assert non_none and non_none[-1].direction == "right" and not non_none[-1].aligned
    assert guides[-1] is None  # always cleared on exit
    assert any("Right 17 cm" in m for _, m, _ in ui.panels)


def test_drive_confirm_lateral_align_stays_centered_when_chair_is_angled():
    """Turning the chair 25 deg CW while keeping arm_mount on the fridge centerline must still
    read Aligned (projects onto fridge lateral axis, not chair-left)."""
    th = math.radians(25.0)
    c, s = math.cos(th), math.sin(th)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    o = Rz @ np.array([0.85, 0.0, 0.30])
    n = Rz @ np.array([1.0, 0.0, 0.0])
    a = Rz @ np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    f_angled = {
        "origin": o,
        "normal": n,
        "R": np.column_stack([-a, -up, n]),
        "width": 0.45,
        "height": 0.83,
    }
    odom = _FakeOdom(fl.OdomPose(100, x=0.0, y=0.0, yaw=0.0))
    ui, feed, log = _FakeUI(), _FakeFeed(), _FakeLog()
    guides = []
    feed.set_guide = guides.append
    events = []
    orig_send = ui.send

    def send_and_confirm(msg, buttons=(), title=None, **kw):
        orig_send(msg, buttons=buttons, title=title, **kw)
        if any(b["button_id"] == "confirm" for b in buttons) and not events:
            events.append({"type": "button", "button_id": "confirm"})

    ui.send = send_and_confirm
    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        cancelled=lambda: False,
        poll_ui_event=lambda: events.pop(0) if events else None,
    )
    front, _ = fl.run_drive_confirm(
        ctx=ctx,
        ui=ui,
        feed=feed,
        axes=_axes(),
        odom=odom,
        measure_once=lambda moving=False: (f_angled, {}, 100),
        enter_base=lambda: None,
        log=log,
        sleep=lambda _dt: time.sleep(0.01),
    )
    assert front is not None
    non_none = [g for g in guides if g is not None]
    assert non_none and non_none[-1].aligned is True
    assert abs(non_none[-1].offset_m) < 1e-6
