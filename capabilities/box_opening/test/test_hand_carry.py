"""The joystick's carry of the lid (--hand-carry, tasks/hand_carry): its stick, its limits and servo, the run's ear
for the engine's go and Place here, and the node's panel and hand-over."""

import io
import math
import time

import numpy as np

from box_opening import node, ui_text
from box_opening.tasks import hand_carry as hc
from box_opening.tasks import press_demo


class _Msg:
    def __init__(self, x, y):
        self.x, self.y = x, y


def test_the_stick_is_shaped_and_a_stale_one_moves_nothing():
    joy = hc._Joy()
    assert joy.stick() is None  # never heard
    joy(_Msg(0.02, 0.0))
    assert np.allclose(joy.stick(), 0.0)  # inside the deadzone
    joy(_Msg(1.0, 0.0))
    assert np.allclose(joy.stick(), [1.0, 0.0])
    joy(_Msg(0.0, 0.5))
    half = joy.stick()
    assert 0.0 < half[1] < 0.5  # the expo: fine moves near neutral
    joy(_Msg(float("nan"), 0.3))  # not taken
    assert np.allclose(joy.stick(), half)
    joy.at -= hc.JOY_TIMEOUT_S + 0.05
    assert joy.stick() is None


def test_the_target_stays_in_its_box_and_off_the_arms_axis():
    start = (0.6, -0.1)
    t = hc.clamp_target([2.0, 1.0, 0.3], start)
    assert math.isclose(t[0], start[0] + hc.HAND_BOX_M) and math.isclose(t[1], start[1] + hc.HAND_BOX_M)
    assert t[2] == 0.3  # its height is not the box's to change
    near = hc.clamp_target([0.05, 0.0, 0.3], (0.2, 0.0))
    assert math.isclose(math.hypot(near[0], near[1]), hc.HAND_MIN_REACH_M)


def test_the_servo_is_capped_and_holds_the_attitude():
    R = np.eye(3)
    tw = hc.servo_twist([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], R, R)
    assert math.isclose(np.linalg.norm(tw[:3]), hc.MAX_LIN) and np.allclose(tw[3:], 0.0)
    small = hc.servo_twist([0.01, 0.0, 0.0], [0.0, 0.0, 0.0], R, R)
    assert math.isclose(small[0], hc.KP * 0.01)
    c, s = math.cos(0.5), math.sin(0.5)
    turned = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    back = hc.servo_twist([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], R, turned)
    assert back[5] < 0.0 and math.isclose(np.linalg.norm(back[3:]), hc.MAX_ANG)


def test_the_ear_hears_the_carry_go_and_place_here_each_round():
    text = '{"carry": "go"}\n{"place": true}\n'
    ear = press_demo.LineUpEar(io.StringIO(text))
    t0 = time.monotonic()
    while not ear.place and time.monotonic() - t0 < 1.0:
        time.sleep(0.01)
    assert ear.carry_go and ear.place and not ear.go


def test_ask_engine_waits_for_the_go_and_says_the_request():
    class Ear:
        stop = False
        carry_go = True

        def again(self):
            pass

    out = io.StringIO()
    assert hc.ask_engine(Ear(), out)
    assert out.getvalue().startswith('@@ {"carry"')
    stopped = Ear()
    stopped.carry_go, stopped.stop = False, True
    assert not hc.ask_engine(stopped, io.StringIO())


class _Ctx:
    def __init__(self):
        self.panels, self.events = [], []

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.panels.append(panel_json)
        return True

    def poll_ui_event(self):
        return self.events.pop(0) if self.events else None


def test_the_panel_offers_place_here_during_the_carry_and_hears_it_once():
    ctx = _Ctx()
    panel = node.Panel(ctx, lambda: True)
    panel.tick()
    assert [b["button_id"] for b in ctx.panels[-1]["buttons"]] == [node.PANEL_CANCEL]
    panel.offer_place(True)
    panel.tick()
    assert [b["button_id"] for b in ctx.panels[-1]["buttons"]] == [node.PANEL_PLACE, node.PANEL_CANCEL]
    assert ctx.panels[-1]["progress"]["message"] == ui_text.HAND_CARRY
    ctx.events.append({"type": "button", "button_id": node.PANEL_PLACE})
    assert panel.tick() is False  # Place here is no Stop
    assert panel.placed and not panel.placing
    assert [b["button_id"] for b in ctx.panels[-1]["buttons"]] == [node.PANEL_CANCEL]


def test_a_run_says_its_carry_request_apart_from_the_line_up():
    run_ = node.Run.__new__(node.Run)
    import threading

    run_._lock, run_._got, run_._guide, run_._carry = threading.Lock(), [], None, None
    run_.lines, run_.video, run_.video_writer, run_._log = [], None, None, lambda *a: None
    run_.proc = type("P", (), {"stdout": iter(['@@ {"carry": {"n": 1}}\n', "a log line\n"])})()
    run_._read()
    assert run_.take_carry() == {"n": 1} and run_.take_carry() is None
    assert run_.messages() == []
