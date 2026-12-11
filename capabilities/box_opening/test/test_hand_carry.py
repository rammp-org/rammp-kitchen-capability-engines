"""The joystick's carry of the lid (--hand-carry, tasks/hand_carry): its stick, its limits and servo, the run's ear
for the engine's go and Place here, and the node's panel and hand-over."""

import io
import math
import time

import numpy as np
import pytest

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


def test_the_target_goes_wherever_the_person_drives_it():
    # the owner, 12-10: the person moves the arm anywhere -- no box round the lift's top, no floor near the arm's axis
    assert hc.clamp_target([2.0, 1.0, 0.3], (0.6, -0.1)) == pytest.approx([2.0, 1.0, 0.3])
    assert hc.clamp_target([0.05, 0.0, 0.3], (0.2, 0.0)) == pytest.approx([0.05, 0.0, 0.3])
    assert hc.HAND_RAISE_M == 0.0  # and nothing raises the lid over the lift's top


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


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def warning(self, text):
        self.lines.append(("warning", text))


class _Base:
    """self.base as the carry uses it: send_twist raises once the MIB has left SHARED (`left`)."""

    def __init__(self, left_after=None, reenter=True):
        self.twists = 0
        self.requests = []
        self.left_after = left_after
        self.reenter = reenter

    def send_twist(self, vx, wz):
        if self.left_after is not None and self.twists >= self.left_after:
            raise RuntimeError("the MIB left SHARED for IDLE")
        self.twists += 1

    def request_mode(self, mode):
        self.requests.append(mode)
        if not self.reenter:
            raise RuntimeError("the MIB is in ESTOP")
        self.left_after = None


class _Engine:
    def __init__(self, base):
        self.base, self._log = base, _Log()

    def get_logger(self):
        return self._log


def test_the_carry_holds_the_base_in_shared_with_zero_twists():
    eng = _Engine(_Base())
    held = asked = 0.0
    for _ in range(5):
        held, asked = node.Capability._hold_shared(eng, held, asked)
        held -= node.BASE_HOLD_S  # as if the period had passed
    assert eng.base.twists == 5 and eng.base.requests == []


def test_a_base_that_left_shared_is_asked_again_at_most_every_reask_period():
    eng = _Engine(_Base(left_after=0))
    held, asked = node.Capability._hold_shared(eng, 0.0, 0.0)
    assert eng.base.requests == ["shared"]
    # back in SHARED: the zero twists go on
    held, asked = node.Capability._hold_shared(eng, held - node.BASE_HOLD_S, asked)
    assert eng.base.twists == 1
    # left again at once, but asked again only after BASE_REASK_S
    eng.base.left_after = eng.base.twists
    held, asked = node.Capability._hold_shared(eng, held - node.BASE_HOLD_S, asked)
    assert eng.base.requests == ["shared"]
    held, asked = node.Capability._hold_shared(eng, held - node.BASE_HOLD_S, asked - node.BASE_REASK_S)
    assert eng.base.requests == ["shared", "shared"]


def test_a_refused_reask_is_said_and_the_carry_goes_on():
    eng = _Engine(_Base(left_after=0, reenter=False))
    node.Capability._hold_shared(eng, 0.0, 0.0)
    assert any("refused" in t for lvl, t in eng.get_logger().lines if lvl == "warning")


class _Run:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)


def test_the_hand_over_puts_the_base_in_shared_then_offers_place_here():
    eng, run_, panel = _Engine(_Base()), _Run(), node.Panel(_Ctx(), lambda: True)
    assert node.Capability._hand_over(eng, run_, panel) is not None
    assert eng.base.requests == ["shared"] and run_.sent == [{"carry": "go"}] and panel.placing


def test_a_hand_over_the_base_refuses_tells_the_run_to_stop_and_offers_nothing():
    eng, run_, panel = _Engine(_Base(reenter=False)), _Run(), node.Panel(_Ctx(), lambda: True)
    assert node.Capability._hand_over(eng, run_, panel) is None
    assert run_.sent == [{"stop": True}] and not panel.placing


def test_the_limit_guard_stops_a_way_that_closes_on_a_joint_limit_and_lets_the_stick_back():
    g = hc.LimitGuard()
    fwd, back = np.array([0.001, 0.0]), np.array([-0.001, 0.0])
    g.update(0.5)
    assert g.allow(fwd, 0.5)
    g.took(fwd)
    g.update(0.25)
    g.update(0.19)  # under the guard, closing: the target held, that way refused
    assert g.hold and not g.allow(fwd, 0.19)
    assert g.allow(back, 0.19)  # the stick back the other way
    assert g.allow(np.array([0.0, 0.001]), 0.19)  # across it, while the room is over the floor
    g.update(0.30)  # back over the guard and its release: free again
    assert g.allow(fwd, 0.30)


def test_under_the_floor_only_a_step_back_is_taken():
    g = hc.LimitGuard()
    g.took(np.array([0.001, 0.0]))
    assert not g.allow(np.array([0.0, 0.001]), hc.LIMIT_FLOOR_RAD / 2)
    assert g.allow(np.array([-0.001, 0.0]), hc.LIMIT_FLOOR_RAD / 2)


def test_limit_room_is_the_least_over_the_joints_with_limits():
    lims = [(None, None), (-2.24, 2.24), (None, None), (-2.57, 2.57), (None, None), (-2.09, 2.09), (None, None)]
    q = [-1.83, -0.42, -1.67, -0.41, 0.65, -2.09, 1.31]  # snorlax 12-10 11:04, arm_joint_6 on its limit
    assert abs(hc.limit_room(q, lims)) < 1e-9
    assert hc.limit_room(q, [(None, None)] * 7) is None


class _Child:
    """A carry process that ends only at the signal `ends_at` ('terminate', 'kill' or None: of itself)."""

    def __init__(self, ends_at):
        self.ends_at, self.alive, self.calls = ends_at, ends_at is not None, []

    def join(self, timeout=None):
        self.calls.append("join")

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.calls.append("terminate")
        self.alive = self.alive and self.ends_at != "terminate"

    def kill(self):
        self.calls.append("kill")
        self.alive = False


@pytest.mark.parametrize(
    "ends_at, calls",
    [
        (None, ["join"]),
        ("terminate", ["join", "terminate", "join"]),
        ("kill", ["join", "terminate", "join", "kill", "join"]),
    ],
)
def test_the_carrys_process_is_gone_before_the_run_goes_on_even_one_that_ignores_terminate(ends_at, calls):
    child = _Child(ends_at)
    hc._end_child(child)
    assert child.calls == calls
    assert not child.is_alive()
