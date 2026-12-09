"""R6 in every loop that waits on the stick: a user may hold it for minutes (driving the chair to
the table with the can), and the orchestrator cancels a run silent for 120 s. Each loop is run on
a virtual clock with the stick held for HELD_S, and must send progress at least every MAX_GAP_S
(PROGRESS_S 5 s, throttled per tick, so 10 s is a fail with margin): the approach's drive-in and
its exit countdown (base_follow.drive_in, and _run_in's while the arm moves), the retreat's
wheels-back and carry, and shelf view's choosing loop with its exit countdown and the let-go
wait."""

import math
import threading
import types
from dataclasses import replace

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import approach as ap
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import shelf_view as sv
from fridge_peering_mode.items import Item
from test_shelf_view import FakeIo, FakeViews

HELD_S = 60.0
MAX_GAP_S = 10.0
CAN = Item("can_1", "can", 0.9, (0.9, 0, 0.3), (0.066, 0.066, 0.12), 0.1, 0.0, 0.0, -0.06,
           (0, 0, 1, 1), 0)  # fmt: skip


def gaps(io, start, end):
    """The longest stretch without progress over [start, end] of the virtual clock."""
    times = [start] + [t for t, _ in io.progresses if start <= t <= end] + [end]
    return float(np.max(np.diff(times)))


class FakeBase:
    """The chair: odometry backing at whatever it was last told (no lag), always fresh."""

    def __init__(self, io):
        self.io, self.x, self.v, self.t = io, 0.0, 0.0, 0.0

    def odometry(self):
        self.x += self.v * (self.io.t - self.t)
        self.t = self.io.t
        return (self.x, 0.0, 0.0), 0.0

    def drive(self, vx, wz=0.0):
        self.odometry()
        self.v = float(vx)

    def stop(self):
        self.drive(0.0)

    def profile(self):
        return 1


class FakeArm:
    """The carry's move home takes home_at s of the virtual clock (the clock waits for it)."""

    def __init__(self, io, home_at=20.0):
        self.io, self.home_at = io, home_at
        self.called, self.go, self.done = threading.Event(), threading.Event(), threading.Event()

    def move_home(self, item):
        self.called.set()
        self.go.wait(5.0)
        self.done.set()
        return True, ""

    def tick(self):
        if self.io.t >= self.home_at and self.called.is_set() and not self.done.is_set():
            self.go.set()
            self.done.wait(5.0)

    def set_obstacles(self, boxes):
        pass

    def raw_joints(self):
        return np.zeros(7)

    def ee_state(self):
        return types.SimpleNamespace(
            age_s=0.0,
            position=(0.5, 0.0, 0.3),
            orientation=(0.0, 0.0, 0.0, 1.0),
            force=(0.0, 0.0, 0.0),
            linear=(0.0, 0.0, 0.0),
        )


class FakeFollower:
    """The chair phase as the stick holds it: never ready, never out, the chair 5 cm in."""

    odom0, b0, s_max, b_need, b_max = (0.0, 0.0, 0.0), 0.0, 0.3, 0.2, 0.4

    def tick(self, dt, speed, odom, age, p_tool, R, force):
        z = np.zeros(3)
        return types.SimpleNamespace(
            why="", lin=z, ang=z, base=0.05, ready=False, s=0.3, s_cmd=0.3, out=False, b=0.05,
            chair="forward",
        )  # fmt: skip

    def chair_progress(self):
        return self.b0


def session(monkeypatch, io):
    """An ApproachViews on fakes, its clock (time.monotonic, time.sleep) the FakeIo's."""
    arm = FakeArm(io)

    def sleep(s):
        io.sleep(s)
        arm.tick()

    monkeypatch.setattr(bf, "time", types.SimpleNamespace(monotonic=io.now, sleep=sleep))

    def execute(path, label, speed_scale=1.0, monitor=None):
        """The driver: the path's time on the virtual clock, its monitor polled every 10 ms; a
        true one stops the arm there (no failure)."""
        t0 = io.t
        while io.t - t0 < float(path.t[-1]):
            if monitor is not None and monitor():
                v.stopped_after = io.t - t0
                return None
            sleep(0.01)
        return None

    v = types.SimpleNamespace(
        _ctx=types.SimpleNamespace(checkpoint=io.checkpoint),
        _arm=arm,
        _world=None,
        home_preset="home",
        _cfg={},
        _execute=execute,
        stopped_after=None,
    )
    a = object.__new__(bf.ApproachViews)
    a._v, a._io, a._own_cfg, a._base = v, io, {"centred_max": 0.05}, FakeBase(io)
    a._lost, a._log = lambda: "", types.SimpleNamespace(info=print, warning=print)
    a.p = replace(ap.ApproachParams(), base_enabled=True)
    a.max_turn = math.pi
    a._carry_move = arm.move_home
    return a


def held(until, xy):
    return lambda t: xy if t < until else (0.0, 0.0)


def test_wheels_back_with_the_stick_held(monkeypatch):
    io = FakeIo(stick=held(HELD_S, (0.0, -0.3)), limit=HELD_S + 10.0)  # a slow back: never out
    a = session(monkeypatch, io)
    a._wheels_back(FakeFollower(), CAN, lambda b, d: io.t >= HELD_S, front={})
    assert io.t >= HELD_S and gaps(io, 0.0, io.t) <= MAX_GAP_S
    assert all(p == ap.RETREATING for _, p in io.progresses)


def test_wheels_back_without_limits_sends_the_stick_as_in_normal_driving(monkeypatch):
    # approach_drive_limits false (Alex 12-09): the stick's twist, turn and forward included
    io = FakeIo(stick=held(HELD_S, (0.4, -0.8)), limit=HELD_S + 10.0)
    a = session(monkeypatch, io)
    sent, drive = [], a._base.drive
    a._base.drive = lambda vx, wz=0.0: (sent.append((vx, wz)), drive(vx, wz))[1]
    a._wheels_back(FakeFollower(), CAN, lambda b, d: io.t >= 1.0, front={})
    assert ap.stick_twist(0.4, -0.8, a._base.profile()) in sent
    a.p = replace(a.p, drive_limits=True)  # the old way: back only, capped at base_speed
    sent.clear()
    a._wheels_back(FakeFollower(), CAN, lambda b, d: io.t >= 2.0, front={})
    assert sent
    assert all(wz == 0.0 and -a.p.base_speed - 1e-9 <= vx <= 0.0 for vx, wz in sent)


def test_carry_with_the_stick_held_after_the_arm_is_home(monkeypatch):
    io = FakeIo(stick=held(HELD_S, (0.0, 1.0)), limit=HELD_S + 10.0)
    a = session(monkeypatch, io)
    assert a._carry(CAN) is True
    assert io.t >= HELD_S and gaps(io, 0.0, io.t) <= MAX_GAP_S


@pytest.mark.parametrize("b_stop", [0.12, 50.0])  # at its stop all along; never there
def test_approach_drive_in_with_the_stick_held(monkeypatch, b_stop):
    io = FakeIo(stick=held(HELD_S, (0.0, 1.0)), buttons=[(HELD_S, bf.EXIT)], limit=HELD_S + 10.0)
    a = session(monkeypatch, io)
    d = ap.ChairDrive((0.0, 0.0, 0.0), b_stop, b_stop, 0.05)
    assert a.drive_in(d, CAN) == bf.EXIT
    assert io.t >= HELD_S and gaps(io, 0.0, io.t) <= MAX_GAP_S
    assert all(p == ap.APPROACHING for _, p in io.progresses)


def long_move(seconds):
    t = np.linspace(0.0, seconds, 11)
    q = np.zeros((11, 7))
    q[:, 1] = np.linspace(0.0, 0.3, 11)
    return bf.JointPath(True, "", t, q, np.zeros_like(q))


def test_the_move_in_with_the_stick_held_sideways_short_of_exit(monkeypatch):
    # held just under exit_fire: no countdown; the move runs to its end with progress all along
    io = FakeIo(stick=held(HELD_S, (0.45, 0.0)), limit=HELD_S + 10.0)
    a = session(monkeypatch, io)
    out = a._run_in(long_move(HELD_S), CAN, "approach: to the intermediate (line)", "line")
    assert out == "arrived" and a._v.stopped_after is None
    assert io.t >= HELD_S and gaps(io, 0.0, io.t) <= MAX_GAP_S


@pytest.mark.parametrize(
    "stick, buttons, by",
    [
        (None, [(2.0, bf.EXIT)], 2.1),  # Exit pressed 2 s in
        (lambda t: (1.0, 0.0) if t >= 1.0 else (0.0, 0.0), [], 1.0 + 1.6),  # held sideways
    ],
)
def test_exit_stops_the_move_in_where_it_is(monkeypatch, stick, buttons, by):
    io = FakeIo(stick=stick, buttons=buttons, limit=30.0)
    a = session(monkeypatch, io)
    out = a._run_in(long_move(20.0), CAN, "approach: to the intermediate (line)", "line")
    assert out == bf.EXIT and a._v.stopped_after is not None and a._v.stopped_after <= by
    assert io.screens and all(bf.EXIT in s.buttons for _, s in io.screens)


@pytest.mark.parametrize(
    "stick, buttons",
    [
        # choosing, then held right past the last item (the exit countdown), then still held: the
        # let-go wait
        (held(HELD_S, (0.0, 0.0)), [(HELD_S, sv.EXIT)]),
        (lambda t: (0.0, 0.0) if t < 2.0 else ((1.0, 0.0) if t < HELD_S else (0.0, 0.0)), []),
    ],
)
def test_shelf_view_choosing_and_let_go_with_the_stick_held(stick, buttons):
    io = FakeIo(stick=stick, buttons=buttons, limit=HELD_S + 10.0)
    sv.ShelfView(FakeViews(), io, sv.Settings()).run()
    assert io.t >= HELD_S and gaps(io, 0.0, io.t) <= MAX_GAP_S


def drive_screen(tk, auto_grab=False, b0=0.0):
    me = types.SimpleNamespace(p=ap.ApproachParams(auto_grab=auto_grab), _drive_b0=b0)
    return bf.ApproachViews._drive_screen(me, CAN, tk, ap.SideHold(ap.ApproachParams()), 0.0)


def test_drive_in_screen_with_auto_grab_says_how_far_and_how_far_at_most():
    tk = ap.DriveTick(0.2, 0.05, 0.15, False, False, "forward", lo=0.13, hi=0.23)
    s = drive_screen(tk, auto_grab=True)
    assert s.message.startswith("Forward 8 cm") and "[" in s.message
    assert "no more than 18" in s.panel and s.buttons == (bf.EXIT,)
    assert s.progress == pytest.approx(0.05 / 0.13)
    s = drive_screen(
        ap.DriveTick(0.0, 0.15, 0.05, False, False, "", lo=0.13, hi=0.23, holding=True),
        auto_grab=True,
    )
    assert s.message == "Grabbing the can"
    s = drive_screen(
        ap.DriveTick(0.0, 0.30, -0.1, False, False, "", lo=0.13, hi=0.23), auto_grab=True
    )
    assert s.message == "Too close: back up 7 cm"
    s = drive_screen(ap.DriveTick(0.0, 0.0, 0.2, False, False, "", lo=0.2, hi=0.1), auto_grab=True)
    assert s.message == "Can't get close enough to the can"


def test_drive_in_screen_at_a_fence_never_says_push_to_drive_closer():
    # twin 12-08: "Can't get closer / Stop here." held, then "Push the joystick to drive closer"
    # once let go. Stopped at a fence: Grab ready where the grab reaches, else the fence message,
    # and how much closer a new push may get
    tk = ap.DriveTick(0.0, 0.30, 0.01, True, False, "", closer=0.02)
    s = drive_screen(tk)
    assert s.message == "Grab ready" and bf.GRAB in s.buttons and "2 cm closer" in s.panel
    s = drive_screen(ap.DriveTick(0.0, 0.30, 0.01, True, False, ""))
    assert s.panel == "Grab ready: press Grab to pick up the can."
    s = drive_screen(ap.DriveTick(0.0, 0.05, 0.26, False, True, "", closer=0.012))
    assert s.message == "Stopped short of the can" and "1 cm closer" in s.panel
    assert bf.GRAB not in s.buttons
    s = drive_screen(ap.DriveTick(0.0, 0.05, 0.26, False, True, ""))
    assert s.message == "Can't get closer to the can" and s.panel == "Stop here."
    # a drive-in held at contact short of the grab's reach (b_need 20 cm), then let go
    d = ap.ChairDrive((0.0, 0.0, 0.0), 0.10, 0.31, 0.03, b_need=0.20)
    x = 0.0
    for k in range(200):
        stick = (0.0, 1.0) if k < 120 else None
        tk = d.tick(0.05, stick, 0, (x, 0.0, 0.0), 0.02)
        x += tk.v * 0.05  # a chair that does what it's told
        if tk.at_fence:
            assert "Push the joystick to drive closer" not in drive_screen(tk).panel
    assert tk.at_fence and not tk.ready
