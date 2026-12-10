"""Tests for the 2026-12-09 robot crash fixes:
1. Capture the cause: safe_callback, threading.excepthook, Capability.stop().
2. Honour cancel within 0.5 s during drive_in and route planning/re-planning, zeroing the chair.
3. Grab window check: 10.8 cm must not pass 3.6-7.6 cm; overshoot logs honestly and re-checks.
4. Chair overshoot: logged 4.6 cm drive with ~4 cm coasting from 0.1 m/s stops inside 3.6-7.6 cm.
5. RouteCache does zero work while paused for a grab.
"""

from __future__ import annotations

import math
import threading
import time
import types

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import approach as ap
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import body_layers as bl
from fridge_peering_mode import move_guard as mg
from fridge_peering_mode import routes
from fridge_peering_mode.safe_cb import install_thread_excepthook, safe_callback
from test_pipeline import (
    CAN,
    LV,
    Q0,
    Strategy,
    pre_look_past,
    prepared,
    rig,
)
from test_shelf_view import Cancelled, FakeIo


class _Log:
    def __init__(self):
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def info(self, msg, **_kw):
        self.infos.append(str(msg))

    def warning(self, msg, **_kw):
        self.warnings.append(str(msg))

    def error(self, msg, **_kw):
        self.errors.append(str(msg))


# ------------------------------------------------------------------ 1. capture the cause


def test_safe_callback_logs_traceback_and_swallows_exception():
    log = _Log()

    def boom(x):
        raise RuntimeError(f"bad msg {x}")

    wrapped = safe_callback(boom, log, "test.boom")
    assert safe_callback(wrapped, log, "test.boom") is wrapped  # idempotent
    assert safe_callback(None, log, "none") is None
    assert wrapped(42) is None
    assert len(log.errors) == 1
    assert "test.boom" in log.errors[0]
    assert "RuntimeError: bad msg 42" in log.errors[0]
    assert "Traceback" in log.errors[0]


def test_thread_excepthook_logs_unhandled_thread_exception():
    log = _Log()
    prev = threading.excepthook
    try:
        install_thread_excepthook(log)

        def worker():
            raise ValueError("worker crashed")

        t = threading.Thread(target=worker, name="test_crash_worker")
        t.start()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert any(
            "test_crash_worker" in m and "ValueError: worker crashed" in m for m in log.errors
        )
    finally:
        threading.excepthook = prev


def test_capability_stop_logs_active_exception_and_stack(monkeypatch):
    import sys

    if "capability_ui" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "capability_ui",
            types.SimpleNamespace(
                STOPPED_MESSAGE="stopped",
                RunUI=object,
                cancel_own_run=lambda *_a, **_kw: None,
                sentence=str,
            ),
        )
    ce = sys.modules.get("capability_engine")
    if ce is not None and not hasattr(ce, "Action"):

        class _Base:
            def stop(self):
                pass

        for k, v in {
            "Action": lambda *a, **kw: None,
            "ArmError": Exception,
            "Cancelled": Cancelled,
            "CapabilityEngine": _Base,
            "ControlTaken": Exception,
            "EStopped": Exception,
            "StreamClosed": Exception,
            "run": lambda *a, **kw: None,
        }.items():
            monkeypatch.setattr(ce, k, v, raising=False)
    if "capability_engine.driver_state" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "capability_engine.driver_state",
            types.SimpleNamespace(Refused=Exception),
        )
    from fridge_peering_mode import node as node_mod

    log = _Log()
    super_called = []

    def fake_super_stop(self):
        super_called.append(True)

    monkeypatch.setattr(node_mod.Capability.__mro__[2], "stop", fake_super_stop, raising=False)

    cap = object.__new__(node_mod.Capability)
    cap.get_logger = lambda: log
    # Outside an exception: logs caller stack at warning, calls super().stop()
    cap.stop()
    assert len(super_called) == 1
    assert len(log.warnings) == 1 and "Capability.stop() called:" in log.warnings[0]

    # Inside an active exception (engine.py's finally path): logs traceback.format_exc() at error
    try:
        raise KeyError("spin_once blew up")
    except KeyError:
        cap.stop()
    assert len(super_called) == 2
    assert len(log.errors) == 1
    assert "KeyError: 'spin_once blew up'" in log.errors[0]
    assert "Caller stack:" in log.errors[0]


# ------------------------------------------------------------------ 2. cancel within 0.5 s


def test_cancel_during_drive_in_ends_within_half_second_and_zeroes_chair(monkeypatch):
    cancel_at = 0.25
    io = FakeIo(stick=lambda t: (0.0, 1.0), cancel_at=cancel_at, limit=30.0)
    r = rig(monkeypatch, io=io, base=True)
    d = ap.ChairDrive(r.a._odom_now()[0], math.inf, 0.20, 0.03, limits=False, auto_grab=True)
    with pytest.raises(Cancelled):
        r.a.drive_in(d, CAN)
    assert io.t - cancel_at <= 0.5
    assert r.base.twists, "chair was never driven"
    assert any(v > 0.0 for _, v in r.base.twists)
    assert r.base.twists[-1][1] == 0.0  # base.stop() zeroed the chair immediately


def test_cancel_during_route_planning_ends_within_half_second():
    """Cancel firing in routes.plan (loop 1, loop 2, Pace.limits) and MoveGuard.measure aborts
    well within 0.5 s of virtual time."""
    T_pre = pre_look_past(0.02)
    fwd = np.array([1.0, 0.0, 0.0])

    # Cancel during routes.plan loop 1 / loop 2: each IK advances virtual clock by 0.05 s
    clock = [0.0]
    cancel_at = 0.20

    def slow_goal(T, seed):
        clock[0] += 0.05
        return LV.goal(T, seed)

    lv_wrap = types.SimpleNamespace(cameras=LV.cameras, goal=slow_goal)

    def checkpoint():
        if clock[0] >= cancel_at:
            raise Cancelled()

    with pytest.raises(Cancelled):
        routes.plan(lv_wrap, np.eye(4), Q0, np.eye(4), T_pre, fwd, checkpoint=checkpoint)
    assert clock[0] - cancel_at <= 0.5

    # Cancel during Pace.limits clearance loop (each clearance call = 0.05 s)
    clock_p = [0.0]

    def slow_clear(_q):
        clock_p[0] += 0.05
        return 0.20

    pace = routes.Pace(0.12, 0.16, slow_clear, 0.4, 0.85)
    q_k = np.tile(Q0, (60, 1))
    a_k = np.linspace(0.0, 0.6, 60)

    def cp_pace():
        if clock_p[0] >= cancel_at:
            raise Cancelled()

    with pytest.raises(Cancelled):
        pace.limits(q_k, a_k, checkpoint=cp_pace)
    assert clock_p[0] - cancel_at <= 0.5

    # Cancel during MoveGuard.measure / body_layers.check_path
    clock_g = [0.0]
    calls = [0]

    def cp_guard():
        calls[0] += 1
        if clock_g[0] >= cancel_at:
            raise Cancelled()

    guard = mg.MoveGuard(_Log(), lambda q: bl.PathCheck(True, "", 0.5, "", 0.5, "", len(q)))
    clock_g[0] = cancel_at
    with pytest.raises(Cancelled):
        guard.measure(q_k, checkpoint=cp_guard)
    assert calls[0] >= 1


def test_cancel_during_pipeline_replan_after_drive_in_ends_within_half_second(monkeypatch):
    """If cancel fires during route re-planning after drive-in, the pipeline aborts within 0.5 s
    of virtual time and sends no arm trajectory."""
    clock = [0.0]
    cancel_at = 0.20
    cancelled = [False]

    io = FakeIo(stick=lambda t: (0.0, 0.0), limit=30.0)
    r = rig(monkeypatch, strategy=Strategy(dx=0.10), io=io, base=True)
    prepared(r)

    def fake_drive(item, fwd, q0, need):
        r.base.x = need + 0.01
        return (
            types.SimpleNamespace(
                chair_progress=lambda: need + 0.01, grab_window=lambda: (need, need + 0.04)
            ),
            bf.GRAB,
        )

    r.a._direct_drive = fake_drive

    orig_goal = LV.goal

    def slow_goal(T, seed):
        clock[0] += 0.05
        if clock[0] >= cancel_at:
            cancelled[0] = True
        return orig_goal(T, seed)

    monkeypatch.setattr(r.v._level, "goal", slow_goal)
    orig_cp = r.v._ctx.checkpoint

    def cp():
        if cancelled[0]:
            raise Cancelled()
        orig_cp()

    r.v._ctx.checkpoint = cp

    with pytest.raises(Cancelled):
        r.a.grab(CAN)
    assert clock[0] - cancel_at <= 0.5
    assert r.arm.sent == []  # nothing sent to the arm


# ------------------------------------------------------------------ 3. window check


def test_window_check_rejects_overshoot_10_8cm_for_3_6_to_7_6cm_window():
    """Exact logged window (3.6-7.6 cm): stopping at 10.8 cm MUST NOT set grab_now."""
    d = ap.ChairDrive(
        (0.0, 0.0, 0.0),
        b_stop=math.inf,
        b_ready=0.046,
        ready_tol=0.03,
        b_need=0.036,
        limits=False,
        auto_grab=True,
        grab_range=0.05,
    )
    lo, hi = d.grab_window()
    assert (lo, hi) == pytest.approx((0.036, 0.076))
    # User pushed forward, then chair settled at 10.8 cm (outside 3.6-7.6 cm!)
    d.tick(0.05, (0.0, 0.5), 0, (0.02, 0.0, 0.0), 0.0)
    d.v_meas = 0.0
    tk = d.tick(0.05, (0.0, 0.0), 0, (0.108, 0.0, 0.0), 0.0)
    # Settle v_meas to 0 at 10.8 cm
    for _ in range(20):
        tk = d.tick(0.05, (0.0, 0.0), 0, (0.108, 0.0, 0.0), 0.0)
    assert tk.b == pytest.approx(0.108)
    assert tk.v == 0.0
    assert tk.grab_now is False  # 10.8 cm must NOT pass 3.6-7.6 cm
    assert tk.overshot is True
    msg, panel, _ = bf._auto_grab_text(CAN, tk, 0.0)
    assert "Too close" in msg and "Grabbing" not in msg and "back up" in panel


def test_overshoot_past_contact_margin_never_grabs_and_clears_holding():
    d = ap.ChairDrive(
        (0.0, 0.0, 0.0),
        b_stop=0.12,
        b_ready=0.046,
        ready_tol=0.03,
        b_need=0.036,
        limits=False,
        auto_grab=True,
        grab_range=0.05,
    )
    d.tick(0.05, (0.0, 0.5), 0, (0.04, 0.0, 0.0), 0.0)
    for _ in range(25):
        tk = d.tick(0.05, (0.0, 0.0), 0, (0.115, 0.0, 0.0), 0.0)  # past 0.12 - MARGIN_COLLISION_M
    assert tk.grab_now is False
    assert tk.overshot is False
    assert d.holding is False


def test_pipeline_overshoot_rechecks_route_from_real_position_and_logs_honestly(monkeypatch):
    """After an overshoot, pipeline logs honestly (never 'in the grab's window'), re-checks the
    route from the real chair position, and refuses (backing out) if that re-check fails."""
    # Case A: re-check from 10.8 cm passes -> continues honestly
    r = rig(monkeypatch, strategy=Strategy(dx=0.10), base=True)
    prepared(r)
    backed = []
    r.a._direct_drive = lambda item, fwd, q0, need: (
        types.SimpleNamespace(chair_progress=lambda: 0.108, grab_window=lambda: (0.036, 0.076)),
        "overshot",
    )
    r.a._wheels_back = lambda f, item, done, home=False, front=None, remaining=None: 0.0
    r.a._carry = lambda item, planned=None: True
    got = r.a.grab(CAN)
    assert got is not None
    assert got["pipeline"]["route"] == "planned after overshoot"
    assert got["pipeline"]["chair_in_m"] == pytest.approx(0.108)
    assert any("overshot" in m and "re-checking" in m for m in r.log.lines)
    assert not any("in the grab's window" in m for m in r.log.lines)

    # Case B: re-check from 10.8 cm fails body check -> refused, nothing sent, chair backed out
    r2 = rig(monkeypatch, strategy=Strategy(dx=0.10), base=True)
    prepared(r2)
    r2.a._direct_drive = lambda item, fwd, q0, need: (
        types.SimpleNamespace(chair_progress=lambda: 0.108, grab_window=lambda: (0.036, 0.076)),
        "overshot",
    )
    r2.a.pipeline._chair_back = lambda f, item: backed.append(f.chair_progress())
    # Make body check fail after overshoot
    r2.guard.refuse = lambda q: "too close to person after overshoot"
    got2 = r2.a.grab(CAN)
    assert got2 is None
    assert r2.arm.sent == []
    assert backed == [0.108]


# ------------------------------------------------------------------ 4. chair overshoot


def test_chair_overshoot_logged_numbers_stops_inside_window():
    """Replay the logged 2026-12-09 chair run with fenced braking (limits=True, auto_grab=True):
    commanded speed is capped on short drives, braking begins early, and the chair stops cleanly
    inside 3.6-7.6 cm."""
    d = ap.ChairDrive(
        (0.0, 0.0, 0.0),
        b_stop=math.inf,
        b_ready=0.046,
        ready_tol=0.03,
        b_need=0.036,
        limits=True,
        auto_grab=True,
        grab_range=0.05,
    )
    lo, hi = d.grab_window()
    assert (lo, hi) == pytest.approx((0.036, 0.076))

    dt = 0.05
    lag_steps = 5  # 0.25 s wheel/pipeline lag
    decel_real = 0.125  # ~4 cm coast from 0.10 m/s (matches 7.2 -> 11.1 cm from 0.103 m/s)
    tau_accel = 0.25
    q_cmd = [0.0] * lag_steps
    b, v_real = 0.0, 0.0
    max_cmd = 0.0
    grab_tick = None

    for _ in range(200):
        # Full forward stick on profile 0 (previously commanded 0.186+ m/s and hit 11.1 cm)
        tk = d.tick(dt, (0.0, 0.6), 0, (b, 0.0, 0.0), 0.013)
        max_cmd = max(max_cmd, tk.v)
        if tk.grab_now:
            grab_tick = tk
            break
        q_cmd.append(tk.v)
        v_eff = q_cmd.pop(0)
        if v_eff > v_real:
            v_real += (v_eff - v_real) * dt / (tau_accel + dt)
        else:
            v_real = max(v_eff, v_real - decel_real * dt)
        b += v_real * dt

    assert max_cmd <= ap.SHORT_DRIVE_CAP_MPS + 1e-9
    assert grab_tick is not None, f"never grabbed inside window; stopped at {b * 100:.1f} cm"
    assert lo <= grab_tick.b <= hi, f"stopped at {grab_tick.b * 100:.1f} cm outside {lo}-{hi}"


# ------------------------------------------------------------------ 5. route cache paused


def test_route_cache_does_no_work_while_paused_for_grab():
    """Once pause() is called, RouteCache preempts any in-flight item immediately and performs zero
    work until resume()."""
    item1 = types.SimpleNamespace(item_id="can_1")
    item2 = types.SimpleNamespace(item_id="cup_2")
    item3 = types.SimpleNamespace(item_id="container_3")

    started_cup2 = threading.Event()
    work_while_paused = []
    done_all = threading.Event()
    finished = []

    def compute(item):
        if item.item_id == "cup_2":
            started_cup2.set()
            for _ in range(50):
                if cache.stopped():
                    raise RuntimeError("stopped")
                if cache.preempted() or cache.paused():
                    raise routes.Preempted("paused")
                if cache.paused():
                    work_while_paused.append(item.item_id)
                time.sleep(0.005)
        if cache.paused():
            work_while_paused.append(item.item_id)
        finished.append(item.item_id)
        if len(finished) == 3:
            done_all.set()
        return routes.Route(Q0)

    cache = routes.RouteCache(compute, lambda _s: None)
    try:
        cache.start([item1, item2, item3])
        assert started_cup2.wait(2.0), "cup_2 never started"
        cache.pause()
        # Wait long enough that cup_2 or container_3 would run if pause() failed
        time.sleep(0.25)
        assert work_while_paused == []
        assert "cup_2" not in finished and "container_3" not in finished

        cache.resume()
        assert done_all.wait(2.0), f"cache did not resume: finished={finished}"
        assert set(finished) == {"can_1", "cup_2", "container_3"}
    finally:
        cache.stop()


# ------------------------------------------------------------------ 6. smooth route & early backup


def test_aimed_route_avoids_right_swing_and_gaussian_smoothing_cuts_accel_spikes():
    """Procedural staged Bezier (VARIANTS[0]) and aimed route (VARIANTS[1]) smoothly track the
    can's lateral y without swinging negative-y (right), and Gaussian smoothing keeps joint accel
    well under 4.5 rad/s^2."""
    from fridge_peering_mode import routes
    from scipy.spatial.transform import Rotation

    T_cam_G = np.eye(4)
    T_cam_G[2, 3] = 0.16
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.76, 0.11, 0.44]
    T_pre[:3, :3] = Rotation.from_euler("xyz", [90, 0, 90], degrees=True).as_matrix()
    q0 = np.array([0.4743, -2.0408, -2.9611, -2.1910, -0.4352, -1.2246, 1.7656])

    proc = routes.plan(
        LV, T_cam_G, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), variant=routes.VARIANTS[0]
    )
    aimed = routes.plan(
        LV, T_cam_G, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), variant=routes.VARIANTS[1]
    )
    guided = routes.plan(
        LV, T_cam_G, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), variant=routes.VARIANTS[2]
    )
    assert proc.path is not None and proc.at_pre_look
    assert aimed.path is not None and aimed.at_pre_look
    assert proc.length_m < guided.length_m - 0.08
    for r in (proc, aimed):
        pts = (LV.cameras(r.path.q) @ T_cam_G)[:, :3, 3]
        assert pts[:, 1].min() > 0.0, f"{r.variant} swung right to y={pts[:, 1].min():.3f}"
        dt = float(r.path.t[1] - r.path.t[0])
        qdd = np.diff(r.path.q, n=2, axis=0) / (dt * dt)
        assert np.max(np.abs(qdd)) < 4.5, f"{r.variant} accel spike: {np.max(np.abs(qdd)):.1f}"


def test_early_backup_forwards_reverse_stick_immediately_on_gripper_closed(monkeypatch):
    """The millisecond ctx.gripper_closed() fires (before the arm lift returns), pulling the
    joystick back immediately drives the chair in reverse without waiting for grasp() to exit."""
    backed_during_lift = []

    def grasp_with_lift(arm, ctx):
        ctx.gripper_closed()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.25:
            time.sleep(0.02)
        arm.grip = 0.5
        return {"executed": True}

    io = FakeIo(stick=lambda _t: (0.0, -0.8), limit=30.0)
    r = rig(monkeypatch, strategy=Strategy(grasp=grasp_with_lift), io=io, base=True)
    orig_drive = r.base.drive

    def spy_drive(v, w=0.0):
        if v < 0.0:
            backed_during_lift.append(v)
        return orig_drive(v, w)

    r.base.drive = spy_drive
    r.a._wheels_back = lambda f, item, done, home=False, front=None, remaining=None: 0.0
    r.a._carry = lambda item, planned=None: True
    prepared(r)
    got = r.a.grab(CAN)
    assert got["home_after"] and got["carried"]
    assert len(backed_during_lift) >= 2, "reverse joystick was not forwarded right after close"


def test_search_carry_waits_until_after_raise_stream(monkeypatch):
    """_search_carry must NOT start inside on_closed while the 100 Hz raise stream is running
    (snorlax 12-09: PyBullet GIL contention starved the 100 ms stream timeout on 2/2 runs)."""
    carry_started_during_grasp = []

    def grasp_with_raise(arm, ctx):
        ctx.gripper_closed()
        time.sleep(0.05)
        carry_started_during_grasp.append(getattr(r.a.pipeline, "_carry_search", None) is not None)
        arm.grip = 0.5
        return {"executed": True}

    io = FakeIo(stick=lambda _t: (0.0, 0.0), limit=30.0)
    r = rig(monkeypatch, strategy=Strategy(grasp=grasp_with_raise), io=io, base=True)
    r.a._wheels_back = lambda f, item, done, home=False, front=None, remaining=None: 0.0
    r.a._carry = lambda item, planned=None: True
    prepared(r)
    got = r.a.grab(CAN)
    assert got["carried"]
    assert carry_started_during_grasp == [False]


def test_uncertain_carry_proposes_plan_and_runs_after_user_confirms(monkeypatch):
    """When no carry path passes strict auto margins (e.g. 3.1 cm forearm vs 4.5 cm auto limit),
    _carry_plan retains the clearest collision-free path, proposes it on screen, and executes it
    once the user confirms Carry home."""
    from fridge_peering_mode import body_layers as bl
    from fridge_peering_mode.shelf_view import CARRY

    tight = bl.PathCheck(
        ok=False,
        person_m=0.105,
        person_at="arm_half_arm_1_link vs person/lap",
        seat_m=0.029,
        seat_at="arm_half_arm_2_link vs seat/armrest",
        points=10,
        why="arm_half_arm_2_link 3.1 cm from the user's forearm (needs 4.5 cm)",
        forearm_m=0.031,
        forearm_at="arm_half_arm_2_link vs forearm/0",
        forearm_need=0.045,
        forearm_end_m=0.071,
    )
    io = FakeIo(buttons=[CARRY], limit=30.0)
    r = rig(monkeypatch, io=io, base=True)
    r.a.guard._measure = lambda q: tight
    r.v._execute = lambda path, label, speed_scale=1.0: r.a.guard.check(
        path.q, label, "line", float(path.t[-1])
    )
    r.a._carry_plan(CAN)
    assert r.a._uncertain_carry is not None
    ok = r.a._carry(CAN, planned=lambda: (None, "", 0.0, tight.why))
    assert ok is True
    assert any("confirm carry" in s.title.lower() for s in io.screens)


def test_fridge_model_layer_projects_and_pickles():
    """FridgeModelLayer projects the 3D carcass + ceiling plane onto the wrist feed and pickles
    cleanly for the off-process FeedRenderer worker."""
    import pickle

    from fridge_peering_mode import annotate as an
    from fridge_peering_mode import grab_progress as gp
    from fridge_peering_mode import obstacles as obs

    front = {
        "origin": [0.90, 0.02, 0.28],
        "normal": [1.0, 0.0, 0.0],
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        "width": 0.45,
        "height": 0.83,
    }
    # Camera at origin looking straight along +x (optical z = +x, optical x = -y, optical y = -z)
    T_cam_S = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.30],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    cfg = {"obstacle_wall_m": 0.04, "obstacle_body_depth_m": 0.45}
    layer = gp.fridge_model_layer(front, cfg, T_cam_S, K, prominent=True)
    assert layer is not None and len(layer.wall_runs) > 0 and len(layer.ceiling_runs) > 0
    assert pickle.loads(pickle.dumps(layer)) == layer
    img = np.full((480, 640, 3), 80, np.uint8)
    out = an.render(img, an.Overlay(layers=(layer,)), bgr=False, aspect=1.0, height=720)
    assert out.shape[0] == 720 and obs.front_axes(front)[0][0] > 0.99
