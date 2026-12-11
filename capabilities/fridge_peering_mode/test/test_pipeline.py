"""The grab pipeline (pipeline.py, routes.py) offline: gen_1_5's arm chain (pure numpy), a fake
driver that jumps to each trajectory's end, a stand-in body check that counts its calls, a fake
strategy whose pre-look pose is just past the guided route's end. No ROS, no pybullet."""

import ast
import math
import threading
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import approach as ap
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import body_layers as bl
from fridge_peering_mode import failures, routes
from fridge_peering_mode import level as lvl
from fridge_peering_mode import move_guard as mg
from fridge_peering_mode import pipeline as pl
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode import strategies as st
from fridge_peering_mode.shelf_view import ADJUST, BACK_OUT, RETRY
from test_shelf_view import CAN, FRONT, Cancelled, FakeIo

CAP = Path(__file__).resolve().parents[1]
URDF = (CAP / "test" / "gen_1_5_arm.urdf").read_text()
LV = lvl.Level(URDF, np.eye(4))  # the "camera" is the flange: T_cam_G identity, TOOL_Z 0 (stub)
GUIDED = np.array(routes.DIRECT_PATH_Q)
Q0 = GUIDED[0].copy()  # the guided route's start: the look-at it was demonstrated from
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])


def node_params():
    tree = ast.parse((CAP / "fridge_peering_mode" / "node.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "PARAMS")  # fmt: skip
    return ast.literal_eval(node.value)


CFG = node_params()


@pytest.fixture(autouse=True)
def fail_dir(tmp_path, monkeypatch):
    """Every refusal's bundle (failures.write) in the test's own directory."""
    d = tmp_path / "fpm_fail"
    monkeypatch.setattr(failures, "FAIL_DIR", str(d))
    return d


def guided_end():
    return LV.cameras(GUIDED[-1:])[0]


def pre_look_past(dx):
    """A pre-look pose dx along the arm's x past the guided route's end, its orientation."""
    T = guided_end().copy()
    T[0, 3] += dx
    return T


class Arm:
    """The driver: a trajectory sent moves the joints to its end at once (its monitor polled at
    every 10th point: true stops it there). ee_state by the chain's FK."""

    def __init__(self, q0=Q0):
        self.q = np.asarray(q0, dtype=float).copy()
        self.sent = []  # (monotonic, points)
        self.grip = 0.0

    def raw_joints(self):
        return self.q.copy()

    def ee_state(self):
        from scipy.spatial.transform import Rotation

        T = LV.chain.fk(self.q[None])[0]
        return types.SimpleNamespace(
            position=T[:3, 3], orientation=Rotation.from_matrix(T[:3, :3]).as_quat(),
            force=(0.0, 0.0, 0.0), linear=(0.0, 0.0, 0.0), age_s=0.0,
        )  # fmt: skip

    def gripper(self, v):
        self.grip = v

    def gripper_state(self):
        return types.SimpleNamespace(position=self.grip)

    def set_obstacles(self, boxes):
        pass

    def execute_joint_trajectory(self, names, points, **kw):
        points = list(points)
        self.sent.append((time.monotonic(), points))
        monitor = kw.get("monitor")
        for k, p in enumerate(points):
            if monitor is not None and k % 10 == 0 and monitor():
                self.q = np.asarray(p[1], dtype=float)
                return types.SimpleNamespace(error_code=0, error_string="")
        self.q = np.asarray(points[-1][1], dtype=float)
        return types.SimpleNamespace(error_code=0, error_string="")


class Guard:
    """The body check's stand-in: every path passes unless `refuse(q)` says why; calls counted."""

    def __init__(self, refuse=lambda q: ""):
        self.calls, self.refuse, self.seen = 0, refuse, []

    def __call__(self, q):
        self.calls += 1
        self.seen.append(np.asarray(q))
        why = self.refuse(np.asarray(q))
        return bl.PathCheck(not why, why, 0.5, "", 0.5, "", len(q))


class Strategy:
    route = sg.CAN

    def __init__(self, dx=0.02, grasp=None):
        self.dx, self.warmed, self.grasped, self._grasp = dx, [], [], grasp

    def warm(self, item, front, cfg, env):
        self.warmed.append((item.item_id, threading.current_thread().name))

    def pre_look(self, item, front, cfg, env):  # moves with the item (the chair's drive-in)
        T = pre_look_past(self.dx)
        T[:3, 3] += np.asarray(item.center, dtype=float) - np.asarray(CAN.center, dtype=float)
        return T

    def grasp(self, item, front, cfg, arm, ctx, log, env):
        self.grasped.append(item.item_id)
        if self._grasp is not None:
            return self._grasp(arm, ctx)
        ctx.progress("grasp", 50.0, "closing the gripper")
        arm.grip = 0.5
        return {"executed": True}


class Base:
    """The chair: odometry on the io's clock at whatever it was last told."""

    def __init__(self, io):
        self.io, self.x, self.v, self.t, self.twists = io, 0.0, 0.0, 0.0, []

    def wait(self, ctx, timeout_s=2.0):
        return True

    def odometry(self):
        self.x += self.v * (self.io.t - self.t)
        self.t = self.io.t
        return (self.x, 0.0, 0.0), 0.0

    def drive(self, vx, wz=0.0):
        self.odometry()
        self.v = float(vx)
        self.twists.append((self.io.t, self.v))

    def stop(self):
        self.drive(0.0)

    def profile(self):
        return 1


def rig(monkeypatch=None, strategy=None, io=None, base=False, refuse=lambda q: "", cfg=None):
    """An ApproachViews on fakes, approach_direct on, with `strategy` for every item."""
    io = io or FakeIo()
    arm = Arm()
    log = types.SimpleNamespace(lines=[])
    log.info = log.warning = log.error = lambda s: log.lines.append(s)
    v = types.SimpleNamespace(
        _arm=arm, _level=LV, _T_cam_G=np.eye(4), _front=dict(FRONT), _cfg={},
        _lookup=lambda a, b: np.eye(4), grab_why="", _base_ok=lambda: None, _world=None,
        grab_execute=True, home_joints=HOME, _rows=[], _twitch=None, _scanner=None,
        _ctx=types.SimpleNamespace(checkpoint=io.checkpoint, progress=lambda *a, **k: None),
        prepare=lambda rows, order: {}, close=lambda: None,
    )  # fmt: skip

    def execute(plan, label, speed_scale=None, monitor=None):
        res = v._arm.execute_joint_trajectory(
            None, [(float(t), q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)],
            speed_scale=speed_scale, monitor=monitor,
        )  # fmt: skip
        if res.error_code != 0:
            raise bf.EngineError("refused", f"{label}: {res.error_string}")

    v._execute = execute
    c = {**CFG, **(cfg or {}), "approach_direct": True, "approach_chair": bool(base)}
    chair = Base(io) if base else None
    a = bf.ApproachViews(v, io, c, chair, lambda: "", log)
    guard = Guard(refuse)
    a.guard = mg.MoveGuard(log, measure=guard, forearm=a.forearm, forearm_goal_m=0.045)
    v._arm = mg.GuardedArm(arm, a.guard)
    strat = strategy or Strategy()
    a.pipeline._strategies = {sg.CAN: strat}
    if monkeypatch is not None:  # base_follow's clock: the io's
        monkeypatch.setattr(bf, "time", types.SimpleNamespace(monotonic=io.now, sleep=io.sleep))
    return types.SimpleNamespace(a=a, v=v, arm=arm, io=io, log=log, guard=guard, strat=strat,
                                 base=chair)  # fmt: skip


def prepared(r, items=(CAN,)):
    r.a.pipeline.prepare(list(items))
    r.a.pipeline.cache._thread.join(30.0)
    return r.a.pipeline.cache.peek(items[0])


# ------------------------------------------------------------------ step 1: the move out


def test_the_route_is_planned_and_checked_at_scan_time_and_sent_at_once_on_grab():
    """The route cache plans the can's move out after the scan and the guard checks it then;
    Grab sends it with no planning and no second check: press to send well under 200 ms."""
    r = rig()
    route = prepared(r)
    assert route.path is not None and route.at_pre_look and route.checked.ok
    checks = r.guard.calls
    t0 = time.monotonic()
    got = r.a.grab(CAN)
    first = r.arm.sent[0][0] - t0
    assert first < 0.2, f"press to first trajectory {first * 1000:.0f} ms"
    assert r.arm.sent[0][1][-1][1] is route.path.q[-1] or np.allclose(
        r.arm.sent[0][1][-1][1], route.path.q[-1]
    )
    assert any("(checked ahead, this path)" in s for s in r.log.lines)
    assert got["pipeline"]["route"] == "cached"
    assert got["pipeline"]["press_to_motion_s"] < 0.2
    # the press checked nothing again before the move out (only the carry's search after the grab)
    move_out = [s for s in r.log.lines if "the move out" in s and "move [line]" in s]
    assert move_out and "checked ahead" in move_out[0]
    assert r.guard.calls >= checks


def test_the_route_ends_on_the_pre_look_pose_with_the_gripper_rolled_level():
    r = rig()
    route = prepared(r)
    T_end = LV.cameras(route.path.q[-1:])[0]
    there, mm, deg = routes.at_pose(T_end, pre_look_past(0.02))
    assert there, (mm, deg)
    assert route.path.t[-1] < 30.0


def test_a_route_the_guard_refuses_is_refused_at_the_press_and_nothing_moves():
    r = rig(refuse=lambda q: "arm_forearm_link 2.0 cm from person/lap (needs 10 cm)" if len(q) > 5
            else "")  # fmt: skip
    route = prepared(r)
    assert route.path is not None and not route.checked.ok
    assert r.a.grab(CAN) is None
    assert r.arm.sent == []
    assert "person/lap" in r.v.grab_why


def test_an_arm_a_twitch_off_the_routes_start_blends_into_it_from_where_it_is():
    r = rig()
    prepared(r)
    cached = r.a.pipeline.cache.peek(CAN).path
    off = np.radians([3.0, 0, 0, 0, 0, 0, 0])
    r.arm.q = r.arm.q + off
    got = r.a.grab(CAN)
    assert got["pipeline"]["route"].startswith("cached, blended in from 3.0 deg off its start")
    sent = np.array([p[1] for p in r.arm.sent[0][1]])
    assert np.allclose(sent[0], Q0 + off)
    k = int(np.searchsorted(cached.t, routes.BLEND_MIN_S))
    assert np.array_equal(sent[k:], cached.q[k:])  # the route's own points after the fade
    assert len(sent) == len(cached.q)  # and its own timing


def test_an_arm_far_off_the_routes_start_gets_a_route_from_where_it_is():
    r = rig()
    prepared(r)
    off = np.radians([20.0, 0, 0, 0, 0, 0, 0])
    r.arm.q = r.arm.q + off
    got = r.a.grab(CAN)
    assert got["pipeline"]["route"] == "planned again at the press"
    assert np.allclose(r.arm.sent[0][1][0][1], Q0 + off)


def test_the_blend_fades_the_offset_no_faster_than_its_limit_and_keeps_the_rest():
    t = np.linspace(0.0, 6.0, 301)
    q = np.outer(t / 6.0, np.full(7, 0.6))
    path = bf.JointPath(True, "", t, q, np.gradient(q, t, axis=0))
    d = np.radians([0, 0, 0, 0, 0, 0, 12.0])
    got = routes.blended(path, q[0] + d)
    assert np.allclose(got.q[0], q[0] + d)
    fade = np.diff(got.q - q, axis=0) / np.diff(t)[:, None]
    assert np.max(np.abs(fade)) <= routes.BLEND_JOINT_RAD_S + 1e-6
    T = 1.875 * float(np.max(np.abs(d))) / routes.BLEND_JOINT_RAD_S
    k = int(np.searchsorted(t, T))
    assert np.array_equal(got.q[k:], q[k:]) and not np.array_equal(got.q[k - 1], q[k - 1])
    assert routes.blended(path, q[0] + np.radians([0, 16.0, 0, 0, 0, 0, 0])) is None


def test_the_guard_checks_only_the_blended_points_of_a_remembered_route():
    g = Guard()
    log = types.SimpleNamespace(info=lambda s: None, warning=lambda s: None)
    guard = mg.MoveGuard(log, measure=g)
    t = np.linspace(0.0, 4.0, 201)
    q = Q0 + np.outer(t / 4.0, np.full(7, 0.3))
    path = bf.JointPath(True, "", t, q, np.gradient(q, t, axis=0))
    guard.measure(q, remember=True)
    sent = routes.blended(path, q[0] + np.radians([0, 0, 0, 0, 0, 0, 4.0])).q
    k = int(np.searchsorted(t, routes.BLEND_MIN_S))
    guard.check(sent, "the move out", "line")
    assert g.calls == 2 and len(g.seen[-1]) == k + 1  # the faded points and the tail's first
    near = mg.MoveGuard(log, measure=Guard(lambda q: "too near" if len(q) < 100 else ""))
    near.measure(q, remember=True)
    with pytest.raises(mg.MoveRefused):  # the new points are checked like any
        near.check(sent, "the move out", "line")


def test_the_route_cache_computes_the_highlighted_item_next_giving_up_the_one_it_is_on():
    done, started = [], []
    gate = threading.Event()
    cache = None

    def compute(item):
        started.append(item.item_id)
        if item.item_id == "a" and started.count("a") == 1:
            gate.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:  # a long compute, checking between its knots
                if cache.preempted():
                    raise routes.Preempted("highlighted")
                time.sleep(0.001)
        done.append(item.item_id)
        return types.SimpleNamespace(item=item.item_id)

    cache = routes.RouteCache(compute, lambda s: None)
    items = [types.SimpleNamespace(item_id=i) for i in "abcd"]
    cache.start(items)
    assert gate.wait(2.0)
    cache.prefer(items[3])
    cache._thread.join(5.0)
    assert started == ["a", "d", "a", "b", "c"] and done == ["d", "a", "b", "c"]
    assert cache.peek(items[0]).item == "a"
    cache.prefer(items[3])  # computed already: nothing to do


def test_the_route_cache_paused_gives_up_its_item_and_starts_none_until_resumed():
    started, done = [], []
    gate = threading.Event()
    cache = None

    def compute(item):
        started.append(item.item_id)
        if item.item_id == "a" and started.count("a") == 1:
            gate.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if cache.preempted():
                    raise routes.Preempted("paused")
                time.sleep(0.001)
        done.append(item.item_id)
        return types.SimpleNamespace(item=item.item_id)

    cache = routes.RouteCache(compute, lambda s: None)
    items = [types.SimpleNamespace(item_id=i) for i in "abc"]
    cache.start(items)
    assert gate.wait(2.0)
    cache.pause()  # the Grab press
    time.sleep(0.3)
    assert started == ["a"] and done == [] and cache.paused()
    assert cache.get(items[2])[0].item == "c"  # a press computes its own item, paused or not
    cache.resume()  # the grab ended
    cache._thread.join(5.0)
    assert started == ["a", "c", "a", "b"] and done == ["c", "a", "b"]


def test_a_grab_pauses_the_route_cache_from_the_press_and_resumes_it_at_its_end():
    r = rig()
    prepared(r)
    seen = []
    grasp = r.strat.grasp

    def grasping(*a, **k):
        seen.append(r.a.pipeline.cache.paused())
        return grasp(*a, **k)

    r.strat.grasp = grasping
    r.a.grab(CAN)
    assert seen == [True] and not r.a.pipeline.cache.paused()


def test_a_pre_look_pose_past_the_guided_reach_without_the_chair_is_refused_saying_drive():
    r = rig(strategy=Strategy(dx=0.15))
    route = prepared(r)
    assert route.path is None and route.excess_m == pytest.approx(0.11, abs=0.01)
    assert r.a.grab(CAN) is None
    assert r.arm.sent == []
    assert r.a.grab_note == "Can't reach the can from here: drive 11 cm closer, then Grab again"


def test_past_the_guided_reach_the_chair_drives_in_first_then_the_route_from_there(monkeypatch):
    """The drive prompt runs before anything moves; after it, the route is planned from where the
    chair stopped (the pre-look pose moved back by the chair's drive)."""
    r = rig(monkeypatch, strategy=Strategy(dx=0.10), base=True)
    prepared(r)
    calls = []

    def drive(item, fwd, q0, need):
        calls.append((need, len(r.arm.sent)))
        r.base.x = need + 0.01
        return types.SimpleNamespace(chair_progress=lambda: need + 0.01), bf.GRAB

    r.a._direct_drive = drive
    r.a._wheels_back = lambda f, item, done, home=False, front=None, remaining=None: 0.0
    r.a._carry = lambda item, planned=None: True
    got = r.a.grab(CAN)
    assert calls and calls[0][1] == 0  # nothing moved before the drive
    assert got["pipeline"]["route"] == "planned after the drive-in"
    assert got["pipeline"]["chair_in_m"] == pytest.approx(0.07, abs=0.01)
    T_end = LV.cameras(np.asarray(r.arm.sent[0][1][-1][1])[None])[0]
    want = pre_look_past(0.10)  # the strategy's pose, moved back by the chair's drive
    want[0, 3] -= got["pipeline"]["chair_in_m"]
    assert routes.at_pose(T_end, want)[0]


def test_the_drive_in_shows_the_drive_guide_in_base_links_distance_from_the_fridge(monkeypatch):
    """show_drive(target_m, now_m): base_link's distance from the fridge front along its normal
    (drive_guide.py's frame), now_m falling toward target_m as the chair drives in; the guide is
    cleared when the drive ends."""
    io = FakeIo(stick=lambda t: (0.0, 1.0), buttons=[(4.0, bf.EXIT)], limit=30.0)
    calls = []
    io.show_drive = lambda target_m, now_m, panel=True: calls.append((target_m, now_m, panel))
    io.clear_guide = lambda: calls.append("clear")
    r = rig(monkeypatch, io=io, base=True)
    d = ap.ChairDrive(r.a._odom_now()[0], math.inf, 0.10, 0.02, limits=False)
    assert r.a.drive_in(d, CAN) == bf.EXIT
    shown = [c for c in calls if c != "clear"]
    assert calls[-1] == "clear" and shown and not any(panel for _, _, panel in shown)
    d0 = float(np.asarray(FRONT["origin"])[:2] @ np.asarray(FRONT["normal"])[:2])  # TF: identity
    assert shown[0][0] == pytest.approx(d0 - 0.10)
    assert shown[0][1] == pytest.approx(d0, abs=0.01) and shown[-1][1] < shown[0][1] - 0.05


# ------------------------------------------------------------------ step 2: warm


def test_the_strategy_warms_in_its_own_thread_while_the_arm_moves():
    r = rig()
    prepared(r)
    r.a.grab(CAN)
    assert r.strat.warmed == [(CAN.item_id, "warm")]
    assert r.strat.grasped == [CAN.item_id]


def test_a_stop_while_waiting_for_warm_is_immediate():
    gate = threading.Event()

    class Slow(Strategy):
        def warm(self, item, front, cfg, env):
            gate.wait(5.0)

    io = FakeIo(cancel_at=0.0)
    r = rig(strategy=Slow(), io=io)
    prepared(r)
    r.a._settle = lambda *a, **k: None
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        r.a.grab(CAN)
    gate.set()
    assert time.monotonic() - t0 < 1.0
    assert r.strat.grasped == []


# ------------------------------------------------------------------ step 3: grasp outcomes


def test_a_refused_grasp_holds_then_back_out_goes_along_the_route_at_the_joint_pace():
    """Snorlax 12-09: the back-out after a refusal took 26 s (the route at the exit's half pace).
    Now the arm holds at the pre-look until the user chooses; Back out then goes at the joint pace
    of every way back: well under the route's own time."""

    def refuse(arm, ctx):
        raise sg.GrabRefused("the can is too near the back wall for the open gripper")

    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    r = rig(strategy=Strategy(grasp=refuse), io=io)
    route = prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"}
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held and held[0].buttons == (RETRY, BACK_OUT)  # no chair: no Adjust
    assert held[0].message == "the can is too near the fridge's back wall: Back out"
    assert len(r.arm.sent) == 2  # the move out, then (after the choice) the back-out
    assert r.a.grab_note == "The can is too near the fridge's back wall"
    back = r.arm.sent[-1][1]
    assert np.allclose(back[-1][1], Q0, atol=1e-6)
    assert back[-1][0] < route.path.t[-1]
    old = bf.back_along(route.path, route.path.q[-1], r.a.p.speed / r.a.p.exit_speed)
    assert old.t[-1] > 1.8 * back[-1][0]
    assert "back wall" in r.v.grab_why


def fail_after_moving(arm, ctx):
    time.sleep(0.05)  # the recorder (50 Hz) sees it before and after
    arm._arm.q = arm._arm.q + np.radians([0, 2.0, 0, 0, 0, 0, 0])
    time.sleep(0.05)
    raise sg.GrabFailed("a force of 14 N on the gripper")


def test_a_grasp_that_fails_after_moving_reverses_to_the_pre_look_holds_then_backs_out():
    """The gripper empty and the arm back at the look after Back out: shelf view's choice again,
    not home and a new start (reviewer 12-09: ~20 s)."""
    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    r = rig(strategy=Strategy(grasp=fail_after_moving), io=io)
    route = prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"}
    held = [(t, sc) for t, sc in io.screens if sc.phase == pl.HELD]
    assert held[0][1].message == "the gripper met something (14 N): Retry or Back out"
    # held at the pre-look (its own path reversed) before the choice, then the route back
    assert np.allclose(r.arm.sent[-2][1][-1][1], route.path.q[-1], atol=1e-6)
    assert np.allclose(r.arm.q, Q0, atol=1e-6)


def test_retry_grasps_again_from_the_pre_look_without_a_new_move_out(monkeypatch):
    """The cup's look found it 7 cm off the scan: the feed says so with the fix; Retry (here a
    tap on the item) runs the strategy's grasp again from where the arm holds: no back-out, no
    second move out, no scan."""
    tries = []

    def once(arm, ctx):
        tries.append(1)
        if len(tries) == 1:
            raise sg.GrabRefused("the brim found is 7 cm from the can chosen: another container?")
        arm.grip = 0.5
        return {"executed": True}

    io = FakeIo()
    io.tapped = lambda: CAN.item_id if io.t >= 0.3 else None
    r = rig(strategy=Strategy(grasp=once), io=io)
    monkeypatch.setattr(r.a.pipeline, "_back_off", lambda *a: True)
    prepared(r)
    got = r.a.grab(CAN)
    assert len(tries) == 2 and got["home_after"] and got["pipeline"]["retries"] == 1
    assert len(r.arm.sent) == 1  # the move out only
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].message == "the can is 7 cm from where the scan saw it: Retry looks again"
    assert held[0].panel.endswith("The arm holds here. Retry or Back out.")


def test_retry_by_its_button_after_a_failure_that_moved():
    tries = []

    def grasp(arm, ctx):
        tries.append(1)
        if len(tries) == 1:
            return fail_after_moving(arm, ctx)
        return {"executed": True}

    io = FakeIo(buttons=[(0.3, RETRY)])
    r = rig(strategy=Strategy(grasp=grasp), io=io)
    r.a.pipeline._back_off = lambda *a: True
    prepared(r)
    got = r.a.grab(CAN)
    assert len(tries) == 2 and got["home_after"]


def test_adjust_drives_the_chair_with_the_guide_then_retries_from_there(monkeypatch):
    """Can't reach from here: the feed says drive 5 cm closer and shows the drive guide; the
    stick pushed forward is Adjust: the chair drives (the drive-in's fences, the arm held), and
    the grasp is tried again on the item as the arm sees it after the drive."""
    tries = []

    def grasp(arm, ctx):
        tries.append(1)
        if len(tries) == 1:
            raise sg.GrabRefused("the arm can't reach in front of the cup's handle (no IK)")
        return {"executed": True}

    def stick(t):  # pushed forward once the hold is on the feed
        held = io.screens and io.screens[-1][1].phase == pl.HELD
        return (0.0, 1.0) if held else (0.0, 0.0)

    io = FakeIo(stick=stick)
    guides = []
    io.show_drive = lambda target, now, panel=True: guides.append((target, now))
    io.clear_guide = lambda: guides.append("clear")
    strat = Strategy(grasp=grasp)
    seen = []
    real = strat.grasp

    def grasp_seen(item, front, cfg, arm, ctx, log, env):
        seen.append((np.asarray(item.center, dtype=float), env.chair_b))
        return real(item, front, cfg, arm, ctx, log, env)

    strat.grasp = grasp_seen
    # the hold's Adjust itself (recovery off: with it on, the drive starts with no press:
    # test_recovery)
    r = rig(monkeypatch, strategy=strat, io=io, base=True, cfg={"grab_recover_auto": False})
    monkeypatch.setattr(r.a.pipeline, "_back_off", lambda *a: True)
    prepared(r)
    drives = []

    def drive(item, fwd, q0, need, goal=None):
        drives.append((need, goal))
        return types.SimpleNamespace(chair_progress=lambda: 0.04), bf.GRAB

    monkeypatch.setattr(r.a, "_direct_drive", drive)
    got = r.a.grab(CAN)
    assert got["home_after"] and len(tries) == 2
    assert drives == [(0.0, pytest.approx(0.05 + routes.DIRECT_DRIVE_EXTRA_M))]
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].buttons == (RETRY, ADJUST, BACK_OUT)
    assert held[0].message == "can't reach the can from here: drive 5 cm closer, then Retry"
    assert guides[0] != "clear" and guides[0][1] - guides[0][0] == pytest.approx(0.05)
    assert "clear" in guides
    # the second try on the item 4 cm nearer (fwd: the arm's x here), the chair 4 cm in
    np.testing.assert_allclose(seen[1][0], seen[0][0] - [0.04, 0.0, 0.0], atol=1e-9)
    assert seen[1][1] == pytest.approx(0.04)


def test_a_stop_while_held_is_immediate_and_the_arm_stays():
    def refuse(arm, ctx):
        raise sg.GrabRefused("the can is too near the back wall for the open gripper")

    io = FakeIo(cancel_at=0.5)
    r = rig(strategy=Strategy(grasp=refuse), io=io)
    prepared(r)
    with pytest.raises(Cancelled):
        r.a.grab(CAN)
    assert len(r.arm.sent) == 1  # the move out; nothing after


# ------------------------------------------------------------------ the failure bundle


def test_every_refusal_writes_a_bundle_with_the_reason_images_model_joints_and_paths(fail_dir):
    import json

    def refuse(arm, ctx):
        raise sg.GrabRefused("the can is too near the back wall for the open gripper")

    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    r = rig(strategy=Strategy(grasp=refuse), io=io)
    rgb = np.zeros((48, 64, 3), np.uint8)
    rgb[..., 0] = 200
    frame = st.WristFrame(rgb, np.ones((24, 32)), np.eye(3), np.eye(3), np.eye(4), 7)
    r.a.pipeline.wrist = lambda: types.SimpleNamespace(latest=lambda: frame)
    dumped = []

    def dump_model(found, stem=None):
        dumped.append([i.item_id for i in found])
        Path(stem + ".json").write_text("{}")
        Path(stem + ".png").write_bytes(b"png")

    r.v._dump_model = dump_model
    route = prepared(r)
    r.a.grab(CAN)
    (d,) = list(fail_dir.iterdir())
    assert d.name.endswith("_" + CAN.item_id)
    names = {p.name for p in d.iterdir()}
    assert {
        "reason.txt",
        "reason.json",
        "wrist.png",
        "wrist_depth.npy",
        "wrist.json",
        "scan.json",
        "scan.png",
        "state.json",
        "paths.json",
        "strategy.json",
    } <= names
    assert "errors.txt" not in names, (d / "errors.txt").read_text()
    txt = (d / "reason.txt").read_text()
    assert txt.startswith("the can is too near the fridge's back wall: Back out")
    reason = json.loads((d / "reason.json").read_text())
    assert reason["step"] == "3 grasp (try 1)" and reason["check"] == "back_wall"
    state = json.loads((d / "state.json").read_text())
    np.testing.assert_allclose(state["joints"], route.path.q[-1], atol=1e-6)
    paths = json.loads((d / "paths.json").read_text())
    np.testing.assert_allclose(paths["planned"]["q"], route.path.q)
    assert "attempted" in paths
    strat = json.loads((d / "strategy.json").read_text())
    assert {"pre_look", "can_centre", "can_point"} <= set(strat)
    assert dumped == [[CAN.item_id]]
    assert any(f"bundle {d}" in m for m in r.log.lines)


def test_a_refusal_before_any_motion_writes_its_bundle_too(fail_dir):
    import json

    r = rig(strategy=Strategy(dx=0.15))
    prepared(r)
    assert r.a.grab(CAN) is None
    (d,) = list(fail_dir.iterdir())
    reason = json.loads((d / "reason.json").read_text())
    assert reason["step"] == "1 out" and reason["check"] == "reach"
    assert reason["drive_m"] == pytest.approx(0.11) and not reason["moved"]


def test_only_the_newest_bundles_are_kept(tmp_path):
    for k in range(failures.KEEP + 3):
        (tmp_path / f"20261209-1200{k:02d}-000_can_1").mkdir()
    failures.prune(str(tmp_path))
    left = sorted(p.name for p in tmp_path.iterdir())
    assert len(left) == failures.KEEP and left[0].startswith("20261209-120003")


@pytest.mark.parametrize(
    "why, line",
    [
        ("the brim found is 7 cm from the food container chosen: another container? Choose it",
         "the can is 7 cm from where the scan saw it: Retry looks again"),
        ("the pre-look pose is 5 cm past the guided route's reach: the chair drives in first",
         "can't reach the can from here: drive 5 cm closer, then Retry"),
        ("nothing between the fingers: the gripper closed to 0.910, reopened",
         "the gripper closed on nothing: Retry"),
        ("the can isn't seen where the scan saw it (the last look)",
         "the camera didn't find the can: Retry looks again"),
        ("no handle seen at the last look",
         "the camera didn't find the can's handle: Retry looks again"),
    ],
)  # fmt: skip
def test_the_reason_is_one_plain_line_with_its_fix(why, line):
    assert failures.explain(why, "can", "3 grasp", held=True).line == line


def test_exit_during_the_move_out_backs_out_along_it():
    io = FakeIo(buttons=[(0.0, bf.EXIT)])
    r = rig(io=io)
    prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "exit", "why": "approach_exit"}
    assert r.strat.grasped == []
    assert np.allclose(r.arm.q, Q0, atol=1e-6)


# ------------------------------------------------------------------ step 4: the back-off


def test_the_gripper_closing_shows_the_back_off_and_the_stick_drives_until_the_can_is_out(
    monkeypatch,
):
    """The close shows the back-off guide at once; then the stick drives the chair back (as in
    normal operation) with the distance left shown, and the carry runs once the can is out."""
    io = FakeIo(stick=lambda t: (0.0, -1.0) if t < 6.0 else (0.0, 0.0), limit=120.0)
    shown = []
    io.show_backoff = lambda m, fridge_m=None, panel=True: shown.append((io.t, m, fridge_m))
    r = rig(monkeypatch, io=io, base=True)
    prepared(r)
    carried = []

    def carry(item, planned=None):
        carried.append((io.t, planned()))
        return True

    r.a._carry = carry
    got = r.a.grab(CAN)
    assert got["home_after"] and got["carried"]
    assert shown and shown[0][1] > 0.0  # at the close, before any driving
    assert min(m for _, m, _ in shown) == 0.0 or shown[-1][1] < shown[0][1]
    assert all(
        m2 <= m1 + 1e-9 for (_, m1, _), (_, m2, _) in zip(shown[1:], shown[2:], strict=False)
    )
    # base_link's distance from the fridge front (the guide's map) grows as the chair backs
    fridge = [f for _, _, f in shown]
    assert None not in fridge and fridge[-1] > fridge[1] > 0.0
    path, label, tilt, why = carried[0][1]
    assert path is not None and tilt < 0.5, why
    assert got["retreat"]["wheels_m"] >= shown[0][1] - 0.01
    # _wheels_back hands directly into _carry without calling base.stop() (no mid-backup brake)
    assert r.base.twists[-1][1] <= 0.0


# ------------------------------------------------------------------ the carry (J4's limit)


def carry_start():
    """The arm at the guided route's end, the gripper as Alex's demonstration held it."""
    return GUIDED[-1].copy()


def test_level_home_keeps_j4_between_where_it_is_and_homes_and_the_item_level():
    q0 = carry_start()
    T0 = LV.cameras(q0[None])[0]
    ok = 0
    for yaw in bf.yaw_order(T0[:3, :3], LV.cameras(HOME[None])[0][:3, :3]):
        knots, why = bf.level_home(LV, np.eye(4), q0, HOME, yaw)
        if knots is None:
            continue
        ok += 1
        q = np.array([k[1] for k in knots])
        lo, hi = sorted((q0[3], HOME[3]))
        assert np.all(q[:, 3] >= lo - 1e-9) and np.all(q[:, 3] <= hi + 1e-9)
        assert np.allclose(bf._wrapped(q[-1] - HOME)[:4], 0.0, atol=1e-9)
        ups = LV.cameras(q)[:, 2, :3]
        tilt = np.degrees(np.arccos(np.clip(ups @ ups[0], -1, 1))).max()
        assert tilt < 0.1
    assert ok >= 3


def test_the_carry_tries_homes_joints_first_and_finds_a_level_way_fast():
    r = rig()
    r.arm.q = carry_start()
    t0 = time.monotonic()
    path, label, tilt, why = r.a._carry_plan(types.SimpleNamespace(cls="can"))
    assert path is not None, why
    assert label.startswith("carry: home's joints")
    assert tilt < 0.1
    assert time.monotonic() - t0 < 2.0


def test_the_carry_search_stops_when_told():
    r = rig()
    r.arm.q = carry_start()
    path, label, tilt, why = r.a._carry_plan(types.SimpleNamespace(cls="can"), stop=lambda: True)
    assert path is None and why == "stopped"


# ------------------------------------------------------------------ the guard's memory


def test_the_guard_skips_only_a_path_it_checked_bit_for_bit():
    g = Guard()
    log = types.SimpleNamespace(info=lambda s: None, warning=lambda s: None)
    guard = mg.MoveGuard(log, measure=g)
    q = np.linspace(Q0, Q0 + 0.1, 20)
    guard.measure(q, remember=True)
    guard.check(q, "the move out", "line")
    assert g.calls == 1
    guard.check(q + 1e-9, "another", "line")
    assert g.calls == 2
    bad = mg.MoveGuard(log, measure=Guard(lambda q: "too near"))
    bad.measure(q, remember=True)  # refused paths are never remembered
    with pytest.raises(mg.MoveRefused):
        bad.check(q, "the move out", "line")


# ------------------------------------------------------------------ the UI seam


def test_the_ui_guides_are_called_when_the_io_has_them_and_never_stop_the_arm():
    r = rig()
    r.a._ui("show_drive", 0.2, 0.05)  # no such widget yet: nothing
    calls = []
    r.io.show_drive = lambda target, now: calls.append((target, now))
    r.a._ui("show_drive", 0.2, 0.05)
    r.io.show_backoff = lambda m, fridge_m=None, panel=True: 1 / 0
    r.a._ui("show_backoff", 0.1)
    assert calls == [(0.2, 0.05)]
    assert any("show_backoff failed" in s for s in r.log.lines)


def test_items_without_a_strategy_keep_the_corridor_approach():
    r = rig()
    r.a.pipeline._strategies = {sg.CAN: None}
    r.a._session = lambda item: "session"
    assert r.a.grab(replace(CAN, cls="can")) == "session"


def test_the_env_carries_the_scene_offset_and_the_camera_to_tool_transform():
    r = rig()
    env = r.a.pipeline.env(CAN, FRONT)
    assert isinstance(env, st.GrabEnv)
    n, a_, up = sg.front_axes(FRONT)
    off = CFG["grab_can_scene_offset_m"]
    assert np.allclose(env.scene_offset, off[0] * n + off[1] * a_ + off[2] * up)
    assert env.above is None  # model_shelves off
    assert np.array_equal(env.T_cam_tool, np.eye(4))
    assert math.isfinite(ap.held_depth(FRONT, np.zeros(3), CAN))


def test_a_leg_is_a_straight_local_ik_line_onto_the_pose_paced_as_the_routes_last_stretch():
    q0 = GUIDED[-1].copy()
    T0 = LV.cameras(q0[None])[0]
    T_to = T0.copy()
    T_to[:3, 3] += [0.06, 0.02, 0.0]  # the chair drove 6 cm in, and the can is 2 cm aside
    path, why = routes.leg(LV, np.eye(4), q0, np.eye(4), T_to)
    assert why == "" and np.allclose(path.q[0], q0)
    ends = LV.cameras(path.q)[:, :3, 3]
    assert np.allclose(ends[-1], T_to[:3, 3], atol=2e-3)
    off = np.cross(ends - T0[:3, 3], [0.06, 0.02, 0.0] / np.linalg.norm([0.06, 0.02, 0.0]))
    assert np.max(np.linalg.norm(off, axis=1)) < 3e-3  # on the line
    v = np.linalg.norm(np.diff(ends, axis=0), axis=1) / np.diff(path.t)
    assert np.max(v) <= routes.NEAR_ITEM_MPS + 1e-3
    far = T0.copy()
    far[0, 3] += 0.3
    assert routes.leg(LV, np.eye(4), q0, np.eye(4), far)[0] is None  # more than a leg


# ------------------------------------------------------------------ the feed's view (reviewer-10)


def watched(r):
    """The io's feed hooks recorded: grab_doing, grab_preview, route_badge."""
    seen = []
    r.io.grab_doing = lambda label="", sweep=False: seen.append(("doing", label, sweep))
    r.io.grab_preview = lambda pts, state, what="path", k=0, n=0, reason="", item_id=None: (
        seen.append(("preview", state, what, k, n, reason, item_id, pts, len(r.arm.sent)))
    )
    r.io.route_badge = lambda item_id=None, text="": seen.append(("badge", item_id, text))
    return seen


def test_an_uncached_grab_says_plotting_and_shows_each_variant_tried():
    """Grab before the route cache has the item: "Plotting path…", then each variant as it is
    planned and checked (the first refused by the body check, the next taken), all before the
    move out is sent; the path points are the tool's, in arm_mount, a few of them."""
    refused = []

    def refuse(q):
        if len(q) > 5 and not refused:
            refused.append(1)
            return "arm_forearm_link 2.0 cm from person/lap (needs 10 cm)"
        return ""

    r = rig(refuse=refuse)
    seen = watched(r)
    got = r.a.grab(CAN)
    assert got["pipeline"]["route"] == "planned at the press"
    assert ("doing", "Plotting path…", False) in seen
    pv = [(s[1], s[3], s[4]) for s in seen if s[0] == "preview" and s[2] == "path"]
    n = len(routes.VARIANTS)
    assert pv[:4] == [("trying", 0, n), ("rejected", 0, n), ("trying", 1, n), ("accepted", 1, n)]
    rej = next(s for s in seen if s[0] == "preview" and s[1] == "rejected")
    assert "person/lap" in rej[5] and rej[6] == CAN.item_id
    acc = next(s for s in seen if s[0] == "preview" and s[1] == "accepted")
    assert 2 <= len(acc[7]) <= 16
    assert all(s[8] == 0 for s in seen if s[0] == "preview" and s[2] == "path")  # before moving
    assert np.allclose(acc[7][-1], LV.cameras(r.arm.sent[0][1][-1][1][None])[0][:3, 3], atol=1e-6)


def test_a_cached_grab_shows_its_rail_at_once_and_no_plotting():
    r = rig()
    prepared(r)
    seen = watched(r)
    r.a.grab(CAN)
    assert not [s for s in seen if s[0] == "doing" and s[1] == "Plotting path…"]
    rails = [s for s in seen if s[0] == "preview" and s[1] == "rail"]
    assert rails and rails[0][6] == CAN.item_id


def test_the_previews_change_nothing_planned_or_sent():
    a, b = rig(), rig()
    watched(b)
    b.io.grab_preview = lambda *p, **k: 1 / 0  # even a broken one
    for r in (a, b):
        r.a.grab(CAN)
    assert len(a.arm.sent) == len(b.arm.sent)
    for (_, pa), (_, pb) in zip(a.arm.sent, b.arm.sent, strict=True):
        assert np.allclose(np.array([p[1] for p in pa]), np.array([p[1] for p in pb]))
    assert any("path preview failed" in s for s in b.log.lines)


def test_an_item_past_the_reach_gets_its_drive_badge_from_the_route_cache():
    """P5(b): once the route cache has an item past the guided route's reach, its label says how
    far the chair will drive, before Grab; a new scan clears the badges first."""
    r = rig(strategy=Strategy(dx=0.10))
    seen = watched(r)
    route = prepared(r)
    assert route.path is None and route.excess_m > routes.DIRECT_DRIVE_MIN_M
    badges = [s for s in seen if s[0] == "badge"]
    assert badges[0] == ("badge", None, "")
    cm = round(route.excess_m * 100)
    assert badges[-1] == ("badge", CAN.item_id, f"drive +{cm} cm") and 5 <= cm <= 12
    r2 = rig()
    seen2 = watched(r2)
    prepared(r2)
    assert [s for s in seen2 if s[0] == "badge"][-1] == ("badge", CAN.item_id, "")


def test_a_strategy_phase_and_its_wrist_look_name_themselves_on_the_feed():
    r = rig()
    seen = watched(r)
    p = r.a.pipeline
    p._look_route = sg.CUP
    p._phase_doing("plan", "planning the way into the cup's handle")
    p._looking(True)
    p._looking(False)
    p._phase_doing("approach", "into the cup's handle")
    p._phase_doing("held", "")
    doing = [s[1:] for s in seen if s[0] == "doing"]
    assert doing == [("Planning handle grasp…", False), ("Finding blue handle…", True),
                     ("", False), ("", False)]  # fmt: skip
    called = []
    w = pl.ScannerWrist(types.SimpleNamespace(segment=lambda pr, th: called.append(pr) or "seg"),
                        lambda on: called.append(on))  # fmt: skip
    assert w.segment(["blue handle"], 0.3) == "seg" and called == [True, ["blue handle"], False]


def test_the_carrys_turns_show_as_chips_behind_the_camera():
    """The carry's search (its moves behind the wrist camera): chips only, no path; a turn the
    body check refuses, then the next taken."""
    refused = []

    def refuse(q):
        if len(q) > 5 and not refused:
            refused.append(1)
            return "arm_wrist 0.4 cm from seat/back (padded, needs 1 cm)"
        return ""

    r = rig(refuse=refuse)
    r.arm.q = carry_start()
    seen = watched(r)
    path, *_ = r.a._carry_plan(types.SimpleNamespace(cls="can"))
    assert path is not None
    chips = [(s[1], s[2], s[3], s[4], s[7]) for s in seen if s[0] == "preview"]
    n = 2 * bf.CARRY_YAW_TRIES
    assert chips[:3] == [("trying", "carry", 0, n, None), ("rejected", "carry", 0, n, None),
                         ("trying", "carry", 1, n, None)]  # fmt: skip
    assert chips[-1][0] == "accepted" and all(c[3] == n and c[4] is None for c in chips)
    assert [c[2] for c in chips] == sorted(c[2] for c in chips)  # one turn after the other
