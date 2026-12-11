"""strategies/cup.py: the drinking cup's GraspStrategy. Its pre-look pose, warm() while the arm
moves, grasp() from the pre-look on stand-ins of rammp_drinking and microwave_grab, the float-demo
offset in the handle's frame; and, where rammp_drinking imports, the whole pick from the pre-look
with drinking's own steps on a point arm (test_cup_grab_drinking.py's)."""

import sys
import threading
import time
import types
from dataclasses import replace

import numpy as np
import pytest
import test_cup_grab as tcg
from fridge_peering_mode import cup_grab as cg
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode import strategies as st
from fridge_peering_mode.strategies import cup as sc
from test_shelf_grab import CFG, Ctx, World, near

# CFG without the cup's float-demo offset (node.py's jog4 numbers are the default): the tests that
# measure the offset's move start from none
CFG0 = {**CFG, "grab_cup_scene_offset_m": [0.0, 0.0, 0.0]}


def test_it_is_a_grasp_strategy_on_the_cup_route():
    s = sc.CupStrategy()
    assert isinstance(s, st.GraspStrategy) and s.route == sg.CUP == sg.ROUTES["cup"]


def test_the_registry_makes_it_for_the_drinking_cup_only():
    world = World()
    s = st.strategy_for(tcg.cup(), world=world, execute=False, log=print)
    assert isinstance(s, sc.CupStrategy) and s.world is world and s.execute is False
    plain = replace(tcg.cup(), handle=False)
    assert st.strategy_for(plain) is None  # a plain cup gets no grab


def staged(psi=0.0, seat_at=0.52, plan_ok=True, **strategy):
    front = near(0.2)
    c = tcg.cup(front=front)
    arm = tcg.CupArm(seat_at, plan_ok)
    lib = tcg.fake_drinking(tcg.FakeHandle(*cg.nominal_handle(c, front, psi)))
    libs = tcg.cup_libs(arm, lib)
    looks = []

    class Wrist:
        def segment(self, prompts, threshold):
            looks.append(tuple(prompts))
            return tcg.look_at(c, [], front), ""

    s = sc.CupStrategy(libs=libs, world=World(), **strategy)
    s.warm(c, front, {}, st.GrabEnv(wrist=Wrist()))
    return s, c, front, arm, libs, looks


# ------------------------------------------------------------------ the pre-look


def test_the_pre_look_is_drinkings_pre_backed_out_of_the_window_in_the_grasps_orientation():
    s, c, front, *_ = staged()
    cfg = {**sg.PARAMS, **CFG0}
    T = s.pre_look(c, front, cfg)
    p, R = cg.nominal_handle(c, front, cfg=cfg)
    pre, R_tool = s.libs.handle.grasp_poses(types.SimpleNamespace(p=p, R=R))["pre"]
    assert np.allclose(T[:3, :3], R_tool)
    back = cfg["grab_cup_look_back_m"]
    assert back == 0.05
    assert np.allclose(T[:3, 3], pre + back * R[:, 2])  # further out of the window, toward the arm
    # in the handle's frame: 3.4 cm over the window's centre, 19.5 cm out of it
    assert R.T @ (T[:3, 3] - p) == pytest.approx([0.0343, 0.0067, 0.145 + back], abs=1e-9)


def test_the_pre_look_moves_with_the_float_offset():
    s, c, front, *_ = staged()
    off = [0.01, -0.02, 0.005]  # up, left, out
    T0 = s.pre_look(c, front, CFG0)
    T1 = s.pre_look(c, front, {**CFG0, "grab_cup_scene_offset_m": off})
    _, R = cg.nominal_handle(c, front)
    assert R.T @ (T1[:3, 3] - T0[:3, 3]) == pytest.approx(off, abs=1e-9)


def test_with_drinkings_own_poses_the_pre_look_is_level_and_faces_into_the_window():
    pytest.importorskip("rammp_drinking")
    front = near(0.2)
    c = tcg.cup(front=front)
    T = sc.CupStrategy().pre_look(c, front, CFG)
    n = np.asarray(front["normal"], float)
    assert T[:3, 2] @ n == pytest.approx(1.0, abs=1e-6)  # the tool's z straight into the window
    assert abs(T[2, 2]) < 1e-6  # level


# ------------------------------------------------------------------ warm


def test_warm_loads_once_from_any_thread_and_grasp_waits_for_it(monkeypatch):
    calls = []
    gate = threading.Event()

    def drinking():
        calls.append("drinking")
        gate.wait(2.0)

    monkeypatch.setattr(cg, "drinking", drinking)
    pkg = types.ModuleType("microwave_grab")
    for m in ("collision_world", "place_motion", "take_out"):
        setattr(pkg, m, types.ModuleType(f"microwave_grab.{m}"))
    monkeypatch.setitem(sys.modules, "microwave_grab", pkg)
    s = sc.CupStrategy()
    threads = [threading.Thread(target=s.warm, args=(None, None, None, None)) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.1)
    s.warm(None, None, None, None)  # a second call returns at once
    waited = []

    class Ctx_:
        def checkpoint(self):
            waited.append(1)
            if len(waited) == 3:
                gate.set()

    s._wait_warm(Ctx_())
    for t in threads:
        t.join()
    assert calls == ["drinking"] and len(waited) >= 3 and s.warm_error is None


def test_a_stop_while_waiting_for_warm_stops_at_once(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(cg, "drinking", lambda: gate.wait(2.0))
    s = sc.CupStrategy()
    threading.Thread(target=s.warm, args=(None, None, None, None)).start()

    class Cancelled(Exception):
        pass

    class Stop:
        def checkpoint(self):
            raise Cancelled

    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        s._wait_warm(Stop())
    assert time.monotonic() - t0 < 0.5
    gate.set()


def test_drinking_not_loading_is_refused_before_anything_moves(monkeypatch):
    def broken():
        raise ImportError("No module named 'rammp_drinking'")

    monkeypatch.setattr(cg, "drinking", broken)
    s = sc.CupStrategy()
    s.warm(None, None, None, None)
    arm = tcg.CupArm()
    with pytest.raises(sg.GrabRefused, match="drinking task's code did not load"):
        s.grasp(tcg.cup(), near(0.2), CFG, arm, Ctx(), print)
    assert arm.events == []


# ------------------------------------------------------------------ grasp, on stand-ins


def test_grasp_looks_once_at_the_pre_look_and_plans_the_cup_by_its_handle():
    s, c, front, arm, libs, looks = staged(execute=False)
    assert looks == []  # no look while the arm moves (warm)
    out = s.grasp(c, front, CFG, arm, Ctx(), lambda m: None)
    assert looks == [("blue handle", "cup handle")]  # drinking's prompts, the arm still
    assert out["route"] == sg.CUP and out["motion_route"] == "drinking_handle"
    assert out["item_id"] == c.item_id and out["executed"] is False
    assert arm.events == [("plan",)] and np.allclose(arm.q, 0)
    assert s.world.pushed[-1][0] == "grab" and "fridge_peering_cup0" in s.world.pushed[-1][1]


def test_the_float_offset_moves_the_grasp_in_the_handles_frame():
    off = [0.004, -0.012, 0.003]  # up, left, out
    s, c, front, arm, _, _ = staged(execute=False)
    base = s.grasp(c, front, CFG0, arm, Ctx(), lambda m: None)
    logs = []
    s2, *_ = staged(execute=False)
    moved = s2.grasp(c, front, {**CFG0, "grab_cup_scene_offset_m": off}, arm, Ctx(), logs.append)
    _, R = cg.nominal_handle(c, front)
    for k in ("pre", "inside"):
        assert R.T @ (np.asarray(moved[k]) - base[k]) == pytest.approx(off, abs=1e-4)
    assert any("grab_cup_scene_offset_m" in m and "the handle, the cup and the fridge" in m
               for m in logs)  # fmt: skip


def test_the_float_offset_moves_the_cup_and_the_fridge_with_the_handle():
    front = near(0.2)
    c = tcg.cup(front=front)
    h = tcg.FakeHandle(*cg.nominal_handle(c, front))
    cfg = {**sg.PARAMS, **CFG, "grab_cup_scene_offset_m": [0.0, 0.02, 0.0]}
    d = cg.scene_offset(h, cfg)
    assert d == pytest.approx(0.02 * h.R[:, 1])  # 2 cm to the robot's left
    h2, c2, f2 = cg.moved_scene(h, c, front, d)
    assert np.allclose(h2.p - h.p, d) and np.allclose(h.p, cg.nominal_handle(c, front)[0])
    assert np.allclose(np.subtract(c2.center, c.center), d)
    assert np.allclose(f2["origin"] - front["origin"], d)
    assert np.allclose(cg.cup_axis(c2, f2) - cg.cup_axis(c, front), d)  # the cup's box follows
    assert cg.scene_offset(h, {**cfg, "grab_cup_scene_offset_m": [0.0, 0.0, 0.0]}) is None


@pytest.mark.parametrize(
    "kw, words",
    [
        (dict(plan_ok=False), "no way into the cup's handle: arm shape 1: cuRobo: GRAPH_FAIL"),
        (dict(psi=-20.0), "turn the cup about 15 deg anticlockwise"),
    ],
)
def test_refusals_move_nothing(kw, words):
    s, c, front, arm, _, _ = staged(**kw)
    with pytest.raises(sg.GrabRefused, match=words):
        s.grasp(c, front, CFG, arm, Ctx(), lambda m: None)
    assert not [e for e in arm.events if e[0] not in ("plan", "gripper")] and np.allclose(arm.q, 0)
    assert [e for e in arm.events if e[0] == "gripper"] == [("gripper", 0.9), ("gripper", 0.0)]


def test_no_wrist_source_is_refused():
    s, c, front, arm, _, _ = staged()
    s.wrist = None
    with pytest.raises(sg.GrabRefused, match="no wrist camera look for the cup's handle"):
        s.grasp(c, front, CFG, arm, Ctx(), lambda m: None)


def test_a_plain_look_callable_is_a_wrist_source():
    assert sc.look_from(None) is None
    f = lambda prompts, threshold: (None, "x")  # noqa: E731
    assert sc.look_from(f) is f
    with pytest.raises(TypeError, match="no segment"):
        sc.look_from(object())


@pytest.mark.parametrize("moved, kind", [(False, sg.GrabRefused), (True, sg.GrabFailed)])
def test_their_refusal_is_a_refusal_before_the_arm_moved_and_a_failure_after(
    monkeypatch, moved, kind
):
    s, c, front, arm, libs, _ = staged()

    def grab_cup(*a, **kw):
        if moved:
            arm.q = arm.q + 0.2
        raise libs.pm.Refused("the lift: arm_bracelet_link vs shelf clearance 4 mm below 10 mm")

    monkeypatch.setattr(cg, "grab_cup", grab_cup)
    with pytest.raises(kind, match="the lift"):
        s.grasp(c, front, CFG, arm, Ctx(), lambda m: None)


# ------------------------------------------------------------------ the pick, drinking's own steps


def test_from_the_pre_look_drinkings_pick_takes_the_cup_where_the_float_put_it():
    """The point arm (test_cup_grab_drinking.py) at the pre-look; drinking measures the handle
    1 cm right of where the scan put it; grab_cup_scene_offset_m [0, -0.005, 0.003]. The plan
    goes from the pre-look to the measured handle's pre, moved by the offset; drinking's insert
    ends on its inside_top there; the lift."""
    lib = pytest.importorskip("rammp_drinking") and cg.drinking()
    import test_cup_grab_drinking as tcd
    from rammp_drinking.handle import Handle

    HS = lib.D().grasp.hold_settle
    old = dict(HS)
    HS["window_s"], HS["timeout_s"] = 0.05, 1.0
    try:
        front = near(0.2)
        c = tcg.cup(front=front)
        p, R = cg.nominal_handle(c, front)
        h = Handle(p - 0.01 * R[:, 1], R, 500, 0.9, [0.13, 0.09])  # 1 cm right of the scan's
        off = np.array([0.0, -0.005, 0.003])
        cfg = {**CFG, "grab_cup_scene_offset_m": off.tolist()}
        P = lib.handle.grasp_poses(h)
        s = sc.CupStrategy(world=World())
        T_look = s.pre_look(c, front, cfg)
        arm = tcd.PointArm(np.r_[T_look[:3, 3], np.zeros(4)])
        s.libs = tcd.motion_libs(lib, h, P["pre"][1], arm)
        look = lambda prompts, thr: (tcg.look_at(c, [], front), "")  # noqa: E731
        s.warm(c, front, cfg, st.GrabEnv(wrist=look))
        out = s.grasp(c, front, cfg, arm, Ctx(), lambda m: None)
    finally:
        HS.update(old)
    assert out["lifted"] and out["seat"]["kind"] == "seated" and out["route"] == sg.CUP
    plan = [e for e in arm.events if e[0] == "trajectory"]
    assert len(plan) == 1 and np.allclose(plan[0][1], T_look[:3, 3])  # from the pre-look
    want_pre = P["pre"][0] + R @ off
    assert np.allclose(plan[0][2], want_pre, atol=1e-6)  # to the measured pre, moved
    fast, slow, lift = tcd.lines(arm)
    assert np.allclose(slow[1], P["inside_top"][0] + R @ off, atol=1e-6)
    assert lift[1] - lift[0] == pytest.approx([0.0, 0.0, 0.02], abs=1e-6)
