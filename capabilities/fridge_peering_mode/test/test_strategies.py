"""The grab pipeline's strategy interface (strategies/__init__.py): the registry finds a route's
module by name, leaves a route with no module yet to the old approach, and a strategy made by a
module satisfies the protocol."""

import sys
import types
from dataclasses import replace

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode import strategies as st
from test_shelf_view import CAN, FOOD1
from test_shelf_view import CUP as PLAIN_CUP

CUP = replace(PLAIN_CUP, handle=True)  # the drinking cup: the blue handle seen beside it


class Fake:
    route = sg.CUP

    def __init__(self, **deps):
        self.deps = deps

    def warm(self, item, front, cfg, env):
        pass

    def pre_look(self, item, front, cfg, env):
        return np.eye(4)

    def grasp(self, item, front, cfg, arm, ctx, log, env):
        return {"executed": True}


def test_a_route_with_no_strategy_module_yet_has_none(monkeypatch):
    monkeypatch.setitem(st.MODULES, sg.CUP, "not_written_yet")
    assert st.strategy_for(CUP) is None
    assert st.strategy_for(types.SimpleNamespace(cls="jar")) is None  # no route at all
    assert st.strategy_for(PLAIN_CUP) is None  # a cup without the blue handle: no grab


def test_the_registry_makes_the_routes_module_with_its_deps(monkeypatch):
    mod = types.ModuleType("fridge_peering_mode.strategies.fake_cup")
    mod.make = lambda **deps: Fake(**deps)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setitem(st.MODULES, sg.CUP, "fake_cup")
    got = st.strategy_for(CUP, world=None, execute=False)
    assert isinstance(got, st.GraspStrategy) and got.route == sg.CUP
    assert got.deps == {"world": None, "execute": False}


def test_a_broken_strategy_module_is_not_hidden(monkeypatch):
    mod = types.ModuleType("fridge_peering_mode.strategies.broken")

    def make(**_):
        raise ModuleNotFoundError("no module named 'ultralytics'", name="ultralytics")

    mod.make = make
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setitem(st.MODULES, sg.TAKE_OUT, "broken")
    with pytest.raises(ModuleNotFoundError):
        st.strategy_for(replace(FOOD1, cls="food container"))


def test_every_route_has_a_module_name_and_the_can_is_one():
    assert set(st.MODULES) == set(sg.ROUTES.values())
    assert st.MODULES[sg.route_of(CAN)] == "can"


def test_no_wrist_has_no_frames():
    w = st.NoWrist()
    assert w.latest() is None
    assert w.segment(["blue handle"], 0.3) == (None, "no wrist camera")


def test_the_env_defaults_to_no_wrist_no_row_and_the_camera_at_the_tool():
    env = st.GrabEnv()
    assert env.above is None and env.scene_offset is None and env.chair_b == 0.0
    assert np.array_equal(env.T_cam_tool, np.eye(4))
    assert env.wrist.latest() is None


def test_the_can_skips_142s_ik_search_only_standing_on_its_pre_grasp(monkeypatch):
    """1e7e3cf (Alex, snorlax 12-09: "why does the IK take so long?"): the route ends on #142's
    first stand-off, so the grasp takes the arm's own joints as the pre-grasp (presolve_here);
    anywhere else #142's own search runs. The row above comes from the env."""
    from fridge_peering_mode import routes
    from fridge_peering_mode.strategies import can as can_mod

    p, R = np.array([0.7, 0.0, 0.2]), np.eye(3)
    monkeypatch.setattr(sg, "can_pre_pose", lambda item, front, cfg: (p, R))
    monkeypatch.setattr(sg, "above_note", lambda *a: "")
    asked = []
    monkeypatch.setattr(
        sg, "grab_selected", lambda item, **kw: asked.append(kw) or {"executed": True}
    )
    s = can_mod.make(execute=True)
    assert isinstance(s, st.GraspStrategy) and s.route == sg.CAN
    for dx in (0.0, 0.03):
        T = st.pose(p + [dx, 0.0, 0.0], R)
        monkeypatch.setattr(routes, "tool_pose", lambda arm, T=T: T)
        s.grasp(CAN, {}, {}, None, None, lambda m: None, st.GrabEnv(above=0.31))
    here, away = asked
    assert getattr(here["presolve"], "here", False) and away["presolve"] is None
    assert here["above"] == away["above"] == 0.31
