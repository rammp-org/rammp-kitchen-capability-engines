"""place_mug: the hand made level without turning the drink over, the tap's nearest spot, the spot moved only by a
refusal to plan (place_mug.py's methods loaded through `ast`: it imports ROS).

python3 -m pytest -q capabilities/place_container/test/test_place_mug.py
"""

import ast
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from place_container import level_path, mug_path, plan

FILE = Path(__file__).resolve().parents[1] / "place_container" / "place_mug.py"


class Engine:
    def availability(self, instance_id, world_state):
        return [SimpleNamespace(available=True, reason="")]


class Base(Engine):
    """The shared Capability, as far as these tests need it."""

    def _place_map(self):
        return self.base_map

    def _spot_for_tap(self, pmap, view, box, event):
        return self.tap

    def _place_level(self, model, spot, *args):
        self.tried.append(round(float(spot[0]), 2))
        if self.tried[-1] not in self.plans_at:
            raise plan.Refused(self.refusal)
        return {"at": self.tried[-1]}


def mug(**attrs):
    tree = ast.parse(FILE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PlaceMug")
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name != "__init__"]
    consts = [n for n in tree.body if isinstance(n, ast.Assign)]
    scope = dict(np=np, time=time, plan=plan, level_path=level_path, mug_path=mug_path, Capability=Base, SUCCESSFUL=0)
    scope |= dict(Path=Path, __name__="place_mug")
    scope["rammp_arm"] = SimpleNamespace(JOINTS=[], PATH_TOL_RAD=0.1)
    scope["place_map"] = SimpleNamespace(tap_xy=lambda view, box, event: (event, ""), UNREADABLE=(OSError,))
    exec(compile(ast.Module(body=[*consts, cls], type_ignores=[]), str(FILE), "exec"), scope)
    node = scope["PlaceMug"]()
    node.mug = dict(scope["PARAMS"])
    node.get_logger = lambda: SimpleNamespace(info=print)
    for k, v in attrs.items():
        setattr(node, k, v)
    return node, scope


@pytest.mark.parametrize("roll", [0, 12, 80, 100, 170, 260])
def test_squared_is_level_the_nearest_way_up(roll):
    R = Rotation.from_euler("ZYZ", [-15, 90 + 17, roll], degrees=True).as_matrix()  # the hand 17 deg down
    W = mug_path.squared(R)
    assert abs(W[2, 2]) < 1e-9 and np.allclose(W.T @ W, np.eye(3)) and np.linalg.det(W) > 0
    assert np.allclose(W[:2, 2], R[:2, 2] / np.linalg.norm(R[:2, 2]))  # pointing the same way
    assert np.degrees(Rotation.from_matrix(W.T @ R).magnitude()) < 50


def wrist(q):
    """The hand of an arm with only a wrist: joints 5, 6, 7 about z, y, z; level and pointing forward at J6 90 deg."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", [q[4], q[5], q[6]]).as_matrix()
    return T


def a_map():
    q0 = np.radians([0.0, 0.0, 0.0, 0.0, 10.0, 90.0, 0.0])
    q = np.linspace(q0, q0 + 0.1, 4)
    p = dict(knots=[q[1], q[3]], carry=(np.arange(4.0), q, np.full((4, 7), 0.1)), line=(np.arange(4.0), q))
    p |= dict(descent=(np.arange(4.0), q), approach=[("approach", q[0])], appr=None, back=(np.arange(4.0), q, q * 0))
    return SimpleNamespace(q0=q0, id="m", plan=lambda i: SimpleNamespace(**p) if i == 0 else None, x=np.zeros(1)), q


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
@pytest.mark.parametrize("turns", [0, 1])
def test_the_map_is_run_with_the_wrist_as_it_is(flip, quarter, turns):
    """However the wrist holds the hand (either way round, rolled by quarters, read a whole turn on): the start taken
    is a few degrees away, level, with the same side up; unrolled, the plans are the map's, in those joints."""
    pmap, q = a_map()
    at = mug_path.MapAs(pmap, flip, quarter, np.zeros(7)).q0 + np.radians([0, 0, 0, 0, 2.0, 8.0, -3.0])
    at[6] += 2 * np.pi * turns
    got = mug_path.map_for(pmap, SimpleNamespace(fk=wrist), at)
    assert got.start_off_deg(at) == pytest.approx(8.0) and not got.turned(at)
    R = wrist(got.q0)[:3, :3]
    assert abs(R[2, 2]) < 1e-9
    assert level_path.tilt_from(R, level_path.up_in_tool(mug_path.squared(wrist(at)[:3, :3]))) < 1e-3
    p = got.plan(0)
    assert got.plan(1) is None and got.x is pmap.x
    if quarter:
        assert p is None  # not checked with the hand rolled: planned when it is run
        return
    np.testing.assert_allclose(p.carry[1][0], got.q0)
    for mine, maps in zip(p.carry[1], q, strict=True):  # the same hand all along
        np.testing.assert_allclose(wrist(mine)[:3, :3], wrist(maps)[:3, :3], atol=1e-9)
    sign = np.where(np.arange(7) == 5, -1.0 if flip else 1.0, 1.0)
    np.testing.assert_allclose(p.carry[2], 0.1 * sign * np.ones((4, 7)))  # speeds: no offset, J6 the other way
    for other in (p.line[1], p.descent[1], p.back[1]):
        np.testing.assert_allclose(other, p.carry[1])
    assert p.appr is None


def test_it_goes_to_the_level_start_first(monkeypatch):
    pmap, _ = a_map()
    sent, held = [], []
    monkeypatch.setattr(
        mug_path, "to_start", lambda m, c, a, b, up, s, over: (np.array([0.0, 1.0]), np.array([a, b]), np.zeros((2, 7)))
    )
    at = mug_path.MapAs(pmap, True, 0, np.zeros(7)).q0 + np.radians([0, 0, 0, 0, 0, 10.0, 0])
    node, _ = mug(
        _ready=lambda: None,
        arm=SimpleNamespace(
            raw_joints=lambda: at,
            execute_joint_trajectory=lambda j, pts, path_tolerance: sent.append(pts) or SimpleNamespace(error_code=0),
        ),
    )
    node.base_map = pmap
    node._chair = lambda model: SimpleNamespace(set_container=held.append)
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None)
    node._get_level(SimpleNamespace(fk=wrist), -1.0, True, ctx, print)
    np.testing.assert_allclose(sent[0][-1][1], node._place_map().q0)  # what the plans run from
    assert len(held) == 1 and held[0] is not None  # the drink is checked against the chair and user too
    assert node._place_map().start_off_deg(at) == pytest.approx(10.0)  # not half a turn away


class Slide:
    """An arm whose hand, level, is at height q[1]."""

    def fk(self, q):
        T = np.eye(4)
        T[2, 3] = q[1]
        return T

    def limit_violations(self, q):
        return []


@pytest.mark.parametrize("lowest,refused", [(0.30, False), (0.12, False), (0.08, True), (-0.02, True)])
def test_going_to_the_start_keeps_off_the_table(monkeypatch, lowest, refused):
    way = [np.array([0, z, 0, 0, 0, 0, 0.0]) for z in (0.40, lowest, 0.45)]
    monkeypatch.setattr(level_path, "timed_legs", lambda q, legs, m, s: (np.arange(3.0), way, np.zeros((3, 7))))
    monkeypatch.setattr(level_path, "search_line", lambda *a: [way[-1]])
    chair = SimpleNamespace(clearance=lambda q: (1.0, "arm", "box"))
    args = (Slide(), chair, way[0], way[-1], np.array([0, 0, 1.0]), 0.2, lambda q: float(q[1]))
    if refused:
        with pytest.raises(plan.Refused, match="over the table on the way"):
            mug_path.to_start(*args)
    else:
        mug_path.to_start(*args)


def test_a_low_start_may_only_go_up(monkeypatch):
    for second, refused in ((0.06, False), (0.03, True)):
        way = [np.array([0, z, 0, 0, 0, 0, 0.0]) for z in (0.05, second, 0.45)]
        monkeypatch.setattr(level_path, "timed_legs", lambda q, legs, m, s, w=way: (np.arange(3.0), w, None))
        monkeypatch.setattr(level_path, "search_line", lambda *a, w=way: [w[-1]])
        chair = SimpleNamespace(clearance=lambda q: (1.0, "arm", "box"))
        args = (Slide(), chair, way[0], way[-1], np.array([0, 0, 1.0]), 0.2, lambda q: float(q[1]))
        if refused:
            with pytest.raises(plan.Refused, match="over the table"):
                mug_path.to_start(*args)
        else:
            mug_path.to_start(*args)


def table():
    pmap = SimpleNamespace(
        x=np.array([0.60, 0.64, 0.68]), y=np.zeros(3), hand=np.array(["a", "b", "c"]), route=lambda k: []
    )
    view = SimpleNamespace(problem="", pick=np.ones(3, bool), clear=np.array([True, False, True]))
    return pmap, view


def test_a_tap_where_it_cannot_place_takes_the_nearest_clear_spot():
    pmap, view = table()
    node, _ = mug(tap=(None, "the arm can't reach there"))
    assert node._spot_for_tap(pmap, view, None, (0.65, 0.0)) == (2, "")  # 1 is nearer, but something stands there
    assert node._spot_for_tap(pmap, view, None, (1.50, 0.0)) == (None, "the arm can't reach there")  # none near
    view.problem = "no table"
    assert node._spot_for_tap(pmap, view, None, (0.65, 0.0))[0] is None
    node.tap = (1, "")
    assert node._spot_for_tap(pmap, view, None, (0.64, 0.0)) == (1, "")  # the user's own spot: not checked


def place(plans_at, refusal="no hand angle plans -- a joint limit"):
    pmap, view = table()
    node, _ = mug(tried=[], plans_at=plans_at, refusal=refusal, _map_view=view, _map_spot=0, _hand_first="a")
    node._place_map = lambda: pmap
    ctx = SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
    return node, lambda: node._place_level(None, np.array([0.60, 0.0]), 0.2, None, True, ctx, print)


def test_a_spot_that_does_not_plan_goes_to_the_nearest_clear_one_that_does():
    node, run = place({0.64, 0.68})
    assert run() == {"at": 0.68, "placed_at": [0.68, 0.0]} and node.tried == [0.60, 0.68] and node._map_spot == 2
    node, run = place({0.60})
    assert run() == {"at": 0.60} and node.tried == [0.60]
    node, run = place(set())
    with pytest.raises(plan.Refused, match="a joint limit.*none of the 1 nearest"):
        run()


@pytest.mark.parametrize("refusal", ["STOPPED in the carry, nothing let go", "the arm moved 2.0 deg"])
def test_only_a_refusal_to_plan_moves_the_spot(refusal):
    node, run = place({0.68}, refusal)
    with pytest.raises(plan.Refused, match=refusal[:10]):
        run()
    assert node.tried == [0.60]


def test_the_maps_turn_of_the_hand_comes_first():
    node, _ = mug(_R0=Rotation.from_euler("ZYZ", [-10, 90, 0], degrees=True).as_matrix(), _hand_first="turned -60 deg")
    out = node._hand_headings(None)
    assert [n for n, _ in out][:3] == ["turned -60 deg", mug_path.HAND, "turned -30 deg"]
    np.testing.assert_allclose(out[1][1], [np.cos(np.radians(10)), -np.sin(np.radians(10)), 0.0], atol=1e-9)
    np.testing.assert_allclose(out[0][1], [np.cos(np.radians(70)), -np.sin(np.radians(70)), 0.0], atol=1e-9)


def test_it_is_offered_as_unavailable_when_it_would_be_refused(tmp_path):
    node, _ = mug(mock=False, cfg=dict(allow_execute=True), state_dir=tmp_path)
    node.mug["mug_map"] = "drink"
    (a,) = node.availability("table_1", {})
    assert not a.available and "no map" in a.reason
    (tmp_path / "maps" / "drink").mkdir(parents=True)
    (tmp_path / "maps" / "drink" / "map.npz").touch()
    (a,) = node.availability("table_1", {})
    assert a.available and a.reason == ""
    node.cfg["allow_execute"] = False
    (a,) = node.availability("table_1", {})
    assert not a.available and "switched off" in a.reason


def test_nothing_is_held_once_the_action_ends():
    node, _ = mug(_map_view=object(), _level_memo=object())
    node._place_here = lambda params, ctx: (_ for _ in ()).throw(plan.Refused("no"))
    with pytest.raises(plan.Refused):
        node.execute("place_mug", {}, None)
    assert node._map_view is None and node._level_memo is None


def test_an_unreadable_map_is_refused_before_anything_moves():
    node, _ = mug(_place_map=lambda: (_ for _ in ()).throw(FileNotFoundError("map.npz")), _map_name=lambda: "drink")
    with pytest.raises(plan.Refused, match="nothing moved"):
        node._get_level(None, 0.0, True, None, print)
