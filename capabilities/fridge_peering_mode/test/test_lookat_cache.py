"""The guarded look-at's trajectory kept for the next run (lookat_cache.py): sent again, unplanned,
from the same start to the same target; planned afresh when the target, the start, the fridge's
boxes or the move guard say otherwise; Stop still stops it. Fake arm, TF, scanner, Level and body
check (test_lookat's and test_move_guard's patterns)."""

import math
import types

import numpy as np
import pytest
import test_lookat as tl
from fridge_peering_mode import arm_views as av
from fridge_peering_mode import level as lvl
from fridge_peering_mode import lookat_cache as lc
from fridge_peering_mode import move_guard as mg
from fridge_peering_mode.body_layers import PathCheck
from test_shelf_view import FRONT

BOX_CFG = dict(
    obstacle_body_depth_m=0.3683,
    obstacle_wall_m=0.04,
    obstacle_cabinet_gap_m=0.0318,
    obstacle_cabinet_wall_m=0.0476,
    obstacle_cabinet_top_m=0.06,
    obstacle_cabinet_front_m=0.0545,
    model_door=False,
    lookat_level=True,
)
J2_TURN = np.r_[0.0, 0.2, 0, 0, 0, 0, 0]


def key(q):
    return tuple(np.round(np.asarray(q, dtype=float), 6))


class FakeLevel:
    """A Level stand-in: the goal 0.2 rad of J2 from the seed, the camera there at the pose asked
    for; the tool's clearance to a box its "clear" (0.2 m when not given)."""

    def __init__(self):
        self.cams = {}

    def goal(self, T_S_cam, q_seed):
        q = np.asarray(q_seed, dtype=float) + J2_TURN
        self.cams[key(q)] = np.asarray(T_S_cam, dtype=float)
        return q, ""

    def level(self, plan, boxes=(), speed_scale=1.0):
        return lvl.Levelled(plan, (0.0, 0.0), (0.0, 0.0), "a stand-in")

    def blocked(self, qs, boxes):
        return ""

    def clearance(self, qs, boxes):
        if not boxes:
            return math.inf, ""
        b = min(boxes, key=lambda b: b.get("clear", 0.2))
        return float(b.get("clear", 0.2)), b["name"]

    def cameras(self, qs):
        return np.array([self.cams.get(key(q), np.eye(4)) for q in np.atleast_2d(qs)])


class Body:
    """The guard's body check, stood in: every path clear, `refuse` the next one."""

    def __init__(self):
        self.calls, self.refuse = [], False

    def __call__(self, q):
        q = np.atleast_2d(q)
        self.calls.append(len(q))
        if self.refuse:
            self.refuse = False
            return PathCheck(False, "half_arm_1_link 5.0 cm from person/lap (needs 10 cm)",
                             0.05, "half_arm_1_link vs person/lap", 0.5, "", len(q))  # fmt: skip
        return PathCheck(True, "", 0.3, "half_arm_1_link vs person/lap", 0.5, "", len(q))


class Stopped(Exception):
    pass


class StopCtx(tl.Ctx):
    def checkpoint(self):
        raise Stopped("Stop")


@pytest.fixture
def world(monkeypatch):
    """(raw arm, the node's cache, the body check, the Level, rank_goals' calls)."""
    ranks = []
    real = lvl.rank_goals

    def counted(*a, **k):
        ranks.append(1)
        return real(*a, **k)

    monkeypatch.setattr(lvl, "rank_goals", counted)
    return types.SimpleNamespace(
        raw=tl.FakeArm(), cache=lc.Cache(), body=Body(), lv=FakeLevel(), ranks=ranks
    )


def session(w, target=tl.TARGET, front=FRONT, ctx=None, **cfg):
    log = tl.Log()
    arm = mg.GuardedArm(w.raw, mg.MoveGuard(log, w.body))
    engine = types.SimpleNamespace(arm=arm, get_logger=lambda: log, fpm_lookat_cache=w.cache)
    v = av.PanViews(
        engine, ctx or tl.Ctx(), {**tl.CFG, **BOX_CFG, **cfg}, front, tl.FakeScanner(w.raw), None,
        tl.FakeTF(w.raw), lambda: None, lookat_target=(np.asarray(target, dtype=float), "test"),
    )  # fmt: skip
    v._level = w.lv
    return v, log


def first_lookat(w):
    v, _ = session(w)
    v._scan_lookat()
    assert w.cache.entry is not None and w.cache.entry.k == 0
    assert len(w.raw.executes()) == 1 and len(w.ranks) == 1
    w.raw.q = tl.Q0.copy()  # home by the look-at in reverse: the same start
    w.ranks.clear()
    w.body.calls.clear()
    return v


def plans(w):
    return [e for e in w.raw.events if e[0] in ("plan_joints", "plan_pose")]


def test_the_second_look_at_from_the_same_start_sends_the_kept_plan_unplanned(world):
    w = world
    v1 = first_lookat(w)
    n_plans = len(plans(w))
    v, log = session(w)
    v._scan_lookat()
    assert w.ranks == [] and len(plans(w)) == n_plans  # no ranking, no cuRobo
    sent = w.raw.executes()[-1]
    assert np.allclose(sent[2], w.cache.entry.plan.q[0])
    assert np.allclose(sent[3], tl.Q0 + J2_TURN)
    # the body check once (measured ahead), the send's check is that one, logged
    assert w.body.calls == [len(w.cache.entry.plan.q)]
    assert any("move [plan] look at the fridge" in m and "(checked ahead, this path)" in m
               for m in log.lines)  # fmt: skip
    line = next(m for m in log.lines if "the kept plan (candidate 0" in m)
    assert "no goal ranking, no cuRobo" in line and "the body check at 3 points" in line
    assert v.lookat_chosen is v1.lookat_chosen and v._lookat_plan is w.cache.entry.plan
    assert w.cache.entry.uses == 1


def falls_back(w, log):
    assert w.ranks, "the full look-at ranks its goals"
    assert any(e[0] == "plan_joints" for e in w.raw.events[-3:])
    return next(m for m in log.lines if "the kept plan not used" in m)


def test_a_moved_target_is_planned_afresh(world):
    first_lookat(world)
    v, log = session(world, target=tl.TARGET + [0.0, 0.03, 0.0])
    v._scan_lookat()
    assert "the target moved 3.0 cm" in falls_back(world, log)


def test_a_moved_start_is_planned_afresh(world):
    first_lookat(world)
    world.raw.q = tl.Q0 + np.r_[0.0, 0.04, 0, 0, 0, 0, 0]  # past move_guard's 0.03 rad
    v, log = session(world)
    v._scan_lookat()
    assert "the arm is 2.3 deg from its start" in falls_back(world, log)


def test_a_path_the_move_guard_refuses_is_planned_afresh(world):
    first_lookat(world)
    world.body.refuse = True
    v, log = session(world)
    v._scan_lookat()
    assert "the move guard refuses its path: half_arm_1_link 5.0 cm" in falls_back(world, log)


def test_a_box_the_kept_path_now_comes_too_near_is_planned_afresh(world, monkeypatch):
    first_lookat(world)
    real = av.fridge_boxes

    def nearer(front, cfg):  # the same boxes, the tool now 0.5 cm from the back wall
        return [{**b, "clear": 0.005} if b["name"].endswith("back") else b
                for b in real(front, cfg)]  # fmt: skip

    monkeypatch.setattr(av, "fridge_boxes", nearer)
    v, log = session(world)
    v._scan_lookat()
    assert "the tool comes 0.5 cm from fridge_peering_back" in falls_back(world, log)


def test_a_moved_front_moves_the_boxes_and_is_planned_afresh(world):
    first_lookat(world)
    front = {**FRONT, "origin": np.asarray(FRONT["origin"], dtype=float) + [0.03, 0.0, 0.0]}
    v, log = session(world, front=front)
    v._scan_lookat()
    assert "the fridge's boxes changed (fridge_peering_" in falls_back(world, log)
    assert world.cache.entry.boxes == av.fridge_boxes(front, {**tl.CFG, **BOX_CFG})  # kept anew


def test_lookat_cache_false_plans_every_time(world):
    first_lookat(world)
    v, log = session(world, lookat_cache=False)
    v._scan_lookat()
    assert world.ranks and not any("kept plan" in m for m in log.lines)


def test_stop_still_stops_a_kept_look_at(world):
    first_lookat(world)
    n = len(world.raw.executes())
    v, _ = session(world, ctx=StopCtx())
    with pytest.raises(Stopped):
        v._scan_lookat()
    assert len(world.raw.executes()) == n and world.ranks == [] and world.body.calls == []


def test_boxes_moved_measures_the_furthest_corner():
    box = dict(name="a", position=[0.0, 0.0, 0.0], rpy_deg=[0.0, 0.0, 0.0], dims=[0.2, 0.2, 0.2])
    assert lc.boxes_moved([box], [box]) == (0.0, "")
    turned = {**box, "rpy_deg": [0.0, 0.0, 1.0]}  # each corner 0.141 m off the axis
    assert lc.boxes_moved([box], [turned])[0] == pytest.approx(
        2 * 0.1 * math.sqrt(2) * math.sin(math.radians(0.5))
    )
    grown = {**box, "dims": [0.22, 0.2, 0.2]}
    assert lc.boxes_moved([box], [grown]) == (pytest.approx(0.01), "a")
    assert math.isinf(lc.boxes_moved([box], [{**box, "name": "b"}])[0])
