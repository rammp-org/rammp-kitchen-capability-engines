"""The can's push and raise followed ahead (shelf_grab.presolve_ahead, the can's warm while the
arm moves out): the grasp from the same joints takes it instead of solving again; from elsewhere,
or for another target, it solves as before."""

import sys
import types

import numpy as np
import pytest
from fridge_peering_mode import pre_grasp
from fridge_peering_mode import shelf_grab as sg
from test_shelf_grab import CAN, CFG, Arm, Ctx, _wrist, fake_libs, near


class Stop(Exception):
    pass


@pytest.fixture
def rig(monkeypatch):
    arm = Arm()
    libs = fake_libs(arm)
    grasp = libs[0]
    grasp.HYBRID_STANDOFFS_M = (0.08, 0.06, 0.04)
    grasp.PRE_SEEDS, grasp.PRE_MAX_CHANGE_DEG = 24, 100.0
    grasp.PRE_LIMIT_DEG = np.full(7, np.inf)
    grasp.can_targets = lambda c, yaw: (None, np.asarray(c) + [0.04, 0, 0], None, np.eye(3))
    solved = []
    monkeypatch.setitem(sys.modules, "grab_container", types.SimpleNamespace(
        grasp=grasp, route_check=None, stream=None))  # fmt: skip
    monkeypatch.setattr(sg, "tool_model", lambda urdf: "model")
    monkeypatch.setattr(sg, "_HERE", [])
    monkeypatch.setattr(pre_grasp, "wrist", lambda *a: solved.append(a[4]) or _wrist(-30.0, -20.0))
    arm.robot_description = lambda: "<robot/>"
    return arm, libs, solved


def grasp_from(arm, libs, q):
    """grab_selected from q, stopped right after its presolve: (its answer, seconds)."""
    arm.q = np.asarray(q, dtype=float)
    here, got = sg.presolve_here(), []

    def presolve(*a, **k):
        got.append(here(*a, **k))
        raise Stop()

    presolve.here = True
    with pytest.raises(Stop):
        sg.grab_selected(CAN, front=near(0.1), cfg=CFG, arm=arm, ctx=Ctx(), log=lambda s: None,
                         execute=True, libs=libs, presolve=presolve)  # fmt: skip
    return got[0]


def test_the_grasp_from_the_move_outs_end_takes_the_follow_solved_ahead(rig):
    arm, libs, solved = rig
    q_pre = np.full(7, 0.2)
    assert sg.presolve_ahead(CAN, near(0.1), CFG, q_pre, "<robot/>", libs=libs) == ""
    assert len(solved) == 1 and np.allclose(solved[0], q_pre)
    assert not arm.events or all(e[0] != "grab" for e in arm.events)  # nothing ran
    (first, *_), _ = grasp_from(arm, libs, q_pre + 0.001)  # the arm ended 0.06 deg off
    assert len(solved) == 1  # not solved again
    assert np.allclose(first[0], q_pre + 0.001)  # the pre-grasp: the arm's own joints
    assert first[2] == _wrist(-30.0, -20.0)


def test_from_further_off_or_for_another_can_it_solves_again(rig):
    arm, libs, solved = rig
    q_pre = np.full(7, 0.2)
    sg.presolve_ahead(CAN, near(0.1), CFG, q_pre, "<robot/>", libs=libs)
    grasp_from(arm, libs, q_pre + 0.01)
    assert len(solved) == 2
    grasp_from(arm, libs, q_pre + 0.01)  # a Retry from there: the last grasp's
    assert len(solved) == 2


def test_a_retry_from_the_same_place_takes_the_last_grasps_follow(rig):
    arm, libs, solved = rig
    grasp_from(arm, libs, np.full(7, 0.3))
    grasp_from(arm, libs, np.full(7, 0.3))
    assert len(solved) == 1


def test_the_constants_are_put_back_after_solving_ahead(rig):
    arm, libs, solved = rig
    before = libs[0].HYBRID_RAISE_M, libs[0].CAN_DEPTH_M
    sg.presolve_ahead(CAN, near(0.1), CFG, np.zeros(7), "<robot/>", libs=libs)
    assert (libs[0].HYBRID_RAISE_M, libs[0].CAN_DEPTH_M) == before


def test_the_push_and_raise_checked_ahead_are_not_checked_again_at_the_grasp(rig):
    from fridge_peering_mode import body_layers
    from fridge_peering_mode import move_guard as mg

    arm, libs, solved = rig
    checked = []

    def body(q):
        checked.append(len(q))
        return body_layers.PathCheck(True, "", 0.5, "", 0.5, "", len(q), 0.5, "", 0.0, 0.5)

    guard = mg.MoveGuard(types.SimpleNamespace(info=lambda s: None, warning=lambda s: None),
                         measure=body)  # fmt: skip
    q_pre = np.full(7, 0.2)
    sg.presolve_ahead(CAN, near(0.1), CFG, q_pre, "<robot/>", libs=libs, measure=guard.measure)
    assert len(checked) == 2  # the push and the raise, in the warm
    (first, *_), _ = grasp_from(arm, libs, q_pre)
    w = first[2]
    for k in ("push", "raise"):  # body_check_streams' checks, as the grasp makes them
        guard.check(np.asarray(w[k][1], dtype=float), f"grab: the {k}", "stream")
    assert len(checked) == 2 and guard.permits == 2  # taken as checked ahead; both may open
