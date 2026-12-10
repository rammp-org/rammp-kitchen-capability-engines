"""Unit tests for demonstration-seeded cuRobo move-out in grab_recovery."""

from __future__ import annotations

import types

import numpy as np
from fridge_peering_mode import demo_corridors
from fridge_peering_mode import grab_recovery as gr


class _FakePlan:
    def __init__(self, success: bool, q=None, message: str = ""):
        self.success = success
        self.q = np.asarray(q, dtype=float) if q is not None else np.zeros((0, 7))
        self.message = message


class _FakeArm:
    def __init__(self, js_ok: bool = True, pose_ok: bool = True):
        self.js_ok = js_ok
        self.pose_ok = pose_ok
        self.js_calls = []
        self.pose_calls = []

    def plan_to_joints(self, q_goal, start_joints, *, seed_traj=None):
        self.js_calls.append((np.asarray(q_goal), np.asarray(start_joints), seed_traj))
        if not self.js_ok:
            return _FakePlan(False, message="HOMOTOPY_VIOLATED: blocked")
        q = np.linspace(start_joints, q_goal, 6)
        return _FakePlan(True, q=q, message="OK, max 4.2 deg from seed_traj")

    def plan_to_pose(
        self, pos, quat, start_joints, hold=0, *, preferred_joints=None, seed_traj=None
    ):
        self.pose_calls.append(
            (
                np.asarray(pos),
                np.asarray(quat),
                np.asarray(start_joints),
                preferred_joints,
                seed_traj,
            )
        )
        if not self.pose_ok:
            return _FakePlan(False, message="HOMOTOPY_VIOLATED: blocked")
        end = preferred_joints if preferred_joints is not None else start_joints
        q = np.linspace(start_joints, end, 6)
        return _FakePlan(True, q=q, message="OK, max 5.1 deg from seed_traj")


class _FakeLevel:
    def cameras(self, qs):
        qs = np.asarray(qs, dtype=float)
        out = np.repeat(np.eye(4)[None], len(qs), axis=0)
        out[:, 0, 3] = 0.25 + 0.15 * np.linspace(0.0, 1.0, len(qs))
        out[:, 2, 3] = 0.36
        return out

    def goal(self, T_k, q_seed):
        return np.asarray(q_seed, dtype=float) + 0.01, ""


class _FakePace:
    def limits(self, q_k, a_k, checkpoint=None):
        n = len(q_k) - 1
        return np.full(n, 0.2), np.full(n, 0.6)


def _harness(js_ok: bool = True, pose_ok: bool = True):
    arm = _FakeArm(js_ok=js_ok, pose_ok=pose_ok)
    logs: list[str] = []
    guard = types.SimpleNamespace(
        measure=lambda q, remember=False, checkpoint=None: types.SimpleNamespace(ok=True, why="")
    )
    v = types.SimpleNamespace(_arm=arm, _level=_FakeLevel(), _T_cam_G=np.eye(4), _world=None)
    a = types.SimpleNamespace(
        _v=v,
        _log=types.SimpleNamespace(info=logs.append, warning=logs.append),
        guard=guard,
        _cfg={},
    )
    rec = gr.Recovering()
    rec.a = a
    return rec, arm, logs


def test_plan_curobo_route_seeds_plan_to_joints_from_demo_corridor():
    rec, arm, logs = _harness(js_ok=True)
    q0 = np.asarray(demo_corridors.DEMO_TOP_CAN_FULL_Q[0], dtype=float)
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.45, 0.0, 0.37]  # mid-height -> top_can demo corridor
    item = types.SimpleNamespace(item_id="soda_can")

    route = rec._plan_curobo_route(
        item, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), _FakePace(), lambda: None
    )
    assert route is not None and route.path is not None
    assert len(arm.js_calls) == 1
    q_goal, start, seed_traj = arm.js_calls[0]
    assert seed_traj is not None and seed_traj.ndim == 2 and seed_traj.shape[1] == 7
    assert len(seed_traj) >= 10
    assert np.allclose(seed_traj[-1], q_goal)
    assert any("demo-seeded" in m for m in logs)


def test_plan_curobo_route_falls_back_to_pose_with_seed_and_preferred_joints():
    rec, arm, logs = _harness(js_ok=False, pose_ok=True)
    q0 = np.asarray(demo_corridors.DEMO_MID_CONTAINER_FULL_Q[0], dtype=float)
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.45, 0.0, 0.30]  # low height -> mid_container demo corridor
    item = types.SimpleNamespace(item_id="food_container")

    route = rec._plan_curobo_route(
        item, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), _FakePace(), lambda: None
    )
    assert route is not None and route.path is not None
    assert len(arm.js_calls) == 1
    assert len(arm.pose_calls) == 1
    _, _, _, preferred_joints, seed_traj = arm.pose_calls[0]
    assert seed_traj is not None and len(seed_traj) >= 10
    assert preferred_joints is not None and np.allclose(preferred_joints, seed_traj[-1])


def test_plan_curobo_route_returns_none_when_both_refuse_homotopy():
    rec, arm, logs = _harness(js_ok=False, pose_ok=False)
    q0 = np.asarray(demo_corridors.DEMO_TOP_CUP_FULL_Q[0], dtype=float)
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.45, 0.0, 0.45]  # high height -> top_cup demo corridor
    item = types.SimpleNamespace(item_id="blue_cup")

    route = rec._plan_curobo_route(
        item, q0, np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), _FakePace(), lambda: None
    )
    assert route is None
    assert any("HOMOTOPY_VIOLATED" in m for m in logs)
