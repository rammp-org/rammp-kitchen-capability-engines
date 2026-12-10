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


def test_plan_curobo_route_refuses_when_world_push_fails():
    rec, arm, logs = _harness(js_ok=True)
    rec.a._v._world = types.SimpleNamespace(push=lambda boxes, label: False)
    rec.a._cfg = {
        "obstacle_body_depth_m": 0.45,
        "obstacle_wall_m": 0.02,
        "obstacle_cabinet_gap_m": 0.03,
        "obstacle_cabinet_wall_m": 0.04,
        "obstacle_cabinet_top_m": 0.06,
        "obstacle_cabinet_front_m": 0.05,
        "model_door": False,
        "arm_left_wall_y_m": 0.30,
    }
    front = {
        "origin": np.array([0.85, 0.0, 0.30]),
        "normal": np.array([1.0, 0.0, 0.0]),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        "width": 0.45,
        "height": 0.80,
    }
    q0 = np.asarray(demo_corridors.DEMO_TOP_CAN_FULL_Q[0], dtype=float)
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.45, 0.0, 0.37]
    route = rec._plan_curobo_route(
        types.SimpleNamespace(item_id="soda_can"),
        q0,
        np.eye(4),
        T_pre,
        np.array([1.0, 0.0, 0.0]),
        _FakePace(),
        lambda: None,
        front=front,
    )
    assert route is None
    assert len(arm.js_calls) == 0 and len(arm.pose_calls) == 0


def test_chair_guard_boxes_excluded_from_fridge_boxes_and_clamped_outside_opening():
    from fridge_peering_mode import obstacles

    cfg = {
        "obstacle_body_depth_m": 0.45,
        "obstacle_wall_m": 0.02,
        "obstacle_cabinet_gap_m": 0.03,
        "obstacle_cabinet_wall_m": 0.04,
        "obstacle_cabinet_top_m": 0.06,
        "obstacle_cabinet_front_m": 0.05,
        "model_door": False,
        "arm_left_wall_y_m": 0.30,
        "approach_forearm_box_m": [0.05, -0.30, 0.30, 0.20, 0.10, 0.08],
        "curobo_forearm_obstacle": True,
    }
    # Chair parked 20 cm right of fridge -> opening left edge is at y = 0.20 + 0.225 = 0.425 m
    front = {
        "origin": np.array([0.85, 0.20, 0.30]),
        "normal": np.array([1.0, 0.0, 0.0]),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        "width": 0.45,
        "height": 0.80,
    }
    f_names = {b["name"] for b in obstacles.fridge_boxes(front, cfg)}
    assert "fridge_peering_arm_left_wall" not in f_names
    assert "fridge_peering_forearm_0" not in f_names
    assert "fridge_peering_lap_guard" not in f_names

    guards = {b["name"]: b for b in obstacles.curobo_guard_boxes(front, cfg)}
    assert set(guards) == {
        "fridge_peering_arm_left_wall",
        "fridge_peering_forearm_0",
        "fridge_peering_lap_guard",
    }
    wall = guards["fridge_peering_arm_left_wall"]
    wall_inner_y = wall["position"][1] - wall["dims"][1] / 2.0
    assert wall_inner_y >= 0.425 + 0.019  # clamped outside the fridge opening's left edge


def test_move_guard_does_not_fast_accept_relaxed_sphere_forearm():
    from fridge_peering_mode import body_layers
    from fridge_peering_mode.move_guard import MoveGuard

    called_pybullet = []

    class _FakeSph:
        def check_path(self, q, person_m, seat_m, forearm=(), forearm_goal_m=0.045):
            # Inflated spheres saw d0 < 4.5 cm so forearm_need relaxed to 2.8 cm and returned ok=True
            return types.SimpleNamespace(
                ok=True,
                person_m=0.20,
                seat_m=0.20,
                forearm_m=0.029,
                forearm_need=0.028,
                forearm_start_m=0.033,
                person_where="",
                seat_where="",
                forearm_where="",
                why="",
            )

    mg = MoveGuard(
        log=types.SimpleNamespace(info=lambda _s: None, warning=lambda _s: None),
        person_m=0.10,
        seat_m=0.02,
        forearm=[body_layers.Box("forearm_0", np.zeros(3), np.ones(3) * 0.1)],
        forearm_goal_m=0.045,
    )
    mg._sphere_checker = _FakeSph()
    mg._sim = object()
    orig = body_layers.check_path
    try:
        def _fake_pb(q, sim, person_m, seat_m, forearm=(), forearm_goal_m=0.045, checkpoint=None):
            called_pybullet.append(True)
            return types.SimpleNamespace(
                ok=False,
                person_m=0.20,
                seat_m=0.20,
                forearm_m=0.040,
                forearm_need=0.045,
                forearm_start_m=0.048,
                person_where="",
                seat_where="",
                forearm_where="forearm_0",
                why="forearm 4.0 cm < 4.5 cm",
            )

        body_layers.check_path = _fake_pb
        got = mg._check(np.zeros((2, 7)))
        assert called_pybullet == [True]
        assert not got.ok
    finally:
        body_layers.check_path = orig
