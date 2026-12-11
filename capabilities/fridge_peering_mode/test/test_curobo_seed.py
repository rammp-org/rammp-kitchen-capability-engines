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
            # Inflated spheres saw d0 < 4.5 cm so forearm_need relaxed to 2.8 cm and returned ok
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


def test_container_direct_stream_drops_to_brim_level_then_streams_straight_in():
    from fridge_peering_mode.strategies import container as ct
    from scipy.spatial.transform import Rotation

    events = []
    p_cur = [np.array([0.78, -0.22, 0.42])]  # photo pose: 10 cm above brim, ~24 cm back
    R_grasp = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    p_grasp = np.array([1.02, -0.23, 0.32])

    class _FakeArm:
        def raw_joints(self):
            return np.zeros(7)

        def get_state(self):
            return {"ee_pos": p_cur[0].tolist()}

        def gripper(self, pos, **_k):
            events.append(("gripper", pos))

        def gripper_state(self):
            return types.SimpleNamespace(position=0.60)

        def check_path(self, q, label, kind):
            events.append(("check_path", label, kind, len(q)))

    class _FakeFillet:
        def __init__(self, p0, corner, p1):
            self.p0, self.corner, self.p1 = np.asarray(p0, float), corner, np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    def _fake_stream_move(arm, path, quat, speed, label, log, rot_speed=0.15):
        events.append(("stream", label, path.p0.copy(), path.p1.copy(), speed))
        p_cur[0] = path.p1.copy()
        return {"length_m": path.length}

    fake_grasp = types.SimpleNamespace(
        Abort=RuntimeError,
        GRIP_OPEN=0.35,
        GRIP_CLOSE=1.0,
        GRIP_SETTLE_S=2.0,
        GRIP_FORCE=0.5,
        GRIP_SPEED=1.0,
        HYBRID_RAISE_STOP_FORCE_N=20.0,
        grasp_targets=lambda pt, yaw: (
            p_grasp - [0.08, 0, 0],
            p_grasp,
            p_grasp + [0, 0, 0.02],
            R_grasp,
        ),
    )
    fake_stream = types.SimpleNamespace(
        Abort=RuntimeError,
        MAX_PATH_M=0.35,
        STOP_FORCE_N=12.0,
        FilletPath=_FakeFillet,
        tool_state=lambda arm: (p_cur[0].copy(), Rotation.from_matrix(R_grasp), np.zeros(3)),
        stream_move=_fake_stream_move,
    )

    strat = ct.ContainerStrategy(
        detector=types.SimpleNamespace(),
        execute=True,
        libs=lambda: (fake_grasp, None, fake_stream),
        robot_description=lambda: "",
    )
    strat._predict_stream_segment = lambda *_a, **_k: np.zeros((5, 7))
    ctx = types.SimpleNamespace(
        checkpoint=lambda: None,
        progress=lambda *_a, **_k: None,
    )
    arm = _FakeArm()
    item = types.SimpleNamespace(item_id="food_container_1", cls="food container")
    front = {
        "origin": np.array([0.85, 0.0, 0.30]),
        "normal": np.array([1.0, 0.0, 0.0]),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    }
    held_called = []
    out = strat._direct_stream(
        fake_grasp,
        fake_stream,
        item,
        front,
        ct.PARAMS,
        arm,
        ctx,
        lambda _s: None,
        True,
        p_grasp,
        0.0,
        0.02,
        lambda: held_called.append(True),
    )
    assert out["route"] == "direct_stream"
    assert held_called == [True]
    # 3 MoveGuard stream permits before any motion
    checks = [e for e in events if e[0] == "check_path"]
    assert len(checks) == 3 and all(e[2] == "stream" for e in checks)
    # Exact motion sequence: open -> level -> push in -> close -> raise
    streams = [e for e in events if e[0] == "stream"]
    assert [s[1] for s in streams] == ["brim: level", "brim: push in", "brim: raise"]
    # Step 1 ends at exact brim height (z == p_grasp[2]), laterally aligned (y == p_grasp[1])
    p_level = streams[0][3]
    assert np.isclose(p_level[2], p_grasp[2])
    assert np.isclose(p_level[1], p_grasp[1])
    # Step 2 streams straight horizontally into p_grasp
    assert np.allclose(streams[1][2], p_level)
    assert np.allclose(streams[1][3], p_grasp)
    # Step 3 lifts straight up 2 cm
    assert np.allclose(streams[2][3], p_grasp + np.array([0.0, 0.0, 0.02]))


def test_can_direct_stream_stays_clear_of_cup_then_streams_straight_in():
    from fridge_peering_mode import shelf_grab as sg
    from scipy.spatial.transform import Rotation

    events = []
    p_cur = [np.array([0.74, 0.10, 0.50])]  # photo pose: 6 cm above cup, 17 cm back from p_grasp
    R_grasp = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    p_grasp = np.array([0.911, 0.11, 0.44])

    class _FakeArm:
        def raw_joints(self):
            return np.zeros(7)

        def robot_description(self):
            return ""

        def get_state(self):
            return {"ee_pos": p_cur[0].tolist()}

        def gripper(self, pos, **_k):
            events.append(("gripper", pos))

        def check_path(self, q, label, kind):
            events.append(("check_path", label, kind))

    class _FakeFillet:
        def __init__(self, p0, corner, p1):
            self.p0, self.corner, self.p1 = np.asarray(p0, float), corner, np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    def _fake_stream_move(arm, path, quat, speed, label, log, rot_speed=0.15):
        events.append(("stream", label, path.p0.copy(), path.p1.copy()))
        p_cur[0] = path.p1.copy()
        return {"length_m": path.length}

    fake_grasp = types.SimpleNamespace(
        Abort=RuntimeError,
        CAN_GRIP_OPEN=0.0,
        GRIP_OPEN=0.35,
        GRIP_CLOSE=1.0,
        GRIP_SETTLE_S=2.0,
        GRIP_FORCE=0.5,
        GRIP_SPEED=1.0,
        HYBRID_RAISE_STOP_FORCE_N=20.0,
        can_targets=lambda c, yaw: (
            p_grasp - [0.08, 0, 0],
            p_grasp,
            p_grasp + [0, 0, 0.01],
            R_grasp,
        ),
    )
    fake_stream = types.SimpleNamespace(
        Abort=RuntimeError,
        MAX_PATH_M=0.35,
        STOP_FORCE_N=12.0,
        FilletPath=_FakeFillet,
        tool_state=lambda arm: (p_cur[0].copy(), Rotation.from_matrix(R_grasp), np.zeros(3)),
        stream_move=_fake_stream_move,
    )
    orig_pred = sg._predict_can_stream_segment
    sg._predict_can_stream_segment = lambda *_a, **_k: np.zeros((5, 7))
    try:
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *_a, **_k: None)
        item = types.SimpleNamespace(item_id="cup_1", cls="cup")
        held_called = []
        out = sg._direct_can_stream(
            item,
            sg.PARAMS,
            _FakeArm(),
            ctx,
            lambda _s: None,
            True,
            fake_grasp,
            fake_stream,
            np.array([0.866, 0.11, 0.449]),
            0.0,
            0.01,
            lambda: held_called.append(True),
        )
    finally:
        sg._predict_can_stream_segment = orig_pred

    assert out["route"] == "direct_stream"
    assert held_called == [True]
    # Opened wide (0.0) BEFORE any motion
    grips = [e for e in events if e[0] == "gripper"]
    assert grips[0] == ("gripper", 0.0) and grips[1] == ("gripper", 1.0)
    streams = [e for e in events if e[0] == "stream"]
    assert [s[1] for s in streams] == ["level", "push", "raise"]
    # p_level is >= 12 cm back from p_grasp and at exact grasp Z/Y
    p_level = streams[0][3]
    assert p_grasp[0] - p_level[0] >= 0.12 - 1e-6
    assert np.isclose(p_level[2], p_grasp[2]) and np.isclose(p_level[1], p_grasp[1])
    assert np.allclose(streams[1][3], p_grasp)


def test_direct_level_stream_relaxes_midpath_tracking_only_for_level_on_brim_and_can():
    from fridge_peering_mode import shelf_grab as sg
    from fridge_peering_mode.strategies import container as ct
    from scipy.spatial.transform import Rotation

    R_grasp = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    class _FakeArm:
        def __init__(self, p_ref):
            self._p = p_ref

        def raw_joints(self):
            return np.zeros(7)

        def robot_description(self):
            return ""

        def get_state(self):
            return {"ee_pos": self._p[0].tolist()}

        def gripper(self, pos, **_k):
            pass

        def check_path(self, q, label, kind):
            pass

    class _FakeFillet:
        def __init__(self, p0, corner, p1):
            self.p0, self.corner, self.p1 = np.asarray(p0, float), corner, np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    def _make_stream(p_ref, seen):
        fs = types.SimpleNamespace(
            Abort=RuntimeError,
            MAX_PATH_M=0.35,
            STOP_FORCE_N=12.0,
            STOP_TRACK_M=0.015,
            STOP_TRACK_DEG=10.0,
            FilletPath=_FakeFillet,
            tool_state=lambda arm: (p_ref[0].copy(), Rotation.from_matrix(R_grasp), np.zeros(3)),
        )

        def _stream_move(arm, path, quat, speed, label, log, rot_speed=0.15):
            seen[label] = (speed, rot_speed, fs.STOP_TRACK_M, fs.STOP_TRACK_DEG, fs.STOP_FORCE_N)
            p_ref[0] = path.p1.copy()
            return {"length_m": path.length}

        fs.stream_move = _stream_move
        return fs

    # 1. Container brim direct stream
    p_cur = [np.array([0.72, -0.02, 0.38])]
    p_grasp = np.array([0.92, -0.02, 0.27])
    seen_brim = {}
    fs_brim = _make_stream(p_cur, seen_brim)
    fake_grasp = types.SimpleNamespace(
        Abort=RuntimeError,
        CAN_GRIP_OPEN=0.0,
        GRIP_OPEN=0.35,
        GRIP_CLOSE=1.0,
        GRIP_SETTLE_S=2.0,
        GRIP_FORCE=0.5,
        GRIP_SPEED=1.0,
        HYBRID_RAISE_STOP_FORCE_N=20.0,
        grasp_targets=lambda p, yaw: (p - [0.08, 0, 0], p, p + [0, 0, 0.02], R_grasp),
        can_targets=lambda c, yaw: (
            p_grasp - [0.08, 0, 0],
            p_grasp,
            p_grasp + [0, 0, 0.01],
            R_grasp,
        ),
    )
    strat = ct.ContainerStrategy(
        detector=types.SimpleNamespace(),
        execute=True,
        libs=lambda: (fake_grasp, None, fs_brim),
        robot_description=lambda: "",
    )
    strat._predict_stream_segment = lambda *_a, **_k: np.zeros((5, 7))
    ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *_a, **_k: None)
    front = {
        "origin": np.array([0.85, 0.0, 0.30]),
        "normal": np.array([1.0, 0.0, 0.0]),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    }
    strat._direct_stream(
        fake_grasp,
        fs_brim,
        types.SimpleNamespace(item_id="food_container_1", cls="food container"),
        front,
        ct.PARAMS,
        _FakeArm(p_cur),
        ctx,
        lambda _s: None,
        True,
        p_grasp,
        0.0,
        0.02,
        lambda: None,
    )
    assert seen_brim["brim: level"] == (
        sg.LEVEL_STREAM_SPEED_MPS,
        sg.LEVEL_STREAM_ROT_SPEED_RADPS,
        sg.LEVEL_STOP_TRACK_M,
        sg.LEVEL_STOP_TRACK_DEG,
        12.0,
    )
    assert seen_brim["brim: push in"][2:4] == (0.015, 10.0)
    assert seen_brim["brim: raise"][2:4] == (0.015, 10.0)
    assert (fs_brim.STOP_TRACK_M, fs_brim.STOP_TRACK_DEG) == (0.015, 10.0)

    # 2. Can / plain-cup direct stream
    p_cur2 = [np.array([0.74, 0.10, 0.50])]
    p_grasp = np.array([0.911, 0.11, 0.44])
    seen_can = {}
    fs_can = _make_stream(p_cur2, seen_can)
    orig_pred = sg._predict_can_stream_segment
    sg._predict_can_stream_segment = lambda *_a, **_k: np.zeros((5, 7))
    try:
        sg._direct_can_stream(
            types.SimpleNamespace(item_id="can_1", cls="can"),
            sg.PARAMS,
            _FakeArm(p_cur2),
            ctx,
            lambda _s: None,
            True,
            fake_grasp,
            fs_can,
            np.array([0.866, 0.11, 0.449]),
            0.0,
            0.01,
            lambda: None,
        )
    finally:
        sg._predict_can_stream_segment = orig_pred
    assert seen_can["level"] == (
        sg.LEVEL_STREAM_SPEED_MPS,
        sg.LEVEL_STREAM_ROT_SPEED_RADPS,
        sg.LEVEL_STOP_TRACK_M,
        sg.LEVEL_STOP_TRACK_DEG,
        12.0,
    )
    assert seen_can["push"][2:4] == (0.015, 10.0)
    assert seen_can["raise"][2:4] == (0.015, 10.0)
    assert (fs_can.STOP_TRACK_M, fs_can.STOP_TRACK_DEG) == (0.015, 10.0)


def test_nearest_50_brim_detection_rejects_outliers_and_averages_3_frames():
    """LocalBrim.detect uses microwave_grab's 5x5 median/MAD + 50-nearest depth pixels
    across 3 agreeing frames (mask IoU >= 0.80) with exact TF."""
    import types

    from fridge_peering_mode.strategies import WristFrame
    from fridge_peering_mode.strategies import container as ct

    H, W = 60, 80
    mask = np.zeros((H, W), dtype=bool)
    mask[20:40, 20:60] = True  # 800 px, centerline at x = 39.5
    depth = np.full((H, W), 0.65, dtype=np.float32)  # back wall
    depth[22:32, 34:46] = 0.30  # 120 px front brim lip in central band
    depth[25, 39] = 0.21  # isolated near spike -> rejected by 5x5 median/MAD
    depth[22:34, 21:27] = 0.26  # side-edge specular reflection -> ignored by central 50% band

    ys, xs, stats = ct.select_depth_pixels(depth, mask)
    assert len(xs) == ct.NEAREST_POINTS
    assert stats["center_band"] is True
    assert np.allclose(depth[ys, xs], 0.30)
    assert stats["depth_outliers_px"] >= 1

    # Camera optical frame: +z forward (arm +x), +x right (arm -y), +y down (arm -z)
    R_S_cam = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_S_cam = np.eye(4)
    T_S_cam[:3, :3] = R_S_cam
    T_S_cam[:3, 3] = np.array([0.40, 0.0, 0.45])
    K = np.array([[500.0, 0.0, 40.0], [0.0, 500.0, 30.0], [0.0, 0.0, 1.0]])

    class _FakeTensor:
        def __init__(self, arr):
            self._a = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self._a

        def tolist(self):
            return self._a.tolist()

        def __getitem__(self, idx):
            return _FakeTensor(self._a[idx])

        def __float__(self):
            return float(self._a)

        def __len__(self):
            return len(self._a)

    class _FakeBoxes:
        def __init__(self):
            self.cls = _FakeTensor([0])
            self.conf = _FakeTensor([0.92])

        def __len__(self):
            return 1

    class _FakeModel:
        def __init__(self):
            self.calls = 0

        def predict(self, bgr, **_kw):
            self.calls += 1
            m = mask.copy()
            if self.calls == 2:
                # 2nd frame shifts mask far away -> IoU reset -> must gather 3 fresh agreeing frames
                m[:] = False
                m[0:10, 0:10] = True
            res = types.SimpleNamespace(
                names={0: "grabber"},
                boxes=_FakeBoxes(),
                masks=types.SimpleNamespace(data=_FakeTensor(m[None, :, :].astype(np.float32))),
            )
            return [res]

    class _FakeWrist:
        def __init__(self):
            self._n = 0
            self.exact_calls = 0
            self.shown = []

        def latest_stamp_ns(self):
            return 100

        def latest(self, *, exact_tf=False):
            if exact_tf:
                self.exact_calls += 1
            self._n += 1
            d_frame = depth.copy()
            if self._n == 3:
                # 3rd frame simulates a +12 cm back-wall depth dropout -> rejected by 3D gate
                d_frame[22:32, 34:46] = 0.42
            return WristFrame(
                color=np.zeros((H, W, 3), dtype=np.uint8),
                depth=d_frame,
                K=K.copy(),
                K_depth=K.copy(),
                T_S_cam=T_S_cam.copy(),
                stamp_ns=100 + self._n * 10,
            )

        def show_mask(self, m, label="", clipped=False, hold_s=6.0):
            self.shown.append((label, clipped))

    loader = ct.BrimModelLoader(load_fn=lambda log=None: _FakeModel())
    brim_det = ct.LocalBrim(loader=loader)
    wrist = _FakeWrist()
    brim_det.set_wrist(wrist)
    logs = []
    got = brim_det.detect(0.0, lambda: None, logs.append)

    assert wrist.exact_calls >= 4  # frame 1 + reset frame 2 + 3 agreeing frames
    assert got.evidence["method"] == "nearest_50"
    assert got.evidence["frames"] == 3
    assert got.evidence["iou_min"] >= ct.LOCAL_BRIM_MASK_IOU
    # Depth 0.30 m along camera +z (+x in arm_mount) from t_cam.x=0.40 -> edge.x == 0.70
    assert abs(got.edge[0] - 0.70) < 0.005
    assert np.allclose(got.point_facing(15.0), got.edge)
    assert any("nearest-50" in s for s in logs)


def test_direct_can_stream_picks_angled_yaw_to_avoid_wrist_singularity_and_wall():
    """When 0 deg puts J6 on the wrist singularity (like cup_2 on snorlax), _direct_can_stream
    searches 0/±10/±20/±30 deg and selects an angled approach with clean |J6| and wall clearance."""
    import math
    import types

    from fridge_peering_mode import shelf_grab as sg
    from scipy.spatial.transform import Rotation

    # Fridge front along +x, origin at (0.85, 0.15, 0.35), inner walls at y = 0.15 ± 0.184
    front = {
        "origin": [0.85, 0.15, 0.35],
        "R": [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        "normal": [1.0, 0.0, 0.0],
        "width": 0.4477,
        "height": 0.8262,
        "depth": 0.3683,
    }
    centre = np.array([0.92, 0.25, 0.45])  # near left wall (lat = +0.10 m)
    p_cur = [np.array([0.65, 0.20, 0.50])]

    def _can_targets(c, yaw_deg):
        y = math.radians(yaw_deg)
        u = np.array([math.cos(y), math.sin(y), 0.0])
        s = np.array([-math.sin(y), math.cos(y), 0.0])
        R = np.column_stack([s, np.array([0.0, 0.0, 1.0]), u])
        p_g = np.asarray(c, dtype=float) + 0.045 * u
        return p_g - 0.08 * u, p_g, p_g + [0, 0, 0.01], R

    class _FakeGuard:
        def measure(self, q_seg, remember=False):
            return types.SimpleNamespace(ok=True, person_m=0.15, forearm_m=0.18, seat_m=0.20)

    class _FakeArm:
        guard = _FakeGuard()

        def raw_joints(self):
            return np.zeros(7)

        def robot_description(self):
            return "<robot/>"

        def check_path(self, *_a, **_k):
            return None

        def gripper(self, *_a, **_k):
            return None

    class _FakeFillet:
        def __init__(self, p0, _mid, p1):
            self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    def _fake_stream_move(arm, path, quat, speed, label, log, rot_speed=0.25):
        p_cur[0] = np.asarray(path.p1, dtype=float).copy()
        return {"ok": True}

    def _fake_pred(_urdf, q0, p0, R0, p1, R1, n_steps=12):
        # Simulate J6 = 1 deg singularity when approaching straight-on (yaw ~ 0),
        # and clean J6 = 20 deg when approaching at >= 15 deg angle.
        yaw_deg = abs(math.degrees(math.atan2(float(R1[1, 2]), float(R1[0, 2]))))
        j6 = math.radians(1.0 if yaw_deg < 15.0 else 20.0)
        qs = np.zeros((n_steps + 1, 7))
        qs[:, 5] = j6
        return qs

    fake_grasp = types.SimpleNamespace(
        Abort=RuntimeError,
        CAN_GRIP_OPEN=0.0,
        GRIP_CLOSE=1.0,
        GRIP_SETTLE_S=2.0,
        GRIP_FORCE=0.5,
        GRIP_SPEED=1.0,
        HYBRID_RAISE_STOP_FORCE_N=20.0,
        can_targets=_can_targets,
    )
    fake_stream = types.SimpleNamespace(
        Abort=RuntimeError,
        MAX_PATH_M=0.35,
        STOP_FORCE_N=12.0,
        FilletPath=_FakeFillet,
        tool_state=lambda arm: (p_cur[0].copy(), Rotation.from_matrix(np.eye(3)), np.zeros(3)),
        stream_move=_fake_stream_move,
    )
    orig_pred = sg._predict_can_stream_segment
    sg._predict_can_stream_segment = _fake_pred
    try:
        ctx = types.SimpleNamespace(
            checkpoint=lambda: None,
            progress=lambda *_a, **_k: None,
            target=lambda *_a, **_k: None,
        )
        item = types.SimpleNamespace(item_id="cup_2", cls="cup")
        out = sg._direct_can_stream(
            item,
            sg.PARAMS,
            _FakeArm(),
            ctx,
            lambda _s: None,
            True,
            fake_grasp,
            fake_stream,
            centre,
            0.0,
            0.01,
            lambda: None,
            front=front,
        )
    finally:
        sg._predict_can_stream_segment = orig_pred

    # Must pick a POSITIVE yaw (+20 or +30 deg) to enter from fridge center away from left wall
    # AND clear the J6 wrist singularity (min_j6_deg >= 10 deg).
    assert out["approach_dyaw_deg"] in (20.0, 30.0)
    assert out["min_j6_deg"] >= 10.0


def test_direct_can_stream_closes_can_at_35pct_and_zero_force():
    """Aluminum cans close to 0.35 (35% closed) with force=0.0, speed=0.2 so they don't crush."""
    import types

    from fridge_peering_mode import shelf_grab as sg
    from scipy.spatial.transform import Rotation

    grips = []
    p_cur = [np.array([0.70, 0.0, 0.45])]
    p_grasp = np.array([0.92, 0.0, 0.45])
    R_grasp = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    class _FakeArm:
        def raw_joints(self):
            return np.zeros(7)

        def robot_description(self):
            return ""

        def gripper(self, pos, **kw):
            grips.append((pos, kw.get("force"), kw.get("speed")))

    class _FakeFillet:
        def __init__(self, p0, _mid, p1):
            self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    fake_grasp = types.SimpleNamespace(
        Abort=RuntimeError,
        CAN_GRIP_OPEN=0.0,
        CAN_GRIP_FORCE=0.0,
        CAN_GRIP_SPEED=0.2,
        GRIP_CLOSE=1.0,
        GRIP_SETTLE_S=2.0,
        GRIP_FORCE=0.5,
        GRIP_SPEED=1.0,
        HYBRID_RAISE_STOP_FORCE_N=20.0,
        can_targets=lambda c, yaw: (
            p_grasp - [0.08, 0, 0],
            p_grasp,
            p_grasp + [0, 0, 0.01],
            R_grasp,
        ),
    )
    fake_stream = types.SimpleNamespace(
        Abort=RuntimeError,
        MAX_PATH_M=0.35,
        STOP_FORCE_N=12.0,
        FilletPath=_FakeFillet,
        tool_state=lambda arm: (p_cur[0].copy(), Rotation.from_matrix(R_grasp), np.zeros(3)),
        stream_move=lambda arm, path, *_a, **_k: (
            p_cur.__setitem__(0, path.p1.copy()) or {"length_m": path.length}
        ),
    )
    ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *_a, **_k: None)
    sg._direct_can_stream(
        types.SimpleNamespace(item_id="can_1", cls="can"),
        sg.PARAMS,
        _FakeArm(),
        ctx,
        lambda _s: None,
        True,
        fake_grasp,
        fake_stream,
        np.array([0.875, 0.0, 0.45]),
        0.0,
        0.01,
        lambda: None,
    )
    assert grips[0][0] == 0.0
    assert grips[1] == (0.35, 0.0, 0.2)


def test_lookat_attempts_exits_early_on_first_roomy_5cm_candidate():
    """_lookat_attempts tries 0 cm, then +left (cand 4) in the 5 cm tier, and yields immediately
    without evaluating the other 11 candidates or wasting a cuRobo free IK call on cand 0."""
    import types

    from fridge_peering_mode import arm_views as av
    from fridge_peering_mode import level as lvl

    p0 = np.array([0.0, 0.0, 0.5])
    # 1 unshifted + 6 at 5 cm + 6 at 10 cm (matching poses.lookat_candidates)
    dirs = [
        np.array([-1, 0, 0]),
        np.array([0, 0, 1]),
        np.array([0, 0, -1]),
        np.array([0, 1, 0]),
        np.array([0, -1, 0]),
        np.array([1, 0, 0]),
    ]
    pts = [p0] + [p0 + 0.05 * d for d in dirs] + [p0 + 0.10 * d for d in dirs]
    poses_k = [(k, p, np.eye(4)) for k, p in enumerate(pts)]
    for _, p, T in poses_k:
        T[:3, 3] = p

    evaluated = []

    def _fake_rank(arm, lv, T, start, seeds, shift):
        k_hit = next(k for k, p, _ in poses_k if np.allclose(T[:3, 3], p))
        evaluated.append(k_hit)
        if k_hit == 4:
            return [lvl.Goal("J1 held", np.zeros(7), 0.071, 0.4, shift, True)], []
        return [], ["forearm too close"]

    dummy = types.SimpleNamespace(
        home_joints=np.zeros(7),
        lookat_seed=np.zeros(7),
        _ctx=types.SimpleNamespace(checkpoint=lambda: None),
        _arm=types.SimpleNamespace(),
        _log=types.SimpleNamespace(info=lambda _s: None),
        lookat_ranked=[],
    )
    orig = lvl.rank_goals
    lvl.rank_goals = _fake_rank
    try:
        gen = av._ArmMoves._lookat_attempts(dummy, None, poses_k, np.zeros(7))
        k, _p, _T, goals, curobo_ik = next(gen)
    finally:
        lvl.rank_goals = orig

    assert k == 4
    assert curobo_ik is False
    assert len(goals) == 1 and goals[0].roomy
    # Only candidate 0 and candidate 4 were evaluated (not all 13!)
    assert evaluated == [0, 4]


def test_ensure_can_grasp_populates_dev_grasp_without_pr142(monkeypatch):
    """When grab_container.grasp is dev's (no CAN_DEPTH_M / can_targets from PR #142),
    shelf_grab._ensure_can_grasp fills in the exact PR #142 can constants and can_targets so
    can_pre_pose and direct can streaming succeed without AttributeError."""
    from fridge_peering_mode import shelf_grab as sg

    dev_grasp = types.SimpleNamespace(
        APPROACH_TILT_DEG=80.0,
        STANDOFF_M=0.10,
        RAISE_M=0.06,
        HYBRID_STANDOFFS_M=(0.08, 0.06, 0.04),
    )
    sg._ensure_can_grasp(dev_grasp)
    assert dev_grasp.CAN_DEPTH_M == 0.061
    assert dev_grasp.CAN_LATERAL_M == -0.021
    assert dev_grasp.CAN_FINGER_ROLL_DEG == 0.0
    assert dev_grasp.CAN_GRIP_OPEN == 0.0
    assert dev_grasp.CAN_GRIP_FORCE == 0.0
    assert dev_grasp.CAN_GRIP_SPEED == 0.2

    centre = np.array([0.85, -0.05, 0.42])
    with sg.constants(dev_grasp, CAN_DEPTH_M=0.045, CAN_LATERAL_M=0.0):
        pre, p_grasp, p_raise, R = dev_grasp.can_targets(centre, 0.0)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    # Tool Z points 10 deg nose-down along +X; tool Y (finger separation) stays horizontal (roll=0)
    tilt = np.radians(80.0)
    assert np.allclose(R[:, 2], [np.sin(tilt), 0.0, -np.cos(tilt)], atol=1e-9)
    assert np.allclose(p_grasp, centre + 0.045 * R[:, 2], atol=1e-9)
    assert np.allclose(pre, p_grasp - 0.10 * R[:, 2], atol=1e-9)
    assert np.allclose(p_raise, p_grasp + np.array([0.0, 0.0, 0.06]), atol=1e-9)

    # can_pre_pose works end-to-end against dev_grasp
    monkeypatch.setattr(sg, "_libs", lambda: (dev_grasp, None, None, None))
    item = types.SimpleNamespace(
        item_id="can_1",
        cls="can",
        center=(0.85, -0.05, 0.42),
        size=(0.066, 0.066, 0.12),
        bottom=0.36,
        height=0.48,
    )
    front = {
        "origin": np.array([0.70, 0.0, 0.30]),
        "normal": np.array([1.0, 0.0, 0.0]),
        "R": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    }
    pre_pos, pre_R = sg.can_pre_pose(item, front, sg.PARAMS)
    assert pre_pos.shape == (3,) and pre_R.shape == (3, 3)

    # Existing PR #142 attributes are preserved untouched
    sentinel = object()
    existing = types.SimpleNamespace(CAN_DEPTH_M=0.123, can_targets=sentinel)
    sg._ensure_can_grasp(existing)
    assert existing.CAN_DEPTH_M == 0.123
    assert existing.can_targets is sentinel
