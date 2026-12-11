"""level.py and kin.py on the chair's arm model (gen_1_5_arm.urdf, a copy of grab_container's)
and its calibrated wrist camera: the look-at from home keeps the camera's horizon level."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from fridge_peering_mode import kin, level, obstacles, poses

URDF = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])
FRONT_O = np.array([0.765, 0.160, 0.270])  # the chair's front, 12-08
UP = np.array([0.0, 0.0, 1.0])


def _quat(x, y, z, w):
    x, y, z, w = np.array([x, y, z, w]) / np.linalg.norm([x, y, z, w])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# the wrist camera's mount (rammp-deployments cameras.yaml, 2026-11-20) and OAK body -> optical
T_EE_CAM = np.eye(4)
T_EE_CAM[:3, :3] = _quat(0.5203, 0.5056, 0.4876, -0.4856) @ kin.rot_xyz(np.radians([-90, 0, -90]))
T_EE_CAM[:3, 3] = [-0.0026, 0.0633, 0.0134]
CFG = {
    "obstacles": True,
    "obstacle_body_depth_m": 0.3683,
    "obstacle_wall_m": 0.04,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    "door_open_deg": 95.0,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
}


def _front():
    n = np.array([1.0, 0, 0])
    return dict(
        origin=FRONT_O,
        R=np.column_stack([-np.cross(UP, n), -UP, n]),
        normal=n,
        width=0.448,
        height=0.838,
        depth=0.37,
    )


@dataclass
class Plan:
    success: bool
    message: str
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray


def _plan(q0, q1, n=61, T=3.0, wobble_deg=0.0):
    """A cuRobo-like path q0 -> q1 (min jerk), J7 bumped by wobble_deg mid-way (a roll wobble)."""
    s = np.linspace(0, 1, n)
    e = 10 * s**3 - 15 * s**4 + 6 * s**5
    de = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    q = q0 + e[:, None] * (q1 - q0)
    qd = de[:, None] * (q1 - q0)
    bump = np.radians(wobble_deg) * np.sin(np.pi * s) ** 2
    q[:, 6] += bump
    qd[:, 6] += np.gradient(bump, s * T)
    return Plan(True, "", s * T, q, qd)


@pytest.fixture(scope="module")
def lv():
    return level.Level(URDF, T_EE_CAM)


def _goal(lv):
    T0 = lv.cameras(HOME)[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = poses.look_at(T0[:3, 3], FRONT_O, UP), T0[:3, 3]
    return T


def test_horizon_roll_is_zero_upright_and_signed_about_the_axis():
    R = poses.look_at(np.zeros(3), np.array([1.0, 0.2, -0.3]), UP)
    assert level.horizon_roll(R)[0] == pytest.approx(0.0, abs=1e-9)
    a = np.radians(10.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert abs(np.degrees(level.horizon_roll(R @ Rz)[0])) == pytest.approx(10.0, abs=0.5)


def test_ik_reaches_the_level_look_at_from_home_on_its_branch(lv):
    T = _goal(lv)
    q, why = lv.goal(T, HOME)
    assert why == "" and q is not None
    got = lv.cameras(q)[0]
    assert np.allclose(got[:3, 3], T[:3, 3], atol=1e-3)
    assert np.allclose(got[:3, :3], T[:3, :3], atol=5e-3)
    assert np.degrees(np.max(np.abs(q - HOME))) < 45.0  # the smallest change, not another branch
    assert abs(np.degrees(lv.rolls(q)[0])) < 0.2


def test_level_takes_out_a_roll_wobble_and_keeps_the_ends(lv):
    q_goal, _ = lv.goal(_goal(lv), HOME)
    p = _plan(HOME, q_goal, wobble_deg=8.0)
    out = lv.level(p, obstacles.fridge_boxes(_front(), CFG), speed_scale=0.15)
    assert out.why == ""
    assert out.before[0] > 7.0
    start_roll = abs(np.degrees(lv.rolls(HOME)[0]))
    assert out.after[0] <= start_roll + 0.05  # no more roll than the start's own (eased to 0)
    q = out.plan.q
    assert np.allclose(q[0], p.q[0]) and np.allclose(q[-1], p.q[-1])
    assert np.allclose(q[:, :6], p.q[:, :6])  # only J7 turned
    r = np.degrees(lv.rolls(q))
    assert np.all(np.diff(np.abs(r)) <= 0.05)  # eases down, no wobble
    assert p.q[30, 6] != q[30, 6]  # the input is not modified


def test_level_refuses_when_the_turned_tool_would_reach_a_box(lv):
    q_goal, _ = lv.goal(_goal(lv), HOME)
    p = _plan(HOME, q_goal, wobble_deg=8.0)
    mid = lv.chain.fk(p.q[30])[0][:3, 3]
    box = {"name": "test_box", "position": list(mid + [0.0, 0.0, -0.12]), "rpy_deg": [0, 0, 0]}
    box["dims"] = [0.1, 0.1, 0.02]
    out = lv.level(p, [box], speed_scale=0.15)
    assert "test_box" in out.why and out.plan is p


def test_level_refuses_a_j7_too_fast(lv):
    q_goal, _ = lv.goal(_goal(lv), HOME)
    p = _plan(HOME, q_goal, T=0.3, wobble_deg=8.0)
    out = lv.level(p, (), speed_scale=1.0)
    assert "too fast" in out.why and out.plan is p


class _Arm:
    def __init__(self, joints_ok=True):
        self.calls, self.joints_ok = [], joints_ok

    def plan_to_joints(self, q, start):
        self.calls.append("joints")
        return (
            _plan(np.asarray(start), np.asarray(q))
            if self.joints_ok
            else Plan(False, "no", np.zeros(0), np.zeros((0, 7)), np.zeros((0, 7)))
        )

    def plan_to_pose(self, pos, quat, start):
        self.calls.append("pose")
        return _plan(np.asarray(start), np.asarray(start) + 0.1)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **_):
        self.lines.append(m)

    warning = info


def test_plan_lookat_plans_to_the_local_ik_joints_and_levels(lv):
    arm, log = _Arm(), _Log()
    T = _goal(lv)
    plan = level.plan_lookat(arm, lv, T, T, HOME, (), 0.15, log)
    assert arm.calls == ["joints"] and plan.success
    assert any("horizon roll" in m and "levelled" in m for m in log.lines)


def test_plan_lookat_falls_back_to_curobos_ik_and_without_a_model(lv):
    arm, log = _Arm(joints_ok=False), _Log()
    T = _goal(lv)
    level.plan_lookat(arm, lv, T, T, HOME, (), 0.15, log)
    assert arm.calls == ["joints", "pose"]
    arm = _Arm()
    level.plan_lookat(arm, None, T, T, HOME, (), 0.15, log)
    assert arm.calls == ["pose"]


# twin 12-08, 20-chair-64df8af: the look-at's 13 candidates from home toward a front 0.97 m ahead
TWIN_TARGET = np.array([0.97, 0.0, 0.27])
# the look-at twin c904d3b ran (a5edf33's), 80 mm from the armrest bracket: node.py's
# lookat_seed_joints_rad
A5_LOOKAT = np.radians([30.2, -112.1, 187.0, -125.0, -4.9, -70.4, 85.6])


def twin_candidates(lv):
    p0 = lv.cameras(HOME)[0][:3, 3]
    out = []
    for p in poses.lookat_candidates(p0, TWIN_TARGET, UP, 0.10):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = poses.look_at(p, TWIN_TARGET, UP), p
        out.append(T)
    return out


def test_the_look_at_goal_holds_j1_where_the_plain_ik_swings_it(lv):
    cands = twin_candidates(lv)
    assert len(cands) == 13
    swing, held_n = [], 0
    for T in cands:
        q, _ = lv.goal(T, HOME)  # the twin's goals: J1 mostly 10-11 deg (home 27)
        if q is not None:
            swing.append(np.degrees(HOME[0] - q[0]))
        held, why = lv.held_goal(T, HOME)
        if held is None:
            continue
        held_n += 1
        assert abs(np.degrees(held[0] - HOME[0])) < 1.0, why
        got = lv.cameras(held)[0]
        assert np.allclose(got[:3, 3], T[:3, 3], atol=1e-3)
        assert np.allclose(got[:3, :3], T[:3, :3], atol=5e-3)
    assert np.median(swing) > 15.0 and held_n >= 12


def test_goals_in_order_the_branch_first_each_the_short_way(lv):
    T = twin_candidates(lv)[0]
    start = HOME.copy()
    start[2] -= 2 * np.pi  # J3 read the other way round: each goal still near it
    got = lv.goals(T, start, (("home", HOME), ("the known look-at", A5_LOOKAT), ("none", None)))
    names = [n for n, _ in got]
    assert names[0] == "J1 held" and names[-1] == "the local IK"
    assert set(names) <= {"J1 held", "J1 held from home", "J1 held from the known look-at",
                          "the local IK"}  # fmt: skip
    for _, q in got:
        assert np.degrees(np.max(np.abs(q - start))) < 120.0
        assert np.allclose(lv.cameras(q)[0][:3, 3], T[:3, 3], atol=1e-3)
    for i, (_, a) in enumerate(got):  # near-repeats dropped
        assert all(np.max(np.abs(a - b)) > np.radians(1.0) for _, b in got[i + 1 :])


def test_camera_in_ee_inverts_arm_views_T_cam_G():
    T_cam_G = np.linalg.inv(T_EE_CAM) @ np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.134], [0, 0, 0, 1.0]]
    )
    assert np.allclose(level.camera_in_ee(T_cam_G, 0.134), T_EE_CAM)
