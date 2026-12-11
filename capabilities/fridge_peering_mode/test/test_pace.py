"""The arm's own joint paths paced trapezoidally (base_follow.paced_path) at the limits they had,
and the move out's tool speeds (routes.Pace): faster only where Alex sets approach_route_fast_mps
and the arm is clear of the user, never past 0.10 m/s the last 15 cm onto the item."""

import types

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import routes


def knots(n=60, step=0.02):
    q = np.zeros((n, 7))
    q[:, 1] = np.arange(n) * step
    q[:, 3] = np.arange(n) * step / 2
    return q


def test_paced_path_runs_each_stretch_at_its_limit_and_never_past_it():
    q = knots()
    u = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(q, axis=0)), axis=1) / 0.4)]  # 0.4 rad/s
    path = bf.paced_path(q, u)
    assert path.t[-1] == pytest.approx(u[-1] + bf.PACE_RAMP_S, abs=0.03)
    assert path.t[-1] < 1.875 * u[-1] * 0.75  # min-jerk at the same peak: 1.875 x u[-1]
    rate = np.max(np.abs(np.diff(path.q, axis=0)) / np.diff(path.t)[:, None])
    assert rate <= 0.4 * 1.001
    assert np.allclose(path.q[0], q[0]) and np.allclose(path.q[-1], q[-1])
    assert not path.qd[0].any() and not path.qd[-1].any()
    acc = np.diff(np.diff(path.q[:, 1]) / np.diff(path.t)) / np.diff(path.t)[1:]
    assert np.max(np.abs(acc)) < 1.875 * 0.4 / bf.PACE_RAMP_S * 1.1  # the ramp's own peak


def test_a_short_path_keeps_min_jerk():
    q = knots(5)
    u = np.r_[0.0, np.cumsum(np.full(4, 0.1))]
    path = bf.paced_path(q, u)
    assert path.t[-1] == pytest.approx(1.0, abs=0.03)  # timed_path's 1 s floor


def test_the_last_15_cm_are_at_most_10_cm_s_and_the_rest_at_todays_speed():
    a = np.linspace(0.0, 0.5, 101)
    v = routes.Pace().speeds(np.zeros((101, 7)), a)
    assert np.allclose(v[a[1:] <= 0.35 - 1e-9], routes.DIRECT_SPEED_MPS)
    assert np.allclose(v[a[1:] > 0.35 + 1e-9], routes.NEAR_ITEM_MPS)


def test_the_fast_speed_only_where_the_arm_is_clear_of_the_user():
    a = np.linspace(0.0, 1.0, 11)
    d = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30])
    q = np.zeros((11, 7))
    q[:, 0] = d  # the stand-in clearance reads it back
    pace = routes.Pace(0.12, 0.15, clearance=lambda qk: float(qk[0]))
    v = pace.speeds(q, a)
    assert v[0] == v[1] == v[2] == pytest.approx(0.12)  # a stretch's nearer end 15 cm or less
    assert v[3] == pytest.approx(0.12 + 0.03 * 0.5)  # 20 cm: half way up
    assert v[4] == pytest.approx(0.15) and v[7] == pytest.approx(0.15)
    assert v[-1] == pytest.approx(routes.NEAR_ITEM_MPS)  # the last 15 cm whatever the clearance


def test_pace_of_the_config_defaults_to_todays_speed_and_never_below_it():
    guard = types.SimpleNamespace(measure=lambda q: types.SimpleNamespace(person_m=1.0))
    assert routes.Pace.of({}, guard).v_fast == routes.DIRECT_SPEED_MPS
    assert routes.Pace.of({"approach_route_fast_mps": 0.05}, guard).v_fast == 0.12
    pace = routes.Pace.of({"approach_route_fast_mps": 0.15}, guard)
    assert pace.v_fast == 0.15 and pace.clearance(np.zeros(7)) == 1.0


@pytest.mark.parametrize(
    "joint_speed", [bf.CARRY_JOINT_SPEED_RAD_S, bf.CARRY_JOINT_SPEED_CLOSED_RAD_S]
)
def test_the_carry_is_paced_knot_by_knot_under_both_its_limits(joint_speed):
    q = knots(80, 0.03)
    s = np.r_[0.0, np.cumsum(np.full(79, 0.01))]  # 1 cm of tool a knot: 0.10 m/s -> 0.1 s
    path = bf.paced_joint_path(list(zip(s, q, strict=True)), q[0], bf.CARRY_SPEED_MPS, joint_speed)
    rate = np.max(np.abs(np.diff(path.q, axis=0)) / np.diff(path.t)[:, None])
    assert rate <= min(joint_speed, 0.03 / 0.1) * 1.001
    tool = np.interp(path.t, path.t, np.interp(path.q[:, 1], q[:, 1], s))
    assert np.max(np.diff(tool) / np.diff(path.t)) <= bf.CARRY_SPEED_MPS * 1.001


def test_the_carry_holds_its_tool_speed_joint_speed_and_acceleration_and_says_which_binds():
    s = np.linspace(0.0, 1.0, 201)  # 1 m of tool travel in 5 mm knots
    q = np.zeros((201, 7))
    q[:, 0] = np.where(s < 0.5, s * 0.2, 0.1 + (s - 0.5) * 6.0)  # the second half turns J1 fast
    knots = list(zip(s, q, strict=True))
    path, binds = bf.carry_path(knots, q[0], 0.20, 0.65, 0.35)
    t = path.t
    tool = np.interp(path.q[:, 0], q[:, 0], s)  # the tool's s along the path, by J1's monotone turn
    v = np.gradient(tool, t)
    assert np.max(v) <= 0.20 + 1e-3
    assert np.max(np.abs(path.qd[:, 0])) <= 0.65 + 1e-3
    a = np.diff(v) / np.diff(t)
    assert np.max(np.abs(a)) <= 0.35 * 1.1  # trapezoid ramps (the grid's differences)
    assert path.qd[0, 0] == 0.0 and path.qd[-1, 0] == 0.0 and v[0] < 0.01
    assert binds["tool"] > 0.2 and binds["joints"] > 0.3 and binds["accel"] > 0.0
    assert abs(binds["tool"] + binds["joints"] + binds["accel"] - 1.0) < 1e-9
    assert "the tool at most 0.20 m/s binds" in bf.binds_text(binds, 0.20, 0.65, 0.35)


class Chain:
    """A stand-in chain: the tool 0.5 m out along J1's turn (FK of the first joint only)."""

    def cameras(self, q):
        q = np.atleast_2d(q)
        T = np.tile(np.eye(4), (len(q), 1, 1))
        T[:, 0, 3], T[:, 1, 3] = 0.5 * np.cos(q[:, 0]), 0.5 * np.sin(q[:, 0])
        return T


def test_an_empty_grippers_way_back_out_of_a_stopped_grab_is_paced_at_the_way_backs_limits():
    t = np.linspace(0.0, 4.5, 226)  # an 8 cm push at 2 cm/s, recorded at 50 Hz
    q = np.zeros((226, 7))
    q[:, 0] = np.linspace(0.0, 0.16, 226)  # 0.5 m x 0.16 rad: 8 cm of tool travel
    rec = list(zip(t, q, strict=True))
    path = bf.replay_paced(rec, Chain(), np.eye(4))
    assert np.allclose(path.q[0], q[-1]) and np.allclose(path.q[-1], q[0])  # reversed
    assert path.t[-1] < 2.0  # 8 cm at most 0.10 m/s, trapezoidal (was 9.7 s)
    v = 0.5 * np.max(np.abs(np.diff(path.q[:, 0]) / np.diff(path.t)))
    assert v <= routes.NEAR_ITEM_MPS + 1e-3
    assert bf.replay_paced(rec, None, None) is None  # no chain: the slow replay, as before


def test_the_joints_ramp_with_the_tool_from_0_4_near_the_user_to_0_85_clear_of_them():
    a = np.linspace(0.0, 1.0, 101)
    q = np.zeros((101, 7))
    q[:, 0] = np.linspace(0.10, 0.40, 101)  # clearance 10 cm -> 40 cm along the way
    pace = routes.Pace(0.12, 0.16, lambda qk: float(qk[0]), 0.4, 0.85)
    v, w = pace.limits(q, a)
    assert v[0] == 0.12 and w[0] == 0.4  # under 15 cm: today's
    k = int(np.searchsorted(q[:, 0], 0.20))  # 20 cm: half way up the ramp
    assert w[k] == pytest.approx(0.625, abs=0.02) and v[k] == pytest.approx(0.14, abs=0.003)
    clear = (q[:-1, 0] >= 0.25) & (a[1:] <= a[-1] - routes.NEAR_ITEM_M)
    assert np.all(w[clear] == 0.85) and np.all(v[clear] == 0.16)
    near = a[1:] > a[-1] - routes.NEAR_ITEM_M  # the last 15 cm onto the item
    assert np.all(v[near] <= routes.NEAR_ITEM_MPS) and np.all(w[near] == 0.4)
    cfg = {"approach_route_fast_mps": 0.16, "approach_route_fast_joint_rad_s": 0.85}
    got = routes.Pace.of(cfg, types.SimpleNamespace(measure=None))
    assert (got.v_fast, got.w_fast, got.w_slow) == (0.16, 0.85, 0.4)
