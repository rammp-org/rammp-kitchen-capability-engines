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


def test_carry_path_ramps_to_zero_at_hairpin_reversal():
    """Reproduces the 2026-12-11 snorlax backup hairpin (J2/J4 reversing direction at knot 6):
    carry_path must decelerate smoothly to rest before reversing rather than snapping velocity."""
    q0 = np.array([0.027, 0.045, -3.035, -1.387, 0.245, 0.215, 1.268])
    q_mid = np.array([0.021, -0.740, -3.036, -2.348, 0.140, 0.319, 1.462])
    q_end = np.array([0.094, -0.370, -3.109, -1.999, 0.122, 0.409, 1.415])
    leg1 = np.linspace(q0, q_mid, 7)
    leg2 = np.linspace(q_mid, q_end, 10)[1:]
    q = np.vstack([leg1, leg2])
    s1 = np.linspace(0.0, 0.28, len(leg1))
    s2 = s1[-1] + np.linspace(0.0, 0.18, len(leg2) + 1)[1:]
    s = np.r_[s1, s2]
    path, _ = bf.carry_path(list(zip(s, q, strict=True)), q[0], 0.20, 0.75, 0.35)
    assert path is not None
    # Peak joint acceleration across the hairpin must stay gentle (previously >25 rad/s^2 snap)
    qdd = np.diff(path.qd, axis=0) / np.diff(path.t)[:, None]
    assert float(np.max(np.abs(qdd))) < 4.5
    # J2 velocity must pass near zero around the reversal instead of jumping +v -> -v in one tick
    idx_turn = int(np.argmin(path.q[:, 1]))
    assert abs(float(path.qd[idx_turn, 1])) < 0.08


def test_stitch_unfold_route_keeps_stowed_start_and_trims_overshoot_backtrack():
    """After velocity-coupled unfold + overshoot trim that pulls back along the corridor,
    _stitch_unfold_route starts at stowed look-at, ends at the trim's pre-look, and stays
    monotonic on J2 (no out-and-back wiggle)."""
    from fridge_peering_mode.pipeline import _stitch_unfold_route

    q_stowed = np.array([0.478, -2.038, -3.055, -2.170, -0.325, -1.200, 1.601])
    q_unfolded = np.array([0.094, -0.370, -3.109, -1.999, 0.155, 0.340, 1.384])
    q_overshoot_pre = np.array([0.021, -0.740, -3.036, -2.348, 0.140, 0.319, 1.462])

    q_u = np.linspace(q_stowed, q_unfolded, 40)
    t_u = np.linspace(0.0, 4.0, 40)
    unfold = bf.JointPath(True, "", t_u, q_u, np.zeros_like(q_u))

    q_t = np.linspace(q_unfolded, q_overshoot_pre, 20)
    t_t = np.linspace(0.0, 2.0, 20)
    trim = bf.JointPath(True, "", t_t, q_t, np.zeros_like(q_t))

    full = _stitch_unfold_route(unfold, trim)
    assert np.allclose(full.q[0], q_stowed)
    assert np.allclose(full.q[-1], q_overshoot_pre)
    # J2 should never overshoot past q_overshoot_pre toward -0.370 and then back up
    assert float(np.max(full.q[:, 1])) < -0.60


def test_carry_plan_skips_reversed_route_when_start_is_far_from_home():
    """Defense-in-depth: _carry_plan must refuse level_reverse_route if route_path.q[0] is not
    near home (e.g., an unfolded pose), falling through to level_home instead of halting mid-air."""

    class _MockLevel:
        def cameras(self, qs):
            qs = np.atleast_2d(qs)
            out = np.tile(np.eye(4), (len(qs), 1, 1))
            out[:, 0, 3] = 0.5 + 0.3 * qs[:, 1]
            return out

    q_home = np.array([0.471, -2.005, -3.100, -2.185, 0.061, -1.179, 1.279])
    q_unfolded = np.array([0.094, -0.370, -3.109, -1.999, 0.155, 0.340, 1.384])
    q_now = np.array([0.027, 0.045, -3.035, -1.387, 0.245, 0.215, 1.268])

    short_route = bf.JointPath(
        True,
        "",
        np.linspace(0.0, 2.0, 10),
        np.linspace(q_unfolded, q_now, 10),
        np.zeros((10, 7)),
    )
    logs = []
    av = bf.ApproachViews.__new__(bf.ApproachViews)
    av._v = types.SimpleNamespace(
        _arm=types.SimpleNamespace(raw_joints=lambda: q_now),
        _level=_MockLevel(),
        _T_cam_G=np.eye(4),
        home_joints=q_home,
        _cfg={"carry_speed_mps": 0.20, "carry_accel_mps2": 0.35},
    )
    av._log = types.SimpleNamespace(info=logs.append, warning=logs.append)
    av._ui = lambda *a, **k: None
    av.guard = types.SimpleNamespace(
        measure=lambda qs, remember=False: types.SimpleNamespace(
            ok=True, person_m=0.2, seat_m=0.2, forearm_m=0.2, why=""
        )
    )
    item = types.SimpleNamespace(cls="can", handle=False)

    # Monkeypatch level_home/level_carry on bf temporarily so only the reverse-route gate runs
    orig_lh, orig_lc = bf.level_home, bf.level_carry
    try:
        bf.level_home = lambda *a, **k: (None, "stubbed")
        bf.level_carry = lambda *a, **k: (None, "stubbed", None)
        path, label, _tilt, _why = av._carry_plan(item, route_path=short_route)
    finally:
        bf.level_home, bf.level_carry = orig_lh, orig_lc

    assert path is None
    assert any("reversed move-out skipped" in m for m in logs)
