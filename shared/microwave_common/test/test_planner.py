"""Fresh directional IK, payload collision policy and driver refusals without a robot."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from microwave_common import collision_world as world
from microwave_common import payload, planner


class Refused(Exception):
    pass


@pytest.fixture
def motion(monkeypatch):
    driver = SimpleNamespace(JOINTS=[f"j{i}" for i in range(7)], _unwrap_from=lambda q, qs: np.asarray(qs))
    monkeypatch.setitem(sys.modules, "rammp_arm", driver)
    return SimpleNamespace(
        Refused=Refused,
        StageFailed=lambda stage, reason: Refused(f"{stage}: {reason}"),
        PATH_STEP=0.002,
        LINE_STEP=0.004,
        LINE_STEP_DEG=0.5,
        END_TOL_DEG=2.0,
        START_TOL_DEG=1.0,
        SUCCESSFUL=0,
        SETTLE_AFTER_S=0.0,
        IMPEDANCE=1,
        LATEST_WINS=2,
        wrap_deg=lambda q: np.degrees(q),
        dense=lambda qs, step: qs,
        check_line=Mock(),
        pose_lengths=lambda model, qs: np.linalg.norm(np.diff(qs, axis=0), axis=1),
        minjerk_time=lambda f: f,
    )


def pose(q):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 100, degrees=True).as_matrix()
    T[:3, 3] = q[:3]
    return T


@pytest.mark.parametrize("direction,carrying,sign", [("in", True, 1), ("out", False, -1)])
def test_directional_leg_solves_from_its_own_start_and_preserves_pitch(motion, direction, carrying, sign):
    start = np.array([0.5, 0, 0.1, 0, 0, 0, 0.0])
    seeds, orientations = [], []

    def ik(pos, quat, seed, **kwargs):
        seeds.append(seed.copy())
        orientations.append(quat)
        return np.r_[pos, seed[3:]]

    model = SimpleNamespace(fk=pose, ik=ik)
    check = Mock()
    target = start[:3] + [sign * 0.04, 0, 0]
    qs = planner.cavity_leg(
        motion, model, start, target, direction=direction, carrying=carrying, pitch_deg=10.0, check=check, label="leg"
    )
    np.testing.assert_allclose(qs[-1][:3], target)
    np.testing.assert_array_equal(seeds[0], start)
    for q in orientations:
        np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), pose(start)[:3, :3])
    assert check.call_args.args[2] is carrying
    with pytest.raises(Refused, match="pitch differs"):
        planner.cavity_leg(
            motion,
            model,
            start,
            target,
            direction=direction,
            carrying=carrying,
            pitch_deg=16.0,
            check=check,
            label="wrong pitch",
        )


def test_loaded_height_band_includes_payload_base_and_lid():
    empty = world.tool_band(0.0, 0.20, [0.04, 0.03, 0.06, 0.05], 0.01)
    loaded = world.tool_band(0.0, 0.20, [0.04, 0.03, 0.06, 0.05], 0.01, carrying=True, payload_extent=(0.09, 0.045))
    assert empty == pytest.approx((0.05, 0.16))
    assert loaded == pytest.approx((0.10, 0.145))
    with pytest.raises(ValueError, match="payload"):
        world.tool_band(0.0, 0.20, [0.04, 0.03], 0.01, carrying=True)


def test_sagging_extent_changes_with_actual_grasp_pitch():
    held = object.__new__(payload.Held)  # analytic extent needs no PyBullet resources
    held.grasp_pitch = 10.0
    current = pose(np.zeros(7))
    down, up = held.extent(current)
    assert down > payload.CONTAINER_BELOW
    current[:3, :3] = Rotation.from_euler("y", 94, degrees=True).as_matrix()
    assert held.extent(current)[0] < down
    assert up >= 0.045


def test_payload_is_checked_against_glass_until_the_contact_leg(motion):
    motion.finger_clearance = lambda *args: (0.05, "arm")
    model = SimpleNamespace(rb=None, fk=lambda q: q)
    checker = SimpleNamespace(bodies=[(1, "microwave_glass"), (2, "microwave_top")])
    held = SimpleNamespace(
        clearance=lambda T, bodies: (
            (-0.002, "payload vs glass") if any(b[1] == "microwave_glass" for b in bodies) else (0.05, "payload")
        )
    )
    with pytest.raises(Refused, match="payload vs glass"):
        planner.check_route(motion, model, checker, held, [("insert", [[0]], True, True, False)], 0.01)
    assert (
        planner.check_route(motion, model, checker, held, [("lower", [[0]], True, True, True)], 0.01)["lower"][0]
        == 0.05
    )


@pytest.mark.parametrize("fault", ["start", "timing", "velocity", "driver"])
def test_driver_refuses_bad_paths_before_motion_or_reports_failure(motion, fault):
    qs = np.array([np.zeros(7), np.full(7, 0.01)])
    plan = SimpleNamespace(q=qs, t=np.array([0.0, 1.0]), qd=np.zeros_like(qs))
    arm = SimpleNamespace(
        raw_joints=lambda: qs[0],
        execute_joint_trajectory=Mock(
            return_value=SimpleNamespace(error_code=1 if fault == "driver" else 0, error_string="driver stopped")
        ),
    )
    if fault == "start":
        arm.raw_joints = lambda: np.ones(7)
    elif fault == "timing":
        plan.t[1] = 0.0
    elif fault == "velocity":
        plan.qd[0, 0] = np.nan
    with pytest.raises(Refused):
        planner.execute(motion, arm, None, plan, speed=0.1, label="test")
    assert arm.execute_joint_trajectory.call_count == (1 if fault == "driver" else 0)


def test_driver_preserves_checked_planner_samples_and_rechecks_endpoint(motion):
    qs = np.array([np.zeros(7), np.full(7, 0.01)])
    plan = SimpleNamespace(q=qs, t=[0.0, 1.0], qd=np.zeros_like(qs))
    arm = SimpleNamespace(raw_joints=Mock(side_effect=[qs[0], qs[1]]))
    seen = []

    def execute(names, samples, **kwargs):
        seen.extend(samples)
        return SimpleNamespace(error_code=0)

    arm.execute_joint_trajectory = execute
    planner.execute(motion, arm, None, plan, speed=0.1, label="test")
    np.testing.assert_array_equal([s[1] for s in seen], qs)
    assert [s[0] for s in seen] == plan.t
    assert arm.raw_joints.call_count == 2


def test_stand_off_search_is_ordered_and_only_shortens_the_configured_reach():
    assert planner.stand_offs(0.30) == [0.30, 0.25, 0.20, 0.15]
    assert planner.stand_offs(0.20) == [0.20, 0.15]
    with pytest.raises(ValueError):
        planner.stand_offs(float("nan"))


@pytest.mark.parametrize("seed", range(6))
def test_checking_only_the_boxes_that_may_be_near_finds_the_same_clearance(motion, seed):
    """check_route with joint_radii_each skips a box until the joints have moved far enough to be near it: on a point
    moved by two joints past random boxes, the refusals are the same as with every box at every sample, and an accepted
    leg is clear by clear_min everywhere."""
    rng = np.random.default_rng(seed)
    at = lambda q: np.array([np.cos(q[0]) * q[1], np.sin(q[0]) * q[1], 0.0])  # noqa: E731
    boxes = [(rng.uniform(-1.0, 1.0, 2), f"box_{k}") for k in range(8)]
    asked = []

    def distances(rb, q, bodies, fingers):
        asked.extend(name for _, name in bodies)
        return [(float(np.linalg.norm(at(q)[:2] - where)) - 0.05, f"point vs {name}") for where, name in bodies]

    motion.finger_clearance = lambda rb, q, bodies, fingers: min(distances(rb, q, bodies, fingers))
    motion.finger_distances = distances
    motion.wrap = lambda d: d
    motion.StageFailed = type("StageFailed", (Refused,), {"__init__": lambda self, *a: Refused.__init__(self, *a)})
    t = np.linspace(0.0, 1.0, 200)[:, None]
    legs = [("leg", np.hstack([rng.uniform(-2, 2) + 2.0 * t, 0.4 + 0.5 * t]), True, False, False)]
    model, checker = SimpleNamespace(rb=None, fk=lambda q: q), SimpleNamespace(bodies=boxes)

    def verdict():
        asked.clear()
        try:
            return planner.check_route(motion, model, checker, None, legs, 0.02)["leg"]
        except Refused as error:
            return str(error).split()[0], None

    every, n_every = verdict(), len(asked)
    motion.joint_radii_each = lambda model, Q: np.c_[np.abs(Q[:, 1]) + 0.01, np.ones(len(Q))]
    skipped, n_skipped = verdict(), len(asked)
    assert (skipped[1] is None) == (every[1] is None)
    if every[1] is not None:
        assert skipped[0] >= every[0] - 1e-12 and every[0] >= 0.02
        assert n_skipped < n_every / 2
