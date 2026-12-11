"""The take-out's faster arm-model checks give what the slower ones gave, on the gen_1_5 arm (rammp-arm-test's URDF).

make test-arm ARGS=capabilities/microwave_grab/test/test_path_check_speed.py
"""

from pathlib import Path

import numpy as np
import pybullet as p
import pytest
from capability_engine import sim
from scipy.spatial.transform import Rotation

URDF = Path("/fixtures/urdf/gen_1_5.urdf")  # rammp-arm-test's fixture
pytestmark = pytest.mark.skipif(not URDF.exists(), reason="needs rammp-arm-test's URDF fixture")
BOXES = [  # an open microwave's walls in front of the arm, roughly where the take-out reaches in
    dict(name="top", position=[0.85, -0.17, 0.42], rpy_deg=[0, 0, 0], dims=[0.40, 0.40, 0.03]),
    dict(name="glass", position=[0.85, -0.17, 0.22], rpy_deg=[0, 0, 0], dims=[0.40, 0.40, 0.02]),
    dict(name="door", position=[0.60, 0.10, 0.32], rpy_deg=[0, 0, 30], dims=[0.04, 0.35, 0.30]),
]


@pytest.fixture(scope="module")
def pm():
    sim.make_sim(str(URDF))  # the copy is one per process, as the other tests make it
    from microwave_grab import place_motion

    return place_motion


@pytest.fixture(scope="module")
def model(pm):
    return pm.Model()


def _random_joints(model, rng, n):
    lo = np.array([a if a < b else -np.pi for a, b in model.limits])
    hi = np.array([b if a < b else np.pi for a, b in model.limits])
    return rng.uniform(lo, hi, (n, 7))


def test_fk_is_the_shared_sims_tool_pose(model):
    for q in _random_joints(model, np.random.default_rng(0), 50):
        pos, quat = sim.tool_pose(model.scene, model.rb, q)
        T = model.fk(q)
        assert np.array_equal(T[:3, 3], pos)  # the same numbers, not just close
        assert np.array_equal(T[:3, :3], Rotation.from_quat(quat).as_matrix())


def test_the_jacobian_reads_the_joints_fk_set(model):
    q = _random_joints(model, np.random.default_rng(1), 1)[0]
    T, lin, ang = model._fk_jacobian(q)
    cid, rid = model.rb.physics_client_id, model.rb.robot_id
    qa = [p.getJointState(rid, j, physicsClientId=cid)[0] for j in model._movable]
    lin2, ang2 = p.calculateJacobian(
        rid, model.rb.end_effector_id, [0, 0, 0], qa, [0.0] * len(qa), [0.0] * len(qa), physicsClientId=cid
    )
    assert np.array_equal(lin, model._R_base_inv @ np.asarray(lin2)[:, model._arm_cols])
    assert np.array_equal(ang, model._R_base_inv @ np.asarray(ang2)[:, model._arm_cols])


def test_finger_clearance_in_one_reset_is_the_shared_sims(pm, model):
    checker = pm.Checker(model, BOXES)
    try:
        for i, q in enumerate(_random_joints(model, np.random.default_rng(2), 40)):
            closed = bool(i % 2)
            # with `within` given, finger_clearance sets the joints itself (one reset); sim.clearance one at a time
            ours = pm.finger_clearance(model.rb, q, checker.bodies, closed, within=sim.CLEARANCE_QUERY_M)
            assert ours == sim.clearance(model.rb, q, checker.bodies, closed=closed)
    finally:
        checker.close()


def test_the_motion_bound_holds(pm, model):
    radii = pm.motion_radii(model)
    assert radii.shape == (7,) and np.all(np.diff(radii) < 0)  # the nearer the hand, the less a joint swings
    checker = pm.Checker(model, BOXES)
    rng = np.random.default_rng(3)
    try:
        for i, q in enumerate(_random_joints(model, rng, 400)):
            dq = rng.normal(0.0, 1.0, 7) * rng.uniform(0.002, 0.05)
            closed = (True, False, 0.4)[i % 3]
            a, b = checker.clearance(q, closed)[0], checker.clearance(q + dq, closed)[0]
            if max(a, b) < sim.CLEARANCE_QUERY_M:  # both measured
                assert abs(b - a) <= np.abs(dq) @ radii + 1e-6
    finally:
        checker.close()


def _path(model, rng):
    """Joints sweeping from far off the boxes to a pose near them, densely sampled."""
    a, b = _random_joints(model, rng, 2)
    return [a + (b - a) * t for t in np.linspace(0.0, 1.0, 25)]


@pytest.mark.parametrize("seed", range(12))
def test_a_bounded_path_check_gives_the_same_verdict_and_first_failure(pm, model, seed):
    from microwave_grab import collision_world as world

    checker = pm.Checker(model, BOXES, within=pm.CHECK_WITHIN)
    rng = np.random.default_rng(10 + seed)
    try:
        qs = _path(model, rng)
        outcome = []
        for bound in (None, checker.motion_bound()):
            calls, reports = [], []
            measured = checker.clearance
            checker.clearance = lambda q, closed=True, calls=calls, measured=measured: (
                calls.append(1) or measured(q, closed)
            )
            try:
                world.check_local_path(
                    checker,
                    qs,
                    pm.dense,
                    pm.LINE_STEP_DEG,
                    0.02,
                    lambda: None,
                    "path",
                    reports.append,
                    fingers=(0.4, True),
                    motion_bound=bound,
                )
                outcome.append(("passed", None, len(calls)))
            except world.InvalidGeometry as error:
                failed = reports[-1]
                outcome.append((str(error), (failed["sample"], failed["gripper_closed"]), len(calls)))
            finally:
                del checker.clearance
        (every, first, n_every), (bounded, first_b, n_bounded) = outcome
        assert (bounded, first_b) == (every, first)
        assert n_bounded <= n_every
    finally:
        checker.close()
