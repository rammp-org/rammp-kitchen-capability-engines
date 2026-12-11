"""The hybrid route's pre-grasp joints (grasp.nearest_pre, grasp.ik_near) on gen_1_5's own arm (its URDF from
/arm/robot_description, 2026-12-07), checked against the joints of attended grabs that day."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grab_container import grasp, route_check

URDF = Path(__file__).with_name("gen_1_5_arm.urdf")
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])  # gen_1_5 arm_presets.yaml
VIEW_Q = np.radians([69.4, -53.9, 154.8, -94.3, -36.8, -74.3, 8.3])  # a view the arm used (container ~0.71 m out)
CUROBO_PRE_Q = np.radians([78.8, -48.4, 106.1, -141.5, 140.0, -39.6, 154.1])  # where cuRobo's pose goal took it


@pytest.fixture(scope="module")
def model():
    return route_check.ToolModel(URDF.read_text())


def target(grasp_point, approach, standoff):
    R = grasp.grasp_orientation(float(np.degrees(np.arctan2(approach[1], approach[0]))))
    return np.asarray(grasp_point) - standoff * R[:, 2], Rotation.from_matrix(R).as_quat()


def test_curobo_pre_grasp_is_the_target_on_this_model(model):
    pre, quat = target([0.675, -0.054, 0.229], [0.85, -0.49], 0.08)
    p, R, _, _ = model.fk(CUROBO_PRE_Q)
    assert np.linalg.norm(p - pre) < 0.003 and (R * Rotation.from_quat(quat).inv()).magnitude() < np.radians(0.5)


def test_a_6cm_push_avoids_the_wrist_swing_cuRobo_took_at_8cm(model):
    """At 8 cm the only pre-grasp inside cuRobo's limits is the ~170 deg swing cuRobo's pose goal took; 6 cm has one
    ~83 deg away."""
    assert np.degrees(np.max(np.abs(grasp._wrap(CUROBO_PRE_Q - VIEW_Q)))) > 170
    with pytest.raises(grasp.Abort, match="nearest 1[67][0-9] deg away"):
        grasp.nearest_pre(model, *target([0.675, -0.054, 0.229], [0.85, -0.49], 0.08), VIEW_Q)
    pre, quat = target([0.675, -0.054, 0.229], [0.85, -0.49], 0.06)
    q, change = grasp.nearest_pre(model, pre, quat, VIEW_Q)
    assert np.degrees(change) < 90
    p, R, _, _ = model.fk(np.asarray(q))
    assert np.linalg.norm(p - pre) < 0.001 and (R * Rotation.from_quat(quat).inv()).magnitude() < np.radians(0.6)
    assert np.all(np.abs(np.degrees(q))[[1, 3, 5]] <= grasp.PRE_LIMIT_DEG[[1, 3, 5]] + 1e-6)
    assert np.degrees(q[1]) <= grasp.PRE_J2_MAX_DEG


def test_reach_far_containers_have_an_8cm_push_near_ones_none(model):
    assert grasp.nearest_pre(model, *target([0.74, -0.03, 0.235], [0.88, -0.44], 0.08), VIEW_Q)
    for standoff in grasp.HYBRID_STANDOFFS_M + (0.0,):  # the grasp itself is out of reach at 0.63 m
        with pytest.raises(grasp.Abort, match="none solved"):
            grasp.nearest_pre(model, *target([0.627, -0.026, 0.237], [0.87, -0.45], standoff), VIEW_Q)


def test_a_shoulder_forward_view_is_resolved_and_its_pre_grasp_keeps_the_shoulder_back(model):
    """From a view with J2 -6 the nearest pre-grasp had J2 +46 (99 deg away): the arm dove forward and down into the
    table (gen_1_5 2026-12-07). The view is re-solved near home with the shoulder back, and its pre-grasp keeps J2 <=
    PRE_J2_MAX_DEG."""
    view = np.radians([-8, -6, -169, -68, 20, -67, -46])
    pv, Rv, _, _ = model.fk(view)
    pre, quat = target([0.749, -0.246, 0.226], [0.71, -0.68], 0.08)
    dive = grasp.ik_near(model, pre, quat, view)
    assert dive is not None and np.degrees(dive[0][1]) > 0  # unconstrained, the nearest is shoulder forward
    q_view, _ = grasp.ik_near(model, pv, Rv.as_quat(), HOME, seeds=40, j2_max_deg=grasp.VIEW_J2_MAX_DEG, spread=1.0)
    assert np.degrees(q_view[1]) <= grasp.VIEW_J2_MAX_DEG
    q_pre, change = grasp.nearest_pre(model, pre, quat, q_view)
    assert np.degrees(q_pre[1]) <= grasp.PRE_J2_MAX_DEG and np.degrees(change) < 90


def test_out_of_reach_refuses(model):
    with pytest.raises(grasp.Abort, match="no pre-grasp within"):
        grasp.nearest_pre(model, *target([1.4, 0.0, 0.2], [1.0, 0.0], 0.0), VIEW_Q)


def test_fk_many_is_fk(model):
    qs = np.random.default_rng(3).uniform(-3.0, 3.0, (50, 7))
    positions, rotations, linear, angular = model.fk_many(qs)
    for i, q in enumerate(qs):
        p, R, lin, ang = model.fk(q)
        assert np.allclose(positions[i], p, atol=1e-12) and np.allclose(rotations[i], R.as_matrix(), atol=1e-12)
        assert np.allclose(linear[i], lin, atol=1e-12) and np.allclose(angular[i], ang, atol=1e-12)


def test_the_attended_grab_of_2026_12_08_gets_its_pre_grasp_back(model):
    """gen_1_5 2026-12-08 16:17 (hybrid, succeeded): from the view [120, -52, 165, -75, -84, -112, 9] deg the pre-grasp
    8 cm back was [127, -93, 155, -127, -124, -63, 28] deg (both logged to the degree). The batched search finds that
    pre-grasp again, as near the view."""
    view = np.radians([120, -52, 165, -75, -84, -112, 9])
    logged = np.radians([127, -93, 155, -127, -124, -63, 28])
    p, R, _, _ = model.fk(logged)
    q, change = grasp.nearest_pre(model, p, R.as_quat(), view)
    assert np.degrees(np.max(np.abs(grasp._wrap(np.asarray(q) - logged)))) < 4
    assert np.degrees(change) <= np.degrees(np.max(np.abs(grasp._wrap(logged - view)))) + 1


def test_ik_near_solutions_reach_the_goal_inside_the_limits(model):
    rng = np.random.default_rng(5)
    hi = np.radians(grasp.PRE_LIMIT_DEG)
    solved = 0
    for _ in range(20):
        grasp_point = [rng.uniform(0.65, 0.95), rng.uniform(-0.3, 0.3), rng.uniform(0.2, 0.3)]
        pre, quat = target(grasp_point, [np.cos(np.radians(-25)), np.sin(np.radians(-25))], 0.06)
        found = grasp.ik_near(model, pre, quat, VIEW_Q, j2_max_deg=grasp.PRE_J2_MAX_DEG)
        if found is None:
            continue
        solved += 1
        q = grasp._wrap(np.asarray(found[0]))
        p, R, _, _ = model.fk(q)
        assert np.linalg.norm(p - pre) <= grasp.IK_POSITION_TOL_M
        assert (R * Rotation.from_quat(quat).inv()).magnitude() <= grasp.IK_ROTATION_TOL_RAD + 1e-9
        assert np.all(np.abs(q) <= hi + 1e-9) and np.degrees(q[1]) <= grasp.PRE_J2_MAX_DEG + 1e-9
    assert solved >= 10


def test_the_push_and_lift_of_many_grabs_solved_at_once_stay_on_their_lines(model):
    """_add_pick_ups: every point of every line reached, the tool's rotation kept."""
    edge = np.array([0.7, -0.2, 0.28])
    options = grasp.pre_grasp_options(model, [(d, -35.0 + d, edge) for d in (0.0, -15.0)], VIEW_Q)
    assert options
    for o in grasp._add_pick_ups(model, options):
        p, R = o["p_grasp"], o["R"]
        for line, end in ((o["push"], p - o["standoff"] * R[:, 2]), (o["lift"], p + [0, 0, grasp.HYBRID_RAISE_M])):
            assert line is not None
            for part, q in zip(np.linspace(0, 1, len(line)), line, strict=True):
                at, rot, _, _ = model.fk(q)
                assert np.linalg.norm(at - (p + (end - p) * part)) < 0.002
                assert (rot * Rotation.from_matrix(R).inv()).magnitude() < np.radians(0.6)


def test_a_row_leaving_the_ik_batch_does_not_change_the_others(model):
    """Each row's solution is the one it has solved on its own."""
    pre, quat = target([0.675, -0.054, 0.229], [0.85, -0.49], 0.06)
    hi = np.radians(grasp.PRE_LIMIT_DEG)
    seeds = VIEW_Q + np.random.default_rng(3).normal(0.0, 0.6, (12, 7))
    R = Rotation.from_quat(quat)
    q, ok = grasp._ik_many(model, pre, R, seeds, -hi, hi)
    for i, seed in enumerate(seeds):
        alone, ok_alone = grasp._ik_many(model, pre, R, seed[None], -hi, hi)
        assert ok[i] == ok_alone[0] and np.allclose(q[i], alone[0], atol=1e-6)
