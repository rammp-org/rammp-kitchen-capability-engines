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


def test_measured_state_place_refuses_new_descent_collision_before_lowering(monkeypatch, tmp_path):
    """Load the production action with only ROS imports stubbed; execute on a numerical fake arm."""
    import importlib.util
    from pathlib import Path
    from types import ModuleType

    engine = ModuleType("capability_engine")
    engine.sim = SimpleNamespace(JOINT_LIMIT_MARGIN_RAD=0.1)
    interface = ModuleType("capability_engine.arm")
    for index, name in enumerate(("HOLD_LEVEL", "IMPEDANCE", "LATEST_WINS", "POSITION", "SUCCESSFUL")):
        setattr(interface, name, index)
    driver = ModuleType("capability_engine.driver_state")
    driver.EStopped = Refused
    driver.Refused = Refused
    robot = ModuleType("rammp_arm")
    robot.CONTINUOUS = [0, 2, 4, 6]
    robot.JOINTS = [f"j{i}" for i in range(7)]
    robot._unwrap_from = lambda q, qs: np.asarray(qs)
    robot.IMPEDANCE = {}
    robot.CART_SPEED = 0.16
    parent = ModuleType("measured_place_test")
    parent.__path__ = []
    parent.microwave_detection = SimpleNamespace(RECESS=0.0286)
    for name, module in [
        ("capability_engine", engine),
        ("capability_engine.arm", interface),
        ("capability_engine.driver_state", driver),
        ("rammp_arm", robot),
        (parent.__name__, parent),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[3] / "capabilities/microwave_place/microwave_place/place_motion.py"
    spec = importlib.util.spec_from_file_location("measured_place_test.place_motion", path)
    pm = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, pm)
    spec.loader.exec_module(pm)
    monkeypatch.setattr(pm, "SETTLE_AFTER_S", 0.0)
    q0 = np.array([0.0, 0, 0.1, 0, 0, 0, 0])
    pre = np.array([0.02, 0, 0.1])
    target = np.array([0.06, 0, 0.1])
    arm = SimpleNamespace(q=q0.copy(), not_ready=lambda: None)
    arm.raw_joints = lambda: arm.q.copy()

    def transit(goal, quat, seed, **kwargs):
        assert kwargs["hold"] == interface.HOLD_LEVEL
        np.testing.assert_array_equal(seed, arm.q)
        qs = np.array([seed, np.r_[goal, seed[3:]]])
        return SimpleNamespace(success=True, q=qs, t=[0.0, 1.0], qd=np.zeros_like(qs))

    def execute(names, points, **kwargs):
        arm.q = np.array(list(points)[-1][1])
        return SimpleNamespace(error_code=interface.SUCCESSFUL)

    arm.plan_to_pose = Mock(side_effect=transit)
    arm.execute_joint_trajectory = Mock(side_effect=execute)
    model = SimpleNamespace(fk=pose, ik=lambda pos, quat, seed, **kwargs: np.r_[pos, seed[3:]])
    down_starts = []

    def down(model, q, *args):
        down_starts.append(q.copy())
        qs = [q.copy(), q - [0, 0, 0.02, 0, 0, 0, 0]]
        return (([0.1, 0.08], qs), qs, 1)

    monkeypatch.setattr(pm, "plan_down", down)
    monkeypatch.setattr(pm, "lower", Mock())
    monkeypatch.setattr(pm, "release_and_back_out", Mock())
    phases = []

    def check(phase, qs, carrying, fingers, on_floor):
        phases.append(phase)
        if phase == "descent":
            raise pm.Refused("measured descent hits microwave_top")

    cand = dict(
        heading=np.array([1.0, 0, 0]),
        pre=pre,
        target=target,
        quat=Rotation.from_matrix(pose(q0)[:3, :3]).as_quat(),
        shift=[q0],
    )
    nominal = transit(pre, cand["quat"], q0, hold=interface.HOLD_LEVEL)
    cfg = dict(insert_speed=0.1, tilt_max_deg=5.0, check_actual=check)
    with pytest.raises(pm.Refused, match="measured descent hits"):
        pm.run_place(
            arm,
            model,
            q0,
            SimpleNamespace(floor_z=0.0),
            cand,
            nominal,
            cfg,
            SimpleNamespace(checkpoint=lambda: None, progress=lambda *args: None),
            lambda text: None,
            tmp_path,
            {"line": [q0]},
        )
    np.testing.assert_allclose(down_starts[0][:3], target)
    assert "transit" in phases and "line in" in phases and "descent" in phases
    pm.lower.assert_not_called()
    pm.release_and_back_out.assert_not_called()
    assert arm.execute_joint_trajectory.call_count == 2


def test_check_route_skips_only_samples_the_motion_bound_proves_clear():
    """With joint_radii, the route check computes fewer samples but finds the same tightest one as the dense check."""
    wall = 0.6  # a point at x = q0 (1 m per rad) and a wall at x = 0.6: clearance 0.6 - q0
    calls = []

    def clearance(rb, q, bodies, fingers):
        calls.append(float(q[0]))
        return (wall - float(q[0]), "arm vs wall")

    def motion(with_radii):
        m = SimpleNamespace(
            Refused=RuntimeError,
            StageFailed=lambda stage, why: RuntimeError(why),
            LINE_STEP_DEG=0.5,
            dense=lambda qs, step: [np.r_[v, np.zeros(6)] for v in np.linspace(qs[0][0], qs[-1][0], 200)],
            finger_clearance=clearance,
        )
        if with_radii:
            m.joint_radii = lambda model, q: np.r_[1.0, np.zeros(6)]
            m.wrap = lambda d: d
        return m

    checker = SimpleNamespace(bodies=[])
    legs = [("transit", [np.zeros(7), np.r_[0.55, np.zeros(6)]], True, False, False)]
    dense = planner.check_route(motion(False), SimpleNamespace(rb=None), checker, None, legs, 0.01)
    n_dense = len(calls)
    calls.clear()
    skipped = planner.check_route(motion(True), SimpleNamespace(rb=None), checker, None, legs, 0.01)
    assert skipped["transit"][0] == pytest.approx(dense["transit"][0])  # the last sample, 5 cm off the wall
    assert len(calls) < n_dense / 3
