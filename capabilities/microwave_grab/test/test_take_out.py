"""Offline take-out regressions: planner failures never fall back to unchecked approach IK."""

import ast
import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def motion(monkeypatch):
    # Isolate the motion module from ROS/PyBullet; no robot resources are created.
    package = ModuleType("take_out_test_package")
    package.__path__ = []
    pm = ModuleType("take_out_test_package.place_motion")
    pm.Refused = type("Refused", (Exception,), {})
    pm.LINE_STEP = 0.004
    pm.LINE_STEP_DEG = 0.5
    pm.SETTLE_AFTER_S = 0.0
    pm.dense = lambda qs, step: qs
    pm.pose_lengths = lambda model, qs: [
        float(np.linalg.norm(model.fk(b)[:3, 3] - model.fk(a)[:3, 3])) for a, b in zip(qs[:-1], qs[1:], strict=True)
    ]
    # Exercise the production corridor check, without importing its ROS/PyBullet dependencies.
    tree = ast.parse((Path(__file__).parents[1] / "microwave_grab/place_motion.py").read_text())
    check = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "check_line")
    check_scope = dict(np=np, LINE_TOL=0.01, LINE_TOL_DEG=2.0)

    pm.END_TOL, pm.END_TOL_DEG = 0.01, 2.0
    pm.START_TOL_DEG, pm.SUCCESSFUL = 3.0, 0
    pm.wrap_deg = lambda q: np.degrees(q)
    pm.ready = Mock()
    check_scope["Refused"] = pm.Refused
    exec(compile(ast.Module(body=[check], type_ignores=[]), "check_line", "exec"), check_scope)
    pm.check_line = check_scope["check_line"]
    capability = ModuleType("capability_engine")
    capability.__path__ = []
    interface = ModuleType("capability_engine.arm")
    interface.HOLD_FIXED = 2
    monkeypatch.setitem(sys.modules, "capability_engine", capability)
    monkeypatch.setitem(sys.modules, "capability_engine.arm", interface)
    arm_api = ModuleType("rammp_arm")
    arm_api.JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
    arm_source = Path(__file__).parents[3] / "capability_engine/rammp_arm.py"
    arm_tree = ast.parse(arm_source.read_text())
    unwrap = next(item for item in arm_tree.body if isinstance(item, ast.FunctionDef) and item.name == "_unwrap_from")
    arm_api.__dict__.update(np=np, CONTINUOUS=[0, 2, 4, 6])
    exec(compile(ast.Module(body=[unwrap], type_ignores=[]), "unwrap", "exec"), arm_api.__dict__)
    for name, module in ((package.__name__, package), (pm.__name__, pm), ("rammp_arm", arm_api)):
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "take_out_test_package.take_out", Path(__file__).parents[1] / "microwave_grab" / "take_out.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, pm


def test_view_follows_fitted_mouth_in_arm_mount(motion, monkeypatch):
    take, pm = motion
    reference = np.zeros(7)
    target = np.full(7, 0.2)
    model = SimpleNamespace(limits=[(1.0, -1.0), (-1.0, 1.0)] * 3 + [(1.0, -1.0)])
    line = Mock(return_value=[reference, target])
    monkeypatch.setattr(pm, "plan_line", line, raising=False)
    check = Mock()
    chosen = take.follow_view(model, reference, [0.85, 0.35], [0.90, 0.31], check, Mock())
    assert chosen is target
    np.testing.assert_allclose(line.call_args.args[2], [0.05, -0.04, 0.0])
    assert line.call_args.kwargs == {"step": pm.LINE_STEP}
    assert check.call_args.args[1][0] is target


@pytest.mark.parametrize("cause", ["unset", "at reference", "too far", "ik", "joint margin", "cavity clearance"])
def test_view_falls_back_to_reference(motion, monkeypatch, cause):
    take, pm = motion
    home = np.zeros(7)
    model = SimpleNamespace(limits=[(-1.0, 1.0)] * 7)
    reference, mouth = [0.85, 0.35], [0.90, 0.35]
    target = np.full(7, 0.91 if cause == "joint margin" else 0.2)
    line = Mock(return_value=[home, target])
    monkeypatch.setattr(pm, "plan_line", line, raising=False)
    check, log = Mock(), Mock()
    if cause == "unset":
        reference = None
    elif cause == "at reference":
        mouth = reference
    elif cause == "too far":
        mouth = [0.97, 0.46]
    elif cause == "ik":
        line.side_effect = pm.Refused("IK")
    elif cause == "cavity clearance":
        check.side_effect = ValueError("door clearance")
    assert take.follow_view(model, home, reference, mouth, check, log) is home
    if cause in ("unset", "at reference", "too far"):
        line.assert_not_called()
    if cause != "cavity clearance":
        check.assert_not_called()
    if cause not in ("unset", "at reference"):
        assert "using the reference view" in log.call_args.args[0]


def test_planner_failure_never_falls_back_to_local_ik(motion):
    take, pm = motion
    arm, model = Mock(), Mock()
    arm.plan_to_pose.return_value = SimpleNamespace(success=False, message="INVALID_START person/torso")
    with pytest.raises(pm.Refused, match="INVALID_START person/torso"):
        take.plan_take_out(
            arm,
            model,
            np.zeros(7),
            {"pre": [0, 0, 0], "quat": [0, 0, 0, 1]},
            {"take_approach_speed_scale": 0.3, "take_exit_speed_scale": 0.3},
        )
    model.assert_not_called()
    model.ik.assert_not_called()
    arm.execute_joint_trajectory.assert_not_called()


def test_dry_plan_seeds_insertion_from_curobo_endpoint(motion, monkeypatch):
    take, _ = motion
    arm, model = Mock(), Mock()
    plan = SimpleNamespace(
        success=True, q=np.array([np.zeros(7), np.ones(7)]), t=np.array([0.0, 2.0]), qd=np.zeros((2, 7))
    )
    arm.plan_to_pose.return_value = plan
    tail = Mock(return_value={"line": [], "lift": [np.zeros(7)], "end": (0, 0)})
    monkeypatch.setattr(take, "plan_withdrawal", Mock(return_value={"out": plan.q}))
    monkeypatch.setattr(take, "plan_from_pregrasp", tail)
    cand, cfg = (
        {"pre": [0, 0, 0], "quat": [0, 0, 0, 1]},
        {"take_approach_speed_scale": 0.3, "take_exit_speed_scale": 0.3},
    )
    legs = take.plan_take_out(arm, model, np.zeros(7), cand, cfg)
    np.testing.assert_array_equal(tail.call_args.args[1], plan.q[-1])
    np.testing.assert_array_equal(legs["approach_t"], plan.t)
    arm.execute_joint_trajectory.assert_not_called()
    arm.move_joints.assert_not_called()


def test_cavity_stand_off_retries_complete_route(motion, monkeypatch):
    take, pm = motion
    candidates = []

    def plan(arm, model, start, candidate, cfg):
        candidates.append(candidate)
        if len(candidates) == 1:
            raise pm.Refused("withdrawal hits door")
        return {"out": [start]}

    monkeypatch.setattr(take, "plan_take_out", plan)
    checkpoint = Mock()
    start = np.zeros(7)
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]))
    cfg = dict(reach_in=0.30, impedance_in=0.10, straight_insertion=True)
    selected, legs = take.plan_cavity_take_out(Mock(), Mock(), start, cand, cfg, 0.28, checkpoint, Mock())

    assert checkpoint.call_count == 2
    assert selected is candidates[-1]
    np.testing.assert_allclose([c["pre"][0] for c in candidates], [0.52, 0.57])
    assert selected["minimum_withdrawal_m"] == 0.28
    assert legs["out"][0] is start


def test_each_stand_off_our_checks_refuse_is_told_to_the_view_and_the_one_chosen_is_not(motion, monkeypatch):
    take, pm = motion

    def plan(arm, model, start, candidate, cfg):
        if candidate["reach_m"] != 0.20:
            raise pm.Refused("lift: clearance 4.9 mm below 5.0 mm")
        return {}

    monkeypatch.setattr(take, "plan_take_out", plan)
    refused = Mock()
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]))
    cfg = dict(reach_in=0.30, impedance_in=0.10)
    selected, _ = take.plan_cavity_take_out(
        Mock(), Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), Mock(), refused=refused
    )
    assert selected["reach_m"] == 0.20
    assert [c.args[0].split(":")[0] for c in refused.call_args_list] == ["30 cm stand-off", "25 cm stand-off"]


def test_cavity_stand_off_tries_last_working_one_first(motion, monkeypatch):
    take, _ = motion
    reaches = []
    monkeypatch.setattr(take, "plan_take_out", lambda arm, model, start, c, cfg: reaches.append(c["reach_m"]) or {})
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]))
    cfg = dict(reach_in=0.30, impedance_in=0.10)
    selected, _ = take.plan_cavity_take_out(Mock(), Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), Mock(), 0.20)
    assert reaches == [0.20]
    assert selected["reach_m"] == 0.20
    np.testing.assert_allclose(selected["pre"], [0.62, -0.25, 0.29])


def test_cavity_stand_off_tries_the_one_just_outside_the_opening_first(motion, monkeypatch):
    take, pm = motion
    reaches = []

    def plan(arm, model, start, c, cfg):
        reaches.append(c["reach_m"])
        if c["reach_m"] == 0.11:
            raise pm.Refused("take-out approach: cuRobo refused: GOAL_IN_COLLISION")
        return {}

    monkeypatch.setattr(take, "plan_take_out", plan)
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]))
    cfg = dict(reach_in=0.30, impedance_in=0.0)
    run = take.plan_cavity_take_out
    selected, _ = run(Mock(), Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), Mock(), 0.20, mouth_reach=0.11)
    assert reaches == [0.11, 0.20]  # refused just outside: the fixed one that worked last time
    assert selected["reach_m"] == 0.20
    reaches.clear()
    selected, _ = run(Mock(), Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), Mock(), mouth_reach=0.12)
    assert reaches == [0.12] and selected["reach_m"] == 0.12
    np.testing.assert_allclose(selected["pre"], [0.70, -0.25, 0.29])
    reaches.clear()
    run(Mock(), Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), Mock(), mouth_reach=0.34)  # deeper than reach_in
    assert reaches == [0.30]


def test_cavity_routes_ending_at_a_joint_limit_ask_to_back_the_chair_up(motion, monkeypatch):
    take, pm = motion

    def plan(arm, model, start, candidate, cfg):
        if candidate["reach_m"] == 0.30:
            raise pm.Refused("take-out approach: cuRobo refused: IK_FAIL")
        raise pm.Refused("Move the chair back, about 4 cm: the withdrawal ends with J4 0.011 rad from its limit")

    monkeypatch.setattr(take, "plan_take_out", plan)
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]))
    log = Mock()
    with pytest.raises(pm.Refused) as error:
        take.plan_cavity_take_out(
            Mock(), Mock(), np.zeros(7), cand, dict(reach_in=0.30, impedance_in=0.0), 0.2, Mock(), log
        )
    assert str(error.value).startswith("Move the chair back, about 4 cm: the arm would end the take-out")
    assert "IK_FAIL" in log.call_args.args[0]  # every route's failure, in the log


class LimitModel:
    """Seven joints, J4 limited to +-2.57 rad; the tool moves 1 m per rad of J1 (a stand-in for the withdrawal)."""

    limits = [(0.0, -1.0), (-2.2, 2.2), (0.0, -1.0), (-2.57, 2.57), (0.0, -1.0), (-2.1, 2.1), (0.0, -1.0)]

    def fk(self, q):
        T = np.eye(4)
        T[0, 3] = q[0]
        return T


def test_carry_start_check_names_the_chair_move_that_frees_the_joint(motion):
    take, pm = motion
    # 12-10: 23.8 cm of withdrawal folded J4 from -103.3 to -146.6 deg, 0.011 rad from its limit
    start, end = np.zeros(7), np.zeros(7)
    start[3], end[3] = np.radians(-103.3), -2.57 + 0.011
    end[0] = -0.238
    with pytest.raises(pm.Refused, match=r"^Move the chair back, about 4 cm: the withdrawal ends with J4 0.011 rad"):
        take.check_carry_start(LimitModel(), [start, end])
    end[3] = -2.57 + 0.13
    take.check_carry_start(LimitModel(), [start, end])  # free: nothing raised


def test_carry_start_check_without_advice_when_the_withdrawal_did_not_bring_the_joint_there(motion):
    take, pm = motion
    start, end = np.zeros(7), np.zeros(7)
    start[5] = end[5] = 2.05
    end[0] = -0.2
    with pytest.raises(pm.Refused, match=r"^the withdrawal ends with J6 0.050 rad"):
        take.check_carry_start(LimitModel(), [start, end])


def test_cavity_goal_anchors_required_withdrawal_at_measured_grasp(motion):
    take, _ = motion
    model = Mock()
    pose = np.eye(4)
    pose[:3, 3] = [0.80, -0.25, 0.29]
    model.fk.return_value = pose
    cand = dict(
        pre=np.array([0.62, -0.24, 0.29]),
        heading=np.array([1.0, 0.0, 0.0]),
        minimum_withdrawal_m=0.28,
    )
    np.testing.assert_allclose(take._withdrawal_goal(model, np.zeros(7), cand), [0.52, -0.25, 0.29])


def test_cavity_refuses_withdrawal_beyond_range_before_planning(motion):
    take, pm = motion
    arm = Mock()
    cfg = dict(reach_in=0.20, impedance_in=0.10)
    with pytest.raises(pm.Refused, match="withdrawal limit 30.0 cm"):
        take.plan_cavity_take_out(arm, Mock(), np.zeros(7), {}, cfg, 0.32, Mock(), Mock())
    arm.plan_to_pose.assert_not_called()


def test_lift_raises_tool_and_pitches_nose_up_in_checked_steps(motion, monkeypatch):
    take, pm = motion
    from scipy.spatial.transform import Rotation

    tree = ast.parse((Path(__file__).parents[1] / "microwave_grab/place_motion.py").read_text())
    plan_line = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "plan_line")
    scope = dict(
        np=np,
        Rotation=Rotation,
        UP=np.array([0, 0, 1]),
        TILT_STEP_DEG=2.0,
        RETREAT_STEP=pm.LINE_STEP,
        PATH_STEP=pm.LINE_STEP,
        Refused=pm.Refused,
        wrap_deg=pm.wrap_deg,
    )
    exec(compile(ast.Module(body=[plan_line], type_ignores=[]), "plan_line", "exec"), scope)
    monkeypatch.setattr(pm, "plan_line", scope["plan_line"], raising=False)

    class PoseModel:
        def fk(self, q):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(q[3:]).as_matrix()
            pose[:3, 3] = q[:3]
            return pose

        def ik(self, pos, quat, seed, **kwargs):
            return np.r_[pos, quat]

    q0 = np.r_[0.8, -0.25, 0.28, Rotation.from_euler("y", 110, degrees=True).as_quat()]
    lift = take._plan_lift(PoseModel(), q0, dict(take_lift=0.024, lift_pitch_deg=-11.0))
    np.testing.assert_allclose(lift[-1][:3], [0.8, -0.25, 0.304])
    rotations = Rotation.from_quat(np.asarray(lift)[:, 3:])
    np.testing.assert_allclose((rotations[0].inv() * rotations[-1]).as_rotvec(degrees=True), [0, -11, 0], atol=1e-10)
    assert (rotations[:-1].inv() * rotations[1:]).magnitude().max() <= np.radians(1) + 1e-12


def test_straight_plan_uses_short_joint_path_across_pi(motion):
    take, pm = motion
    pm.pose_lengths = lambda *args: [0.01, 0.01]
    pm.minjerk_time = lambda s: s
    q = np.zeros((3, 7))
    q[:, 0] = [np.pi - 0.01, -np.pi, -np.pi + 0.01]
    plan = take.straight_plan(Mock(), q)
    np.testing.assert_allclose(plan.q[:, 0], np.pi + np.array([-0.01, 0.0, 0.01]))
    assert 0.0 < plan.qd[1, 0] < 1.0


def test_lift_shortens_from_measured_grasp_above_target(motion, monkeypatch):
    take, pm = motion
    model = Mock()
    pose = np.eye(4)
    pose[2, 3] = 0.313
    model.fk.return_value = pose
    q = np.zeros(7)
    line = Mock(return_value=[q, q])
    monkeypatch.setattr(pm, "plan_line", line, raising=False)
    monkeypatch.setattr(pm, "check_line", Mock())
    take._plan_lift(model, q, dict(take_lift=0.024, lift_pitch_deg=-14.0), np.array([0.8, -0.25, 0.288]))
    np.testing.assert_allclose(line.call_args.args[2], [0, 0, 0.010])
    assert line.call_args.kwargs["pitch_deg"] == -14


def test_a_lift_that_misses_the_ceiling_is_tried_lower(motion, monkeypatch):
    """12-11's tall container: the 2.4 cm lift's finger came 4.95 mm from the ceiling; the lift steps down
    LIFT_STEP_M until the clearance check passes, not below CAVITY_MIN_LIFT_M."""
    take, pm = motion
    model = Mock()
    model.fk.return_value = np.eye(4)
    rises = []

    def plan_line(model, q, delta, *a, **k):
        rises.append(round(float(delta[2]), 4))
        return [q, q]

    monkeypatch.setattr(pm, "plan_line", plan_line, raising=False)
    monkeypatch.setattr(pm, "check_line", Mock())
    checked = []

    def check(phase, samples):
        checked.append(rises[-1])
        if rises[-1] > 0.015:
            raise ValueError(f"{phase}: finger vs microwave_top clearance 4.949 mm below 5.000 mm")

    cfg = dict(take_lift=0.024, lift_pitch_deg=-22.0, collision_check=check)
    log = Mock()
    take._checked_lift(model, np.zeros(7), cfg, None, "lift", log)
    assert checked == [0.024, 0.019, 0.014]
    assert "1.4 cm" in log.call_args[0][0]

    rises.clear()
    checked.clear()

    def never(phase, samples):
        checked.append(rises[-1])
        raise ValueError("too close")

    with pytest.raises(pm.Refused, match="too close"):
        take._checked_lift(model, np.zeros(7), {**cfg, "collision_check": never}, None, "lift")
    assert checked[-1] == pytest.approx(take.CAVITY_MIN_LIFT_M) and min(checked) >= take.CAVITY_MIN_LIFT_M - 1e-9


@pytest.mark.parametrize("speed", [0, -1, float("nan"), float("inf"), 1.1])
def test_invalid_speed_refused_before_planning(motion, speed):
    take, pm = motion
    arm = Mock()
    with pytest.raises(pm.Refused, match="speed_scale"):
        take.plan_take_out(
            arm, Mock(), np.zeros(7), {}, {"take_approach_speed_scale": speed, "take_exit_speed_scale": 0.3}
        )
    arm.plan_to_pose.assert_not_called()


@pytest.mark.parametrize("position, rotation", [(0.02, np.eye(3)), (0.0, np.diag([-1.0, -1.0, 1.0]))])
def test_measured_pregrasp_error_stops_insertion(motion, position, rotation):
    take, pm = motion
    model = Mock()
    pose = np.eye(4)
    pose[0, 3], pose[:3, :3] = position, rotation
    model.fk.return_value = pose
    with pytest.raises(pm.Refused, match="not inserting"):
        take.plan_from_pregrasp(model, np.zeros(7), {"pre": np.zeros(3), "quat": [0, 0, 0, 1]}, {})


def test_failed_approach_stops_before_insertion_and_preserves_samples(motion, monkeypatch):
    take, pm = motion
    arm, ctx = Mock(), Mock()
    arm.raw_joints.return_value = np.zeros(7)
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=1, error_string="tracking failed")
    monkeypatch.setattr(take, "set_gripper", Mock())
    monkeypatch.setattr(take, "gripper_at", Mock())
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)
    tail = Mock()
    monkeypatch.setattr(take, "plan_from_pregrasp", tail)
    legs = {"approach_t": [0.0, 1.0], "approach": [np.zeros(7), np.ones(7)], "approach_qd": [np.zeros(7), np.zeros(7)]}
    with pytest.raises(pm.Refused, match="tracking failed"):
        take.run_take_out(
            arm, Mock(), np.zeros(7), {}, legs, {"grip_open": 0.0, "take_approach_speed_scale": 0.3}, ctx, Mock()
        )
    call = arm.execute_joint_trajectory.call_args
    sent = list(call.args[1])
    assert [point[0] for point in sent] == legs["approach_t"]
    np.testing.assert_array_equal(sent[-1][1], legs["approach"][-1])
    np.testing.assert_array_equal(sent[-1][2], legs["approach_qd"][-1])
    assert call.kwargs["speed_scale"] == 0.3
    tail.assert_not_called()
    arm.move_joints.assert_not_called()


@pytest.mark.parametrize("extra", [0.05, 0.07])
def test_deeper_grasp_extends_insertion_without_moving_pregrasp(motion, extra):
    take, _ = motion
    model = Mock()
    pose = np.eye(4)
    # Tool heading along base x, fingers initially along y.
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    model.fk.return_value = pose
    point = np.array([1.0, -0.2, 0.3])
    old = take.grasp_pose(model, np.zeros(7), point, 0.25, -0.05, 0.035)
    new = take.grasp_pose(model, np.zeros(7), point, 0.25 + extra, -0.05 + extra, 0.035)
    np.testing.assert_allclose(new["target"] - old["target"], extra * old["heading"])
    np.testing.assert_allclose(new["pre"], old["pre"])
    np.testing.assert_allclose(new["quat"], old["quat"])


def test_home_already_reached_does_not_move(motion):
    take, _ = motion
    arm = Mock()
    arm.raw_joints.return_value = np.zeros(7)
    q = take.prepare_home(arm, [0.0] * 7, True, 0.3, Mock(), Mock())
    np.testing.assert_array_equal(q, np.zeros(7))
    arm.plan_to_joints.assert_not_called()
    arm.execute_joint_trajectory.assert_not_called()


def test_dry_run_off_home_refuses_without_moving(motion):
    take, pm = motion
    arm = Mock()
    arm.raw_joints.return_value = np.ones(7)
    with pytest.raises(pm.Refused, match="dry run"):
        take.prepare_home(arm, [0.0] * 7, False, 0.3, Mock(), Mock())
    arm.plan_to_joints.assert_not_called()
    arm.execute_joint_trajectory.assert_not_called()


def joint_home_plan(start, home):
    return SimpleNamespace(success=True, q=np.array([start, home]), t=[0.0, 2.0], qd=np.zeros((2, 7)))


def test_home_plans_to_configured_target_and_executes_the_checked_samples(motion):
    take, pm = motion
    arm = Mock()
    home = np.arange(7, dtype=float) / 10
    start = np.ones(7)
    arm.raw_joints.side_effect = [start, start, home]
    arm.plan_to_joints.return_value = joint_home_plan(start, home)
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    np.testing.assert_array_equal(take.prepare_home(arm, home, True, 0.3, Mock(), Mock()), home)
    goal, seed = arm.plan_to_joints.call_args.args
    np.testing.assert_array_equal(goal, home)
    np.testing.assert_array_equal(seed, start)
    points = list(arm.execute_joint_trajectory.call_args.args[1])
    np.testing.assert_array_equal(points[-1][1], home)
    assert points[-1][0] == 2.0 and arm.execute_joint_trajectory.call_args.kwargs["speed_scale"] == 0.3


def test_home_plan_failure_refuses_without_execution(motion):
    take, pm = motion
    arm = Mock()
    arm.raw_joints.return_value = np.ones(7)
    arm.plan_to_joints.return_value = SimpleNamespace(success=False, message="collision")
    with pytest.raises(pm.Refused, match="collision"):
        take.prepare_home(arm, [0.0] * 7, True, 0.3, Mock(), Mock())
    arm.execute_joint_trajectory.assert_not_called()


def test_home_requires_the_planned_start_to_still_match(motion):
    take, pm = motion
    arm = Mock()
    start, home = np.ones(7), np.zeros(7)
    arm.raw_joints.side_effect = [start, start + 0.2]
    arm.plan_to_joints.return_value = joint_home_plan(start, home)
    with pytest.raises(pm.Refused, match="differ from the planned start"):
        take.prepare_home(arm, home, True, 0.3, Mock(), Mock())
    arm.execute_joint_trajectory.assert_not_called()


def test_home_tracking_error_refuses(motion):
    take, pm = motion
    arm = Mock()
    start, home = np.ones(7), np.zeros(7)
    arm.raw_joints.return_value = start
    arm.plan_to_joints.return_value = joint_home_plan(start, home)
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    with pytest.raises(pm.Refused, match="not detecting"):
        take.prepare_home(arm, home, True, 0.3, Mock(), Mock())


class ExitModel:
    def fk(self, q):
        from scipy.spatial.transform import Rotation

        T = np.eye(4)
        T[:3, 3] = np.asarray(q)[:3]
        T[:3, :3] = Rotation.from_euler("z", float(q[3])).as_matrix()
        return T


def exit_setup():
    start = np.array([1.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0])
    end = np.array([0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0])
    plan = SimpleNamespace(
        success=True, message="", q=np.array([start, end]), t=np.array([0.0, 1.0]), qd=np.zeros((2, 7))
    )
    arm = Mock()
    arm.plan_to_pose.return_value = plan
    cfg = {"take_exit_speed_scale": 0.3, "insert_speed": 0.16}
    return arm, plan, cfg, start, end


def test_exit_holds_orientation_and_uses_lifted_height(motion):
    take, _ = motion
    arm, plan, cfg, start, end = exit_setup()
    out = take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)
    args = arm.plan_to_pose.call_args
    np.testing.assert_allclose(args.args[0], end[:3])
    np.testing.assert_allclose(args.args[2], start)
    assert args.kwargs["hold"] == 2
    np.testing.assert_array_equal(out["out"], plan.q)
    arm.execute_joint_trajectory.assert_not_called()


def test_exit_invalid_start_refuses_without_local_fallback(motion):
    take, pm = motion
    arm, _, cfg, start, _ = exit_setup()
    arm.plan_to_pose.return_value = SimpleNamespace(success=False, message="INVALID_START person/lap")
    with pytest.raises(pm.Refused, match="person/lap"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)
    arm.execute_joint_trajectory.assert_not_called()
    arm.move_joints.assert_not_called()


def test_exit_sideways_detour_rejected(motion):
    take, pm = motion
    arm, plan, cfg, start, end = exit_setup()
    middle = (start + end) / 2
    middle[1] = 0.03
    plan.q = np.array([start, middle, end])
    with pytest.raises(pm.Refused, match="off its line"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)
    arm.execute_joint_trajectory.assert_not_called()


def test_exit_rotation_rejected_even_if_position_straight(motion):
    take, pm = motion
    arm, plan, cfg, start, _ = exit_setup()
    plan.q[-1, 3] = np.radians(5.0)
    with pytest.raises(pm.Refused, match="turns the held container"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)


def test_exit_incomplete_endpoint_rejected(motion):
    take, pm = motion
    arm, plan, cfg, start, _ = exit_setup()
    plan.q[-1, 0] = 0.6
    with pytest.raises(pm.Refused, match="retreat endpoint"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)


def test_exit_capped_at_existing_path_speed(motion):
    take, _ = motion
    arm, plan, cfg, start, _ = exit_setup()
    plan.t[-1] = 0.1
    out = take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)
    assert out["out_speed_scale"] == pytest.approx(0.032)


def test_exit_infeasible_speed_refused(motion):
    take, pm = motion
    arm, plan, cfg, start, _ = exit_setup()
    plan.t[-1] = 0.001
    with pytest.raises(pm.Refused, match="driver minimum"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)


@pytest.mark.parametrize("times", [[0.0, 0.0], [0.0, -1.0], [0.0, float("nan")]])
def test_exit_bad_timing_refused(motion, times):
    take, pm = motion
    arm, plan, cfg, start, _ = exit_setup()
    plan.t = np.array(times)
    with pytest.raises(pm.Refused, match="invalid sample timing"):
        take.plan_exit(arm, ExitModel(), start, [0.5, 0.0, 0.1], cfg)


def test_execute_exit_uses_actual_start_and_exact_checked_samples(motion):
    take, _ = motion
    arm, plan, cfg, start, end = exit_setup()
    arm.raw_joints.side_effect = [start, start, end]
    sent = []

    def execute(names, points, **kwargs):
        sent.extend(list(points))
        return SimpleNamespace(error_code=0, error_string="")

    arm.execute_joint_trajectory.side_effect = execute
    take.execute_exit(arm, ExitModel(), [0.5, 0.0, 0.1], cfg, Mock(), Mock())
    np.testing.assert_array_equal(arm.plan_to_pose.call_args.args[2], start)
    np.testing.assert_array_equal([row[1] for row in sent], plan.q)
    np.testing.assert_array_equal([row[2] for row in sent], plan.qd)
    assert [row[0] for row in sent] == list(plan.t)
    arm.move_joints.assert_not_called()


class WristModel:
    """A stand-in arm: joints 1-4 turn the forearm (z, y, y, y), joints 5-7 are a z-y-z wrist."""

    limits = [(1.0, -1.0), (-2.2, 2.2), (1.0, -1.0), (-2.5, 2.5), (1.0, -1.0), (-2.1, 2.1), (1.0, -1.0)]

    def fk(self, q):
        from scipy.spatial.transform import Rotation

        T = np.eye(4)
        for axis, angle in zip("zyyyzyz", q, strict=True):
            T[:3, :3] = T[:3, :3] @ Rotation.from_euler(axis, angle).as_matrix()
        return T


def test_near_home_keeps_the_arm_shape_and_turns_the_wrist_to_the_held_tilt(motion):
    take, _ = motion
    model = WristModel()
    now = np.array([0.9, 0.3, 0.2, -0.4, 0.5, 1.4, 1.2])
    shape = np.array([0.4, -1.0, 0.3, -0.9, 0.1, -1.0, 0.6])
    goal = take.near_home(model, now, shape)
    np.testing.assert_allclose(goal[:4], shape[:4])
    np.testing.assert_allclose(model.fk(goal)[2, :3], model.fk(now)[2, :3], atol=2e-3)  # the same tilt
    assert not np.allclose(model.fk(shape)[2, :3], model.fk(now)[2, :3], atol=0.1)  # which the shape's own is not
    assert abs(goal[5]) <= 2.1 - take.RETURN_LIMIT_MARGIN + 1e-9
    ahead, asked = model.fk(goal)[:2, 2], model.fk(shape)[:2, 2]  # and the hand points where the shape's does
    assert ahead @ asked / np.linalg.norm(ahead) / np.linalg.norm(asked) > np.cos(np.radians(1.0))


def test_near_home_is_none_when_the_wrist_limit_keeps_the_tilt_out_of_reach(motion):
    take, _ = motion
    model = WristModel()
    model.limits = [*WristModel.limits[:5], (-0.2, 0.2), WristModel.limits[6]]  # a wrist that barely bends
    now = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0])  # the hand level
    assert take.near_home(model, now, np.zeros(7)) is None  # the arm straight up: the hand cannot be level


def test_exit_planning_failure_after_lift_sends_nothing(motion):
    take, pm = motion
    arm, _, cfg, start, _ = exit_setup()
    arm.raw_joints.return_value = start
    arm.plan_to_pose.return_value = SimpleNamespace(success=False, message="collision")
    with pytest.raises(pm.Refused, match="collision"):
        take.execute_exit(arm, ExitModel(), [0.5, 0.0, 0.1], cfg, Mock(), Mock())
    arm.execute_joint_trajectory.assert_not_called()
    arm.move_joints.assert_not_called()
    arm.gripper.assert_not_called()


def test_exit_rechecks_start_before_execution(motion):
    take, pm = motion
    arm, _, cfg, start, _ = exit_setup()
    shifted = start.copy()
    shifted[-1] = 0.2
    arm.raw_joints.side_effect = [start, shifted]
    with pytest.raises(pm.Refused, match="arm moved"):
        take.execute_exit(arm, ExitModel(), [0.5, 0.0, 0.1], cfg, Mock(), Mock())
    arm.execute_joint_trajectory.assert_not_called()


def test_exit_must_plan_before_any_approach_motion(motion, monkeypatch):
    take, pm = motion
    arm, approach, cfg, start, _ = exit_setup()
    cfg["take_approach_speed_scale"] = 0.3
    arm.plan_to_pose.return_value = approach
    monkeypatch.setattr(take, "plan_from_pregrasp", Mock(return_value={"lift": [start]}))
    monkeypatch.setattr(take, "plan_withdrawal", Mock(side_effect=pm.Refused("invalid lift endpoint")))
    with pytest.raises(pm.Refused, match="invalid lift endpoint"):
        take.plan_take_out(arm, ExitModel(), start, {"pre": [0.5, 0.0, 0.1], "quat": [0, 0, 0, 1]}, cfg)
    arm.execute_joint_trajectory.assert_not_called()
    arm.move_joints.assert_not_called()
    arm.gripper.assert_not_called()


def test_local_withdrawal_never_calls_curobo(motion):
    take, pm = motion
    arm, _, cfg, start, end = exit_setup()
    pm.plan_line = Mock(return_value=[start, end])
    route = take.plan_withdrawal(arm, ExitModel(), start, end[:3], cfg)
    np.testing.assert_allclose(route["out_target"], end[:3])
    arm.plan_to_pose.assert_not_called()


def test_fully_closed_gripper_allows_lift_and_retreat(motion):
    take, _ = motion
    arm = Mock()
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)
    assert take.close_on_brim(arm, Mock()) == 1.0


def test_insertion_collision_refuses_without_retrying_approach(motion, monkeypatch):
    take, pm = motion
    arm = Mock()
    arm.plan_to_pose.return_value = SimpleNamespace(success=True, q=[np.zeros(7), np.full(7, 0.1)])
    monkeypatch.setattr(take, "plan_from_pregrasp", Mock(side_effect=pm.Refused("door collision")))
    with pytest.raises(pm.Refused, match="door collision"):
        take.plan_take_out(
            arm,
            Mock(),
            np.zeros(7),
            dict(pre=[0, 0, 0], quat=[0, 0, 0, 1]),
            dict(take_exit_speed_scale=0.3, take_approach_speed_scale=0.3),
        )
    arm.plan_to_pose.assert_called_once()
    arm.plan_to_joints.assert_not_called()
    arm.execute_joint_trajectory.assert_not_called()


def test_insertion_requests_fixed_orientation_and_checks_drift(motion, monkeypatch):
    take, pm = motion
    arm, model = Mock(), Mock()
    q = np.zeros(7)
    model.fk.return_value = np.eye(4)
    plan = SimpleNamespace(success=True, q=np.array([q, q]), message="")
    arm.plan_to_pose.return_value = plan
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    monkeypatch.setattr(pm, "plan_line", Mock(return_value=[q, q]), raising=False)
    cand = dict(pre=np.zeros(3), target=np.zeros(3), quat=[0, 0, 0, 1], heading=[1, 0, 0])
    cfg = dict(impedance_in=0.1, take_lift=0.06)
    take.plan_from_pregrasp(model, q, cand, cfg, arm)
    assert arm.plan_to_pose.call_count == 2
    assert all(call.args[3] == take.HOLD_FIXED for call in arm.plan_to_pose.call_args_list)
    # A planner claiming success must still fail the independent 2-degree check.
    tilted = np.eye(4)
    tilted[:3, :3] = take.Rotation.from_euler("x", 3, degrees=True).as_matrix()
    model.fk.side_effect = [np.eye(4), tilted]
    with pytest.raises(pm.Refused, match="orientation deviates"):
        take.plan_from_pregrasp(model, q, cand, cfg, arm)


def test_partial_run_plans_only_first_segment(motion, monkeypatch):
    take, pm = motion
    arm, model = Mock(), Mock()
    q = np.zeros(7)
    model.fk.return_value = np.eye(4)
    arm.plan_to_pose.return_value = SimpleNamespace(success=True, q=[q, q], message="")
    later = Mock(side_effect=AssertionError("partial run must not plan lift"))
    monkeypatch.setattr(pm, "plan_line", later, raising=False)
    result = take.plan_from_pregrasp(
        model,
        q,
        dict(pre=np.zeros(3), target=[0.1, 0, 0], quat=[0, 0, 0, 1], heading=[1, 0, 0]),
        dict(impedance_in=0.1, stop_after_first_insertion=True),
        arm,
    )
    assert len(result["insertion_plans"]) == 1
    assert arm.plan_to_pose.call_count == 1
    assert arm.plan_to_pose.call_args.args[3] == take.HOLD_FIXED
    later.assert_not_called()


def test_partial_run_stops_before_impedance_close_and_retreat(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    plan = SimpleNamespace(q=[q, q])
    monkeypatch.setattr(take, "set_gripper", Mock())
    monkeypatch.setattr(take, "gripper_at", Mock())
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)
    monkeypatch.setattr(take, "plan_from_pregrasp", Mock(return_value=dict(insertion_plans=[plan])))
    insertion = Mock()
    monkeypatch.setattr(take, "run_insertion_plan", insertion)
    forbidden = Mock(side_effect=AssertionError("must not execute beyond first insertion"))
    monkeypatch.setattr(take, "plan_withdrawal", forbidden)
    monkeypatch.setattr(take, "close_on_brim", forbidden)
    result = take.run_take_out(
        arm,
        Mock(),
        q,
        {},
        dict(approach_t=[0, 1], approach=[q, q], approach_qd=[q, q]),
        dict(grip_open=0, take_approach_speed_scale=0.3, insert_speed=0.048, stop_after_first_insertion=True),
        Mock(),
        Mock(),
    )
    assert result["stopped_at"] == "first_insertion"
    assert insertion.call_count == 1
    forbidden.assert_not_called()


def test_explicit_straight_insertion_plans_both_segments_locally(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    model, arm = Mock(), Mock()
    model.fk.return_value = np.eye(4)
    line = [q, q]
    plan = SimpleNamespace(success=True, q=line)
    arm.plan_to_pose.return_value = plan
    planner = Mock(return_value=line)
    monkeypatch.setattr(pm, "plan_line", planner, raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    monkeypatch.setattr(pm, "check_line", Mock())
    monkeypatch.setattr(take, "straight_plan", Mock(return_value=plan))
    result = take.plan_from_pregrasp(
        model,
        q,
        dict(pre=np.zeros(3), target=[0.1, 0, 0], quat=[0, 0, 0, 1], heading=[1, 0, 0]),
        dict(impedance_in=0.1, take_lift=0.02, straight_insertion=True),
        arm,
    )
    assert len(result["insertion_plans"]) == 2
    assert planner.call_count == 3  # both insertion segments, then lift
    assert pm.check_line.call_count == 2
    arm.plan_to_pose.assert_not_called()


def test_no_impedance_distance_plans_one_line_to_the_grasp(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    model, arm = Mock(), Mock()
    model.fk.return_value = np.eye(4)
    plan = SimpleNamespace(success=True, q=[q, q])
    planner = Mock(return_value=[q, q])
    monkeypatch.setattr(pm, "plan_line", planner, raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    monkeypatch.setattr(pm, "check_line", Mock())
    monkeypatch.setattr(take, "straight_plan", Mock(return_value=plan))
    checked = []
    result = take.plan_from_pregrasp(
        model,
        q,
        dict(pre=np.zeros(3), target=[0.1, 0, 0], quat=[0, 0, 0, 1], heading=[1, 0, 0]),
        dict(
            impedance_in=0.0,
            take_lift=0.02,
            straight_insertion=True,
            collision_check=lambda phase, qs: checked.append(phase),
        ),
        arm,
    )
    assert len(result["insertion_plans"]) == 1 and len(result["line"]) == 2
    np.testing.assert_allclose(planner.call_args_list[0].args[2], [0.1, 0, 0])  # all the way to the grasp
    assert checked == ["insertion", "lift"]


def test_without_an_impedance_segment_the_reach_in_stays_in_position_control(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)
    line = [q, q]
    monkeypatch.setattr(take, "gripper_at", Mock(return_value=0.5))
    monkeypatch.setattr(take, "close_on_brim", Mock(return_value=0.95))
    route = dict(out=line, out_speed_scale=1.0, out_target=np.zeros(3), pullback=dict(out_target=np.zeros(3)))
    monkeypatch.setattr(take, "plan_withdrawal", Mock(return_value=route))
    reach = Mock()
    monkeypatch.setattr(take, "run_insertion_plan", reach)
    monkeypatch.setattr(take, "move_timed", Mock())
    leave_impedance = Mock()
    monkeypatch.setattr(pm, "exit_impedance", leave_impedance, raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.02, 0.0)), raising=False)
    monkeypatch.setattr(pm, "plan_line", Mock(return_value=line), raising=False)
    cfg = dict(grip_open=0.5, take_approach_speed_scale=0.3, insert_speed=0.08, impedance_in=0.0, take_lift=0.01)
    legs = dict(
        approach_t=[0, 1],
        approach=line,
        approach_qd=line,
        line=line,
        lift=line,
        out=line,
        insertion_plans=[SimpleNamespace(q=line)],
    )
    cand = dict(pre=np.zeros(3), target=np.zeros(3), heading=[1.0, 0.0, 0.0])
    model = SimpleNamespace(fk=lambda q: np.eye(4))
    # 2 cm off the grasp: within what an impedance reach may lag, but not where a position move may end
    with pytest.raises(pm.Refused, match="2.0 cm off the grasp -- not closing"):
        take.run_take_out(arm, model, q, cand, legs, cfg, Mock(), Mock())
    pm.end_pose_error.return_value = (0.001, 0.0)
    reach.reset_mock()
    assert take.run_take_out(arm, model, q, cand, legs, cfg, Mock(), Mock())["executed"]
    reach.assert_called_once()
    assert "gains" not in reach.call_args.kwargs
    leave_impedance.assert_not_called()


def test_explicit_motion_scale_uses_driver_trajectory_without_legacy_move(motion, monkeypatch):
    take, _ = motion
    arm, model = Mock(), Mock()
    qs = [np.zeros(7), np.ones(7)]
    plan = SimpleNamespace()
    monkeypatch.setattr(take, "straight_plan", Mock(return_value=plan))
    execute = Mock()
    monkeypatch.setattr(take, "run_insertion_plan", execute)
    take.move_timed(arm, model, qs, "lift", 0.05, "holding", max_scale=0.3)
    assert execute.call_args.args[2] is plan
    assert execute.call_args.args[4] == 0.3
    arm.move_joints.assert_not_called()


@pytest.mark.parametrize("pitch", [0.0, 15.0, 20.0])
def test_cavity_pitch_tilts_nose_down_and_keeps_the_line_in_level(motion, pitch):
    take, _ = motion
    model = Mock()
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]  # heading +x, fingers along y
    model.fk.return_value = pose
    cand = take.grasp_pose(model, np.zeros(7), np.array([1.0, 0.0, 0.3]), 0.3, -0.015, 0.0, pitch)
    R = take.Rotation.from_quat(cand["quat"]).as_matrix()
    # the approach (tool z) points down by the pitch, the fingers' line (tool x) stays in the vertical plane of the
    # heading, and the pre-grasp is level behind the target
    np.testing.assert_allclose(R[2, 2], -np.sin(np.radians(pitch)), atol=1e-9)
    assert abs(R[:, 0] @ np.cross([0, 0, 1], cand["heading"])) < 1e-9
    assert R[2, 0] > 0
    np.testing.assert_allclose(cand["pre"][2], cand["target"][2])
    np.testing.assert_allclose(cand["target"], [1.0 - 0.015, 0.0, 0.3])


def test_cavity_heading_follows_the_given_axis(motion):
    take, _ = motion
    model = Mock()
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    model.fk.return_value = pose
    axis = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    cand = take.grasp_pose(model, np.zeros(7), np.array([1.0, 0.0, 0.3]), 0.3, 0.0, 0.0, 20.0, axis)
    np.testing.assert_allclose(cand["heading"], axis, atol=1e-9)
    np.testing.assert_allclose(cand["pre"], cand["target"] - 0.3 * axis, atol=1e-9)


@pytest.mark.parametrize("approach_clears_at_the_widest", [True, False])
def test_cavity_rechecks_the_planned_paths_at_the_reported_opening(motion, monkeypatch, approach_clears_at_the_widest):
    """The gripper opens on the way to the pre-grasp when the approach clears with it at its widest, and is
    measured there; else it opens first. Either way nothing goes in on a path that fails at the measured opening."""
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)  # closed at the start
    open_first, at_pregrasp = Mock(return_value=0.38), Mock(return_value=0.38)
    monkeypatch.setattr(take, "set_gripper", open_first)
    monkeypatch.setattr(take, "gripper_at", at_pregrasp)
    measured, checked = Mock(), []

    def check(phase, qs):
        checked.append(phase)
        if phase.startswith("line") or (phase == "approach, gripper at 0.35" and not approach_clears_at_the_widest):
            raise ValueError("3.2 mm < 5.0 mm (finger vs microwave_glass)")

    legs = dict(approach_t=[0, 1], approach=[q, q], approach_qd=[q, q], line=[q, q], lift=[q, q], out=[q, q])
    cfg = dict(grip_open=0.5, take_approach_speed_scale=0.3, collision_check=check, grip_measured=measured)
    where = "at the pre-grasp" if approach_clears_at_the_widest else "before the approach"
    with pytest.raises(pm.Refused, match=rf"^STOPPED {where}: the gripper stopped at 0\.38 for 0\.50"):
        take.run_take_out(arm, Mock(), q, {}, legs, cfg, Mock(), Mock())
    # 0.35: the most the gripper may stop past the 0.50 asked (OPEN_EXTRA)
    assert [call.args[0] for call in measured.call_args_list] == [0.35, 0.38]
    if approach_clears_at_the_widest:
        arm.gripper.assert_not_called()
        arm.execute_joint_trajectory.assert_called_once()  # the approach only
        assert arm.execute_joint_trajectory.call_args.kwargs["gripper"] == 0.5
        assert checked == ["approach, gripper at 0.35", "line, gripper at 0.38"]
        open_first.assert_not_called()
        assert at_pregrasp.call_args.kwargs == {"where": "at the pre-grasp"}
    else:
        arm.gripper.assert_not_called()
        arm.execute_joint_trajectory.assert_not_called()
        assert checked == ["approach, gripper at 0.35", "approach, gripper at 0.38", "line, gripper at 0.38"]
        at_pregrasp.assert_not_called()


@pytest.mark.parametrize("checked_lift_refused", [True, False])
@pytest.mark.parametrize("close_outcome", ["success", "refused", "cancelled", "after_close_cancelled"])
def test_cavity_saves_back_out_only_before_lift_commands(motion, monkeypatch, checked_lift_refused, close_outcome):
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    success = SimpleNamespace(error_code=pm.SUCCESSFUL)
    arm.execute_joint_trajectory.return_value = success
    line = [q, q, q]
    plans = [SimpleNamespace(q=line[:2]), SimpleNamespace(q=line[1:])]
    monkeypatch.setattr(take, "set_gripper", Mock(return_value=0.49))
    monkeypatch.setattr(take, "gripper_at", Mock(return_value=0.49))
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)

    class Cancelled(Exception):
        pass

    close_error = pm.Refused if close_outcome == "refused" else Cancelled

    def close(*args):
        arm.gripper_state.return_value = SimpleNamespace(position=0.95)
        if close_outcome in ("refused", "cancelled"):
            raise close_error("close stopped")
        return 0.95

    monkeypatch.setattr(take, "close_on_brim", close)
    monkeypatch.setattr(
        take, "plan_from_pregrasp", Mock(return_value=dict(line=line, lift=line, insertion_plans=plans))
    )
    monkeypatch.setattr(take, "plan_withdrawal", Mock())
    monkeypatch.setattr(take, "run_insertion_plan", Mock())
    monkeypatch.setattr(pm, "hold_goal", Mock(return_value=success), raising=False)
    monkeypatch.setattr(pm, "wait_still", Mock(), raising=False)
    monkeypatch.setattr(pm, "exit_impedance", Mock(), raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    monkeypatch.setattr(pm, "plan_line", Mock(return_value=line), raising=False)
    for name in ("SETTLE_WAIT_S", "SETTLE_STILL_S", "STILL_AFTER_S"):
        monkeypatch.setattr(pm, name, 0.0, raising=False)
    measured = []
    recovery = Mock()
    move_lift = Mock(side_effect=pm.Refused("the lift started then stopped"))
    monkeypatch.setattr(take, "move_timed", move_lift)

    lift_checked_at = []

    def check(phase, samples):
        if phase == "measured-start lift":
            lift_checked_at.append(measured[-1])
            if checked_lift_refused:
                raise pm.Refused("clearance refused")

    cfg = dict(
        grip_open=0.5,
        grip_measured=measured.append,
        collision_check=check,
        take_approach_speed_scale=0.3,
        insert_speed=0.08,
        impedance_in=0.1,
        take_gains={"kq": [400, 400, 400, 400, 200, 200, 200]},
        settle_s=0.2,
        impedance_speed=0.08,
        take_lift=0.01,
        save_back_out=recovery,
    )
    legs = dict(approach_t=[0, 1], approach=line[:2], approach_qd=line[:2])
    cand = dict(pre=np.zeros(3), target=np.zeros(3), heading=[1.0, 0.0, 0.0])
    ctx = Mock()

    def checkpoint():
        if close_outcome == "after_close_cancelled" and recovery.call_args and recovery.call_args.kwargs:
            raise Cancelled("close stopped")

    ctx.checkpoint.side_effect = checkpoint
    if close_outcome != "success":
        with pytest.raises(close_error, match="close stopped"):
            take.run_take_out(arm, Mock(), q, cand, legs, cfg, ctx, Mock())
        move_lift.assert_not_called()
        assert len(recovery.call_args_list) == 2
        assert recovery.call_args.kwargs["closure"] == 0.95
        np.testing.assert_array_equal(recovery.call_args.kwargs["before_close"], q)
        np.testing.assert_array_equal(recovery.call_args.kwargs["after_close"], q)
        return
    message = "clearance refused" if checked_lift_refused else "the lift started then stopped"
    with pytest.raises(pm.Refused, match=message):
        take.run_take_out(arm, Mock(), q, cand, legs, cfg, Mock(), Mock())
    arm.move_joints.assert_not_called()
    assert measured == [0.35, 0.49, 0.95]  # the widest on the way, at the pre-grasp, closed
    # the lift: checked while the fingers close, at the reach in's opening; refused there, again where they stopped
    assert lift_checked_at == ([0.49, 0.95] if checked_lift_refused else [0.49])
    if checked_lift_refused:
        move_lift.assert_not_called()
        assert len(recovery.call_args_list) == 3
        insertion, aperture = recovery.call_args_list[0].args
        np.testing.assert_array_equal(insertion, line)
        assert aperture == 0.49
        assert not recovery.call_args_list[0].kwargs
        assert recovery.call_args_list[1].kwargs["closure"] == 0.95
        insertion, aperture = recovery.call_args.args
        np.testing.assert_array_equal(insertion, line)
        np.testing.assert_array_equal(recovery.call_args.kwargs["before_close"], q)
        np.testing.assert_array_equal(recovery.call_args.kwargs["after_close"], q)
        assert aperture == 0.49 and recovery.call_args.kwargs["closure"] == 0.95
    else:
        move_lift.assert_called_once()
        assert len(recovery.call_args_list) == 3
        assert not recovery.call_args.args


def test_no_close_when_the_arm_does_not_return_to_position_control(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    success = SimpleNamespace(error_code=pm.SUCCESSFUL)
    arm.execute_joint_trajectory.return_value = success
    line = [q, q, q]
    plans = [SimpleNamespace(q=line[:2]), SimpleNamespace(q=line[1:])]
    close = Mock(return_value=0.95)
    monkeypatch.setattr(take, "set_gripper", Mock(return_value=0.49))
    monkeypatch.setattr(take, "gripper_at", Mock(return_value=0.49))
    arm.gripper_state.return_value = SimpleNamespace(position=1.0)
    monkeypatch.setattr(take, "close_on_brim", close)
    monkeypatch.setattr(
        take, "plan_from_pregrasp", Mock(return_value=dict(line=line, lift=line, insertion_plans=plans))
    )
    monkeypatch.setattr(take, "plan_withdrawal", Mock())
    monkeypatch.setattr(take, "run_insertion_plan", Mock())
    monkeypatch.setattr(pm, "hold_goal", Mock(return_value=success), raising=False)
    monkeypatch.setattr(pm, "wait_still", Mock(), raising=False)
    monkeypatch.setattr(pm, "exit_impedance", Mock(return_value=False), raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    for name in ("SETTLE_WAIT_S", "SETTLE_STILL_S", "STILL_AFTER_S"):
        monkeypatch.setattr(pm, name, 0.0, raising=False)
    cfg = dict(
        grip_open=0.5,
        take_approach_speed_scale=0.3,
        insert_speed=0.08,
        impedance_in=0.1,
        take_gains={"kq": [400, 400, 400, 400, 200, 200, 200]},
        settle_s=0.2,
        impedance_speed=0.08,
        take_lift=0.01,
    )
    legs = dict(approach_t=[0, 1], approach=line[:2], approach_qd=line[:2])
    cand = dict(pre=np.zeros(3), target=np.zeros(3), heading=[1.0, 0.0, 0.0])
    with pytest.raises(pm.Refused, match="did not return to position control -- not closing"):
        take.run_take_out(arm, Mock(), q, cand, legs, cfg, Mock(), Mock())
    close.assert_not_called()


def test_set_gripper_returns_the_reported_position(motion, monkeypatch):
    take, pm = motion
    pm.OPEN_WAIT_S = 1.0
    monkeypatch.setattr(take, "STILL_CHECK_S", 0.0)
    arm = Mock()
    arm.gripper_state.return_value = SimpleNamespace(position=0.47)
    assert take.set_gripper(arm, 0.5, Mock(), "opened") == 0.47


@pytest.mark.parametrize("stops_off", [None, "the approach", "the close", "the lift"])
def test_checked_paths_run_as_planned_unless_the_arm_stopped_somewhere_else(motion, monkeypatch, stops_off):
    """The line in, the way out planned during the close and the withdrawal are planned once: again only from
    joints the arm did not stop at."""
    take, pm = motion
    view, pre, split, grasp, up, out = (np.full(7, 0.1 * i) for i in range(6))
    success = SimpleNamespace(error_code=pm.SUCCESSFUL)
    off = np.full(7, 0.01)  # 0.6 deg

    class Arm:
        q = view

        def raw_joints(self):
            return self.q

        def gripper_state(self):
            return SimpleNamespace(position=1.0)

        def gripper(self, position, open_threshold):
            return True

        def execute_joint_trajectory(self, _names, points, **_):
            self.q = np.asarray(list(points)[-1][1]) + (off if stops_off == "the approach" else 0.0)
            return success

    arm = Arm()

    def move(what):
        def run(_arm, _model, path, *args, **kwargs):
            end = np.asarray(getattr(path, "q", path)[-1], dtype=float)
            arm.q = end + (off if what == stops_off else 0.0)

        return run

    model = SimpleNamespace(fk=lambda q: np.r_[np.c_[np.eye(3), np.asarray(q)[:3]], [[0, 0, 0, 1]]])
    plans = [SimpleNamespace(q=[pre, split]), SimpleNamespace(q=[split, grasp])]
    replanned = dict(line=[pre + off, split, grasp], lift=[grasp, up], insertion_plans=plans)
    plan_again = Mock(return_value=replanned)
    route = dict(out=[up, out], out_speed_scale=1.0, out_target=out[:3], pullback=dict(out_target=np.zeros(3)))
    plan_withdrawal = Mock(return_value=route)
    lift_and_out = Mock(
        side_effect=lambda a, m, qs, what, *args, **kw: move("the lift" if what == "the raise" else what)(a, m, qs)
    )
    monkeypatch.setattr(take, "plan_from_pregrasp", plan_again)
    monkeypatch.setattr(take, "plan_withdrawal", plan_withdrawal)
    monkeypatch.setattr(take, "run_insertion_plan", Mock(side_effect=move("a line in")))
    monkeypatch.setattr(take, "move_timed", lift_and_out)
    monkeypatch.setattr(take, "gripper_at", Mock(return_value=0.5))

    def close(_arm, _log):
        arm.q = arm.q + (off if stops_off == "the close" else 0.0)
        return 0.95

    monkeypatch.setattr(take, "close_on_brim", close)
    monkeypatch.setattr(pm, "hold_goal", Mock(return_value=success), raising=False)
    monkeypatch.setattr(pm, "wait_still", Mock(), raising=False)
    monkeypatch.setattr(pm, "exit_impedance", Mock(return_value=True), raising=False)
    monkeypatch.setattr(pm, "end_pose_error", Mock(return_value=(0.0, 0.0)), raising=False)
    plan_lift = Mock(return_value=[grasp, up])
    monkeypatch.setattr(pm, "plan_line", plan_lift, raising=False)
    for name in ("SETTLE_WAIT_S", "SETTLE_STILL_S", "STILL_AFTER_S"):
        monkeypatch.setattr(pm, name, 0.0, raising=False)
    cfg = dict(
        grip_open=0.5,
        take_approach_speed_scale=0.3,
        insert_speed=0.08,
        impedance_in=0.1,
        take_gains={"kq": [400, 400, 400, 400, 200, 200, 200]},
        settle_s=0.2,
        impedance_speed=0.08,
        take_lift=0.01,
        before_lift=Mock(),
    )
    legs = dict(
        approach_t=[0, 1],
        approach=[view, pre],
        approach_qd=[view, view],
        line=[pre, split, grasp],
        lift=[grasp, up],
        out=[up, out],
        insertion_plans=plans,
    )
    cand = dict(pre=pre[:3], target=grasp[:3], heading=[1.0, 0.0, 0.0])
    log = Mock()
    ctx = Mock(checkpoint=Mock())
    result = take.run_take_out(arm, model, view, cand, legs, cfg, ctx, log)
    fractions = [call.args[1] for call in ctx.progress.call_args_list]
    assert fractions == sorted(fractions)
    assert all(0 <= value <= 1 for value in fractions)
    assert dict(call.args[:2] for call in ctx.progress.call_args_list)["reach"] == 0.5
    assert result["executed"]
    from_joints = [call.args[2] for call in plan_withdrawal.call_args_list]
    if stops_off == "the approach":
        # the lines in again from where the arm is, and that plan's lift end checked for a way out before going in
        np.testing.assert_allclose(plan_again.call_args.args[1], pre + off)
        assert len(from_joints) == 2
    else:
        plan_again.assert_not_called()
        # the lift from where the reach in stopped, while the fingers close; again only if the close moved the arm
        lifts_from = [call.args[1] for call in plan_lift.call_args_list]
        assert len(lifts_from) == (2 if stops_off == "the close" else 1)
        np.testing.assert_allclose(lifts_from[0], grasp)
        if stops_off == "the close":
            np.testing.assert_allclose(lifts_from[1], grasp + off)
        # the way out from the lift's end, before the lift; again after it only if the arm did not stop there
        assert len(from_joints) == (2 if stops_off in ("the close", "the lift") else 1)
        if stops_off == "the lift":
            np.testing.assert_allclose(from_joints[1], up + off)
    np.testing.assert_allclose(from_joints[-2 if stops_off == "the lift" else -1], up)
    # the lift, then the withdrawal: the lift without a fixed wait after it
    assert [call.args[3] for call in lift_and_out.call_args_list] == ["the raise", "local withdrawal"]
    assert lift_and_out.call_args_list[0].kwargs["settle_s"] == 0.0
    # before the lift, the planned withdrawal's end (e.g. for the carry home asked meanwhile), the joints continued
    # from where the arm is
    (end,) = cfg["before_lift"].call_args.args
    np.testing.assert_allclose(end, out)


def test_the_withdrawal_waits_for_the_arm_not_a_fixed_settle(motion, monkeypatch):
    take, pm = motion
    monkeypatch.setattr(pm, "SETTLE_AFTER_S", 5.0)
    monkeypatch.setattr(pm, "plan_line", Mock(), raising=False)
    start, end = np.zeros(7), np.full(7, 0.1)
    arm, moves, stops = Mock(), Mock(), [end]
    arm.raw_joints.side_effect = lambda: stops[0] if moves.called else start  # there when the move returns
    monkeypatch.setattr(take, "move_timed", moves)
    model = SimpleNamespace(fk=lambda q: np.r_[np.c_[np.eye(3), np.asarray(q)[:3]], [[0, 0, 0, 1]]])
    route = dict(out=[start, end], out_target=end[:3])
    t0 = time.monotonic()
    assert take.execute_withdrawal(arm, model, end[:3], dict(insert_speed=0.08), Mock(), Mock(), route) is route
    assert time.monotonic() - t0 < 1.0
    assert moves.call_args.kwargs["settle_s"] == 0.0
    stops[0], moves.called = end + 0.1, False  # stopped elsewhere: waited for at most the settle, then refused
    monkeypatch.setattr(pm, "SETTLE_AFTER_S", 0.05)
    with pytest.raises(pm.Refused, match="tracking error"):
        take.execute_withdrawal(arm, model, end[:3], dict(insert_speed=0.08), Mock(), Mock(), route)


def _forked_search(take, pm, monkeypatch, legs):
    """plan_cavity_take_out with plan_apart and local_legs replaced by `legs`: (selected, legs, records reported,
    log)."""
    monkeypatch.setitem(sys.modules, take.__name__, take)  # the worker's job is sent by its module's name
    monkeypatch.setattr(take, "local_legs", legs)
    arm = Mock()
    approach = np.ones((3, 7))
    arm.plan_to_pose.return_value = SimpleNamespace(success=True, q=approach, t=np.arange(3.0), qd=0 * approach)
    reported, log = [], Mock()

    def check(phase, qs, report=None, checkpoint=None):  # the node's check_path: the worker passes its own report
        checkpoint()
        report({"phase": phase, "samples": len(qs)})

    cfg = dict(
        reach_in=0.30,
        impedance_in=0.10,
        straight_insertion=True,
        plan_apart=True,
        collision_check=check,
        clearance_report=reported.append,
        take_approach_speed_scale=0.3,
        take_exit_speed_scale=0.3,
    )
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]), quat=np.array([0, 0, 0, 1.0]))
    selected, out = take.plan_cavity_take_out(arm, Mock(), np.zeros(7), cand, cfg, 0.28, Mock(), log)
    return selected, out, reported, log


def test_the_forked_search_returns_its_legs_its_refusals_and_its_clearance_records(motion, monkeypatch):
    import os

    take, pm = motion

    def legs(model, approach_q, cand, cfg, arm):
        cfg["collision_check"]("approach", approach_q)
        with pytest.raises(pm.Refused, match="no planner"):
            arm.plan_to_pose()
        if cand["reach_m"] == 0.30:
            raise pm.Refused("lift: forearm vs door")
        return {"line": 2 * np.asarray(approach_q), "pid": os.getpid()}

    selected, out, reported, log = _forked_search(take, pm, monkeypatch, legs)
    assert out["pid"] != os.getpid()  # planned in the worker
    assert selected["reach_m"] == 0.25
    np.testing.assert_array_equal(out["line"], 2 * np.ones((3, 7)))
    np.testing.assert_array_equal(out["approach"], np.ones((3, 7)))
    assert reported == [{"phase": "approach", "samples": 3}] * 2  # logged here, in order
    assert "30 cm stand-off: lift: forearm vs door" in [call.args[0] for call in log.call_args_list]


def test_a_cancel_during_the_forked_search_ends_it(motion, monkeypatch):
    take, pm = motion
    cancelled = type("Cancelled", (Exception,), {})
    monkeypatch.setitem(sys.modules, take.__name__, take)
    monkeypatch.setattr(take, "local_legs", lambda *args: time.sleep(30))
    arm = Mock()
    approach = np.ones((3, 7))
    arm.plan_to_pose.return_value = SimpleNamespace(success=True, q=approach, t=np.arange(3.0), qd=0 * approach)
    calls = []

    def checkpoint():
        calls.append(1)
        if len(calls) > 3:
            raise cancelled()

    cfg = dict(reach_in=0.30, impedance_in=0.10, straight_insertion=True, plan_apart=True, collision_check=Mock())
    cfg.update(take_approach_speed_scale=0.3, take_exit_speed_scale=0.3)
    cand = dict(target=np.array([0.82, -0.25, 0.29]), heading=np.array([1.0, 0.0, 0.0]), quat=np.array([0, 0, 0, 1.0]))
    t0 = time.monotonic()
    with pytest.raises(cancelled):
        take.plan_cavity_take_out(arm, Mock(), np.zeros(7), cand, cfg, 0.28, checkpoint, Mock())
    assert time.monotonic() - t0 < 5.0


@pytest.mark.parametrize("initial", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("approach_succeeds", [True, False])
def test_approach_streams_gripper_target_even_when_already_open(motion, monkeypatch, initial, approach_succeeds):
    """A fully open reading must not acknowledge a half-closed target before insertion."""
    take, pm = motion
    q = np.zeros(7)
    arm = Mock()
    arm.raw_joints.return_value = q
    arm.gripper_state.return_value = SimpleNamespace(position=initial)
    arm.execute_joint_trajectory.return_value = SimpleNamespace(
        error_code=pm.SUCCESSFUL if approach_succeeds else -1, error_string="approach stopped"
    )
    wait = Mock(side_effect=pm.Refused("STOPPED at the pre-grasp: aperture did not reach target"))
    monkeypatch.setattr(take, "gripper_at", wait)
    insertion, close = Mock(), Mock()
    monkeypatch.setattr(take, "run_insertion_plan", insertion)
    monkeypatch.setattr(take, "close_on_brim", close)
    with pytest.raises(pm.Refused, match="STOPPED"):
        take.run_take_out(
            arm,
            Mock(),
            q,
            {},
            dict(approach_t=[0, 1], approach=[q, q], approach_qd=[q, q]),
            dict(grip_open=0.5, take_approach_speed_scale=0.3),
            Mock(),
            Mock(),
        )
    arm.gripper.assert_not_called()
    assert arm.execute_joint_trajectory.call_args.kwargs["gripper"] == 0.5
    assert wait.call_count == int(approach_succeeds)
    insertion.assert_not_called()
    close.assert_not_called()


def test_work_during_the_approach_is_done_before_anything_after_it(motion, monkeypatch):
    take, pm = motion
    q = np.zeros(7)
    events = []
    arm = Mock()
    arm.raw_joints.return_value = q
    arm.gripper_state.return_value = SimpleNamespace(position=0.0)

    def approach(*args, **kwargs):
        events.append("approach sent")
        return SimpleNamespace(error_code=pm.SUCCESSFUL)

    def during():
        time.sleep(0.05)  # still running when the approach returns
        events.append("side done")

    arm.execute_joint_trajectory.side_effect = approach
    monkeypatch.setattr(take, "gripper_at", Mock(side_effect=lambda *a, **k: events.append("gripper") or 0.5))
    monkeypatch.setattr(take, "stopped_at", Mock(side_effect=pm.Refused("stop here")))
    legs = dict(approach_t=[0, 1], approach=[q, q], approach_qd=[q, q], insertion_plans=[SimpleNamespace(q=[q])])
    cfg = dict(grip_open=0.5, take_approach_speed_scale=0.3, during_approach=during)
    with pytest.raises(pm.Refused, match="stop here"):
        take.run_take_out(arm, Mock(), q, {}, legs, cfg, Mock(), Mock())
    assert events == ["approach sent", "side done", "gripper"]


@pytest.mark.parametrize("outcome", ["already_home", "plan_refused", "moving"])
def test_recovery_is_invalidated_only_when_home_commands_arm(motion, outcome):
    take, pm = motion
    start, home = np.ones(7), np.zeros(7)
    clear = Mock()
    arm = Mock()
    arm.raw_joints.side_effect = [home] if outcome == "already_home" else [start, start, home]
    arm.plan_to_joints.return_value = joint_home_plan(start, home)
    arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=pm.SUCCESSFUL)
    if outcome == "plan_refused":
        arm.plan_to_joints.return_value = SimpleNamespace(success=False, message="no plan")
        with pytest.raises(pm.Refused):
            take.prepare_home(arm, home, True, 0.3, Mock(), Mock(), before_command=clear)
    else:
        take.prepare_home(arm, home, True, 0.3, Mock(), Mock(), before_command=clear)
    assert clear.call_count == int(outcome == "moving")
