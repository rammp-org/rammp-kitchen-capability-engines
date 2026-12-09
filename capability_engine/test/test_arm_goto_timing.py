"""The go_to moves log how long cuRobo planned and how long the arm moved; the plan-only calls log
how long the planner took to answer."""

import re
from types import SimpleNamespace

import pytest
from fake_driver import FakeCtx

from capability_engine import arm as arm_module

Q = [0.1] * 7
PLAN_S = 0.5  # how long the fake plans before it reports "executing"
MOVE_S = 1.0  # how long the fake then runs the goal
PLANNING_FAILED = -7


def capture_info(monkeypatch, node):
    """The node's info lines, as the arm logs them."""
    lines = []
    logger = node.get_logger()
    stub = SimpleNamespace(
        info=lines.append,
        warning=logger.warning,
        warn=logger.warning,
        error=logger.error,
        debug=logger.debug,
    )
    monkeypatch.setattr(node, "get_logger", lambda: stub)
    return lines


def test_a_go_to_logs_its_planning_and_its_moving(arm_env, monkeypatch):
    arm, node, fake = arm_env
    fake.finish_at("go_to_joint_config", joints=Q)
    fake.plan_for(PLAN_S)
    fake.hold_goals(MOVE_S)
    lines = capture_info(monkeypatch, node)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, "view") is True
    timed = [line for line in lines if "planned in" in line]
    assert len(timed) == 1 and timed[0].startswith("  view: ")
    planned, moved = map(float, re.findall(r"in (\d+\.\d+) s", timed[0]))
    assert planned == pytest.approx(PLAN_S, abs=0.3)
    assert moved == pytest.approx(MOVE_S, abs=0.4)


def test_a_go_to_whose_plan_fails_logs_no_executing_feedback(arm_env, monkeypatch):
    arm, node, fake = arm_env
    fake.plan_for(PLAN_S)
    fake.set_result("go_to_joint_config", PLANNING_FAILED)
    lines = capture_info(monkeypatch, node)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, "view") is False
    no_feedback = 'no "executing" feedback'
    assert any(line.startswith("  view: ended after") and no_feedback in line for line in lines)


def test_with_the_gripper_the_times_leave_out_its_waits(arm_env, monkeypatch):
    """gripper=: the wait for the gripper's publisher comes before the goal is sent, and the
    fingers settling after its result: neither is counted as planning or moving."""
    arm, node, fake = arm_env
    fake.finish_at("go_to_joint_config", joints=Q)
    fake.plan_for(PLAN_S)
    fake.hold_goals(MOVE_S)
    fake.gripper_stroke(MOVE_S + 1.5)  # the fingers still moving 1.5 s after the arm stops
    lines = capture_info(monkeypatch, node)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, "view", gripper=0.6) is True
    timed = [line for line in lines if "planned in" in line]
    planned, moved = map(float, re.findall(r"in (\d+\.\d+) s", timed[0]))
    assert planned == pytest.approx(PLAN_S, abs=0.3)
    assert moved == pytest.approx(MOVE_S, abs=0.4)


def test_go_to_timing_text():
    assert arm_module._go_to_timing({"sent": 10.0, "executing": 10.75, "ended": 12.0}) == (
        "planned in 0.75 s, moved in 1.25 s"
    )
    assert arm_module._go_to_timing({"sent": 10.0, "ended": 10.5}) == (
        'ended after 0.50 s, no "executing" feedback'
    )


def test_a_plan_logs_how_long_the_planner_took_to_answer(arm_env, monkeypatch):
    arm, node, fake = arm_env
    fake.plan_result([[0.0] * 7, Q])
    lines = capture_info(monkeypatch, node)
    arm.begin_action(FakeCtx(), None)
    assert arm.plan_to_joints(Q, [0.0] * 7).success
    expected = r"  plan_to_joints: answered in \d+\.\d\d s \(planned; cuRobo \d+\.\d\d s\)"
    assert any(re.fullmatch(expected, line) for line in lines)
