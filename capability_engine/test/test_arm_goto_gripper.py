"""`gripper=` on the planned moves: the fingers go with the arm, and are there when it returns."""

import threading
import time

import pytest
from fake_driver import FakeCtx
from rammp_arm import TOOL_Z
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node

from capability_engine.arm import ArmInterface, GripperTarget, JointTarget, PoseTarget
from capability_engine.engine import Cancelled

TOKEN = b"\x02" * 16
UP = [0.0, 0.0, 0.0, 1.0]  # identity quaternion, x y z w
POS = [0.4, 0.1, 0.3]
Q = [0.1] * 7
GRIPPER = "/setpoint/gripper"
PLAN_S = 0.5  # how long the fake plans: ~25 setpoints at 50 Hz, were any sent meanwhile
STROKE_S = 1.2  # how long the fake's fingers take to reach a setpoint
STILL_S = 0.8  # the fingers are judged still this long after the first setpoint, at the soonest
MOVE_S = 1.5  # an arm move that outlasts STILL_S
PLANNING_FAILED, PATH_TOLERANCE_VIOLATED = -7, -4


def at_the_goal(fake):
    """Every go_to goal leaves the fake's arm where the tests below send it."""
    for name in ("go_to_ee_pose", "go_to_ee_poses"):
        fake.finish_at(name, flange=([POS[0], POS[1], POS[2] - TOOL_Z], UP))
    for name in ("go_to_joint_config", "go_to_joint_configs"):
        fake.finish_at(name, joints=Q)


MOVES = {
    "go_to_ee_pose": lambda arm, grip: arm.go_to_ee_pose(POS, UP, gripper=grip),
    "go_to_joint_config": lambda arm, grip: arm.go_to_joint_config(Q, gripper=grip),
    "go_to_preset": lambda arm, grip: arm.go_to_preset("home", gripper=grip),
    "go_to_ee_poses": lambda arm, grip: arm.go_to_ee_poses(
        [PoseTarget([0.5, 0.1, 0.2], UP, blend_radius=0.05), PoseTarget(POS, UP)], gripper=grip
    ),
    "go_to_joint_configs": lambda arm, grip: arm.go_to_joint_configs(
        [JointTarget([0.2] * 7, blend_radius=0.05), JointTarget(Q)], gripper=grip
    ),
    "execute_joint_trajectory": lambda arm, grip: (
        arm.execute_joint_trajectory(
            ["arm_joint_1"], [(0.5, [0.1], [0.0])], gripper=grip
        ).error_code
        == 0
    ),
}


@pytest.mark.parametrize("move", MOVES)
def test_every_planned_move_takes_the_fingers_along(arm_env, move):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.gripper_stroke(STROKE_S)
    arm.begin_action(FakeCtx(), TOKEN)
    t0 = time.monotonic()
    assert MOVES[move](arm, GripperTarget(0.6, force=0.25, speed=0.2)) is True
    assert time.monotonic() - t0 > STROKE_S  # the move ended at once: it waited for the fingers
    assert arm.gripper_state().position == pytest.approx(0.6, abs=0.01)
    sent = fake.setpoints[GRIPPER]
    assert sent
    for m in sent:
        assert (m.position, m.speed, m.force) == pytest.approx((0.6, 0.2, 0.25))
        assert bytes(m.token) == TOKEN


def test_a_bare_position_uses_the_default_speed_and_force(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, gripper=1) is True
    m = fake.setpoints[GRIPPER][-1]
    assert (m.position, m.speed, m.force) == pytest.approx((1.0, 0.5, 0.5))


def test_the_fingers_wait_for_the_arm_to_execute(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.plan_for(PLAN_S)
    arm.begin_action(FakeCtx(), None)
    seen = []  # (phase, gripper setpoints the driver had by then)
    assert arm.go_to_joint_config(
        Q, gripper=0.6, feedback=lambda fb: seen.append((fb.phase, len(fake.setpoints[GRIPPER])))
    )
    assert seen == [("planning", 0), ("executing", 0)]
    assert fake.setpoints[GRIPPER]


def test_a_plan_that_fails_never_moves_the_fingers(arm_env):
    arm, _, fake = arm_env
    fake.plan_for(PLAN_S)
    fake.set_result("go_to_joint_config", PLANNING_FAILED)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, gripper=0.6) is False
    assert "PLANNING_FAILED" in arm.last_error
    time.sleep(0.1)  # nothing on its way either
    assert not fake.setpoints[GRIPPER]


def test_fingers_already_still_do_not_hold_the_move_up(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.hold_goals(MOVE_S)  # the fake's fingers never move: judged still while the arm moves
    arm.begin_action(FakeCtx(), None)
    t0 = time.monotonic()
    assert arm.go_to_joint_config(Q, gripper=0.6) is True
    assert time.monotonic() - t0 < MOVE_S + STILL_S  # not judged again from the move's end


def test_a_move_that_reports_nothing_still_sends_the_fingers(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.mute_feedback()  # "executing" is never seen: the fingers go once the arm has succeeded
    fake.gripper_stroke(0.4)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, gripper=0.6) is True
    assert arm.gripper_state().position == pytest.approx(0.6, abs=0.01)


def test_a_failed_move_does_not_wait_for_the_fingers(arm_env):
    arm, _, fake = arm_env
    fake.hold_goals(0.3)
    fake.gripper_stroke(5.0)
    fake.set_result("go_to_joint_config", PATH_TOLERANCE_VIOLATED)
    arm.begin_action(FakeCtx(), None)
    t0 = time.monotonic()
    assert arm.go_to_joint_config(Q, gripper=0.6) is False
    assert time.monotonic() - t0 < 1.0
    assert "PATH_TOLERANCE_VIOLATED" in arm.last_error
    assert fake.setpoints[GRIPPER]  # commanded once the arm executed: they finish their stroke


def test_execute_joint_trajectory_failure_is_its_result(arm_env):
    arm, _, fake = arm_env
    fake.gripper_stroke(5.0)
    fake.set_result("execute_joint_trajectory", PATH_TOLERANCE_VIOLATED)
    arm.begin_action(FakeCtx(), None)
    t0 = time.monotonic()
    res = arm.execute_joint_trajectory(["arm_joint_1"], [(0.5, [0.1], [0.0])], gripper=0.6)
    assert res.error_code == PATH_TOLERANCE_VIOLATED
    assert time.monotonic() - t0 < 1.0


def test_cancel_during_the_move(arm_env):
    arm, _, fake = arm_env
    ctx = FakeCtx()
    fake.hold_goals(5.0)
    arm.begin_action(ctx, None)
    threading.Timer(0.3, ctx.cancel).start()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        arm.go_to_joint_config(Q, gripper=0.6)
    assert time.monotonic() - t0 < 0.8
    assert fake.cancelled("go_to_joint_config")


def test_cancel_while_the_fingers_finish(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    ctx = FakeCtx()
    fake.gripper_stroke(5.0)  # the arm is done at once; the fingers are not
    arm.begin_action(ctx, None)
    threading.Timer(0.5, ctx.cancel).start()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        arm.go_to_joint_config(Q, gripper=0.6)
    assert time.monotonic() - t0 < 0.8


def test_estop_while_the_fingers_finish_returns_false(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.gripper_stroke(5.0)
    arm.begin_action(FakeCtx(), None)
    threading.Timer(0.5, fake.engage_estop).start()
    t0 = time.monotonic()
    assert arm.go_to_joint_config(Q, gripper=0.6) is False
    assert time.monotonic() - t0 < 1.5
    assert "gripper" in arm.last_error and "E-STOPPED" in arm.last_error


def test_no_gripper_sends_no_setpoint(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.hold_goals(0.3)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q) is True
    assert not fake.setpoints[GRIPPER]


@pytest.mark.parametrize("move", MOVES)
def test_mock_moves_the_fingers(ros, move):
    node = Node("arm_mock_gripper_with_a_move")
    arm = ArmInterface(node, ReentrantCallbackGroup(), mock=True)
    try:
        arm.begin_action(FakeCtx(), None)
        assert MOVES[move](arm, 0.7) is True
        assert arm.gripper_state().position == pytest.approx(0.7)
    finally:
        arm.end_action()
        node.destroy_node()
