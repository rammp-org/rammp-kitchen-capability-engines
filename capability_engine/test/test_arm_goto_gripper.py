"""`gripper=` on the planned moves: the fingers go with the arm, and are there when it returns."""

import threading
import time

import pytest
from fake_driver import FakeCtx
from rammp_arm import TOOL_Z
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node

from capability_engine import arm as arm_module
from capability_engine.arm import ArmInterface, GripperTarget, JointTarget, PoseTarget
from capability_engine.driver_state import ControlTaken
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
PLANNING_FAILED, PREEMPTED, PATH_TOLERANCE_VIOLATED = -7, -6, -4


def setpoints_after(fake, seconds):
    """[how many gripper setpoints the fake has `seconds` from now], filled in then."""
    seen = []
    threading.Timer(seconds, lambda: seen.append(len(fake.setpoints[GRIPPER]))).start()
    return seen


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


def test_the_fingers_move_while_the_arm_does(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.hold_goals(MOVE_S)
    fake.gripper_stroke(0.3)
    arm.begin_action(FakeCtx(), None)
    sent_mid_move = setpoints_after(fake, MOVE_S / 2)
    t0 = time.monotonic()
    assert arm.go_to_joint_config(Q, gripper=0.6) is True
    assert sent_mid_move[0] > 0
    assert time.monotonic() - t0 < MOVE_S + STILL_S  # their stroke was over before the arm's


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
    fake.hold_goals(0.6)
    fake.gripper_stroke(0.4)
    arm.begin_action(FakeCtx(), None)
    sent_mid_move = setpoints_after(fake, 0.3)
    assert arm.go_to_joint_config(Q, gripper=0.6) is True
    assert sent_mid_move == [0]  # not while the arm may still be planning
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


def test_a_monitor_that_stops_the_move_at_once_never_sends_the_fingers(arm_env):
    arm, _, fake = arm_env
    fake.hold_goals(1.0)
    arm.begin_action(FakeCtx(), None)
    res = arm.execute_joint_trajectory(
        ["arm_joint_1"], [(0.5, [0.1], [0.0])], gripper=0.6, monitor=lambda: True
    )
    assert res.error_code == PREEMPTED and arm.monitor_stopped
    time.sleep(0.1)  # nothing on its way either
    assert not fake.setpoints[GRIPPER]


def test_a_monitor_stop_the_driver_reports_as_success_never_sends_the_fingers(arm_env):
    arm, _, fake = arm_env
    fake.hold_goals(1.0)
    fake.set_result_after_cancel("execute_joint_trajectory", 0)  # it had just finished
    arm.begin_action(FakeCtx(), None)
    res = arm.execute_joint_trajectory(
        ["arm_joint_1"], [(0.5, [0.1], [0.0])], gripper=0.6, monitor=lambda: True
    )
    assert res.error_code == 0 and arm.monitor_stopped
    time.sleep(0.1)  # nothing on its way either
    assert not fake.setpoints[GRIPPER]


def test_fingers_still_moving_get_nothing_past_their_limit(arm_env, monkeypatch):
    arm, _, fake = arm_env
    at_the_goal(fake)
    monkeypatch.setattr(arm_module, "GRIPPER_TIMEOUT_S", 0.1)
    fake.hold_goals(0.8)
    fake.gripper_stroke(5.0)
    arm.begin_action(FakeCtx(), None)
    assert arm.go_to_joint_config(Q, gripper=0.6) is True
    assert 1 <= len(fake.setpoints[GRIPPER]) <= 7  # 0.1 s at 50 Hz, not the 0.8 s of the move


def test_a_bad_gripper_target_is_refused_before_the_arm_moves(arm_env):
    arm, _, fake = arm_env
    arm.begin_action(FakeCtx(), None)
    with pytest.raises(ValueError):
        arm.go_to_joint_config(Q, gripper=GripperTarget(0.6, force="tight"))
    assert not fake.goals["go_to_joint_config"]


def test_no_setpoint_while_the_arm_must_not_be_commanded(arm_env, monkeypatch):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.hold_goals(0.4)
    arm.begin_action(FakeCtx(), None)
    monkeypatch.setattr(arm._driver, "not_ready", lambda sender_id: "taken, say")
    assert arm.go_to_joint_config(Q, gripper=0.6) is False  # the arm arrived; the fingers did not
    assert "gripper: taken, say" in arm.last_error
    assert not fake.setpoints[GRIPPER]


def test_control_taken_while_the_fingers_finish_raises(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.enforce_arbitration()
    fake.gripper_stroke(5.0)
    arm.begin_action(FakeCtx(), TOKEN)
    threading.Timer(0.5, fake.seize, args=("teleop",)).start()
    t0 = time.monotonic()
    with pytest.raises(ControlTaken):
        arm.go_to_joint_config(Q, gripper=0.6)
    assert time.monotonic() - t0 < 1.5


def test_the_action_ending_while_the_fingers_finish_returns_false(arm_env):
    arm, _, fake = arm_env
    at_the_goal(fake)
    fake.gripper_stroke(5.0)
    arm.begin_action(FakeCtx(), None)
    threading.Timer(0.5, arm.end_action).start()
    t0 = time.monotonic()
    assert arm.go_to_joint_config(Q, gripper=0.6) is False
    assert time.monotonic() - t0 < 1.5
    assert arm.last_error == arm_module.ACTION_ENDED_MESSAGE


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
