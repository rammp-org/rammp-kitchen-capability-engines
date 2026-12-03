"""The fridge hook's release against the fake driver: open_hook_hold_before_release.

SpringDriver adds the driver behaviour the release depends on (kinova-gen3-driver's Supervisor): a
finished impedance trajectory leaves the reference at its last sample, the closed jaws hold the arm
off that reference, and the arm goes to the reference when the jaws open; a position trajectory
leaves the reference at its last sample.
"""

import threading

import numpy as np
import pytest
from fake_driver import SETPOINT_QOS, FakeCtx, FakeDriver
from fridge_hook import push_open
from rammp_arm_interfaces.msg import GripperSetpoint
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from capability_engine.arm import ArmInterface

PLANNED = np.radians(
    [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
)  # where the pull's trajectory ended
# run 113 (r13-2stage10-zeta15): the bar held J5 6.4 deg and J7 -7.0 deg off the planned stop
HELD = PLANNED + np.radians([-1.0, -0.6, -0.6, 1.7, 6.4, -0.8, -7.0])


class SpringDriver(FakeDriver):
    def __init__(self):
        super().__init__()
        self.reference = list(PLANNED)
        self.set_joints(HELD)
        self.set_gripper(0.76)
        self.order = []  # the release's events at the driver, in order
        self.create_subscription(
            GripperSetpoint,
            "/setpoint/gripper",
            self._on_gripper,
            SETPOINT_QOS,
            callback_group=self._group,
        )

    def _srv_open_stream(self, request, response):
        self.order.append(f"open {request.controller}")
        return super()._srv_open_stream(request, response)

    def _run_goal(self, name, handle):
        result = super()._run_goal(name, handle)
        if name == "execute_joint_trajectory" and result.error_code == 0:
            self.order.append("trajectory")
            self.reference = list(handle.request.trajectory.points[-1].positions)
        return result

    def _on_gripper(self, m):
        if m.position < 0.2 and "jaws open" not in self.order:
            self.order.append("jaws open")
            self.set_joints(self.reference)  # nothing holds the arm off its reference any more
            self.set_gripper(m.position)


@pytest.fixture
def spring(ros):
    fake = SpringDriver()
    node = Node("arm_test_engine")
    arm = ArmInterface(node, ReentrantCallbackGroup())
    executor = MultiThreadedExecutor()
    executor.add_node(fake)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    arm.begin_action(FakeCtx(), None)
    yield arm, fake
    arm.end_action()
    executor.shutdown()
    spinner.join()
    node.destroy_node()
    fake.destroy_node()


def moved_deg(arm):
    return np.degrees(np.abs(np.asarray(arm.joint_states().position) - HELD)).max()


def test_without_the_hold_the_wrist_goes_back_to_the_planned_stop(spring, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", False)
    push_open._release(arm, hold=True)
    assert fake.order == ["jaws open"]
    assert moved_deg(arm) == pytest.approx(7.0, abs=0.01)


def test_the_hold_keeps_the_arm_at_its_measured_joints_when_the_jaws_open(spring, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    push_open._release(arm, hold=True)
    assert fake.order == ["trajectory", "jaws open"]
    (goal,) = fake.goals["execute_joint_trajectory"]
    assert goal.control_mode == 0  # position control
    assert [p.time_from_start.nanosec for p in goal.trajectory.points] == [0, 100_000_000]
    for point in goal.trajectory.points:
        np.testing.assert_allclose(point.positions, HELD, atol=1e-6)
        assert not any(point.velocities)
    assert moved_deg(arm) == pytest.approx(0.0, abs=0.01)


def test_the_hold_opens_no_streaming_session(spring, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    push_open._release(arm, hold=True)
    assert not fake.requests["open_stream"] and not fake.requests["close_stream"]
    assert not fake.setpoints["/setpoint/joint_position"]
    assert not fake.session_open()


def test_a_position_move_after_the_held_release_starts_at_the_measured_joints(spring, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    push_open._release(arm, hold=True)
    arm.move_joints([HELD + np.radians(3.0)])  # as the back-off: position control, from the arm
    goal = fake.goals["execute_joint_trajectory"][-1]
    assert goal.control_mode == 0
    np.testing.assert_allclose(goal.trajectory.points[0].positions, HELD, atol=1e-6)


def test_a_release_that_is_not_the_hooks_is_not_held(spring, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    push_open._release(arm)
    assert fake.order == ["jaws open"]


@pytest.fixture
def said(monkeypatch):
    lines = []
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    monkeypatch.setattr(push_open, "say", lines.append)
    return lines


def test_the_hold_says_how_far_the_arm_is_from_the_joints_it_sent(spring, said):
    arm, fake = spring
    push_open._release(arm, hold=True)
    assert "now 0.00 deg from them" in said[0]


def test_a_refused_trajectory_still_opens_the_jaws(spring, said):
    arm, fake = spring
    fake.accept("execute_joint_trajectory", False)
    push_open._release(arm, hold=True)
    assert fake.order == ["jaws open"]
    assert "no hold at the measured joints" in said[0] and "REJECTED" in said[0]
    assert float(arm.gripper_state().position) < 0.2


def test_a_failed_accepted_trajectory_keeps_the_jaws_closed(spring, said):
    arm, fake = spring
    fake.set_result("execute_joint_trajectory", -4)
    with pytest.raises(
        push_open.Refused, match="ended the hold with -4.*jaws kept closed.*release_only"
    ):
        push_open._release(arm, hold=True)
    assert "jaws open" not in fake.order
    assert float(arm.gripper_state().position) > 0.2


def test_a_successful_trajectory_off_target_keeps_the_jaws_closed(spring, said, monkeypatch):
    from dataclasses import replace

    arm, fake = spring
    read = arm.joint_states

    def off_target():
        js = read()
        if fake.order == ["trajectory"]:
            return replace(js, position=js.position + np.radians(0.3))
        return js

    monkeypatch.setattr(arm, "joint_states", off_target)
    with pytest.raises(push_open.Refused, match="0.30 deg.*jaws kept closed.*release_only"):
        push_open._release(arm, hold=True)
    assert fake.order == ["trajectory"]
    assert float(arm.gripper_state().position) > 0.2


def test_a_moving_arm_is_not_held(spring, said, monkeypatch):
    arm, fake = spring
    # the fake driver reports zero velocity
    monkeypatch.setattr(push_open, "HOLD_STILL_DEG_S", -1.0)
    push_open._release(arm, hold=True)
    assert fake.order == ["jaws open"] and not fake.goals["execute_joint_trajectory"]
    assert "the fastest joint at 0.0 deg/s" in said[0]


def test_an_old_joint_reading_is_not_held(spring, said, monkeypatch):
    arm, fake = spring
    monkeypatch.setattr(push_open, "HOLD_FRESH_S", -1.0)
    push_open._release(arm, hold=True)
    assert fake.order == ["jaws open"] and not fake.goals["execute_joint_trajectory"]
    assert "ms old" in said[0]
