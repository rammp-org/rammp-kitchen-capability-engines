"""The fridge hook's release against the fake driver: open_hook_hold_before_release.

SpringDriver adds the driver behaviour the release depends on (kinova-gen3-driver's Supervisor): a
finished impedance trajectory leaves the reference at its last sample, the closed jaws hold the arm
off that reference, and the arm goes to the reference when the jaws open; closing a streaming
session latches the reference at the measured joints.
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

    def _srv_close_stream(self, request, response):
        with self._lock:
            self.reference = list(self._joints)  # close_stream: hold at MEASURED q
        self.order.append("close")
        return super()._srv_close_stream(request, response)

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
    assert fake.order == ["open joint_position", "close", "jaws open"]
    assert not any(fake.requests["open_stream"][0].gains.custom.kq)  # position control: no gains
    np.testing.assert_allclose(
        fake.setpoints["/setpoint/joint_position"][-1].values, HELD, atol=1e-6
    )
    assert moved_deg(arm) == pytest.approx(0.0, abs=0.01)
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


def test_a_refused_session_still_opens_the_jaws(spring, monkeypatch):
    arm, fake = spring
    said = []
    monkeypatch.setattr(push_open, "HOLD_BEFORE_RELEASE", True)
    monkeypatch.setattr(push_open, "say", said.append)
    fake.set_controllers([("joint_position", ["joint_position"], False)])
    push_open._release(arm, hold=True)
    assert fake.order == ["jaws open"]
    assert "no hold at the measured joints" in said[0]
    assert float(arm.gripper_state().position) < 0.2
