"""The driver contract: what box-opening checks before the kinova-gen3-ros2
driver moves the arm, and how it reads the driver's results and gripper."""

import math

import pytest
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from box_opening.constants import JOINT_VMAX
from box_opening.runtime.driver import (
    GripperWait,
    dilate,
    refusal,
    result_message,
    rmw_refusal,
    setpoint_position,
)

NAMES = ["joint_%d" % i for i in range(1, 8)]


def _traj(rows, times, vel=None, acc=None):
    t = JointTrajectory()
    t.joint_names = list(NAMES)
    for k, (row, tt) in enumerate(zip(rows, times, strict=False)):
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in row]
        p.velocities = [float(v) for v in (vel[k] if vel else [0.0] * 7)]
        p.accelerations = [float(v) for v in (acc[k] if acc else [0.0] * 7)]
        p.time_from_start.sec = int(tt)
        p.time_from_start.nanosec = int(round((tt - int(tt)) * 1e9))
        t.points.append(p)
    return t


# cuRobo stamps point k at (k + 1) * dt and the re-timer starts at first_dt:
# a real trajectory's first point is never at t=0, so these fixtures aren't.


def _secs(p):
    return p.time_from_start.sec + p.time_from_start.nanosec * 1e-9


def test_dilate_stretches_time_and_scales_the_profile_consistently():
    # the driver has no speed_scale: a leg flown at half speed must reach it
    # as twice the duration with half the velocity and a quarter of the
    # acceleration, or its Hermite interpolation no longer matches the path
    t = _traj(
        [[0.0] * 7, [0.1] * 7, [0.2] * 7],
        [0.0, 0.5, 1.0],
        vel=[[0.0] * 7, [0.2] * 7, [0.0] * 7],
        acc=[[0.4] * 7, [0.0] * 7, [-0.4] * 7],
    )
    out = dilate(t, 0.5)
    assert [_secs(p) for p in out.points] == pytest.approx([0.0, 1.0, 2.0])
    assert list(out.points[1].velocities) == pytest.approx([0.1] * 7)
    assert list(out.points[0].accelerations) == pytest.approx([0.1] * 7)
    assert [list(p.positions) for p in out.points] == [[0.0] * 7, [0.1] * 7, [0.2] * 7]
    # the planned trajectory itself is untouched: a replan or retry reuses it
    assert _secs(t.points[-1]) == pytest.approx(1.0)
    assert list(t.points[1].velocities) == pytest.approx([0.2] * 7)


def test_start_gate_is_wrap_aware_and_tolerates_small_drift():
    # joint_3 sits on the +/-pi seam at HOME: -pi+0.01 is 0.01 rad from +pi
    live = [0.0, 0.0, math.pi, 0.0, 0.0, 0.0, 0.0]
    start = [0.03, 0.0, -math.pi + 0.01, 0.0, 0.0, 0.0, 0.0]
    end = [0.05, 0.0, -math.pi + 0.01, 0.0, 0.0, 0.0, 0.0]
    assert refusal(_traj([start, end], [0.02, 1.0]), live, JOINT_VMAX) is None


def test_a_trajectory_starting_away_from_the_arm_is_refused():
    # the driver commands the first waypoint at once, wherever the arm is
    t = _traj([[0.1] + [0.0] * 6, [0.2] + [0.0] * 6], [0.02, 1.0])
    assert refusal(t, [0.0] * 7, JOINT_VMAX) is not None


def test_a_trajectory_over_the_joint_velocity_limits_is_refused():
    t = _traj([[0.0] * 7, [0.1] * 7], [0.02, 1.0], vel=[[0.0] * 7, [2.0] + [0.0] * 6])
    assert refusal(t, [0.0] * 7, JOINT_VMAX) is not None


def test_a_trajectory_without_a_velocity_profile_is_refused():
    t = _traj([[0.0] * 7, [0.1] * 7], [0.02, 1.0])
    for p in t.points:
        p.velocities = []
    assert refusal(t, [0.0] * 7, JOINT_VMAX) is not None


def test_a_trajectory_with_no_timing_is_refused():
    # every point stamped 0: the driver would complete it "instantly",
    # commanding the final waypoint in one step
    t = _traj([[0.0] * 7, [0.01] * 7, [0.02] * 7], [0.0, 0.0, 0.0])
    assert refusal(t, [0.0] * 7, JOINT_VMAX) is not None


def test_driver_failures_read_as_the_code_and_the_drivers_reason():
    msg = result_message(-9, "halted: emergency stop")
    assert "HALTED" in msg and "emergency stop" in msg


def test_an_unauthorized_goal_says_why():
    # the manifest runs arbitration disabled; if that changes, a client that
    # sends no control token must not read as a mystery failure
    assert "token" in result_message(-8, "")


@pytest.mark.parametrize("knuckle, setpoint", [(0.8, 1.0), (0.0, 0.0), (0.4, 0.5), (1.2, 1.0), (-0.1, 0.0)])
def test_knuckle_commands_become_the_drivers_normalized_setpoint(knuckle, setpoint):
    assert setpoint_position(knuckle) == pytest.approx(setpoint)


def test_gripper_already_at_its_target_is_done_at_once():
    w = GripperWait(target=0.0, start=0.002, t0=0.0)
    assert w.update(0.002, 0.02, fresh=True) == (True, 0.002, False)


@pytest.mark.parametrize("closed", [0.7696, 0.7896, 0.790, 0.7928])
def test_a_gripper_already_closed_on_air_is_done_not_failed(closed):
    """Field 2026-09-16: `press:close -> failed (gripper at 0.790)` with the
    fingers already shut from an earlier run. A 2F-85 closed on air never
    reaches the 0.8 knuckle target — preflight read 0.987 and 0.991 of full
    travel that morning, 0.7896 and 0.7928 rad — so the at-target check
    missed, nothing needed to move, and "never moved" called a closed
    gripper a failure. Flatbot 2026-10-23: shut at 0.7696, the same failure
    at the 0.02 tolerance ("gripper at 0.770 (overlapped)")."""
    from box_opening.constants import GRIPPER_CMD_CLOSED

    w = GripperWait(target=GRIPPER_CMD_CLOSED, start=closed, t0=0.0)
    assert w.update(closed, 8.0, fresh=True) == (True, closed, False)


def test_opening_fully_is_done_on_arrival_and_not_a_stall():
    w = GripperWait(target=0.0, start=0.8, t0=0.0)
    assert w.update(0.4, 0.1, fresh=True) is None
    assert w.update(0.0, 0.2, fresh=True) == (True, 0.0, False)


def test_closing_on_the_knob_settles_short_of_the_target_as_stalled():
    w = GripperWait(target=0.8, start=0.0, t0=0.0)
    for pos, t in [(0.2, 0.10), (0.38, 0.20), (0.386, 0.25), (0.387, 0.30), (0.387, 0.35)]:
        assert w.update(pos, t, fresh=True) is None
    assert w.update(0.387, 0.45, fresh=True) == (True, 0.387, True)


def test_a_gripper_that_never_moves_fails():
    w = GripperWait(target=0.8, start=0.0, t0=0.0)
    for t in (0.2, 0.4, 0.6, 0.8):
        assert w.update(0.0, t, fresh=True) is None
    ok, _pos, _stalled = w.update(0.0, 1.0, fresh=True)
    assert ok is False


def test_a_joint_state_gap_never_reads_as_settled():
    w = GripperWait(target=0.8, start=0.0, t0=0.0)
    assert w.update(0.4, 0.10, fresh=True) is None
    assert w.update(0.4, 0.15, fresh=True) is None  # still: settling starts
    assert w.update(0.4, 0.35, fresh=False) is None  # stream gap: no verdict
    assert w.update(0.4, 0.40, fresh=True) is None  # settling restarts here
    assert w.update(0.4, 0.50, fresh=True) is None
    assert w.update(0.4, 0.56, fresh=True) == (True, 0.4, True)


def test_a_shell_not_speaking_cyclone_is_refused():
    # Fast DDS discovers the driver's Cyclone nodes and then loses their data
    assert rmw_refusal({}) is not None
    assert rmw_refusal({"RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}) is not None
    assert rmw_refusal({"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}) is None


def test_the_closed_knuckle_has_one_value_the_urdfs_limit():
    """Sweep grip-g-02: the closed knuckle was written 0.8 in four places
    (constants, the driver's tier, the kinematics, the grip band's check).
    One definition now, constants.GRIPPER_CMD_CLOSED, and it is the
    2F-85's knuckle upper limit in flatbot's URDF."""
    import xml.etree.ElementTree as ET

    from conftest import fixture_path

    from box_opening import constants
    from box_opening.runtime import driver, kinematics

    assert driver.KNUCKLE_CLOSED_RAD == kinematics.GRIPPER_CLOSED_RAD == constants.GRIPPER_CMD_CLOSED
    root = ET.parse(fixture_path("arm_flatbot_20261021.urdf")).getroot()
    (knuckle,) = (j for j in root.iter("joint") if j.get("name", "").endswith("robotiq_85_left_knuckle_joint"))
    assert float(knuckle.find("limit").get("upper")) == constants.GRIPPER_CMD_CLOSED


def test_the_drivers_diagnostics_say_its_link_and_its_e_stop():
    from types import SimpleNamespace

    from box_opening.runtime.driver import driver_health_from, health_refusal

    kv = lambda k, v: SimpleNamespace(key=k, value=v)  # noqa: E731
    link = SimpleNamespace(
        name="kinova_gen3_node: Arm link", message="faulted", values=[kv("link_state", "faulted"), kv("reason", "")]
    )
    arb = SimpleNamespace(name="kinova_gen3_node: Arbitration", message="", values=[kv("estopped", "True")])
    other = SimpleNamespace(name="scene_camera: Arm link?", message="", values=[kv("link_state", "running")])
    h = driver_health_from(SimpleNamespace(status=[link]))
    assert h == {"link_state": "faulted", "link_reason": "faulted"}  # no reason: the status's message
    h = driver_health_from(SimpleNamespace(status=[arb, other]), h)  # another node's status changes nothing
    assert h["link_state"] == "faulted" and h["estopped"] is True
    assert "faulted" in health_refusal(h) and "/clear_faults" in health_refusal(h)
    two_lines = {"link_state": "faulted", "link_reason": "KortexTransport: WRONG_SERVOING_MODE\ndescription: low level"}
    assert "(KortexTransport: WRONG_SERVOING_MODE description: low level)" in health_refusal(two_lines)
    assert "e-stopped" in health_refusal({"link_state": "running", "estopped": True})
    assert health_refusal({"link_state": "running", "estopped": False}) is None
    assert health_refusal(None) is None and health_refusal({}) is None


def test_the_drivers_contact_monitor_says_its_mode_its_thresholds_and_a_latched_stop():
    from types import SimpleNamespace

    from box_opening.runtime import driver as drv

    kv = lambda k, v: SimpleNamespace(key=k, value=v)  # noqa: E731
    observe = SimpleNamespace(
        name="kinova_gen3_node: Contact detection",
        message="observe mode: not stopping the arm; 2 would-be trips, last on joint 4",
        values=[
            kv("detection", "observe"),
            kv("phase", "armed"),
            kv("profile", "default"),
            kv("thresholds_nm", "16, 16, 12, 12, 4, 4, 4"),
            kv("would_trips", "2"),
            kv("last_trip_joint", "4"),
            kv("last_trip_residual_nm", "1, 2, 3, 13.5, 0, 0, 0"),
        ],
    )
    h = drv.driver_health_from(SimpleNamespace(status=[observe]))
    c = h["contact"]
    assert (c["detection"], c["phase"], c["profile"], c["would_trips"]) == ("observe", "armed", "default", 2)
    assert c["thresholds_nm"] == [16, 16, 12, 12, 4, 4, 4] and c["last_trip_residual_nm"][3] == 13.5
    assert drv.health_refusal(h) is None  # observe stops nothing
    latched = SimpleNamespace(
        name="kinova_gen3_node: Contact detection",
        message="stopped on contact: joint 2",
        values=[kv("detection", "enforce"), kv("phase", "latched")],
    )
    why = drv.health_refusal(drv.driver_health_from(SimpleNamespace(status=[latched])))
    assert "stopped the arm on contact" in why and "/clear_faults" in why
    # the driver's contact stop is the arm not the run's to move, as the e-stop is
    assert drv.CONTACT_STOP == -11 and drv.CONTACT_STOP in drv.LOST_CONTROL and drv.RESULT_NAMES[-11] == "CONTACT_STOP"


def test_free_air_executions_fly_under_the_default_thresholds_and_the_rest_loose():
    from box_opening.runtime.driver import contact_profile_for

    assert contact_profile_for(["home"]) == contact_profile_for(["reach:look"]) == "default"
    assert contact_profile_for(["clear-margin", "home"]) == "default"
    # the wrist survey's looks (tasks/survey): free air, high over where a counter may stand
    assert contact_profile_for(["survey:look-1"]) == contact_profile_for(["survey:look-again-1"]) == "default"
    for names in (
        ["reach:re-aim", "reach:slide-in", "depth:approach", "depth:press"],
        ["grip:down"],
        ["lid:lift", "lid:clear", "lid:carry", "place:down", "place:touch"],
        ["place:retreat"],
        ["reach:look", "reach:re-aim"],
        [],
    ):
        assert contact_profile_for(names) == "loose", names


def test_the_line_ups_wrist_turns_and_the_way_ins_free_air_flown_alone_are_free_air():
    """The line-up's wrist turn is the run's own look under another name, flown over the user's lap and stood at
    for up to the whole line-up: the driver's DEFAULT thresholds, not LOOSE. So is the way in's free air where it
    is an execution of its own (air_control=position: position control, no guard of the run's, nothing met on
    purpose). With the stroke in the same execution, as it flew, the execution ends on the button: LOOSE."""
    from box_opening.runtime.driver import contact_profile_for

    assert contact_profile_for(["line-up:view"]) == contact_profile_for(["line-up:rest"]) == "default"
    assert contact_profile_for(["reach:re-aim", "reach:slide-in", "depth:turn"]) == "default"
    assert contact_profile_for(["reach:re-aim", "reach:slide-in"]) == "default"
    for names in (
        ["reach:re-aim", "reach:slide-in", "depth:approach", "depth:press"],  # the flown one-execution form
        ["reach:re-aim", "reach:slide-in", "depth:turn", "depth:approach", "depth:press"],
        ["depth:approach", "depth:press"],  # the stroke as an execution of its own
        ["depth:turn", "depth:press"],
        ["reach:look", "reach:re-aim"],  # a mix the run does not fly: not vouched for
    ):
        assert contact_profile_for(names) == "loose", names


def test_the_touchs_thresholds_are_the_torques_its_force_puts_on_each_joint_within_the_drivers_ceilings():
    """2026-12-07, item 21: the driver's contact thresholds for the press's touch (driver.touch_thresholds): a
    force straight up on the pads shows on each joint as J^T f, |J_z| x F; each threshold that. A joint the
    press turns by less than CONTACT_WATCH_MIN_NM watches nothing of it (its ceiling). None where no joint
    watches, or where the force turns a joint past the driver's ceiling for it (the driver refuses those, and
    one at the ceiling would stop short of the force)."""
    import numpy as np

    from box_opening.runtime import driver

    J = np.zeros((3, 7))
    J[2] = [0.0, -0.6, 0.1, 0.35, 0.0, -0.5, 0.0]  # m/rad, at 12 N: 7.2, 1.2, 4.2, 6.0 N·m on joints 2, 3, 4, 6
    th = driver.touch_thresholds(J, 12.0)
    assert th == pytest.approx([30.0, 7.2, 22.0, 4.2, 7.0, 6.0, 7.0])
    assert driver.touch_thresholds(J, 12.0, watch_min=8.0) is None  # no joint turned that much
    J[2, 5] = -0.9  # joint 6 turned 10.8 N·m, past its 7
    assert driver.touch_thresholds(J, 12.0) is None
    assert driver.touch_thresholds(np.zeros((3, 7)), 12.0) is None
    assert driver.touch_thresholds(np.zeros((3, 6)), 12.0) is None
