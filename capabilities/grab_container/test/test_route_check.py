"""Route selection and local continuation checks using a small serial URDF."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from capability_engine.arm import Plan
from scipy.spatial.transform import Rotation

from grab_container import grasp, route_check, stream
from grab_container.node import Capability

HOME = np.zeros(7)
POINT = np.array([0.61, -0.319, 0.226])
TOOL_CAMERA = np.eye(3), np.zeros(3)


@pytest.fixture
def description():
    joints = [
        """<joint name="mount" type="fixed"><parent link="arm_mount"/><child link="base"/>
        <origin xyz=".1 .2 .3" rpy="0 1.5707963267948966 0"/></joint>"""
    ]
    parent = "base"
    for i in range(1, 8):
        child = f"link_{i}"
        joints.append(
            f"""<joint name="arm_joint_{i}" type="continuous"><parent link="{parent}"/><child link="{child}"/>
            <origin xyz=".1 0 0"/><axis xyz="0 0 1"/></joint>"""
        )
        parent = child
    return (
        '<robot name="fixture">'
        + "".join(joints)
        + """<joint name="tool" type="fixed"><parent link="link_7"/><child link="arm_tool_frame"/>
          <origin xyz=".1 0 0"/></joint></robot>"""
    )


def test_candidate_order():
    assert route_check.candidate_angles(-45) == [-45, -60, -30, -75, -15, 0, 15, 30, 45, 60, 75, 90]
    assert route_check.candidate_angles(30)[0] == 30
    assert route_check.candidate_angles(30).count(30) == 1


@pytest.mark.parametrize("preferred_wrist", [12.0, 25.0])
def test_select_first_passing_preferred_wrist(monkeypatch, description, preferred_wrist):
    plan = Plan(True, "", q=np.zeros((2, 7)))
    arm = SimpleNamespace(plan_to_pose=Mock(return_value=plan), plan_to_joints=Mock(return_value=plan))
    check = Mock(side_effect=[route_check.CheckedStream(plan, plan, wrist) for wrist in (preferred_wrist, 28.0)])
    monkeypatch.setattr(route_check, "check_stream", check)
    candidate, _ = route_check.select(
        arm, route_check.ToolModel(description), POINT, TOOL_CAMERA, HOME, -45, 0.10, Mock(), Mock()
    )
    assert candidate.around == (-45 if preferred_wrist >= 20 else -60)
    assert check.call_count == (1 if preferred_wrist >= 20 else 2)
    assert all(call.kwargs["posture_pull"] == 0.0 for call in check.call_args_list)


def test_no_candidate_keeps_arm_at_home(monkeypatch, description):
    model = route_check.ToolModel(description)
    arm = Mock()
    arm.not_ready.return_value = None
    arm.go_to_preset.return_value = True
    arm.raw_joints.return_value = HOME
    arm.robot_description.return_value = description
    arm.get_state.return_value = {"ee_pos": np.r_[model.fk(HOME)[0], [0, 0, 0, 1]]}
    arm.plan_to_pose.return_value = Plan(False, "IK_FAIL")
    node = SimpleNamespace(
        mock=False,
        arm=arm,
        cfg={"check_streamed_route": True, "grasp_around_deg": -45.0, "approach_free_space": False},
    )
    monkeypatch.setattr(
        route_check.scene,
        "locate_container",
        lambda *_: (POINT, SimpleNamespace(instance_id="food_container_1", score=0.9)),
    )
    monkeypatch.setattr(route_check.scene, "tool_T_cam", lambda *_: TOOL_CAMERA)
    with pytest.raises(grasp.Abort, match=r"No clear grab route at 0\.69 m from the arm mount\. Details: ") as e:
        Capability._grab(node, None, None, None, True, Mock(), Mock(), {}, "streamed", 0.10, use_selection=False)
    assert "farther" not in str(e.value) and "back the chair" not in str(e.value)  # no advice the reasons don't give
    arm.go_to_preset.assert_called_once_with("home")
    assert arm.plan_to_pose.call_count == len(route_check.candidate_angles(-45))
    for command in (arm.go_to_ee_pose, arm.go_to_joint_config, arm.execute_joint_trajectory, arm.stream, arm.gripper):
        command.assert_not_called()


def test_fk_known_joint_pose_pair(description):
    model = route_check.ToolModel(description)
    joints = np.r_[[np.pi / 2, -np.pi / 2], np.zeros(5)]
    pos, rotation, _, _ = model.fk(joints)
    np.testing.assert_allclose(pos, [0.1, 0.3, -0.4], atol=1e-10)
    np.testing.assert_allclose(rotation.as_rotvec(), [0, np.pi / 2, 0], atol=1e-10)


def test_continuation_rejects_branch_loss(description):
    model = route_check.ToolModel(description)
    position, rotation, _, _ = model.fk(HOME)
    path = stream.FilletPath(position, None, position + [0.05, 0, 0])
    with pytest.raises(route_check.Rejected, match="local IK lost the view branch"):
        model.follow(HOME, path, Rotation.from_quat(rotation.as_quat()), Mock())


def test_approach_posture_preference_changes_swivel_at_same_tool_target(description, monkeypatch):
    model = route_check.ToolModel(description)
    seed = np.array([0.5, -0.7, 0.3, -0.25, 0.2, -0.2, 0.05])
    start, rotation, linear, angular = model.fk(seed)
    _, _, vectors = np.linalg.svd(np.vstack((linear, angular)))
    monkeypatch.setattr(route_check, "ELBOW_UP", seed + 0.4 * vectors[-1])
    target = start + [0, 0.005, 0]
    path = stream.FilletPath(start, None, target)
    neutral = model.follow(seed, path, rotation, Mock())
    elbow_up = model.follow(seed, path, rotation, Mock(), posture_pull=route_check.APPROACH_POSTURE_PULL)
    assert np.linalg.norm(neutral.q[-1] - elbow_up.q[-1]) > 0.02
    for plan in (neutral, elbow_up):
        pos, orientation, _, _ = model.fk(plan.q[-1])
        np.testing.assert_allclose(pos, target, atol=0.001)
        assert (orientation * rotation.inv()).magnitude() < 0.005


def test_select_reports_each_candidate_and_stops_at_its_budget(monkeypatch, description):
    """Each candidate is reported (the node's "route" step) before it is checked; every planner call gets the one
    deadline; past the budget the search stops with what it has."""
    plan = Plan(True, "", q=np.zeros((2, 7)))
    arm = SimpleNamespace(plan_to_pose=Mock(return_value=plan), plan_to_joints=Mock(return_value=plan))
    monkeypatch.setattr(route_check, "check_stream", Mock(return_value=route_check.CheckedStream(plan, plan, 30.0)))
    said = []
    candidate, _ = route_check.select(
        arm,
        route_check.ToolModel(description),
        POINT,
        TOOL_CAMERA,
        HOME,
        -45,
        0.10,
        Mock(),
        Mock(),
        candidates=[60.0, 45.0],
        progress=said.append,
    )
    assert candidate.around == 60.0 and len(said) == 1 and "+60°" in said[0] and "1 of 2" in said[0]
    deadlines = {c.kwargs["deadline"] for c in arm.plan_to_pose.call_args_list + arm.plan_to_joints.call_args_list}
    assert len(deadlines) == 1 and None not in deadlines
    with pytest.raises(grasp.Abort, match="ran out after 0 of 2"):
        route_check.select(
            arm,
            route_check.ToolModel(description),
            POINT,
            TOOL_CAMERA,
            HOME,
            -45,
            0.10,
            Mock(),
            Mock(),
            candidates=[60.0, 45.0],
            budget_s=0.0,
        )


def _plane_line(model, seed, length=0.02):
    """A short straight line from the tool at `seed`, in the fixture arm's plane of motion, and the tool's rotation."""
    start, rotation, _, axes = model.fk(seed)
    normal = axes[:, 0] / np.linalg.norm(axes[:, 0])
    d = np.cross(normal, [1.0, 0.0, 0.0])
    d = d if np.linalg.norm(d) > 1e-6 else np.cross(normal, [0.0, 1.0, 0.0])
    return stream.FilletPath(start, None, start + length * d / np.linalg.norm(d)), rotation


SEED = np.array([0.5, -0.7, 0.3, -0.25, 0.2, -0.2, 0.05])


def test_follow_is_timed_as_the_stream_runs_it(description):
    """The validated joint path's duration is the stream's own (stream.move_duration at the stream's speed), not a
    conservative 1 cm/s: cuRobo's velocity and acceleration check sees what will be streamed."""
    model = route_check.ToolModel(description)
    path, rotation = _plane_line(model, SEED)
    for speed in (0.02, 0.05):
        plan = model.follow(SEED, path, rotation, Mock(), speed=speed, rot_speed=0.15)
        assert plan.t[-1] == pytest.approx(stream.move_duration(path.length, 0.0, speed, 0.15), rel=1e-6)


def test_a_checked_joint_stream_follows_its_path_to_the_end(monkeypatch, description):
    """The checked route end to end on joint_velocity: an arm that integrates the joint velocities it is sent (its
    tool from the fixture's kinematics) follows the validated path to its end, inside the stream's stops."""
    import rammp_arm

    clock = SimpleNamespace(t=0.0)
    clock.monotonic = lambda: clock.t
    clock.sleep = lambda dt: setattr(clock, "t", clock.t + dt)
    monkeypatch.setattr(stream, "time", clock)
    monkeypatch.setattr(rammp_arm, "TOOL_Z", 0.0)  # the fixture's tool frame is the flange
    model = route_check.ToolModel(description)
    path, rotation = _plane_line(model, SEED)
    checked = model.follow(SEED, path, rotation, Mock(), speed=0.02)

    class JointArm:
        def __init__(self):
            self.q, self.sent = SEED.copy(), 0

        def get_state(self):
            return {}

        def raw_joints(self):
            return self.q.copy()

        def ee_state(self):
            p, R, _, _ = model.fk(self.q)
            return SimpleNamespace(position=p, orientation=R.as_quat(), force=np.zeros(3))

        @contextmanager
        def stream(self, controller):
            assert controller == stream.JOINT_CONTROLLER

            def send(qd):
                self.q = self.q + np.asarray(qd) / stream.RATE_HZ
                self.sent += 1

            yield SimpleNamespace(send=send)

    arm, lines = JointArm(), []
    out = stream.stream_move(arm, path, rotation.as_quat(), 0.02, "approach", lines.append, checked=checked)
    assert out["end_error_m"] < stream.END_TOL_M and out["worst_track_m"] < stream.STOP_TRACK_M
    np.testing.assert_allclose(arm.q, checked.q[-1], atol=np.radians(1.0))
    assert any(line.startswith("approach joint deviation max") for line in lines)


def test_a_refused_checked_view_is_a_view_refusal(monkeypatch, description):
    """The driver refusing the checked home -> view trajectory (Refused: an e-stop, a refused goal) is grab's own
    "view: ..." refusal with the driver's reason, not an exception or a blank."""
    from capability_engine.arm import Refused

    model = route_check.ToolModel(description)
    arm = Mock()
    arm.not_ready.return_value = None
    arm.go_to_preset.return_value = True
    arm.raw_joints.return_value = HOME
    arm.robot_description.return_value = description
    arm.get_state.return_value = {"ee_pos": np.r_[model.fk(HOME)[0], [0, 0, 0, 1]]}
    arm.execute_joint_trajectory.side_effect = Refused("e-stop engaged")
    view = Plan(True, "", t=np.array([0.0, 1.0]), q=np.zeros((2, 7)), qd=np.zeros((2, 7)))
    monkeypatch.setattr(
        route_check, "select", lambda *a, **k: (route_check.Candidate(-45.0, 0.0, np.zeros(3), view, 30.0), 1.0)
    )
    monkeypatch.setattr(
        route_check.scene,
        "locate_container",
        lambda *_: (POINT, SimpleNamespace(instance_id="food_container_1", score=0.9)),
    )
    monkeypatch.setattr(route_check.scene, "tool_T_cam", lambda *_: TOOL_CAMERA)
    node = SimpleNamespace(
        mock=False,
        arm=arm,
        cfg={"check_streamed_route": True, "grasp_around_deg": -45.0, "approach_free_space": False},
        get_parameter=lambda name: SimpleNamespace(value=0.8),
        _check_floor=lambda *a: 0.3,
    )
    with pytest.raises(grasp.Abort, match=r"^view: e-stop engaged"):
        Capability._grab(node, None, None, None, True, Mock(), Mock(), {}, "streamed", 0.10, use_selection=False)
