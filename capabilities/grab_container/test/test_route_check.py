"""Route selection and local continuation checks using a small serial URDF."""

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
    with pytest.raises(grasp.Abort, match=r"0\.69 m.*back the chair up"):
        Capability._grab(node, None, None, None, True, Mock(), Mock(), {}, "streamed", 0.10, use_selection=False)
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
