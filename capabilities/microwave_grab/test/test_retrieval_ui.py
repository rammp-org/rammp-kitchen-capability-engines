"""Offline take-out HOME and UI bridge tests; production methods run without ROS or hardware. The one-press UI flows
are in test_ui_flow.py."""

import ast
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "capabilities/microwave_grab"))
from microwave_grab import dock_zone  # noqa: E402


def load_class(path, name, methods=None, **scope):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    if name != "EngineError":
        cls.bases = []
    if methods is not None:
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


EngineError = load_class(ROOT / "capability_engine/capability_engine/engine.py", "EngineError")


@pytest.mark.parametrize("driver_error", [False, True])
def test_home_refusal_prevents_camera_detection(driver_error):
    refused = type("Refused", (Exception,), {})
    arm_refused = type("ArmRefused", (Exception,), {})
    error_type = arm_refused if driver_error else refused
    take = SimpleNamespace(prepare_home=Mock(side_effect=error_type("no home plan")))
    camera = Mock()
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_take_out", "_take_out_run", "_grasp_view", "_clear_stopped_grasp"},
        EngineError=EngineError,
        ArmRefused=arm_refused,
        take_out=take,
        place_motion=SimpleNamespace(Refused=refused),
        rim_detection=camera,
        _site_words=lambda text, site: text,
    )
    node = cls()
    node.cfg = {"take_home_joints": [0] * 7, "take_approach_speed_scale": 0.3}
    node.arm = Mock()
    with pytest.raises(EngineError) as error:
        node._take_out(Mock(), True, Mock(), Mock())
    assert error.value.error_code == "home_failed"
    assert error.value.recoverable
    node.arm.set_obstacles.assert_not_called()
    camera.WristCamera.assert_not_called()


@pytest.fixture
def bridge():
    source = ROOT / "capability_engine/capability_engine/engine.py"
    run_cls = load_class(source, "_Run", threading=threading, time=time)
    cls = load_class(
        source,
        "CapabilityEngine",
        {"_ui_update_panel", "_ui_open_goal", "_ui_close"},
        Context=object,
        _Run=run_cls,
        json=json,
        RequestUserInput=SimpleNamespace(Goal=lambda **kw: SimpleNamespace(**kw)),
    )
    node = cls()
    node._assigned_token = bytes([1] * 16)
    node.get_logger = Mock(return_value=Mock())
    node.get_name = Mock(return_value="microwave_grab")
    node._ui_request_client = Mock()
    node._ui_on_goal_response = Mock()
    node._ui_on_feedback = Mock()
    node._ui_update_client = Mock()
    return node, run_cls("pick_from_microwave", None)


def test_bridge_can_reopen_after_server_temporarily_unavailable(bridge):
    node, run = bridge
    ctx = SimpleNamespace(_run=run)
    node._ui_request_client.server_is_ready.return_value = False
    assert not node._ui_update_panel(ctx, panel_json={"message": "retry"}, objects=None, selected_instance_id=None)
    assert not run.ui_opening
    node._ui_request_client.server_is_ready.return_value = True
    assert node._ui_update_panel(ctx, panel_json={"message": "retry"}, objects=None, selected_instance_id=None)
    node._ui_request_client.send_goal_async.assert_called_once()


def test_closed_run_never_opens_a_new_panel(bridge):
    node, run = bridge
    node._ui_close(run)
    assert not node._ui_open_goal(run, node._assigned_token)
    node._ui_request_client.send_goal_async.assert_not_called()


def test_home_keeps_the_loaded_microwave_scene_instead_of_resetting_world():
    refused = type("Refused", (Exception,), {})
    take = SimpleNamespace(prepare_home=Mock(side_effect=refused("home refused")))
    camera = Mock()
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_take_out", "_take_out_run", "_grasp_view", "_clear_stopped_grasp"},
        EngineError=EngineError,
        ArmRefused=refused,
        take_out=take,
        place_motion=SimpleNamespace(Refused=refused),
        rim_detection=camera,
        _site_words=lambda text, site: text,
    )
    node = cls()
    node.cfg = {"take_home_joints": [0] * 7, "take_approach_speed_scale": 0.3}
    node.arm = Mock()
    with pytest.raises(EngineError):
        node._take_out(Mock(), True, Mock(), Mock(), scene={"message": "microwave already loaded"})
    node.arm.set_obstacles.assert_not_called()
    take.prepare_home.assert_called_once()
    camera.WristCamera.assert_not_called()


@pytest.mark.parametrize("outcome", ["success", "planning", "aborted", "estop", "control", "cancel", "endpoint"])
def test_take_out_carry_skips_only_a_failed_plan(outcome):
    import numpy as np
    from scipy.spatial.transform import Rotation

    goal = np.arange(7.0) / 10
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0.1, 0.4]
    take = SimpleNamespace(
        near_home=Mock(return_value=goal), Rotation=Rotation, stopped_at=Mock(return_value=outcome != "endpoint")
    )
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_return_home"},
        HOLD_LEVEL="hold level",
        take_out=take,
        place_motion=SimpleNamespace(wrap_deg=np.degrees, SUCCESSFUL=0),
        np=np,
        rammp_arm=SimpleNamespace(JOINTS=["joint"]),
        EngineError=EngineError,
    )
    node = cls()
    node.arm = Mock()
    node.arm.raw_joints.return_value = [0.0] * 7
    plan = SimpleNamespace(
        success=outcome != "planning",
        message="PLANNING_FAILED",
        q=[np.zeros(7), goal],
        t=[0.0, 1.0],
        qd=[np.zeros(7)] * 2,
    )
    node.arm.plan_to_pose.return_value = plan
    node.arm.execute_joint_trajectory.return_value = SimpleNamespace(
        error_code=-1 if outcome == "aborted" else 0, error_string="motion aborted"
    )
    raised = type("ArmFailure", (Exception,), {})
    if outcome in ("estop", "control", "cancel"):
        node.arm.execute_joint_trajectory.side_effect = raised(outcome)
    model, ctx, log = Mock(fk=Mock(return_value=pose)), Mock(), Mock()
    if outcome in ("aborted", "endpoint"):
        with pytest.raises(EngineError) as error:
            node._return_home(model, [0.5] * 7, 0.3, ctx, log)
        assert error.value.error_code == "carry_failed"
    elif outcome in ("estop", "control", "cancel"):
        with pytest.raises(raised, match=outcome):
            node._return_home(model, [0.5] * 7, 0.3, ctx, log)
    else:
        assert node._return_home(model, [0.5] * 7, 0.3, ctx, log) is (outcome == "success")
    pos, quat, start = node.arm.plan_to_pose.call_args.args
    np.testing.assert_allclose(pos, [0.3, 0.1, 0.4])
    np.testing.assert_allclose(quat, [0, 0, 0, 1])
    assert node.arm.plan_to_pose.call_args.kwargs == {"hold": "hold level"}
    if outcome == "planning":
        node.arm.execute_joint_trajectory.assert_not_called()
    else:
        assert node.arm.execute_joint_trajectory.call_args.kwargs == {"speed_scale": 0.3}
    assert any("return skipped" in call.args[0] for call in log.call_args_list) is (outcome == "planning")


def test_no_carry_when_no_wrist_turn_gives_the_tilt():
    import numpy as np

    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_return_home"},
        take_out=SimpleNamespace(near_home=Mock(return_value=None)),
        place_motion=SimpleNamespace(wrap_deg=np.degrees),
        np=np,
    )
    node = cls()
    node.arm = Mock()
    assert node._return_home(Mock(), [0.5] * 7, 0.3, Mock(), Mock()) is False
    node.arm.go_to_ee_pose.assert_not_called()


@pytest.mark.parametrize("tilted", [False, True])
def test_carry_uses_the_goal_solved_during_the_approach_for_the_same_tilt(tilted):
    import numpy as np
    from scipy.spatial.transform import Rotation

    solved, again = np.arange(7.0) / 10, np.arange(7.0) / 20
    take = SimpleNamespace(near_home=Mock(return_value=again), Rotation=Rotation, stopped_at=Mock(return_value=True))
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_return_home"},
        HOLD_LEVEL="hold level",
        take_out=take,
        place_motion=SimpleNamespace(wrap_deg=np.degrees, SUCCESSFUL=0),
        np=np,
        rammp_arm=SimpleNamespace(JOINTS=["joint"]),
        EngineError=EngineError,
    )
    node = cls()
    node.arm = Mock()
    node.arm.raw_joints.return_value = [0.0] * 7
    node.arm.plan_to_pose.return_value = SimpleNamespace(success=False, message="PLANNING_FAILED", q=[], t=[], qd=[])
    now, planned_end = np.eye(4), np.eye(4)
    if tilted:  # the hand left the oven 2 deg off the planned tilt: solved again
        planned_end[:3, :3] = Rotation.from_euler("y", 2, degrees=True).as_matrix()
    model = Mock(fk=Mock(side_effect=lambda q: planned_end if isinstance(q, str) else now))
    node._return_home(model, [0.5] * 7, 0.3, Mock(), Mock(), {"end": "planned end", "goal": solved})
    assert take.near_home.called is tilted
    used = take.near_home.return_value if tilted else solved
    assert model.fk.call_args_list[-1].args[0] is used  # the carry's target pose is FK of the goal used


@pytest.mark.parametrize("there", [True, False])
def test_carry_asked_during_the_withdrawal_runs_when_the_arm_stands_where_it_starts(there):
    from concurrent.futures import Future

    import numpy as np
    from scipy.spatial.transform import Rotation

    goal, start = np.arange(7.0) / 10, np.zeros(7)
    take = SimpleNamespace(near_home=Mock(), Rotation=Rotation, stopped_at=Mock(return_value=True), REUSE_TOL_DEG=0.1)
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_return_home"},
        HOLD_LEVEL="hold level",
        take_out=take,
        place_motion=SimpleNamespace(wrap_deg=np.degrees, SUCCESSFUL=0),
        np=np,
        rammp_arm=SimpleNamespace(JOINTS=["joint"]),
        EngineError=EngineError,
    )
    node = cls()
    node.arm = Mock()
    # where the arm stands: the planned withdrawal's end, or 0.6 deg off it (or a turn of a continuous joint off:
    # the same pose, but not the joints the plan starts from)
    node.arm.raw_joints.return_value = start if there else start + np.r_[0.01, 0, 0, 0, 0, 0, 2 * np.pi]
    asked, again = (SimpleNamespace(success=True, q=[start, goal], t=[0.0, t], qd=[start] * 2) for t in (1.0, 2.0))
    future = Future()
    future.set_result(asked)
    node.arm.plan_to_pose.return_value = again
    node.arm.execute_joint_trajectory.return_value = SimpleNamespace(error_code=0)
    model = Mock(fk=Mock(return_value=np.eye(4)))
    ahead = {"end": start, "goal": goal, "carry": future, "carry_start": start}
    assert node._return_home(model, [0.5] * 7, 0.3, Mock(), Mock(), ahead)
    take.near_home.assert_not_called()
    assert node.arm.plan_to_pose.called is not there
    (_, points), _ = node.arm.execute_joint_trajectory.call_args
    assert [t for t, _, _ in points] == (asked if there else again).t


def test_fitted_mouth_selects_home_before_camera_detection():
    refused = type("Refused", (Exception,), {})
    shifted = [0.1] * 7
    take = SimpleNamespace(follow_view=Mock(return_value=shifted), prepare_home=Mock(side_effect=refused("no transit")))
    camera = Mock()
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_take_out", "_take_out_run", "_grasp_view", "_clear_stopped_grasp"},
        EngineError=EngineError,
        ArmRefused=refused,
        take_out=take,
        place_motion=SimpleNamespace(Refused=refused),
        rim_detection=camera,
        dock_zone=dock_zone,
        _site_words=lambda text, site: text,
    )
    node = cls()
    home = [0.0] * 7
    reference = [0.85, 0.35]
    node.cfg = {"take_home_joints": home, "take_home_dock_m": reference, "take_approach_speed_scale": 0.3}
    node.arm = Mock()
    model, ctx, log, check = Mock(), Mock(), Mock(), Mock()
    scene = {
        "cavity": {"fitted": True},
        "check_path": check,
        "metadata": {
            "opening_corners": [[0.90, 0.20, 0.25], [0.90, 0.50, 0.25], [0.90, 0.50, 0.40], [0.90, 0.20, 0.40]],
            "insertion_axis": [1.0, 0.0, 0.0],
        },
    }
    with pytest.raises(EngineError, match="no transit"):
        node._take_out(model, True, ctx, log, scene=scene)
    take.follow_view.assert_called_once_with(model, home, reference, (0.90, 0.35), check, log)
    take.prepare_home.assert_called_once_with(
        node.arm, shifted, True, 0.3, ctx, log, before_command=node._clear_stopped_grasp
    )
    camera.WristCamera.assert_not_called()


@pytest.mark.parametrize("method", ["_finish_grasp", "_move_to_grasp"])
@pytest.mark.parametrize("cavity_model", [False, True])
def test_staged_grasp_refuses_missing_or_incompatible_plan_before_arm_calls(tmp_path, method, cavity_model):
    refused = type("Refused", (Exception,), {})
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {method, "_staged_plan"},
        json=json,
        place_motion=SimpleNamespace(Refused=refused),
    )
    node = cls()
    node.arm = Mock()
    node.state_dir = tmp_path
    node.cfg = {"cavity_model": cavity_model}
    if cavity_model:
        # A prior legacy staging record must not make this cavity action resumable.
        plan = tmp_path / "plans/first_insertion_latest.json"
        plan.parent.mkdir()
        plan.write_text(json.dumps({"summary": {"cavity_model": False}}))
    reason = "cannot resume a cavity-model take-out" if cavity_model else "no staged first-insertion plan"
    with pytest.raises(refused, match=reason):
        getattr(node, method)(Mock(), True, Mock(), Mock())
    assert node.arm.mock_calls == []
