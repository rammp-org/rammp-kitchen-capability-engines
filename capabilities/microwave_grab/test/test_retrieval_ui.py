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
        {"_take_out"},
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
    return node, run_cls("retrieve", None)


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
        {"_take_out"},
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


def test_fitted_mouth_selects_home_before_camera_detection():
    refused = type("Refused", (Exception,), {})
    shifted = [0.1] * 7
    take = SimpleNamespace(follow_view=Mock(return_value=shifted), prepare_home=Mock(side_effect=refused("no transit")))
    camera = Mock()
    cls = load_class(
        ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py",
        "Capability",
        {"_take_out"},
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
    take.prepare_home.assert_called_once_with(node.arm, shifted, True, 0.3, ctx, log)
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
