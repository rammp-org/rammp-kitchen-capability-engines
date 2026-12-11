"""go_to_start, the move to the fridge start pose before the open looks: executing, the driver plans
and runs it (go_to_joint_config) with no plan of the node's own first; a dry run plans it in the
node. The driver's refusal names what blocked the plan, and the arm holds."""

import importlib.util
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from capability_engine import EngineError
from capability_engine.driver_state import Refused as ArmRefused

START_DEG = [65.96, -49.42, -122.8, -130.55, 132.09, 104.52, 4.2]
HOME = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785]


@pytest.fixture
def node(monkeypatch):
    """fridge_hook.node, without open3d / message_filters where the image has none."""
    for name in ("open3d", "message_filters"):
        if importlib.util.find_spec(name) is None:
            monkeypatch.setitem(sys.modules, name, MagicMock())
    from fridge_hook import node

    return node


def _cap(go_to=True):
    arm = MagicMock()
    arm.joint_states.return_value = types.SimpleNamespace(position=HOME)
    arm.plan_to_joints.return_value = types.SimpleNamespace(success=True, t=[0.0, 4.0], message="")
    if isinstance(go_to, Exception):
        arm.go_to_joint_config.side_effect = go_to
    else:
        arm.go_to_joint_config.return_value = go_to
    world = MagicMock()
    cap = types.SimpleNamespace(
        cfg={"start_joints_deg": START_DEG, "look_from_scene": False, "go_to_start_stepped": False},
        mock=False,
        arm=arm,
        _planner_world=lambda: world,
    )
    ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=MagicMock())
    return cap, ctx, world


@pytest.mark.parametrize("speed, scale", [(1.0, 1.0), (0.7, 1.0), (0.35, 0.5)])
def test_an_executed_move_is_planned_once_by_the_driver(node, speed, scale):
    cap, ctx, world = _cap()
    result = node.Capability._go_to_start(cap, ctx, True, speed, "")
    assert result == {"executed": True, "note": ""}
    cap.arm.plan_to_joints.assert_not_called()
    (target,), kw = cap.arm.go_to_joint_config.call_args
    np.testing.assert_allclose(target, np.radians(START_DEG))
    # as fast as the hook's approach at that speed (12-09: 0.3 was a third of it)
    assert kw == {"label": "go_to_start", "speed_scale": pytest.approx(scale)}
    world.push.assert_called_once()
    world.clear.assert_called_once()


def test_the_ui_runs_it_as_fast_as_the_approach(node):
    assert node.UI_START_SPEED == 1.0
    assert node.UI_ACTIONS["open_door"][:2] == ("open", "Open Fridge")
    # one open, one close (close_base; holding, the flick with the base driving)
    assert [a for a, _, _ in node.UI_ACTIONS.values()] == ["open", "close_base"]


@pytest.mark.parametrize(
    "driver, code, words",
    [
        (
            "go_to_start ended PLANNING_FAILED INVALID_START_STATE_WORLD_COLLISION [seat (4 mm)]",
            "refused",
            "teleop it clear first",
        ),
        ("go_to_start ended PATH_TOLERANCE_VIOLATED", "stopped", "PATH_TOLERANCE_VIOLATED"),
    ],
)
def test_the_drivers_refusal_holds_the_arm_and_says_why(node, driver, code, words):
    cap, ctx, world = _cap(ArmRefused(f"  RammpArm: {driver}"))
    with pytest.raises(EngineError) as raised:
        node.Capability._go_to_start(cap, ctx, True, 1.0, "")
    assert raised.value.error_code == code and raised.value.recoverable
    assert words in str(raised.value) and str(raised.value).endswith("the arm holds where it is")
    world.clear.assert_called_once()


def test_a_move_that_ends_short_is_stopped(node):
    cap, ctx, _ = _cap(False)
    with pytest.raises(EngineError, match="stopped short") as raised:
        node.Capability._go_to_start(cap, ctx, True, 1.0, "")
    assert raised.value.error_code == "stopped"


def test_a_dry_run_plans_in_the_node_and_moves_nothing(node):
    cap, ctx, _ = _cap()
    result = node.Capability._go_to_start(cap, ctx, False, 1.0, "")
    assert result["executed"] is False and "plans (4.0 s at full speed)" in result["note"]
    cap.arm.plan_to_joints.assert_called_once()
    cap.arm.go_to_joint_config.assert_not_called()
    cap.arm.plan_to_joints.return_value = types.SimpleNamespace(
        success=False, t=[], message="INVALID_START_STATE_SELF_COLLISION"
    )
    with pytest.raises(EngineError, match="no collision-free path") as raised:
        node.Capability._go_to_start(cap, ctx, False, 1.0, "")
    assert raised.value.error_code == "refused"
