"""Offline recovery sequencing, with the production node method under test."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_retrieval_ui import ROOT, EngineError, load_class

NODE = ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py"


class Refused(Exception):
    pass


class Cancelled(Exception):
    pass


@pytest.fixture
def back_out():
    events = []
    at = np.zeros(7)
    at[:3] = [0.95, 0.35, 0.31]
    before = at.copy()
    before[2] -= 0.025
    pre = before.copy()
    pre[0] = 0.60
    plant = SimpleNamespace(q=at.copy(), jaw=0.95)

    def fk(q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        return pose

    def line(_, q, delta, *args, **kwargs):
        end = q.copy()
        end[:3] += delta
        return [q, end]

    def check(_, samples, dense, step, margin, checkpoint, phase, report, *, fingers):
        events.append(phase)
        report(dict(phase=phase, distance_mm=20.0))

    @contextmanager
    def obstacles(arm, boxes, log):
        events.append("install")
        try:
            yield
        finally:
            events.append("clear")

    def release_brim(position, *, speed):
        events.append("release")
        assert speed == 0.15
        assert position < plant.jaw
        plant.q = before.copy()
        plant.jaw = position - 0.036
        return True

    def open_gripper(arm, position, log, what):
        events.append("open")
        plant.jaw = position
        return position

    def move(arm, model, qs, what, speed, state, *, max_scale):
        events.append("move")
        np.testing.assert_allclose(qs[0], before)
        assert speed == 0.16 and max_scale == 0.3
        plant.q = qs[-1]

    pm = SimpleNamespace(
        Refused=Refused,
        Checker=Mock(),
        Model=Mock(),
        START_TOL_DEG=1.0,
        LINE_STEP_DEG=0.5,
        LINE_STEP=0.01,
        END_TOL=0.01,
        SETTLE_WAIT_S=1.0,
        wait_still=Mock(return_value=True),
        wrap_deg=lambda q: np.degrees(q),
        dense=Mock(),
        plan_line=line,
        check_line=Mock(),
        ready=Mock(),
        exit_impedance=Mock(side_effect=lambda arm, log: (events.append("position hold"), True)[1]),
    )
    geometry = SimpleNamespace(
        InvalidGeometry=type("InvalidGeometry", (ValueError,), {}),
        loaded_obstacles=obstacles,
        finger_gap=lambda model, q, angle: (0.8 - angle) * 0.1,
        check_local_path=Mock(side_effect=check),
    )
    take = SimpleNamespace(
        OPEN_EXTRA=0.15,
        SET_TOL=0.05,
        STILL_TOL=0.005,
        STILL_CHECK_S=0.3,
        set_gripper=Mock(side_effect=open_gripper),
        move_timed=Mock(side_effect=move),
    )
    unavailable = SimpleNamespace(
        NotLocated=type("NotLocated", (Exception,), {}), OPENING=(0.3048, 0.1905), DEPTH=0.3048
    )
    node = load_class(
        NODE,
        "Capability",
        {"_execute_behavior", "_release_and_back_out"},
        np=np,
        GRIPPER_FULL_RAD=0.8,
        BRIM_RELEASE_GAP_M=0.003,
        BRIM_RELEASE_STEP=0.005,
        BRIM_RELEASE_TRACKING_TOL=0.04,
        BRIM_RELEASE_SPEED=0.15,
        ArmError=type("ArmError", (Exception,), {}),
        place_motion=pm,
        collision_world=geometry,
        take_out=take,
        microwave_detection=unavailable,
        rim_detection=SimpleNamespace(NotDetected=unavailable.NotLocated),
        SITES=("microwave", "fridge"),
        EngineError=EngineError,
        _site_words=lambda text, site: text,
    )()
    pm.Model.return_value = SimpleNamespace(fk=fk)
    node.cfg = dict(allow_execute=True, take_clear_min=0.005, flange_to_tip=0.18)
    node.mock = False
    node.get_logger = Mock()
    node._run_save = Mock()
    node.arm = SimpleNamespace(
        joint_states=lambda: SimpleNamespace(position=plant.q.copy()),
        gripper_state=lambda: SimpleNamespace(position=plant.jaw),
        gripper=Mock(side_effect=release_brim),
    )
    node._stopped_grasp = dict(
        scene=dict(
            obstacles=[{"name": "microwave_top"}],
            opening_corners=[[0.85, 0.2, 0.23], [0.85, 0.5, 0.23]],
            insertion_axis=[1.0, 0.0, 0.0],
        ),
        insertion=[pre, before],
        before_close=before,
        after_close=at,
        aperture=0.50,
        closure=0.95,
        speed=0.16,
        speed_scale=0.3,
    )
    return node, pm, geometry, take, plant, events


def test_no_stopped_grasp_refuses_before_loading_model(back_out):
    node, pm, _, _, _, events = back_out
    node._stopped_grasp = None
    with pytest.raises(EngineError, match="stopped during insertion or before lift") as error:
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert error.value.error_code == "refused"
    pm.Model.assert_not_called()
    assert events == []


def test_changed_arm_state_refuses_before_open(back_out):
    node, _, _, _, plant, events = back_out
    plant.q[0] += 0.1
    with pytest.raises(EngineError, match="moved since the stopped grasp"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert events == []


def test_opening_clearance_refuses_before_open(back_out):
    node, _, geometry, take, _, events = back_out
    geometry.check_local_path.side_effect = geometry.InvalidGeometry("release clearance .004 below .005")
    with pytest.raises(EngineError, match="ask an operator"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert events == []
    take.set_gripper.assert_not_called()
    assert node._stopped_grasp is not None


def test_only_a_json_true_executes(back_out):
    node, _, _, take, _, _ = back_out
    dry = node._execute_behavior("release_and_back_out", {"execute": "false"}, Mock())
    assert not dry["executed"]
    take.set_gripper.assert_not_called()
    node.arm.gripper.assert_not_called()


def test_dry_plan_then_release_replans_from_unloaded_joints(back_out):
    node, _, _, take, plant, events = back_out
    dry = node._execute_behavior("release_and_back_out", {"execute": False}, Mock())
    assert not dry["executed"]
    assert len(dry["clearances"]) == 3
    assert dry["back_out_from_predicted_joints"]
    assert events == ["initial brim release", "back out", "predicted insertion aperture"]
    take.set_gripper.assert_not_called()
    events.clear()

    result = node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert result["executed"]
    assert events == [
        "initial brim release",
        "install",
        "brim release",
        "release",
        "insertion aperture",
        "back out",
        "open",
        "back out",
        "move",
        "clear",
    ]
    assert plant.q[0] == pytest.approx(0.60)
    assert plant.jaw == 0.50
    assert node._stopped_grasp is None


def test_cancel_before_open_preserves_grasp_and_clears_world(back_out):
    node, _, _, take, _, events = back_out

    def checkpoint():
        if "install" in events:
            raise Cancelled()

    ctx = SimpleNamespace(checkpoint=checkpoint, progress=Mock())
    with pytest.raises(Cancelled):
        node._execute_behavior("release_and_back_out", {"execute": True}, ctx)
    assert events[-2:] == ["install", "clear"]
    take.set_gripper.assert_not_called()
    take.move_timed.assert_not_called()
    assert node._stopped_grasp is not None


def test_cancel_after_open_keeps_arm_still_and_clears_world(back_out):
    node, _, _, take, _, events = back_out

    def checkpoint():
        if "open" in events:
            raise Cancelled()

    ctx = SimpleNamespace(checkpoint=checkpoint, progress=Mock())
    with pytest.raises(Cancelled):
        node._execute_behavior("release_and_back_out", {"execute": True}, ctx)
    assert events[-3:] == ["back out", "open", "clear"]
    take.move_timed.assert_not_called()
    assert node._stopped_grasp is None


def test_new_measured_path_can_refuse_after_release_without_moving(back_out):
    node, _, geometry, take, _, events = back_out
    normal_check = geometry.check_local_path.side_effect

    def check(*args, **kwargs):
        if "open" in events:
            raise geometry.InvalidGeometry("open hand would touch the roof")
        normal_check(*args, **kwargs)

    geometry.check_local_path.side_effect = check
    with pytest.raises(EngineError, match="open hand would touch the roof"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert events[-3:] == ["back out", "open", "clear"]
    take.move_timed.assert_not_called()
    assert node._stopped_grasp is None


def test_settled_joints_must_clear_before_wider_opening(back_out):
    node, _, geometry, take, _, events = back_out
    normal_check = geometry.check_local_path.side_effect

    def check(*args, **kwargs):
        if "release" in events:
            raise geometry.InvalidGeometry("insertion aperture clearance 4.0 mm below 5.0 mm")
        normal_check(*args, **kwargs)

    geometry.check_local_path.side_effect = check
    with pytest.raises(EngineError, match="insertion aperture clearance 4.0 mm"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert events[-5:] == ["initial brim release", "install", "brim release", "release", "clear"]
    take.set_gripper.assert_not_called()
    take.move_timed.assert_not_called()
    assert node._stopped_grasp is None


def open_insertion(node, plant):
    record = node._stopped_grasp
    plant.q = record.pop("before_close").copy()
    record.pop("after_close")
    record.pop("closure")
    plant.jaw = record["aperture"]


def test_open_insertion_requires_position_hold_and_skips_gripper(back_out):
    node, pm, _, take, plant, events = back_out
    open_insertion(node, plant)
    preview = node._execute_behavior("release_and_back_out", {"execute": False}, Mock())
    assert not preview["back_out_from_predicted_joints"]
    assert preview["brim_release"] is None
    pm.exit_impedance.assert_not_called()
    assert events == ["back out"]
    events.clear()
    result = node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert result["executed"]
    assert result["brim_release"] is None
    assert events == ["back out", "install", "back out", "position hold", "back out", "move", "clear"]
    node.arm.gripper.assert_not_called()
    take.set_gripper.assert_not_called()


def test_open_insertion_stays_still_if_driver_refuses_position_hold(back_out):
    node, pm, _, take, plant, events = back_out
    open_insertion(node, plant)
    pm.exit_impedance.side_effect = None
    pm.exit_impedance.return_value = False
    with pytest.raises(EngineError, match="did not accept a position hold"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert events[-1] == "clear"
    take.move_timed.assert_not_called()
    node.arm.gripper.assert_not_called()


def test_open_insertion_requires_the_hand_to_be_inside_the_cavity(back_out):
    node, pm, _, take, plant, events = back_out
    open_insertion(node, plant)
    plant.q[0] = 0.79
    with pytest.raises(EngineError, match="outside the recorded cavity"):
        node._execute_behavior("release_and_back_out", {"execute": True}, Mock())
    assert not events
    pm.exit_impedance.assert_not_called()
    take.move_timed.assert_not_called()


@pytest.mark.parametrize("action", ["take_out", "place"])
def test_refused_new_run_preserves_previous_recovery(back_out, action):
    node, _, _, _, _, _ = back_out
    record = node._stopped_grasp
    node._take_out = Mock(side_effect=Refused("before anything moved"))
    node._place = Mock(side_effect=Refused("before anything moved"))
    with pytest.raises(EngineError, match="before anything moved"):
        node._execute_behavior(action, {"execute": True, "site": "fridge"}, Mock())
    assert node._stopped_grasp is record
