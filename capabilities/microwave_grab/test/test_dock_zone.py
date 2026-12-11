"""Check the displayed chair moves by changing the chair's frame in the room."""

import importlib.util
import itertools
import json
import re
from contextlib import contextmanager
from math import cos, radians, sin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("dock_zone", Path(__file__).parents[1] / "microwave_grab/dock_zone.py")
dock_zone = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dock_zone)

PROVISIONAL = ((0.84, 0.94), (-0.30, -0.20), (-5, 5))


def rotation(yaw):
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return np.array([[c, -s], [s, c]])


def fit_at(depth, lateral, yaw):
    r = rotation(yaw)
    corners = []
    for side, height in ((-1, 0.21), (1, 0.21), (1, 0.406), (-1, 0.406)):
        xy = np.array([depth, lateral]) + r @ [0, side * 0.15]
        corners.append([*xy, height])
    return dict(opening_corners=corners, insertion_axis=[*r[:, 0], 0])


def apply_instruction(fit, instruction):
    """Apply the actual rounded words. Start with arm_mount coincident with the room axes."""
    step = int(re.search(r"about (\d+) ", instruction)[1])
    # Physical drive axle from the two wheel centres in the recorded platform layer.
    pivot = np.mean([[-0.11595, 0.01970], [-0.11595, -0.58835]], axis=0)
    yaw, translation = 0, np.zeros(2)
    if instruction.startswith("Turn"):
        yaw = step if "left" in instruction else -step
        translation = pivot - rotation(yaw) @ pivot
    else:
        direction = instruction.split(",")[0].removeprefix("Move the chair ")
        translation = (
            step
            / 100
            * np.array({"back": [-1, 0], "closer": [1, 0], "to the left": [0, 1], "to the right": [0, -1]}[direction])
        )
    inverse = rotation(yaw).T
    corners = [[*(inverse @ (np.asarray(point[:2]) - translation)), point[2]] for point in fit["opening_corners"]]
    return dict(opening_corners=corners, insertion_axis=[*(inverse @ fit["insertion_axis"][:2]), 0])


def miss(record):
    return np.linalg.norm(
        [max(0, -margin) / (hi - lo) for margin, (lo, hi) in zip(record["margins"].values(), PROVISIONAL, strict=True)]
    )


def test_advice_reduces_normalized_miss_when_applied_as_a_rigid_chair_move():
    poses = list(itertools.product((0.75, 0.89, 1.02), (-0.38, -0.25, -0.12), (-20, 0, 20)))
    poses += [(0.807, -0.234, -6.5), (0.790, -0.252, 1.2)]
    for pose in poses:
        fit = fit_at(*pose)
        before = dock_zone.assess(dock_zone.pose_from_fit(fit), PROVISIONAL)
        if before["inside"]:
            assert before["advice"] is None
            continue
        after_pose = dock_zone.pose_from_fit(apply_instruction(fit, before["advice"]))
        after = dock_zone.assess(after_pose, PROVISIONAL)
        assert after["inside"] or miss(after) < miss(before), (pose, before, after)
        if "turn_shift_m" in before:
            assert list(before["turn_shift_m"].values()) == pytest.approx(np.subtract(after_pose[:2], pose[:2]))


def test_dock_coordinates_and_inclusive_bounds():
    assert dock_zone.pose_from_fit(fit_at(0.807, -0.234, -6.5)) == pytest.approx((0.807, -0.234, -6.5))
    record = dock_zone.assess((0.84, -0.30, 5), PROVISIONAL)
    assert record["inside"] and record["advice"] is None
    assert list(record["margins"].values()) == [0, 0, 0]


@pytest.mark.parametrize(
    ("pose", "advice"),
    [
        ((0.807, -0.234, -6.5), "Move the chair back, about 8 cm"),
        ((0.790, -0.252, 1.2), "Move the chair back, about 10 cm"),
        ((0.89, -0.25, 12), "Turn the chair to the left, about 5 deg"),
        ((0.89, -0.25, -12), "Turn the chair to the right, about 5 deg"),
    ],
)
def test_instruction_aims_for_centre(pose, advice):
    assert dock_zone.assess(pose, PROVISIONAL)["advice"] == advice


@pytest.mark.parametrize("pair", [None, [0], [1, 1], [2, 1], [0, float("inf")]])
def test_invalid_bounds(pair):
    with pytest.raises(ValueError, match="dock_depth_m"):
        dock_zone.assess((0.89, -0.25, 0), (pair, *PROVISIONAL[1:]))


@pytest.mark.parametrize("execute", [False, True])
def test_take_out_refuses_before_loading_obstacles_or_moving(execute):
    from test_microwave_grab_ui_flow import UI_TEXT, EngineError

    cls = load_node({"_execute_behavior", "_grab_collision_world", "_check_dock"})
    node = dock_node(cls, fit_at(0.790, -0.252, 1.2))
    with pytest.raises(EngineError, match="Move the chair back, about 10 cm") as error:
        node._execute_behavior("take_out", {"execute": execute}, Mock())
    assert error.value.error_code == "refused" and error.value.recoverable
    record = node._save.call_args.args[1]
    assert error.value.payload["dock"] == record
    assert record["margins"]["depth_m"] == pytest.approx(-0.05)
    assert record["advice"] in UI_TEXT.retry(str(error.value))
    assert node.get_logger.return_value.info.call_args.args[0].startswith("dock:")
    node.arm.assert_not_called()
    assert node.arm.mock_calls == []
    node._take_out.assert_not_called()


@pytest.mark.parametrize("pose, enabled", [((0.89, -0.25, 0), True), ((0.790, -0.252, 1.2), False)])
def test_inside_or_disabled_still_records_and_reaches_planner(pose, enabled):
    cls = load_node({"_grab_collision_world", "_check_dock"})
    node = dock_node(cls, fit_at(*pose), enabled)
    with node._grab_collision_world(Mock(), Mock(), check_dock=True) as scene:
        assert scene["dock"]["inside"] == enabled
        assert bool(scene["dock"]["advice"]) != enabled
    assert node._save.call_args_list[0].args == ("last_dock.json", scene["dock"])
    assert node.arm.set_obstacles.call_count == 2


def test_inside_planner_refusal_reaches_panel_without_chair_advice():
    from test_microwave_grab_ui_flow import UI_TEXT, EngineError

    refused = type("Refused", (Exception,), {})
    take = Mock()
    take.plan_take_out.side_effect = refused("take-out approach: cuRobo refused: IK_FAIL")
    cls = load_node(
        {"_take_out", "_take_out_run", "_grasp_view", "_clear_stopped_grasp"},
        take_out=take,
        place_motion=SimpleNamespace(Refused=refused),
        ArmRefused=type("ArmRefused", (Exception,), {}),
        rim_detection=SimpleNamespace(WristCamera=Mock(), detect_container=Mock(return_value={"point": [0, 0, 0]})),
        BRIM_DETECTOR="brim_yolo",
    )
    node = dock_node(cls, fit_at(0.89, -0.25, 0))
    node.cfg.update(
        take_home_joints=[0] * 7,
        take_approach_speed_scale=0.3,
        wrist_topics=[],
        container_detector="sam3",
        brim_model_path="",
        brim_engine_dir="",
        container_prompt="container",
        sam3_threshold=0.5,
        rim_frames=3,
        rim_mask_iou=0.85,
        rim_timeout_s=60,
        grasp_up=0.035,
        reach_in=0.30,
        grasp_depth=0.0,
    )
    node._take_out = cls._take_out.__get__(node)
    scene = dict(check_path=Mock(), dock=dock_zone.assess((0.89, -0.25, 0), PROVISIONAL))
    with pytest.raises(refused, match="The chair is in the zone; the planner refused: .*IK_FAIL") as error:
        node._take_out(Mock(), False, Mock(), Mock(), scene=scene)
    # The action dispatcher translates place_motion.Refused to this same EngineError message.
    action_error = EngineError("refused", str(error.value), recoverable=True)
    what, advice = UI_TEXT.reason(str(action_error))
    assert "The chair is in the zone" in what and advice is None


def load_node(methods, **extra):
    from test_collision_world import world
    from test_microwave_grab_ui_flow import NODE, EngineError
    from test_retrieval_ui import load_class

    scope = dict(
        _goal_camera=lambda node, key, make: make(),  # (a direct action: a camera per call)
        EngineError=EngineError,
        contextmanager=contextmanager,
        json=json,
        np=np,
        collision_world=world,
        dock_zone=dock_zone,
        rammp_arm=SimpleNamespace(FRAME="arm_mount"),
        microwave_detection=SimpleNamespace(
            OPENING=[0.30, 0.19],
            DEPTH=0.30,
            RECESS=0.02,
            locate=Mock(),
            NotLocated=type("NotLocated", (Exception,), {}),
        ),
        _site_words=lambda text, site: text,
        SITES=("microwave", "fridge"),
        place_motion=Mock(Refused=type("Refused", (Exception,), {})),
        rim_detection=SimpleNamespace(NotDetected=type("NotDetected", (Exception,), {})),
    )
    return load_class(NODE, "Capability", methods | {"_live_dock"}, **{**scope, **extra})


def dock_node(cls, fit, enabled=True):
    config = dict(zip((f"dock_{axis}" for axis in dock_zone.AXES), PROVISIONAL, strict=True))
    config.update(
        dock_check=enabled,
        allow_execute=True,
        door_geometry_file="door.json",
        depth_topic="depth",
        camera_info_topic="info",
        detections_topic="detections",
        frames=3,
        timeout_s=10,
        agree_m=0.01,
        agree_deg=2,
        flange_to_tip=0.18,
        microwave_panel_width_m=0.12,
        microwave_border_m=0.025,
        microwave_wall_m=0.02,
        cavity_model=False,
        door_open_angle_deg=90,
        door_alignment_m=0.08,
        door_alignment_deg=10,
    )
    node = cls()
    node.cfg, node.mock = config, False
    node.arm = Mock()
    node.arm.set_obstacles.return_value = (True, "ok")
    node._take_out, node._save, node._run_save, node.get_logger = Mock(), Mock(), Mock(), Mock()
    if hasattr(cls, "_grab_collision_world"):
        globals_ = cls._grab_collision_world.__wrapped__.__globals__
        globals_["microwave_detection"].locate.return_value = {"fit": fit}
        world = globals_["collision_world"]
        # The real context manager sends and clears task obstacles. Only stub geometry construction.
        globals_["collision_world"] = SimpleNamespace(
            read_door=Mock(),
            fixed_outer_bounds=Mock(),
            shell_boxes=Mock(return_value=[]),
            door_box=Mock(return_value={"name": "door"}),
            loaded_obstacles=world.loaded_obstacles,
            InvalidGeometry=world.InvalidGeometry,
        )
    return node


@pytest.mark.parametrize(
    "ui_line_up, line_up_s, ui_attached, live",
    [
        (True, 0.0, True, True),  # the floor box under a UI press
        (True, 0.0, False, False),  # a direct goal with the deployment's 0 s: one fit, refused with the advice
        (True, 20.0, False, True),  # ... with a text-guide budget: the text guide
        (False, 0.0, True, False),
        (False, 20.0, True, True),
    ],
)
def test_the_floor_box_counts_only_with_a_ui(ui_line_up, line_up_s, ui_attached, live):
    cls = load_node({"_live_dock"})
    node = cls()
    node.cfg = dict(cavity_model=True, dock_check=True, ui_line_up=ui_line_up, dock_line_up_s=line_up_s)
    assert bool(node._live_dock(ui_attached)) == live


def test_a_direct_goal_outside_the_zone_refuses_once_with_the_advice():
    cls = load_node({"_grab_collision_world", "_check_dock", "_live_dock", "_line_up_dock"})
    node = dock_node(cls, fit_at(1.05, -0.25, 0))
    node.cfg.update(cavity_model=True, ui_line_up=True, dock_line_up_s=0.0)
    node._line_up_dock = Mock(side_effect=AssertionError("no guide for a direct goal"))
    ctx = SimpleNamespace(checkpoint=Mock(), progress=Mock())  # no dock_ui: a direct goal
    with pytest.raises(Exception, match="Move the chair"), node._grab_collision_world(ctx, Mock(), check_dock=True):
        pass
    node._line_up_dock.assert_not_called()


def test_the_joystick_hand_back_logs_a_base_error_but_a_stop_cancels():
    from capability_engine import BaseError

    cls = load_node({"_drive_by_hand"}, BaseError=BaseError)
    node = cls()
    node.mock = False
    node.base = Mock()
    log = Mock()
    node.base.request_mode.side_effect = BaseError("no MibStatus")
    node._drive_by_hand(log)
    assert "could not hand the chair" in log.call_args.args[0]
    cancelled = type("Cancelled", (Exception,), {})
    node.base.request_mode.side_effect = cancelled("stop")
    with pytest.raises(cancelled):
        node._drive_by_hand(log)
    node.base.request_mode.side_effect = None
    node._drive_by_hand(log)
    node.base.request_mode.assert_called_with("manual")
