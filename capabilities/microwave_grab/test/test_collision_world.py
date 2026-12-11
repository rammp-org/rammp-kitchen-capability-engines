"""Offline geometry and lifecycle regressions; no ROS graph or robot motion."""

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import numpy as np
import pytest
from capability_engine.driver_state import Refused as ArmRefused

PACKAGE = Path(__file__).parents[1] / "microwave_grab"
spec = importlib.util.spec_from_file_location("grab_collision_world", PACKAGE / "collision_world.py")
world = importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)

# Use the production cavity coordinate transforms without importing ROS/PyBullet.
tree = ast.parse((PACKAGE / "place_motion.py").read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Oven")
scope = {"np": np}
exec(compile(ast.Module(body=[cls], type_ignores=[]), "Oven", "exec"), scope)


@pytest.fixture
def oven():
    return scope["Oven"](
        dict(
            insertion_axis=[1, 0, 0],
            lateral_axis_left=[0, 1, 0],
            opening_corners=[[0, -0.1524, 0], [0, 0.1524, 0], [0, 0.1524, 0.1905], [0, -0.1524, 0.1905]],
            point=[0.1524, 0, 0.0159],
            floor_z=0.0159,
        )
    )


@pytest.fixture
def door():
    return dict(
        closed_normal=[-1, 0, 0],
        hinge=[0, 0.17, 0.1],
        closed_grasp_pos=[-0.067, -0.17, 0.1],
        door_z=[-0.03, 0.24],
        door_open_deg=90,
    )


def test_minimum_withdrawal_counts_full_brim_and_heading_projection(oven):
    heading = np.array([0.8, -0.6, 0.0])
    point = np.array([0.08, 0.02, 0.24])
    withdrawal = world.minimum_withdrawal(oven, point, heading, 0.015)
    assert withdrawal * 0.8 == pytest.approx(0.08 + 0.1676 + 0.015)
    with pytest.raises(world.InvalidGeometry, match="does not withdraw"):
        world.minimum_withdrawal(oven, point, -heading, 0.015)


def test_the_deep_stand_off_leaves_the_pre_grasp_just_outside_the_opening(oven):
    heading = np.array([0.8, -0.6, 0.0])
    target = np.array([0.03, 0.0, 0.1])  # 3 cm past the frame plane
    reach = world.stand_off_outside(oven, target, heading, 0.0786)
    pre = target - reach * heading
    assert pre @ oven.n == pytest.approx(-0.0786)  # the clearance in front of the frame plane, along the axis
    assert world.stand_off_outside(oven, np.array([-0.2, 0.0, 0.1]), heading, 0.05) == 0.0  # already outside
    with pytest.raises(world.InvalidGeometry, match="does not enter"):
        world.stand_off_outside(oven, target, -heading, 0.05)


def inside(box, p):
    a = np.radians(box["rpy_deg"][2])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return bool(np.all(np.abs((np.asarray(p) - box["position"]) @ R) <= np.asarray(box["dims"]) / 2))


def test_shell_leaves_cavity_open_and_blocks_control_panel(oven):
    boxes = world.shell_boxes(oven, [-0.28, 0.21, -0.04, 0.25], [0.3048, 0.1905], 0.3048, 0.0286, 0.02)
    for x in [-0.02, 0, 0.10, 0.30]:
        assert not any(inside(b, [x, 0, 0.10]) for b in boxes)
    for point in [[-0.01, -0.22, 0.1], [0.10, 0.19, 0.1], [0.10, 0, 0.23]]:
        assert any(inside(b, point) for b in boxes), point
    assert {b["name"] for b in boxes} == {"microwave_control_panel", "microwave_left_wall", "microwave_top"}
    for point in [[0.10, 0, -0.02], [0.315, 0, 0.1]]:
        assert not any(inside(b, point) for b in boxes)


@pytest.mark.parametrize("outer", [[-0.1, 0.21, -0.04, 0.25], [-0.28, 0.21, 0.01, 0.25], [np.nan, 0.21, -0.04, 0.25]])
def test_partial_or_invalid_outer_bounds_refused(oven, outer):
    with pytest.raises(world.InvalidGeometry):
        world.shell_boxes(oven, outer, [0.3048, 0.1905], 0.3048, 0.0286, 0.02)


def test_left_door_opens_outward_and_uses_handle_width(oven, door):
    box = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)
    assert box["dims"] == pytest.approx([0.04, 0.40, 0.31])
    assert box["position"][0] == pytest.approx(-0.2286)
    assert box["position"][1] == pytest.approx(0.1724)
    assert inside(box, [-0.2, 0.1724, 0.1])
    assert not inside(box, [0.2, 0.15, 0.1])  # never swing the slab into the oven


def test_geometry_rotates_and_translates_with_the_microwave(oven, door):
    first = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = np.array([0.7, -0.3, 0.2])
    oven.n, oven.w, oven.b0 = R @ oven.n, R @ oven.w, R @ oven.b0 + shift
    transformed = {
        k: (R @ np.asarray(v) + shift).tolist() for k, v in door.items() if k not in ("door_z", "door_open_deg")
    }
    transformed["door_open_deg"] = 90
    transformed["closed_normal"] = (R @ np.asarray(door["closed_normal"])).tolist()
    transformed["door_z"] = (np.asarray(door["door_z"]) + shift[2]).tolist()
    second = world.door_box(oven, transformed, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)
    np.testing.assert_allclose(second["position"], R @ first["position"] + shift)
    assert second["dims"] == pytest.approx(first["dims"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("closed_normal", [0, 1, 0]),
        ("door_z", None),
        ("closed_grasp_pos", [np.nan, 0, 0]),
    ],
)
def test_invalid_saved_door_dimensions_refused(oven, door, key, value):
    door[key] = value
    with pytest.raises(world.InvalidGeometry):
        world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)


@pytest.mark.parametrize(
    "key,value,expected_height",
    [
        ("hinge", [0.5, 0.17, 0.1], 0.31),
        ("door_z", [0.5, 0.8], 0.34),
    ],
)
def test_saved_coordinate_offsets_keep_door_anchored_to_live_cavity(oven, door, key, value, expected_height):
    # Saved hinge depth and absolute heights may belong to an earlier chair pose.
    # The live cavity sets placement; saved dimensions still set the slab's size.
    door[key] = value
    box = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)
    assert box["position"] == pytest.approx([-0.2286, 0.1724, 0.105])
    assert box["rpy_deg"] == pytest.approx([0, 0, 90])
    assert box["dims"] == pytest.approx([0.04, 0.40, expected_height])
    assert inside(box, [-0.2, 0.1724, 0.1])
    assert not inside(box, [0.2, 0.15, 0.1])  # the slab stays outside the cavity


def test_old_door_file_is_accepted_without_changing_timestamp(tmp_path):
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"hinge": [0, 0, 0]}))
    os.utime(path, (1, 1))
    assert world.read_door(path) == {"hinge": [0, 0, 0]}
    assert path.stat().st_mtime == 1
    path.write_text("[]")
    with pytest.raises(world.InvalidGeometry, match="object"):
        world.read_door(path)


@pytest.mark.parametrize("fail_at", ["refused", "unanswered", "motion", None])
def test_obstacle_update_and_cleanup(fail_at, monkeypatch):
    monkeypatch.setattr(world.time, "monotonic", lambda: 42.0)
    box = dict(name="top", position=[0, 0, 1], dims=[1, 1, 0 if fail_at == "refused" else 1])
    original = {**box, "name": "top"}
    replies = {
        "refused": (False, "invalid dimensions"),
        "unanswered": ArmRefused("update unanswered"),
    }
    arm = SimpleNamespace(set_obstacles=Mock(side_effect=[replies.get(fail_at, (True, "loaded")), (True, "clear")]))
    entered = []

    def plan():
        with world.loaded_obstacles(arm, [box], Mock()) as reply:
            entered.append(reply)
            if fail_at == "motion":
                raise RuntimeError("cancelled")

    if fail_at == "refused":
        with pytest.raises(world.InvalidGeometry, match="invalid dimensions"):
            plan()
    elif fail_at == "unanswered":
        with pytest.raises(world.InvalidGeometry, match="could not set microwave planner obstacles: update unanswered"):
            plan()
    elif fail_at:
        with pytest.raises(RuntimeError):
            plan()
    else:
        plan()
    assert entered == ([] if fail_at in replies else ["loaded"])
    assert arm.set_obstacles.call_args_list == [
        call([{**box, "name": "microwave_grab_top"}]),
        call([], even_if_cancelled=True, deadline=45.0),
    ]
    assert box == original


@pytest.mark.parametrize("cleanup", [(False, "planner unavailable"), RuntimeError("planner unavailable")])
def test_cleanup_failure_preserves_primary_error(cleanup):
    arm = SimpleNamespace(set_obstacles=Mock(side_effect=[(True, "set"), cleanup]))
    log = Mock()
    with pytest.raises(RuntimeError, match="cancelled"):
        with world.loaded_obstacles(arm, [], log):
            raise RuntimeError("cancelled")
    arm.set_obstacles.assert_called_with([], even_if_cancelled=True, deadline=ANY)
    log.assert_called_once()
    assert "planner unavailable" in log.call_args.args[0]


def test_read_saved_scene_from_local_metadata(tmp_path):
    record = tmp_path / "grasp_reached_scene.json"
    metadata = {"door_angle_deg": 90, "obstacles": [{"name": "top"}]}
    record.write_text(json.dumps(metadata))
    assert world.read_saved_scene(record) == metadata
    assert list(tmp_path.iterdir()) == [record]


def test_record_without_obstacles_asks_for_detection(tmp_path):
    record = tmp_path / "grasp_reached_scene.json"
    record.write_text(json.dumps({"world_file": str(tmp_path / "scene.yaml")}))
    with pytest.raises(world.InvalidGeometry, match="re-run detection"):
        world.read_saved_scene(record)


def test_local_path_refuses_door_contact_before_execution():
    checker = SimpleNamespace(clearance=Mock(side_effect=[(0.2, ""), (0.2, ""), (-0.01, "wrist vs door")]))
    checkpoint = Mock()
    with pytest.raises(world.InvalidGeometry, match="wrist vs door"):
        world.check_local_path(checker, [[0] * 7, [1] * 7], lambda qs, step: qs, 0.5, 0.01, checkpoint, "insertion")
    assert checkpoint.call_count == 2


def test_door_registration_ignores_allowed_saved_pose_drift(oven, door):
    outer = [-0.28, 0.21, -0.04, 0.25]
    original = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), outer, 0.0286)
    # Move both hinge and grasp without changing the saved door dimensions.
    for key in ("hinge", "closed_grasp_pos"):
        door[key] = (np.asarray(door[key]) + [0.04, -0.02, 0.01]).tolist()
    door["door_z"] = (np.asarray(door["door_z"]) + 0.01).tolist()
    registered = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), outer, 0.0286)
    np.testing.assert_allclose(original["position"], registered["position"])
    np.testing.assert_allclose(original["dims"], registered["dims"])


def test_submillimetre_wall_fit_is_refused(oven):
    with pytest.raises(world.InvalidGeometry, match="thinner than 5 mm"):
        world.shell_boxes(oven, [-0.28, 0.1531, -0.04, 0.25], [0.3048, 0.1905], 0.3048, 0.0286, 0.02)


def test_fixed_control_panel_and_borders_preserve_open_cavity(oven):
    outer = world.fixed_outer_bounds((0.3048, 0.1905), 0.127, 0.0254, 0.02)
    assert outer == pytest.approx([-0.2794, 0.1724, -0.0254, 0.2159])
    boxes = world.shell_boxes(oven, outer, (0.3048, 0.1905), 0.3048, 0.0286, 0.02)
    panel = next(b for b in boxes if b["name"] == "microwave_control_panel")
    assert panel["dims"][1] == pytest.approx(0.127)
    assert panel["position"][1] + panel["dims"][1] / 2 == pytest.approx(-0.1524)
    for name in ("microwave_top",):
        assert next(b for b in boxes if b["name"] == name)["dims"][2] == pytest.approx(0.0254)
    for x in [-0.02, 0.1, 0.30]:
        assert not any(inside(b, [x, 0, 0.1]) for b in boxes)


@pytest.mark.parametrize("panel,border,left", [(0, 0.0254, 0.02), (0.127, -1, 0.02), (float("nan"), 0.0254, 0.02)])
def test_invalid_fixed_dimensions_refused(panel, border, left):
    with pytest.raises(world.InvalidGeometry):
        world.fixed_outer_bounds((0.3048, 0.1905), panel, border, left)


@pytest.mark.parametrize("distance,passes", [(0.009, True), (0.005, True), (0.004, False), (-0.001, False)])
def test_five_mm_grab_clearance_threshold(distance, passes):
    checker = SimpleNamespace(clearance=Mock(return_value=(distance, "forearm vs door")))

    def run():
        world.check_local_path(checker, [[0] * 7], lambda qs, step: qs, 0.5, 0.005, Mock(), "insertion")

    if passes:
        run()
    else:
        with pytest.raises(world.InvalidGeometry):
            run()


def test_open_door_right_surface_is_cavity_left_edge(oven, door):
    box = world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.2794, 0.1724, -0.0254, 0.2159], 0.0286)
    yaw = np.radians(box["rpy_deg"][2])
    normal = np.array([np.cos(yaw), np.sin(yaw), 0])
    along = np.array([-np.sin(yaw), np.cos(yaw), 0])
    half_across = abs(normal @ oven.w) * box["dims"][0] / 2 + abs(along @ oven.w) * box["dims"][1] / 2
    minimum_a = float((np.array(box["position"]) - oven.b0) @ oven.w) - half_across
    assert minimum_a == pytest.approx(0.3048 / 2)
    assert not inside(box, [-0.2, 0.15, 0.1])  # immediately inside the cavity's left edge


def test_precise_clearance_report_preserves_failed_sample():
    report = Mock()
    checker = SimpleNamespace(clearance=Mock(return_value=(0.004876, "forearm vs door")))
    with pytest.raises(world.InvalidGeometry, match="4.876 mm below 5.000 mm"):
        world.check_local_path(checker, [[0.1] * 7], lambda qs, step: qs, 0.5, 0.005, Mock(), "insertion", report)
    diagnostic = report.call_args.args[0]
    assert diagnostic["distance_mm"] == pytest.approx(4.876)
    assert diagnostic["joints"] == [0.1] * 7
    assert diagnostic["required_mm"] == 5


def test_successful_path_reports_minimum_clearance():
    report = Mock()
    checker = SimpleNamespace(clearance=Mock(side_effect=[(0.012, "arm"), (0.009, "finger")]))
    world.check_local_path(checker, [[0] * 7], lambda qs, step: qs, 0.5, 0.005, Mock(), "lift", report)
    assert report.call_args.args[0]["distance_mm"] == pytest.approx(9)


CAVITY = ([0.3048, 0.1905], 0.3048, 0.0286, 0.0159, [-0.28, 0.17, -0.03, 0.22], 0.02)


def test_cavity_boxes_close_every_side_of_the_cavity_at_true_size(oven):
    boxes = world.cavity_boxes(oven, *CAVITY)
    free = [
        [0.15, 0, 0.0159 + 0.002],
        [0.15, 0, 0.1905 - 0.002],
        [0.002, 0.15, 0.1],
        [0.002, -0.15, 0.1],
        [0.30, 0, 0.1],
        [-0.10, 0, 0.1],
    ]
    for p in free:
        assert not any(inside(b, p) for b in boxes), p
    blocked = [
        [0.15, 0, 0.0159 - 0.002],
        [0.15, 0, 0.1905 + 0.002],
        [0.15, 0.1544, 0.1],
        [0.15, -0.1544, 0.1],
        [0.3048 + 0.002, 0, 0.1],
        [0.01, 0, -0.002],
    ]
    for p in blocked:
        assert any(inside(b, p) for b in boxes), p


def test_cavity_compensation_moves_only_floor_and_ceiling(oven):
    true = {b["name"]: b for b in world.cavity_boxes(oven, *CAVITY)}
    comp = {b["name"]: b for b in world.cavity_boxes(oven, *CAVITY, comp_down=0.02, comp_up=0.016)}
    assert inside(true["microwave_glass"], [0.15, 0, 0.0159 - 0.01])
    assert not inside(comp["microwave_glass"], [0.15, 0, 0.0159 - 0.01])
    assert inside(comp["microwave_glass"], [0.15, 0, 0.0159 - 0.021])
    assert not inside(comp["microwave_top"], [0.15, 0, 0.1905 + 0.01])
    assert inside(comp["microwave_top"], [0.15, 0, 0.1905 + 0.017])
    for name in ("microwave_left_wall", "microwave_control_panel", "microwave_back"):
        assert comp[name] == true[name]


def test_cavity_compensation_out_of_range_refused(oven):
    with pytest.raises(world.InvalidGeometry):
        world.cavity_boxes(oven, *CAVITY, comp_down=0.2)


def test_pre_shrink_is_undone_by_the_planners_padding(oven):
    boxes = world.cavity_boxes(oven, *CAVITY)
    shrunk = world.pre_shrink(boxes, 0.02)
    for b, s in zip(boxes, shrunk, strict=True):
        np.testing.assert_allclose(np.asarray(s["dims"]) + 0.04, b["dims"])
        assert s["position"] == b["position"]
    with pytest.raises(world.InvalidGeometry):
        world.pre_shrink([dict(name="thin", position=[0, 0, 0], rpy_deg=[0, 0, 0], dims=[0.03, 1, 1])], 0.02)


def test_pre_shrink_leaves_the_planners_unpadded_names(oven):
    # a planner config listing microwave boxes in its no_pad_names does not pad them: shrinking them too would
    # leave cuRobo's walls and ceiling 2 cm short of the real ones
    boxes = world.cavity_boxes(oven, *CAVITY)
    shrunk = {b["name"]: b for b in world.pre_shrink(boxes, 0.02, {"microwave_top", "microwave_left_wall"})}
    for b in boxes:
        grown = 0.0 if b["name"] in ("microwave_top", "microwave_left_wall") else 0.04
        np.testing.assert_allclose(np.asarray(shrunk[b["name"]]["dims"]) + grown, b["dims"])


def test_planner_settings_and_spheres(tmp_path):
    (tmp_path / "robot.yaml").write_text(
        "robot_cfg:\n  kinematics:\n    collision_sphere_buffer: 0.005\n"
        "    collision_spheres:\n      a: [{center: [0, 0, 0.1], radius: 0.03}]\n"
    )
    (tmp_path / "planner.yaml").write_text("robot: robot.yaml\nlayers: []\n")
    padding, robot, no_pad = world.planner_settings(tmp_path / "planner.yaml")
    assert padding == 0.02 and robot == tmp_path / "robot.yaml" and no_pad == {"pedestal"}
    (tmp_path / "planner.yaml").write_text(
        "robot: robot.yaml\nplanner:\n  world_padding: 0.01\n  no_pad_names: [pedestal, microwave_top]\n"
    )
    assert world.planner_settings(tmp_path / "planner.yaml")[::2] == (0.01, {"pedestal", "microwave_top"})
    spheres = world.robot_spheres(robot)
    np.testing.assert_allclose(spheres["a"][0][1], 0.035)


def test_compensation_and_band_arithmetic():
    extent = (0.0514, 0.0863, 0.0738, 0.1047)  # the twin run's hull and sphere reach (m)
    down, up = world.sphere_compensation(extent)
    np.testing.assert_allclose([down, up], [0.0738 - 0.0514 - 0.002, 0.1047 - 0.0863 - 0.002])
    assert world.sphere_compensation((0.08, 0.08, 0.07, 0.07)) == (0.0, 0.0)
    lo, hi = world.tool_band(0.25, 0.4246, extent, 0.005)
    np.testing.assert_allclose([lo, hi], [0.25 + 0.0514 + 0.005, 0.4246 - 0.0863 - 0.005])


def test_local_path_checks_the_given_finger_states():
    checker = Mock()
    checker.clearance.return_value = (0.02, "finger vs glass")
    world.check_local_path(
        checker, [np.zeros(7)], lambda qs, step: qs, 0.5, 0.005, lambda: None, "in", fingers=(0.4, True)
    )
    assert [c.kwargs["closed"] for c in checker.clearance.call_args_list] == [0.4, True]


def _cavity_world_method():
    """The node's _cavity_world, without importing ROS."""
    tree = ast.parse((PACKAGE / "microwave_grab_node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_cavity_world")
    opening, depth, recess, floor = CAVITY[:4]
    names = dict(
        CAVITY_OBSTACLES_FILE="last_cavity_obstacles.json",
        collision_world=world,
        microwave_detection=SimpleNamespace(OPENING=opening, DEPTH=depth, RECESS=recess, FLOOR=floor),
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), "microwave_grab_node.py", "exec"), names)
    return names["_cavity_world"]


@pytest.mark.parametrize("brim_height,lift_pitch", [(0.059, -14.0), (0.064, -22.0)])
def test_cavity_grasp_uses_configured_height_and_lift_pitch(monkeypatch, oven, brim_height, lift_pitch):
    tree = ast.parse((PACKAGE / "microwave_grab_node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_cavity_grasp")

    def grasp_pose(model, q0, point, *_):
        return dict(target=point, quat=np.array([0.0, 0.0, 0.0, 1.0]))

    names = dict(
        np=np,
        json=json,
        collision_world=world,
        microwave_detection=SimpleNamespace(OPENING=CAVITY[0]),
        take_out=SimpleNamespace(grasp_pose=grasp_pose),
        GRIPPER_FULL_RAD=0.8,
        CAVITY_OBSTACLES_FILE="last_cavity_obstacles.json",
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), "microwave_grab_node.py", "exec"), names)
    node = SimpleNamespace(_cavity_world=Mock(return_value="boxes"), _run_save=Mock())
    model = SimpleNamespace(ik=Mock(return_value=np.zeros(7)))
    monkeypatch.setattr(world, "hand_extent", lambda *_: (0.04, 0.04, 0.04, 0.04))
    monkeypatch.setattr(world, "finger_gap", lambda *_: 0.045)
    scene = dict(cavity=dict(oven=oven, spheres=[]))
    cfg = dict(
        cavity_brim_height_m=brim_height,
        cavity_lift_pitch_deg=lift_pitch,
        cavity_brim_tol=0.04,
        cavity_heading="oven",
        cavity_pitch_deg=16.0,
        cavity_grasp_depth=-0.015,
        cavity_grip_open=0.5,
        cavity_margin=0.005,
        cavity_lift=0.024,
        reach_in=0.30,
    )
    rim = dict(point=np.array([0.10, 0.0, oven.floor_z + 0.054]))

    grasp, motion, info = names["_cavity_grasp"](node, model, np.zeros(7), rim, scene, cfg, Mock())

    assert grasp["target"][2] == pytest.approx(oven.floor_z + brim_height)
    assert motion["lift_pitch_deg"] == lift_pitch
    assert motion["take_lift"] == 0.024
    assert info["lift_pitch_deg"] == lift_pitch
    assert info["detected_point_minus_brim_m"] == pytest.approx(0.054 - brim_height)


def _cavity_grasp_call(monkeypatch, oven, rim, **cfg_extra):
    tree = ast.parse((PACKAGE / "microwave_grab_node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_cavity_grasp")

    def grasp_pose(model, q0, point, *_):
        return dict(target=point, quat=np.array([0.0, 0.0, 0.0, 1.0]))

    names = dict(
        np=np,
        json=json,
        collision_world=world,
        microwave_detection=SimpleNamespace(OPENING=CAVITY[0]),
        take_out=SimpleNamespace(grasp_pose=grasp_pose),
        place_motion=SimpleNamespace(Refused=RuntimeError),
        GRIPPER_FULL_RAD=0.8,
        CAVITY_OBSTACLES_FILE="last_cavity_obstacles.json",
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), "microwave_grab_node.py", "exec"), names)
    node = SimpleNamespace(_cavity_world=Mock(return_value="boxes"), _run_save=Mock())
    model = SimpleNamespace(ik=Mock(return_value=np.zeros(7)))
    monkeypatch.setattr(world, "hand_extent", lambda *_: (0.04, 0.04, 0.04, 0.04))
    monkeypatch.setattr(world, "finger_gap", lambda *_: 0.045)
    cfg = {
        **dict(
            cavity_brim_height_m=0.059,
            cavity_lift_pitch_deg=-14.0,
            cavity_brim_tol=0.04,
            cavity_heading="oven",
            cavity_pitch_deg=16.0,
            cavity_grasp_depth=-0.015,
            cavity_grip_open=0.5,
            cavity_margin=0.005,
            cavity_lift=0.024,
            reach_in=0.30,
        ),
        **cfg_extra,
    }
    log = Mock()
    grasp, _, info = names["_cavity_grasp"](
        node, model, np.zeros(7), rim, dict(cavity=dict(oven=oven, spheres=[])), cfg, log
    )
    return grasp, info, log


def test_the_cavity_grasp_goes_to_the_measured_brim(monkeypatch, oven):
    measured = oven.floor_z + 0.054
    rim = dict(point=np.array([0.10, 0.0, oven.floor_z + 0.05]), brim_z=measured)
    grasp, info, _ = _cavity_grasp_call(
        monkeypatch, oven, rim, cavity_brim_source="measured", cavity_brim_offset_m=-0.002
    )
    assert grasp["target"][2] == pytest.approx(measured - 0.002)
    assert info["brim_source"] == "measured"
    assert info["measured_brim_z"] == pytest.approx(round(measured, 4))
    assert info["model_brim_z"] == pytest.approx(round(oven.floor_z + 0.059, 4))


def test_an_unmeasured_brim_falls_back_to_the_models_height(monkeypatch, oven):
    rim = dict(point=np.array([0.10, 0.0, oven.floor_z + 0.05]), brim_z=None, brim_z_info=dict(why="12 brim pixels"))
    grasp, info, log = _cavity_grasp_call(monkeypatch, oven, rim, cavity_brim_source="measured")
    assert grasp["target"][2] == pytest.approx(oven.floor_z + 0.059)
    assert info["brim_source"] == "model"
    assert "12 brim pixels" in log.call_args_list[0].args[0]


def test_a_measured_brim_far_from_the_models_is_refused(monkeypatch, oven):
    rim = dict(point=np.array([0.10, 0.0, oven.floor_z + 0.05]), brim_z=oven.floor_z + 0.11)
    with pytest.raises(RuntimeError, match="brim's measured height is"):
        _cavity_grasp_call(monkeypatch, oven, rim, cavity_brim_source="measured")


def test_the_model_source_ignores_a_measured_brim(monkeypatch, oven):
    rim = dict(point=np.array([0.10, 0.0, oven.floor_z + 0.05]), brim_z=oven.floor_z + 0.054)
    grasp, info, _ = _cavity_grasp_call(monkeypatch, oven, rim, cavity_brim_source="model")
    assert grasp["target"][2] == pytest.approx(oven.floor_z + 0.059)
    assert info["brim_source"] == "model"


def _cavity_node(oven, reply, no_pad=frozenset()):
    door_box = dict(name="microwave_open_door", position=[0, 0.3, 0.1], rpy_deg=[0, 0, 90], dims=[0.05, 0.4, 0.3])
    node = SimpleNamespace(
        cfg=dict(microwave_wall_m=CAVITY[5]),
        arm=SimpleNamespace(set_obstacles=Mock(return_value=reply)),
        _save=Mock(),
    )
    scene = dict(cavity=dict(oven=oven, outer=CAVITY[4], door_box=door_box, padding=0.02, no_pad=no_pad))
    return node, scene, door_box


def test_cavity_world_replaces_the_planners_boxes_through_set_obstacles(oven):
    node, scene, door_box = _cavity_node(oven, (True, "7 boxes"))
    assert _cavity_world_method()(node, scene, 0.011, 0.006, Mock()) == "7 boxes"
    (sent,), kwargs = node.arm.set_obstacles.call_args
    assert kwargs == {}  # a plain replace: the scene's loaded_obstacles clears them as the action ends
    compensated = world.cavity_boxes(oven, *CAVITY, 0.011, 0.006)
    assert [b["name"] for b in sent] == ["microwave_grab_" + b["name"] for b in [*compensated, door_box]]
    for b, s in zip(compensated, sent[:-1], strict=True):  # the planner's 2 cm padding grows them back
        np.testing.assert_allclose(np.asarray(s["dims"]) + 0.04, b["dims"])
        assert s["position"] == b["position"]
    assert sent[-1] == {**door_box, "name": "microwave_grab_microwave_open_door"}  # the door padded as usual
    assert not hasattr(node.arm, "set_world")  # no world file: a set_world call would raise here
    node._save.assert_called_once_with(
        "last_cavity_obstacles.json",
        dict(obstacles=sent, sphere_compensation_m=[0.011, 0.006], planner_padding_m=0.02),
    )


def test_cavity_world_pre_shrinks_by_the_names_the_planner_holds(oven):
    # the planner matches no_pad_names on the names it is sent: only a prefixed one exempts a box
    node, scene, _ = _cavity_node(oven, (True, "ok"), no_pad={"microwave_top", "microwave_grab_microwave_back"})
    _cavity_world_method()(node, scene, 0.0, 0.0, Mock())
    sent = {b["name"]: b for b in node.arm.set_obstacles.call_args.args[0]}
    for b in world.cavity_boxes(oven, *CAVITY):
        grown = 0.0 if b["name"] == "microwave_back" else 0.04
        np.testing.assert_allclose(np.asarray(sent["microwave_grab_" + b["name"]]["dims"]) + grown, b["dims"])


@pytest.mark.parametrize(
    "reply,reason",
    [
        ((False, "box too thin"), "cuRobo refused microwave obstacles: box too thin"),
        (ArmRefused("update unanswered"), "could not set microwave planner obstacles: update unanswered"),
    ],
)
def test_cavity_world_refusal_is_reported_and_keeps_what_was_asked(oven, reply, reason):
    node, scene, _ = _cavity_node(oven, reply)
    if isinstance(reply, ArmRefused):
        node.arm.set_obstacles.side_effect = reply
    node._save.side_effect = lambda *_: node.arm.set_obstacles.assert_not_called()  # saved before it is sent
    with pytest.raises(world.InvalidGeometry, match=reason):
        _cavity_world_method()(node, scene, 0.0, 0.0, Mock())
    (sent,) = node.arm.set_obstacles.call_args.args
    assert node._save.call_args.args[1]["obstacles"] == sent


def test_door_box_does_not_read_the_saved_opening_angle(oven, door):
    def box():
        return world.door_box(oven, door, 90, 0.08, 10, (0.3048, 0.1905), [-0.28, 0.21, -0.04, 0.25], 0.0286)

    expected = box()
    for saved in (0.0, 50, None):
        door["door_open_deg"] = saved
        assert box() == expected
    del door["door_open_deg"]
    assert box() == expected


@pytest.mark.parametrize(
    ("closed", "angle"), [(True, 0.7), (False, 0.0), (0.4, 0.4)], ids=["closed", "open", "at an angle"]
)
def test_a_path_check_asks_only_for_links_near_a_box(monkeypatch, closed, angle):
    # place_motion imports ROS: its function alone, on a stand-in for PyBullet
    tree = ast.parse((Path(__file__).parents[1] / "microwave_grab/place_motion.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "finger_clearance")
    scope = dict(
        sim=SimpleNamespace(
            ARM=list(range(7)),
            FINGER_JOINTS=[10, 11],
            FINGER_CLOSE_SIGN={10: 1.0, 11: -1.0},
            FINGER_CLOSED_RAD=0.7,
            FINGERTIP_OPEN_RAD=0.0,
            CLEARANCE_QUERY_M=0.5,
        )
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), "finger_clearance", "exec"), scope)
    joints, asked = {}, []
    fake = SimpleNamespace(
        resetJointState=lambda _robot, joint, value, physicsClientId: joints.__setitem__(joint, value),
        getClosestPoints=lambda _robot, body, within, physicsClientId: (
            asked.append(within) or ([(0,) * 3 + (2,) + (0,) * 4 + (0.012,)] if body == "glass" else [])
        ),
        getJointInfo=lambda _robot, link, physicsClientId: (None,) * 12 + (b"finger",),
    )
    monkeypatch.setitem(sys.modules, "pybullet", fake)
    rb = SimpleNamespace(robot_id=0, physics_client_id=0)
    boxes = [("top", "top"), ("glass", "glass")]

    assert scope["finger_clearance"](rb, [0.1] * 7, boxes, closed, within=0.05) == (0.012, "finger vs glass")
    assert asked == [0.05, 0.05]
    assert joints[10] == pytest.approx(angle) and joints[11] == pytest.approx(-angle)
    assert scope["finger_clearance"](rb, [0.1] * 7, boxes[:1], closed, within=0.05) == (9.0, "")


def _anchor(fit, door):
    """_anchor_to_glass from the node's source with the production collision world and Oven."""
    tree = ast.parse((PACKAGE / "microwave_grab_node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_anchor_to_glass")

    def raised(f, dz):
        return {
            **f,
            "opening_corners": [[x, y, z + dz] for x, y, z in f["opening_corners"]],
            "point": [f["point"][0], f["point"][1], f["point"][2] + dz],
            "floor_z": f["floor_z"] + dz,
        }

    names = dict(
        np=np,
        collision_world=world,
        microwave_detection=SimpleNamespace(OPENING=CAVITY[0], DEPTH=0.30, RECESS=0.02, FLOOR=0.0159, raised=raised),
        place_motion=SimpleNamespace(Refused=RuntimeError, Oven=scope["Oven"]),
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), "microwave_grab_node.py", "exec"), names)
    cfg = dict(
        cavity_glass_tol=0.05,
        microwave_wall_m=0.012,
        door_open_angle_deg=90.0,
        door_alignment_m=0.08,
        door_alignment_deg=10.0,
    )
    node = SimpleNamespace(
        cfg=cfg, arm=Mock(set_obstacles=Mock(return_value=(True, "set"))), _run_save=Mock(), _save=Mock()
    )
    oven = scope["Oven"](fit)
    outer = world.fixed_outer_bounds(CAVITY[0], 0.10, 0.03, 0.012)
    scene = dict(
        metadata=dict(obstacles=[], opening_corners=fit["opening_corners"]),
        cavity=dict(oven=oven, outer=outer, door_box=None, fit=fit, door=door),
        rebuild_checker=Mock(),
    )
    return names["_anchor_to_glass"], node, scene


FIT = dict(
    insertion_axis=[1, 0, 0],
    lateral_axis_left=[0, 1, 0],
    opening_corners=[[0, -0.1524, 0], [0, 0.1524, 0], [0, 0.1524, 0.1905], [0, -0.1524, 0.1905]],
    point=[0.1524, 0, 0.0159],
    floor_z=0.0159,
)


def test_the_cavity_moves_to_the_glass_the_wrist_measured(door):
    """12-11: the scene fit (with the robot's -2.1 cm) put the glass 1.6 cm under the wrist camera's: the model
    moves to the wrist's glass, cuRobo and the clearance check get the moved boxes."""
    anchor, node, scene = _anchor(FIT, door)
    anchor(node, scene, dict(glass_z=0.0159 + 0.016), Mock())
    assert scene["cavity"]["oven"].floor_z == pytest.approx(0.0319)
    assert scene["cavity"]["fit"]["opening_corners"][0][2] == pytest.approx(0.016)
    boxes = scene["metadata"]["obstacles"]
    assert boxes and boxes[-1] is scene["cavity"]["door_box"]
    sent = node.arm.set_obstacles.call_args[0][0]
    assert all(b["name"].startswith("microwave_grab_") for b in sent) and len(sent) == len(boxes)
    scene["rebuild_checker"].assert_called_once_with(boxes)
    node._run_save.assert_called_once()
    assert node._run_save.call_args[0][1]["moved_m"] == pytest.approx(0.016)


def test_no_glass_measured_keeps_the_fit(door):
    anchor, node, scene = _anchor(FIT, door)
    log = Mock()
    anchor(node, scene, dict(glass_z=None, glass_z_info=dict(why="too few pixels")), log)
    assert scene["cavity"]["oven"].floor_z == pytest.approx(0.0159)
    node.arm.set_obstacles.assert_not_called()
    assert "too few pixels" in log.call_args[0][0]


def test_a_glass_far_from_the_fit_is_refused(door):
    anchor, node, scene = _anchor(FIT, door)
    with pytest.raises(RuntimeError, match="off the scene camera's fit"):
        anchor(node, scene, dict(glass_z=0.0159 + 0.06), Mock())
    node.arm.set_obstacles.assert_not_called()


def test_a_brim_just_over_the_band_grasps_at_the_band_edge(monkeypatch, oven):
    """A tall container's brim just above where the hand fits: the tool goes to the band's top when the brim still
    sits 1 cm inside the fingertips there (logged, tool_minus_brim_m)."""
    ceiling = oven.b0[2] + CAVITY[0][1]
    _, hi = world.tool_band(oven.floor_z, ceiling, (0.04, 0.04, 0.04, 0.04), 0.005)
    rim = dict(point=np.array([0.10, 0.0, hi]), brim_z=hi + 0.005)  # the brim 5 mm over the band's top
    grasp, info, log = _cavity_grasp_call(
        monkeypatch, oven, rim, cavity_brim_source="measured", cavity_brim_height_m=hi - oven.floor_z
    )
    assert grasp["target"][2] == pytest.approx(hi - 0.0005, abs=1e-4)
    assert info["tool_minus_brim_m"] == pytest.approx(-0.0055, abs=2e-4)
    assert any("to fit the band" in c[0][0] for c in log.call_args_list)
