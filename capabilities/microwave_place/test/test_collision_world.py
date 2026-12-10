"""The place's microwave at true size: the hollow cavity and the open door from the fit, the held container, and
which boxes each leg of the route is held to. No ROS; the container's test needs PyBullet."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from microwave_common import payload, planner
from scipy.spatial.transform import Rotation

PACKAGE = Path(__file__).parents[1] / "microwave_place"
spec = importlib.util.spec_from_file_location("place_collision_world", PACKAGE / "collision_world.py")
world = importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)

OPENING, DEPTH, RECESS, FLOOR, WALL = (0.3048, 0.1905), 0.3048, 0.0286, 0.0159, 0.02
OUTER = world.fixed_outer_bounds(OPENING, 0.127, 0.0254, WALL)


def production(names, scope):
    """The named top-level definitions of place_motion.py, without importing ROS or the arm model."""
    tree = ast.parse((PACKAGE / "place_motion.py").read_text())

    def defined(node):
        if isinstance(node, ast.Assign):
            return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        return {getattr(node, "name", None)}

    body = [node for node in tree.body if defined(node) & set(names)]
    assert len(body) == len(names), names
    exec(compile(ast.Module(body=body, type_ignores=[]), "place_motion", "exec"), scope)
    return scope


@pytest.fixture
def oven():
    Oven = production(["Oven"], {"np": np})["Oven"]
    return Oven(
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


def inside(box, p):
    a = np.radians(box["rpy_deg"][2])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return bool(np.all(np.abs((np.asarray(p) - box["position"]) @ R) <= np.asarray(box["dims"]) / 2))


def test_cavity_boxes_close_every_side_of_the_cavity_at_true_size(oven):
    boxes = world.cavity_boxes(oven, OPENING, DEPTH, RECESS, FLOOR, OUTER, WALL)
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


def test_the_planners_body_box_covers_the_cavity_and_the_control_panel(oven):
    body = world.body_box(oven, DEPTH, RECESS, OUTER, WALL)
    assert body["name"] == "microwave"
    for p in ([0.15, 0, 0.1], [0.0, -0.27, 0.1], [-0.02, 0.16, 0.2], [0.32, 0, 0.0]):
        assert inside(body, p), p
    assert not inside(body, [-0.04, 0, 0.1])  # in front of the frame


def test_fixed_outer_bounds_put_the_control_panel_right_of_the_cavity():
    assert OUTER == pytest.approx([-0.2794, 0.1724, -0.0254, 0.2159])


@pytest.mark.parametrize("panel,border,left", [(0, 0.0254, 0.02), (0.127, -1, 0.02), (float("nan"), 0.0254, 0.02)])
def test_invalid_fixed_dimensions_refused(panel, border, left):
    with pytest.raises(world.InvalidGeometry):
        world.fixed_outer_bounds(OPENING, panel, border, left)


def test_left_door_opens_outward_and_uses_handle_width(oven, door):
    box = world.door_box(oven, 90, OPENING, [-0.28, 0.21, -0.04, 0.25], RECESS, door=door)
    assert box["dims"] == pytest.approx([0.04, 0.40, 0.31])
    assert box["position"][0] == pytest.approx(-0.2286)
    assert box["position"][1] == pytest.approx(0.1724)
    assert inside(box, [-0.2, 0.1724, 0.1])
    assert not inside(box, [0.2, 0.15, 0.1])  # never swing the slab into the oven


def test_open_door_right_surface_is_cavity_left_edge(oven, door):
    box = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)
    yaw = np.radians(box["rpy_deg"][2])
    normal = np.array([np.cos(yaw), np.sin(yaw), 0])
    along = np.array([-np.sin(yaw), np.cos(yaw), 0])
    half_across = abs(normal @ oven.w) * box["dims"][0] / 2 + abs(along @ oven.w) * box["dims"][1] / 2
    minimum_a = float((np.array(box["position"]) - oven.b0) @ oven.w) - half_across
    assert minimum_a == pytest.approx(0.3048 / 2)
    assert not inside(box, [-0.2, 0.15, 0.1])  # immediately inside the cavity's left edge


def test_door_follows_the_fit_not_the_saved_pose_or_angle(oven, door):
    expected = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)
    moved = dict(door, door_open_deg=0.0)  # as the robot's door.json of 2026-12-06: stale, 17 cm off
    for key in ("hinge", "closed_grasp_pos"):
        moved[key] = (np.asarray(door[key]) + [0.3, -0.17, 0.05]).tolist()
    assert world.door_box(oven, 90, OPENING, OUTER, RECESS, door=moved) == expected
    del moved["door_open_deg"]
    assert world.door_box(oven, 90, OPENING, OUTER, RECESS, door=moved) == expected


def test_door_rotates_and_translates_with_the_microwave(oven, door):
    first = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = np.array([0.7, -0.3, 0.2])
    oven.n, oven.w, oven.b0 = R @ oven.n, R @ oven.w, R @ oven.b0 + shift
    second = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)
    np.testing.assert_allclose(second["position"], R @ first["position"] + shift, atol=1e-9)
    assert second["dims"] == pytest.approx(first["dims"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("hinge", [0, 1.0, 0.1]),  # a door over 70 cm wide
        ("closed_normal", [0, 0, 1]),
        ("door_z", None),
        ("door_z", [0.8, 0.5]),
        ("closed_grasp_pos", [np.nan, 0, 0]),
    ],
)
def test_unusable_door_record_refused(oven, door, key, value):
    door[key] = value
    with pytest.raises((world.InvalidGeometry, TypeError)):
        world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)


def test_route_check_holds_each_leg_to_the_right_boxes():
    """Carried in: arm, level and sagging container against everything, the sagging one not the glass. Lowering and
    release: nothing against the cavity's floor (it stops the lowering), no container after the release."""
    seen = []

    def finger_clearance(rb, q, bodies, fingers):
        seen.append(("arm", q, tuple(b[1] for b in bodies), fingers))
        return (0.05, "link vs box")

    class Held:
        def clearance(self, T, bodies, level_only=()):
            seen.append(("held", T, tuple(b[1] for b in bodies), tuple(b[1] for b in level_only)))
            return (0.004 if T == "in" else 0.05, "the container vs microwave_top")

    class StageFailed(Exception):
        def __init__(self, stage, reason):
            super().__init__(f"{stage}: {reason}")

    motion = SimpleNamespace(
        finger_clearance=finger_clearance,
        dense=lambda qs, step: qs,
        StageFailed=StageFailed,
        LINE_STEP_DEG=0.5,
        Refused=ValueError,
    )
    scope = {"check_route": lambda *args: planner.check_route(motion, *args)}
    names = ["microwave_top", "microwave_bottom", "microwave_glass", "microwave_open_door"]
    checker = SimpleNamespace(bodies=[(i, name) for i, name in enumerate(names)])
    model = SimpleNamespace(rb=None, fk=lambda q: q)
    legs = [("transit", ["out"], True, True, False), ("descent", ["down"], True, True, True)]
    worst = scope["check_route"](model, checker, Held(), legs, 0.01)
    assert worst == {"transit": [0.05, "link vs box"], "descent": [0.05, "link vs box"]}
    hard = ("microwave_top", "microwave_open_door")
    assert seen == [
        ("arm", "out", tuple(names), True),
        ("held", "out", tuple(names), ()),
        ("arm", "down", hard, True),
        ("held", "down", hard, ()),
    ]
    seen.clear()
    with pytest.raises(StageFailed, match=r"line in clearance 0.4 cm < 1.0 \(the container vs microwave_top\)"):
        scope["check_route"](model, checker, Held(), [("line in", ["in"], True, True, False)], 0.01)
    seen.clear()
    scope["check_route"](model, checker, Held(), [("back-out", ["in"], 0.4, False, True)], 0.01)
    assert seen == [("arm", "in", hard, 0.4)]


def test_held_container_level_and_sagging_over_the_glass():
    """The slot the `above` parameter is set from: with the tool 9 cm over the glass the level container's base is
    3.1 cm over it and the sagging one's far bottom edge 0.4 cm; the sagging one is not held to `level_only`."""
    p = pytest.importorskip("pybullet")
    cid = p.connect(p.DIRECT)
    try:
        model = SimpleNamespace(rb=SimpleNamespace(physics_client_id=cid))
        motion = SimpleNamespace(
            sim=SimpleNamespace(CLEARANCE_QUERY_M=0.3),
            _world_pose=lambda model, pos, quat: (list(pos), list(quat)),
        )
        scope = {"Held": lambda model, q_grasp=None: payload.Held(model, q_grasp, motion=motion)}
        glass = p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.05], physicsClientId=cid),
            physicsClientId=cid,
        )
        p.resetBasePositionAndOrientation(glass, [0.1, 0, -0.05], [0, 0, 0, 1], physicsClientId=cid)  # top at z 0
        held = scope["Held"](model)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("y", 100, degrees=True).as_matrix()  # tool z ahead along +x, 10 deg nose-down
        T[:3, 3] = [0.0, 0.0, 0.09]
        both = held.clearance(T, [(glass, "microwave_glass")])
        level = held.clearance(T, [], [(glass, "microwave_glass")])
        assert both[0] == pytest.approx(0.0044, abs=0.001)
        assert both[1] == "the sagging container vs microwave_glass"
        assert level[0] == pytest.approx(0.031, abs=0.001)
        assert level[1] == "the container vs microwave_glass"
        held.close()
        assert held.bodies == []

        # grasped with the hand as at T, the container pitches with it: 6 deg nose-up lifts the sagging one's far
        # edge 1.4 cm off the glass (pitch_up_deg)
        def pose(nose_down):
            P = T.copy()
            P[:3, :3] = Rotation.from_euler("y", 90 + nose_down, degrees=True).as_matrix()
            return P

        model.fk = lambda q: pose(q)
        held = scope["Held"](model, 10.0)
        assert held.clearance(pose(10.0), [(glass, "microwave_glass")])[0] == pytest.approx(both[0], abs=1e-6)
        assert held.clearance(pose(4.0), [(glass, "microwave_glass")])[0] == pytest.approx(0.018, abs=0.002)
        held.close()
    finally:
        p.disconnect(cid)


def test_shorter_stand_off_moves_only_the_pre_insert_pose(oven):
    scope = production(
        ["heading_pose", "INSERT_OUT", "BOX_SIDE"],
        {
            "np": np,
            "Rotation": Rotation,
            "container_reach": lambda R: 0.102,
            "microwave_detection": SimpleNamespace(RECESS=RECESS),
        },
    )
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 100, degrees=True).as_matrix()
    model = SimpleNamespace(fk=lambda q: T)
    usual = scope["heading_pose"](model, None, oven, 0.0, 0.09, 0.02)
    short = scope["heading_pose"](model, None, oven, 0.0, 0.09, 0.02, -0.06)
    np.testing.assert_allclose(short["target"], usual["target"])
    np.testing.assert_allclose(short["quat"], usual["quat"])
    np.testing.assert_allclose(short["pre"] - usual["pre"], [0.09, 0, 0], atol=1e-9)
    assert usual["insert_m"] - short["insert_m"] == pytest.approx(0.09)


def test_swept_door_adds_copies_out_of_the_oven_for_the_planner_only(oven, door):
    box = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=door)
    assert world.swept_door(oven, box, 0.0) == []
    copies = world.swept_door(oven, box, 0.28)
    assert [c["name"] for c in copies] == [f"microwave_open_door_swept_{i}" for i in (1, 2, 3, 4)]
    for i, copy in enumerate(copies, start=1):
        np.testing.assert_allclose(np.subtract(copy["position"], box["position"]), [-0.07 * i, 0, 0], atol=1e-9)
        assert copy["dims"] == box["dims"] and copy["rpy_deg"] == box["rpy_deg"]
    assert box["name"] == "microwave_open_door"  # the door itself is untouched


def test_node_builds_the_same_hollow_cavity_for_both_checkers(oven, door, tmp_path):
    import json

    node_file = PACKAGE / "microwave_place_node.py"
    capability = next(n for n in ast.parse(node_file.read_text()).body if getattr(n, "name", None) == "Capability")
    method = next(n for n in capability.body if getattr(n, "name", None) == "_cavity_obstacles")

    class Refused(Exception):
        pass

    record = tmp_path / "door.json"
    record.write_text(json.dumps(door))
    scope = {
        "collision_world": world,
        "microwave_detection": SimpleNamespace(OPENING=OPENING, DEPTH=DEPTH, RECESS=RECESS, FLOOR=FLOOR),
        "door_common": SimpleNamespace(DOOR_FILE=record),
        "place_motion": SimpleNamespace(Refused=Refused, cm=lambda d: round(float(d) * 100, 1)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(node_file), "exec"), scope)
    cfg = dict(
        microwave_panel_width_m=0.127,
        microwave_border_m=0.0254,
        microwave_wall_m=WALL,
        door_open_deg=90.0,
        door_sweep_m=0.14,
    )
    node = SimpleNamespace(cfg=cfg)
    checked, planner, info = scope["_cavity_obstacles"](node, oven)
    assert [b["name"] for b in checked] == [
        "microwave_control_panel",
        "microwave_left_wall",
        "microwave_top",
        "microwave_bottom",
        "microwave_glass",
        "microwave_back",
        "microwave_open_door",
    ]
    assert planner == checked
    assert not any(inside(box, [0.15, 0.0, 0.10]) for box in planner)
    assert info["door_width_cm"] == pytest.approx(39.3) and info["door_open_deg"] == 90.0  # world.DOOR
    record.write_text("{}")  # a broken door.json, or none: the cavity place reads no door.json
    assert scope["_cavity_obstacles"](node, oven)[2]["door_width_cm"] == pytest.approx(39.3)
    record.unlink()
    assert scope["_cavity_obstacles"](node, oven)[2]["door_width_cm"] == pytest.approx(39.3)


def lowering(release_above, stops_at=None):
    """place_motion.lower on a one-joint arm whose joint is its tool height: the line down from 0.30 to the release
    at 0.279 over glass at 0.21 (base 5.9 cm under the tool, 1 cm over the glass), no contact stop. `stops_at`: where
    the arm ends instead of the line's end. Returns (the hold's joints, the log)."""

    class Refused(Exception):
        pass

    def fk(q, link=None):
        T = np.eye(4)
        T[2, 3] = float(np.ravel(q)[0])
        return T

    arm = SimpleNamespace(q=np.array([0.30]), last_error="")
    arm.raw_joints = lambda: arm.q
    arm.ee_state = lambda: SimpleNamespace(position=[0.0, 0.0, float(arm.q[0])], linear=[0.0, 0.0, 0.0])

    def move_joints(line, **kwargs):
        arm.q = np.array([line[-1][0] if stops_at is None else stops_at])
        return True

    arm.monitor_stopped = False

    def execute(names, points, **kwargs):
        samples = list(points)
        move_joints([point[1] for point in samples])
        return SimpleNamespace(error_code=0, error_string="")

    arm.execute_joint_trajectory = execute
    scope = dict(
        np=np,
        __name__="builtins",
        time=SimpleNamespace(monotonic=lambda: 0.0),
        Refused=Refused,
        SUCCESSFUL=0,
        SETTLE_WAIT_S=1.0,
        SETTLE_STILL_S=0.2,
        STILL_AFTER_S=1.0,
        _unwrap_from=lambda q, qs: np.asarray(qs, dtype=float),
        hold_goal=lambda arm, q, gains, hold_s=0.5: SimpleNamespace(error_code=0, error_string=""),
        check_actual=lambda *args, **kwargs: None,
        shared_planner=SimpleNamespace(
            straight_plan=lambda *args: SimpleNamespace(
                t=[0.0, 1.0], q=np.array([[0.30], [0.279]]), qd=np.zeros((2, 1))
            )
        ),
        sys=SimpleNamespace(modules={"builtins": None}),
        JOINTS=["joint"],
        IMPEDANCE=1,
        LATEST_WINS=1,
        START_TOL_DEG=1.0,
        wrap_deg=lambda q: np.degrees(q),
        wait_still=lambda *args, **kwargs: True,
        exit_impedance=lambda arm, log: None,
        descent_speed_scale=lambda meet, speed, cart: 1.0,
        rammp_arm=SimpleNamespace(CART_SPEED=0.16, joint_trajectory=lambda q, line, lengths, scale: ([0.0, 1.0],)),
        VzContact=lambda stop: SimpleNamespace(update=lambda vz: False),
        contact_gate=lambda *args: True,
        compliant=lambda gains: gains,
        hold_point=lambda line, line_z, z: None,
    )
    production(["lower"], scope)
    zs = np.arange(0.30, 0.279 - 1e-9, -0.002)
    cfg = dict(gains=dict(kq=[80.0]), settle_s=0.2, table_z=0.21, bowl_depth=0.059, lower_speed=0.12, vz_stop=-0.01)
    cfg.update(hold_press=0.003, early_stop=0.03, release_above_m=release_above)
    log = []
    rec = SimpleNamespace(phase="", poll=lambda arm: (arm.ee_state(), True))
    model = SimpleNamespace(fk=fk)
    return scope, lambda: scope["lower"](arm, model, (zs, zs.reshape(-1, 1)), cfg, rec, log.append), log


def test_lowering_lets_go_at_the_release_height_without_a_contact():
    _, lower, log = lowering(0.01)
    hold = lower()
    assert hold[0] == pytest.approx(0.28, abs=0.0021)
    assert any("release height" in line for line in log)


def test_lowering_without_a_release_height_still_needs_the_contact():
    scope, lower, _ = lowering(-1.0)
    with pytest.raises(scope["Refused"], match="without stopping on anything"):
        lower()


def test_lowering_stopped_at_its_start_lets_go_there():
    """A sagging container is on the glass where the line down starts: the stop there is the place."""
    _, lower, log = lowering(0.01, stops_at=0.2995)
    lower()
    assert any("holding at tool z=0.299" in line or "holding at tool z=0.300" in line for line in log)


def test_lowering_held_up_above_its_line_does_not_let_go():
    scope, lower, _ = lowering(0.01, stops_at=0.32)
    with pytest.raises(scope["Refused"], match="NOT letting go"):
        lower()


def test_carrying_candidate_raises_into_payload_band_and_pushes_hollow_compensated_world(oven, door, monkeypatch):
    """The actual node candidate hook uses the loaded base height and PR 146 padding/sphere correction."""
    import sys

    node_file = PACKAGE / "microwave_place_node.py"
    capability = next(n for n in ast.parse(node_file.read_text()).body if getattr(n, "name", None) == "Capability")
    method = next(n for n in capability.body if getattr(n, "name", None) == "_cavity_candidate")
    motion = SimpleNamespace(
        __name__="candidate_motion_test",
        GRIPPER_FULL_RAD=0.8,
        Refused=ValueError,
        StageFailed=lambda stage, message: ValueError(f"{stage}: {message}"),
        nose_down_deg=payload.nose_down_deg,
        **{
            name: production(
                [
                    "CARRY_SIDE",
                    "CARRY_FRONT",
                    "carry_keepout",
                    "CARRY_DOOR_SIDE",
                    "CARRY_DOOR_END",
                    "carry_door_keepout",
                ],
                {"np": np},
            )[name]
            for name in ("carry_keepout", "carry_door_keepout")
        },
    )
    monkeypatch.setitem(sys.modules, motion.__name__, motion)
    monkeypatch.setattr(world, "planner_settings", lambda path: (0.02, Path("robot.yaml"), set()))
    monkeypatch.setattr(world, "robot_spheres", lambda path: {})
    monkeypatch.setattr(world, "read_door", lambda path: pytest.fail(f"the cavity place read {path}"))
    seen = []
    monkeypatch.setattr(world, "hand_extent", lambda *args: (0.04, 0.03, 0.06, 0.05))
    monkeypatch.setattr(world, "install_obstacles", lambda arm, boxes: seen.append(boxes))
    scope = dict(
        np=np,
        collision_world=world,
        place_motion=motion,
        microwave_detection=SimpleNamespace(OPENING=OPENING, DEPTH=DEPTH, RECESS=RECESS, FLOOR=FLOOR),
        door_common=SimpleNamespace(DOOR_FILE="door.json"),
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(node_file), "exec"), scope)

    def fk(q):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("y", 100, degrees=True).as_matrix()
        T[:3, 3] = q[:3]
        return T

    model = SimpleNamespace(fk=fk, ik=lambda pos, quat, seed: np.r_[pos, np.zeros(4)])
    held = SimpleNamespace(extent=lambda T: (0.09, 0.045))
    cfg = dict(
        planner_config="planner.yaml",
        microwave_panel_width_m=0.127,
        microwave_border_m=0.0254,
        microwave_wall_m=WALL,
        door_open_deg=90.0,
        clear_min=0.01,
        checkpoint=lambda: None,
    )
    info = {}
    hook = scope["_cavity_candidate"](SimpleNamespace(arm=None), model, oven, held, cfg, info, lambda text: None)
    cand = dict(
        target=np.array([0.1, 0, oven.floor_z + 0.09]),
        quat=Rotation.from_euler("y", 100, degrees=True).as_quat(),
        heading=np.array([1, 0, 0]),
        insert_m=0.25,
    )
    result = hook(cand, np.zeros(7))
    assert result["target"][2] == pytest.approx(oven.floor_z + 0.10)
    assert cand["target"][2] == pytest.approx(oven.floor_z + 0.09)
    assert info["pitch_deg"] == pytest.approx(10.0)
    assert info["sphere_compensation_m"] == pytest.approx([0.018, 0.018])
    assert len(seen[-1]) == 11
    assert {box["name"] for box in seen[-1]} == {
        f"microwave_place_{name}"
        for name in [
            "microwave_control_panel",
            "microwave_left_wall",
            "microwave_top",
            "microwave_bottom",
            "microwave_glass",
            "microwave_back",
            "carry_over_top",
            "carry_right",
            "carry_left",
            "carry_door",
            "microwave_open_door",
        ]
    }
    assert not any(inside(box, [0.15, 0, 0.10]) for box in seen[-1])


def test_cavity_boxes_stay_solid_for_a_closed_hands_compensation(oven):
    """A carrying hand is closed: cuRobo's open-finger spheres overreach it by ~5-6 cm (twin, 2026-12-10: 0.049 down,
    0.061 up). The floor and ceiling move by that much and every slab keeps the thickness pre-shrinking needs."""
    boxes = {b["name"]: b for b in world.cavity_boxes(oven, OPENING, DEPTH, RECESS, FLOOR, OUTER, WALL, 0.049, 0.061)}
    top_of = lambda b: b["position"][2] + b["dims"][2] / 2  # noqa: E731
    bottom_of = lambda b: b["position"][2] - b["dims"][2] / 2  # noqa: E731
    assert top_of(boxes["microwave_glass"]) == pytest.approx(FLOOR - 0.049)
    assert top_of(boxes["microwave_bottom"]) == pytest.approx(-0.049)
    assert bottom_of(boxes["microwave_top"]) == pytest.approx(OPENING[1] + 0.061)
    assert min(min(b["dims"]) for b in boxes.values()) >= world.THICK - 1e-9
    compensated = world.pre_shrink(list(boxes.values()), 0.02)
    assert all(min(b["dims"]) > 0 for b in compensated)
    with pytest.raises(world.InvalidGeometry):
        world.cavity_boxes(oven, OPENING, DEPTH, RECESS, FLOOR, OUTER, WALL, 0.09, 0.0)


def test_carry_keepout_leaves_the_opening_and_the_pre_insert_pose_free(oven):
    """The transit-only boxes cover the microwave's outside (over the top, beside the side walls), never the opening's
    face, the cavity or the pre-insert pose (the tool ~22 cm in front, the container 3 cm outside the front)."""
    keepout = production(["CARRY_SIDE", "CARRY_FRONT", "carry_keepout"], {"np": np})
    boxes = keepout["carry_keepout"](oven, OUTER, RECESS, DEPTH + WALL, (0.086, 0.045), 0.01)
    a0, a1, z0, z1 = OUTER
    free = [
        [-0.22, 0.0, 0.09],  # the pre-insert tool, in front of the opening's centre
        [-0.22, 0.09, 0.09],  # ... side-shifted 9 cm
        [0.15, 0.0, 0.09],  # in the cavity
        [-RECESS - 0.01, 0.0, z1 - 0.01],  # just in front of the face above the opening
    ]
    blocked = [
        [0.15, 0.0, z1 + 0.05],  # 5 cm over the top: the container would hang into it
        [0.15, a0 - 0.05, 0.1],  # beside the control panel
        [0.15, a1 + 0.05, 0.1],  # beside the left wall
        [-RECESS - 0.10, a0 - 0.05, 0.1],  # in front of the panel's side
    ]
    assert not any(inside(b, p) for b in boxes for p in free)
    assert all(any(inside(b, p) for b in boxes) for p in blocked)
    assert all(min(b["dims"]) > 2 * 0.02 for b in boxes)  # pre-shrinking leaves them solid


def test_carry_door_keepout_grows_the_door_toward_the_chair_and_round_the_container(oven, door):
    """The open door's transit keep-out: thicker by the container's half-width past the hand's, longer at the free edge
    (toward the chair, where cuRobo swung the container into it in the twin), taller by the container's hang."""
    scope = production(["CARRY_DOOR_SIDE", "CARRY_DOOR_END", "carry_door_keepout"], {"np": np})
    outer = world.fixed_outer_bounds(OPENING, 0.127, 0.0254, WALL)
    box = world.door_box(oven, 90.0, OPENING, outer, RECESS, door=door)
    grown = scope["carry_door_keepout"](box, oven, (0.086, 0.045), 0.01)
    assert grown["name"] == "carry_door"

    def corners(b):
        a = np.radians(b["rpy_deg"][2])
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        h = np.asarray(b["dims"]) / 2
        return [np.asarray(b["position"]) + R @ (h * s) for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)]

    old, new = np.array(corners(box)), np.array(corners(grown))
    assert new[:, 0].min() == pytest.approx(old[:, 0].min() - scope["CARRY_DOOR_END"])  # toward the chair
    assert new[:, 0].max() == pytest.approx(old[:, 0].max())  # not into the microwave
    assert new[:, 1].min() == pytest.approx(old[:, 1].min() - scope["CARRY_DOOR_SIDE"])
    assert new[:, 2].max() == pytest.approx(old[:, 2].max() + 0.096)
    assert new[:, 2].min() == pytest.approx(old[:, 2].min() - 0.055)
    assert not inside(grown, [-0.22, 0.0, 0.09])  # the pre-insert tool on the opening's centre line


def test_the_release_tilt_backs_off_until_the_camera_clears():
    """plan_place_in keeps the largest of RELEASE_TILTS_DEG whose tilt and back-out pass the true-size check (the tilt
    raises the gripper's back and its wrist camera toward the front face over the opening), and refuses when none
    does."""

    class Refused(Exception):
        pass

    checked = []

    def check_route(model, checker, held, legs, clear_min, checkpoint):
        names = [leg[0] for leg in legs]
        checked.append(names)
        if "tilt" in names and legs[0][1][0] > limit[0]:
            raise Refused(f"tilt clearance 0.1 cm < 1.0 (wrist camera vs microwave_top) at {legs[0][1][0]} deg")
        return {name: [0.02, ""] for name in names}

    scope = production(["RELEASE_TILT_DEG", "RELEASE_TILTS_DEG", "plan_place_in"], {"np": np})
    scope.update(
        Refused=Refused,
        StageFailed=lambda stage, message: Refused(message),
        _stage=lambda stage, fn, *args, **kw: fn(*args, **kw),
        check_line=lambda *args: None,
        cavity_line=lambda model, q, target, cfg, phase, carrying, direction: ["in"],
        check_path=lambda *args: ({}, 0.5),
        check_tilt=lambda *args: 0.5,
        end_pose_error=lambda *args: (0.0, 0.0),
        END_TOL=0.01,
        END_TOL_DEG=2.0,
        plan_down=lambda *args: ((np.array([0.1, 0.05]), ["d0", "d1"]), [], None),
        contact_index=lambda descent, floor_z, below: 1,
        BOX_BELOW=0.05,
        CONTAINER_BELOW=0.059,
        plan_tilt=lambda model, q, deg: [deg],
        plan_level_back_out=lambda model, q, pre: ["back"],
        check_route=check_route,
        RELEASE_OPEN=0.5,
        GRIPPER_FULL_RAD=0.8,
        TRANSIT_STEP_DEG=1.0,
        LINE_STEP_DEG=0.5,
    )
    model = SimpleNamespace(fk=lambda q: np.eye(4))
    cand = dict(pre=np.zeros(3), target=np.ones(3), heading=np.array([1.0, 0, 0]))
    cfg = dict(clear_min=0.01, tilt_max_deg=2.0)

    def plan():
        return scope["plan_place_in"](model, None, None, cand, [np.zeros(7)], 0.0, cfg, None, object(), [np.zeros(7)])

    limit = [6.0]
    res = plan()
    assert res["release_tilt_deg"] == 5.0
    assert checked[0] == ["side shift", "transit", "line in", "descent"]
    assert [c for c in checked if "tilt" in c] == [["tilt", "back-out"]] * 3  # 10, 7, then 5 passed
    limit[0] = 20.0
    assert plan()["release_tilt_deg"] == scope["RELEASE_TILT_DEG"]
    limit[0] = 1.0
    with pytest.raises(Refused, match="wrist camera"):
        plan()


def test_the_release_tilt_on_the_arm_backs_off_from_the_actual_joints():
    """At the release, actual_release_tilt re-checks the planned tilt and its back-out from the arm's actual joints and
    falls back to the next smaller of RELEASE_TILTS_DEG (never a larger one), refusing when none clears."""

    class Refused(Exception):
        pass

    calls = []

    def check_actual(cfg, phase, qs, carrying, fingers, on_floor):
        calls.append((phase, qs[0]))
        if phase == "tilt" and qs[0] > limit[0]:
            raise Refused(f"wrist camera at {qs[0]} deg")

    scope = production(["RELEASE_TILT_DEG", "RELEASE_TILTS_DEG", "actual_release_tilt"], {"np": np})
    scope.update(
        Refused=Refused,
        check_actual=check_actual,
        plan_tilt=lambda model, q, deg: [deg],
        plan_level_back_out=lambda model, q, pre: [q],
    )
    cfg = dict(release_tilt_deg=7.0, release_fingers=0.4)
    log = []
    limit = [6.0]
    deg, tilt = scope["actual_release_tilt"](None, np.zeros(7), np.zeros(3), cfg, log.append)
    assert (deg, tilt) == (5.0, [5.0])
    assert [c for c in calls if c[0] == "tilt"] == [("tilt", 7.0), ("tilt", 5.0)]  # never 10, the unplanned larger
    assert calls[-1] == ("back-out", 5.0)
    limit[0] = 20.0
    calls.clear()
    assert scope["actual_release_tilt"](None, np.zeros(7), np.zeros(3), cfg, log.append)[0] == 7.0
    limit[0] = 1.0
    with pytest.raises(Refused, match="STOPPED, gripper open"):
        scope["actual_release_tilt"](None, np.zeros(7), np.zeros(3), cfg, log.append)


def test_the_cavity_door_is_this_microwaves_without_door_json(oven):
    """The cavity place's door box needs no door.json: DOOR's size (the opener's measurement in every recorded
    door.json of this microwave) gives the same box as such a file, placed by the live fit."""
    recorded = dict(
        closed_normal=[0.9, -0.3, 0.0],
        hinge=[0.4, 0.3, 0.9],
        closed_grasp_pos=[0.0, 0.0, 0.8],
        door_z=[0.7, 0.954],
    )
    n = np.array(recorded["closed_normal"]) / np.linalg.norm(recorded["closed_normal"])
    face = np.array(recorded["closed_grasp_pos"]) - 0.067 * n
    along = np.array(recorded["hinge"]) - face
    along -= n * (along @ n)
    along[2] = 0.0  # the opener's hinge and handle at one height
    recorded["hinge"] = (face + along / np.linalg.norm(along) * world.DOOR_SPAN_M).tolist()
    box = world.door_box(oven, 90, OPENING, OUTER, RECESS)
    same = world.door_box(oven, 90, OPENING, OUTER, RECESS, door=recorded)
    for key in ("position", "dims", "rpy_deg"):
        assert box[key] == pytest.approx(same[key], abs=1e-9)
    assert box["dims"][1] == pytest.approx(world.DOOR_SPAN_M + 0.06)
    assert box["dims"][2] == pytest.approx(world.DOOR_HEIGHT_M + 0.04)
