"""The place's microwave at true size: the hollow cavity and the open door from the fit, the held container, and
which boxes each leg of the route is held to. No ROS; the container's test needs PyBullet."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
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
    box = world.door_box(oven, door, 90, OPENING, [-0.28, 0.21, -0.04, 0.25], RECESS)
    assert box["dims"] == pytest.approx([0.04, 0.40, 0.31])
    assert box["position"][0] == pytest.approx(-0.2286)
    assert box["position"][1] == pytest.approx(0.1724)
    assert inside(box, [-0.2, 0.1724, 0.1])
    assert not inside(box, [0.2, 0.15, 0.1])  # never swing the slab into the oven


def test_the_door_reaches_door_past_handle_beyond_its_handle(oven, door):
    # the node passes door_past_handle_m as door.json's door_past_handle: 0.02 (the hand-guided place of 2026-12-08)
    # instead of door_box's own 0.06 makes the open door 4 cm shorter, its hinge end where it was
    long = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
    short = world.door_box(oven, {**door, "door_past_handle": 0.02}, 90, OPENING, OUTER, RECESS)
    assert long["dims"][1] - short["dims"][1] == pytest.approx(0.04)
    hinge_end = lambda b: (np.array(b["position"]) - oven.b0) @ oven.n + b["dims"][1] / 2  # noqa: E731
    assert hinge_end(short) == pytest.approx(hinge_end(long))


def test_open_door_right_surface_is_cavity_left_edge(oven, door):
    box = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
    yaw = np.radians(box["rpy_deg"][2])
    normal = np.array([np.cos(yaw), np.sin(yaw), 0])
    along = np.array([-np.sin(yaw), np.cos(yaw), 0])
    half_across = abs(normal @ oven.w) * box["dims"][0] / 2 + abs(along @ oven.w) * box["dims"][1] / 2
    minimum_a = float((np.array(box["position"]) - oven.b0) @ oven.w) - half_across
    assert minimum_a == pytest.approx(0.3048 / 2)
    assert not inside(box, [-0.2, 0.15, 0.1])  # immediately inside the cavity's left edge


def test_door_follows_the_fit_not_the_saved_pose_or_angle(oven, door):
    expected = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
    moved = dict(door, door_open_deg=0.0)  # as the robot's door.json of 2026-12-06: stale, 17 cm off
    for key in ("hinge", "closed_grasp_pos"):
        moved[key] = (np.asarray(door[key]) + [0.3, -0.17, 0.05]).tolist()
    assert world.door_box(oven, moved, 90, OPENING, OUTER, RECESS) == expected
    del moved["door_open_deg"]
    assert world.door_box(oven, moved, 90, OPENING, OUTER, RECESS) == expected


def test_door_rotates_and_translates_with_the_microwave(oven, door):
    first = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = np.array([0.7, -0.3, 0.2])
    oven.n, oven.w, oven.b0 = R @ oven.n, R @ oven.w, R @ oven.b0 + shift
    second = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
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
        world.door_box(oven, door, 90, OPENING, OUTER, RECESS)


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

    scope = production(
        ["check_route", "FLOOR", "ROUTE_STEP_DEG"],
        {"finger_clearance": finger_clearance, "dense": lambda qs, step: qs, "StageFailed": StageFailed},
    )
    names = ["microwave_top", "microwave_bottom", "microwave_glass", "microwave_open_door"]
    checker = SimpleNamespace(bodies=[(i, name) for i, name in enumerate(names)])
    model = SimpleNamespace(rb=None, fk=lambda q: q)
    legs = [("transit", ["out"], True, True, False), ("descent", ["down"], True, True, True)]
    worst = scope["check_route"](model, checker, Held(), legs, 0.01)
    assert worst == {"transit": [0.05, "link vs box"], "descent": [0.05, "link vs box"]}
    hard = ("microwave_top", "microwave_open_door")
    assert seen == [
        ("arm", "out", tuple(names), True),
        ("held", "out", ("microwave_top", "microwave_bottom", "microwave_open_door"), ("microwave_glass",)),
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
        scope = production(
            [
                "Held",
                "nose_down_deg",
                "CONTAINER_BELOW",
                "CONTAINER_PARTS",
                "SAG_DEG",
                "SAG_PIVOT",
                "CONTAINER_RADIUS",
                "UP",
            ],
            {
                "np": np,
                "Rotation": Rotation,
                "CONTAINER_REACH": 0.102,
                "sim": SimpleNamespace(CLEARANCE_QUERY_M=0.3),
                "_world_pose": lambda model, pos, quat: (list(pos), list(quat)),
            },
        )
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
    box = world.door_box(oven, door, 90, OPENING, OUTER, RECESS)
    assert world.swept_door(oven, box, 0.0) == []
    copies = world.swept_door(oven, box, 0.28)
    assert [c["name"] for c in copies] == [f"microwave_open_door_swept_{i}" for i in (1, 2, 3, 4)]
    for i, copy in enumerate(copies, start=1):
        np.testing.assert_allclose(np.subtract(copy["position"], box["position"]), [-0.07 * i, 0, 0], atol=1e-9)
        assert copy["dims"] == box["dims"] and copy["rpy_deg"] == box["rpy_deg"]
    assert box["name"] == "microwave_open_door"  # the door itself is untouched


def test_node_builds_true_size_boxes_for_the_check_and_body_plus_door_for_the_planner(oven, door, tmp_path):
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
        door_past_handle_m=0.06,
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
    assert [b["name"] for b in planner] == [
        "microwave",
        "microwave_open_door",
        "microwave_open_door_swept_1",
        "microwave_open_door_swept_2",
    ]
    assert info["door_width_cm"] == pytest.approx(40.0) and info["door_open_deg"] == 90.0
    cfg["door_past_handle_m"] = 0.02  # the default: the door 4 cm shorter
    assert scope["_cavity_obstacles"](node, oven)[2]["door_width_cm"] == pytest.approx(36.0)
    record.write_text("{}")
    with pytest.raises(Refused, match="can't build the microwave's collision model"):
        scope["_cavity_obstacles"](node, oven)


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

    arm.move_joints = move_joints
    scope = dict(
        np=np,
        time=SimpleNamespace(monotonic=lambda: 0.0),
        Refused=Refused,
        SUCCESSFUL=0,
        SETTLE_WAIT_S=1.0,
        SETTLE_STILL_S=0.2,
        STILL_AFTER_S=1.0,
        _unwrap_from=lambda q, qs: np.asarray(qs, dtype=float),
        hold_goal=lambda arm, q, gains, hold_s=0.5: SimpleNamespace(error_code=0, error_string=""),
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


def test_fit_moved_says_how_far_the_opening_moved_and_turned():
    fit_moved = production(["fit_moved"], {"np": np})["fit_moved"]
    a = dict(point=[1.0, 0.0, 0.25], insertion_axis=[1.0, 0.0, 0.0])
    yaw = np.radians(3.0)
    b = dict(point=[1.0, 0.012, 0.25], insertion_axis=[np.cos(yaw), np.sin(yaw), 0.0])
    d, turn = fit_moved(a, b)
    assert d == pytest.approx(0.012) and turn == pytest.approx(3.0)
    assert fit_moved(a, a) == pytest.approx((0.0, 0.0))


def test_the_search_gives_up_after_its_budget_without_planning_more():
    class Refused(Exception):
        pass

    class StageFailed(Exception):
        def __init__(self, stage, reason):
            super().__init__(reason)
            self.stage, self.reason = stage, reason

    clock = iter([0.0, 0.0, 5.0, 200.0, 400.0])
    calls = []

    def plan_side_shift(*args):
        calls.append(args)
        raise StageFailed("side shift", "too close")

    scope = dict(
        np=np,
        Refused=Refused,
        StageFailed=StageFailed,
        INSERT_OUT=0.03,
        cm=lambda d: round(d * 100, 1),
        plan_side_shift=plan_side_shift,
        time=SimpleNamespace(monotonic=lambda: next(clock)),
    )
    search = production(["search_place"], scope)["search_place"]
    cfg = dict(insert_out_m=[0.03], side_shifts_cm=[3.0, -3.0, 6.0], heading_offsets_deg=[0.0], search_budget_s=120.0)
    with pytest.raises(Refused, match="120 s search budget"):
        search(None, None, None, None, None, cfg, lambda text: None)
    assert len(calls) == 2  # tried at 0 and 5 s; the third at 200 s is past the budget, so never planned
