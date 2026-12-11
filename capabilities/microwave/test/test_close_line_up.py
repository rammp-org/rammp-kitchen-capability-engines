"""The close's floor box for each hand (close_line_up.py) off the robot: the goal for this hand's placement from the
door file and the chair's pose at the grasp, the door file moved by the drive since, and the node's wiring. The floor
box's own tests are test_microwave_floor_box.py; the parts here that need ramms_ui_tools are skipped without it (the
image has it)."""

import json
import math

import numpy as np
import pytest

from microwave import close_line_up as C
from microwave.placement import chair_in_microwave

try:
    from ramms_ui_tools.parking import PARKED, SETTLING, Pose2D

    from microwave import floor_box as F
    from microwave import line_up as L
except ImportError:  # no ramms_ui_tools
    F = None
needs_ui = pytest.mark.skipif(F is None, reason="ramms_ui_tools not installed")

# 12-10 05:01's door file, as the open wrote it (data/mw_close_level/door_1210b.json): the close that shut it
DOOR = {
    "closed_normal": [-0.9995, 0.0319, 0.0],
    "closed_handle": [0.728, -0.1707, 0.3383],
    "closed_grasp_pos": [0.7119, -0.1702, 0.3561],
    "door_z": [0.2835, 0.46],
    "hinge": [0.7633, 0.1393, 0.3364],
    "hinge_pivot": [0.7817, 0.1597, 0.3364],
    "door_mid": [0.7763, 0.0098, 0.3718],
    "door_open_deg": 99.63,
    "open_sign": -1.0,
    "chair_in_odom": [1.0, -2.0, 0.7],  # base_link in odom when the open took the handle (floor_box.CHAIR_KEY)
}


def _chair(door):
    c = chair_in_microwave(door["closed_handle"], door["closed_normal"])
    return c["out_m"], c["right_m"], c["yaw_deg"]


def test_the_config_has_a_target_and_a_tolerance_for_each_hand():
    p = C.close_placement()
    for hand in ("empty", "holding"):
        c, t = p[hand]["chair_in_microwave"], p[hand]["tolerance"]
        assert 0.4 < c["out_m"] < 1.0 and -0.6 < c["right_m"] < 0.4 and abs(c["yaw_deg"]) < 20
        assert 0 < t["along_m"] <= 0.15 and 0 < t["across_m"] <= 0.15 and 0 < t["yaw_deg"] <= 15


def test_not_driving_leaves_the_door_file_as_it_is():
    moved = C.moved_door(DOOR, np.eye(4))
    for k in C.POINT_KEYS + C.VECTOR_KEYS:
        if k in DOOR:
            assert moved[k] == pytest.approx(DOOR[k], abs=1e-5)


def test_the_door_moves_against_the_drive():
    """The chair drives 10 cm forward and turns 5 deg left: arm-frame points go back 10 cm and turn 5 deg right."""
    a = math.radians(5.0)
    after_in_before = C._T(0.10, 0.0, a)  # the arm base after, in the arm base's frame before
    moved = C.moved_door(DOOR, np.linalg.inv(after_in_before))
    h0, h1 = np.asarray(DOOR["closed_handle"]), np.asarray(moved["closed_handle"])
    back = np.array([[math.cos(-a), -math.sin(-a)], [math.sin(-a), math.cos(-a)]]) @ (h0[:2] - [0.10, 0.0])
    assert h1[:2] == pytest.approx(back, abs=1e-5)
    assert h1[2] == DOOR["closed_handle"][2]  # heights unchanged
    assert moved["door_z"] == DOOR["door_z"] and moved["door_open_deg"] == DOOR["door_open_deg"]
    n1 = np.asarray(moved["closed_normal"])
    assert math.degrees(math.atan2(n1[1], n1[0]) - math.atan2(DOOR["closed_normal"][1], DOOR["closed_normal"][0])) == (
        pytest.approx(-5.0, abs=1e-3)
    )
    # the door's shape: every point keeps its place on the door
    for k in ("hinge", "hinge_pivot", "door_mid", "closed_grasp_pos"):
        d0 = np.linalg.norm(np.subtract(DOOR[k][:2], DOOR["closed_handle"][:2]))
        d1 = np.linalg.norm(np.subtract(moved[k][:2], moved["closed_handle"][:2]))
        assert d1 == pytest.approx(d0, abs=1e-5)


@pytest.mark.parametrize("hand", ["empty", "holding"])
def test_to_target_puts_the_door_where_the_placement_says(hand):
    goal = C.close_placement()[hand]["chair_in_microwave"]
    there = C.moved_door(DOOR, C.to_target(DOOR, goal))
    assert _chair(there) == pytest.approx((goal["out_m"], goal["right_m"], goal["yaw_deg"]), abs=1e-3)


def test_the_words_name_both_placements():
    text = C.offset_words(DOOR, True)
    assert "holding" in text and "target" in text


def _at(door, pose):
    return dict(door, chair_in_odom=list(pose))


T_BASE_ARM = None if F is None else L._T(*L.T_BASE_ARM_GEN15)


@needs_ui
@pytest.mark.parametrize("holding", [False, True])
@pytest.mark.parametrize("chair", [(0.0, 0.0, 0.0), (1.0, -2.0, 0.7)])
def test_driving_to_the_goal_brings_the_door_to_the_target(holding, chair):
    """The open took the handle with the chair at `chair` (odom); driven to this hand's goal, the door file moved by
    that drive (as the node moves it) puts the arm base at this hand's target placement."""
    door = _at(DOOR, chair)
    placement = C.close_placement()
    g = C.goal(door, holding, T_BASE_ARM, placement)
    moved, _ = C.after_drive(door, g.matrix(), T_BASE_ARM)
    want = placement[C.mode(holding)]["chair_in_microwave"]
    assert _chair(moved) == pytest.approx((want["out_m"], want["right_m"], want["yaw_deg"]), abs=2e-3)
    assert moved["chair_in_odom"] == pytest.approx([g.x, g.y, g.yaw], abs=1e-5)


@needs_ui
def test_the_hands_have_different_goals():
    a, b = (C.goal(DOOR, h, T_BASE_ARM) for h in (False, True))
    assert math.hypot(a.x - b.x, a.y - b.y) > 0.05


@needs_ui
def test_back_at_the_grasp_the_door_file_stays_and_a_second_close_moves_nothing():
    moved, M = C.after_drive(DOOR, Pose2D(*DOOR["chair_in_odom"]).matrix(), T_BASE_ARM)
    assert M == pytest.approx(np.eye(4), abs=1e-9)
    g = C.goal(DOOR, False, T_BASE_ARM)
    once, _ = C.after_drive(DOOR, g.matrix(), T_BASE_ARM)
    twice, M = C.after_drive(once, g.matrix(), T_BASE_ARM)
    assert M == pytest.approx(np.eye(4), abs=1e-4)
    for k in C.POINT_KEYS + C.VECTOR_KEYS:
        if k in DOOR:
            assert twice[k] == pytest.approx(once[k], abs=1e-4)


@needs_ui
@pytest.mark.parametrize("holding", [False, True])
def test_the_floor_box_parks_at_this_hands_goal(holding):
    """floor_box.close_target with this hand's goal: the door on the map where the open saw it, the box at the goal."""
    t = [0.0]
    placement = C.close_placement()
    g = C.goal(DOOR, holding, T_BASE_ARM, placement)
    target = F.close_target(DOOR, T_BASE_ARM, L.start_front().door_span()[1], C.tolerance(placement, holding), g)
    assert target.goal == g
    target.clock = lambda: t[0]
    for _ in range(20):
        t[0] += 0.1
        p = target.update(g)
    assert p.state in (SETTLING, PARKED)
    assert p.distance == pytest.approx(0.0, abs=0.01)
    grasp = Pose2D(*DOOR["chair_in_odom"])  # back where the open grasped: not this hand's goal
    assert target.update(grasp).distance > 0.03


def test_the_door_file_round_trips_through_json():
    moved = C.moved_door(DOOR, C._T(0.05, -0.02, 0.1))
    assert json.loads(json.dumps(moved)) == moved


def _node(tmp_path, monkeypatch, holding, drive, base_arm=lambda: T_BASE_ARM):
    """The node's _floor_box, _door_moved_with_chair and _move_door_file (loaded alone, as test_ui_flow loads the
    node) over a door file in `tmp_path`, odometry from `chair["pose"]`, base_link <- arm_mount from `base_arm()`
    (None: not in TF yet); floor_box.run replaced: `drive(target)` is where the person parks. Returns (engine,
    door_file, chair, ran, said, closed)."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    names = {"_floor_box", "_door_moved_with_chair", "_move_door_file", "_tf_within"}
    node = Path(__file__).resolve().parents[1] / "microwave" / "node.py"
    tree = ast.parse(node.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases, cls.body = [], [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]

    class EngineError(Exception):
        def __init__(self, code, message, recoverable=False):
            super().__init__(message)

    door_file = tmp_path / "door.json"
    door_file.write_text(json.dumps(DOOR))
    scope = {
        "__name__": "microwave.node",
        "__package__": "microwave",
        "json": json,
        "math": math,
        "time": __import__("time"),
        "np": np,
        "ODOM_WAIT_S": 0.5,
        "dc": SimpleNamespace(DOOR_FILE=door_file),
        "close_door": SimpleNamespace(holding_now=lambda setting, ws, state: (holding, "test")),
        "EngineError": EngineError,
        "Cancelled": type("Cancelled", (Exception,), {}),
    }
    checker = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_checker"]  # (its wait loops')
    exec(compile(ast.Module(body=[*checker, cls], type_ignores=[]), str(node), "exec"), scope)
    chair = {"pose": Pose2D(*DOOR["chair_in_odom"])}

    closed, live = [], {"open": False}

    def tf_fns(_buffer):
        def tf(target, source, stamp=None):
            assert live["open"], "TF read after its scope closed"
            return base_arm() if target == "base_link" else chair["pose"].matrix()

        return tf, lambda stamp=None: chair["pose"]

    ran = {}

    def run(engine, ctx, ui, buffer, cfg, tol, timeout_s, log, target, **words):
        ran.update(words, tol=tol, goal=target.goal)
        chair["pose"] = drive(target)  # the person drives there and presses Close the door
        return True

    monkeypatch.setattr(L, "tf_fns", tf_fns)
    monkeypatch.setattr(F, "run", run)
    said = []
    engine = scope["Capability"]()
    engine.cfg = {"line_up_timeout_s": 60.0, "line_up_along_m": 0.03, "line_up_across_m": 0.08, "line_up_yaw_deg": 6}
    engine.get_logger = lambda: SimpleNamespace(info=said.append)
    engine.world_state_snapshot = {}
    engine.arm = SimpleNamespace(get_state=lambda: {})
    engine._say = said.append
    engine._tf_fn = lambda buffer: tf_fns(buffer)[0]
    engine._floor_box_scope = lambda: SimpleNamespace(
        create_tf_buffer=lambda: live.update(open=True), close=lambda: (closed.append(1), live.update(open=False))
    )
    return engine, door_file, chair, ran, said, closed


def _press(engine):
    from types import SimpleNamespace

    ui, ctx = SimpleNamespace(hide_overlay=lambda: None, user_stopped=False), SimpleNamespace(checkpoint=lambda: None)
    engine._floor_box(ctx, ui, close=True, params={})
    engine._door_moved_with_chair(ctx)  # as execute does, right before the close plans


@needs_ui
@pytest.mark.parametrize("holding", [False, True])
def test_the_node_guides_this_hand_and_moves_the_door_file(tmp_path, monkeypatch, holding):
    """The floor box runs with this hand's goal and tolerance; the person drives to the goal and presses Close the
    door; the door file is rewritten by the drive since the grasp, which puts the arm base at this hand's target
    placement."""
    engine, door_file, _, ran, said, closed = _node(tmp_path, monkeypatch, holding, lambda target: target.goal)
    _press(engine)
    placement = C.close_placement()
    assert ran["button"] == F.BUTTON_CLOSE and ran["action"] == "close"
    assert ran["tol"] == C.tolerance(placement, holding)
    want = placement[C.mode(holding)]["chair_in_microwave"]
    moved = json.loads(door_file.read_text())
    goal = C.goal(DOOR, holding, T_BASE_ARM, placement)
    if C.drove(C.drive(DOOR, goal.matrix(), T_BASE_ARM)):
        assert _chair(moved) == pytest.approx((want["out_m"], want["right_m"], want["yaw_deg"]), abs=2e-3)
    else:  # this hand's goal is within odometry's wander of the grasp: the door file stays
        assert moved == DOOR
    assert any("drove" in s for s in said) and any(C.mode(holding) in s for s in said)
    assert closed  # the floor box's subscriptions are off before the close plans


@needs_ui
def test_the_box_waits_for_the_arm_mount_in_tf(tmp_path, monkeypatch):
    """The close's TF buffer is made just before the box: base_link <- arm_mount comes a few reads later. The goal and
    the door file's move use that transform, not gen_1_5's numbers (here a chair whose arm sits 44 cm further
    forward, as flatbot's config)."""
    flat = L._T(L.T_BASE_ARM_GEN15[0] + 0.44, *L.T_BASE_ARM_GEN15[1:])
    reads = []

    def late():
        reads.append(1)
        return flat if len(reads) > 3 else None

    engine, door_file, chair, ran, _, _ = _node(tmp_path, monkeypatch, False, lambda target: target.goal, late)
    _press(engine)
    goal = C.goal(DOOR, False, flat)
    assert (ran["goal"].x, ran["goal"].y, ran["goal"].yaw) == pytest.approx((goal.x, goal.y, goal.yaw))
    if C.drove(C.drive(DOOR, goal.matrix(), flat)):
        moved = json.loads(door_file.read_text())
        assert np.allclose(
            moved["closed_handle"], C.after_drive(DOOR, chair["pose"].matrix(), flat)[0]["closed_handle"]
        )


@needs_ui
def test_no_arm_mount_in_tf_means_no_box_and_the_door_file_kept(tmp_path, monkeypatch):
    """No base_link <- arm_mount within the wait: no box (never gen_1_5's numbers on an unknown chair), and the close
    refuses: the door file can't be moved by the drive without it."""
    engine, door_file, _, ran, said, closed = _node(
        tmp_path, monkeypatch, True, lambda target: target.goal, lambda: None
    )
    with pytest.raises(Exception, match="arm_mount"):  # nor is the door file moved: the close refuses
        _press(engine)
    assert not ran and json.loads(door_file.read_text()) == DOOR
    assert any("arm_mount" in s for s in said) and closed


def _wander(pose, dx, dy, dyaw_deg):
    return Pose2D(pose.x + dx, pose.y + dy, pose.yaw + math.radians(dyaw_deg))


@needs_ui
@pytest.mark.parametrize("wander", [(0.0, 0.0, 0.0), (0.02, -0.02, 4.5), (-0.03, 0.01, -4.0)])
def test_odometry_wander_with_the_chair_still_moves_nothing(tmp_path, monkeypatch, wander):
    """The person presses Close the door without driving; odometry wanders as it does with the chair still (12-10's
    bags: up to ~5 deg and 4 cm): the door file stays exactly as the open wrote it."""
    still = lambda _target: _wander(Pose2D(*DOOR["chair_in_odom"]), *wander)  # noqa: E731
    engine, door_file, _, ran, said, closed = _node(tmp_path, monkeypatch, True, still)
    _press(engine)
    assert ran and json.loads(door_file.read_text()) == DOOR
    assert any("wander" in s for s in said) and closed


@needs_ui
@pytest.mark.parametrize("holding", [False, True])
def test_a_real_drive_moves_the_door_file(tmp_path, monkeypatch, holding):
    """The chair drove 12 cm and turned 8 deg since the grasp: the door file moves with it."""
    drove = lambda _target: _wander(Pose2D(*DOOR["chair_in_odom"]), 0.12, 0.0, 8.0)  # noqa: E731
    engine, door_file, chair, _, said, _ = _node(tmp_path, monkeypatch, holding, drove)
    _press(engine)
    moved = json.loads(door_file.read_text())
    want = C.after_drive(DOOR, chair["pose"].matrix(), T_BASE_ARM)[0]
    assert np.allclose(moved["closed_handle"], want["closed_handle"], atol=1e-4)
    assert moved["closed_handle"] != DOOR["closed_handle"]
    assert any("moved with it" in s for s in said)


def test_odometry_wander_is_not_a_drive():
    """drove: within STILL_MOVE_M and STILL_YAW_DEG odometry's wander, past either the chair's drive."""
    assert not C.drove(C._T(0.02, -0.03, math.radians(4.9)))
    assert C.drove(C._T(0.05, 0.0, 0.0))
    assert C.drove(C._T(0.0, 0.0, math.radians(-5.5)))


def test_only_a_no_plan_refusal_brings_the_box():
    """plan_refused matches close_door's own no-plan refusals (read from its source), not a door too small or another
    refusal."""
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "microwave" / "close_door.py").read_text()
    refusals = re.findall(r'raise Refused\(\s*f?"([^"]*)"', src)
    no_plan = [r for r in refusals if r.startswith(C.NO_PLAN)]
    assert len(no_plan) == 2  # the search's own, and the door too small to push on
    assert C.plan_refused(no_plan[-1].replace("{worst}", "the hand would reach the door first (12x)"))
    assert not C.plan_refused(no_plan[0])  # "door too small": no drive changes that
    assert not C.plan_refused("need /tmp/door_common/door.json -- refusing.")
