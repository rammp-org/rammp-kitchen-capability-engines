"""The close's door from the orchestrator's world state (scene_door.py): odom3d's box with the door open, recorded on
the robot (data/mw_scene_door), against the door the same open measured with the wrist camera; the world-state reading
(freshness, the tapped instance, the median); and the close still plans on the door it builds, both hands."""

import math
from pathlib import Path

import numpy as np
import pytest

from microwave import scene_door as sd

# odom3d's microwave box 3 s after the push-open (arm_mount: centre, rotation), and the door that open measured
RECORDED = {
    "12-10 05:00": (
        [0.8944, -0.075, 0.3321],
        [[-0.13453, -0.99091, 0.0], [0.99091, -0.13453, 0.0], [0.0, 0.0, 1.0]],
        dict(handle=[0.728, -0.1707, 0.3383], normal=[-0.9995, 0.032], pivot=[0.7817, 0.1597]),
    ),
    "12-10 10:24": (
        [0.864, -0.111, 0.3339],
        [[0.98901, -0.14783, 0.0], [0.14783, 0.98901, 0.0], [0.0, 0.0, 1.0]],
        dict(handle=[0.6996, -0.2027, 0.332], normal=[-0.998, 0.065], pivot=[0.7651, 0.1361]),
    ),
    "12-09 21:53": (
        [0.8837, -0.0652, 0.3303],
        [[0.99411, -0.10841, 0.0], [0.10841, 0.99411, 0.0], [0.0, 0.0, 1.0]],
        dict(handle=[0.7192, -0.1404, 0.337], normal=[-1.0, 0.0055], pivot=[0.7828, 0.1622]),
    ),
}


@pytest.mark.parametrize("name", list(RECORDED))
def test_the_box_puts_the_door_where_the_open_measured_it(name):
    """Within 3 cm at the handle, 6 deg in heading and 1.5 cm in height (the calibration's leave-one-out worst: 3.0
    cm, 6.0 deg); the pivot within 6 cm (the open's own pivot varies by that much between opens)."""
    c, R, want = RECORDED[name]
    door = sd.door_from_box(c, R)
    h = np.asarray(door["closed_handle"])
    assert np.linalg.norm(h[:2] - want["handle"][:2]) < 0.03
    assert abs(h[2] - want["handle"][2]) < 0.015
    n, m = np.asarray(door["closed_normal"][:2]), np.asarray(want["normal"]) / np.linalg.norm(want["normal"])
    assert math.degrees(math.acos(np.clip(n @ m, -1.0, 1.0))) < 6.0
    assert np.linalg.norm(np.asarray(door["hinge_pivot"][:2]) - want["pivot"]) < 0.06
    assert door["door_open_deg"] == sd.OPEN_DEG
    assert door["door_z"][0] < h[2] < door["door_z"][1]


def test_the_front_is_the_side_facing_the_arm_whichever_axis_odom3d_gives():
    c, R, _ = RECORDED["12-10 05:00"]
    R = np.asarray(R)
    for turn in (0, 90, 180, 270):  # the same box, its axes named differently
        Rt = R @ sd.yaw_matrix(turn)
        assert sd.front(c, Rt) @ -np.asarray(c[:2]) > 0
        assert sd.door_from_box(c, Rt)["closed_handle"] == pytest.approx(sd.door_from_box(c, R)["closed_handle"])


def _world(*objects):
    return {"objects": {o["instance_id"]: o for o in objects}}


def _microwave(instance_id, c, yaw_deg, seen):
    from scipy.spatial.transform import Rotation

    q = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat()
    return dict(
        instance_id=instance_id,
        perception_class="microwave",
        last_pose=dict(x=c[0], y=c[1], z=c[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3]),
        last_seen=seen,
    )


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_collect_takes_the_median_of_fresh_distinct_poses():
    clock, k = _Clock(), [0]
    offsets = [0.0, 0.01, -0.01, 0.02, 0.0, 0.5]  # the last would be an outlier, but SAMPLES are taken first

    def get():
        i = min(k[0], len(offsets) - 1)
        k[0] += 1
        return _world(_microwave("microwave_7", (0.9 + offsets[i], -0.07, 0.33), -171.0, clock.t - 0.2))

    c, R, words = sd.collect(get, np.eye(4), "microwave_7", now=clock.now, sleep=clock.sleep)
    assert c[0] == pytest.approx(0.9, abs=0.011) and "5 pose(s)" in words
    assert math.degrees(math.atan2(R[1, 0], R[0, 0])) == pytest.approx(-171.0, abs=1e-6)


def test_stop_is_heard_while_the_world_state_is_sampled():
    """REVIEW_RULES C1: collect calls the action's checkpoint each round; a Cancelled from it propagates."""

    class Cancelled(Exception):
        pass

    clock, calls = _Clock(), []

    def checkpoint():
        calls.append(1)
        if len(calls) == 3:
            raise Cancelled()

    def get():
        return _world(_microwave("microwave_7", (0.9, -0.07, 0.33), -171.0, clock.t - 0.2))

    with pytest.raises(Cancelled):
        sd.collect(get, np.eye(4), "microwave_7", now=clock.now, sleep=clock.sleep, checkpoint=checkpoint)
    assert len(calls) == 3


def test_collect_refuses_a_stale_microwave():
    clock = _Clock()
    get = lambda: _world(_microwave("microwave_7", (0.9, -0.07, 0.33), 0.0, clock.t - 30.0))  # noqa: E731
    with pytest.raises(sd.NoMicrowave, match="last seen 30 s ago"):
        sd.collect(get, np.eye(4), "microwave_7", now=clock.now, sleep=clock.sleep)


def test_collect_refuses_without_an_orchestrator_or_a_microwave():
    clock = _Clock()
    with pytest.raises(sd.NoMicrowave, match="get_world_state"):
        sd.collect(lambda: None, np.eye(4), now=clock.now, sleep=clock.sleep)
    with pytest.raises(sd.NoMicrowave, match="no microwave"):
        sd.collect(lambda: {"objects": {}}, np.eye(4), now=clock.now, sleep=clock.sleep)


def test_the_tapped_microwave_first_else_the_one_seen_last():
    a = _microwave("microwave_1", (0.9, 0.0, 0.3), 0.0, 10.0)
    b = _microwave("microwave_2", (1.9, 0.0, 0.3), 0.0, 20.0)
    assert sd.record(_world(a, b), "microwave_1")[0] == "microwave_1"
    assert sd.record(_world(a, b), "fridge_3")[0] == "microwave_2"
    cup = dict(instance_id="cup_1", perception_class="cup", last_pose=a["last_pose"], last_seen=30.0)
    assert sd.record(_world(a, cup), "cup_1")[0] == "microwave_1"


def test_the_camera_pose_is_moved_into_arm_mount():
    clock = _Clock()
    T = np.eye(4)
    T[:3, 3] = (0.2, -0.6, 0.4)  # the scene camera's frame in arm_mount (a translation only, here)
    get = lambda: _world(_microwave("m", (0.7, 0.5, -0.07), 0.0, clock.t))  # noqa: E731
    c, _, _ = sd.collect(get, T, "m", now=clock.now, sleep=clock.sleep)
    assert c == pytest.approx([0.9, -0.1, 0.33])


URDF = Path("/fixtures/urdf/gen_1_5.urdf")  # rammp-arm-test's fixture


@pytest.mark.skipif(not URDF.exists(), reason="needs rammp-arm-test's URDF fixture")
@pytest.mark.parametrize("name", list(RECORDED))
@pytest.mark.parametrize("holding", [False, True])
def test_the_close_plans_on_the_door_from_the_box_at_this_hands_target(name, holding):
    """Its plan search is unchanged: with the chair where the close's floor box parks it for this hand (placed by the
    same door), it plans on the door the box gives it, empty from the view pose, holding from the 12-09 carry."""
    from microwave import close_door as cd
    from microwave import close_line_up as C
    from microwave import open_door as od
    from microwave.kinematics import Chain

    fk = Chain(URDF.read_text())
    carry = np.radians((26.99283, -114.8788, 178.80666, -125.17741, 3.5148, -67.57959, 166.1579))
    c, R, _ = RECORDED[name]
    door = sd.door_from_box(c, R)
    there = C.moved_door(door, C.to_target(door, C.close_placement()[C.mode(holding)]["chair_in_microwave"]))
    start = carry if holding else np.asarray(od.view_joints(), float)
    p = cd.plan(fk, cd.door_frame(there), start, holding=holding)  # else Refused
    assert len(p["pre"]) == 3 and len(p["end"]) == 3


# the scene camera's depth (one frame, 3 s after the push; arm_mount, mm) around the same three microwaves
DEPTH = Path(__file__).parent / "fixtures" / "scene_depth_microwave.npz"  # (data/ is gitignored)


def _points(name):
    return np.load(DEPTH)[name.replace(" ", "_").replace(":", "")].astype(float) / 1000.0


@pytest.mark.parametrize("name", list(RECORDED))
def test_the_side_wall_puts_the_door_where_the_open_measured_it(name):
    """The box's door put on the microwave's right side wall in the scene camera's depth: within 1.5 cm at the handle
    and 3.5 deg (leave-one-out worst: 1.3 cm along, 0.6 cm out, 3.0 deg; the box alone: 2.6 cm, 1.7 cm, 5.2 deg)."""
    c, R, want = RECORDED[name]
    box = sd.door_from_box(c, R)
    door, words = sd.refine(box, _points(name))
    assert words.startswith("on the right side wall"), words
    m = np.asarray(want["normal"]) / np.linalg.norm(want["normal"])

    def err(d):
        h, n = np.asarray(d["closed_handle"][:2]), np.asarray(d["closed_normal"][:2])
        return np.linalg.norm(h - want["handle"][:2]), math.degrees(math.acos(np.clip(n @ m, -1.0, 1.0)))

    moved, turned = err(door)
    assert moved < 0.015 and turned < 3.5
    assert door["closed_handle"][2] == box["closed_handle"][2] and door["door_z"] == box["door_z"]
    assert door["door_open_deg"] == sd.OPEN_DEG


def test_no_side_wall_keeps_the_box_door():
    c, R, _ = RECORDED["12-10 05:00"]
    box = sd.door_from_box(c, R)
    for points in (np.zeros((0, 3)), _points("12-10 05:00")[::40]):  # nothing; too few points for a wall
        door, words = sd.refine(box, points)
        assert door == box and words.startswith("no right side wall")


def test_a_wall_far_from_the_box_is_not_used():
    """A wall that would move the door more than WALL_AGREE from the box (here the depth 15 cm off along the front)
    leaves the box's door: the box is coarse, not that wrong."""
    c, R, _ = RECORDED["12-10 05:00"]
    box = sd.door_from_box(c, R)
    n = np.asarray(box["closed_normal"][:2])
    shift = 0.15 * np.array([-n[1], n[0], 0.0])
    door, words = sd.refine(box, _points("12-10 05:00") + shift)
    assert door == box and "the box's" in words


def test_the_mock_has_a_door():
    door = sd.mock_door()
    assert set(door) >= {"closed_handle", "closed_normal", "hinge_pivot", "door_z", "door_open_deg"}


def _door_now_alone():
    """The node's _door_now (loaded alone, as test_close_line_up loads _floor_box)."""
    import ast
    import json
    import time

    node = Path(__file__).resolve().parents[1] / "microwave" / "node.py"
    tree = ast.parse(node.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    keep = {"_door_now", "_tf_within"}
    cls.bases, cls.body = [], [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    scope = {"__name__": "microwave.node", "json": json, "time": time, "np": np, "scene_door": sd}
    scope.update(ODOM_WAIT_S=0.2, DEPTH_WAIT_S=0.2)
    checker = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_checker"]  # (its wait loops')
    exec(compile(ast.Module(body=[*checker, cls], type_ignores=[]), str(node), "exec"), scope)
    return scope["Capability"]


@pytest.mark.parametrize("depth", [True, False])
def test_the_node_puts_the_world_states_box_on_the_side_wall(depth):
    """_door_now: the world state's box (here already in arm_mount), then the scene camera's depth; without depth the
    box's door, and the source says which."""
    import time
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    c, R, want = RECORDED["12-10 05:00"]
    q = Rotation.from_matrix(np.asarray(R)).as_quat()
    pose = dict(x=c[0], y=c[1], z=c[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3])
    world = {"objects": {"mw": {"perception_class": "microwave", "last_pose": pose, "last_seen": time.time()}}}
    engine = _door_now_alone()()
    engine.cfg = {"scene_camera_frame": "scene_camera_color_optical_frame"}
    engine.instance_id = "mw"
    engine._world_now = lambda ctx: world
    engine._scene_points = lambda tf, scope, ctx=None: _points("12-10 05:00") if depth else None
    door = engine._door_now(SimpleNamespace(), lambda target, source: np.eye(4), scope=None)
    if depth:
        assert "on the right side wall" in door["source"]
        assert np.linalg.norm(np.asarray(door["closed_handle"][:2]) - want["handle"][:2]) < 0.015
    else:
        assert "no scene camera depth" in door["source"]
        assert door["closed_handle"] == pytest.approx(sd.door_from_box(c, R)["closed_handle"], abs=1e-3)
    assert "the world state's microwave (mw" in door["source"]


WRIST = np.load(Path(__file__).parent / "fixtures" / "wrist_front_1211.npz")  # the three 12-11 closes, from home


def _planned_door(k):
    """The door 12-11 close k planned on (rebuilt from its logged plan: near, end, the hinge pivot), and how much
    deeper than it the hand met the door (m)."""
    plan = WRIST[f"plan_{k}"]
    near, end, piv, truth = plan[:3], plan[3:6], plan[6:8], float(plan[8])
    u = (end - near)[:2] / np.linalg.norm((end - near)[:2])
    n, hz = -u, 0.322
    e = np.array([-n[1], n[0]])
    face_pt = near[:2] + 0.09 * u
    h = piv + 0.332 * e + 0.043 * n
    mid = (piv + h) / 2
    mid = mid + float((face_pt - mid) @ n) * n
    door = {
        "closed_handle": [*h, hz],
        "closed_normal": [*n, 0.0],
        "hinge": [*piv, hz],
        "hinge_pivot": [*piv, hz],
        "door_mid": [*mid, hz + 0.02],
        "door_z": [hz - 0.077, hz + 0.122],
        "door_open_deg": 100.0,
        "source": "test",
    }
    return door, n, e, truth


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize(
    ("out", "side"), [(0.0, 0.0), (0.05, 0.0), (-0.05, 0.0), (0.0, 0.03), (0.0, -0.03), (0.05, -0.03)]
)
def test_the_wrist_camera_puts_the_door_where_the_hand_met_it_from_5_cm_off(k, out, side):
    """12-11 on the arm: the world state's door was 2.2-4.2 cm short of where the hand met the door, and the seat
    stopped before the latch. The wrist camera's look (from home) at the front frame round the cavity puts it within
    about half a cm, from the door as planned and from that door 5 cm out or in, or 3 cm to either side."""
    door, n, e, truth = _planned_door(k)
    P = WRIST[f"points_mm_{k}"].astype(float) / 1000.0
    found, words = sd.front_face(sd.moved(door, out * n + side * e), P)
    deeper = float((np.asarray(door["door_mid"][:2]) - np.asarray(found["door_mid"][:2])) @ n)
    assert deeper == pytest.approx(truth, abs=0.007), words


def test_no_wrist_depth_leaves_the_door_as_it_was():
    door, *_ = _planned_door(0)
    assert sd.front_face(door, None)[0] is door
    assert sd.front_face(door, np.zeros((0, 3)))[0] is door
    far = np.random.default_rng(0).uniform(-1.0, -0.5, (500, 3))  # nothing near the microwave's front
    assert sd.front_face(door, far)[0] is door
