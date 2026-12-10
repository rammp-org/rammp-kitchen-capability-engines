"""door_checks: the swing's per-stretch door checks on the CPU, with cuRobo's spheres, padding
and test.

The equivalence with cuRobo itself is measured offline (the PR's evidence: boundary probes and grids
in the cuRobo image); these tests pin the model: where the spheres are, how deep a sphere reaches
into a padded box, and which stretch and state a check reports first.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from fridge_hook.door_checks import ArmSpheres, DoorChecks, padded_boxes, penetration
from fridge_hook.kinematics import Chain
from fridge_hook_fake import fridge  # noqa: F401 -- parametrized arm and planner fixture

URDF = Path("/fixtures/urdf/flatbot.urdf")  # the 30-deg flatbot arm (rammp-arm-test's fixture)
LOOK = np.radians([65.96, -49.42, -122.8, -130.55, 132.09, 104.52, 4.2])


def config(tmp_path, spheres, *, buffer=0.005, padding=0.02, lock=None, links=None):
    """A planner config: planner.yaml (two chair layers far from the arm) and its robot file."""
    robot = {
        "robot_cfg": {
            "kinematics": {
                "base_link": "arm_mount",
                "collision_link_names": links or list(spheres),
                "collision_spheres": spheres,
                "collision_sphere_buffer": buffer,
                "lock_joints": lock or {},
            }
        }
    }
    (tmp_path / "robot.yml").write_text(yaml.safe_dump(robot))
    far = {"position": [-5.0, 0.0, 0.0], "dims": [0.1, 0.1, 0.1]}
    for name in ("person", "seat"):
        (tmp_path / f"{name}.yaml").write_text(
            yaml.safe_dump({"layer": name, "obstacles": [dict(far, name="block")]})
        )
    (tmp_path / "planner.yaml").write_text(
        yaml.safe_dump(
            {
                "robot": "robot.yml",
                "layers": ["person.yaml", "seat.yaml"],
                "planner": {"world_padding": padding},
            }
        )
    )
    return tmp_path / "planner.yaml"


def box(name, position, dims, yaw=0.0):
    return dict(name=name, position=list(position), rpy_deg=[0.0, 0.0, yaw], dims=list(dims))


def test_a_sphere_on_the_tool_frame_is_where_the_tool_is(tmp_path):
    urdf = URDF.read_text()
    arm = ArmSpheres(
        config(tmp_path, {"arm_tool_frame": [{"center": [0, 0, 0], "radius": 0.03}]}), urdf
    )
    fk = Chain(urdf)
    rng = np.random.default_rng(0)
    qs = LOOK + rng.normal(0, 0.5, (20, 7))
    points, radii, names = arm.spheres(qs)
    assert points.shape == (20, 1, 3)
    np.testing.assert_allclose(points[:, 0], fk.poses(qs)[0], atol=1e-9)
    assert radii.tolist() == pytest.approx([0.035])  # the buffer grows every sphere
    assert names.tolist() == ["arm_tool_frame"]


def test_an_offset_sphere_turns_with_its_link(tmp_path):
    urdf = URDF.read_text()
    arm = ArmSpheres(
        config(tmp_path, {"arm_tool_frame": [{"center": [0, 0, 0.1], "radius": 0.02}]}), urdf
    )
    fk = Chain(urdf)
    q = LOOK
    pos, quat = fk.poses(q[None])
    from scipy.spatial.transform import Rotation as R

    expected = pos[0] + R.from_quat(quat[0]).apply([0, 0, 0.1])
    np.testing.assert_allclose(arm.spheres(q)[0][0, 0], expected, atol=1e-9)


def test_disabled_spheres_are_left_out(tmp_path):
    spheres = {
        "arm_tool_frame": [
            {"center": [0, 0, 0], "radius": 0.03},
            {"center": [0, 0, 0.1], "radius": -1.0},
        ]
    }
    arm = ArmSpheres(config(tmp_path, spheres), URDF.read_text())
    assert len(arm.radii) == 1


def test_the_gripper_is_posed_where_curobo_locks_it(tmp_path):
    finger = {"arm_robotiq_85_right_knuckle_link": [{"center": [0, 0, 0.03], "radius": 0.01}]}
    urdf = URDF.read_text()
    with pytest.raises(ValueError, match="neither an arm joint nor locked"):
        ArmSpheres(config(tmp_path, finger), urdf)
    open_ = ArmSpheres(
        config(tmp_path, finger, lock={"arm_robotiq_85_left_knuckle_joint": 0.0}), urdf
    )
    closed = ArmSpheres(
        config(tmp_path, finger, lock={"arm_robotiq_85_left_knuckle_joint": 0.6}), urdf
    )
    # the right knuckle mimics the left: locking the left one moves it
    assert np.linalg.norm(open_.spheres(LOOK)[0] - closed.spheres(LOOK)[0]) > 0.005


def test_the_robot_model_must_start_at_arm_mount(tmp_path):
    path = config(tmp_path, {"arm_tool_frame": [{"center": [0, 0, 0], "radius": 0.03}]})
    robot = yaml.safe_load((tmp_path / "robot.yml").read_text())
    robot["robot_cfg"]["kinematics"]["base_link"] = "base_link"
    (tmp_path / "robot.yml").write_text(yaml.safe_dump(robot))
    with pytest.raises(ValueError, match="starts at base_link"):
        ArmSpheres(path, URDF.read_text())


@pytest.mark.parametrize("yaw", [0.0, 30.0, -75.0])
def test_depth_is_the_radius_less_the_distance_to_the_padded_box(yaw):
    # a box 0.2 m on a side, padded 0.02: its face 0.12 m from its centre along its own x
    th = np.radians(yaw)
    x_axis = np.array([np.cos(th), np.sin(th), 0.0])
    boxes = padded_boxes([box("b", (1.0, 0.5, 0.3), (0.2, 0.2, 0.2), yaw)], 0.02)
    centre = np.array([1.0, 0.5, 0.3])
    for gap, radius in ((0.01, 0.03), (0.05, 0.03), (-0.02, 0.01)):
        p = centre + x_axis * (0.12 + gap)
        depth = penetration(p[None, None], np.array([radius]), boxes)[0, 0, 0]
        if gap > radius:  # out of the box's reach: clear, without the exact distance
            assert depth < 0
        else:
            assert depth == pytest.approx(radius - gap, abs=1e-12)
    # inside: the signed distance is minus the depth to the nearest face
    depth = penetration(centre[None, None], np.array([0.0]), boxes)[0, 0, 0]
    assert depth == pytest.approx(0.12, abs=1e-12)
    # past a corner: the distance to the corner (a sphere that reaches past it: the exact test)
    corner = centre + x_axis * 0.15 + np.array([-np.sin(th), np.cos(th), 0.0]) * 0.16
    depth = penetration(corner[None, None], np.array([0.06]), boxes)[0, 0, 0]
    assert depth == pytest.approx(0.06 - np.hypot(0.03, 0.04), abs=1e-12)


def test_far_spheres_never_collide():
    boxes = padded_boxes([box("b", (0.0, 0.0, 0.0), (0.1, 0.1, 0.1), 45.0)], 0.02)
    points = np.array([[[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]])
    assert (penetration(points, np.array([0.05, 0.05]), boxes) < 0).all()


def test_the_first_stretch_and_state_that_meet_a_box(tmp_path):
    urdf = URDF.read_text()
    door = DoorChecks(
        config(tmp_path, {"arm_tool_frame": [{"center": [0, 0, 0], "radius": 0.03}]}), urdf
    )
    fk = Chain(urdf)
    qs = LOOK + np.linspace(0, 0.3, 5)[:, None] * np.array([1, 0, 0, 0, 0, 0, 0])
    tool = fk.poses(qs)[0]
    # a box whose padded face the tool sphere reaches into late in the second stretch only
    away = tool[3] - tool[2]
    away /= np.linalg.norm(away)
    clear = [box("far", (3.0, 3.0, 3.0), (0.1, 0.1, 0.1))]
    centre = tool[3] + away * (0.035 - 0.004 + 0.02 + 0.05)  # 4 mm into the padded box
    yaw = float(np.degrees(np.arctan2(away[1], away[0])))
    hit_box = [box("door", centre.tolist(), (0.1, 0.4, 0.4), yaw)]
    assert door.first_hit_stretches([(qs, clear)]) is None
    hit = door.first_hit_stretches([(qs[:2], clear), (qs, hit_box), (qs, hit_box)])
    assert hit is not None
    i, k, link, name, depth = hit
    points, radii, _ = door.arm.spheres(qs)
    deepest = penetration(points, radii, padded_boxes(hit_box, door.arm.padding))[:, 0, 0]
    assert (deepest[:2] < 0).all()  # the first stretch is clear of the box
    assert (i, k, link, name) == (1, int(np.argmax(deepest > 0)), "arm_tool_frame", "door")
    assert depth == pytest.approx(deepest[k])
    assert door.first_hit(qs, hit_box)[0] == k


def test_the_chair_layers_are_checked_in_every_stretch(tmp_path):
    urdf = URDF.read_text()
    path = config(tmp_path, {"arm_tool_frame": [{"center": [0, 0, 0], "radius": 0.03}]})
    tool = Chain(urdf).poses(LOOK[None])[0][0]
    (tmp_path / "seat.yaml").write_text(
        yaml.safe_dump(
            {"layer": "seat", "obstacles": [box("cushion", tool.tolist(), (0.05, 0.05, 0.05))]}
        )
    )
    door = DoorChecks(path, urdf)
    _, _, name, _ = door.first_hit(LOOK[None], [])
    assert name == "seat/cushion"


def test_local_mode_checks_every_stretch_without_a_planner_request(fridge, monkeypatch):  # noqa: F811
    """open_swing_checks local: Planner._check_segments hands every stretch to door_checks in one
    call and reports the first that meets its door; cuRobo is not asked."""
    from types import SimpleNamespace

    from fridge_hook import planning

    arm, planner, world = fridge
    monkeypatch.setattr(planning, "SEGMENT_CHECKS", "local")
    seen = []

    class Door:
        def first_hit_stretches(self, stretches):
            seen.append([(len(qq), [b["name"] for b in boxes]) for qq, boxes in stretches])
            return hit

    planner.door_checks = Door()
    arm.blend = lambda *a, **k: pytest.fail("a planner request in local mode")
    at2 = ("the door at 2 deg", [box("door2", (1.0, 0.0, 0.0), (0.04, 0.8, 1.0))])
    at4 = ("the door at 4 deg", [box("door4", (1.0, 0.1, 0.0), (0.04, 0.8, 1.0))])
    goal = SimpleNamespace(
        segment_worlds=[at2, at4], label="swing", hold=planning.HOLD_NONE, quat=None
    )
    qs = LOOK + np.linspace(0.01, 0.04, 4)[:, None]
    hit = None
    assert planner._check_segments(goal, LOOK, qs, [0, 0, 1, 1]) == ""
    assert [[names for _, names in s] for s in seen] == [[["door2"], ["door4"]]]
    hit = (1, 2, "arm_tool_frame", "door4", 0.004)
    why = planner._check_segments(goal, LOOK, qs, [0, 0, 1, 1])
    assert why == (
        "against the door at 4 deg, the door check finds arm_tool_frame 4 mm into door4"
        " (cuRobo's spheres and padding)"
    )
    assert planner.last_failure["local_hit"] == dict(
        state=2, link="arm_tool_frame", box="door4", depth_mm=4.0
    )
    assert planner.last_failure["first_segment_waypoint"] == 3
